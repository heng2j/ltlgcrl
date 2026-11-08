from typing import NamedTuple, cast, override

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp

from jaxolotl import eqx_utils
from jaxolotl.alg.common.epsilon_distribution import EpsilonDistribution
from jaxolotl.alg.common.reach_avoid.jax_sequence import (
    JaxReachAvoidSequence,
)
from jaxolotl.alg.deep_ltl.wrappers.ldba_wrapper import LDBAWrapperState
from jaxolotl.alg.gcrl_ltl.model.gcvf import GCVF
from jaxolotl.alg.gcrl_ltl.reach_avoid.jax_gcrl_sequence import JaxGCRLSequence
from jaxolotl.alg.gcrl_ltl.wrappers.goal_wrapper import GoalObservation
from jaxolotl.environments.environment import EnvObservation
from jaxolotl.environments.wrappers.wrapper import EnvWrapper
from jaxolotl.eval.agent import Agent
from jaxolotl.rl.actor_critic import ActorCritic


class ActionMaskDiagnostics(NamedTuple):
    """Physical mask evidence before sampling, with one row per environment.

    ``triggered`` describes the native learned-value condition even with the mask
    disabled. ``applied`` records actual modification, and ``masked_action`` is
    -1 when no action was removed. No action is sampled or proposed here.
    ``avoid_propositions`` uses -1 padding; corresponding values are unavailable.
    ``goal_values`` is None when there are no avoid slots to evaluate.
    """

    threshold: jax.Array
    enabled: jax.Array
    triggered: jax.Array
    applied: jax.Array
    masked_action: jax.Array
    avoid_propositions: jax.Array
    avoid_values: jax.Array
    goal_values: jax.Array | None
    pre_mask_probabilities: jax.Array
    post_mask_probabilities: jax.Array
    epsilon_enabled: jax.Array


class GCRLAgent(Agent[LDBAWrapperState]):
    """GCRL agent that selects sequences based on the goal-conditioned value function.
    Re-plans when the LDBA state changes."""

    ldba_state: jax.Array
    seqs: JaxGCRLSequence  # selected sequences for each environment
    first_step_is_eps: jax.Array  # (num_envs,) bool
    eps_enabled: jax.Array  # (num_envs,) bool
    vmap_choose_sequences: bool
    unsafe_threshold: float  # threshold for unsafe actions
    gcvf: GCVF
    physical_mask_enabled: bool = True

    @override
    @classmethod
    def instantiate(
        cls,
        model: ActorCritic,
        vmap_choose_sequences: bool,
        unsafe_threshold: float,
        gcvf: GCVF,
        physical_mask_enabled: bool = True,
    ) -> "Agent":
        """Build a native controller, optionally disabling its physical mask.

        The default preserves the native heuristic. Disabling it leaves sequence
        selection, learned components, goal switching and epsilon handling intact.
        """
        return cls(
            model,
            None,  # type: ignore
            None,  # type: ignore
            None,  # type: ignore
            None,  # type: ignore
            vmap_choose_sequences,
            unsafe_threshold,
            gcvf,
            physical_mask_enabled,
        )

    @override
    def get_action(self, obsv: EnvObservation) -> distrax.Distribution:
        """Return the native action distribution with the configured mask policy."""
        distribution, _ = self.get_action_with_diagnostics(obsv)
        return distribution

    def get_action_with_diagnostics(
        self, obsv: EnvObservation
    ) -> tuple[EpsilonDistribution, ActionMaskDiagnostics]:
        """Return the action distribution and mask evidence without sampling.

        Probabilities describe the physical actions conditional on not
        taking epsilon. The mask is a learned heuristic, not a certified shield.
        """

        num_envs = self.ldba_state.shape[0]

        # First, get the action distribution without avoidance based on the current reach proposition
        reach_idx = jnp.where(self.first_step_is_eps, 1, 0)
        reach_props = self.seqs.reach_props[jnp.arange(num_envs), reach_idx]
        goal_obsv = GoalObservation.from_obs(obsv, reach_props)
        action_dist: distrax.Categorical = cast(
            distrax.Categorical, self.model.get_action(goal_obsv)
        )
        logits = cast(jax.Array, action_dist.logits)  # (num_envs, num_actions)
        masked_logits = logits
        pre_mask_probabilities = action_dist.probs
        unsafe_mask = jnp.zeros((num_envs,), dtype=jnp.bool_)
        avoid_actions = -jnp.ones((num_envs,), dtype=jnp.int32)
        original_avoid_props = self.seqs.avoid_props[jnp.arange(num_envs), reach_idx, :]
        avoid_values = jnp.empty(original_avoid_props.shape, dtype=logits.dtype)
        goal_values = None

        # Evaluate all avoidance constraints using the value function
        max_avoid = self.seqs.avoid_props.shape[-1]
        if max_avoid > 0:
            repeated_obs = jax.tree.map(
                lambda x: jnp.repeat(x, max_avoid, axis=0), obsv
            )
            avoid_props = original_avoid_props  # (num_envs, max_avoid)
            valid_mask = avoid_props != -1
            avoid_props = jnp.where(
                valid_mask, avoid_props, 0
            )  # set invalid props to 0 to avoid indexing errors
            avoid_obs = GoalObservation.from_obs(repeated_obs, avoid_props.ravel())
            avoid_values = self.model.get_value(avoid_obs)  # (num_envs * max_avoid,)
            avoid_values = avoid_values.reshape(num_envs, max_avoid)

            # Compute original goal values
            goal_values = self.model.get_value(goal_obsv)  # (num_envs,)

            # Check where avoidance values exceed the unsafe threshold
            unsafe_mask = avoid_values > self.unsafe_threshold  # (num_envs, max_avoid)
            unsafe_mask = jnp.logical_and(
                unsafe_mask, avoid_values > goal_values[:, None]
            )
            unsafe_mask = jnp.logical_and(
                unsafe_mask, valid_mask
            )  # ignore invalid props
            unsafe_mask = jnp.any(unsafe_mask, axis=1)  # (num_envs,) bool

            # Get the indices of most unsafe propositions for each environment
            avoid_values = jnp.where(valid_mask, avoid_values, -jnp.inf)
            unsafe_indices = jnp.argmax(avoid_values, axis=1)  # (num_envs,) int
            unsafe_props = avoid_props[
                jnp.arange(num_envs), unsafe_indices
            ]  # (num_envs,) int
            unsafe_props = jnp.where(unsafe_mask, unsafe_props, 0)

            # Get dangerous actions for each environment based on the unsafe propositions
            avoid_obs = GoalObservation.from_obs(obsv, unsafe_props)
            avoid_actions = self.model.get_action(avoid_obs).mode()  # (num_envs,) int

            # Mask out dangerous actions from the original action distribution
            masked_logits = logits.at[jnp.arange(num_envs), avoid_actions].set(-jnp.inf)

        # Return distribution with masked logits. Take epsilon if enabled.
        applied = unsafe_mask & self.physical_mask_enabled
        logits = jnp.where(applied[:, None], masked_logits, logits)
        action_dist = distrax.Categorical(logits=logits)
        diagnostics = ActionMaskDiagnostics(
            threshold=jnp.asarray(self.unsafe_threshold),
            enabled=jnp.asarray(self.physical_mask_enabled),
            triggered=unsafe_mask,
            applied=applied,
            masked_action=jnp.where(applied, avoid_actions, -1),
            avoid_propositions=original_avoid_props,
            avoid_values=avoid_values,
            goal_values=goal_values,
            pre_mask_probabilities=pre_mask_probabilities,
            post_mask_probabilities=action_dist.probs,
            epsilon_enabled=self.eps_enabled,
        )
        return (
            EpsilonDistribution(action_dist, jnp.asarray(jnp.inf), self.eps_enabled),
            diagnostics,
        )

    @override
    def update(
        self,
        obsv: EnvObservation,
        state: LDBAWrapperState,
        props: jax.Array,
        env: EnvWrapper,
    ) -> "GCRLAgent":
        needs_update = state.ldba_state != self.ldba_state
        new_seqs = self._choose_sequences(
            state.ldba_state,
            state.state_to_seqs,  # type: ignore
            obsv,
            eps_index=len(env.propositions),
        )
        if self.seqs is None:
            seq = new_seqs
        else:
            seq = eqx_utils.pytree_where(needs_update, new_seqs, self.seqs)

        assignment_index = jax.vmap(env.map_assignment_to_index)(props)
        eps_enabled = jax.vmap(self._is_epsilon_enabled, in_axes=(None, 0, 0))(
            env, seq, assignment_index
        )
        first_step_is_eps = seq.reach[:, 0, 0] == len(env._env.assignments())
        return GCRLAgent(
            model=self.model,
            ldba_state=state.ldba_state,
            seqs=seq,
            eps_enabled=eps_enabled,
            first_step_is_eps=first_step_is_eps,
            vmap_choose_sequences=self.vmap_choose_sequences,
            unsafe_threshold=self.unsafe_threshold,
            gcvf=self.gcvf,
            physical_mask_enabled=self.physical_mask_enabled,
        )

    def _is_epsilon_enabled(
        self, env: EnvWrapper, seq: JaxReachAvoidSequence, assignment_index: jax.Array
    ) -> jax.Array:
        """Returns a boolean indicating if an epsilon action can be taken. This is only
        true if the current step in the reach-avoid sequence is an epsilon transition,
        and the current environment assignment does not violate the next avoid set.
        """
        is_epsilon = seq.reach[0, 0] == len(env._env.assignments())
        is_valid = jnp.logical_or(
            seq.depth <= 1, jnp.all(seq.avoid[1] != assignment_index)
        )
        return jnp.logical_and(is_epsilon, is_valid)

    @eqx.filter_jit
    def _choose_sequences(
        self,
        ldba_state: jax.Array,
        batched_seqs: JaxGCRLSequence,
        obsv: EnvObservation,
        eps_index: int,
    ) -> JaxGCRLSequence:
        """Selects the best sequence for each environment based on the current observation and LDBA state.
        Uses the GCVF to evaluate the sequences and select the one with the highest value.
        """

        def choose_sequence_for_env(
            inputs: tuple[jax.Array, JaxGCRLSequence, EnvObservation],
        ) -> JaxGCRLSequence:
            ldba_state, batched_seqs, obs = inputs
            # ldba_state: int
            # obs: EnvObservation
            state_seqs = jax.tree.map(lambda x: x[ldba_state], batched_seqs)
            num_seqs = state_seqs.reach.shape[0]
            batched_obs = jax.tree.map(
                lambda x: jnp.broadcast_to(x[None, ...], (num_seqs,) + x.shape), obs
            )

            props = state_seqs.reach_props  # [max_seqs, max_length] int
            # Select first non-epsilon proposition for each sequence to evaluate the initial value.
            physical = (props >= 0) & (props < eps_index)
            first_indices = jnp.argmax(physical, axis=1)
            has_goal = jnp.any(physical, axis=1)
            first_props = props[jnp.arange(num_seqs), first_indices]
            # Use a valid placeholder for sequences containing only epsilon/padding.
            first_props = jnp.where(has_goal, first_props, 0)
            seq_obs = GoalObservation.from_obs(batched_obs, first_props)  # type: ignore
            init_values = self.model.get_value(seq_obs)  # (num_seqs,)
            init_values = jnp.where(init_values < 0, 0.0, init_values)
            init_weights = jnp.where(has_goal, -jnp.log(init_values + 1e-8), 0.0)

            def compute_seq_weights(
                carry: tuple[jax.Array, jax.Array], next_props: jax.Array
            ):
                previous_props, weights = carry  # [num_seqs,]
                is_physical = (next_props >= 0) & (next_props < eps_index)
                # Never pass epsilon or padding indices to the learned embeddings.
                source = jnp.where(previous_props >= 0, previous_props, 0)
                target = jnp.where(is_physical, next_props, 0)
                seq_obs = GoalObservation.from_obs(batched_obs, source)
                values = self.gcvf(seq_obs, target)
                values = jnp.where(values < 0, 0.0, values)
                transition_weights = -jnp.log(values + 1e-8)
                has_transition = is_physical & (previous_props >= 0)
                weights += jnp.where(has_transition, transition_weights, 0.0)
                # Epsilon does not change the last physical goal, so the next
                # physical goal is scored from it even across multiple epsilons.
                previous_props = jnp.where(is_physical, next_props, previous_props)
                return (previous_props, weights), None

            (_, weights), _ = jax.lax.scan(
                compute_seq_weights,
                (-jnp.ones((num_seqs,), dtype=props.dtype), init_weights),
                props.swapaxes(0, 1),
            )

            padded = state_seqs.reach[:, 0, 0] == -1
            weights = jnp.where(padded, jnp.inf, weights)
            best_index = jnp.argmin(weights)
            best_seq = jax.tree.map(lambda x: x[best_index], state_seqs)
            return best_seq

        batch_size = ldba_state.shape[0] if self.vmap_choose_sequences else 1
        return eqx_utils.batch_map(
            choose_sequence_for_env,
            (ldba_state, batched_seqs, obsv),
            batch_size=batch_size,
        )
