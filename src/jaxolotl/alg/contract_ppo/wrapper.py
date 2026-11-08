"""Shared specialist state, acceptance reward and physical deadline semantics."""

import equinox as eqx
import jax
import jax.numpy as jnp

from jaxolotl.environments.environment import EnvObservation, EnvTransition
from jaxolotl.environments.wrappers.wrapper import EnvWrapper, WrapperState
from jaxolotl.experiments.contract_control.monitor import MonitorSpec

HORIZON = 75


class ContractObservation(EnvObservation):
    """Native grid, exact monitor one-hot and normalized remaining physical time."""

    monitor: jax.Array
    remaining: jax.Array


class ContractState(WrapperState):
    """Physical state plus full-contract progress and executed-transition count."""

    monitor_id: jax.Array
    physical_step: jax.Array


class ContractWrapper(EnvWrapper):
    """Apply the same complete-contract stopping convention to both specialists.

    All symbolic preprocessing is outside JAX; runtime progression is a lookup
    with dynamic int32 monitor/event IDs. This wrapper never selects an action.
    """

    transitions: jax.Array
    rejecting: jax.Array
    initial_state: int
    accepting_state: int
    num_states: int

    def __init__(self, env, monitor: MonitorSpec):
        super().__init__(env)
        self.transitions = jnp.asarray(monitor.transitions)
        self.rejecting = (
            jnp.zeros(monitor.num_states, dtype=jnp.bool_)
            .at[jnp.asarray(monitor.rejecting_states, dtype=jnp.int32)]
            .set(True)
        )
        self.initial_state = monitor.initial_state
        self.accepting_state = monitor.accepting_state
        self.num_states = monitor.num_states

    def _observation(self, physical_observation, q, step) -> ContractObservation:
        return ContractObservation(
            features=physical_observation.features,
            monitor=jax.nn.one_hot(q, self.num_states, dtype=jnp.float32),
            remaining=jnp.reshape((HORIZON - step) / HORIZON, (1,)),
        )

    @eqx.filter_jit
    def reset(self, key, state, params, options=None):
        """Progress through the actual initial label before the first decision."""
        physical, observation = super().reset(key, state, params, options)
        props = self._env.compute_propositions(self._env.unwrapped(physical), params)
        assignment = self._env.map_assignment_to_index(props)
        q = self.transitions[self.initial_state, assignment]
        step = jnp.zeros((), dtype=jnp.int32)
        return ContractState(
            state=physical, monitor_id=q, physical_step=step
        ), self._observation(observation, q, step)

    @eqx.filter_jit
    def step(self, key, state: ContractState, action, params) -> EnvTransition:
        """Process the post-action event, then acceptance/rejection/deadline."""
        transition = super().step(key, state, action, params)
        assignment = self._env.map_assignment_to_index(transition.propositions)
        q = self.transitions[state.monitor_id, assignment]
        step = state.physical_step + 1
        accepted = q == self.accepting_state
        rejected = self.rejecting[q]
        horizon_reached = step >= HORIZON
        deadline = horizon_reached & ~accepted & ~rejected
        observation = self._observation(transition.observation, q, step)
        # Genuine horizon termination disables PPO bootstrap; collection cuts do
        # not set these flags. Reward=1 once implies return=acceptance at gamma=1.
        reward = (accepted & (state.monitor_id != self.accepting_state)).astype(
            jnp.float32
        )
        return transition._replace(
            state=ContractState(
                state=transition.state, monitor_id=q, physical_step=step
            ),
            observation=observation,
            terminal_observation=observation,
            reward=reward,
            terminated=accepted | rejected | deadline,
            truncated=deadline,
            info={
                "accepted": accepted,
                "rejected": rejected,
                "deadline": deadline,
                "horizon_reached": horizon_reached,
                "old_monitor": state.monitor_id,
                "next_monitor": q,
                "physical_step": step,
            },
        )
