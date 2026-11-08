"""Separate actor and contrastive critic parameters for monitor-goal CRL.

Critic architecture and initialization derive from JaxGCRL commit
741db42542f07589f464b2633f18fd169c113589, agents/crl/networks.py.
Copyright 2023 FLAIR; Apache-2.0, see LICENSES/Apache-2.0.txt and
THIRD_PARTY_NOTICES.md. Modified: Equinox modules, categorical actions, explicit
monitor/time inputs, and Jaxolotl's physical convolutional actor encoder.
"""

from math import prod

import equinox as eqx
import jax
import jax.numpy as jnp

from jaxolotl.alg.categorical_crl.losses import NUM_ACTIONS, negative_norm
from jaxolotl.alg.categorical_crl.types import CRLInput
from jaxolotl.networks.conv_net import ConvNet
from jaxolotl.networks.mlp import MLP


class CategoricalActor(eqx.Module):
    """Encode one physical grid and output four logits for a supplied monitor goal.

    Uses native LetterWorld convolutions (16/32/64 channels, 2x2 kernels, ReLU)
    and three 64-wide ReLU hidden layers. No parameters are shared with the critic.
    Apply ``jax.vmap(actor)`` for batched inputs and goals.
    """

    encoder: ConvNet
    head: MLP
    num_states: int = eqx.field(static=True)

    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        num_states: int,
        *,
        key: jax.Array,
    ):
        if len(grid_shape) != 3 or min(grid_shape[:2]) < 4:
            raise ValueError("Actor grid must be HWC with H and W at least four.")
        if type(num_states) is not int or num_states < 2:
            raise ValueError("num_states must be an integer of at least two.")
        encoder_key, head_key = jax.random.split(key)
        self.num_states = num_states
        self.encoder = ConvNet(grid_shape, [16, 32, 64], (2, 2), key=encoder_key)
        self.head = MLP(
            self.encoder.output_size + 2 * num_states + 1,
            NUM_ACTIONS,
            [64, 64, 64],
            final_layer_activation=False,
            key=head_key,
        )

    def __call__(self, state: CRLInput, goal: jax.Array) -> jax.Array:
        """Return four unbatched logits; monitor and goal each have shape (Q,)."""
        if state.monitor.shape != (self.num_states,) or goal.shape != (
            self.num_states,
        ):
            raise ValueError("Monitor and goal must use this actor's Q-wide encoding.")
        if state.remaining.shape != (1,):
            raise ValueError("Remaining time must have shape (1,).")
        features = jnp.concatenate(
            [self.encoder(state.grid), state.monitor, state.remaining, goal]
        )
        return self.head(features)


class MonitorCritic(eqx.Module):
    """Source-sized 2x256 Swish encoders with 64-dimensional representations.

    The state encoder receives the flattened raw grid, current monitor, remaining
    time, and one-hot action. The goal encoder receives only the achieved monitor
    goal. Flattening the grid is an explicit critic architecture difference from
    the shared PPO/CRL actor convolutional encoder.
    """

    state_action_encoder: MLP
    goal_encoder: MLP
    num_states: int = eqx.field(static=True)

    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        num_states: int,
        *,
        key: jax.Array,
    ):
        if len(grid_shape) != 3 or min(grid_shape) < 1:
            raise ValueError("Critic grid must have positive HWC dimensions.")
        if type(num_states) is not int or num_states < 2:
            raise ValueError("num_states must be an integer of at least two.")
        state_key, goal_key = jax.random.split(key)
        self.num_states = num_states
        # Equinox linear weights are (out, in), opposite Flax's dense kernels.
        source_init = jax.nn.initializers.variance_scaling(
            1 / 3, "fan_in", "uniform", in_axis=1, out_axis=0
        )
        self.state_action_encoder = MLP(
            prod(grid_shape) + num_states + 1 + NUM_ACTIONS,
            64,
            [256, 256],
            activation=jax.nn.swish,
            weight_init=source_init,
            final_layer_activation=False,
            key=state_key,
        )
        self.goal_encoder = MLP(
            num_states,
            64,
            [256, 256],
            activation=jax.nn.swish,
            weight_init=source_init,
            final_layer_activation=False,
            key=goal_key,
        )

    def encode_state_action(self, state: CRLInput, action: jax.Array) -> jax.Array:
        """Encode one state and one valid four-wide one-hot action into 64 values."""
        if action.shape != (NUM_ACTIONS,) or state.monitor.shape != (self.num_states,):
            raise ValueError("Critic requires a four-wide action and Q-wide monitor.")
        if state.remaining.shape != (1,):
            raise ValueError("Remaining time must have shape (1,).")
        features = jnp.concatenate(
            [
                state.grid.reshape(-1).astype(jnp.float32),
                state.monitor,
                state.remaining,
                action,
            ]
        )
        return self.state_action_encoder(features)

    def encode_goal(self, goal: jax.Array) -> jax.Array:
        """Encode a Q-wide monitor goal into 64 values."""
        if goal.shape != (self.num_states,):
            raise ValueError("Goal must use this critic's Q-wide encoding.")
        return self.goal_encoder(goal)

    def action_scores(self, state: CRLInput, goal: jax.Array) -> jax.Array:
        """Evaluate all four valid one-hot actions, returning four energy scores."""
        actions = jnp.eye(NUM_ACTIONS, dtype=jnp.float32)
        state_action_repr = jax.vmap(self.encode_state_action, in_axes=(None, 0))(
            state, actions
        )
        return negative_norm(state_action_repr, self.encode_goal(goal))
