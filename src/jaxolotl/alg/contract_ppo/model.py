"""Native-sized feedforward actor/critic for an exact contract product state."""

import jax
import jax.numpy as jnp

from jaxolotl.alg.contract_ppo.wrapper import ContractObservation
from jaxolotl.environments.observation_spec import ObservationSpec
from jaxolotl.networks.mlp import MLP
from jaxolotl.networks.observation_encoder import FieldConvEncoder
from jaxolotl.rl.actor.discrete_actor import DiscreteActor
from jaxolotl.rl.actor_critic import ActorCritic


class ContractModel(ActorCritic):
    """Condition on full history's monitor and time without a learned task encoder."""

    env_net: FieldConvEncoder

    def __init__(self, obs_spec: ObservationSpec, num_states: int, key: jax.Array):
        env_key, actor_key, critic_key = jax.random.split(key, 3)
        self.env_net = FieldConvEncoder(
            obs_spec, "grid", [16, 32, 64], (2, 2), key=env_key
        )
        size = self.env_net.output_size + num_states + 1
        self.actor = DiscreteActor(size, 4, [64, 64, 64], False, key=actor_key)
        self.critic = MLP(
            size,
            1,
            [64, 64],
            activation=jax.nn.tanh,
            final_layer_activation=False,
            key=critic_key,
        )

    def _compute_common_features(self, obs: ContractObservation) -> jax.Array:
        """Encode batched native grids and append disclosed monitor/time inputs."""
        physical = jax.vmap(self.env_net)(obs.features)
        return jnp.concatenate((physical, obs.monitor, obs.remaining), axis=-1)
