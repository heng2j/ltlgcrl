"""Consequential product-state, terminal-frame and GAE boundary fixtures."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxolotl.alg.contract_ppo.wrapper import ContractWrapper
from jaxolotl.environments.letter_world.letter_world import EnvState, LetterWorld
from jaxolotl.environments.wrappers.auto_reset_wrapper import (
    AutoResetWrapper,
    ResetStrategy,
)
from jaxolotl.experiments.contract_control.monitor import build_monitor
from jaxolotl.experiments.contract_control.training import FixedTaskManager
from jaxolotl.rl.ppo import PPO, PPOTransition


class FixtureWorld(LetterWorld):
    """Known map using native stepping and extraction; not a training reset bank."""

    def _sample_reset(self, key, state, params, options=None):
        del key, state, params, options
        letters = jnp.zeros((7, 7, 12), dtype=jnp.int32)
        letters = letters.at[0, 1, 3].set(1)  # d to the right
        letters = letters.at[0, 2, 1].set(1)  # b after d
        letters = letters.at[1, 0, 5].set(1)  # f below initial position
        return EnvState(position=jnp.array([0, 0], dtype=jnp.int32), letters=letters)


def test_native_grid_actions_and_events():
    env = FixtureWorld()
    state, obs = env.reset(jax.random.PRNGKey(0), None, env.default_params)
    assert obs.features.grid.shape == (7, 7, 13)
    assert np.all(np.asarray(env.compute_propositions(state, env.default_params)) == -1)
    right = env.step(jax.random.PRNGKey(1), state, 0, env.default_params)
    assert right.propositions[0] == 3
    left = env.step(jax.random.PRNGKey(1), state, 2, env.default_params)
    np.testing.assert_array_equal(left.state.position, [0, 6])
    assert right.reward == 0


@pytest.mark.parametrize("outcome", ["acceptance", "rejection", "pending"])
def test_transition_75_processes_events_before_deadline(outcome):
    env = ContractWrapper(FixtureWorld(), build_monitor("phi2"))
    params = env.default_params
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)
    if outcome == "acceptance":
        state = env.step(jax.random.PRNGKey(1), state, 0, params).state
        action = 0
    else:
        action = 1 if outcome == "rejection" else 2
    state = eqx.tree_at(lambda x: x.physical_step, state, jnp.int32(74))
    result = env.step(jax.random.PRNGKey(2), state, action, params)
    assert result.terminated
    assert result.info["horizon_reached"]
    assert bool(result.truncated) == (outcome == "pending")
    assert bool(result.info["deadline"]) == (outcome == "pending")
    assert float(result.reward) == (1.0 if outcome == "acceptance" else 0.0)
    np.testing.assert_array_equal(result.terminal_observation.remaining, [0])


def test_auto_reset_preserves_accepting_terminal_observation():
    env = AutoResetWrapper(
        ContractWrapper(FixtureWorld(), build_monitor("phi2")), ResetStrategy.FULL
    )
    params = env.default_params
    state, _ = env.reset(jax.random.PRNGKey(0), None, params)
    first = env.step(jax.random.PRNGKey(1), state, 0, params)
    final = env.step(jax.random.PRNGKey(2), first.state, 0, params)
    assert final.terminated and final.reward == 1
    assert int(jnp.argmax(final.terminal_observation.monitor)) == 2
    assert int(jnp.argmax(final.observation.monitor)) == 0
    np.testing.assert_array_equal(final.observation.remaining, [1])
    np.testing.assert_array_equal(final.state.position, [0, 0])


class ObservationValue(eqx.Module):
    """Return explicit fixture values to expose terminal/reset bootstrap errors."""

    def get_value(self, observation):
        return observation


@pytest.mark.parametrize(
    "terminated,truncated,expected",
    [(True, True, 0), (False, True, 7), (False, False, 99)],
)
def test_gae_distinguishes_task_terminal_timeout_and_collection_cut(
    terminated, truncated, expected
):
    ppo = PPO(
        FixedTaskManager(),
        total_timesteps=1,
        num_envs=1,
        num_steps=1,
        num_minibatches=1,
        update_epochs=1,
        gamma=1,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coef=0.05,
        vf_coef=0.5,
        lr=0.0003,
        max_grad_norm=0.5,
        adam_eps=1e-8,
        stagger_initial_episodes=False,
    )
    data = PPOTransition(
        terminated=jnp.array([[terminated]]),
        truncated=jnp.array([[truncated]]),
        action=jnp.zeros((1, 1), dtype=jnp.int32),
        value=jnp.array([[5.0]]),
        reward=jnp.array([[0.0]]),
        log_prob=jnp.zeros((1, 1)),
        obs=jnp.array([[5.0]]),
        terminal_obs=jnp.array([[7.0]]),
        info={},
    )
    _, target = ppo._calculate_gae(data, jnp.array([99.0]), ObservationValue())
    np.testing.assert_allclose(target, [[expected]], rtol=0, atol=1e-6)
