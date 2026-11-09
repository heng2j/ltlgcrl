"""Numerical diagnostics and same-key PPO update parity on a tiny array fixture."""

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaxolotl.environments.environment import EnvTransition
from jaxolotl.eqx_utils.training import TrainState
from jaxolotl.rl.ppo import PPO, PPOTransition


class _NoCurriculum(eqx.Module):
    def update_progress(self, state, env_state, done, info, key):
        del done, info, key
        return state, env_state


def _ppo(record_diagnostics=False):
    return PPO(
        _NoCurriculum(),
        total_timesteps=6,
        num_envs=2,
        num_steps=3,
        num_minibatches=3,
        update_epochs=2,
        gamma=0.9,
        gae_lambda=0.8,
        clip_eps=0.2,
        ent_coef=0.05,
        vf_coef=0.5,
        lr=1e-3,
        max_grad_norm=0.5,
        adam_eps=1e-8,
        record_diagnostics=record_diagnostics,
    )


class _FixedDistribution:
    def __init__(self, log_probabilities):
        self.log_probabilities = log_probabilities

    def log_prob(self, action):
        del action
        return self.log_probabilities

    def entropy(self):
        return jnp.array([0.2, 0.4, 0.6])


class _FixedModel:
    def __call__(self, observation):
        del observation
        return (
            _FixedDistribution(-jnp.ones(3) + jnp.log(jnp.array([0.5, 1.0, 2.0]))),
            jnp.array([1.5, 2.0, 2.5]),
        )


def test_diagnostics_match_known_ratios_clipping_and_losses():
    zeros = jnp.zeros(3)
    trajectory = PPOTransition(
        terminated=jnp.zeros(3, dtype=bool),
        truncated=jnp.zeros(3, dtype=bool),
        action=jnp.zeros(3, dtype=jnp.int32),
        value=jnp.array([1.0, 2.0, 3.0]),
        reward=zeros,
        log_prob=-jnp.ones(3),
        obs=zeros,
        terminal_obs=zeros,
        info={},
    )
    arguments = (
        _FixedModel(),
        trajectory,
        jnp.array([-1.0, 0.0, 1.0]),
        jnp.array([0.0, 2.0, 4.0]),
        jnp.asarray(0.05),
    )
    total, metrics = _ppo(True)._loss_fn(*arguments)
    legacy_total, legacy_components = _ppo()._loss_fn(*arguments)

    # Ratios .5, 1, 2 give KL=(.5)/3 and two clipped samples. Value
    # errors are 1.5, 0, -1.5, larger than the clipped value errors.
    expected_actor = -0.4 / (3 * (np.sqrt(2 / 3) + 1e-8))
    expected_value = 0.75
    expected_entropy = 0.4
    expected_total = expected_actor + 0.5 * expected_value - 0.05 * expected_entropy
    expected = {
        "ppo/actor_loss": expected_actor,
        "ppo/value_loss": expected_value,
        "ppo/entropy": expected_entropy,
        "ppo/total_loss": expected_total,
        "ppo/approximate_kl": 1 / 6,
        "ppo/clip_fraction": 2 / 3,
    }
    for name, value in expected.items():
        np.testing.assert_allclose(metrics[name], value, rtol=0, atol=2e-7)
    np.testing.assert_array_equal(total, legacy_total)
    assert isinstance(legacy_components, tuple)
    assert len(legacy_components) == 3
    np.testing.assert_allclose(
        legacy_components,
        [expected_value, expected_actor, expected_entropy],
        rtol=0,
        atol=2e-7,
    )


class _ArrayModel(eqx.Module):
    actor_weight: jax.Array
    actor_bias: jax.Array
    value_weight: jax.Array
    value_bias: jax.Array

    def __call__(self, observation):
        logits = observation[:, None] * self.actor_weight + self.actor_bias
        return distrax.Categorical(logits=logits), self.get_value(observation)

    def get_value(self, observation):
        return self.value_weight * observation + self.value_bias


class _ArrayEnv(eqx.Module):
    """Two-action scalar fixture; reset after three real transitions."""

    def step(self, key, state, action, params):
        del key, params
        next_state = state + 1
        done = next_state >= 3
        terminal = next_state.astype(jnp.float32) + 0.1 * action
        reward = 5 * (action == 1).astype(jnp.float32) + 1.25 * next_state
        return EnvTransition(
            state=jnp.where(done, 0, next_state),
            observation=jnp.where(done, 0.0, terminal),
            reward=reward,
            terminated=done,
            truncated=jnp.zeros_like(done),
            terminal_observation=terminal,
            propositions=jnp.zeros((state.shape[0], 1), dtype=jnp.int32),
            info={"done": done, "action": action, "terminal": terminal},
        )


def _gradient_audit():
    """Observe raw optimizer inputs without changing the supplied gradients."""

    def initialize(params):
        del params
        return jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0)

    def update(gradients, state, params=None):
        del params
        total, maximum, count = state
        norm = jnp.sqrt(sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(gradients)))
        return gradients, (total + norm, jnp.maximum(maximum, norm), count + 1)

    return optax.GradientTransformation(initialize, update)


def test_diagnostics_preserve_same_key_updates_and_original_rollout_histograms():
    model = _ArrayModel(
        jnp.array([-0.1, 0.2]),
        jnp.array([0.15, -0.05]),
        jnp.asarray(0.3),
        jnp.asarray(-0.2),
    )
    optimizer = optax.chain(
        _gradient_audit(), optax.clip_by_global_norm(0.5), optax.adam(1e-3, eps=1e-8)
    )
    initial = TrainState.create(model, optimizer)
    observation = jnp.array([0.0, 1.0])
    environment_state = jnp.array([0, 1], dtype=jnp.int32)
    key = jax.random.key(19)

    @eqx.filter_jit
    def one_update(algorithm, state):
        return algorithm._train_step(
            state,
            optimizer,
            observation,
            _ArrayEnv(),
            environment_state,
            None,
            jnp.asarray(0, dtype=jnp.int32),
            key=key,
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    # Exactly two tiny fixture rollouts: one with diagnostics disabled, one enabled.
    disabled = one_update(_ppo(False), initial)
    enabled = one_update(_ppo(True), initial)
    for old, new in zip(
        jax.tree.leaves(disabled[:4]), jax.tree.leaves(enabled[:4]), strict=True
    ):
        if eqx.is_inexact_array(old):
            np.testing.assert_allclose(old, new, rtol=1e-6, atol=1e-7)
        else:
            np.testing.assert_array_equal(old, new)
    assert "diagnostics" not in disabled[4]
    for name, values in disabled[4].items():
        np.testing.assert_array_equal(values, enabled[4][name])
    assert any(
        np.any(np.asarray(before) != np.asarray(after))
        for before, after in zip(
            jax.tree.leaves(initial.model),
            jax.tree.leaves(enabled[0].model),
            strict=True,
        )
    )

    diagnostics = enabled[4]["diagnostics"]
    scalars = diagnostics["scalars"]
    assert all(value.shape == () for value in scalars.values())
    assert all(np.isfinite(value) for value in scalars.values())
    assert bool(scalars["ppo/gradients_finite"])
    norm_sum, maximum_norm, update_count = enabled[0].opt_state[0]
    assert int(update_count) == 6  # Two epochs times three equal-sized minibatches.
    assert float(maximum_norm) > 0.5  # The fixture distinguishes pre/post clipping.
    np.testing.assert_allclose(
        scalars["ppo/gradient_norm_pre_clip"],
        norm_sum / update_count,
        rtol=1e-6,
        atol=1e-7,
    )
    assert 0 <= float(scalars["ppo/clip_fraction"]) <= 1
    histograms = diagnostics["histograms"]
    assert set(histograms) == {
        "ppo/rollout_values",
        "ppo/rollout_targets",
        "ppo/rollout_advantages",
    }
    for summary in histograms.values():
        assert summary["limits"].shape == summary["counts"].shape == (32,)
        assert float(summary["count"]) == 6  # Original samples, not 12 epoch reuses.
        assert float(summary["finite_count"]) == 6
        assert float(jnp.sum(summary["counts"])) == 6

    # Reconstruct only the fixture's pre-action observations from recorded
    # transitions; these are independent of the histogram implementation.
    current_observation = np.asarray(observation)
    rollout_values = []
    for done, terminal in zip(
        disabled[4]["done"], disabled[4]["terminal"], strict=True
    ):
        rollout_values.append(0.3 * current_observation - 0.2)
        current_observation = np.where(done, 0.0, terminal)
    rollout_values = np.stack(rollout_values)
    np.testing.assert_allclose(
        histograms["ppo/rollout_values"]["sum"],
        rollout_values.sum(),
        rtol=0,
        atol=1e-6,
    )
    raw_advantages = histograms["ppo/rollout_advantages"]
    assert float(raw_advantages["sum"]) > 1.0  # Normalized advantages sum to ~zero.
    np.testing.assert_allclose(
        histograms["ppo/rollout_targets"]["sum"],
        raw_advantages["sum"] + histograms["ppo/rollout_values"]["sum"],
        rtol=1e-6,
        atol=1e-6,
    )
