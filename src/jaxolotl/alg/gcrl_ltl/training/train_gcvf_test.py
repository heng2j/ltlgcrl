from typing import NamedTuple

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxolotl.alg.gcrl_ltl.training.train_gcvf import (
    GCVFCollectionIncompleteError,
    GCVFTrainer,
    GCVFTrainingConfig,
)
from jaxolotl.alg.gcrl_ltl.wrappers.goal_wrapper import GoalObservation
from jaxolotl.environments.environment import EnvParams, EnvTransition


class _Features(NamedTuple):
    value: jax.Array


class _Policy(eqx.Module):
    def get_action(self, obs):
        return distrax.Categorical(logits=jnp.zeros((obs.goal.shape[0], 4)))

    def get_value(self, obs):
        return obs.features.value.astype(jnp.float32) + 10 * obs.goal


class _CollectionEnv(eqx.Module):
    successful: bool
    num_envs: int = 2
    propositions: tuple[str, ...] = ("a", "b", "c")

    def reset(self, key, state, params, options):
        del key, state, params, options
        state = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        return state, self._observation(state)

    def step(self, key, state, action, params):
        del key, action, params
        state = state + 1
        observation = self._observation(state)
        return EnvTransition(
            state=state,
            observation=observation,
            reward=jnp.full((self.num_envs,), float(self.successful)),
            terminated=jnp.full((self.num_envs,), self.successful),
            truncated=jnp.zeros((self.num_envs,), dtype=bool),
            terminal_observation=observation,
            propositions=jnp.zeros((self.num_envs, 3), dtype=jnp.int32),
            info={},
        )

    def _observation(self, state):
        return GoalObservation(
            features=_Features(state), goal=jnp.zeros((self.num_envs,), dtype=jnp.int32)
        )


def _config(cap, samples=3):
    return GCVFTrainingConfig(
        num_samples=samples,
        batch_size=1,
        lr=0.001,
        epochs=1,
        num_envs=2,
        steps_per_env=3,
        max_physical_transitions=cap,
    )


@pytest.mark.parametrize("cap", [None, 0, -1, True, 1.5])
def test_collection_requires_explicit_positive_integer_cap(cap):
    trainer = GCVFTrainer(_config(cap))

    with pytest.raises(ValueError, match="max_physical_transitions"):
        trainer.collect_dataset_with_report(
            _Policy(), _CollectionEnv(True), EnvParams(75), jax.random.key(0)
        )


@pytest.mark.parametrize("successful, expected_samples", [(False, 0), (True, 12)])
def test_collection_failure_counts_all_blocks_without_exceeding_cap(
    successful, expected_samples
):
    trainer = GCVFTrainer(_config(cap=7, samples=13))

    with pytest.raises(GCVFCollectionIncompleteError) as error:
        trainer.collect_dataset_with_report(
            _Policy(), _CollectionEnv(successful), EnvParams(75), jax.random.key(0)
        )

    report = error.value.report
    assert report.physical_transitions == 6
    assert report.collection_iterations == 1
    assert report.generated_samples == expected_samples
    assert report.requested_samples == 13
    assert report.max_physical_transitions == 7
    assert not report.complete


def test_collection_refuses_first_block_larger_than_cap():
    trainer = GCVFTrainer(_config(cap=5))

    with pytest.raises(GCVFCollectionIncompleteError) as error:
        trainer.collect_dataset_with_report(
            _Policy(), _CollectionEnv(True), EnvParams(75), jax.random.key(0)
        )

    assert error.value.report.physical_transitions == 0
    assert error.value.report.collection_iterations == 0


def test_collection_preserves_native_labels_and_counts_discarded_sample_prefix():
    trainer = GCVFTrainer(_config(cap=6))

    result = trainer.collect_dataset_with_report(
        _Policy(), _CollectionEnv(True), EnvParams(75), jax.random.key(0)
    )

    assert result.report.complete
    assert result.report.physical_transitions == 6
    assert result.report.generated_samples == 12
    assert result.dataset.values.shape == (3,)
    np.testing.assert_array_equal(result.dataset.obsv.goal, [0, 0, 0])
    np.testing.assert_array_equal(result.dataset.target_goals, [1, 2, 1])
    # Labels come from the frozen primitive critic at stored terminal frames,
    # not return estimates or an extra physical collection for each target.
    np.testing.assert_array_equal(result.dataset.values, [11.0, 21.0, 12.0])
