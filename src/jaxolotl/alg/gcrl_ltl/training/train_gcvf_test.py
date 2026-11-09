from typing import NamedTuple

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxolotl.alg.gcrl_ltl.training.train_gcvf import (
    GCVFCollectionIncompleteError,
    GCVFDataset,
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


def test_collection_callback_records_unsuccessful_blocks_and_incomplete_seed():
    events = []
    trainer = GCVFTrainer(_config(cap=7, samples=13))

    with pytest.raises(GCVFCollectionIncompleteError):
        trainer.collect_dataset_with_report(
            _Policy(),
            _CollectionEnv(False),
            EnvParams(75),
            jax.random.key(0),
            callback=events.append,
            seed_id=23,
        )

    assert [event.status for event in events] == ["started", "progress", "incomplete"]
    assert {event.seed_id for event in events} == {23}
    assert events[-1].collection.physical_transitions == 6
    assert events[-1].collection.generated_samples == 0
    assert events[-1].retained_samples == 0
    assert events[-1].optimizer_updates == 0
    assert events[-1].counters_complete
    assert events[-1].error is not None


def test_collection_callback_records_admission_failure():
    events = []

    with pytest.raises(ValueError, match="max_physical_transitions"):
        GCVFTrainer(_config(None)).collect_dataset_with_report(
            _Policy(),
            _CollectionEnv(True),
            EnvParams(75),
            jax.random.key(0),
            callback=events.append,
            seed_id=17,
        )

    assert [event.status for event in events] == ["started", "failed"]
    assert events[-1].seed_id == 17
    assert events[-1].error is not None


def test_partial_collection_reports_generated_but_no_retained_dataset():
    events = []
    trainer = GCVFTrainer(_config(6)._replace(num_samples=13))
    with pytest.raises(GCVFCollectionIncompleteError):
        trainer.collect_dataset_with_report(
            _Policy(),
            _CollectionEnv(True),
            EnvParams(75),
            jax.random.key(0),
            callback=events.append,
            seed_id=7,
        )
    assert events[-1].collection.generated_samples == 12
    assert events[-1].retained_samples == 0
    assert events[-1].status == "incomplete"


class _LinearGCVF(eqx.Module):
    weight: jax.Array

    def __call__(self, obs, target):
        return self.weight * obs.features.value + target


class _FailingGCVF(eqx.Module):
    weight: jax.Array

    def __call__(self, obs, target):
        del obs, target
        raise RuntimeError("auxiliary fitting fixture failed")


def test_gcvf_progress_uses_actual_seed_ids_and_does_not_change_fitted_arrays():
    trainer = GCVFTrainer(_config(cap=6))
    initial = _LinearGCVF(jnp.array([0.0, 1.0]))
    events = []
    arguments = (
        _Policy(),
        initial,
        2,
        _CollectionEnv(True),
        EnvParams(75),
        jax.random.key(0),
    )

    logged = trainer.train(*arguments, seed_ids=[7, 11], callback=events.append)
    unlogged = trainer.train(*arguments, seed_ids=[7, 11])

    np.testing.assert_array_equal(logged.weight, unlogged.weight)
    for seed in (7, 11):
        collection = [
            event
            for event in events
            if event.seed_id == seed and event.phase == "collection"
        ]
        fit = [
            event for event in events if event.seed_id == seed and event.phase == "fit"
        ]
        assert collection[-1].status == "completed"
        assert collection[-1].collection.physical_transitions == 6
        assert collection[-1].collection.generated_samples == 12
        assert collection[-1].retained_samples == 3
        assert [event.status for event in fit] == ["started", "progress", "completed"]
        assert fit[-1].optimizer_updates == 3
        assert fit[-1].fit_epoch == 1
        assert np.isfinite(fit[-1].loss)
        assert fit[-1].collection == collection[-1].collection
    assert {event.seed_id for event in events} == {7, 11}


def test_fit_callback_reports_failure_without_inventing_collection_cost():
    events = []
    dataset = GCVFDataset(
        GoalObservation(_Features(jnp.ones(3)), jnp.zeros(3, dtype=jnp.int32)),
        jnp.ones(3, dtype=jnp.int32),
        jnp.ones(3),
    )

    with pytest.raises(RuntimeError, match="auxiliary fitting fixture failed"):
        GCVFTrainer(_config(6)).train_gcvf(
            dataset,
            _FailingGCVF(jnp.asarray(0.0)),
            jax.random.key(0),
            callback=events.append,
            seed_id=31,
        )

    assert [event.status for event in events] == ["started", "failed"]
    assert events[-1].seed_id == 31
    assert events[-1].collection is None
    assert not events[-1].counters_complete
    assert events[-1].optimizer_updates == 0
