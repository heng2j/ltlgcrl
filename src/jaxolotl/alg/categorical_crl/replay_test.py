"""Protect terminal pairs, padding boundaries, sampling weights, and continuation."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from jaxolotl.alg.categorical_crl.replay import (
    Episode,
    FullEpisodeReplay,
    future_goal_probabilities,
)


def _episode(episode_id=0, monitors=(0, 1, 2), marker=1):
    """Use a synthetic four-state encoding, not production monitor state numbers."""
    return Episode(
        "fixture-contract",
        "table-hash",
        np.full((len(monitors), 1, 1, 1), marker, dtype=np.int32),
        np.asarray(monitors, dtype=np.int32),
        np.zeros(len(monitors) - 1, dtype=np.int32),
        "accepted",
        episode_id,
    )


def _replay(capacity=8, prefill=1):
    return FullEpisodeReplay(
        "fixture-contract",
        "table-hash",
        4,
        capacity=capacity,
        prefill=prefill,
        grid_shape=(1, 1, 1),
    )


def test_future_distribution_includes_terminal_and_small_self_weight():
    np.testing.assert_allclose(
        future_goal_probabilities(2, 0),
        np.array([1e-5, 0.99, 0.9801]) / 1.97011,
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        future_goal_probabilities(2, 1),
        np.array([0.0, 1e-5, 0.99]) / 0.99001,
        rtol=0,
        atol=1e-14,
    )
    assert 0 < future_goal_probabilities(2, 0)[0] < 1e-5
    with pytest.raises(ValueError, match="real action"):
        future_goal_probabilities(2, 2)


def test_twenty_step_terminal_goal_mass_is_not_acceptance_probability():
    mass = future_goal_probabilities(20, 0)[-1]
    assert 0.04536 < mass < 0.04538
    assert mass < 0.5 * future_goal_probabilities(1, 0)[-1]


def test_terminal_pairs_and_episode_reset_isolation():
    replay = _replay()
    replay.add(_episode(0, monitors=(0, 1, 2), marker=7))
    replay.add(replace(_episode(1, monitors=(0, 3), marker=9), stop_reason="rejected"))
    batch = replay.sample(1024, np.random.default_rng(4))
    ids = np.asarray(batch.episode_ids)
    anchors = np.asarray(batch.anchor_indices)
    goals = np.asarray(batch.goal_indices)
    labels = np.asarray(batch.goals).argmax(axis=1)
    # The final action is retained and reaches the actual accepting frame.
    final_accepting_actions = (ids == 0) & (anchors == 1)
    assert final_accepting_actions.any()
    np.testing.assert_array_equal(
        labels[final_accepting_actions & ~np.asarray(batch.self_pair)], 2
    )
    np.testing.assert_array_equal(np.asarray(batch.state.grid)[ids == 0], 7)
    np.testing.assert_array_equal(np.asarray(batch.state.grid)[ids == 1], 9)
    assert np.isin(labels[ids == 0], [0, 1, 2]).all()
    assert np.isin(labels[ids == 1], [0, 3]).all()
    assert (goals >= anchors).all()
    assert (anchors[ids == 0] < 2).all()
    assert (anchors[ids == 1] == 0).all()
    # Two records versus one gives about 2:1 mass, rather than uniform episodes.
    assert 0.60 < np.mean(ids == 0) < 0.73


def test_padding_is_removed_and_admitted_data_is_owned():
    replay = _replay()
    grids = np.array([2, 2, 2, -999, -999], dtype=np.int32).reshape(5, 1, 1, 1)
    episode = replace(
        _episode(),
        grid=grids,
        monitor_ids=np.array([0, 1, 2, 999, 999]),
        actions=np.array([0, 1, 999, 999]),
        frame_valid=np.array([True, True, True, False, False]),
        action_valid=np.array([True, True, False, False]),
    )
    replay.add(episode)
    grids[:] = 123
    batch = replay.sample(32, np.random.default_rng(2))
    assert len(replay) == 2
    np.testing.assert_array_equal(batch.state.grid, 2)
    assert np.max(batch.goal_indices) <= 2
    assert np.max(batch.actions) <= 1


@pytest.mark.parametrize(
    "change",
    [
        {"contract_id": "phi1"},
        {"monitor_hash": "different-encoding"},
        {"grid": np.zeros((2, 1, 1, 1)), "monitor_ids": np.array([0, 1])},
        {"stop_reason": "deadline"},
        {"actions": np.array([0.0, 1.0])},
        {"monitor_ids": np.array([0, 1, 4])},
        {
            "frame_valid": np.array([True, False, True]),
            "action_valid": np.array([True, True]),
        },
    ],
)
def test_invalid_episode_is_refused_without_modifying_replay(change):
    replay = _replay()
    with pytest.raises(ValueError):
        replay.add(replace(_episode(), **change))
    assert len(replay) == 0


def test_whole_episode_fifo_counts_only_real_action_records():
    replay = _replay(capacity=3, prefill=2)
    replay.add(_episode(0))
    replay.add(_episode(1))
    assert len(replay) == 2  # Old episode removed whole, not split at the cap.
    np.testing.assert_array_equal(
        replay.sample(16, np.random.default_rng(1)).episode_ids, 1
    )
    assert replay.ready


def test_checkpoint_restores_exact_next_sample_and_future_fifo(tmp_path):
    replay = _replay(capacity=5)
    replay.add(_episode(0))
    replay.add(_episode(1, monitors=(0, 3), marker=4))
    rng = np.random.default_rng(9)
    replay.sample(11, rng)
    checkpoint = tmp_path / "replay.npz"
    replay.save(checkpoint, rng)
    restored, restored_rng = FullEpisodeReplay.load(checkpoint)
    expected = replay.sample(32, rng)
    actual = restored.sample(32, restored_rng)
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        np.testing.assert_array_equal(left, right)
    restored.add(_episode(2))
    assert len(restored) == 5
    with pytest.raises(ValueError, match="episode_id"):
        restored.add(_episode(2))
