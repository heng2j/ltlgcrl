import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from jax.experimental import io_callback
from omegaconf import OmegaConf

from jaxolotl.alg.gcrl_ltl.training.train_gcvf import GCVFCollectionReport, GCVFProgress
from scripts.train import NativeTrainingMetrics, make_callback, native_metric_writers


@pytest.mark.parametrize(
    ("env", "alg", "expected_save_freq"),
    (
        ("conveyor_world", "deep_ltl", 1e5),
        ("letter_world", "struct_ltl", 5e5),
        ("zone_env", "struct_ltl", 5e5),
    ),
)
def test_experiment_overrides_default_save_freq(env, alg, expected_save_freq):
    config_dir = Path(__file__).parents[1] / "conf"

    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        config = compose(config_name="train", overrides=[f"env={env}", f"alg={alg}"])

    assert config.save_freq == expected_save_freq


class _MemoryWriter:
    def __init__(self):
        self.records = []
        self.texts = []

    def write(self, step, scalars, histograms=None):
        self.records.append((step, scalars, histograms))

    def text(self, tag, value, step=0):
        self.texts.append((tag, value, step))

    def flush(self):
        pass


def _metric_config(enabled=True):
    return OmegaConf.create(
        {
            "alg": {"name": "gcrl_ltl"},
            "rl_alg": {
                "_target_": "jaxolotl.rl.ppo.PPO",
                "num_steps": 2,
                "num_envs": 2,
                "update_epochs": 2,
                "num_minibatches": 1,
                "total_timesteps": 100,
            },
            "tensorboard": {"enabled": enabled, "directory": "tensorboard"},
            "curriculum": {"window": 256},
        }
    )


def _metric_chunk(physical=None, *, completed=False, lower=0.0):
    done = np.zeros((1, 2, 2), dtype=bool)
    done[0, -1, 0] = completed
    metric = {
        "done": done,
        "episode_return": done.astype(float),
        "success": done.astype(float),
        "episode_length": np.full(done.shape, 4),
        "curriculum_episode_stage": np.ones(done.shape, dtype=int),
        "diagnostics": {
            "scalars": {"ppo/total_loss": np.asarray([lower + 0.5])},
            "histograms": {
                "ppo/values": {
                    "limits": np.asarray([[lower, lower + 1]]),
                    "counts": np.asarray([[1, 1]]),
                    "min": np.asarray([lower]),
                    "max": np.asarray([lower + 1]),
                    "count": np.asarray([2]),
                    "sum": np.asarray([2 * lower + 1]),
                    "sum_squares": np.asarray([lower**2 + (lower + 1) ** 2]),
                    "finite_count": np.asarray([2]),
                }
            },
        },
    }
    if physical is not None:
        metric["physical_transition_executed"] = np.asarray(physical, dtype=bool)[
            None, ...
        ]
    return metric


def test_native_metrics_order_actual_seeds_physical_steps_and_histogram_bins():
    writers = {7: _MemoryWriter(), 11: _MemoryWriter()}
    recorder = NativeTrainingMetrics(_metric_config(), writers)
    first = _metric_chunk([[1, 0], [1, 1]], lower=0)
    second = _metric_chunk([[0, 1], [1, 1]], completed=True, lower=10)

    recorder.record(second, seed=7, step=8)
    assert not writers[7].records
    recorder.record(first, seed=7, step=4)
    recorder.record(_metric_chunk(), seed=11, step=4)

    assert [row[0] for row in writers[7].records] == [3, 6]
    assert [row[0] for row in writers[11].records] == [4]
    first_record, second_record = writers[7].records
    assert first_record[1]["episode/completed_in_update"] == 0
    assert "episode/success_rate" not in first_record[1]
    assert "episode/return_mean" not in first_record[1]
    assert first_record[1]["curriculum/stage_1/physical_transitions"] == 3
    assert second_record[1]["episode/physical_length_mean"] == 3
    assert second_record[1]["episode/internal_length_mean"] == 4
    assert second_record[1]["collection/internal_decisions"] == 8
    assert second_record[1]["collection/epsilon_decisions"] == 2
    assert second_record[1]["collection/optimizer_updates"] == 4
    np.testing.assert_array_equal(first_record[2]["ppo/values"]["limits"], [0, 1])
    np.testing.assert_array_equal(second_record[2]["ppo/values"]["limits"], [10, 11])


def test_callback_logs_exposure_even_when_no_episode_completes():
    cfg = _metric_config()
    writer = _MemoryWriter()
    recorder = NativeTrainingMetrics(cfg, {9: writer})

    make_callback(cfg, tensorboard=recorder)(_metric_chunk(), None, 9, 4)

    assert writer.records[0][0] == 4
    assert writer.records[0][1]["episode/completed_count"] == 0
    assert writer.records[0][1]["curriculum/stage_1/internal_decisions"] == 4


def test_callback_chunk_writes_each_update_histogram_without_averaging_limits():
    writer = _MemoryWriter()
    recorder = NativeTrainingMetrics(_metric_config(), {7: writer})
    chunk = jax.tree.map(
        lambda first, second: np.concatenate([first, second], axis=0),
        _metric_chunk(lower=0),
        _metric_chunk(lower=10),
    )

    recorder.record(chunk, seed=7, step=8)

    assert [row[0] for row in writer.records] == [4, 8]
    np.testing.assert_array_equal(writer.records[0][2]["ppo/values"]["limits"], [0, 1])
    np.testing.assert_array_equal(
        writer.records[1][2]["ppo/values"]["limits"], [10, 11]
    )


def test_gcvf_collection_and_fit_use_distinct_axis_streams():
    policy, collection, fit = _MemoryWriter(), _MemoryWriter(), _MemoryWriter()
    recorder = NativeTrainingMetrics(
        _metric_config(), {23: policy}, {23: collection}, {23: fit}
    )
    report = GCVFCollectionReport(6, 1, 12, 3, 7)

    recorder.record_gcvf(GCVFProgress(23, "collection", "started"))
    recorder.record_gcvf(
        GCVFProgress(
            23, "collection", "completed", collection=report, retained_samples=3
        )
    )
    recorder.record_gcvf(
        GCVFProgress(23, "fit", "started", collection=report, retained_samples=3)
    )
    recorder.record_gcvf(
        GCVFProgress(
            23,
            "fit",
            "completed",
            collection=report,
            retained_samples=3,
            optimizer_updates=3,
            fit_epoch=1,
            loss=0.5,
        )
    )

    assert not policy.records
    assert [row[0] for row in collection.records] == [0, 6]
    assert [row[0] for row in fit.records] == [0, 3]
    assert fit.records[-1][1]["gcvf/physical_transitions"] == 6
    assert fit.records[-1][1]["gcvf/fit_loss"] == 0.5


def test_disabled_native_tensorboard_creates_no_files(tmp_path):
    with native_metric_writers(_metric_config(False), tmp_path, [7]) as recorder:
        assert recorder is None
    assert not list(tmp_path.iterdir())


def test_unsupported_native_accounting_refuses_before_writing(tmp_path):
    cfg = _metric_config()
    cfg.alg.name = "sem_ltl"
    with (
        pytest.raises(ValueError, match="physical-step accounting"),
        native_metric_writers(cfg, tmp_path, [7]),
    ):
        pass
    assert not list(tmp_path.iterdir())


def test_native_writer_drains_io_callbacks_before_failure_cleanup(tmp_path):
    with (
        pytest.raises(RuntimeError, match="training fixture failed"),
        native_metric_writers(_metric_config(), tmp_path, [7]) as recorder,
    ):

        @jax.jit
        def enqueue():
            io_callback(lambda: recorder.record(_metric_chunk(), 7, 4), None)
            return jnp.asarray(0)

        enqueue()
        raise RuntimeError("training fixture failed")

    rows = [
        json.loads(line)
        for line in (tmp_path / "tensorboard/seed_7/metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    assert rows[-1]["step"] == 4
    assert rows[-1]["scalars"]["collection/physical_transitions"] == 4
    with pytest.raises(RuntimeError, match="closed"):
        recorder.writers[7].write(5, {})
