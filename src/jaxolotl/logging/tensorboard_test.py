"""Verify event contents and failure/undefined handling through TensorBoard's reader."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from jaxolotl.logging.metrics import summarize_histogram
from jaxolotl.logging.tensorboard import MetricWriter


def test_scalar_and_histogram_events_match_readable_records(tmp_path):
    path = tmp_path / "seed_3"
    histogram = jax.jit(summarize_histogram)(jnp.array([-2.0, 0.0, 2.0, jnp.nan]))
    np.testing.assert_array_equal(histogram["count"], 3)
    np.testing.assert_allclose(histogram["sum_squares"], 8, rtol=0, atol=0)
    np.testing.assert_array_equal(histogram["counts"].sum(), 3)
    with MetricWriter(
        path, metadata={"seed": 3, "axis": "physical_transitions"}
    ) as writer:
        writer.write(
            64,
            {"ppo/loss": 1.25, "rate/undefined": None, "ppo/bad_loss": float("nan")},
            {"ppo/values": histogram},
        )
    events = EventAccumulator(str(path), size_guidance={"histograms": 0}).Reload()
    event = events.Scalars("ppo/loss")[0]
    assert event.step == 64 and event.value == 1.25
    assert "rate/undefined" not in events.Tags()["scalars"]
    assert events.Scalars("nonfinite/ppo/bad_loss")[0].value == 1
    saved = events.Histograms("ppo/values")[0].histogram_value
    assert saved.num == 3 and saved.sum_squares == 8
    record = json.loads((path / "metrics.jsonl").read_text())
    assert record["scalars"]["ppo/bad_loss"] is None
    assert record["scalars"]["nonfinite/ppo/bad_loss"] == 1
    assert record["scalar_status"]["ppo/bad_loss"] == "nonfinite"
    assert record["scalar_status"]["rate/undefined"] == "undefined"
    assert record["scalars"]["rate/undefined"] is None
    assert sum(record["histograms"]["ppo/values"]["counts"]) == 3


def test_empty_histogram_and_disabled_writer(tmp_path):
    empty = summarize_histogram(jnp.array([jnp.nan, jnp.inf]))
    with MetricWriter(tmp_path / "enabled") as writer:
        writer.write(0, {}, {"empty": empty})
    events = EventAccumulator(str(tmp_path / "enabled")).Reload()
    assert events.Tags()["histograms"] == []
    assert events.Scalars("empty/nonfinite_count")[0].value == 2
    with MetricWriter(tmp_path / "disabled", enabled=False) as writer:
        writer.write(0, {"unused": 1})
    assert not (tmp_path / "disabled").exists()


def test_close_on_failure_and_step_refusal(tmp_path):
    with (
        pytest.raises(RuntimeError, match="synthetic learner failure"),
        MetricWriter(tmp_path) as writer,
    ):
        writer.write(10, {"last_good": 2})
        with pytest.raises(ValueError, match="decrease"):
            writer.write(9, {"wrong_phase": 2})
        raise RuntimeError("synthetic learner failure")
    events = EventAccumulator(str(tmp_path)).Reload()
    assert events.Scalars("last_good")[0].step == 10


def test_invalid_metadata_fails_before_allocating_event_files(tmp_path):
    directory = tmp_path / "bad_metadata"
    with pytest.raises(ValueError):
        MetricWriter(directory, metadata={"invalid": float("nan")})
    assert not directory.exists()
