"""TensorBoard event files and JSONL records from the same local metric payload.

TensorBoardX writes standard event files without installing TensorFlow or PyTorch.
Writers live on the host, outside transformed learner functions. The JSONL record
is flushed at each write; event files flush periodically and when closed.
"""

import json
import math
import threading
import time
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import numpy as np


def _number(value: object) -> float:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in "biuf":
        raise ValueError("Metrics must be real numeric scalars")
    return float(array)


def _prepare_record(step, scalars, histograms, timestamp):
    """Sanitize once so the event and readable sinks describe the same values."""
    record = {
        "step": step,
        "wall_time": timestamp,
        "scalars": {},
        "histograms": {},
        "scalar_status": {},
        "histogram_status": {},
    }
    for tag, raw in scalars.items():
        defined = scalars.get(f"{tag}_defined", True)
        if raw is None or not bool(defined):
            record["scalars"][tag] = None
            record["scalar_status"][tag] = "undefined"
            continue
        value = _number(raw)
        finite = math.isfinite(value) and abs(value) <= np.finfo(np.float32).max
        record["scalars"][tag] = value if finite else None
        record["scalar_status"][tag] = "finite" if finite else "nonfinite"
        if not finite:
            record["scalars"][f"nonfinite/{tag}"] = 1
    for tag, raw in (histograms or {}).items():
        summary = {key: np.asarray(value).tolist() for key, value in raw.items()}
        count = _number(raw["count"])
        total = _number(raw.get("total_count", count))
        record["scalars"][f"{tag}/finite_count"] = count
        record["scalars"][f"{tag}/nonfinite_count"] = total - count
        finite = all(np.isfinite(np.asarray(value)).all() for value in summary.values())
        if finite:
            record["histograms"][tag] = summary
            record["histogram_status"][tag] = "finite" if count else "empty"
        else:
            record["histograms"][tag] = None
            record["histogram_status"][tag] = "nonfinite_summary"
            record["scalars"][f"nonfinite/{tag}/summary"] = 1
    return record


class MetricWriter:
    """One run/seed/phase's monotonically stepped local diagnostics.

    Args:
        directory: Event and readable metrics directory. Separate seeds and
            phases with different step units must use separate directories.
        enabled: False creates no files and does not import TensorBoardX.
        metadata: Small JSON-compatible run/axis description, never environment
            variables or credentials. Saved as metadata.json and TensorBoard text.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        enabled: bool = True,
        metadata: Mapping | None = None,
    ):
        self.enabled = enabled
        self.directory = Path(directory)
        self._lock = threading.RLock()
        self._closed = False
        self._step = -1
        self._writer = self._stream = None
        if not enabled:
            return
        from tensorboardX import SummaryWriter  # noqa: PLC0415 — optional host IO.

        metadata_text = (
            None
            if metadata is None
            else json.dumps(dict(metadata), indent=2, sort_keys=True, allow_nan=False)
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            self._writer = SummaryWriter(logdir=str(self.directory), flush_secs=10)
            self._stream = (self.directory / "metrics.jsonl").open(
                "a", encoding="utf-8"
            )
            if metadata_text is not None:
                (self.directory / "metadata.json").write_text(
                    metadata_text + "\n", encoding="utf-8"
                )
                self.text("run/metadata", metadata_text)
        except BaseException:
            self.close()
            raise

    def write(
        self,
        step: int,
        scalars: Mapping[str, object],
        histograms: Mapping[str, Mapping] | None = None,
    ) -> None:
        """Write scalar values and reduced histograms with an explicit step unit.

        Undefined values (None) and nonfinite scalars remain null in JSONL and
        do not become fabricated zero-valued events. Nonfinite scalars also emit
        a ``nonfinite/<tag>`` indicator. Histograms contain finite samples only.
        """
        if not self.enabled:
            return
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
            raise ValueError("Metric step must be a nonnegative integer")
        step = int(step)
        with self._lock:
            if self._closed:
                raise RuntimeError("Metric writer is closed")
            if step < self._step:
                raise ValueError(
                    "Metric steps must not decrease; use a separate phase writer"
                )
            timestamp = time.time()
            record = _prepare_record(step, scalars, histograms, timestamp)
            encoded = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            for tag, value in record["scalars"].items():
                if value is not None:
                    self._writer.add_scalar(tag, value, step, walltime=timestamp)
            for tag, histogram in record["histograms"].items():
                if histogram is not None and histogram["count"]:
                    self._writer.add_histogram_raw(
                        tag,
                        min=histogram["min"],
                        max=histogram["max"],
                        num=histogram["count"],
                        sum=histogram["sum"],
                        sum_squares=histogram["sum_squares"],
                        bucket_limits=histogram["limits"],
                        bucket_counts=histogram["counts"],
                        global_step=step,
                        walltime=timestamp,
                    )
            self._stream.write(encoded)
            self._stream.flush()
            self._step = step

    def text(self, tag: str, value: str, step: int = 0) -> None:
        """Attach a run description or explicit availability note to event files."""
        if self.enabled:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Metric writer is closed")
                self._writer.add_text(tag, value, global_step=step)

    def flush(self) -> None:
        """Flush both sinks at a deliberate host boundary."""
        if self.enabled and not self._closed:
            with self._lock:
                self._stream.flush()
                self._writer.flush()

    def close(self) -> None:
        """Flush/close files; repeated close is harmless."""
        with self._lock:
            if not self._closed:
                try:
                    if self.enabled and self._writer is not None:
                        self._writer.close()
                finally:
                    if self._stream is not None:
                        self._stream.close()
                    self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
