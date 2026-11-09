"""Exercise the actual feedback CLI and refusal boundary with small real files."""

import json
import subprocess
import sys
from pathlib import Path


def test_packet_retains_metrics_and_failures_but_excludes_weights(tmp_path):
    run, report, output = (tmp_path / name for name in ("run", "report", "packet"))
    (run / "tensorboard/seed_0").mkdir(parents=True)
    report.mkdir()
    (run / "tensorboard/seed_0/metrics.jsonl").write_text('{"step":64}\n')
    (run / "weights.eqx").write_bytes(b"must not enter ordinary Git")
    (report / "stderr.txt").write_text("synthetic failure retained")
    trace = tmp_path / "trace.json"
    trace.write_text('{"example":"declared selected trace"}')
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("export_feedback.py")),
            "--run",
            str(run),
            "--report",
            str(report),
            "--output",
            str(output),
            "--trace",
            str(trace),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert (
        output / "run/tensorboard/seed_0/metrics.jsonl"
    ).read_text() == '{"step":64}\n'
    assert (output / "launcher/stderr.txt").read_text() == "synthetic failure retained"
    manifest = json.loads((output / "feedback-manifest.json").read_text())
    assert not manifest["weights_and_replay_included"]
    assert not list(output.rglob("*.eqx"))
    assert len(manifest["files"]) == 3


def test_oversized_packet_refuses_before_creating_output(tmp_path):
    report, output = tmp_path / "report", tmp_path / "packet"
    report.mkdir()
    (report / "stderr.txt").write_text("123456789")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("export_feedback.py")),
            "--run",
            str(tmp_path / "missing_failed_run"),
            "--report",
            str(report),
            "--output",
            str(output),
            "--max-bytes",
            "4",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode != 0
    assert not output.exists()
