"""Real-process failure reports and phase watchdog checks, without JAX imports."""

import json
import subprocess
import sys
from pathlib import Path


def _launch(tmp_path, code):
    report = tmp_path / "report"
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("launch.py")),
            "--report",
            str(report),
            "--timeout",
            "10",
            "--",
            sys.executable,
            "-c",
            code,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return process, report, json.loads((report / "report.json").read_text())


def test_report_survives_learner_import_failure(tmp_path):
    process, directory, report = _launch(
        tmp_path, "import missing_contract_control_fixture_module"
    )
    assert process.returncode != 0
    assert report["status"] == "failed"
    assert "ModuleNotFoundError" in (directory / "stderr.txt").read_text()
    assert (directory / "invocation.json").is_file()
    assert "source_sha256" in report["source"]


def test_phase_limit_preempts_larger_outer_budget(tmp_path):
    code = (
        "import json,os,time; from pathlib import Path; "
        "Path(os.environ['CONTRACT_CONTROL_PHASE_FILE']).write_text(json.dumps("
        "{'phase':'training','started_monotonic':time.monotonic(),'timeout_seconds':0.1})); "
        "time.sleep(4)"
    )
    process, _, report = _launch(tmp_path, code)
    assert process.returncode == 124
    assert report["status"] == "phase_time_limit"
    assert report["limited_phase"]["phase"] == "training"
    assert report["wall_seconds"] < 4
