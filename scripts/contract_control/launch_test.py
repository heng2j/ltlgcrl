"""Real-process failure reports and phase watchdog checks, without JAX imports."""

import json
import subprocess
import sys
from pathlib import Path


def _launch(tmp_path, code, *options):
    report = tmp_path / "report"
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("launch.py")),
            "--report",
            str(report),
            "--timeout",
            "10",
            *options,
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
    assert (directory / "README.md").is_file()
    assert (directory / "episodes.jsonl").read_text() == ""
    assert (
        json.loads((directory / "summary.json").read_text())["command_status"]
        == "failed"
    )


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


def test_success_captures_declared_run_without_copying_weights(tmp_path):
    run = tmp_path / "raw"
    code = (
        "import os,json; from pathlib import Path; "
        f"p=Path({str(run)!r}); p.mkdir(); "
        "(p/'updates.jsonl').write_text('{\"update\":1,\"physical_transitions\":64}\\n'); "
        "(p/'weights.eqx').write_bytes(b'not a report artifact'); "
        "print('completed fixture'); "
        "assert os.environ['CONTRACT_CONTROL_REPORT_DIRECTORY']"
    )
    process, directory, report = _launch(
        tmp_path, code, "--run", str(run), "--purpose", "Check automatic capture"
    )
    assert process.returncode == 0, process.stderr
    assert report["status"] == "completed"
    assert (
        json.loads((directory / "updates.jsonl").read_text())["physical_transitions"]
        == 64
    )
    assert "completed fixture" in (directory / "stdout.txt").read_text()
    assert "Check automatic capture" in (directory / "README.md").read_text()
    assert not list(directory.rglob("*.eqx"))


def test_malformed_phase_record_stops_child_and_retains_report(tmp_path):
    code = (
        "import os,time; from pathlib import Path; "
        "Path(os.environ['CONTRACT_CONTROL_PHASE_FILE']).write_text('{bad'); "
        "time.sleep(4)"
    )
    process, _, report = _launch(tmp_path, code)
    assert process.returncode != 0
    assert report["status"] == "watchdog_failed"
    assert report["wall_seconds"] < 4


def test_launch_failure_also_generates_canonical_files(tmp_path):
    directory = tmp_path / "failed-launch"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("launch.py")),
            "--report",
            str(directory),
            "--timeout",
            "5",
            "--",
            str(tmp_path / "nonexistent-python"),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert (
        json.loads((directory / "report.json").read_text())["status"] == "launch_failed"
    )
    for name in (
        "README.md",
        "manifest.json",
        "environment.json",
        "updates.jsonl",
        "episodes.jsonl",
        "summary.json",
        "artifact-manifest.json",
        "stdout.txt",
        "stderr.txt",
    ):
        assert (directory / name).is_file(), name


def test_specialist_output_is_inferred_relative_to_child_cwd(tmp_path):
    cli = tmp_path / "scripts/contract_control/main.py"
    cli.parent.mkdir(parents=True)
    cli.write_text(
        "import sys; from pathlib import Path\n"
        "p=Path(sys.argv[sys.argv.index('--output')+1]); p.mkdir(parents=True)\n"
        "(p/'updates.jsonl').write_text('{\"physical_transitions\":16}\\n')\n"
    )
    directory = tmp_path / "reports/fixture"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("launch.py")),
            "--report",
            str(directory),
            "--cwd",
            str(tmp_path),
            "--timeout",
            "5",
            "--",
            sys.executable,
            "scripts/contract_control/main.py",
            "train-ppo",
            "--output",
            "runs/fixture",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (
        json.loads((directory / "updates.jsonl").read_text())["physical_transitions"]
        == 16
    )
    invocation = json.loads((directory / "invocation.json").read_text())
    assert invocation["run_directory"] == str(tmp_path / "runs/fixture")


def test_wall_limit_retains_the_report_without_a_phase_record(tmp_path):
    process, directory, report = _launch(
        tmp_path, "import time; time.sleep(4)", "--timeout", "0.3"
    )
    assert process.returncode == 124
    assert report["status"] == "wall_time_limit"
    assert (directory / "artifact-manifest.json").is_file()


def test_capture_limit_is_actionable_without_relabeling_child_success(tmp_path):
    run = tmp_path / "raw"
    run.mkdir()
    (run / "updates.jsonl").write_text('{"update":1}\n')
    process, _, report = _launch(
        tmp_path, "pass", "--run", str(run), "--max-report-bytes", "1"
    )
    assert process.returncode == 1
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["launcher_exit_code"] == 1
    assert report["artifact_capture"]["status"] == "partial"


def test_preexisting_evaluation_output_cannot_be_attributed_to_new_attempt(tmp_path):
    cli = tmp_path / "scripts/contract_control/main.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("from pathlib import Path; Path('unexpected_execution').touch()")
    trace = tmp_path / "existing.json"
    trace.write_text('{"old":"evidence"}')
    directory = tmp_path / "reports/new-attempt"
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("launch.py")),
            "--report",
            str(directory),
            "--cwd",
            str(tmp_path),
            "--timeout",
            "5",
            "--",
            sys.executable,
            "scripts/contract_control/main.py",
            "evaluate",
            "--output",
            "existing.json",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert process.returncode == 2
    report = json.loads((directory / "report.json").read_text())
    assert report["status"] == "input_refused"
    assert report["preexisting_traces"] == [str(trace)]
    assert not (tmp_path / "unexpected_execution").exists()
    assert json.loads(trace.read_text()) == {"old": "evidence"}
