"""Run one bounded command and retain a report even if learner imports fail.

This outer launcher uses only the standard library. It does not schedule jobs,
retry failures, transfer artifacts, or enable remote logging.
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .reporting import finalize_report, initialize_report
else:
    from reporting import finalize_report, initialize_report


def _source_paths(
    command: list[str], cwd: Path, run: Path | None, traces: list[Path]
) -> tuple[Path | None, list[Path], list[Path]]:
    """Resolve explicit sources, inferring outputs only for the specialist CLI."""

    def resolved(path: Path) -> Path:
        return Path(os.path.abspath(cwd / path))

    def option(name: str) -> str | None:
        for index, value in enumerate(command):
            if value == name and index + 1 < len(command):
                return command[index + 1]
            if value.startswith(name + "="):
                return value.split("=", 1)[1]
        return None

    specialist = any(
        Path(value).as_posix().endswith("scripts/contract_control/main.py")
        for value in command
    )
    output = option("--output") if specialist else None
    if run is None and "train-ppo" in command and output:
        run = Path(output)
    if "evaluate" in command and output:
        traces = [*traces, Path(output)]
    owned = (
        [resolved(Path(output))]
        if output and ("train-ppo" in command or "evaluate" in command)
        else []
    )
    return (
        resolved(run) if run is not None else None,
        list(dict.fromkeys(resolved(path) for path in traces)),
        owned,
    )


def source_identity(root: Path) -> dict:
    """Record the Git revision and a digest of tracked/untracked source inputs."""

    def git(*args: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return "unavailable"
        return result.stdout.strip() if result.returncode == 0 else "unavailable"

    names = git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
    digest = hashlib.sha256()
    for name in sorted(set(names)):
        path = root / name
        if path.is_file() and (
            path.suffix in {".py", ".toml", ".yaml", ".yml"}
            or (name.startswith("conf/") and path.suffix == ".json")
            or name in {"pixi.lock", "AGENTS.md"}
        ):
            digest.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return {
        "commit": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "source_sha256": digest.hexdigest(),
    }


def _expired_phase(phase_file: Path, now: float) -> dict | None:
    """Read the learner's atomically published phase limit without importing it."""
    if not phase_file.exists():
        return None
    phase = json.loads(phase_file.read_text())
    if now - phase["started_monotonic"] >= phase["timeout_seconds"]:
        return phase
    return None


def _stop_child(process: subprocess.Popen, *, force: bool = False) -> None:
    """Stop and reap the process group, allowing five seconds for writer cleanup."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _execute(
    process: subprocess.Popen, report: dict, phase_file: Path, started: float
) -> int:
    """Wait for the actual child and enforce the declared wall and phase limits."""
    command, timeout = report["command"], report["timeout_seconds"]
    try:
        while True:
            now = time.monotonic()
            if now - started >= timeout:
                raise subprocess.TimeoutExpired(command, timeout)
            if phase := _expired_phase(phase_file, now):
                report["limited_phase"] = phase
                raise subprocess.TimeoutExpired(command, phase["timeout_seconds"])
            try:
                code = process.wait(timeout=min(0.5, timeout - (now - started)))
            except subprocess.TimeoutExpired:
                continue
            report["status"] = "completed" if code == 0 else "failed"
            finished = time.monotonic()
            if phase := _expired_phase(phase_file, finished):
                report.update(status="phase_time_limit", limited_phase=phase)
                code = 124
            if finished - started >= timeout:
                report["status"] = "wall_time_limit"
                code = 124
            return code
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        _stop_child(process)
        if isinstance(error, KeyboardInterrupt):
            report["status"] = "interrupted"
            return 130
        report["status"] = (
            "phase_time_limit" if "limited_phase" in report else "wall_time_limit"
        )
        return 124
    except (OSError, ValueError, KeyError, TypeError) as error:
        # A broken phase record must not leave an unbounded child behind.
        _stop_child(process, force=True)
        report.update(status="watchdog_failed", error=str(error))
        return 1


def main() -> int:  # noqa: PLR0915 — report bootstrap and finalization stay ordered.
    """Execute the supplied argv with a wall-clock limit and unique report path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, help="Raw learner directory to capture")
    parser.add_argument("--trace", type=Path, action="append", default=[])
    parser.add_argument("--purpose", default="Operator has not supplied a purpose.")
    parser.add_argument("--max-report-bytes", type=int, default=32 * 2**20)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 0 < args.timeout < float("inf"):
        parser.error("a command and finite positive timeout are required")
    if args.max_report_bytes <= 0:
        parser.error("--max-report-bytes must be positive")
    args.cwd = args.cwd.resolve()
    run, traces, owned_outputs = _source_paths(command, args.cwd, args.run, args.trace)
    preexisting_outputs = [str(path) for path in owned_outputs if path.exists()]
    report_path = args.report.resolve()
    if run is not None and (
        report_path.is_relative_to(run.resolve())
        or run.resolve().is_relative_to(report_path)
    ):
        parser.error("report and raw run directories must be separate")
    args.report.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "command": command,
        "cwd": str(args.cwd.resolve()),
        "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "timeout_seconds": args.timeout,
        "host": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "launcher_python": sys.version,
        "source": source_identity(args.cwd),
        "run_id": args.report.name,
        "run_directory": str(run) if run is not None else None,
        "requested_traces": [str(path) for path in traces],
        "preexisting_traces": [str(path) for path in traces if path.exists()],
        "raw_run_preexisting": run is not None and run.exists(),
        "preexisting_outputs": preexisting_outputs,
        "status": "running",
    }
    started = time.monotonic()
    invocation = args.report.resolve() / "invocation.json"
    invocation.write_text(json.dumps(report, indent=2) + "\n")
    initialize_report(args.report, invocation=report, purpose=args.purpose)
    environment = os.environ.copy()
    environment["CONTRACT_CONTROL_INVOCATION"] = str(invocation)
    phase_file = args.report.resolve() / "phase.json"
    environment["CONTRACT_CONTROL_PHASE_FILE"] = str(phase_file)
    environment["CONTRACT_CONTROL_REPORT_DIRECTORY"] = str(args.report.resolve())
    environment["PYTHONUNBUFFERED"] = "1"
    code = 1
    with (
        (args.report / "stdout.txt").open("w") as stdout,
        (args.report / "stderr.txt").open("w") as stderr,
    ):
        try:
            if preexisting_outputs:
                raise FileExistsError(
                    "Specialist outputs must be new for this invocation: "
                    + ", ".join(preexisting_outputs)
                )
            process = subprocess.Popen(
                command,
                cwd=args.cwd,
                stdout=stdout,
                env=environment,
                stderr=stderr,
                start_new_session=True,
            )
            code = _execute(process, report, phase_file, started)
        except FileExistsError as error:
            report.update(status="input_refused", error=str(error))
            stderr.write(str(error) + "\n")
            code = 2
        except OSError as error:
            report.update(status="launch_failed", error=str(error))
    report.update(
        exit_code=code,
        wall_seconds=time.monotonic() - started,
        finished_utc=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report["peak_host_memory_bytes"] = (
        peak_rss if sys.platform == "darwin" else peak_rss * 1024
    )
    report["peak_gpu_memory_bytes"] = None
    capture_started = time.monotonic()
    try:
        report["artifact_capture"] = finalize_report(
            args.report,
            invocation=report,
            run=run,
            traces=traces,
            max_bytes=args.max_report_bytes,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        # Preserve the child's real exit status and the bootstrap failure report.
        report["artifact_capture"] = {"status": "failed", "error": str(error)}
        for name in ("manifest.json", "summary.json"):
            path = args.report / name
            try:
                payload = json.loads(path.read_text())
                if not isinstance(payload, dict):
                    raise ValueError("Report recovery requires a JSON object")
                payload.update(
                    command_status=report["status"],
                    artifact_capture=report["artifact_capture"],
                )
                path.write_text(json.dumps(payload, indent=2) + "\n")
            except (OSError, ValueError, TypeError) as recovery_error:
                report["artifact_capture"][f"{name}_recovery_error"] = str(
                    recovery_error
                )
    report["capture_seconds"] = time.monotonic() - capture_started
    launcher_code = (
        1 if code == 0 and report["artifact_capture"]["status"] != "completed" else code
    )
    report["launcher_exit_code"] = launcher_code
    (args.report / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.report / "report.txt").write_text(
        f"Status: {report['status']}\nChild exit: {code}\nLauncher exit: {launcher_code}\n"
        f"Artifact capture: {report['artifact_capture']['status']}\n"
        f"Wall seconds: {report['wall_seconds']:.3f}\n"
        f"Code commit: {report['source']['commit']}\n"
        f"Source digest: {report['source']['source_sha256']}\n"
        "See stdout.txt and stderr.txt for the complete command output.\n"
    )
    print(json.dumps(report, indent=2))
    return launcher_code


if __name__ == "__main__":
    raise SystemExit(main())
