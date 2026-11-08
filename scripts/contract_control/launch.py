"""Run one bounded command and retain a report even if learner imports fail.

This outer launcher uses only the standard library. It does not schedule jobs,
retry failures, transfer artifacts, or enable remote logging.
"""

import argparse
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


def source_identity(root: Path) -> dict:
    """Record the Git revision and a digest of tracked/untracked source inputs."""

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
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


def main() -> int:  # noqa: PLR0915 — keep the bounded child lifecycle in one place.
    """Execute the supplied argv with a wall-clock limit and unique report path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 0 < args.timeout < float("inf"):
        parser.error("a command and finite positive timeout are required")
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
    }
    started = time.monotonic()
    invocation = args.report.resolve() / "invocation.json"
    invocation.write_text(json.dumps(report, indent=2) + "\n")
    environment = os.environ.copy()
    environment["CONTRACT_CONTROL_INVOCATION"] = str(invocation)
    phase_file = args.report.resolve() / "phase.json"
    environment["CONTRACT_CONTROL_PHASE_FILE"] = str(phase_file)
    code = 1
    with (
        (args.report / "stdout.txt").open("w") as stdout,
        (args.report / "stderr.txt").open("w") as stderr,
    ):
        try:
            process = subprocess.Popen(
                command,
                cwd=args.cwd,
                stdout=stdout,
                env=environment,
                stderr=stderr,
                start_new_session=True,
            )
            try:
                while True:
                    now = time.monotonic()
                    if now - started >= args.timeout:
                        raise subprocess.TimeoutExpired(command, args.timeout)
                    if phase_file.exists():
                        phase = json.loads(phase_file.read_text())
                        if now - phase["started_monotonic"] >= phase["timeout_seconds"]:
                            report["limited_phase"] = phase
                            raise subprocess.TimeoutExpired(
                                command, phase["timeout_seconds"]
                            )
                    try:
                        code = process.wait(
                            timeout=min(0.5, args.timeout - (now - started))
                        )
                        report["status"] = "completed" if code == 0 else "failed"
                        finished = time.monotonic()
                        if phase_file.exists():
                            final_phase = json.loads(phase_file.read_text())
                            if (
                                finished - final_phase["started_monotonic"]
                                >= final_phase["timeout_seconds"]
                            ):
                                report.update(
                                    status="phase_time_limit", limited_phase=final_phase
                                )
                                code = 124
                        if finished - started >= args.timeout:
                            report["status"] = "wall_time_limit"
                            code = 124
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 124
                report["status"] = (
                    "phase_time_limit"
                    if "limited_phase" in report
                    else "wall_time_limit"
                )
        except OSError as error:
            report.update(status="launch_failed", error=str(error))
    report.update(exit_code=code, wall_seconds=time.monotonic() - started)
    peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report["peak_host_memory_bytes"] = (
        peak_rss if sys.platform == "darwin" else peak_rss * 1024
    )
    report["peak_gpu_memory_bytes"] = None
    (args.report / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.report / "report.txt").write_text(
        f"Status: {report['status']}\nExit: {code}\n"
        f"Wall seconds: {report['wall_seconds']:.3f}\n"
        f"Code commit: {report['source']['commit']}\n"
        f"Source digest: {report['source']['source_sha256']}\n"
        "See stdout.txt and stderr.txt for the complete command output.\n"
    )
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
