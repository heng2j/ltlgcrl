"""Export a bounded local feedback packet; never invoke Git or copy model weights."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def _existing_files(base: Path, names: tuple[str, ...], prefix: Path):
    return [(base / name, prefix / name) for name in names if (base / name).is_file()]


def _gather_inputs(run: Path, report: Path, traces: list[Path]):
    candidates: list[tuple[Path, Path]] = []
    candidates.extend(
        _existing_files(
            run,
            (
                "config.json",
                "result.json",
                "updates.jsonl",
                "logs.csv",
                ".hydra/config.yaml",
                ".hydra/overrides.yaml",
            ),
            Path("run"),
        )
    )
    if (run / "tensorboard").is_dir():
        for path in sorted((run / "tensorboard").rglob("*")):
            if path.is_file() and (
                path.name.startswith("events.out.tfevents")
                or path.name in {"metrics.jsonl", "metadata.json"}
            ):
                candidates.append((path, Path("run") / path.relative_to(run)))
    for directory in sorted(run.glob("step_*")):
        if (directory / "manifest.json").is_file():
            for name in ("manifest.json", "monitor.json"):
                path = directory / name
                if path.is_file():
                    candidates.append((path, Path("run") / path.relative_to(run)))
    candidates.extend(
        _existing_files(
            report,
            (
                "report.json",
                "report.txt",
                "invocation.json",
                "phase.json",
                "stdout.txt",
                "stderr.txt",
            ),
            Path("launcher"),
        )
    )
    for index, path in enumerate(traces):
        if path.is_symlink() or not path.is_file() or path.suffix != ".json":
            raise ValueError(
                "Each explicitly selected trace must be an existing JSON file"
            )
        candidates.append((path.resolve(), Path("traces") / f"{index:02d}_{path.name}"))
    return candidates


def export_feedback(
    run: Path,
    report: Path,
    output: Path,
    traces: list[Path],
    max_bytes: int = 32 * 2**20,
) -> dict:
    """Copy explicit small records, retaining source paths and integrity hashes.

    Missing learner output is valid for a failed import/initialization attempt.
    The outer report is retained even then. Capacity is checked before creating
    output; an incomplete copy has no final feedback-manifest.json.
    """
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    run, report, output = run.resolve(), report.resolve(), output.resolve()
    if not report.is_dir() or (run.exists() and not run.is_dir()):
        raise ValueError(
            "Expected a launcher report directory and optional run directory"
        )
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(run) or output.is_relative_to(report):
        raise ValueError(
            "Export output must be outside the input run/report directories"
        )
    candidates = _gather_inputs(run, report, traces)
    if not candidates or len(candidates) > 256:
        raise ValueError("Feedback packet must contain between 1 and 256 files")
    for path, _ in candidates:
        if path.is_symlink():
            raise ValueError(f"Feedback export refuses symlink inputs: {path}")
    size = sum(path.stat().st_size for path, _ in candidates)
    if size > max_bytes:
        raise ValueError(
            f"Feedback inputs need {size} bytes, exceeding cap {max_bytes}; no packet written"
        )
    output.mkdir(parents=True, exist_ok=False)
    files = []
    for path, relative in candidates:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        files.append(
            {
                "path": str(relative),
                "source_path": str(path),
                "size_bytes": target.stat().st_size,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "schema_version": 1,
        "run_source": str(run),
        "launcher_source": str(report),
        "run_directory_present": run.is_dir(),
        "copied_input_bytes": size,
        "max_input_bytes": max_bytes,
        "files": files,
        "weights_and_replay_included": False,
        "note": "Only explicitly selected traces are included. Git operations are manual.",
    }
    (output / "README.md").write_text(
        "# Experiment feedback\n\n"
        "The packet includes raw JSONL metrics and TensorBoard events when available.\n"
        "Learner failure/import reports remain useful when no run artifacts exist.\n\n"
        "Add operator notes here before committing:\n\n"
        "- Purpose and declared change:\n- Interruptions or manual interventions:\n"
        "- Shared GPU/other unusual execution conditions:\n- Observed problem or question:\n\n"
        "Checkpoints and replay buffers are external; their hashes remain in copied\n"
        "checkpoint manifests. Transfer a complete bundle separately for CPU replay.\n",
        encoding="utf-8",
    )
    (output / "feedback-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, action="append", default=[])
    parser.add_argument("--max-bytes", type=int, default=32 * 2**20)
    args = parser.parse_args()
    result = export_feedback(
        args.run, args.report, args.output, args.trace, args.max_bytes
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "files": len(result["files"]),
                "bytes": result["copied_input_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
