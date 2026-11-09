"""Bounded, standard-library-only capture of one manual command's evidence.

This module packages recorded results. It does not import a learner, execute a
verifier, deserialize model weights, contact a service, or run Git commands.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import stat
import sys
from collections import Counter
from pathlib import Path

PACKAGES = (
    "jax",
    "jaxlib",
    "numpy",
    "equinox",
    "optax",
    "tensorboard",
    "tensorboardX",
    "jaxolotl",
)
RUN_FILES = (
    "config.json",
    "result.json",
    "runtime.json",
    "updates.jsonl",
    "logs.csv",
    ".hydra/config.yaml",
    ".hydra/overrides.yaml",
)
MAX_FILES = 512


def _safe(path: Path) -> Path:
    """Refuse symbolic links in the file and every ancestor before resolving it."""
    path = Path(path)
    if ".." in path.parts:
        raise ValueError(f"Parent traversal is not an artifact path: {path}")
    path = path.absolute()
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f"Symlink artifact path refused: {part}")
    return path


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _write_json(path: Path, value: object) -> None:
    _safe(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _json(path: Path, limit: int) -> dict:
    with _safe(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"JSON input exceeds capture cap: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    _canonical(value)  # Refuse NaN/Infinity accepted by Python's JSON decoder.
    return value


def _hash(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with _safe(path).open("rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Not a regular artifact file: {path}")
        for block in iter(lambda: stream.read(2**20), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _environment(invocation: dict, runtime: dict | None = None) -> dict:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "launcher": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "packages": versions,
        },
        "software_provenance": "launcher interpreter metadata only; an arbitrary child command may use a different interpreter",
        "child_runtime": runtime,
        "child_runtime_availability": "recorded_child_artifact"
        if runtime
        else "unavailable",
        "runtime_scope": "preexisting_raw_run"
        if invocation.get("raw_run_preexisting")
        else "this_invocation",
        "command_status": invocation.get("status", "not_finished"),
    }


def initialize_report(report: Path, *, invocation: dict, purpose: str) -> None:
    """Create one invocation's report skeleton, preserving operator notes thereafter.

    The launcher may already have reserved the directory. All owned skeleton
    files must be absent; this never merges reports from different invocations.
    """
    report = _safe(report)
    names = (
        "README.md",
        "manifest.json",
        "environment.json",
        "updates.jsonl",
        "episodes.jsonl",
        "traces",
        "artifact-manifest.json",
        "summary.json",
    )
    if any((report / name).exists() for name in names):
        raise FileExistsError(
            "Report skeleton already exists; choose a new report directory"
        )
    report.mkdir(parents=True, exist_ok=True)
    (report / "README.md").write_text(
        "# Command report\n\nPurpose: " + purpose + "\n\n"
        "Operator notes (preserved during finalization):\n\n"
        "- Changes, interruptions, or manual interventions:\n- Shared hardware or unusual conditions:\n"
        "- Observation or question for review:\n\n"
        "Command status and artifact-capture status are separate. Training-only reports have no evaluation rate.\n"
        "Episodes summarize recorded verifier outcomes; capture checks hashes/schema, not physical or temporal semantics.\n"
        "Weights remain external. Check artifact-manifest.json before manually transferring complete bundles.\n"
        "The copy cap excludes launcher-owned stdout/stderr and generated report metadata.\n",
        encoding="utf-8",
    )
    for name in ("updates.jsonl", "episodes.jsonl"):
        (report / name).touch(exist_ok=False)
    (report / "traces").mkdir()
    _write_json(
        report / "manifest.json",
        {
            "schema_version": 1,
            "purpose": purpose,
            "invocation": invocation,
            "source": invocation.get("source"),
        },
    )
    _write_json(report / "environment.json", _environment(invocation))
    _write_json(
        report / "artifact-manifest.json",
        {"copied_files": [], "external_references": []},
    )
    _write_json(
        report / "summary.json",
        {
            "command_status": invocation.get("status", "not_finished"),
            "capture_status": "not_finalized",
            "episodes": 0,
            "acceptance_rate": None,
        },
    )


class _Capture:
    def __init__(self, report: Path, cap: int):
        self.report, self.cap, self.used = report, cap, 0
        self.files, self.references, self.errors = [], [], []
        self.checkpoint_metadata = {}
        self.evaluation_runtime = None

    def error(self, path: Path, error: object) -> None:
        self.errors.append({"path": str(path), "error": str(error)})

    def copy(self, source: Path, relative: Path) -> Path | None:
        """Copy one allowlisted input with a streaming byte limit and checksum."""
        target = self.report / relative
        temporary = target.with_name(target.name + ".capture-tmp")
        try:
            source, target = _safe(source), _safe(target)
            if len(self.files) >= MAX_FILES:
                raise ValueError("Copied-file count exceeds capture limit")
            if not stat.S_ISREG(source.stat().st_mode):
                raise ValueError("Artifact is not a regular file")
            if source.stat().st_size > self.cap - self.used:
                raise ValueError("Artifact omitted: copied-input byte cap")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, size = hashlib.sha256(), 0
            with source.open("rb") as incoming, temporary.open("xb") as outgoing:
                for block in iter(lambda: incoming.read(2**20), b""):
                    size += len(block)
                    if size > self.cap - self.used:
                        raise ValueError(
                            "Growing artifact exceeded copied-input byte cap"
                        )
                    outgoing.write(block)
                    digest.update(block)
            temporary.replace(target)
            self.used += size
            self.files.append(
                {
                    "path": str(relative),
                    "source_path": str(source),
                    "size_bytes": size,
                    "sha256": digest.hexdigest(),
                }
            )
            return target
        except (OSError, ValueError) as error:
            temporary.unlink(missing_ok=True)
            self.error(source, error)
            return None

    def reference(
        self, path: Path, *, kind: str, expected: str | None = None
    ) -> dict | None:
        try:
            if len(self.references) >= MAX_FILES:
                raise ValueError("External-reference count exceeds capture limit")
            size, digest = _hash(path)
            if expected is not None and digest != expected:
                raise ValueError("External artifact hash differs from bundle manifest")
            record = {
                "path": str(_safe(path)),
                "kind": kind,
                "size_bytes": size,
                "sha256": digest,
                "copied": False,
            }
            self.references.append(record)
            return record
        except (OSError, ValueError) as error:
            self.error(path, error)
            return None


def _rows(path: Path, capture: _Capture) -> list[dict]:
    """Return complete JSON-object lines; retain a clear incomplete-tail error."""
    rows = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("JSONL row is not an object")
                _canonical(value)
                rows.append(value)
            except (ValueError, TypeError) as error:
                capture.error(
                    path,
                    f"Incomplete JSONL at line {index}; later rows excluded: {error}",
                )
                break
    return rows


def _tensorboard_inputs(run: Path, capture: _Capture) -> list[Path]:
    metric_paths = []
    tensorboard = run / "tensorboard"
    if tensorboard.exists() or tensorboard.is_symlink():
        try:
            _safe(tensorboard)
            for directory, folders, names in os.walk(tensorboard, followlinks=False):
                for folder in list(folders):
                    if (Path(directory) / folder).is_symlink():
                        folders.remove(folder)
                        capture.error(
                            Path(directory) / folder, "Symlink directory refused"
                        )
                for name in sorted(names):
                    if name.startswith("events.out.tfevents") or name in {
                        "metrics.jsonl",
                        "metadata.json",
                    }:
                        source = Path(directory) / name
                        copied = capture.copy(source, source.relative_to(run))
                        if copied and name == "metrics.jsonl":
                            metric_paths.append(copied)
        except (OSError, ValueError) as error:
            capture.error(tensorboard, error)
    return metric_paths


def _run_inputs(
    run: Path, capture: _Capture
) -> tuple[dict, dict, dict | None, list[dict]]:
    documents, updates = {}, []
    for name in RUN_FILES:
        source = run / name
        if not (source.exists() or source.is_symlink()):
            continue
        copied = capture.copy(source, Path(name))
        if copied and name.endswith(".json"):
            try:
                documents[name] = _json(copied, capture.cap)
            except (OSError, ValueError) as error:
                capture.error(source, error)
        if copied and name == "updates.jsonl":
            updates = _rows(copied, capture)
    metric_paths = _tensorboard_inputs(run, capture)
    if not (run / "updates.jsonl").exists():
        for path in metric_paths:
            metadata = path.with_name("metadata.json")
            try:
                context = _json(metadata, capture.cap) if metadata.exists() else None
            except (OSError, ValueError) as error:
                capture.error(metadata, error)
                context = None
            updates.extend(
                {
                    "source_relative_path": str(path.relative_to(capture.report)),
                    "writer_metadata": context,
                    "record": row,
                }
                for row in _rows(path, capture)
            )
    return (
        documents.get("config.json", {}),
        documents.get("result.json", {}),
        documents.get("runtime.json"),
        updates,
    )


def _bundle_references(directory: Path, capture: _Capture) -> None:
    manifest = directory / "manifest.json"
    if any(record["path"] == str(manifest) for record in capture.references):
        return
    try:
        data = _json(manifest, max(capture.cap, 2**20))
        names = {"monitor.json", "weights.eqx", "resume.eqx"}
        if (
            data.get("complete_policy_bundle") is not True
            or set(data.get("files", {})) != names
        ):
            raise ValueError(
                "Step directory lacks a complete supported bundle manifest"
            )
        records = [
            capture.reference(
                directory / name,
                kind="specialist_bundle_file",
                expected=data["files"][name],
            )
            for name in sorted(names)
        ]
        if all(record is not None for record in records):
            capture.reference(manifest, kind="complete_specialist_bundle_manifest")
        identity = hashlib.sha256(_canonical(data)).hexdigest()[:16]
        for name in ("manifest.json", "monitor.json"):
            capture.copy(directory / name, Path("checkpoints") / identity / name)
    except (OSError, ValueError, TypeError) as error:
        capture.error(manifest, error)


def _checkpoint_references(run: Path, capture: _Capture) -> None:
    for directory in sorted(run.glob("step_*")):
        if (directory / "manifest.json").exists():
            _bundle_references(directory, capture)
    for folder in ("models", "gcvf", "checkpoints"):
        for path in sorted((run / folder).glob("model_seed*.eqx")):
            capture.reference(
                path, kind="native_component_not_complete_contract_bundle"
            )


def _trace_shape(trace: dict) -> None:
    if type(trace.get("schema_version")) is not int or trace["schema_version"] != 1:
        raise ValueError("Unsupported recorded trace schema")
    if trace.get("track") != "contract_ppo":
        raise ValueError("Only the implemented specialist trace format is supported")
    for field in ("outcome", "checkpoint", "contract", "scenario", "evaluation"):
        if not isinstance(trace.get(field), dict):
            raise ValueError(f"Trace {field} must be an object")
    for field in ("frames", "decisions"):
        if not isinstance(trace.get(field), list) or not all(
            isinstance(row, dict) for row in trace[field]
        ):
            raise ValueError(f"Trace {field} must be a list of objects")
    if not isinstance(trace["checkpoint"].get("manifest"), dict):
        raise ValueError("Trace must identify its checkpoint manifest")
    if not isinstance(trace["checkpoint"]["manifest"].get("config", {}), dict):
        raise ValueError("Checkpoint configuration must be an object")
    files = trace["checkpoint"]["manifest"].get("files", {})
    if not isinstance(files, dict) or not all(
        isinstance(value, str) for value in files.values()
    ):
        raise ValueError("Checkpoint file hashes must be an object of strings")
    bundle_path = trace["checkpoint"].get("bundle_path")
    if bundle_path is not None and not isinstance(bundle_path, str):
        raise ValueError("Checkpoint bundle path must be a string")
    for section, keys in (
        ("contract", ("contract_id", "formula_hash")),
        ("scenario", ("bank_hash", "split")),
        ("evaluation", ("inference",)),
    ):
        if not all(isinstance(trace[section].get(key), str) for key in keys):
            raise ValueError(f"Trace {section} identity fields must be strings")


def _episode(trace: dict, source: Path, invocation: dict) -> dict:
    _trace_shape(trace)
    expected = hashlib.sha256(
        _canonical(
            {key: value for key, value in trace.items() if key != "content_hash"}
        )
    ).hexdigest()
    if trace.get("content_hash") != expected:
        raise ValueError("Trace content hash is missing or inconsistent")
    outcome, frames, decisions = trace["outcome"], trace["frames"], trace["decisions"]
    count = outcome["physical_transitions"]
    if (
        type(count) is not int
        or not 0 <= count <= 75
        or len(frames) != count + 1
        or len(decisions) != count
    ):
        raise ValueError("Trace physical frame/action counts are inconsistent")
    if (
        type(outcome.get("event_count")) is not int
        or outcome["event_count"] != count + 1
        or any(type(frame.get("physical_step")) is not int for frame in frames)
        or [frame.get("physical_step") for frame in frames] != list(range(count + 1))
    ):
        raise ValueError("Trace physical-event indices are inconsistent")
    status = outcome.get("semantic_status")
    if status not in {"accepted", "pending", "irrevocably_violated"}:
        raise ValueError("Trace has no supported recorded semantic outcome")
    earliest = outcome.get("earliest_acceptance")
    if status == "accepted":
        if type(earliest) is not int or not 0 <= earliest <= count:
            raise ValueError("Accepted trace has no valid earliest accepting prefix")
    elif earliest is not None:
        raise ValueError("Nonaccepting trace contains an accepting-prefix index")
    checkpoint = trace["checkpoint"]["manifest"]
    checkpoint_id = hashlib.sha256(_canonical(checkpoint)).hexdigest()
    contract, scenario, evaluation = (
        trace["contract"],
        trace["scenario"],
        trace["evaluation"],
    )
    if (
        outcome.get("contract_id") != contract["contract_id"]
        or evaluation.get("physical_horizon") != 75
        or checkpoint.get("contract_id", contract["contract_id"])
        != contract["contract_id"]
    ):
        raise ValueError("Trace contract or physical horizon is inconsistent")
    if outcome.get("execution_status") == "physical_deadline" and count != 75:
        raise ValueError("A physical deadline requires exactly 75 transitions")
    historical = invocation.get("preexisting_traces", [])
    linked = str(source) in historical or (
        isinstance(historical, dict) and historical.get(str(source), False)
    )
    category = (
        "accepted"
        if status == "accepted"
        else "rejected"
        if status == "irrevocably_violated"
        else "deadline"
        if outcome.get("execution_status") == "physical_deadline" and count == 75
        else "pending_other"
    )
    return {
        "trace_source": str(source),
        "trace_content_hash": expected,
        "evidence_scope": "linked_existing" if linked else "this_invocation",
        "scoring_provenance": "recorded_verifier_outcome; hash_schema_checked; semantics_not_recomputed",
        "checkpoint_id": checkpoint_id,
        "checkpoint_path": trace["checkpoint"].get("bundle_path"),
        "track": trace.get("track"),
        "training_seed": checkpoint.get("config", {}).get("seed"),
        "training_physical_transitions": checkpoint.get("physical_transitions"),
        "contract_id": contract["contract_id"],
        "formula_hash": contract.get("formula_hash"),
        "scenario": scenario,
        "evaluation": evaluation,
        "outcome": outcome,
        "category": category,
        "event_history": [frame.get("propositions") for frame in frames],
        "actions": [decision.get("action") for decision in decisions],
    }


def _trace_checkpoint(trace: dict, capture: _Capture) -> None:
    """Reference local bundles, or retain declared hashes for portable traces."""
    checkpoint = trace["checkpoint"]
    if not checkpoint.get("bundle_path"):
        return
    directory = _safe(Path(checkpoint["bundle_path"]))
    if (directory / "manifest.json").exists():
        _bundle_references(directory, capture)
        return
    for name, digest in checkpoint["manifest"].get("files", {}).items():
        if name not in {"weights.eqx", "resume.eqx", "monitor.json"}:
            continue
        capture.references.append(
            {
                "path": str(directory / name),
                "kind": "trace_declared_bundle_file",
                "sha256": digest,
                "size_bytes": None,
                "copied": False,
                "verification": "declared_by_trace; unavailable_on_capture_host",
            }
        )


def _capture_traces(
    traces: list[Path], invocation: dict, capture: _Capture
) -> tuple[list[dict], list[dict]]:
    episodes, requests = [], []
    seen = set()
    for index, requested in enumerate(traces):
        request = {"source_path": str(requested), "status": "unscored"}
        requests.append(request)
        try:
            source = _safe(requested)
            if source.is_relative_to(capture.report):
                raise ValueError(
                    "Requested trace must be outside its destination report"
                )
            trace = _json(source, max(capture.cap, 2**20))
            episode = _episode(trace, source, invocation)
            request["evidence_scope"] = episode["evidence_scope"]
            if episode["trace_content_hash"] in seen:
                request["status"] = "duplicate"
                continue
            seen.add(episode["trace_content_hash"])
            request["status"] = "scored"
            capture.checkpoint_metadata[episode["checkpoint_id"]] = trace["checkpoint"][
                "manifest"
            ]
            if episode["evidence_scope"] == "this_invocation" and trace.get("runtime"):
                capture.evaluation_runtime = {
                    "runtime": trace["runtime"],
                    "provenance": "this_invocation_evaluation_trace",
                }
            copied = capture.copy(source, Path("traces") / f"{index:03d}_{source.name}")
            episode["rich_trace"] = (
                str(copied.relative_to(capture.report)) if copied else None
            )
            episodes.append(episode)
            _trace_checkpoint(trace, capture)
        except (OSError, ValueError, TypeError, KeyError) as error:
            capture.error(requested, error)
            request["error"] = str(error)
    return episodes, requests


def _evaluation_groups(episodes: list[dict]) -> list[dict]:
    groups = {}
    for episode in episodes:
        key = (
            episode["checkpoint_id"],
            episode["contract_id"],
            episode["formula_hash"],
            episode["scenario"].get("bank_hash"),
            episode["scenario"].get("split"),
            episode["evaluation"].get("inference"),
            episode["evidence_scope"],
        )
        group = groups.setdefault(
            key,
            {
                "checkpoint_id": key[0],
                "contract_id": key[1],
                "formula_hash": key[2],
                "bank_hash": key[3],
                "split": key[4],
                "inference": key[5],
                "evidence_scope": key[6],
                "counts": Counter(
                    dict.fromkeys(
                        ("accepted", "rejected", "deadline", "pending_other"), 0
                    )
                ),
            },
        )
        group["counts"][episode["category"]] += 1
    for group in groups.values():
        group["scored_episodes"] = sum(group["counts"].values())
        group["acceptance_numerator"] = group["counts"]["accepted"]
        group["acceptance_denominator"] = group["scored_episodes"]
        group["acceptance_rate"] = (
            group["counts"].get("accepted", 0) / group["scored_episodes"]
        )
    return list(groups.values())


def _training_summary(updates: list[dict], result: dict, invocation: dict) -> dict:
    """Separate per-update episode counts from cumulative transition snapshots."""
    names = ("acceptances", "rejections", "deadlines")
    counts = None
    if updates and all(
        all(type(row.get(name)) is int and row[name] >= 0 for name in names)
        for row in updates
    ):
        counts = {name: sum(row[name] for row in updates) for name in names}
    completed = sum(counts.values()) if counts is not None else None
    return {
        "scope": "preexisting_raw_run"
        if invocation.get("raw_run_preexisting")
        else "this_invocation",
        "physical_transitions_this_source_invocation": result.get(
            "physical_transitions_this_invocation"
        ),
        "physical_transitions_lineage": result.get("physical_transitions_lineage"),
        "latest_cumulative_physical_transitions": updates[-1].get(
            "physical_transitions"
        )
        if updates
        else None,
        "completed_episode_counts": counts,
        "acceptance_numerator": counts["acceptances"] if counts else None,
        "acceptance_denominator": completed,
        "acceptance_rate": counts["acceptances"] / completed if completed else None,
        "metric_scope": "training outcomes, not independent full-contract evaluation; native writer streams retain separate axes in updates.jsonl",
    }


def _readme_outcome(report: Path, invocation: dict, capture: dict) -> None:
    path = report / "README.md"
    text = path.read_text(encoding="utf-8")
    start, end = "<!-- generated-outcome -->", "<!-- /generated-outcome -->"
    outcome = (
        f"{start}\n\n## Recorded outcome\n\n"
        f"Command: **{invocation.get('status', 'unknown')}**; child exit: {invocation.get('exit_code')}.\n\n"
        f"Artifact capture: **{capture['status']}**. "
        f"Recorded {capture['counts']['update_records']} update rows, "
        f"{capture['counts']['this_invocation_episodes']} episodes from this invocation and "
        f"{capture['counts']['linked_existing_episodes']} linked existing episodes.\n\n"
        "Read summary.json for counts and denominators, and report.json for process and capture errors.\n\n"
        f"{end}"
    )
    if start in text and end in text:
        before, _, rest = text.partition(start)
        _, _, after = rest.partition(end)
        text = before + outcome + after
    else:
        text += "\n" + outcome + "\n"
    _safe(path).write_text(text, encoding="utf-8")


def finalize_report(
    report: Path,
    *,
    invocation: dict,
    run: Path | None,
    traces: list[Path],
    max_bytes: int = 32 * 2**20,
) -> dict:
    """Capture requested records, keeping command outcome and capture separate.

    The cap covers copied inputs; process logs and generated metadata are extra.
    Weights are referenced, never copied. Episode outcomes come from recorded
    verifier results after structural and hash checks, without semantic rescoring.
    Missing, unsafe, or capped requested inputs mark capture as partial.
    """
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    report = _safe(report)
    manifest = _json(report / "manifest.json", max(max_bytes, 2**20))
    capture = _Capture(report, max_bytes)
    config, result, runtime, updates = {}, {}, None, []
    run_present = False
    if run is not None:
        try:
            run = _safe(run)
            if run.is_relative_to(report) or report.is_relative_to(run):
                raise ValueError("Raw run and report directories must not overlap")
            if not run.is_dir():
                raise ValueError("Explicit raw run directory is missing")
            run_present = True
            config, result, runtime, updates = _run_inputs(run, capture)
            _checkpoint_references(run, capture)
        except (OSError, ValueError, TypeError) as error:
            capture.error(run, error)
    episodes, trace_requests = _capture_traces(traces, invocation, capture)
    for name, rows in (("updates.jsonl", updates), ("episodes.jsonl", episodes)):
        with _safe(report / name).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(_canonical(row).decode() + "\n")
    for record in capture.files:
        record["size_bytes"], record["sha256"] = _hash(report / record["path"])
    status = "partial" if capture.errors else "completed"
    counts = {
        "requested_traces": len(traces),
        "captured_traces": sum(e["rich_trace"] is not None for e in episodes),
        "scored_episodes": len(episodes),
        "unscored_trace_requests": sum(
            r["status"] == "unscored" for r in trace_requests
        ),
        "duplicate_trace_requests": sum(
            r["status"] == "duplicate" for r in trace_requests
        ),
        "this_invocation_episodes": sum(
            e["evidence_scope"] == "this_invocation" for e in episodes
        ),
        "linked_existing_episodes": sum(
            e["evidence_scope"] == "linked_existing" for e in episodes
        ),
        "update_records": len(updates),
        "copied_files": len(capture.files),
        "external_references": len(capture.references),
    }
    capture_result = {
        "status": status,
        "errors": capture.errors,
        "counts": counts,
        "copied_input_bytes": capture.used,
        "max_copied_input_bytes": max_bytes,
    }
    manifest.update(
        invocation=invocation,
        source=invocation.get("source"),
        requested_run=str(run) if run is not None else None,
        requested_traces=[str(p) for p in traces],
        run_directory_present=run_present,
        resolved_configuration=config or result.get("config"),
        training_lineage={
            key: result.get(key)
            for key in (
                "code_commit",
                "source_snapshot",
                "parent_bundle",
                "physical_transitions_lineage",
            )
        },
        configuration_files=[
            r["path"]
            for r in capture.files
            if r["path"]
            in {"config.json", ".hydra/config.yaml", ".hydra/overrides.yaml"}
        ],
        trace_requests=trace_requests,
        evaluated_checkpoints=capture.checkpoint_metadata,
        capture=capture_result,
    )
    if runtime is None and result.get("status") == "completed":
        runtime = {
            "runtime": result.get("runtime"),
            "hardware": result.get("hardware"),
            "provenance": "successful_run_result",
        }
    if runtime is None:
        runtime = capture.evaluation_runtime
    _write_json(report / "environment.json", _environment(invocation, runtime))
    _write_json(report / "manifest.json", manifest)
    _write_json(
        report / "artifact-manifest.json",
        {
            "schema_version": 1,
            "copied_files": capture.files,
            "external_references": capture.references,
            "weights_copied": False,
            "copy_budget": capture_result,
        },
    )
    _write_json(
        report / "summary.json",
        {
            "command_status": invocation.get("status", "unknown"),
            "child_exit_code": invocation.get("exit_code"),
            "learner_status": result.get("status"),
            "capture_status": status,
            "counts": counts,
            "acceptance_rate": None,
            "acceptance_rate_note": "No pooling across evaluation groups; use each group's numerator and denominator.",
            "evaluation_groups": _evaluation_groups(episodes),
            "training": _training_summary(updates, result, invocation),
            "no_evaluation_requested": not traces,
            "training_only": run is not None and not traces,
            "trace_requests": trace_requests,
            "availability": {
                "run": run_present,
                "result": bool(result),
                "child_runtime": runtime is not None,
            },
            "errors": capture.errors,
        },
    )
    _readme_outcome(report, invocation, capture_result)
    return capture_result
