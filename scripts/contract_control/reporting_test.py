"""Report capture checks using small files and recorded synthetic trace outcomes."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "reporting_under_test", Path(__file__).with_name("reporting.py")
)
reporting = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reporting)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _invocation(status="completed", **fields):
    return {
        "status": status,
        "exit_code": 0 if status == "completed" else 1,
        "command": ["python", "fixture.py"],
        "source": {"commit": "fixture-commit", "source_sha256": "fixture-source"},
        **fields,
    }


def _initialize(path, invocation):
    reporting.initialize_report(
        path, invocation=invocation, purpose="Bounded report fixture"
    )
    return path


def _hash_trace(trace):
    payload = {key: value for key, value in trace.items() if key != "content_hash"}
    trace["content_hash"] = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return trace


def _trace(step=64):
    """Synthetic schema fixture; it does not claim physical or temporal rescoring."""
    formula = "(F d) & (!f U (d & F b))"
    return _hash_trace(
        {
            "schema_version": 1,
            "track": "contract_ppo",
            "checkpoint": {
                "manifest": {
                    "config": {"seed": 3, "contract_id": "phi2"},
                    "physical_transitions": step,
                }
            },
            "contract": {
                "contract_id": "phi2",
                "formula": formula,
                "formula_hash": hashlib.sha256(formula.encode()).hexdigest(),
            },
            "scenario": {
                "identity": "layout-a",
                "bank_hash": "bank-a",
                "split": "development",
                "index": 0,
            },
            "evaluation": {"physical_horizon": 75, "inference": "sampled", "seed": 17},
            "frames": [
                {"physical_step": 0, "propositions": []},
                {"physical_step": 1, "propositions": ["d"]},
                {"physical_step": 2, "propositions": ["b"]},
            ],
            "decisions": [{"action": 0}, {"action": 1}],
            "outcome": {
                "contract_id": "phi2",
                "semantic_status": "accepted",
                "earliest_acceptance": 2,
                "physical_transitions": 2,
                "internal_decisions": 2,
                "event_count": 3,
                "execution_status": "specialist_completion",
                "task_stop_reason": "acceptance",
                "monitor_verifier_agree": True,
            },
        }
    )


def test_failed_command_missing_requested_run_keeps_empty_evaluation(tmp_path):
    invocation = _invocation("launch_failed")
    report = _initialize(tmp_path / "report", invocation)
    notes = (
        report / "README.md"
    ).read_text() + "\nOperator: dependency import failed.\n"
    (report / "README.md").write_text(notes)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=tmp_path / "missing-run", traces=[]
    )
    assert capture["status"] == "partial"
    assert capture["errors"]
    summary = _read(report / "summary.json")
    assert summary["command_status"] == "launch_failed"
    assert summary["acceptance_rate"] is None
    assert summary["counts"]["captured_traces"] == 0
    assert _lines(report / "episodes.jsonl") == []
    assert "Operator: dependency import failed." in (report / "README.md").read_text()
    assert _read(report / "environment.json")["child_runtime"] is None
    with pytest.raises(FileExistsError):
        reporting.initialize_report(
            report, invocation=invocation, purpose="Do not merge"
        )


def test_partial_updates_retain_valid_prefix_and_external_checkpoint_hashes(tmp_path):
    invocation = _invocation("failed")
    run = tmp_path / "run"
    run.mkdir()
    (run / "updates.jsonl").write_text(
        '{"update":1,"physical_transitions":64}\n{"update":'
    )
    runtime = {
        "backend": "cpu",
        "devices": ["fixture CPU"],
        "packages": {"jax": "recorded-version"},
    }
    _write(run / "runtime.json", runtime)
    _write(run / "config.json", {"contract_id": "phi2", "seed": 3})
    bundle = run / "step_000000064"
    bundle.mkdir()
    expected = {}
    for name, data in {
        "monitor.json": b'{"fixture":true}',
        "weights.eqx": b"weights",
        "resume.eqx": b"resume",
    }.items():
        (bundle / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    _write(
        bundle / "manifest.json", {"complete_policy_bundle": True, "files": expected}
    )
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=run, traces=[]
    )
    assert capture["status"] == "partial"
    assert _lines(report / "updates.jsonl") == [
        {"update": 1, "physical_transitions": 64}
    ]
    assert not list(report.rglob("*.eqx"))
    inventory = _read(report / "artifact-manifest.json")
    references = {
        Path(row["path"]).name: row for row in inventory["external_references"]
    }
    for name, digest in expected.items():
        assert references[name]["sha256"] == digest
        assert references[name]["copied"] is False
    copied_updates = next(
        row for row in inventory["copied_files"] if row["path"] == "updates.jsonl"
    )
    assert (
        copied_updates["sha256"]
        == hashlib.sha256((report / "updates.jsonl").read_bytes()).hexdigest()
    )
    assert _read(report / "environment.json")["child_runtime"] == runtime
    assert _read(report / "summary.json")["command_status"] == "failed"


def test_native_metrics_preserve_distinct_seed_phase_and_step_axes(tmp_path):
    run = tmp_path / "run"
    for seed, phase, axis in [
        (1, "policy", "physical_transitions"),
        (2, "gcvf", "optimizer_updates"),
    ]:
        folder = run / "tensorboard" / f"seed_{seed}" / phase
        _write(
            folder / "metadata.json", {"seed": seed, "phase": phase, "step_axis": axis}
        )
        (folder / "metrics.jsonl").write_text(
            json.dumps({"step": 7, "scalars": {"loss": seed}}) + "\n"
        )
        (folder / "events.out.tfevents.fixture").write_bytes(b"small-event-fixture")
    for folder in ("models", "gcvf", "checkpoints"):
        target = run / folder / "model_seed1.eqx"
        target.parent.mkdir()
        target.write_bytes(folder.encode())
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=run, traces=[]
    )
    assert (
        capture["status"] == "completed"
    )  # No result.json is required for useful capture.
    rows = _lines(report / "updates.jsonl")
    assert len(rows) == 2
    assert {row["writer_metadata"]["step_axis"] for row in rows} == {
        "physical_transitions",
        "optimizer_updates",
    }
    assert {row["writer_metadata"]["seed"] for row in rows} == {1, 2}
    assert all(row["record"]["step"] == 7 for row in rows)
    assert len({row["source_relative_path"] for row in rows}) == 2
    references = _read(report / "artifact-manifest.json")["external_references"]
    assert len(references) == 3
    assert all(
        row["kind"] == "native_component_not_complete_contract_bundle"
        for row in references
    )


def test_duplicate_trace_bytes_do_not_multiply_checkpoint_denominators(tmp_path):
    first = _write(tmp_path / "first.json", _trace(64))
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_bytes(first.read_bytes())
    second = _write(tmp_path / "second.json", _trace(128))
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=None, traces=[first, duplicate, second]
    )
    assert capture["status"] == "completed"
    assert len(_lines(report / "episodes.jsonl")) == 2
    summary = _read(report / "summary.json")
    assert summary["counts"]["requested_traces"] == 3
    assert summary["counts"]["duplicate_trace_requests"] == 1
    assert summary["counts"]["unscored_trace_requests"] == 0
    groups = summary["evaluation_groups"]
    assert len(groups) == 2
    assert sum(group["scored_episodes"] for group in groups) == 2
    assert all(group["acceptance_rate"] == 1.0 for group in groups)
    assert len({group["checkpoint_id"] for group in groups}) == 2


def test_preexisting_trace_is_linked_evidence_not_current_execution(tmp_path):
    trace = _write(tmp_path / "existing.json", _trace())
    invocation = _invocation("failed", preexisting_traces=[str(trace)])
    report = _initialize(tmp_path / "report", invocation)
    reporting.finalize_report(report, invocation=invocation, run=None, traces=[trace])
    episode = _lines(report / "episodes.jsonl")[0]
    assert episode["evidence_scope"] == "linked_existing"
    summary = _read(report / "summary.json")
    assert summary["command_status"] == "failed"
    assert summary["counts"]["this_invocation_episodes"] == 0
    assert summary["counts"]["linked_existing_episodes"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("frames", [None, {}, {}]),
        ("scenario", []),
        ("checkpoint", {"manifest": {"config": []}}),
        (
            "checkpoint",
            {"manifest": {"config": {}, "files": []}, "bundle_path": "/missing/bundle"},
        ),
    ],
)
def test_hash_valid_but_malformed_trace_is_capture_issue_not_fabricated_score(
    tmp_path, field, value
):
    document = copy.deepcopy(_trace())
    document[field] = value
    trace = _write(tmp_path / "malformed.json", _hash_trace(document))
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=None, traces=[trace]
    )
    assert capture["status"] == "partial"
    assert capture["errors"]
    assert _lines(report / "episodes.jsonl") == []
    summary = _read(report / "summary.json")
    assert summary["command_status"] == "completed"
    assert summary["evaluation_groups"] == []
    assert summary["counts"]["unscored_trace_requests"] == 1


def test_symlink_ancestor_and_overlap_are_refused_before_copy(tmp_path):
    actual = tmp_path / "actual"
    trace = _write(actual / "trace.json", _trace())
    link = tmp_path / "linked"
    link.symlink_to(actual, target_is_directory=True)
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=report, traces=[link / trace.name]
    )
    assert capture["status"] == "partial"
    assert len(capture["errors"]) == 2
    assert capture["copied_input_bytes"] == 0
    assert _lines(report / "episodes.jsonl") == []
    with pytest.raises(ValueError, match="Symlink"):
        reporting.initialize_report(
            link / "new-report", invocation=invocation, purpose="refused"
        )


def test_byte_cap_omits_large_input_without_changing_command_status(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "logs.csv").write_text("x" * 128)
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=run, traces=[], max_bytes=16
    )
    assert capture["status"] == "partial"
    assert capture["copied_input_bytes"] <= 16
    assert not (report / "logs.csv").exists()
    assert _read(report / "summary.json")["command_status"] == "completed"


def test_training_rates_use_episode_totals_and_resume_cost_uses_declared_delta(
    tmp_path,
):
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        {
            "physical_transitions": 128,
            "acceptances": 1,
            "rejections": 1,
            "deadlines": 0,
        },
        {
            "physical_transitions": 192,
            "acceptances": 0,
            "rejections": 0,
            "deadlines": 8,
        },
    ]
    (run / "updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write(
        run / "result.json",
        {
            "physical_transitions_this_invocation": 128,
            "physical_transitions_lineage": 192,
        },
    )
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    reporting.finalize_report(report, invocation=invocation, run=run, traces=[])
    training = _read(report / "summary.json")["training"]
    assert training["acceptance_numerator"] == 1
    assert training["acceptance_denominator"] == 10
    assert training["acceptance_rate"] == pytest.approx(0.1, rel=0, abs=1e-15)
    assert training["latest_cumulative_physical_transitions"] == 192
    assert training["physical_transitions_this_source_invocation"] == 128
    assert training["physical_transitions_lineage"] == 192


def test_zero_completed_episodes_have_zero_denominator_and_undefined_rate(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "updates.jsonl").write_text(
        '{"acceptances":0,"rejections":0,"deadlines":0}\n'
    )
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    reporting.finalize_report(report, invocation=invocation, run=run, traces=[])
    training = _read(report / "summary.json")["training"]
    assert training["acceptance_denominator"] == 0
    assert training["acceptance_rate"] is None


def test_valid_compact_episode_survives_rich_trace_copy_limit(tmp_path):
    trace = _write(tmp_path / "trace.json", _trace())
    invocation = _invocation()
    report = _initialize(tmp_path / "report", invocation)
    capture = reporting.finalize_report(
        report, invocation=invocation, run=None, traces=[trace], max_bytes=16
    )
    assert capture["status"] == "partial"
    assert capture["counts"]["scored_episodes"] == 1
    assert capture["counts"]["captured_traces"] == 0
    episode = _lines(report / "episodes.jsonl")[0]
    assert episode["rich_trace"] is None
    assert episode["outcome"]["semantic_status"] == "accepted"


def test_refinalization_preserves_notes_and_replaces_only_generated_outcome(tmp_path):
    invocation = _invocation("failed")
    report = _initialize(tmp_path / "report", invocation)
    reporting.finalize_report(report, invocation=invocation, run=None, traces=[])
    with (report / "README.md").open("a") as stream:
        stream.write("\nOperator: shared GPU was busy.\n")
    reporting.finalize_report(report, invocation=invocation, run=None, traces=[])
    text = (report / "README.md").read_text()
    assert text.count("## Recorded outcome") == 1
    assert text.count("Operator: shared GPU was busy.") == 1
    assert "**failed**" in text
