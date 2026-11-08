"""Self-contained physical traces with independent semantic rescoring.

Saved physical layouts and positions are inspection data, separate from the
recorded policy inputs. Replaying a trace never requires a trained checkpoint.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from jaxolotl.experiments.contract_control.contracts import (
    NATIVE_PROPOSITIONS,
    get_contract,
)
from jaxolotl.experiments.contract_control.verify import verify

TRACE_SCHEMA_VERSION = 1
PHYSICAL_HORIZON = 75
ACTION_NAMES = ("right", "down", "left", "up")
ACTION_DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def extract_propositions(letters: np.ndarray, position: np.ndarray) -> tuple[str, ...]:
    """Read a physical event from native one-hot map channels at a concrete position.

    Args:
        letters: Native integer/bool map with shape [7, 7, 12], values zero/one,
            and at most one letter per cell. The input is not modified.
        position: Integer row/column array with shape [2], in bounds.

    Returns:
        The empty label or a singleton native proposition tuple.

    Raises:
        ValueError: If the map or position violates the physical representation.
    """
    grid = np.asarray(letters)
    pos = np.asarray(position)
    if grid.shape != (7, 7, 12) or grid.dtype.kind not in "ib":
        raise ValueError("A trace requires a native integer 7×7×12 letter map")
    if np.any((grid != 0) & (grid != 1)) or np.any(grid.sum(axis=-1) > 1):
        raise ValueError("A native cell must contain zero or one proposition")
    if (
        pos.shape != (2,)
        or pos.dtype.kind not in "iu"
        or np.any((pos < 0) | (pos >= 7))
    ):
        raise ValueError(
            "A physical position must contain two in-bounds integer indices"
        )
    return tuple(
        NATIVE_PROPOSITIONS[index] for index in np.flatnonzero(grid[tuple(pos)])
    )


def trace_content_hash(trace: Mapping[str, object]) -> str:
    """Hash all trace fields except the hash field using canonical JSON."""
    payload = {key: value for key, value in trace.items() if key != "content_hash"}
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _require_count(value: object, name: str, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    return value


def _validate_frame(
    frame: dict, letters: np.ndarray, index: int, contract_id: str, events: list
) -> None:
    if (
        frame.get("physical_step") != index
        or type(frame.get("physical_step")) is not int
    ):
        raise ValueError(
            "Trace frames must include initial event zero and consecutive physical steps"
        )
    actual = extract_propositions(letters, np.asarray(frame["position"]))
    if frame.get("propositions") != list(actual):
        raise ValueError(
            f"Recorded propositions disagree with the physical state at step {index}"
        )
    events.append(actual)
    if frame.get("semantic_status") != verify(contract_id, events).semantic_status:
        raise ValueError(
            f"Recorded semantic status disagrees with independent scoring at step {index}"
        )
    if frame.get("remaining_steps") != PHYSICAL_HORIZON - index:
        raise ValueError("Recorded remaining physical time is inconsistent")
    observation = frame["policy_observation"]
    grid = np.asarray(observation["grid"])
    position = np.asarray(frame["position"])
    relative = np.roll(letters, (3 - position).tolist(), axis=(0, 1))
    expected_grid = np.concatenate((relative, np.zeros((7, 7, 1), dtype=int)), axis=-1)
    expected_grid[3, 3, -1] = 1
    if grid.dtype.kind not in "ib" or not np.array_equal(grid, expected_grid):
        raise ValueError(
            f"Saved policy grid disagrees with native observation construction at step {index}"
        )
    monitor = np.asarray(observation["monitor"])
    if monitor.ndim != 1 or not len(monitor):
        raise ValueError("Saved policy monitor must be a nonempty vector")
    q = _require_count(frame["monitor_state"], "monitor_state", len(monitor) - 1)
    if not np.array_equal(monitor, np.eye(len(monitor))[q]):
        raise ValueError(
            "Saved policy monitor is not the recorded state's one-hot encoding"
        )
    remaining = np.asarray(observation["remaining"])
    if remaining.shape != (1,) or not np.allclose(
        remaining, [(PHYSICAL_HORIZON - index) / PHYSICAL_HORIZON], rtol=0, atol=1e-7
    ):
        raise ValueError("Saved policy remaining-time input is inconsistent")


def _validate_decision(decision: dict, before: dict, after: dict, index: int) -> None:
    if (
        decision.get("physical_step") != index
        or decision.get("input_frame_index") != index - 1
    ):
        raise ValueError("Decision indices do not match the physical frame pair")
    if decision.get("internal_decision_index") != index - 1:
        raise ValueError("PPO has exactly one policy decision per physical transition")
    action = _require_count(decision["action"], "action", len(ACTION_NAMES) - 1)
    if decision.get("action_name") != ACTION_NAMES[action]:
        raise ValueError("Action name disagrees with native action ordering")
    expected_position = (np.asarray(before["position"]) + ACTION_DELTAS[action]) % 7
    if not np.array_equal(after["position"], expected_position):
        raise ValueError("Saved positions disagree with the executed native movement")
    if (
        decision.get("old_monitor") != before["monitor_state"]
        or decision.get("next_monitor") != after["monitor_state"]
    ):
        raise ValueError("Decision monitor IDs do not match their physical frames")
    probabilities = np.asarray(decision["action_probabilities"])
    if (
        probabilities.shape != (4,)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError(
            "Saved action probabilities must be a finite four-action distribution"
        )


def _validate_header(trace: dict) -> str:
    if trace.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError("Unsupported trace schema")
    contract_record = trace["contract"]
    if not isinstance(contract_record, dict):
        raise ValueError("Trace contract must be an object")
    contract = get_contract(contract_record["contract_id"])
    if (
        contract_record.get("formula") != contract.formula
        or contract_record.get("formula_hash") != contract.formula_hash
    ):
        raise ValueError("Trace contract identity differs from its formula")
    evaluation = trace["evaluation"]
    if (
        not isinstance(evaluation, dict)
        or evaluation.get("physical_horizon") != PHYSICAL_HORIZON
    ):
        raise ValueError("Trace must declare the 75-physical-transition protocol")
    if evaluation.get("inference") not in ("sampled", "greedy"):
        raise ValueError("Trace must identify its inference convention")
    return contract.contract_id


def _validate_outcome(
    outcome: dict, contract_id: str, events: list, decisions: list
) -> None:
    independent = verify(contract_id, events).to_dict()
    if any(outcome.get(key) != value for key, value in independent.items()):
        raise ValueError("Saved outcome disagrees with independent trace scoring")
    if outcome.get("physical_transitions") != len(decisions) or outcome.get(
        "internal_decisions"
    ) != len(decisions):
        raise ValueError("Saved execution counts disagree with the physical trace")
    reason = outcome.get("task_stop_reason")
    expected_execution = {
        "acceptance": "specialist_completion",
        "irreversible_rejection": "specialist_completion",
        "deadline": "physical_deadline",
    }
    if (
        reason not in expected_execution
        or outcome.get("execution_status") != expected_execution[reason]
    ):
        raise ValueError("Unknown or inconsistent PPO episode stopping status")
    if reason == "deadline" and len(decisions) != PHYSICAL_HORIZON:
        raise ValueError("A physical deadline requires exactly 75 executed transitions")
    if not np.isclose(
        outcome["reward_return"],
        sum(row["reward"] for row in decisions),
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Saved reward return disagrees with transition rewards")


def validate_trace(trace: dict[str, object]) -> None:
    """Check physical events, saved inputs, action continuity, and offline outcomes.

    This does not certify that a checkpoint produced the recorded distribution.
    It also does not repair disagreements between training monitor IDs and the
    independent verifier: those remain explicit diagnostic evidence.
    """
    contract_id = _validate_header(trace)
    frames, decisions = trace["frames"], trace["decisions"]
    if not isinstance(frames, list) or not isinstance(decisions, list) or not frames:
        raise ValueError("Trace requires an initial frame and a list of decisions")
    if len(frames) != len(decisions) + 1 or len(decisions) > PHYSICAL_HORIZON:
        raise ValueError("Trace frame/decision counts violate the physical horizon")
    letters = np.asarray(trace["layout"])
    events = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError("Each physical frame must be an object")
        _validate_frame(frame, letters, index, contract_id, events)
        if index:
            _validate_decision(decisions[index - 1], frames[index - 1], frame, index)
    outcome = trace["outcome"]
    if not isinstance(outcome, dict):
        raise ValueError("Trace outcome must be an object")
    _validate_outcome(outcome, contract_id, events, decisions)


def save_trace(path: Path, trace: dict[str, object]) -> dict[str, object]:
    """Validate and save a complete trace, refusing to replace an existing file.

    Returns the record including its content hash. Serialization rejects NaN and
    infinity; callers must report numerical failures instead of saving them as
    apparently valid predictions.
    """
    validate_trace(trace)
    record = {**trace, "content_hash": trace_content_hash(trace)}
    encoded = json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    return record


def load_trace(path: Path) -> dict[str, object]:
    """Read a saved trace and verify its hash, physical events, and semantic score."""
    with path.open(encoding="utf-8") as stream:
        trace = json.load(stream)
    if not isinstance(trace, dict) or trace.get("content_hash") != trace_content_hash(
        trace
    ):
        raise ValueError("Trace content hash is missing or inconsistent")
    validate_trace(trace)
    return trace
