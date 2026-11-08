"""Saved physical evidence must survive reload and expose semantic mismatches."""

import copy
import json

import numpy as np
import pytest

from jaxolotl.experiments.contract_control.contracts import get_contract
from jaxolotl.experiments.contract_control.replay import replay_trace
from jaxolotl.experiments.contract_control.trace import (
    extract_propositions,
    load_trace,
    save_trace,
    validate_trace,
)
from jaxolotl.experiments.contract_control.verify import verify


@pytest.fixture
def accepted_trace():
    """Hand-authored right/right path visits d then b; no policy is claimed."""
    letters = np.zeros((7, 7, 12), dtype=np.int32)
    letters[0, 1, 3] = 1
    letters[0, 2, 1] = 1
    labels = [[], ["d"], ["b"]]
    frames = []
    for step, q in enumerate((0, 1, 2)):
        grid = np.concatenate(
            (
                np.roll(letters, (3, 3 - step), axis=(0, 1)),
                np.zeros((7, 7, 1), dtype=np.int32),
            ),
            axis=-1,
        )
        grid[3, 3, -1] = 1
        frames.append(
            {
                "physical_step": step,
                "position": [0, step],
                "propositions": labels[step],
                "monitor_state": q,
                "monitor_name": ("wait_d_avoid_f", "wait_b", "accepted")[step],
                "remaining_steps": 75 - step,
                "policy_observation": {
                    "grid": grid.tolist(),
                    "monitor": np.eye(4)[q].tolist(),
                    "remaining": [(75 - step) / 75],
                },
                "semantic_status": "accepted" if step == 2 else "pending",
            }
        )
    decisions = [
        {
            "physical_step": step,
            "internal_decision_index": step - 1,
            "input_frame_index": step - 1,
            "action": 0,
            "action_name": "right",
            "action_probabilities": [0.25] * 4,
            "policy_value": 0.0,
            "old_monitor": step - 1,
            "next_monitor": step,
            "reward": float(step == 2),
        }
        for step in (1, 2)
    ]
    contract = get_contract("phi2")
    return {
        "schema_version": 1,
        "track": "contract_ppo",
        "checkpoint": {"bundle_path": "illustrative_fixture_only", "manifest": {}},
        "contract": {
            "contract_id": "phi2",
            "formula": contract.formula,
            "formula_hash": contract.formula_hash,
        },
        "scenario": {
            "identity": "hand_authored_fixture",
            "split": "development",
            "index": 0,
        },
        "evaluation": {"seed": 0, "inference": "sampled", "physical_horizon": 75},
        "layout": letters.tolist(),
        "frames": frames,
        "decisions": decisions,
        "outcome": {
            **verify("phi2", labels).to_dict(),
            "execution_status": "specialist_completion",
            "task_stop_reason": "acceptance",
            "physical_transitions": 2,
            "internal_decisions": 2,
            "reward_return": 1.0,
            "monitor_verifier_agree": True,
        },
    }


def test_event_extractor_reads_known_cells_and_empty_start():
    letters = np.zeros((7, 7, 12), dtype=np.int32)
    letters[0, 6, 5] = 1
    letters[6, 0, 11] = 1

    assert extract_propositions(letters, np.array([0, 0])) == ()
    assert extract_propositions(letters, np.array([0, 6])) == ("f",)
    assert extract_propositions(letters, np.array([6, 0])) == ("l",)
    letters[0, 6, 1] = 1
    with pytest.raises(ValueError, match="zero or one"):
        extract_propositions(letters, np.array([0, 6]))


def test_saved_trace_replays_without_checkpoint_access(tmp_path, accepted_trace):
    path = tmp_path / "trace.json"
    written = save_trace(path, accepted_trace)

    assert load_trace(path) == written
    text = replay_trace(path)
    assert "Earliest acceptance: 2" in text
    assert "specialist_completion" in text
    assert "illustrative_fixture_only" in text
    assert "wait_b" in text
    with pytest.raises(FileExistsError):
        save_trace(path, accepted_trace)


def test_missing_or_changed_saved_bytes_are_rejected(tmp_path, accepted_trace):
    path = tmp_path / "trace.json"
    save_trace(path, accepted_trace)
    modified = json.loads(path.read_text())
    modified["frames"][1]["propositions"] = []
    path.write_text(json.dumps(modified))

    with pytest.raises(ValueError, match="hash"):
        load_trace(path)


@pytest.mark.parametrize("field", ["propositions", "position", "policy_grid"])
def test_physical_and_recorded_event_disagreement_is_not_repaired(
    accepted_trace, field
):
    changed = copy.deepcopy(accepted_trace)
    if field == "propositions":
        changed["frames"][1][field] = []
    elif field == "position":
        changed["frames"][1][field] = [0, 0]
    else:
        changed["frames"][1]["policy_observation"]["grid"][3][3][3] = 0

    with pytest.raises(ValueError, match="disagree"):
        validate_trace(changed)


def test_short_trace_cannot_be_reported_as_physical_deadline(accepted_trace):
    accepted_trace["outcome"]["execution_status"] = "physical_deadline"
    accepted_trace["outcome"]["task_stop_reason"] = "deadline"

    with pytest.raises(ValueError, match="exactly 75"):
        validate_trace(accepted_trace)


def test_saved_semantic_disagreement_remains_visible(accepted_trace):
    # This deliberately inconsistent training-monitor record is diagnostic data.
    # Its physical trace and independently reported acceptance remain unchanged.
    accepted_trace["frames"][-1]["monitor_state"] = 1
    accepted_trace["frames"][-1]["monitor_name"] = "wait_b"
    accepted_trace["frames"][-1]["policy_observation"]["monitor"] = [0, 1, 0, 0]
    accepted_trace["decisions"][-1]["next_monitor"] = 1
    accepted_trace["outcome"]["monitor_verifier_agree"] = False
    accepted_trace["outcome"]["task_stop_reason"] = "irreversible_rejection"

    validate_trace(accepted_trace)
    assert accepted_trace["outcome"]["semantic_status"] == "accepted"
    assert accepted_trace["outcome"]["task_stop_reason"] == "irreversible_rejection"
