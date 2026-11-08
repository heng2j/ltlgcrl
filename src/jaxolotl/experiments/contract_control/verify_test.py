"""Independent trace fixtures derived directly from strong-until semantics."""

import pytest

from jaxolotl.experiments.contract_control.verify import verify


@pytest.mark.parametrize(
    ("contract_id", "word", "status", "acceptance"),
    [
        ("phi1", "abacd", "accepted", 5),
        ("phi1", "dac", "accepted", 3),
        ("phi1", "abcd", "pending", None),
        ("phi1", "abc", "pending", None),
        ("phi2", "db", "accepted", 2),
        ("phi2", "bdb", "accepted", 3),
        ("phi2", "dfb", "accepted", 3),
        ("phi2", "fdb", "irrevocably_violated", None),
        ("phi2", "d", "pending", None),
        ("phi2", "bd", "pending", None),
        ("phi4", "bcbdf", "accepted", 5),
        ("phi4", "bdedf", "accepted", 5),
        ("phi4", "bdacf", "accepted", 5),
        ("phi4", "bacbdf", "irrevocably_violated", None),
        ("phi4", "a", "irrevocably_violated", None),
        ("phi4", "bc", "pending", None),
        ("phi4", "bde", "pending", None),
    ],
)
def test_hand_traces_preserve_witnesses_and_retries(
    contract_id, word, status, acceptance
):
    result = verify(contract_id, [(), *word])

    assert result.semantic_status == status
    assert result.earliest_acceptance == acceptance


@pytest.mark.parametrize(
    ("contract_id", "events", "expected"),
    [
        ("phi1", [{"a", "b", "c"}, {"d"}], {"a": 0, "c": 0, "d": 1}),
        ("phi2", [{"d", "f"}, {"b"}], {"d": 0, "b": 1}),
        ("phi4", [{"a", "b"}, {"c", "d"}, {"e", "f"}], {"b": 0, "d": 1, "f": 2}),
        ("phi4", [{"a", "b", "c", "d", "e", "f"}], {"b": 0, "d": 0, "f": 0}),
    ],
)
def test_until_excludes_its_right_endpoint_from_avoidance(
    contract_id, events, expected
):
    result = verify(contract_id, events)

    assert result.semantic_status == "accepted"
    assert result.witness_indices == expected
    assert result.earliest_acceptance == max(expected.values())


@pytest.mark.parametrize("contract_id", ["phi1", "phi2", "phi4"])
def test_unobserved_prefix_is_pending(contract_id):
    result = verify(contract_id, [])

    assert result.semantic_status == "pending"
    assert result.earliest_acceptance is None
    assert result.event_count == 0


@pytest.mark.parametrize(
    ("contract_id", "word"),
    [("phi1", "abacd"), ("phi2", "dfb"), ("phi2", "fdb"), ("phi4", "bcbdf")],
)
def test_empty_initial_label_is_neutral_and_shifts_event_indices(contract_id, word):
    unshifted = verify(contract_id, list(word))
    shifted = verify(contract_id, [(), *word])

    assert shifted.semantic_status == unshifted.semantic_status
    assert shifted.witness_indices == {
        name: index + 1 for name, index in unshifted.witness_indices.items()
    }
    if unshifted.earliest_acceptance is not None:
        assert shifted.earliest_acceptance == unshifted.earliest_acceptance + 1


def test_changed_start_label_is_consumed():
    assert (
        verify("phi2", [{"f"}, {"d"}, {"b"}]).semantic_status == "irrevocably_violated"
    )
    assert verify("phi2", [{"d"}, {"b"}]).earliest_acceptance == 1


def test_acceptance_on_transition_75_is_scored_before_deadline_reporting():
    events = [()] * 74 + [{"d"}, {"b"}]

    assert verify("phi2", events[:-1]).semantic_status == "pending"
    result = verify("phi2", events)
    assert result.semantic_status == "accepted"
    assert result.earliest_acceptance == 75


def test_deadline_does_not_turn_pending_into_irreversible_violation():
    events = [()] * 75 + [{"d"}]

    result = verify("phi2", events)
    assert result.semantic_status == "pending"
    assert result.earliest_acceptance is None
    assert result.witness_indices == {"d": 75}
    # The caller enforces the physical horizon; the verifier scores actual events.
    assert verify("phi2", [*events, {"b"}]).earliest_acceptance == 76


@pytest.mark.parametrize(
    ("contract_id", "word", "accepted_at"),
    [("phi1", "acdb", 3), ("phi2", "dbf", 2), ("phi4", "bdfaec", 3)],
)
def test_later_events_cannot_revoke_an_accepting_prefix(contract_id, word, accepted_at):
    result = verify(contract_id, [(), *word])

    assert result.semantic_status == "accepted"
    assert result.earliest_acceptance == accepted_at


def test_conjunction_reports_partial_satisfaction_without_joint_acceptance():
    result = verify("phi1", [(), "d", "a", "b", "c"])

    assert result.semantic_status == "pending"
    assert result.clause_outcomes == {"F (a & (!b U c))": "pending", "F d": "satisfied"}
    assert result.witness_indices == {"d": 1}


@pytest.mark.parametrize("event", [None, {"z"}, [1], "ab"])
def test_invalid_events_are_refused_instead_of_becoming_empty_labels(event):
    with pytest.raises(ValueError, match="proposition|Proposition|event"):
        verify("phi1", [event])


def test_unknown_contract_is_refused():
    with pytest.raises(ValueError, match="contract"):
        verify("phi3", [()])
