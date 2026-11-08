"""Monitor contracts checked against independent event-interval semantics."""

import itertools
import json

import numpy as np
import numpy.testing as npt
import pytest

from jaxolotl.experiments.contract_control.contracts import ALPHABET
from jaxolotl.experiments.contract_control.monitor import MonitorSpec, build_monitor
from jaxolotl.experiments.contract_control.verify import verify


@pytest.mark.parametrize(
    ("contract_id", "num_states"), [("phi1", 6), ("phi2", 4), ("phi4", 9)]
)
def test_native_table_matches_independent_short_word_semantics(contract_id, num_states):
    monitor = build_monitor(contract_id)
    assert monitor.transitions.shape == (num_states, 13)
    assert monitor.transitions.dtype == np.int32
    # All native relevant propositions plus empty; g..l have empty-label effects.
    columns = (*range(6), 12)
    for length in range(5):
        for word in itertools.product(columns, repeat=length):
            state = monitor.initial_state
            for column in word:
                state = int(monitor.transitions[state, column])
            verdict = verify(contract_id, [ALPHABET[column] for column in word])
            assert (state == monitor.accepting_state) == (
                verdict.semantic_status == "accepted"
            ), word
            assert (state in monitor.rejecting_states) == (
                verdict.semantic_status == "irrevocably_violated"
            ), word


@pytest.mark.parametrize(
    ("contract_id", "word", "status"),
    [
        ("phi1", "abacd", "accepted"),
        ("phi1", "abcd", "pending"),
        ("phi2", "dfb", "accepted"),
        ("phi2", "fdb", "irrevocably_violated"),
        ("phi4", "bcbdf", "accepted"),
        ("phi4", "bdedf", "accepted"),
        ("phi4", "bacbdf", "irrevocably_violated"),
    ],
)
def test_longer_retry_histories_and_shared_endpoints(contract_id, word, status):
    monitor = build_monitor(contract_id)
    state = monitor.initial_state
    for label in word:
        state = monitor.advance(state, label)

    assert verify(contract_id, list(word)).semantic_status == status
    assert (state == monitor.accepting_state) == (status == "accepted")
    assert (state in monitor.rejecting_states) == (status == "irrevocably_violated")


@pytest.mark.parametrize(
    ("contract_id", "events"),
    [
        ("phi1", [{"a", "b", "c"}, {"d"}]),
        ("phi2", [{"d", "f"}, {"b"}]),
        ("phi4", [{"a", "b"}, {"c", "d"}, {"e", "f"}]),
    ],
)
def test_host_monitor_allows_until_endpoint_coincidences(contract_id, events):
    monitor = build_monitor(contract_id)
    state = monitor.initial_state
    for labels in events:
        state = monitor.advance(state, labels)

    assert state == monitor.accepting_state
    assert verify(contract_id, events).semantic_status == "accepted"


@pytest.mark.parametrize("contract_id", ["phi1", "phi2", "phi4"])
def test_all_declared_states_are_reachable_and_terminal_states_absorb(contract_id):
    monitor = build_monitor(contract_id)
    reached = {monitor.initial_state}
    pending = [monitor.initial_state]
    while pending:
        state = pending.pop()
        for encoded_successor in monitor.transitions[state]:
            successor = int(encoded_successor)
            if successor not in reached:
                reached.add(successor)
                pending.append(successor)

    assert reached == set(range(monitor.num_states))
    for terminal in (monitor.accepting_state, *monitor.rejecting_states):
        npt.assert_array_equal(monitor.transitions[terminal], np.full(13, terminal))
    npt.assert_array_equal(monitor.transitions[:, 12], np.arange(monitor.num_states))
    for irrelevant_column in range(6, 12):
        npt.assert_array_equal(
            monitor.transitions[:, irrelevant_column], monitor.transitions[:, 12]
        )


@pytest.mark.parametrize("contract_id", ["phi1", "phi2", "phi4"])
def test_serialized_monitor_reload_retains_exact_state_ids(tmp_path, contract_id):
    monitor = build_monitor(contract_id)
    path = tmp_path / "monitor.json"
    path.write_text(monitor.to_json(), encoding="utf-8")

    restored = MonitorSpec.from_json(path.read_text(encoding="utf-8"))

    assert restored.to_dict() == monitor.to_dict()
    assert restored.content_hash == monitor.content_hash
    npt.assert_array_equal(restored.transitions, monitor.transitions)
    state = restored.initial_state
    for event in "bcbdf":
        state = restored.advance(state, event)
    assert (state == restored.accepting_state) == (
        verify(contract_id, list("bcbdf")).semantic_status == "accepted"
    )


@pytest.mark.parametrize(
    "field", ["state_names", "transitions", "formula", "content_hash", "initial_state"]
)
def test_serialized_semantic_drift_is_refused(field):
    record = json.loads(build_monitor("phi2").to_json())
    if field == "state_names":
        record[field][0], record[field][1] = record[field][1], record[field][0]
    elif field == "transitions":
        record[field][0][5] = 0
    elif field == "initial_state":
        record[field] = False  # Equality with integer zero must not bypass validation.
    else:
        record[field] = "changed"

    with pytest.raises(ValueError, match="content or hash"):
        MonitorSpec.from_dict(record)


def test_caller_cannot_mutate_the_transition_encoding():
    monitor = build_monitor("phi2")

    with pytest.raises(ValueError):
        monitor.transitions[0, 0] = 3
    with pytest.raises(ValueError):
        monitor.transitions.setflags(write=True)
    record = monitor.to_dict()
    record["transitions"][0][0] = 3
    assert monitor.advance(0, {"a"}) == 0


@pytest.mark.parametrize("state", [True, 1.0, -1, 4])
def test_invalid_host_states_are_refused(state):
    with pytest.raises(ValueError, match="state"):
        build_monitor("phi2").advance(state, ())
