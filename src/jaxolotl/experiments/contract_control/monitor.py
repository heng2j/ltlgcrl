"""Exact deterministic monitors for the three selected co-safe contracts.

These are proposed full-contract monitors, not native selected-plan states.
Alternative until witnesses remain live until their own prefix constraints fail.
The transition tables are host-built int32 arrays; callers can index their JAX
copies with traced state and native proposition IDs without executing Python.
"""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from jaxolotl.experiments.contract_control.contracts import (
    ALPHABET,
    get_contract,
    normalize_propositions,
)

_SCHEMA_VERSION = 1
_PHI1_STATES = (
    (False, False, False),
    (False, True, False),
    (False, False, True),
    (False, True, True),
    (True, False, False),
    (True, False, True),
)


def _advance_phi1(state: int, labels: frozenset[str]) -> int:
    completed, candidate, seen_d = _PHI1_STATES[state]
    # At the right endpoint c, b is allowed: until constrains [a_time, c_time).
    completed = completed or ((candidate or "a" in labels) and "c" in labels)
    candidate = not completed and (candidate or "a" in labels) and "b" not in labels
    seen_d = seen_d or "d" in labels
    return _PHI1_STATES.index((completed, candidate, seen_d))


def _advance_phi2(state: int, labels: frozenset[str]) -> int:
    if state in (2, 3):
        return state
    # A d endpoint can coexist with f; f is forbidden only strictly before d.
    if state == 0 and "d" in labels:
        state = 1
    if state == 1:
        return 2 if "b" in labels else 1
    return 3 if "f" in labels else 0


def _advance_phi4(state: int, labels: frozenset[str]) -> int:
    if state == 8:
        return state
    waiting_b = bool(state & 1)
    eligible_d = bool(state & 2) or (waiting_b and "b" in labels)
    eligible_f = bool(state & 4) or (eligible_d and "d" in labels)
    if eligible_f and "f" in labels:
        return 8
    # Preserve every viable alternative, even after another branch advances.
    waiting_b = waiting_b and "a" not in labels
    waiting_d = eligible_d and "c" not in labels
    waiting_f = eligible_f and "e" not in labels
    return int(waiting_b) | (int(waiting_d) << 1) | (int(waiting_f) << 2)


_ADVANCE = {"phi1": _advance_phi1, "phi2": _advance_phi2, "phi4": _advance_phi4}
_STATE_NAMES = {
    "phi1": (
        "pending",
        "a_candidate",
        "d_seen",
        "d_seen_a_candidate",
        "a_until_c_satisfied",
        "accepted",
    ),
    "phi2": ("wait_d_avoid_f", "wait_b", "accepted", "rejected"),
    "phi4": (
        "rejected",
        "wait_b",
        "wait_d",
        "wait_b_or_d",
        "wait_f",
        "wait_b_or_f",
        "wait_d_or_f",
        "wait_b_or_d_or_f",
        "accepted",
    ),
}


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, eq=False)
class MonitorSpec:
    """A versioned monitor with stable state IDs and an immutable transition table.

    Construct through ``build_monitor`` or the deserializers. ``initial_state``
    is the state before consuming L(s0). Table columns are singleton a through l
    followed by the empty label; rows are states in ``state_names`` order.
    The owned ``transitions`` array has dtype int32 and shape [num_states, 13].
    """

    contract_id: str
    formula: str
    state_names: tuple[str, ...]
    initial_state: int
    accepting_state: int
    rejecting_states: tuple[int, ...]
    transitions: NDArray[np.int32]

    @property
    def num_states(self) -> int:
        """Return the width of the monitor's one-hot state/goal encoding."""
        return len(self.state_names)

    @property
    def content_hash(self) -> str:
        """Hash the formula, event convention, alphabet, state IDs, and table."""
        return hashlib.sha256(
            _canonical_json(self._payload()).encode("utf-8")
        ).hexdigest()

    def advance(self, state: int, propositions: Iterable[str]) -> int:
        """Consume one label on the host, including simultaneous propositions.

        Args:
            state: A concrete integer state ID; booleans and out-of-range IDs
                are rejected. This helper is not a JAX-transformed function.
            propositions: One physical event as native proposition names.

        Returns:
            The exact successor ID. Accepting and rejecting states are absorbing.

        Raises:
            ValueError: If the state or proposition event is invalid.
        """
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, Integral):
            raise ValueError("Monitor state must be a concrete integer ID")
        if not 0 <= state < self.num_states:
            raise ValueError("Monitor state ID is out of range")
        return _ADVANCE[self.contract_id](
            int(state), normalize_propositions(propositions)
        )

    def _payload(self) -> dict[str, object]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "contract_id": self.contract_id,
            "formula": self.formula,
            "formula_hash": get_contract(self.contract_id).formula_hash,
            "event_convention": "initial_label_then_each_executed_physical_transition",
            "alphabet": [sorted(label) for label in ALPHABET],
            "state_encoding": "one_hot_in_state_names_order",
            "state_names": list(self.state_names),
            "initial_state": self.initial_state,
            "accepting_state": self.accepting_state,
            "rejecting_states": list(self.rejecting_states),
            "transition_dtype": "int32",
            "transitions": self.transitions.tolist(),
        }

    def to_dict(self) -> dict[str, object]:
        """Return an independent JSON-compatible record including its content hash."""
        return {**self._payload(), "content_hash": self.content_hash}

    def to_json(self) -> str:
        """Serialize this monitor using the canonical JSON representation."""
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, payload: object) -> "MonitorSpec":
        """Restore an exact supported monitor, refusing altered or stale encodings.

        All fields, scalar representations, table entries, and hashes must match
        the current version. Unsupported versions require an explicit migration;
        a valid hash alone does not authorize reinterpretation of replay q-IDs.

        Raises:
            ValueError: If the record is malformed or differs from this version.
        """
        if not isinstance(payload, dict):
            raise ValueError("A serialized monitor must be a JSON object")
        contract_id = payload.get("contract_id")
        if not isinstance(contract_id, str):
            raise ValueError("A serialized monitor requires a contract_id")
        expected = build_monitor(contract_id)
        try:
            encoded = _canonical_json(payload)
        except (TypeError, ValueError) as error:
            raise ValueError("A serialized monitor must contain JSON values") from error
        if encoded != expected.to_json():
            raise ValueError(
                "Monitor content or hash differs from the supported encoding"
            )
        return expected

    @classmethod
    def from_json(cls, payload: str) -> "MonitorSpec":
        """Restore canonical monitor content from JSON, refusing schema/hash drift."""
        return cls.from_dict(json.loads(payload))


def build_monitor(contract_id: str) -> MonitorSpec:
    """Build the fixed 6/4/9-state monitor for phi1/phi2/phi4 respectively.

    No simulator, policy, random key, or native selected plan is consulted.
    A phi1 prefix is always logically extendable, so phi1 has no rejecting state.
    Unknown contract IDs raise ``ValueError``.
    """
    contract = get_contract(contract_id)
    state_names = _STATE_NAMES[contract_id]
    rows = [
        [_ADVANCE[contract_id](state, label) for label in ALPHABET]
        for state in range(len(state_names))
    ]
    # Immutable bytes prevent both writable aliases and re-enabling array writes.
    storage = np.asarray(rows, dtype=np.int32).tobytes()
    transitions = np.frombuffer(storage, dtype=np.int32).reshape(
        len(state_names), len(ALPHABET)
    )
    initial_state = 1 if contract_id == "phi4" else 0
    accepting_state = state_names.index("accepted")
    rejecting_states = () if contract_id == "phi1" else (state_names.index("rejected"),)
    return MonitorSpec(
        contract_id=contract_id,
        formula=contract.formula,
        state_names=state_names,
        initial_state=initial_state,
        accepting_state=accepting_state,
        rejecting_states=rejecting_states,
        transitions=transitions,
    )
