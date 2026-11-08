"""Independently score physical traces by searching temporal witness intervals.

This module imports contract definitions but no online monitor, native automaton,
reward, or controller. Strong until requires its left operand on [start, witness),
not at the witness event. Failure to find a completed witness is not itself an
irreversible violation. Physical deadlines and controller stops belong to the
execution record, not this semantic evaluator.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from jaxolotl.experiments.contract_control.contracts import (
    get_contract,
    normalize_propositions,
)

type SemanticStatus = Literal["accepted", "pending", "irrevocably_violated"]
type Events = tuple[frozenset[str], ...]


@dataclass(frozen=True)
class VerificationResult:
    """Semantic outcome with event-indexed witnesses and clause diagnostics.

    ``earliest_acceptance`` counts physical transitions when event zero is L(s0).
    Witness indices use the same convention. Partial witnesses can be present
    for pending outcomes; they do not certify the complete contract. Dictionaries
    are owned by this result, and ``to_dict`` returns independent copies.
    """

    contract_id: str
    semantic_status: SemanticStatus
    earliest_acceptance: int | None
    witness_indices: dict[str, int]
    clause_outcomes: dict[str, str]
    diagnostics: tuple[str, ...]
    event_count: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible outcome without exposing the owned dictionaries."""
        return {
            "contract_id": self.contract_id,
            "semantic_status": self.semantic_status,
            "earliest_acceptance": self.earliest_acceptance,
            "witness_indices": dict(self.witness_indices),
            "clause_outcomes": dict(self.clause_outcomes),
            "diagnostics": list(self.diagnostics),
            "event_count": self.event_count,
        }


def _absent(events: Events, proposition: str, start: int, stop: int) -> bool:
    """Check a half-open witness interval directly against the observed trace."""
    return all(proposition not in events[index] for index in range(start, stop))


def _positions(events: Events, proposition: str) -> tuple[int, ...]:
    return tuple(index for index, labels in enumerate(events) if proposition in labels)


def _verify_phi1(events: Events) -> VerificationResult:
    # Search c endpoints first so the selected a/c witness finishes earliest.
    ac_witness = next(
        (
            (a_time, c_time)
            for c_time in _positions(events, "c")
            for a_time in _positions(events, "a")
            if a_time <= c_time and _absent(events, "b", a_time, c_time)
        ),
        None,
    )
    d_time = next(iter(_positions(events, "d")), None)
    witnesses = {}
    if ac_witness is not None:
        witnesses.update(zip(("a", "c"), ac_witness, strict=True))
    if d_time is not None:
        witnesses["d"] = d_time
    accepted = ac_witness is not None and d_time is not None
    earliest = max(ac_witness[1], d_time) if accepted else None
    return VerificationResult(
        contract_id="phi1",
        semantic_status="accepted" if accepted else "pending",
        earliest_acceptance=earliest,
        witness_indices=witnesses,
        clause_outcomes={
            "F (a & (!b U c))": "satisfied" if ac_witness is not None else "pending",
            "F d": "satisfied" if d_time is not None else "pending",
        },
        diagnostics=()
        if accepted
        else (
            "A later a,c witness and a d event can still complete this contract; "
            "failed a candidates do not make a finite prefix irrevocable.",
        ),
        event_count=len(events),
    )


def _verify_phi2(events: Events) -> VerificationResult:
    valid_d = tuple(
        index for index in _positions(events, "d") if _absent(events, "f", 0, index)
    )
    witness = next(
        (
            (d_time, b_time)
            for b_time in _positions(events, "b")
            for d_time in valid_d
            if d_time <= b_time
        ),
        None,
    )
    # Once a valid d exists, later f events cannot invalidate that witness.
    extendable = bool(valid_d) or _absent(events, "f", 0, len(events))
    status: SemanticStatus = "pending" if extendable else "irrevocably_violated"
    witnesses = {"d": valid_d[0]} if valid_d else {}
    diagnostics = (
        (
            "A valid d witness awaits b."
            if valid_d
            else "A future d,b witness remains possible.",
        )
        if extendable
        else (
            "An f event occurred before every possible d witness; no continuation repairs this prefix.",
        )
    )
    if witness is not None:
        status = "accepted"
        witnesses = dict(zip(("d", "b"), witness, strict=True))
        diagnostics = ()
    return VerificationResult(
        contract_id="phi2",
        semantic_status=status,
        earliest_acceptance=witness[1] if witness is not None else None,
        witness_indices=witnesses,
        clause_outcomes={
            "F d": "satisfied" if _positions(events, "d") else "pending",
            "!f U (d & F b)": "satisfied" if witness is not None else status,
        },
        diagnostics=diagnostics,
        event_count=len(events),
    )


def _verify_phi4(events: Events) -> VerificationResult:
    valid_b = tuple(
        index for index in _positions(events, "b") if _absent(events, "a", 0, index)
    )
    valid_bd = tuple(
        (b_time, d_time)
        for d_time in _positions(events, "d")
        for b_time in valid_b
        if b_time <= d_time and _absent(events, "c", b_time, d_time)
    )
    witness = next(
        (
            (b_time, d_time, f_time)
            for f_time in _positions(events, "f")
            for b_time, d_time in valid_bd
            if d_time <= f_time and _absent(events, "e", d_time, f_time)
        ),
        None,
    )
    pending_b = _absent(events, "a", 0, len(events))
    pending_d = tuple(
        index for index in valid_b if _absent(events, "c", index, len(events))
    )
    pending_f = tuple(
        pair for pair in valid_bd if _absent(events, "e", pair[1], len(events))
    )
    extendable = pending_b or bool(pending_d) or bool(pending_f)
    status: SemanticStatus = "pending" if extendable else "irrevocably_violated"
    # Expose one deepest viable partial witness, never a claim of acceptance.
    witnesses = {}
    if pending_d:
        witnesses["b"] = pending_d[0]
    if pending_f:
        witnesses = dict(zip(("b", "d"), pending_f[0], strict=True))
    if witness is not None:
        status = "accepted"
        witnesses = dict(zip(("b", "d", "f"), witness, strict=True))
    diagnostics = ()
    if status == "pending":
        diagnostics = (
            "At least one b, b/d, or b/d/f witness continuation remains possible.",
        )
    elif status == "irrevocably_violated":
        diagnostics = (
            "Every possible b, b/d, and b/d/f witness continuation is blocked.",
        )
    return VerificationResult(
        contract_id="phi4",
        semantic_status=status,
        earliest_acceptance=witness[2] if witness is not None else None,
        witness_indices=witnesses,
        clause_outcomes={"!a U (b & (!c U (d & (!e U f))))": status},
        diagnostics=diagnostics,
        event_count=len(events),
    )


_VERIFY = {"phi1": _verify_phi1, "phi2": _verify_phi2, "phi4": _verify_phi4}


def verify(contract_id: str, events: Sequence[Iterable[str]]) -> VerificationResult:
    """Score the observed physical prefix without imposing an execution deadline.

    Args:
        contract_id: One of phi1, phi2, or phi4.
        events: Initial label L(s0), followed by one label for each executed
            physical transition. Do not include epsilon decisions, padding,
            reset observations from another episode, or discarded simulator
            branches. Each event contains native proposition names; simultaneous
            labels are supported. An empty sequence is an unobserved prefix.

    Returns:
        Acceptance with the earliest witness completion, a pending obligation,
        or an irreversible logical violation. Pending at a physical deadline is
        unsuccessful within the horizon, not an irreversible semantic violation.
        Logical extendability does not establish physical reachability.

    Raises:
        ValueError: If the contract ID or any proposition event is invalid.
    """
    get_contract(contract_id)
    labels = tuple(normalize_propositions(event) for event in events)
    return _VERIFY[contract_id](labels)
