"""Published contract identities and LetterWorld's physical event alphabet.

The formulas are the selected subset in ``conf/formulas/letter_world/finite.yaml``.
Sharing these definitions does not share acceptance logic between the online
monitor and the independent offline verifier.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType

NATIVE_PROPOSITIONS = tuple("abcdefghijkl")
ALPHABET = tuple(frozenset({letter}) for letter in NATIVE_PROPOSITIONS) + (frozenset(),)


@dataclass(frozen=True)
class ContractSpec:
    """A fixed contract identity; its hash covers the exact formula text."""

    contract_id: str
    formula: str

    @property
    def formula_hash(self) -> str:
        """Return the SHA-256 digest of the UTF-8 formula text."""
        return hashlib.sha256(self.formula.encode("utf-8")).hexdigest()


CONTRACTS = MappingProxyType(
    {
        "phi1": ContractSpec("phi1", "F (a & (!b U c)) & F d"),
        "phi2": ContractSpec("phi2", "(F d) & (!f U (d & F b))"),
        "phi4": ContractSpec("phi4", "!a U (b & (!c U (d & (!e U f))))"),
    }
)


def get_contract(contract_id: str) -> ContractSpec:
    """Return a selected contract, rejecting unknown IDs with ``ValueError``."""
    if not isinstance(contract_id, str) or contract_id not in CONTRACTS:
        raise ValueError(f"Unknown contract ID: {contract_id!r}")
    return CONTRACTS[contract_id]


def normalize_propositions(propositions: Iterable[str]) -> frozenset[str]:
    """Copy one physical label and reject symbols outside LetterWorld's alphabet.

    A single-letter string is accepted as shorthand for its singleton label.
    Empty iterables represent empty labels. Multiple simultaneous propositions
    are supported by the host semantics, although native LetterWorld supplies
    at most one. Multi-letter strings are refused to avoid ambiguous events.
    """
    if isinstance(propositions, str):
        if propositions not in NATIVE_PROPOSITIONS:
            raise ValueError("A string event must be one native proposition")
        return frozenset({propositions})
    try:
        labels = tuple(propositions)
    except TypeError as error:
        raise ValueError(
            "A proposition event must be an iterable of symbols"
        ) from error
    if any(
        not isinstance(label, str) or label not in NATIVE_PROPOSITIONS
        for label in labels
    ):
        raise ValueError("Propositions must be native LetterWorld symbols a through l")
    return frozenset(labels)
