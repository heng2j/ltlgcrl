"""Frozen native LetterWorld reset banks with physical-identity overlap checks."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jaxolotl.environments.environment import EnvObservation
from jaxolotl.environments.letter_world.letter_world import (
    EnvParams,
    EnvState,
    LetterWorld,
    ObsFeatures,
)
from jaxolotl.environments.wrappers.wrapper import EnvWrapper

SOURCE_COMMIT = "4f03c8fa533512fd5ab1b5885333532f5a03656e"


def physical_identity(letters: np.ndarray, position: np.ndarray) -> str:
    """Hash canonical integer map/start bytes, independently of split or formula."""
    digest = hashlib.sha256()
    for value in (letters, position):
        array = np.asarray(value, dtype="<i4")
        digest.update(str(array.shape).encode() + b"\0" + array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ScenarioBank:
    """Validated native maps and empty starts belonging to one frozen split."""

    letters: np.ndarray
    positions: np.ndarray
    identities: tuple[str, ...]
    split: str
    seed: int
    content_hash: str

    @property
    def size(self) -> int:
        """Number of physical scenarios, not layout–contract assignments."""
        return len(self.identities)

    def state(self, index: int) -> EnvState:
        """Materialize a scenario for native dynamics and rendering."""
        return EnvState(
            position=jnp.asarray(self.positions[index]),
            letters=jnp.asarray(self.letters[index]),
        )


def load_bank(path: Path) -> ScenarioBank:
    """Load and verify a bank; reject changed maps, duplicate IDs or nonempty starts."""
    with np.load(path, allow_pickle=False) as saved:
        letters = saved["letters"].copy()
        positions = saved["positions"].copy()
        metadata = json.loads(str(saved["metadata"].item()))
    count = len(letters)
    if (
        count == 0
        or letters.shape != (count, 7, 7, 12)
        or positions.shape != (count, 2)
    ):
        raise ValueError("Expected nonempty native 7×7 LetterWorld bank")
    if letters.dtype != np.int32 or positions.dtype != np.int32:
        raise ValueError("Bank arrays must retain int32 dtype")
    if np.any((letters != 0) & (letters != 1)) or np.any(letters.sum(-1) > 1):
        raise ValueError("Invalid native letter assignments")
    if not np.all(letters.sum((1, 2)) == 2) or np.any(positions != 0):
        raise ValueError(
            "Bank must preserve two occurrences per letter and native start"
        )
    if np.any(letters[:, 0, 0]):
        raise ValueError("Nonempty starts require a separately named intervention")
    ids = tuple(
        physical_identity(grid, pos)
        for grid, pos in zip(letters, positions, strict=True)
    )
    content_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if len(set(ids)) != count or list(ids) != metadata["identities"]:
        raise ValueError("Duplicate or changed scenario identities")
    if (
        content_hash != metadata["content_hash"]
        or metadata["source_commit"] != SOURCE_COMMIT
    ):
        raise ValueError("Bank provenance/hash mismatch")
    letters.flags.writeable = positions.flags.writeable = False
    return ScenarioBank(
        letters, positions, ids, metadata["split"], metadata["seed"], content_hash
    )


def generate_banks(
    directory: Path, sizes: dict[str, int] | None = None
) -> dict[str, Path]:
    """Sample native resets, deduplicate across splits, and persist immutable banks.

    Generation consumes no physical transitions. Seeds specify generation only;
    the actual layout/start hashes establish non-overlap. Existing outputs refuse
    replacement, so a held-out bank cannot be silently regenerated.
    """
    sizes = {"train": 4096, "development": 16, "final": 128} if sizes is None else sizes
    if set(sizes) != {"train", "development", "final"} or any(
        type(n) is not int or n <= 0 for n in sizes.values()
    ):
        raise ValueError("Provide positive sizes for all three scenario splits")
    directory.mkdir(parents=True, exist_ok=False)
    env = LetterWorld()
    params = env.default_params

    @eqx.filter_jit
    def sample(keys, environment, parameters):
        return jax.vmap(environment.sample_reset, in_axes=(0, None, None, None))(
            keys, None, parameters, None
        )

    seen: set[str] = set()
    outputs = {}
    for split, seed in zip(
        ("train", "development", "final"), (42, 43, 44), strict=True
    ):
        requested = sizes[split]
        key = jax.random.PRNGKey(seed)
        grids, positions, identities = [], [], []
        # Reject only duplicate physical identities, before any policy outcomes.
        for _ in range(4 * ((requested + 31) // 32)):
            key, sample_key = jax.random.split(key)
            states = sample(jax.random.split(sample_key, 32), env, params)
            for grid, position in zip(
                np.asarray(states.letters), np.asarray(states.position), strict=True
            ):
                identity = physical_identity(grid, position)
                if identity in seen:
                    continue
                seen.add(identity)
                grids.append(grid)
                positions.append(position)
                identities.append(identity)
                if len(grids) == requested:
                    break
            if len(grids) == requested:
                break
        if len(grids) != requested:
            raise RuntimeError(f"Scenario candidate cap reached for {split}")
        metadata = {
            "schema_version": 1,
            "split": split,
            "seed": seed,
            "source_commit": SOURCE_COMMIT,
            "identities": identities,
            "content_hash": hashlib.sha256("\n".join(identities).encode()).hexdigest(),
            "contracts": ["phi1", "phi2", "phi4"],
            "grid_size": 7,
            "letter_frequency": 2,
            "initial_event": "process_L(s0)",
        }
        path = directory / f"{split}.npz"
        np.savez_compressed(
            path,
            letters=np.stack(grids),
            positions=np.stack(positions),
            metadata=np.array(json.dumps(metadata, sort_keys=True)),
        )
        load_bank(path)
        outputs[split] = path
    return outputs


class ScenarioResetWrapper(EnvWrapper):
    """Select a frozen native descriptor uniformly at each reset."""

    letters: jax.Array
    positions: jax.Array

    def __init__(self, env: LetterWorld, bank: ScenarioBank):
        super().__init__(env, uses_state=False)
        self.letters = jnp.asarray(bank.letters)
        self.positions = jnp.asarray(bank.positions)

    @eqx.filter_jit
    def reset(
        self, key: jax.Array, state, params: EnvParams, options=None
    ) -> tuple[EnvState, EnvObservation[ObsFeatures]]:
        """Sample one bank row; no simulator or learned lookahead is used."""
        del state, options
        index = jax.random.randint(key, (), 0, len(self.letters))
        result = EnvState(position=self.positions[index], letters=self.letters[index])
        return result, self._env.compute_obs(result, params)
