"""Host-owned FIFO replay of complete task episodes and real terminal frames.

Discounted future-goal sampling derives from JaxGCRL commit
741db42542f07589f464b2633f18fd169c113589, agents/crl/crl.py:flatten_batch.
Copyright 2023 FLAIR; Apache-2.0, see LICENSES/Apache-2.0.txt and
THIRD_PARTY_NOTICES.md. Modified: complete-episode windows, uniformly sampled
valid action anchors, explicit terminal frames, padding exclusion, and host FIFO.

Capacity counts executed physical transitions, not frames or supervised pairs.
Complete episodes are evicted together, so occupancy can be below the cap by up
to 74 records. Host sampling is a simplicity tradeoff, not a throughput claim.
The runner owns unfinished episode assembly and its checkpoint separately.
"""

import json
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import numpy as np

from jaxolotl.alg.categorical_crl.types import CRLInput, ReplayBatch

HORIZON = 75
DISCOUNT = 0.99
SELF_WEIGHT = 1e-5
DEFAULT_CAPACITY = 65_536
DEFAULT_PREFILL = 2_048
StopReason = Literal["accepted", "rejected", "deadline"]


@dataclass(frozen=True)
class Episode:
    """Caller-owned episode arrays; replay copies valid data on admission.

    Unpadded storage has T+1 grids/monitor IDs and T integer actions. Optional
    boolean masks permit padded storage but must select contiguous prefixes with
    exactly one more real frame than action. The last real frame is the actual
    terminal next-observation, before reset. ``episode_id`` increases within its
    contract namespace. The collector owns semantic validation of the stop reason.
    """

    contract_id: str
    monitor_hash: str
    grid: np.ndarray
    monitor_ids: np.ndarray
    actions: np.ndarray
    stop_reason: StopReason
    episode_id: int
    frame_valid: np.ndarray | None = None
    action_valid: np.ndarray | None = None


def future_goal_probabilities(length: int, anchor_index: int) -> np.ndarray:
    """Return weights over the T+1 real frames, including source self-weight.

    A real action anchor t < T can select itself with weight 1e-5 or each future
    frame k <= T with weight .99**(k-t). No repeated absorbing frames are added.
    This normalized finite-window statistic is not task-acceptance probability.
    """
    if type(length) is not int or not 1 <= length <= HORIZON:
        raise ValueError("Episode length must be an integer in [1, 75].")
    if type(anchor_index) is not int or not 0 <= anchor_index < length:
        raise ValueError(
            "Anchor must have a real action and at least one future frame."
        )
    weights = np.zeros(length + 1, dtype=np.float64)
    weights[anchor_index] = SELF_WEIGHT
    offsets = np.arange(1, length - anchor_index + 1)
    weights[anchor_index + 1 :] = DISCOUNT**offsets
    return weights / weights.sum()


def _prefix_length(mask: np.ndarray | None, size: int, name: str) -> int:
    if mask is None:
        return size
    array = np.asarray(mask)
    if array.dtype != np.bool_ or array.shape != (size,):
        raise ValueError(f"{name} must be a boolean mask of shape ({size},).")
    length = int(array.sum())
    if not np.array_equal(array, np.arange(size) < length):
        raise ValueError(f"{name} must select a contiguous prefix.")
    return length


def _check_rng(rng: np.random.Generator) -> None:
    if (
        not isinstance(rng, np.random.Generator)
        or type(rng.bit_generator) is not np.random.PCG64
    ):
        raise ValueError(
            "Replay requires a NumPy Generator with PCG64 for checkpoint replay."
        )


class FullEpisodeReplay:
    """Retain one contract's completed episodes and sample only valid anchors.

    Sampling is with replacement and uniform over real action records, not over
    episodes. Future goals stay within the selected episode and include its
    terminal frame. No-future anchors are rejected on admission. ``sample`` runs
    on the host and transfers one batch to JAX; it is not a jitted operation.
    """

    def __init__(
        self,
        contract_id: str,
        monitor_hash: str,
        num_states: int,
        *,
        capacity: int = DEFAULT_CAPACITY,
        prefill: int = DEFAULT_PREFILL,
        grid_shape: tuple[int, int, int] = (7, 7, 13),
    ):
        if not isinstance(contract_id, str) or not contract_id:
            raise ValueError("contract_id must be a nonempty string.")
        if not isinstance(monitor_hash, str) or not monitor_hash:
            raise ValueError(
                "monitor_hash must identify the serialized monitor encoding."
            )
        if type(num_states) is not int or num_states < 2:
            raise ValueError("num_states must be an integer of at least two.")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer of real transitions.")
        if type(prefill) is not int or not 1 <= prefill <= capacity:
            raise ValueError("prefill must be an integer between one and capacity.")
        if len(grid_shape) != 3 or any(type(v) is not int or v < 1 for v in grid_shape):
            raise ValueError("grid_shape must contain three positive integers.")
        self.contract_id = contract_id
        self.monitor_hash = monitor_hash
        self.num_states = num_states
        self.capacity = capacity
        self.prefill = prefill
        self.grid_shape = tuple(grid_shape)
        self._episodes: deque[Episode] = deque()
        self._size = 0
        self._last_episode_id = -1
        self._grid_dtype: np.dtype | None = None

    def __len__(self) -> int:
        """Count retained executed physical transitions, excluding terminal frames."""
        return self._size

    @property
    def ready(self) -> bool:
        """Whether the retained real transition count meets the prefill threshold."""
        return self._size >= self.prefill

    def add(self, episode: Episode) -> None:
        """Validate, copy, and append one complete episode before FIFO eviction.

        Mismatched contract/monitor namespaces, invalid masks, missing terminal
        frames, and invalid action/monitor IDs are refused without modifying
        replay. The collector must supply one episode, without an internal reset;
        frame values alone cannot prove that provenance. Source arrays may be
        reused after this returns.
        """
        owned = self._validated_copy(episode)
        length = len(owned.actions)
        while self._size + length > self.capacity:
            self._size -= len(self._episodes.popleft().actions)
        self._episodes.append(owned)
        self._size += length
        self._last_episode_id = owned.episode_id
        self._grid_dtype = owned.grid.dtype

    def _validated_copy(self, episode: Episode) -> Episode:
        if (
            episode.contract_id != self.contract_id
            or episode.monitor_hash != self.monitor_hash
        ):
            raise ValueError(
                "Episode belongs to a different contract or monitor encoding."
            )
        if (
            type(episode.episode_id) is not int
            or not self._last_episode_id < episode.episode_id <= np.iinfo(np.int32).max
        ):
            raise ValueError("episode_id must increase and fit in int32.")
        grid = np.asarray(episode.grid)
        monitors = np.asarray(episode.monitor_ids)
        actions = np.asarray(episode.actions)
        if grid.ndim != 4 or grid.shape[1:] != self.grid_shape:
            raise ValueError("Episode grids must have shape (frames, H, W, C).")
        if monitors.shape != (len(grid),) or actions.ndim != 1:
            raise ValueError(
                "Monitor IDs must match frames and actions must be a vector."
            )
        if (episode.frame_valid is None) != (episode.action_valid is None):
            raise ValueError("Provide both frame and action masks, or neither.")
        frames = _prefix_length(episode.frame_valid, len(grid), "frame_valid")
        length = _prefix_length(episode.action_valid, len(actions), "action_valid")
        if not 1 <= length <= min(HORIZON, self.capacity) or frames != length + 1:
            raise ValueError(
                "A complete episode needs T real actions and T+1 real frames, 1 <= T <= 75."
            )
        if episode.stop_reason not in ("accepted", "rejected", "deadline"):
            raise ValueError(
                "A completed task needs an accepted, rejected, or deadline stop reason."
            )
        if episode.stop_reason == "deadline" and length != HORIZON:
            raise ValueError("A genuine deadline must contain 75 executed transitions.")
        grid, monitors, actions = grid[:frames], monitors[:frames], actions[:length]
        if grid.dtype.kind not in "biuf" or not np.isfinite(grid).all():
            raise ValueError(
                "Real grid frames must contain finite numeric observations."
            )
        if self._grid_dtype is not None and grid.dtype != self._grid_dtype:
            raise ValueError("Observation dtype must remain constant within replay.")
        if (
            monitors.dtype.kind not in "iu"
            or ((monitors < 0) | (monitors >= self.num_states)).any()
        ):
            raise ValueError("Monitor IDs must be integers in this encoding's range.")
        if actions.dtype.kind not in "iu" or ((actions < 0) | (actions >= 4)).any():
            raise ValueError(
                "Real actions must be integer physical-action IDs in [0, 4)."
            )
        return Episode(
            episode.contract_id,
            episode.monitor_hash,
            grid.copy(),
            monitors.astype(np.int32, copy=True),
            actions.astype(np.int32, copy=True),
            episode.stop_reason,
            episode.episode_id,
        )

    def sample(self, batch_size: int, rng: np.random.Generator) -> ReplayBatch:
        """Sample B valid action/future-goal pairs using the supplied PCG64 RNG.

        The same future goal supplies critic positives and actor training. The
        collector's commanded goal is separate and is never relabeled here.
        Caller owns RNG lifetime; ``save`` persists it alongside replay contents.
        """
        _check_rng(rng)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not self.ready:
            raise ValueError(
                "Replay has not reached its real-transition prefill threshold."
            )
        episodes = tuple(self._episodes)
        ends = np.cumsum([len(episode.actions) for episode in episodes])
        flat_indices = rng.integers(self._size, size=batch_size)
        episode_indices = np.searchsorted(ends, flat_indices, side="right")
        starts = np.concatenate([[0], ends[:-1]])
        anchors = flat_indices - starts[episode_indices]
        selected = [episodes[index] for index in episode_indices]
        goals = np.asarray(
            [
                rng.choice(
                    len(episode.grid),
                    p=future_goal_probabilities(len(episode.actions), int(anchor)),
                )
                for episode, anchor in zip(selected, anchors, strict=True)
            ],
            dtype=np.int32,
        )
        monitor_ids = np.asarray(
            [e.monitor_ids[t] for e, t in zip(selected, anchors, strict=True)]
        )
        goal_ids = np.asarray(
            [e.monitor_ids[k] for e, k in zip(selected, goals, strict=True)]
        )
        onehot = np.eye(self.num_states, dtype=np.float32)
        state = CRLInput(
            jnp.asarray(
                np.stack([e.grid[t] for e, t in zip(selected, anchors, strict=True)])
            ),
            jnp.asarray(onehot[monitor_ids]),
            jnp.asarray(((HORIZON - anchors) / HORIZON).astype(np.float32)[:, None]),
        )
        return ReplayBatch(
            state,
            jnp.asarray(
                [e.actions[t] for e, t in zip(selected, anchors, strict=True)],
                dtype=jnp.int32,
            ),
            jnp.asarray(onehot[goal_ids]),
            jnp.asarray([e.episode_id for e in selected], dtype=jnp.int32),
            jnp.asarray(anchors, dtype=jnp.int32),
            jnp.asarray(goals),
            jnp.asarray(
                [k == len(e.actions) for e, k in zip(selected, goals, strict=True)]
            ),
            jnp.asarray(goals == anchors),
            jnp.asarray(monitor_ids != goal_ids),
        )

    def save(self, path: str | Path, rng: np.random.Generator) -> None:
        """Write all retained frames/actions, namespace, and RNG to an NPZ file.

        This is replay continuation state only. The runner must also checkpoint
        optimizer/model state, JAX keys, pending episodes, and collection counters.
        NumPy pickle loading is never needed. The caller creates parent directories.
        """
        _check_rng(rng)
        episodes = tuple(self._episodes)
        metadata = {
            "version": 1,
            "horizon": HORIZON,
            "discount": DISCOUNT,
            "self_weight": SELF_WEIGHT,
            "sampling": "uniform_real_actions_full_episode_v1",
            "contract_id": self.contract_id,
            "monitor_hash": self.monitor_hash,
            "num_states": self.num_states,
            "capacity": self.capacity,
            "prefill": self.prefill,
            "grid_shape": self.grid_shape,
            "last_episode_id": self._last_episode_id,
            "lengths": [len(e.actions) for e in episodes],
            "episode_ids": [e.episode_id for e in episodes],
            "stop_reasons": [e.stop_reason for e in episodes],
            "rng_state": deepcopy(rng.bit_generator.state),
        }
        grids = (
            np.concatenate([e.grid for e in episodes])
            if episodes
            else np.empty((0, *self.grid_shape), dtype=np.int32)
        )
        monitors = (
            np.concatenate([e.monitor_ids for e in episodes])
            if episodes
            else np.empty(0, dtype=np.int32)
        )
        actions = (
            np.concatenate([e.actions for e in episodes])
            if episodes
            else np.empty(0, dtype=np.int32)
        )
        with Path(path).open("wb") as stream:
            np.savez_compressed(
                stream,
                metadata=json.dumps(metadata),
                grid=grids,
                monitor_ids=monitors,
                actions=actions,
            )

    @classmethod
    def load(cls, path: str | Path) -> tuple["FullEpisodeReplay", np.random.Generator]:
        """Restore replay and RNG, validating each retained episode before use."""
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata["version"] != 1:
                raise ValueError("Unsupported replay checkpoint version.")
            if (
                metadata["horizon"],
                metadata["discount"],
                metadata["self_weight"],
                metadata["sampling"],
            ) != (
                HORIZON,
                DISCOUNT,
                SELF_WEIGHT,
                "uniform_real_actions_full_episode_v1",
            ):
                raise ValueError(
                    "Replay checkpoint uses a different future-goal sampler."
                )
            replay = cls(
                metadata["contract_id"],
                metadata["monitor_hash"],
                metadata["num_states"],
                capacity=metadata["capacity"],
                prefill=metadata["prefill"],
                grid_shape=tuple(metadata["grid_shape"]),
            )
            lengths = metadata["lengths"]
            if any(
                type(length) is not int or not 1 <= length <= HORIZON
                for length in lengths
            ):
                raise ValueError("Invalid saved episode lengths.")
            grids, monitors, actions = (
                archive["grid"],
                archive["monitor_ids"],
                archive["actions"],
            )
            if (
                len(actions) != sum(lengths)
                or len(grids) != sum(lengths) + len(lengths)
                or len(monitors) != len(grids)
            ):
                raise ValueError(
                    "Replay checkpoint is missing action or terminal-frame data."
                )
            if len(actions) > replay.capacity:
                raise ValueError("Saved replay exceeds its real-transition capacity.")
            frame_start = action_start = 0
            for length, episode_id, stop in zip(
                lengths, metadata["episode_ids"], metadata["stop_reasons"], strict=True
            ):
                replay.add(
                    Episode(
                        replay.contract_id,
                        replay.monitor_hash,
                        grids[frame_start : frame_start + length + 1],
                        monitors[frame_start : frame_start + length + 1],
                        actions[action_start : action_start + length],
                        stop,
                        episode_id,
                    )
                )
                frame_start += length + 1
                action_start += length
            if metadata["last_episode_id"] != replay._last_episode_id:
                raise ValueError(
                    "Saved episode counter does not match retained replay."
                )
            rng = np.random.default_rng()
            rng.bit_generator.state = metadata["rng_state"]
            return replay, rng
