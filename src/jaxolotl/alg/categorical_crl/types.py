"""Array contracts shared by categorical CRL networks and replay."""

from typing import NamedTuple

import jax


class CRLInput(NamedTuple):
    """One state, or a batch with a common leading axis on all three leaves.

    ``grid`` has trailing shape (H, W, C), preserving LetterWorld channels.
    ``monitor`` has trailing shape (Q,), using the checkpoint's monitor encoding.
    ``remaining`` has trailing shape (1,), normalized by the 75-transition horizon.
    The commanded goal is a separate Q-wide one-hot vector.
    """

    grid: jax.Array
    monitor: jax.Array
    remaining: jax.Array


class ReplayBatch(NamedTuple):
    """Valid action anchors and their sampled goals, with diagnostic provenance.

    Every field has leading batch axis B. Actions are integer IDs in [0, 4);
    ``goals`` has shape (B, Q). Indices refer to actual frames of a single episode,
    including its terminal frame. ``self_pair`` records the source diagonal
    fallback; ``terminal_goal`` includes accepting, rejecting, and deadline frames.
    """

    state: CRLInput
    actions: jax.Array
    goals: jax.Array
    episode_ids: jax.Array
    anchor_indices: jax.Array
    goal_indices: jax.Array
    terminal_goal: jax.Array
    self_pair: jax.Array
    changed_monitor: jax.Array
