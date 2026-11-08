"""Selected JaxGCRL losses adapted to four categorical physical actions.

Derived from MichalBortkiewicz/JaxGCRL at
741db42542f07589f464b2633f18fd169c113589, agents/crl/losses.py.
Copyright 2023 FLAIR; Apache-2.0, see LICENSES/Apache-2.0.txt and
THIRD_PARTY_NOTICES.md. Modified: Equinox-compatible pure losses, exact categorical
expectation, separate temperature gradient, and explicit diagnostic components.
Only the selected forward-InfoNCE/negative-norm recipe is implemented.
"""

from math import log
from typing import NamedTuple

import jax
import jax.numpy as jnp

TARGET_ENTROPY = log(2.0)
INITIAL_LOG_ALPHA = 0.0
NUM_ACTIONS = 4


class ContrastiveMetrics(NamedTuple):
    """Separate classification and regularization from retrieval diagnostics."""

    classification_loss: jax.Array
    regularizer: jax.Array
    diagonal_accuracy: jax.Array
    positive_score: jax.Array
    negative_score: jax.Array


def negative_norm(x: jax.Array, y: jax.Array) -> jax.Array:
    """Return source-smoothed negative Euclidean distance over the last axis."""
    return -jnp.sqrt(jnp.sum((x - y) ** 2, axis=-1) + 1e-6)


def forward_infonce(logits: jax.Array) -> jax.Array:
    """Classify each row's diagonal goal among B columns of a (B, B) matrix."""
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError("InfoNCE requires a square (B, B) logit matrix.")
    if logits.shape[0] < 2:
        raise ValueError("InfoNCE requires at least two valid action anchors.")
    return -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))


def contrastive_loss(
    state_action_repr: jax.Array,
    goal_repr: jax.Array,
    penalty_coeff: float = 0.1,
) -> tuple[jax.Array, ContrastiveMetrics]:
    """Compute the selected source loss for two (B, D) embedding arrays.

    Inputs contain only valid pairs, with the positive goal on each diagonal.
    Repeated goals are retained. Both the norm's smoothing and the regularizer's
    separate 1e-6 logit shift reproduce the pinned source expressions.
    """
    if state_action_repr.ndim != 2 or state_action_repr.shape != goal_repr.shape:
        raise ValueError("Critic embeddings must have matching (B, D) shapes.")
    logits = negative_norm(state_action_repr[:, None, :], goal_repr[None, :, :])
    classification = forward_infonce(logits)
    logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
    regularizer = penalty_coeff * jnp.mean(logsumexp**2)
    size = logits.shape[0]
    positive = jnp.mean(jnp.diag(logits))
    negative = (jnp.sum(logits) - jnp.trace(logits)) / (size * (size - 1))
    metrics = ContrastiveMetrics(
        classification,
        regularizer,
        jnp.mean(jnp.argmax(logits, axis=1) == jnp.arange(size)),
        positive,
        negative,
    )
    return classification + regularizer, metrics


def categorical_entropy(logits: jax.Array) -> jax.Array:
    """Return exact entropy in nats for each four-logit distribution."""
    if logits.ndim < 1 or logits.shape[-1] != NUM_ACTIONS:
        raise ValueError("Categorical CRL requires four physical-action logits.")
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)


def actor_loss(
    logits: jax.Array, action_scores: jax.Array, log_alpha: jax.Array
) -> jax.Array:
    """Minimize the exact four-action expectation, updating actor logits only.

    Both inputs have shape (B, 4). ``action_scores[:, a]`` must come from the
    critic evaluated on one-hot action a, never a relaxed probability vector.
    Critic scores and temperature are stopped; gradients flow through all actor
    probabilities without a sampled categorical action or a tanh correction.
    """
    if logits.ndim != 2 or logits.shape != action_scores.shape or logits.shape[0] < 1:
        raise ValueError("Actor logits and scores must have matching (B, 4) shapes.")
    if logits.shape[-1] != NUM_ACTIONS:
        raise ValueError("Categorical CRL requires four physical actions.")
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    alpha = jax.lax.stop_gradient(jnp.exp(log_alpha))
    scores = jax.lax.stop_gradient(action_scores)
    return jnp.mean(jnp.sum(jnp.exp(log_probs) * (alpha * log_probs - scores), axis=-1))


def temperature_loss(
    log_alpha: jax.Array,
    logits: jax.Array,
    target_entropy: float = TARGET_ENTROPY,
) -> jax.Array:
    """Update log-temperature only, increasing alpha when entropy is too low.

    ``target_entropy`` is a construction-time scalar in [0, log(4)]. The approved
    initial target log(2) is an untuned demonstration choice. Gradient descent
    follows dL/dlog_alpha = alpha * (H - target), preserving the source sign.
    """
    if not 0.0 <= target_entropy <= log(NUM_ACTIONS):
        raise ValueError("Target entropy must lie in [0, log(4)].")
    error = jnp.mean(categorical_entropy(logits)) - target_entropy
    return jnp.exp(log_alpha) * jax.lax.stop_gradient(error)
