"""Small CRL diagnostic payloads for the future temporal learner's host logger.

This reducer consumes an actual replay batch and computed learner outputs. It
does not collect episodes or implement an end-to-end temporal training loop.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from jaxolotl.alg.categorical_crl.losses import ContrastiveMetrics, categorical_entropy
from jaxolotl.alg.categorical_crl.types import ReplayBatch
from jaxolotl.logging.metrics import summarize_histogram


class UpdateDiagnostics(NamedTuple):
    """Actual learner outputs; the caller records whether the actor update applied."""

    critic_metrics: ContrastiveMetrics
    actor_logits: jax.Array
    log_alpha: jax.Array
    actor_loss: jax.Array
    temperature_loss: jax.Array
    critic_gradients: PyTree
    actor_gradients: PyTree
    temperature_gradient: jax.Array
    actor_update_applied: jax.Array


def summarize_update(
    batch: ReplayBatch,
    learner: UpdateDiagnostics,
    *,
    accepting_state: int,
    replay_size: jax.Array,
    sampled_records_total: jax.Array,
    physical_transitions_total: jax.Array,
) -> dict:
    """Reduce a real B-anchor update without changing sampling or parameters.

    Critic positives and actor examples share the selected recipe's sampled
    future goals. A step containing any accepting actor example is a third,
    distinct counter. Callers sum these counts over updates; do not average
    batch fractions and present the result as a cumulative count.
    """
    (
        critic_metrics,
        actor_logits,
        log_alpha,
        actor_loss,
        temperature_loss,
        critic_gradients,
        actor_gradients,
        temperature_gradient,
        actor_update_applied,
    ) = learner
    size, num_goals = batch.goals.shape
    if size < 1 or actor_logits.shape != (size, 4):
        raise ValueError("Expected B replay anchors and B×4 actor logits")
    if type(accepting_state) is not int or not 0 <= accepting_state < num_goals:
        raise ValueError("accepting_state must identify this monitor's canonical goal")
    goal_ids = jnp.argmax(batch.goals, axis=-1)
    counts = jnp.bincount(goal_ids, length=num_goals)
    accepting = jnp.sum(goal_ids == accepting_state)
    unique = jnp.sum(counts > 0)

    def finite(tree):
        leaves = jax.tree.leaves(tree)
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))

    scalars = {
        "crl/classification_loss": critic_metrics.classification_loss,
        "crl/regularizer": critic_metrics.regularizer,
        "crl/critic_loss": critic_metrics.classification_loss
        + critic_metrics.regularizer,
        "crl/actor_loss": actor_loss,
        "crl/temperature_loss": temperature_loss,
        "crl/entropy": categorical_entropy(actor_logits).mean(),
        "crl/alpha": jnp.exp(log_alpha),
        "crl/critic_gradients_finite": finite(critic_gradients),
        "crl/actor_gradients_finite": finite(actor_gradients),
        "crl/temperature_gradient_finite": jnp.isfinite(temperature_gradient),
        "crl/diagonal_accuracy_diagnostic_only": critic_metrics.diagonal_accuracy,
        "crl/positive_score": critic_metrics.positive_score,
        "crl/negative_score": critic_metrics.negative_score,
        "crl/valid_anchors": jnp.asarray(size),
        "crl/terminal_goals": batch.terminal_goal.sum(),
        "crl/self_pairs": batch.self_pair.sum(),
        "crl/changed_monitor_pairs": batch.changed_monitor.sum(),
        "crl/unchanged_monitor_pairs": (~batch.changed_monitor).sum(),
        "crl/accepting_critic_positives": accepting,
        "crl/accepting_actor_examples": accepting,
        "crl/actor_batches_with_accepting_examples": (accepting > 0).astype(jnp.int32),
        "crl/actor_update_applied": actor_update_applied,
        "crl/actor_steps_with_accepting_examples": (
            (accepting > 0) & actor_update_applied
        ).astype(jnp.int32),
        "crl/distinct_goal_ids": unique,
        "crl/duplicate_goal_fraction": 1 - unique / size,
        "crl/all_identical_goal_batch": unique == 1,
        "crl/replay_size": replay_size,
        "crl/sampled_records_total": sampled_records_total,
        "crl/physical_transitions_total": physical_transitions_total,
        "crl/replay_reuse": sampled_records_total
        / jnp.maximum(physical_transitions_total, 1),
        "crl/replay_reuse_defined": physical_transitions_total > 0,
    }
    for goal in range(num_goals):
        scalars[f"crl/monitor_goals/q_{goal}/count"] = counts[goal]
    return {
        "scalars": scalars,
        "histograms": {
            "crl/actor_entropy": summarize_histogram(categorical_entropy(actor_logits))
        },
    }
