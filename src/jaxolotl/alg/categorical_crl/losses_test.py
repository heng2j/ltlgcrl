"""Independent numeric controls for the selected loss and categorical gradients."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxolotl.alg.categorical_crl.losses import (
    actor_loss,
    contrastive_loss,
    forward_infonce,
    negative_norm,
    temperature_loss,
)


def test_selected_loss_matches_small_array_source_equations():
    states = jnp.array([[0.0], [2.0]])
    goals = jnp.array([[0.0], [1.0]])
    scores = -np.sqrt(np.array([[0.0, 1.0], [4.0, 1.0]]) + 1e-6)
    row_normalizers = np.logaddexp.reduce(scores, axis=1)
    expected_classification = np.mean(row_normalizers - np.diag(scores))
    expected_regularizer = 0.1 * np.mean((row_normalizers + 1e-6) ** 2)

    total, metrics = jax.jit(contrastive_loss)(states, goals)

    np.testing.assert_allclose(
        metrics.classification_loss, expected_classification, rtol=0, atol=2e-7
    )
    np.testing.assert_allclose(
        metrics.regularizer, expected_regularizer, rtol=0, atol=2e-8
    )
    np.testing.assert_allclose(
        total, expected_classification + expected_regularizer, rtol=0, atol=2e-7
    )
    np.testing.assert_allclose(
        negative_norm(states[0], goals[0]), -0.001, rtol=0, atol=1e-9
    )


def test_regularizer_retains_separate_source_logit_shift():
    _, metrics = contrastive_loss(jnp.zeros((4, 1)), jnp.zeros((4, 1)))
    expected = 0.1 * (math.log(4) - 0.001 + 1e-6) ** 2
    # Missing the separate shift changes this value by about 2.8e-7.
    np.testing.assert_allclose(metrics.regularizer, expected, rtol=0, atol=6e-8)


def test_categorical_gradient_favors_known_scores_and_freezes_other_owners():
    logits = jnp.zeros((1, 4))
    scores = jnp.array([[0.0, 1.0, 2.0, 3.0]])
    actor_grad, score_grad, alpha_grad = jax.grad(actor_loss, argnums=(0, 1, 2))(
        logits, scores, jnp.asarray(0.0)
    )
    np.testing.assert_allclose(
        actor_grad, [[0.375, 0.125, -0.125, -0.375]], rtol=0, atol=1e-7
    )
    np.testing.assert_array_equal(score_grad, jnp.zeros_like(scores))
    assert float(alpha_grad) == 0.0
    np.testing.assert_allclose(
        actor_loss(logits, scores, jnp.asarray(0.0)),
        -math.log(4) - 1.5,
        rtol=0,
        atol=2e-7,
    )


@pytest.mark.parametrize(
    "logits, sign",
    [(jnp.zeros((1, 4)), 1), (jnp.array([[20.0, -20.0, -20.0, -20.0]]), -1)],
)
def test_temperature_descent_direction_and_actor_detachment(logits, sign):
    alpha_grad, actor_grad = jax.grad(temperature_loss, argnums=(0, 1))(
        jnp.asarray(0.0), logits
    )
    assert float(alpha_grad) * sign > 0
    np.testing.assert_array_equal(actor_grad, jnp.zeros_like(logits))


def test_identical_goal_columns_cancel_only_classification_gradient():
    states = jnp.array([[0.0], [1.0], [2.0]])
    goals = jnp.full((3, 1), 3.0)

    def classification(values):
        return forward_infonce(negative_norm(values[:, None], goals[None]))

    np.testing.assert_allclose(classification(states), math.log(3), rtol=0, atol=2e-7)
    np.testing.assert_allclose(jax.grad(classification)(states), 0.0, rtol=0, atol=1e-7)
    assert (
        np.max(
            np.abs(jax.grad(lambda values: contrastive_loss(values, goals)[0])(states))
        )
        > 1e-3
    )


def test_partial_duplicate_goals_still_supply_discriminative_gradient():
    states = jnp.array([[0.2], [1.0], [2.0]])
    goals = jnp.array([[0.0], [0.0], [2.0]])
    gradient = jax.grad(
        lambda values: forward_infonce(negative_norm(values[:, None], goals[None]))
    )(states)
    assert np.max(np.abs(gradient)) > 1e-2


def test_invalid_categorical_entropy_target_is_rejected():
    with pytest.raises(ValueError, match="Target entropy"):
        temperature_loss(jnp.asarray(0.0), jnp.zeros((2, 4)), target_entropy=-2.0)
