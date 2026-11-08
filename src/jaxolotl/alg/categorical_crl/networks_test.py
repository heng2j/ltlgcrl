"""Exercise the actual four-action and transformed actor interfaces."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jaxolotl.alg.categorical_crl.losses import actor_loss, negative_norm
from jaxolotl.alg.categorical_crl.networks import CategoricalActor, MonitorCritic
from jaxolotl.alg.categorical_crl.types import CRLInput


def test_four_onehot_scores_and_actor_gradient_ownership():
    actor_key, critic_key = jax.random.split(jax.random.key(13))
    actor = CategoricalActor((7, 7, 13), 4, key=actor_key)
    critic = MonitorCritic((7, 7, 13), 4, key=critic_key)
    state = CRLInput(jnp.zeros((7, 7, 13)), jax.nn.one_hot(0, 4), jnp.array([1.0]))
    goal = jax.nn.one_hot(2, 4)

    @eqx.filter_jit
    def evaluate_scores(value, inputs, command):
        return value.action_scores(inputs, command)

    scores = evaluate_scores(critic, state, goal)
    expected = jnp.stack(
        [
            negative_norm(
                critic.encode_state_action(state, jax.nn.one_hot(a, 4)),
                critic.encode_goal(goal),
            )
            for a in range(4)
        ]
    )
    np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-6)
    assert scores.shape == (4,)

    def objective(models):
        policy, value = models
        return actor_loss(
            policy(state, goal)[None],
            value.action_scores(state, goal)[None],
            jnp.asarray(0.0),
        )

    actor_grad, critic_grad = eqx.filter_grad(objective)((actor, critic))
    assert any(np.any(np.asarray(leaf) != 0) for leaf in jax.tree.leaves(actor_grad))
    for leaf in jax.tree.leaves(critic_grad):
        np.testing.assert_array_equal(leaf, np.zeros_like(leaf))

    batch = jax.tree.map(lambda array: jnp.stack([array, array]), state)

    @eqx.filter_jit
    def evaluate_actor(policy, inputs, commands):
        return jax.vmap(policy)(inputs, commands)

    logits = evaluate_actor(actor, batch, jnp.stack([goal, goal]))
    assert logits.shape == (2, 4)
    assert np.isfinite(logits).all()
