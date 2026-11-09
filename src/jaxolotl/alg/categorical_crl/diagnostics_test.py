"""Coverage counters from independently enumerated replay-goal examples."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxolotl.alg.categorical_crl.diagnostics import UpdateDiagnostics, summarize_update
from jaxolotl.alg.categorical_crl.losses import ContrastiveMetrics
from jaxolotl.alg.categorical_crl.types import CRLInput, ReplayBatch


def test_acceptance_coverage_goal_diversity_and_gradient_flags():
    batch = ReplayBatch(
        CRLInput(jnp.zeros((4, 7, 7, 13)), jnp.eye(4), jnp.ones((4, 1))),
        jnp.zeros(4, dtype=jnp.int32),
        jnp.eye(4)[jnp.array([2, 2, 1, 0])],
        jnp.arange(4),
        jnp.zeros(4, dtype=jnp.int32),
        jnp.ones(4, dtype=jnp.int32),
        jnp.array([True, False, True, False]),
        jnp.array([False, False, False, True]),
        jnp.array([True, True, False, False]),
    )
    critic = ContrastiveMetrics(*[jnp.asarray(x) for x in (1.0, 0.1, 0.25, -1.0, -2.0)])
    learner = UpdateDiagnostics(
        critic,
        jnp.zeros((4, 4)),
        jnp.asarray(0.0),
        jnp.asarray(2.0),
        jnp.asarray(0.2),
        {"w": jnp.array([1.0, 2.0])},
        {"w": jnp.array([jnp.nan])},
        jnp.asarray(0.1),
        jnp.asarray(False),
    )
    result = jax.jit(
        lambda data: summarize_update(
            data,
            learner,
            accepting_state=2,
            replay_size=jnp.asarray(12),
            sampled_records_total=jnp.asarray(48),
            physical_transitions_total=jnp.asarray(24),
        )
    )(batch)
    values = result["scalars"]
    assert values["crl/accepting_critic_positives"] == 2
    assert values["crl/accepting_actor_examples"] == 2
    assert values["crl/actor_batches_with_accepting_examples"] == 1
    assert values["crl/actor_steps_with_accepting_examples"] == 0
    assert values["crl/duplicate_goal_fraction"] == 0.25
    assert not values["crl/all_identical_goal_batch"]
    assert values["crl/terminal_goals"] == 2
    assert values["crl/self_pairs"] == 1
    assert values["crl/changed_monitor_pairs"] == 2
    assert values["crl/unchanged_monitor_pairs"] == 2
    assert values["crl/critic_gradients_finite"]
    assert not values["crl/actor_gradients_finite"]
    np.testing.assert_array_equal(
        [values[f"crl/monitor_goals/q_{q}/count"] for q in range(4)], [1, 1, 2, 0]
    )
    np.testing.assert_allclose(values["crl/entropy"], np.log(4), rtol=0, atol=2e-7)
    assert values["crl/replay_reuse"] == 2
