from dataclasses import replace
from typing import NamedTuple

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxolotl.alg.gcrl_ltl.eval.agent import GCRLAgent
from jaxolotl.alg.gcrl_ltl.reach_avoid.jax_gcrl_sequence import JaxGCRLSequence
from jaxolotl.environments.environment import EnvObservation


class _Features(NamedTuple):
    value: jax.Array


class _TablePolicy(eqx.Module):
    values: jax.Array
    probabilities: jax.Array

    def get_action(self, obs):
        return distrax.Categorical(probs=self.probabilities[obs.goal])

    def get_value(self, obs):
        return self.values[obs.goal]


def _agent(values, avoid_props=(1, 2), *, epsilon=False):
    policy = _TablePolicy(
        values=jnp.array(values),
        probabilities=jnp.array(
            [[0.1, 0.6, 0.2, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]]
        ),
    )
    seq = JaxGCRLSequence(
        reach=jnp.array([[[0]]]),
        avoid=jnp.array([[[-1]]]),
        reach_props=jnp.array([[0]]),
        avoid_props=jnp.asarray(avoid_props, dtype=jnp.int32)[None, None, :],
    )
    agent = GCRLAgent(
        model=policy,
        ldba_state=jnp.array([0]),
        seqs=seq,
        first_step_is_eps=jnp.array([False]),
        eps_enabled=jnp.array([epsilon]),
        vmap_choose_sequences=True,
        unsafe_threshold=0.95,
        gcvf=None,
    )
    return agent, EnvObservation(_Features(jnp.zeros((1,))))


def test_mask_removes_only_highest_value_avoid_action_and_reports_distribution():
    agent, obs = _agent([0.8, 0.96, 0.99])

    distribution, info = agent.get_action_with_diagnostics(obs)

    assert bool(info.triggered[0])
    assert bool(info.applied[0])
    assert int(info.masked_action[0]) == 2
    np.testing.assert_allclose(
        info.pre_mask_probabilities, [[0.1, 0.6, 0.2, 0.1]], rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        distribution.action_dist.probs,
        [[0.125, 0.75, 0.0, 0.125]],
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_array_equal(
        info.post_mask_probabilities, distribution.action_dist.probs
    )


def test_mask_off_preserves_unmasked_distribution_and_epsilon_choice():
    agent, obs = _agent([0.8, 0.96, 0.99], epsilon=True)
    disabled = replace(agent, physical_mask_enabled=False)

    native, _ = agent.get_action_with_diagnostics(obs)
    unmasked, info = disabled.get_action_with_diagnostics(obs)

    assert bool(info.triggered[0])
    assert not bool(info.applied[0])
    assert int(info.masked_action[0]) == -1
    np.testing.assert_allclose(
        unmasked.action_dist.probs, [[0.1, 0.6, 0.2, 0.1]], rtol=1e-6, atol=1e-7
    )
    np.testing.assert_array_equal(
        native.epsilon_dist.prob(1), unmasked.epsilon_dist.prob(1)
    )
    assert bool(unmasked.mode()[1][0])


@pytest.mark.parametrize(
    "values, avoids",
    [
        ([0.8, 0.95, 0.9], (1, 2)),
        ([0.99, 0.96, 0.98], (1, 2)),
        ([0.8, 0.99, 0.99], (-1, -1)),
        ([0.8, 0.99, 0.99], ()),
    ],
    ids=["strict-threshold", "goal-more-valuable", "padding", "no-avoid-slots"],
)
def test_mask_does_not_trigger_without_valid_strict_value_conditions(values, avoids):
    agent, obs = _agent(values, avoids)

    distribution, info = agent.get_action_with_diagnostics(obs)

    assert not bool(info.triggered[0])
    assert int(info.masked_action[0]) == -1
    np.testing.assert_allclose(
        distribution.action_dist.probs, [[0.1, 0.6, 0.2, 0.1]], rtol=1e-6, atol=1e-7
    )
