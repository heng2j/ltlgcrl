"""Native action/event boundary checks for the saved physical rollout protocol."""

import hashlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jaxolotl.alg.contract_ppo.model import ContractModel
from jaxolotl.environments.letter_world.letter_world import EnvState, LetterWorld
from jaxolotl.experiments.contract_control.monitor import build_monitor
from jaxolotl.experiments.contract_control.rollout import rollout_policy
from jaxolotl.experiments.contract_control.scenarios import (
    ScenarioBank,
    physical_identity,
)
from jaxolotl.experiments.contract_control.trace import extract_propositions


def test_native_wrap_actions_and_event_extraction_match_known_cells():
    env = LetterWorld()
    letters = jnp.zeros((7, 7, 12), dtype=jnp.int32)
    letters = letters.at[0, 6, 5].set(1).at[6, 0, 11].set(1)
    initial = EnvState(position=jnp.array([0, 0], dtype=jnp.int32), letters=letters)
    cases = [(2, [0, 6], 5, "f"), (3, [6, 0], 11, "l")]
    for action, position, proposition_id, label in cases:
        transition = env.step(
            jax.random.PRNGKey(0),
            initial,
            jnp.array(action, dtype=jnp.int32),
            env.default_params,
        )

        np.testing.assert_array_equal(transition.state.position, position)
        np.testing.assert_array_equal(
            transition.propositions, [proposition_id, *([-1] * 11)]
        )
        assert extract_propositions(
            np.asarray(letters), np.asarray(transition.state.position)
        ) == (label,)
        assert not bool(transition.done)
        np.testing.assert_array_equal(
            transition.terminal_observation.features.grid,
            transition.observation.features.grid,
        )


def test_actual_model_rollout_crosses_compiled_boundary_and_stops_at_rejection():
    env = LetterWorld()
    monitor = build_monitor("phi2")
    model = ContractModel(
        env.observation_spec(), monitor.num_states, jax.random.PRNGKey(0)
    )
    output_layer = model.actor.action_probs.layers[-1]
    # Keep the actual network and categorical sampler. A controlled finite output
    # bias makes the sampled action down; this fixture does not represent learning.
    model = eqx.tree_at(
        lambda candidate: (
            candidate.actor.action_probs.layers[-1].weight,
            candidate.actor.action_probs.layers[-1].bias,
        ),
        model,
        (
            jnp.zeros_like(output_layer.weight),
            jnp.array([0, 100, 0, 0], dtype=jnp.float32),
        ),
    )
    letters = np.zeros((1, 7, 7, 12), dtype=np.int32)
    letters[0, 1, 0, 5] = 1  # f immediately below the empty initial cell.
    positions = np.zeros((1, 2), dtype=np.int32)
    identity = physical_identity(letters[0], positions[0])
    # A known unit-test map, not a sampled training/evaluation scenario bank.
    bank = ScenarioBank(
        letters,
        positions,
        (identity,),
        "development",
        0,
        hashlib.sha256(identity.encode()).hexdigest(),
    )

    episode = rollout_policy(model, monitor, bank, scenario_index=0, seed=17)

    assert episode["evaluation"]["inference"] == "sampled"
    assert episode["outcome"]["physical_transitions"] == 1
    assert episode["outcome"]["task_stop_reason"] == "irreversible_rejection"
    assert episode["outcome"]["semantic_status"] == "irrevocably_violated"
    assert episode["outcome"]["monitor_verifier_agree"]
    assert episode["frames"][-1]["position"] == [1, 0]
    assert episode["frames"][-1]["propositions"] == ["f"]
    decision = episode["decisions"][0]
    assert decision["action"] == 1
    assert decision["reward"] == 0
    assert decision["wrapper_terminated"]
    assert not decision["wrapper_truncated"]
    assert (
        decision["terminal_observation"] == episode["frames"][-1]["policy_observation"]
    )
    np.testing.assert_array_equal(
        decision["terminal_observation"]["monitor"], [0, 0, 0, 1]
    )
    assert np.isfinite(decision["policy_value"])
    assert np.isfinite(decision["action_probabilities"]).all()
    successor, _ = jax.random.split(jax.random.PRNGKey(17))
    _, expected_action_key, _ = jax.random.split(successor, 3)
    np.testing.assert_array_equal(
        decision["action_key"], jax.random.key_data(expected_action_key)
    )
