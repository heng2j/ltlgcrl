import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxolotl.alg.common.reach_avoid.jax_sequence import JaxReachAvoidSequence
from jaxolotl.alg.deep_ltl.wrappers.ldba_wrapper import LDBAWrapper, LDBAWrapperState
from jaxolotl.alg.deep_ltl.wrappers.sequence_wrapper import (
    SequenceState,
    SequenceWrapper,
)
from jaxolotl.environments.letter_world.letter_world import EnvState, LetterWorld
from jaxolotl.environments.wrappers.time_limit_wrapper import (
    TimeLimitState,
    TimeLimitWrapper,
)
from jaxolotl.ltl.automata.jax_ldba import JaxLDBA


def _physical_start():
    env = LetterWorld()
    letters = jnp.zeros((7, 7, 12), dtype=jnp.int32).at[0, 1, 5].set(1)
    state = EnvState(position=jnp.array([0, 0]), letters=letters)
    timed_state = TimeLimitState(state=state, timestep=jnp.asarray(74))
    observation = env.compute_obs(state, env.default_params)
    propositions = env.compute_propositions(state, env.default_params)
    return env, timed_state, observation, propositions


def _ldba_start(env, physical, observation, propositions):
    # State 0 rejects on f; state 1 is an absorbing sink. An epsilon edge also
    # enters that sink, exercising the selected-next-state termination check.
    transitions = jnp.zeros((2, 14), dtype=jnp.int32)
    transitions = transitions.at[0, 5].set(1).at[0, -1].set(1).at[1].set(1)
    ldba = JaxLDBA(
        num_states=jnp.asarray(2),
        initial_state=jnp.asarray(0),
        transitions=transitions,
        accepting=jnp.zeros((2, 13), dtype=bool),
        sink_states=jnp.array([False, True]),
        finite=jnp.asarray(True),
    )
    seq = JaxReachAvoidSequence(reach=jnp.array([[3]]), avoid=jnp.array([[-1]]))
    state = LDBAWrapperState(
        state=physical,
        ldba=ldba,
        state_to_seqs=seq,
        ldba_state=jnp.asarray(0),
        obs=observation,
        propositions=propositions,
    )
    return LDBAWrapper(TimeLimitWrapper(env)), state


@pytest.mark.parametrize("action, expected_sink", [(0, True), (1, False)])
def test_sink_entry_is_detected_on_physical_transition_75(action, expected_sink):
    env, physical, observation, propositions = _physical_start()
    wrapper, state = _ldba_start(env, physical, observation, propositions)

    transition = wrapper.step(
        jax.random.key(0),
        state,
        (jnp.asarray(action), jnp.asarray(False)),
        env.default_params,
    )

    assert bool(transition.terminated) is expected_sink
    assert bool(transition.truncated)
    assert bool(transition.info["is_sink"]) is expected_sink
    assert not bool(transition.info["old_is_sink"])
    assert int(transition.info["old_ldba_state"]) == 0
    assert int(transition.info["next_ldba_state"]) == int(expected_sink)
    assert int(transition.state.state.timestep) == 75
    assert bool(transition.info["physical_transition_executed"])


def test_epsilon_sink_entry_preserves_physical_state_and_deadline():
    env, physical, observation, propositions = _physical_start()
    wrapper, state = _ldba_start(env, physical, observation, propositions)

    transition = wrapper.step(
        jax.random.key(0),
        state,
        (jnp.asarray(0), jnp.asarray(True)),
        env.default_params,
    )

    assert bool(transition.terminated)
    assert bool(transition.info["is_sink"])
    assert not bool(transition.truncated)
    assert not bool(transition.info["physical_transition_executed"])
    assert int(transition.state.state.timestep) == 74
    assert float(transition.reward) == 0.0
    np.testing.assert_array_equal(transition.state.unwrapped().position, [0, 0])
    np.testing.assert_array_equal(transition.propositions, propositions)
    np.testing.assert_array_equal(
        transition.observation.features.grid, observation.features.grid
    )


def test_sequence_epsilon_does_not_execute_discarded_letter_event():
    env, physical, observation, propositions = _physical_start()
    # Epsilon followed by reaching f. The discarded physical action would visit
    # f and hit the deadline, but neither event belongs to this epsilon decision.
    seq = JaxReachAvoidSequence(
        reach=jnp.array([[13], [5]]), avoid=jnp.array([[-1], [-1]])
    )
    state = SequenceState(
        state=physical, seq=seq, obs=observation, propositions=propositions
    )

    transition = SequenceWrapper(TimeLimitWrapper(env)).step(
        jax.random.key(0),
        state,
        (jnp.asarray(0), jnp.asarray(True)),
        env.default_params,
    )

    assert not bool(transition.done)
    assert float(transition.reward) == 0.0
    assert int(transition.state.seq.reach[0, 0]) == 5
    assert int(transition.state.state.timestep) == 74
    assert not bool(transition.info["physical_transition_executed"])
    np.testing.assert_array_equal(transition.propositions, propositions)
    np.testing.assert_array_equal(transition.state.unwrapped().position, [0, 0])
