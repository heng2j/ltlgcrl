"""Frozen PPO evaluation on one physical scenario, preserving terminal frames."""

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jaxolotl.alg.contract_ppo.model import ContractModel
from jaxolotl.alg.contract_ppo.wrapper import ContractObservation, ContractWrapper
from jaxolotl.environments.letter_world.letter_world import LetterWorld
from jaxolotl.experiments.contract_control.bundle import load_policy
from jaxolotl.experiments.contract_control.contracts import get_contract
from jaxolotl.experiments.contract_control.monitor import MonitorSpec
from jaxolotl.experiments.contract_control.scenarios import (
    ScenarioBank,
    ScenarioResetWrapper,
    load_bank,
)
from jaxolotl.experiments.contract_control.trace import (
    ACTION_NAMES,
    PHYSICAL_HORIZON,
    TRACE_SCHEMA_VERSION,
    extract_propositions,
    save_trace,
)
from jaxolotl.experiments.contract_control.verify import verify


@eqx.filter_jit
def _policy_arrays(
    model: ContractModel, observation: ContractObservation
) -> tuple[jax.Array, jax.Array]:
    """Return logits [batch, 4] and values [batch] across the compiled boundary.

    Model arrays and observation arrays are explicit dynamic operands; Equinox
    retains architectural metadata as static structure. The Distrax object stays
    inside tracing, avoiding its mixed array/metadata PyTree at the JIT output.
    """
    distribution, values = model(observation)
    return distribution.logits, values


def _one_scenario(bank: ScenarioBank, index: int) -> ScenarioBank:
    if type(index) is not int or not 0 <= index < bank.size:
        raise ValueError("scenario_index must identify one row of the scenario bank")
    identity = bank.identities[index]
    return ScenarioBank(
        letters=bank.letters[index : index + 1],
        positions=bank.positions[index : index + 1],
        identities=(identity,),
        split=bank.split,
        seed=bank.seed,
        content_hash=hashlib.sha256(identity.encode()).hexdigest(),
    )


def _observation_record(observation: ContractObservation) -> dict:
    return {
        "grid": np.asarray(observation.features.grid).tolist(),
        "monitor": np.asarray(observation.monitor).tolist(),
        "remaining": np.asarray(observation.remaining).tolist(),
    }


def _frame(
    state,
    observation: ContractObservation,
    base: LetterWorld,
    monitor: MonitorSpec,
    events: list,
) -> dict:
    physical = state.unwrapped()
    labels = extract_propositions(
        np.asarray(physical.letters), np.asarray(physical.position)
    )
    native_indices = np.asarray(
        base.compute_propositions(physical, base.default_params)
    )
    native_labels = tuple(
        base.propositions[int(index)] for index in native_indices if index >= 0
    )
    if labels != native_labels:
        raise ValueError(
            "Native event extractor disagrees with the recorded physical state"
        )
    events.append(labels)
    q = int(state.monitor_id)
    step = int(state.physical_step)
    return {
        "physical_step": step,
        "position": np.asarray(physical.position).tolist(),
        "propositions": list(labels),
        "monitor_state": q,
        "monitor_name": monitor.state_names[q],
        "remaining_steps": PHYSICAL_HORIZON - step,
        "policy_observation": _observation_record(observation),
        "semantic_status": verify(monitor.contract_id, events).semantic_status,
    }


def _decision(
    distribution, values, action, action_key, step_key, state, transition
) -> dict:
    probabilities = np.asarray(distribution.probs)[0]
    value = float(np.asarray(values)[0])
    entropy = float(np.asarray(distribution.entropy())[0])
    log_probability = float(np.asarray(distribution.log_prob(action))[0])
    if not np.isfinite([value, entropy, log_probability, *probabilities]).all():
        raise FloatingPointError("Nonfinite policy prediction during frozen evaluation")
    action_id = int(np.asarray(action)[0])
    physical_step = int(transition.state.physical_step)
    return {
        "physical_step": physical_step,
        "internal_decision_index": physical_step - 1,
        "input_frame_index": physical_step - 1,
        "action": action_id,
        "action_name": ACTION_NAMES[action_id],
        "action_probabilities": probabilities.tolist(),
        "action_log_probability": log_probability,
        "policy_value": value,
        "actor_entropy": entropy,
        "action_key": np.asarray(jax.random.key_data(action_key)).tolist(),
        "physical_step_key": np.asarray(jax.random.key_data(step_key)).tolist(),
        "old_monitor": int(state.monitor_id),
        "next_monitor": int(transition.state.monitor_id),
        "reward": float(transition.reward),
        "reward_components": {
            "first_full_contract_acceptance": float(transition.reward)
        },
        "wrapper_terminated": bool(transition.terminated),
        "wrapper_truncated": bool(transition.truncated),
        "wrapper_accepted": bool(transition.info["accepted"]),
        "wrapper_rejected": bool(transition.info["rejected"]),
        "wrapper_deadline": bool(transition.info["deadline"]),
        "terminal_observation": _observation_record(transition.terminal_observation)
        if bool(transition.done)
        else None,
        "proposed_action": None,
        "physical_action_mask": None,
    }


def rollout_policy(
    model: ContractModel,
    monitor: MonitorSpec,
    bank: ScenarioBank,
    scenario_index: int,
    seed: int,
    *,
    greedy: bool = False,
) -> dict:
    """Execute one frozen specialist episode without auto-reset or action filtering.

    The model receives only the recorded native grid, full-contract monitor, and
    remaining time. All saved physical state is for inspection. ``seed`` controls
    reset/action/step keys; greedy mode is an explicitly named inference variant.
    Returns the physical frames, decisions, evaluation settings, and independently
    scored outcome, ready for checkpoint/scenario provenance to be attached.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Evaluation seed must be an integer in [0, 2**32)")
    base = LetterWorld()
    env = ContractWrapper(
        ScenarioResetWrapper(base, _one_scenario(bank, scenario_index)), monitor
    )
    params = base.default_params
    key, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    state, observation = env.reset(reset_key, None, params)
    events = []
    frames = [_frame(state, observation, base, monitor, events)]
    decisions = []
    for _ in range(PHYSICAL_HORIZON):
        key, action_key, step_key = jax.random.split(key, 3)
        batched = jax.tree.map(lambda leaf: jnp.expand_dims(leaf, 0), observation)
        logits, values = _policy_arrays(model, batched)
        distribution = distrax.Categorical(logits=logits)
        if not np.isfinite(np.asarray(distribution.probs)).all():
            raise FloatingPointError(
                "Nonfinite action distribution; no physical action executed"
            )
        action = distribution.mode() if greedy else distribution.sample(seed=action_key)
        transition = env.step(step_key, state, action[0], params)
        decisions.append(
            _decision(
                distribution, values, action, action_key, step_key, state, transition
            )
        )
        state, observation = transition.state, transition.observation
        frames.append(_frame(state, observation, base, monitor, events))
        if bool(transition.done):
            break
    final = decisions[-1]
    reason = (
        "acceptance"
        if final["wrapper_accepted"]
        else "irreversible_rejection"
        if final["wrapper_rejected"]
        else "deadline"
    )
    agreement = all(
        (frame["monitor_state"] == monitor.accepting_state)
        == (frame["semantic_status"] == "accepted")
        and (frame["monitor_state"] in monitor.rejecting_states)
        == (frame["semantic_status"] == "irrevocably_violated")
        for frame in frames
    )
    outcome = {
        **verify(monitor.contract_id, events).to_dict(),
        "execution_status": "physical_deadline"
        if reason == "deadline"
        else "specialist_completion",
        "task_stop_reason": reason,
        "physical_transitions": len(decisions),
        "internal_decisions": len(decisions),
        "reward_return": sum(row["reward"] for row in decisions),
        "monitor_verifier_agree": agreement,
        "behavioral_learning_claim": "not_established_by_one_rollout",
    }
    return {
        "evaluation": {
            "seed": seed,
            "inference": "greedy" if greedy else "sampled",
            "physical_horizon": PHYSICAL_HORIZON,
            "initial_event": "process_L(s0)",
            "post_action_event": "process_L(s_next)_before_deadline",
            "action_names": list(ACTION_NAMES),
            "reset_key": np.asarray(jax.random.key_data(reset_key)).tolist(),
            "rng": "threefry2x32_legacy_uint32",
            "value_meaning": "PPO estimate of undiscounted acceptance return under its training policy",
        },
        "layout": bank.letters[scenario_index].tolist(),
        "frames": frames,
        "decisions": decisions,
        "outcome": outcome,
    }


def evaluate_bundle(
    bundle: Path,
    bank_path: Path,
    scenario_index: int,
    seed: int,
    outputpath: Path,
    *,
    greedy: bool = False,
) -> dict:
    """Load a complete PPO bundle, evaluate one scenario, and save its rich trace.

    Existing output files are never replaced. The returned trace contains the
    complete checkpoint manifest and hashes. A monitor/verifier disagreement is
    saved for inspection and then raises ``RuntimeError``; it is not reported as
    successful implementation validation or rescued by modifying the controller.
    """
    if outputpath.exists():
        raise FileExistsError(outputpath)
    load_started = time.monotonic()
    model, manifest, monitor = load_policy(bundle)
    bank = load_bank(bank_path)
    load_seconds = time.monotonic() - load_started
    evaluation_started = time.monotonic()
    episode = rollout_policy(model, monitor, bank, scenario_index, seed, greedy=greedy)
    evaluation_seconds = time.monotonic() - evaluation_started
    contract = get_contract(monitor.contract_id)
    invocation_path = os.environ.get("CONTRACT_CONTROL_INVOCATION")
    source_snapshot = (
        json.loads(Path(invocation_path).read_text())["source"]
        if invocation_path is not None
        else None
    )
    trace = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "track": "contract_ppo",
        "checkpoint": {"bundle_path": str(bundle.resolve()), "manifest": manifest},
        "contract": {
            "contract_id": contract.contract_id,
            "formula": contract.formula,
            "formula_hash": contract.formula_hash,
            "monitor": monitor.to_dict(),
        },
        "scenario": {
            "bank_path": str(bank_path.resolve()),
            "bank_hash": bank.content_hash,
            "split": bank.split,
            "index": scenario_index,
            "identity": bank.identities[scenario_index],
        },
        "source_references": {
            "policy": "src/jaxolotl/alg/contract_ppo/model.py:ContractModel",
            "task": "src/jaxolotl/alg/contract_ppo/wrapper.py:ContractWrapper",
            "physical": "src/jaxolotl/environments/letter_world/letter_world.py:LetterWorld",
            "verifier": "src/jaxolotl/experiments/contract_control/verify.py:verify",
        },
        "evaluation_source_snapshot": source_snapshot,
        "runtime": {
            "machine": platform.machine(),
            "devices": [str(device) for device in jax.devices()],
            "load_seconds_including_initialization": load_seconds,
            "evaluation_seconds_including_compilation_and_trace_capture": evaluation_seconds,
            "timing_scope": "inspection-enabled evaluation; not training throughput",
        },
        **episode,
    }
    saved = save_trace(outputpath, trace)
    if not episode["outcome"]["monitor_verifier_agree"]:
        raise RuntimeError(
            f"Monitor/verifier disagreement; saved diagnostic trace at {outputpath}"
        )
    return saved
