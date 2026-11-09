"""Bounded host chunks reuse native PPO rollout, GAE and clipped updates.

The host boundary provides exact caps and complete checkpoint state. Native PPO's
monolithic callback rounding is not used, so callbacks cannot overrun a budget.
"""

import importlib.metadata
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaxolotl.alg.contract_ppo.model import ContractModel
from jaxolotl.alg.contract_ppo.wrapper import ContractWrapper
from jaxolotl.environments.letter_world.letter_world import LetterWorld
from jaxolotl.environments.wrappers.auto_reset_wrapper import (
    AutoResetWrapper,
    ResetStrategy,
)
from jaxolotl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from jaxolotl.eqx_utils.training import TrainState
from jaxolotl.experiments.contract_control.bundle import (
    file_hash,
    read_manifest,
    save_bundle,
)
from jaxolotl.experiments.contract_control.config import PPOConfig
from jaxolotl.experiments.contract_control.monitor import build_monitor
from jaxolotl.experiments.contract_control.scenarios import (
    ScenarioResetWrapper,
    load_bank,
)
from jaxolotl.logging.runtime import record_runtime
from jaxolotl.logging.tensorboard import MetricWriter
from jaxolotl.rl.ppo import PPO


class FixedTaskManager(eqx.Module):
    """Supply native PPO's curriculum hook without changing a specialist's task."""

    def init_state(self):
        """No curriculum state is needed for a fixed contract."""
        return jnp.zeros((), dtype=jnp.int32)

    def update_progress(self, state, env_state, done, info, key):
        """Keep the task and collector unchanged; no curriculum labels are read."""
        del done, info, key
        return state, env_state


class PPOCarry(NamedTuple):
    """All dynamic state needed to continue one fixed-configuration run."""

    train_state: TrainState
    observation: object
    env_state: object
    key: jax.Array
    updates: jax.Array


def make_training(config: PPOConfig, bank_path: Path):
    """Build an explicit collector/optimizer and one compiled native PPO update."""
    bank = load_bank(bank_path)
    if bank.split != "train":
        raise ValueError("Training requires the training scenario bank")
    monitor = build_monitor(config.contract_id)
    physical = LetterWorld()
    params = physical.default_params
    env = ScenarioResetWrapper(physical, bank)
    env = ContractWrapper(env, monitor)
    env = AutoResetWrapper(env, ResetStrategy.FULL)
    env = VectorizeWrapper(env)
    key, model_key, reset_key = jax.random.split(jax.random.PRNGKey(config.seed), 3)
    model = ContractModel(physical.observation_spec(), monitor.num_states, model_key)
    # Native observation reset runs at time zero: initial time staggering is absent.
    env_state, observation = env.reset(
        jax.random.split(reset_key, config.num_envs), None, params, None
    )
    manager = FixedTaskManager()
    settings = asdict(config)
    ppo_keys = (
        "num_envs",
        "num_steps",
        "num_minibatches",
        "update_epochs",
        "gamma",
        "gae_lambda",
        "clip_eps",
        "ent_coef",
        "vf_coef",
        "lr",
        "max_grad_norm",
        "adam_eps",
    )
    ppo = PPO(
        manager,
        **{name: settings[name] for name in ppo_keys},
        total_timesteps=config.total_updates * config.transitions_per_update,
        stagger_initial_episodes=False,
        record_diagnostics=config.tensorboard_enabled,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(config.lr, eps=config.adam_eps),
    )
    carry = PPOCarry(
        TrainState.create(model, optimizer),
        observation,
        env_state,
        key,
        jnp.zeros((), dtype=jnp.int32),
    )

    @eqx.filter_jit
    def update(current: PPOCarry):
        successor, update_key = jax.random.split(current.key)
        trained, obs, state, _, metrics = ppo._train_step(
            current.train_state,
            optimizer,
            current.observation,
            env,
            current.env_state,
            params,
            manager.init_state(),
            key=update_key,
            update_count=current.updates,
        )
        finite = jnp.all(
            jnp.stack(
                [
                    jnp.all(jnp.isfinite(leaf))
                    for leaf in jax.tree.leaves(eqx.filter(trained, eqx.is_array))
                ]
            )
        )
        counters = {
            "acceptances": metrics["accepted"].sum(),
            "rejections": metrics["rejected"].sum(),
            "deadlines": metrics["deadline"].sum(),
            "finite_state": finite,
        }
        if config.tensorboard_enabled:
            counters["diagnostics"] = metrics["diagnostics"]
        return PPOCarry(trained, obs, state, successor, current.updates + 1), counters

    return carry, update, bank, monitor


def train(
    config: PPOConfig,
    bank_path: Path,
    run_dir: Path,
    resume: Path | None = None,
) -> dict:
    """Run bounded PPO and flush local diagnostics on successful or failed exit."""
    if not os.environ.get("CONTRACT_CONTROL_INVOCATION") or not os.environ.get(
        "CONTRACT_CONTROL_PHASE_FILE"
    ):
        raise ValueError(
            "Training requires scripts/contract_control/launch.py for its outer wall-time cap"
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    with MetricWriter(
        run_dir / "tensorboard" / f"seed_{config.seed}",
        enabled=config.tensorboard_enabled,
        metadata={
            "track": "contract_ppo",
            "contract_id": config.contract_id,
            "seed": config.seed,
            "step_axis": "executed_physical_transitions",
        },
    ) as writer:
        return _train_with_writer(config, bank_path, run_dir, resume, writer)


def _train_with_writer(  # noqa: PLR0915 — phase and checkpoint ordering stays explicit.
    config: PPOConfig,
    bank_path: Path,
    run_dir: Path,
    resume: Path | None,
    writer: MetricWriter,
) -> dict:
    """Train within the configured caps and save complete, independently reloadable bundles.

    An outer launch watchdog provides the hard wall-time ceiling, including a
    compiler stall. This loop also checks time between synchronized updates.
    """
    invocation_path = os.environ.get("CONTRACT_CONTROL_INVOCATION")
    phase_path = os.environ.get("CONTRACT_CONTROL_PHASE_FILE")
    if invocation_path is None or phase_path is None:
        raise ValueError(
            "Training requires scripts/contract_control/launch.py for its outer wall-time cap"
        )
    invocation = json.loads(Path(invocation_path).read_text())
    runtime = {
        name: importlib.metadata.version(name)
        for name in ("jax", "jaxlib", "equinox", "optax", "numpy")
    }
    runtime.update(backend=jax.default_backend(), machine=platform.machine())

    def phase(name: str, limit: float) -> float:
        start = time.monotonic()
        target = Path(phase_path)
        pending = target.with_suffix(".tmp")
        pending.write_text(
            json.dumps(
                {"phase": name, "started_monotonic": start, "timeout_seconds": limit}
            )
        )
        pending.replace(target)
        return start

    compile_start = phase("compile_and_initialize", config.max_compile_seconds)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    carry, update, bank, monitor = make_training(config, bank_path)
    prior_compile = prior_training = 0.0
    parent_bundle = None
    if resume is not None:
        manifest, _ = read_manifest(resume)
        if (
            manifest["config_hash"] != config.content_hash
            or manifest["scenario_bank_hash"] != bank.content_hash
        ):
            raise ValueError(
                "Resume requires the same configuration and physical scenario bank"
            )
        if (
            manifest["source_snapshot"]["source_sha256"]
            != invocation["source"]["source_sha256"]
            or manifest["runtime"] != runtime
        ):
            raise ValueError(
                "Exact training resume requires the same source snapshot and runtime; policy replay may cross devices"
            )
        carry = eqx.tree_deserialise_leaves(resume / "resume.eqx", carry)
        prior_compile = manifest["compile_seconds_lineage"]
        prior_training = manifest["training_seconds_lineage"]
        parent_bundle = {
            "manifest_sha256": file_hash(resume / "manifest.json"),
            "path_at_resume": str(resume),
            "manifest": manifest,
        }
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    base = {
        "code_commit": git.stdout.strip(),
        "source_snapshot": invocation["source"],
        "runtime": runtime,
        "parent_bundle": parent_bundle,
        "scenario_bank_hash": bank.content_hash,
        "hardware": {
            "machine": platform.machine(),
            "devices": [str(d) for d in jax.devices()],
        },
        "parameter_count": sum(
            x.size
            for x in jax.tree.leaves(eqx.filter(carry.train_state.model, eqx.is_array))
        ),
        "evidence_mode": "demonstration",
        "learned_behavior": "not_established",
    }
    record_runtime(run_dir)
    compiled = update.lower(carry).compile()
    compile_seconds = time.monotonic() - compile_start
    if compile_seconds > config.max_compile_seconds:
        raise TimeoutError(
            "Compilation exceeded the declared cap; no learner update executed"
        )
    started = phase("training", config.max_training_seconds)
    writer.text("run/configuration", json.dumps(asdict(config), sort_keys=True))
    writer.text("run/source", json.dumps(invocation["source"], sort_keys=True))
    writer.text(
        "run/metric_scope",
        "PPO loss summaries average optimizer minibatches across epochs; histograms describe the original rollout. Native/full-contract evaluation is recorded separately.",
    )
    status = "completed"
    checkpoints = []
    initial_updates = int(carry.updates)
    with (run_dir / "updates.jsonl").open("w") as log:
        while int(carry.updates) < config.total_updates:
            if time.monotonic() - started >= config.max_training_seconds:
                status = "training_time_limit"
                break
            carry, counters = jax.block_until_ready(compiled(carry))
            diagnostics = counters.pop("diagnostics", {"scalars": {}, "histograms": {}})
            values = {
                name: np.asarray(value).item() for name, value in counters.items()
            }
            learning = {
                name: np.asarray(value).item()
                for name, value in diagnostics["scalars"].items()
            }
            completed = int(carry.updates)
            physical = completed * config.transitions_per_update
            finished = (
                values["acceptances"] + values["rejections"] + values["deadlines"]
            )
            scalar_metrics = {
                **learning,
                "train/accepted_episodes": values["acceptances"],
                "train/rejected_episodes": values["rejections"],
                "train/deadline_episodes": values["deadlines"],
                "train/completed_episodes": finished,
                "train/acceptance_fraction": values["acceptances"] / finished
                if finished
                else None,
                "train/finite_state": values["finite_state"],
                "cost/physical_transitions": physical,
                "cost/optimizer_updates": completed
                * config.update_epochs
                * config.num_minibatches,
                "cost/compile_seconds": compile_seconds,
                "cost/training_seconds_including_logging": time.monotonic() - started,
            }
            writer.write(physical, scalar_metrics, diagnostics["histograms"])
            serial_learning = {
                name: value if np.isfinite(value) else None
                for name, value in learning.items()
            }
            log.write(
                json.dumps(
                    {
                        "update": completed,
                        "physical_transitions": physical,
                        **values,
                        **serial_learning,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            log.flush()
            if not values["finite_state"] or not learning.get(
                "ppo/gradients_finite", True
            ):
                raise FloatingPointError(
                    "Nonfinite gradient/model/optimizer state; no successful bundle saved"
                )
            if (
                completed % config.save_every_updates == 0
                or completed == config.total_updates
            ):
                path = run_dir / f"step_{completed * config.transitions_per_update:09d}"
                save_bundle(
                    path,
                    carry,
                    config,
                    monitor,
                    {
                        **base,
                        "updates": completed,
                        "physical_transitions": completed
                        * config.transitions_per_update,
                        "optimizer_updates": completed
                        * config.update_epochs
                        * config.num_minibatches,
                        "compile_seconds": compile_seconds,
                        "training_seconds": time.monotonic() - started,
                        "compile_seconds_lineage": prior_compile + compile_seconds,
                        "training_seconds_lineage": prior_training
                        + time.monotonic()
                        - started,
                    },
                )
                checkpoints.append(str(path))
    final_path = (
        run_dir / f"step_{int(carry.updates) * config.transitions_per_update:09d}"
    )
    if int(carry.updates) > initial_updates and str(final_path) not in checkpoints:
        path = (
            run_dir / f"step_{int(carry.updates) * config.transitions_per_update:09d}"
        )
        save_bundle(
            path,
            carry,
            config,
            monitor,
            {
                **base,
                "updates": int(carry.updates),
                "physical_transitions": int(carry.updates)
                * config.transitions_per_update,
                "optimizer_updates": int(carry.updates)
                * config.update_epochs
                * config.num_minibatches,
                "compile_seconds": compile_seconds,
                "training_seconds": time.monotonic() - started,
                "compile_seconds_lineage": prior_compile + compile_seconds,
                "training_seconds_lineage": prior_training + time.monotonic() - started,
            },
        )
        checkpoints.append(str(path))
    result = {
        **base,
        "status": status,
        "compile_seconds": compile_seconds,
        "training_seconds": time.monotonic() - started,
        "checkpoints": checkpoints,
        "physical_transitions_this_invocation": (int(carry.updates) - initial_updates)
        * config.transitions_per_update,
        "physical_transitions_lineage": int(carry.updates)
        * config.transitions_per_update,
        "tensorboard_directory": str(writer.directory)
        if config.tensorboard_enabled
        else None,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
