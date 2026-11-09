"""Main training entry point.

Uses Hydra for configuration management. See conf/train.yaml, or run
`python train.py --help` for details.
"""

import datetime
import logging
import threading
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

import jaxolotl
from jaxolotl import eqx_utils
from jaxolotl.alg.curriculum.curriculum_manager import CurriculumManager
from jaxolotl.alg.gcrl_ltl.model.gcvf import build_gcvf_models
from jaxolotl.alg.gcrl_ltl.training.train_gcvf import (
    GCVFProgress,
    GCVFTrainer,
    GCVFTrainingConfig,
)
from jaxolotl.environments.environment import EnvParams
from jaxolotl.environments.observation_spec import ObservationSpec
from jaxolotl.environments.spaces import Space
from jaxolotl.environments.wrappers import (
    AutoResetWrapper,
    LogWrapper,
    VectorizeWrapper,
)
from jaxolotl.environments.wrappers.auto_reset_wrapper import ResetStrategy
from jaxolotl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from jaxolotl.eqx_utils.utils import compute_num_params
from jaxolotl.logging.runtime import record_runtime
from jaxolotl.rl.actor_critic import ActorCritic
from jaxolotl.rl.algorithm import RLAlgorithm
from jaxolotl.utils.artifact_utils import (
    config_hash,
    model_path,
    verify_run_dir,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from jaxolotl.logging.tensorboard import MetricWriter


class NativeTrainingMetrics:
    """Record native callback chunks per actual seed and executed physical step.

    Native callback steps count decisions, including epsilon. Small per-seed
    buffers restore chunk order if unordered io_callback delivery interleaves
    them; no neural arrays or histogram bins are averaged across updates.
    """

    def __init__(
        self,
        cfg: DictConfig,
        writers: dict[int, "MetricWriter"],
        collection_writers: dict[int, "MetricWriter"] | None = None,
        fit_writers: dict[int, "MetricWriter"] | None = None,
    ):
        self.writers = writers
        self.collection_writers = collection_writers or {}
        self.fit_writers = fit_writers or {}
        self.num_steps = int(cfg.rl_alg.num_steps)
        self.num_envs = int(cfg.rl_alg.num_envs)
        self.optimizer_updates = (
            int(cfg.rl_alg.update_epochs) * int(cfg.rl_alg.num_minibatches)
            if cfg.rl_alg.get("_target_") == "jaxolotl.rl.ppo.PPO"
            else None
        )
        self._lock = threading.RLock()
        self._next_step = dict.fromkeys(writers, 0)
        self._physical = dict.fromkeys(writers, 0)
        self._completed = dict.fromkeys(writers, 0)
        self._successes = dict.fromkeys(writers, 0)
        self._episode_physical = {
            seed: np.zeros(self.num_envs, dtype=np.int64) for seed in writers
        }
        self._stage_physical = {seed: Counter() for seed in writers}
        self._stage_decisions = {seed: Counter() for seed in writers}
        self._stage_completed = {seed: Counter() for seed in writers}
        self._pending = {seed: {} for seed in writers}

    def record(self, metric: dict, seed: int, step: int) -> None:
        """Accept a callback chunk with shape [updates, time, environments]."""
        done = np.asarray(metric["done"])
        if done.ndim != 3 or done.shape[1:] != (self.num_steps, self.num_envs):
            raise ValueError(
                "Native metrics must have [updates, num_steps, num_envs] axes."
            )
        chunk_start = step - done.size
        with self._lock:
            if seed not in self.writers:
                raise ValueError(f"No native metric writer for actual seed {seed}.")
            if (
                chunk_start < self._next_step[seed]
                or chunk_start in self._pending[seed]
            ):
                raise ValueError("Duplicate or overlapping native metric callback.")
            self._pending[seed][chunk_start] = jax.tree.map(
                lambda value: np.array(value, copy=True), metric
            )
            while self._next_step[seed] in self._pending[seed]:
                chunk = self._pending[seed].pop(self._next_step[seed])
                for index in range(np.asarray(chunk["done"]).shape[0]):
                    self._write_update(chunk, seed, index)

    def _write_update(self, metric: dict, seed: int, index: int) -> None:
        done = np.asarray(metric["done"][index], dtype=bool)
        physical = (
            np.asarray(metric["physical_transition_executed"][index], dtype=bool)
            if "physical_transition_executed" in metric
            else np.ones_like(done)
        )
        if physical.shape != done.shape:
            raise ValueError(
                "Physical-transition flags must match native rollout axes."
            )
        self._physical[seed] += int(physical.sum())
        self._next_step[seed] += done.size
        successes = np.asarray(metric["success"][index])[done]
        self._completed[seed] += int(done.sum())
        self._successes[seed] += int((successes > 0).sum())
        physical_lengths = []
        for flags, ended in zip(physical, done, strict=True):
            self._episode_physical[seed] += flags
            physical_lengths.extend(self._episode_physical[seed][ended].tolist())
            self._episode_physical[seed][ended] = 0
        scalars = {
            "collection/physical_transitions": self._physical[seed],
            "collection/internal_decisions": self._next_step[seed],
            "collection/epsilon_decisions": self._next_step[seed]
            - self._physical[seed],
            "collection/rollout_updates": self._next_step[seed] // done.size,
            "collection/optimizer_updates": self._next_step[seed]
            // done.size
            * self.optimizer_updates
            if self.optimizer_updates is not None
            else None,
            "episode/completed_count": self._completed[seed],
            "episode/completed_in_update": int(done.sum()),
            "episode/success_count": self._successes[seed],
        }
        if done.any():
            scalars.update(
                {
                    "episode/return_mean": float(
                        np.asarray(metric["episode_return"][index])[done].mean()
                    ),
                    "episode/success_rate": float((successes > 0).mean()),
                    "episode/internal_length_mean": float(
                        np.asarray(metric["episode_length"][index])[done].mean()
                    ),
                    "episode/physical_length_mean": float(np.mean(physical_lengths)),
                }
            )
        stages = (
            np.asarray(metric["curriculum_episode_stage"][index])
            if "curriculum_episode_stage" in metric
            else np.asarray(metric["curriculum_stage"][index]) - 1
        )
        for stage_value in np.unique(stages):
            selected = stages == stage_value
            stage = int(stage_value)
            self._stage_physical[seed][stage] += int((physical & selected).sum())
            self._stage_decisions[seed][stage] += int(selected.sum())
            self._stage_completed[seed][stage] += int((done & selected).sum())
        for stage in self._stage_decisions[seed]:
            prefix = f"curriculum/stage_{stage}"
            scalars[f"{prefix}/physical_transitions"] = self._stage_physical[seed][
                stage
            ]
            scalars[f"{prefix}/internal_decisions"] = self._stage_decisions[seed][stage]
            scalars[f"{prefix}/completed_episodes"] = self._stage_completed[seed][stage]
        diagnostics = metric.get("diagnostics", {})
        scalars.update(
            {
                tag: np.asarray(value)[index]
                for tag, value in diagnostics.get("scalars", {}).items()
            }
        )
        histograms = {
            tag: {name: np.asarray(value)[index] for name, value in summary.items()}
            for tag, summary in diagnostics.get("histograms", {}).items()
        }
        self.writers[seed].write(self._physical[seed], scalars, histograms or None)

    def record_gcvf(self, progress: GCVFProgress) -> None:
        """Keep auxiliary physical collection and optimizer fitting on separate axes."""
        report = progress.collection
        physical = (
            report.physical_transitions
            if report is not None
            else (0 if progress.phase == "collection" else None)
        )
        step = (
            (physical or 0)
            if progress.phase == "collection"
            else progress.optimizer_updates
        )
        writers = (
            self.collection_writers
            if progress.phase == "collection"
            else self.fit_writers
        )
        writer = writers[progress.seed_id]
        scalars = {
            "gcvf/physical_transitions": physical,
            "gcvf/collection_iterations": report.collection_iterations
            if report is not None
            else None,
            "gcvf/generated_samples": report.generated_samples
            if report is not None
            else None,
            "gcvf/requested_samples": report.requested_samples
            if report is not None
            else None,
            "gcvf/physical_cap": report.max_physical_transitions
            if report is not None
            else None,
            "gcvf/retained_samples": progress.retained_samples,
            "gcvf/optimizer_updates": progress.optimizer_updates,
            "gcvf/fit_epoch": progress.fit_epoch,
            "gcvf/fit_loss": progress.loss,
            "gcvf/counters_complete": int(progress.counters_complete),
            **{
                f"gcvf/status/{status}": int(progress.status == status)
                for status in (
                    "started",
                    "progress",
                    "completed",
                    "incomplete",
                    "failed",
                )
            },
        }
        writer.write(step, scalars)
        writer.text("gcvf/status", progress.status, step=step)
        if progress.error is not None:
            writer.text("gcvf/error", progress.error, step=step)

    def flush(self) -> None:
        """Flush after JAX effects drain, exposing any missing callback prefix."""
        with self._lock:
            for seed, pending in self._pending.items():
                if pending:
                    self.writers[seed].text(
                        "logging/incomplete_callbacks",
                        "A callback prefix is missing; later chunks were not assigned fabricated physical steps.",
                        step=self._physical[seed],
                    )
            for writer in (
                *self.writers.values(),
                *self.collection_writers.values(),
                *self.fit_writers.values(),
            ):
                writer.flush()


@contextmanager
def native_metric_writers(cfg: DictConfig, run_dir: Path, seeds: list[int]):
    """Own opt-in local writers, draining IO callbacks before closing every stream."""
    with ExitStack() as stack:
        recorder = None
        if bool(cfg.get("tensorboard", {}).get("enabled", False)):
            if cfg.alg.name not in {"gcrl_ltl", "struct_ltl"}:
                raise ValueError(
                    "Native TensorBoard physical-step accounting is currently supported for gcrl_ltl and struct_ltl"
                )
            from jaxolotl.logging.tensorboard import MetricWriter  # noqa: PLC0415

            directory = run_dir / cfg.tensorboard.get("directory", "tensorboard")
            writers, collection_writers, fit_writers = {}, {}, {}
            for seed in seeds:
                seed_dir = directory / f"seed_{seed}"
                metadata = {
                    "seed": seed,
                    "algorithm": str(cfg.alg.name),
                    "axis_description": "Executed physical transitions for this seed; internal epsilon decisions are counted separately.",
                }
                writers[seed] = stack.enter_context(
                    MetricWriter(seed_dir, metadata=metadata)
                )
                writers[seed].text(
                    "availability/controller_metrics",
                    "Native training has no evaluation-time GCRL action mask or automaton sequence-selection controller. Mask and sequence-switch counts are not available; curriculum exposure is recorded separately.",
                )
                writers[seed].text(
                    "semantics/episode_metrics",
                    "Success is the native training reward-derived outcome, not independent full-contract acceptance. Episode rates use completions in the current rollout; curriculum stage IDs are zero-based.",
                )
                if cfg.rl_alg.get("_target_") != "jaxolotl.rl.ppo.PPO":
                    writers[seed].text(
                        "availability/learning_diagnostics",
                        "This native algorithm does not expose PPO learning diagnostics or an exact optimizer-update counter; those metrics are unavailable.",
                    )
                if cfg.alg.name == "gcrl_ltl":
                    collection_writers[seed] = stack.enter_context(
                        MetricWriter(
                            seed_dir / "gcvf_collection",
                            metadata={
                                **metadata,
                                "axis_description": "Auxiliary collection physical transitions for this seed.",
                            },
                        )
                    )
                    fit_writers[seed] = stack.enter_context(
                        MetricWriter(
                            seed_dir / "gcvf_fit",
                            metadata={
                                **metadata,
                                "axis_description": "Auxiliary optimizer updates for this seed; physical collection cost is a separate scalar.",
                            },
                        )
                    )
            recorder = NativeTrainingMetrics(
                cfg, writers, collection_writers, fit_writers
            )
        try:
            yield recorder
        finally:
            try:
                jax.effects_barrier()
            finally:
                if recorder is not None:
                    recorder.flush()


@hydra.main(version_base="1.3", config_path="../conf", config_name="train")
def main(cfg: DictConfig):  # noqa: PLR0915
    run_dir = Path.cwd()  # Automatically created by Hydra
    start_seed = int(cfg.start_seed)
    num_seeds = int(cfg.num_seeds)
    seeds = list(range(start_seed, start_seed + num_seeds))
    run_config_hash = config_hash(cfg)
    verify_run_dir(
        run_dir,
        seeds,
        expected_config_hash=run_config_hash,
    )

    if not cfg.use_gpu:
        jax.config.update("jax_default_device", jax.devices("cpu")[0])
        logger.info("Using CPU for training")

    # GCRL-LTL requires a discrete action space.
    discretize = cfg.alg.name == "gcrl_ltl"

    env, env_params = jaxolotl.make(
        cfg.env.name,
        reset_source=cfg.env.get("reset_source", "train"),
        discretize=discretize,
    )
    env = TimeLimitWrapper(env)

    env = hydra.utils.call(cfg.alg.wrap_env, env, cfg, training=True)
    env = AutoResetWrapper(env, reset_strategy=ResetStrategy.FULL)
    env = LogWrapper(env)
    env = VectorizeWrapper(env)

    seeds_array = jnp.asarray(seeds)
    keys = jax.vmap(jax.random.key)(seeds_array)
    split = jax.vmap(jax.random.split)(keys)
    keys, model_keys = split[:, 0], split[:, 1]

    make_models = eqx.filter_vmap(
        build_model, in_axes=(None, None, None, None, None, None, 0)
    )
    models = make_models(
        cfg.model,
        env.observation_spec(env_params),
        env.action_space(env_params),
        len(env.assignments()),
        len(env.propositions),
        env_params,
        model_keys,
    )
    logger.info(
        f"Training model with {compute_num_params(models) / num_seeds / 1e3}k parameters."
    )

    curriculum_manager = CurriculumManager(
        thresholds=env.curriculum.thresholds,
        num_envs=int(cfg.rl_alg.num_envs),
        window=int(cfg.curriculum.window),
        adopt_prob=float(cfg.curriculum.get("adopt_prob", 0.1)),
        min_coverage=float(cfg.curriculum.get("min_coverage", 0.9)),
    )
    diagnostic_options = (
        {"record_diagnostics": True}
        if bool(cfg.get("tensorboard", {}).get("enabled", False))
        and cfg.rl_alg.get("_target_") == "jaxolotl.rl.ppo.PPO"
        else {}
    )
    rl_alg: RLAlgorithm = hydra.utils.instantiate(
        cfg.rl_alg,
        curriculum_manager=curriculum_manager,
        _convert_="object",
        **diagnostic_options,
    )
    train = eqx.filter_vmap(
        rl_alg.train, in_axes=(eqx.if_array(0), None, None, 0, None, None, 0)
    )
    train = eqx.filter_jit(train)

    if cfg.wandb.use_wandb:
        import wandb  # noqa

        settings = wandb.Settings(silent=True)

        wandb_runs = [
            wandb.init(
                reinit="create_new",
                project=cfg.wandb.project,
                config=OmegaConf.to_container(cfg, resolve=True) | {"seed": seed},  # type: ignore
                name=f"{cfg.run}_{seed}",
                settings=settings,
            )
            for seed in seeds
        ]
    else:
        wandb_runs = None

    try:
        with native_metric_writers(cfg, run_dir, seeds) as metrics:
            logger.info("Compiling training function...")
            record_runtime(run_dir)
            start_time = time.time()
            cb = make_callback(cfg, wandb_runs, tensorboard=metrics)
            compiled = train.lower(
                models, env, env_params, keys, cb, cfg.save_freq, seeds_array
            ).compile()
            logger.info(
                f"Compilation completed in {time.time() - start_time:.2f} seconds"
            )

            logger.info("Starting training")
            models = jax.block_until_ready(
                compiled(models, env, env_params, keys, cb, cfg.save_freq, seeds_array)
            )
            jax.effects_barrier()
            end_time = time.time()
            logger.info(f"Training completed in {end_time - start_time:.2f} seconds")

            saved_paths = save_final_models(models, run_dir, seeds, run_config_hash)
            logger.info("Saved final models to %s", saved_paths[0].parent)

            if cfg.alg.name == "gcrl_ltl":
                # Auxiliary fitting belongs to the final primitive policy's seed.
                gcvf_models = build_gcvf_models(
                    env.observation_spec(env_params),
                    len(env.propositions),
                    cfg.model.env_net,
                    cfg.model.critic,
                    cfg.model.embedding_dim,
                    model_keys,
                )
                trainer = GCVFTrainer(GCVFTrainingConfig(**cfg.gcvf_training))
                gcvf_models = trainer.train(
                    models,
                    gcvf_models,
                    len(seeds),
                    env,
                    env_params,
                    jax.random.key(0),
                    callback=metrics.record_gcvf if metrics is not None else None,
                    seed_ids=seeds,
                )
                gcvf_saved_paths = save_final_models(
                    gcvf_models, run_dir, seeds, run_config_hash, is_gcvf=True
                )
                logger.info("Saved GCVF models to %s", gcvf_saved_paths[0].parent)
    finally:
        if wandb_runs is not None:
            for run in wandb_runs:
                run.finish()


def save_final_models(
    models: eqx.Module,
    run_dir: Path,
    seeds: list[int],
    run_config_hash: str,
    is_gcvf: bool = False,
) -> list[Path]:
    """Save a batched model as one parameter file per seed."""
    final_params, _ = eqx.partition(models, eqx.is_array)
    saved_paths = []
    for index, seed in enumerate(seeds):
        path = model_path(run_dir, seed, is_gcvf)
        path.parent.mkdir(parents=True, exist_ok=True)
        eqx_utils.save(
            path,
            jax.tree.map(lambda leaf, i=index: leaf[i], final_params),
            metadata={"seed": seed, "config_hash": run_config_hash},
        )
        saved_paths.append(path)
    return saved_paths


def make_callback(
    cfg: DictConfig,
    wandb_runs: list | None = None,
    *,
    tensorboard: NativeTrainingMetrics | None = None,
):
    """Create a callback function to log progress and save model checkpoints."""

    start_time = time.time()

    def callback(
        metric: dict[str, jax.Array],
        model_params: jax.Array,
        seed: jax.Array,
        step: jax.Array,
    ):
        seed, step = int(seed), int(step)
        if tensorboard is not None:
            tensorboard.record(metric, seed, step)
        # estimate remaining training time
        seconds = time.time() - start_time
        sps = step / seconds
        remaining = max(0, int((cfg.rl_alg.total_timesteps - step) / sps))
        remaining = str(datetime.timedelta(seconds=remaining))

        if metric["done"].sum() == 0:
            logger.info(
                f"seed {seed} | step {step} | no episodes completed yet | sps {int(sps)} | eta {remaining}"
            )
            return

        # average returns
        window_returns = metric["episode_return"][metric["done"]][
            -cfg.curriculum.window :
        ]
        avg_returns = jnp.mean(window_returns)

        # average successes
        window_successes = metric["success"][metric["done"]][-cfg.curriculum.window :]
        avg_success = jnp.mean(window_successes)

        window_stages = metric["curriculum_stage"][metric["done"]][
            -cfg.curriculum.window :
        ]
        avg_stage = jnp.mean(window_stages)
        min_stage = jnp.min(window_stages)
        max_stage = jnp.max(window_stages)

        # log progress
        logger.info(
            f"seed {seed} | step {step} | ret {avg_returns:.2f} | sr {avg_success:.2f} | stage {avg_stage:.2f} ({min_stage:}, {max_stage:}) | sps {int(sps)} | eta {remaining}"
        )

        # save checkpoint
        folder = Path("checkpoints")
        folder.mkdir(parents=True, exist_ok=True)
        filename = folder / f"model_seed{seed}_step{step}.eqx"
        eqx_utils.save(filename, model_params)

        # log to wandb
        if wandb_runs is not None:
            wandb = wandb_runs[int(seed) - int(cfg.start_seed)]
            wandb.log(
                {
                    "avg_return": float(avg_returns),
                    "avg_success": float(avg_success),
                    "avg_curriculum_stage": float(avg_stage),
                    "steps_per_second": int(sps),
                },
                step=int(step),
            )

        # log to csv
        return_values = metric["episode_return"][metric["done"]].tolist()
        success_values = metric["success"][metric["done"]].tolist()
        lengths = metric["episode_length"][metric["done"]].tolist()
        stages = metric["curriculum_stage"][metric["done"]].tolist()
        timesteps = (
            metric["total_step"][metric["done"]] * cfg.rl_alg.num_envs
        ).tolist()
        df = pd.DataFrame(
            {
                "timestep": timesteps,
                "return": return_values,
                "success": success_values,
                "length": lengths,
                "curriculum_stage": stages,
            }
        )
        df["seed"] = int(seed)
        df.to_csv(
            "logs.csv", mode="a", header=not Path("logs.csv").exists(), index=False
        )

    return callback


def build_model(
    model_cfg: DictConfig,
    obs_spec: ObservationSpec,
    act_space: Space,
    num_assignments: int,
    num_propositions: int,
    env_params: EnvParams,
    key: jax.Array,
) -> ActorCritic:
    model_fn = hydra.utils.instantiate(
        model_cfg,
        obs_spec=obs_spec,
        num_assignments=num_assignments,
        num_propositions=num_propositions,
        env_params=env_params,
        key=key,
        _partial_=True,
    )
    # Ensure the space is not converted to an OmegaConf object
    model: ActorCritic = model_fn(act_space=act_space)
    return model


if __name__ == "__main__":
    main()
