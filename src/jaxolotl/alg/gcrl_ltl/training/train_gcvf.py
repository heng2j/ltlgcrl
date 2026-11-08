"""Implementation of the GCVF training procedure.

We follow GCRL-LTL's official implementation, which trains the GCVF once for the final
policy. The implementation also differs from the original paper in that the "source"
goal is the goal that was actually reached at the end of the episode, and the "target"
goal is every other goal, for every state along the trajectory.
"""

import logging
from dataclasses import dataclass
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from jaxolotl import eqx_utils
from jaxolotl.alg.gcrl_ltl.model.gcvf import GCVF
from jaxolotl.alg.gcrl_ltl.model.model import GCRLModel
from jaxolotl.alg.gcrl_ltl.wrappers.goal_wrapper import GoalObservation
from jaxolotl.environments.environment import Environment, EnvObservation, EnvParams
from jaxolotl.environments.wrappers.wrapper import EnvWrapper
from jaxolotl.eqx_utils.training import TrainState


class GCVFTrainingConfig(NamedTuple):
    """Native fitting settings and an explicit per-seed physical collection cap.

    ``None`` permits loading legacy reference configurations, but collection and
    training refuse admission until ``max_physical_transitions`` is positive.
    Only complete ``num_envs * steps_per_env`` blocks are admitted, preserving
    native collection/reset cadence without exceeding the cap.
    """

    # Training parameters
    num_samples: int
    batch_size: int
    lr: float
    epochs: int

    # Data collection parameters
    num_envs: int
    steps_per_env: int  # Number of steps to run per environment at each iteration
    max_physical_transitions: int | None = None


class GCVFDataset(NamedTuple):
    obsv: EnvObservation  # includes both features and goal. [num_samples, ...]
    target_goals: jax.Array  # [num_samples] target goal for each sample
    values: jax.Array  # [num_samples] target values for each sample


@dataclass(frozen=True)
class GCVFCollectionReport:
    """Host-side collection cost, including samples beyond the retained prefix."""

    physical_transitions: int
    collection_iterations: int
    generated_samples: int
    requested_samples: int
    max_physical_transitions: int

    @property
    def complete(self) -> bool:
        """Whether the native supervised-sample target was reached."""
        return self.generated_samples >= self.requested_samples


class GCVFCollectionResult(NamedTuple):
    """A complete dataset and its physical collection accounting."""

    dataset: GCVFDataset
    report: GCVFCollectionReport


class GCVFCollectionIncompleteError(RuntimeError):
    """Collection cannot admit another block within the explicit physical cap."""

    def __init__(self, report: GCVFCollectionReport):
        self.report = report
        super().__init__(
            "GCVF collection incomplete: generated "
            f"{report.generated_samples}/{report.requested_samples} supervised "
            f"samples after {report.physical_transitions} physical transitions "
            f"(cap {report.max_physical_transitions}); another complete "
            "collection block would exceed the cap. This dataset was not fitted."
        )


logger = logging.getLogger(__name__)


class GCVFTrainer(eqx.Module):
    config: GCVFTrainingConfig

    def __init__(self, config: GCVFTrainingConfig):
        self.config = config

    def _validate_collection_config(self) -> int:
        for name in ("num_samples", "num_envs", "steps_per_env"):
            value = getattr(self.config, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"GCVF {name} must be a positive integer.")
        cap = self.config.max_physical_transitions
        if type(cap) is not int or cap <= 0:
            raise ValueError(
                "Set GCVF max_physical_transitions to an explicit positive "
                "integer per seed before collection or training."
            )
        return cap

    def train(
        self,
        policies: GCRLModel,
        gcvf: GCVF,
        num_seeds: int,
        env: Environment | EnvWrapper,
        env_params: EnvParams,
        key: jax.Array,
    ) -> GCVF:
        """Fit each final policy's GCVF within its per-seed collection cap.

        Raises:
            ValueError: The explicit collection cap or fitting counts are invalid.
            GCVFCollectionIncompleteError: A seed cannot supply the requested sample
                count within its cap. The exception report records actual cost;
                that seed is not fitted and no complete model bundle is returned.
        """
        self._validate_collection_config()
        for name in ("batch_size", "epochs"):
            value = getattr(self.config, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"GCVF {name} must be a positive integer.")
        if self.config.batch_size > self.config.num_samples:
            raise ValueError("GCVF batch_size cannot exceed num_samples.")
        trained_gcvfs = []
        (policies_arr, gcvf_arr), (policies_static, gcvf_static) = eqx.partition(
            (policies, gcvf), eqx.is_array
        )
        for seed in range(num_seeds):
            logger.info(f"Training GCVF for seed {seed}...")
            logger.info("Collecting dataset...")
            policy = eqx.combine(
                jax.tree.map(lambda x, seed=seed: x[seed], policies_arr),
                policies_static,
            )
            key, subkey = jax.random.split(key)
            collection = self.collect_dataset_with_report(
                policy, env, env_params, subkey
            )
            dataset = collection.dataset
            logger.info("GCVF collection report: %s", collection.report)
            logger.info(f"Collected dataset with {dataset.values.shape[0]} samples.")
            logger.info("Training...")
            gcvf = eqx.combine(
                jax.tree.map(lambda x, seed=seed: x[seed], gcvf_arr), gcvf_static
            )
            key, subkey = jax.random.split(key)
            gcvf = self.train_gcvf(dataset, gcvf, subkey)
            logger.info("GCVF training complete.")
            trained_gcvfs.append(eqx.partition(gcvf, eqx.is_array)[0])
        trained_gcvfs = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *trained_gcvfs)
        return eqx.combine(trained_gcvfs, gcvf_static)

    def collect_dataset(
        self,
        policy: GCRLModel,
        env: Environment | EnvWrapper,
        env_params: EnvParams,
        key: jax.Array,
    ) -> GCVFDataset:
        """Collect the native dataset under an explicit physical cap.

        Environment and model must be batched. Use ``collect_dataset_with_report``
        when the caller needs the physical-interaction ledger.

        Raises:
            ValueError: The cap or collection counts are invalid.
            GCVFCollectionIncompleteError: The requested sample count cannot be reached
                within the admitted collection blocks.
        """
        return self.collect_dataset_with_report(policy, env, env_params, key).dataset

    def collect_dataset_with_report(  # noqa: PLR0915
        self,
        policy: GCRLModel,
        env: Environment | EnvWrapper,
        env_params: EnvParams,
        key: jax.Array,
    ) -> GCVFCollectionResult:
        """Collect native successful-episode labels and report all physical cost.

        A block is admitted before its scan. Unsuccessful blocks consume budget
        too; no partial block or unbounded fallback changes native sampling.
        The cap applies to one policy seed, not the sum across ``train`` seeds.

        Raises:
            ValueError: The cap or collection counts are invalid.
            GCVFCollectionIncompleteError: Another native block would exceed the cap
                before enough supervised samples have been generated.
        """
        cap = self._validate_collection_config()
        block_transitions = self.config.num_envs * self.config.steps_per_env

        @jax.jit
        def iteration(key: jax.Array) -> tuple[dict, jax.Array]:
            def step(carry, _):
                state, obs, step_key = carry
                step_key, action_key, env_key = jax.random.split(step_key, 3)
                distribution = policy.get_action(obs)
                action = distribution.sample(seed=action_key)
                transition = env.step(
                    jax.random.split(env_key, self.config.num_envs),
                    state,
                    action,
                    env_params,
                )
                item = {
                    "success": transition.reward > 0,
                    "obs": transition.terminal_observation,
                    "done": transition.done,
                }
                return (transition.state, transition.observation, step_key), item

            key, reset_key = jax.random.split(key)
            reset_key = jax.random.split(reset_key, self.config.num_envs)
            env_state, obsv = env.reset(reset_key, None, env_params, None)
            carry = (env_state, obsv, key)
            (_, _, key), collected = jax.lax.scan(
                step, carry, None, self.config.steps_per_env
            )
            return collected, key

        collected_obs = []
        collected_targets = []
        collected_values = []
        total_samples = 0
        physical_transitions = 0
        collection_iterations = 0

        while total_samples < self.config.num_samples:
            if physical_transitions + block_transitions > cap:
                raise GCVFCollectionIncompleteError(
                    GCVFCollectionReport(
                        physical_transitions=physical_transitions,
                        collection_iterations=collection_iterations,
                        generated_samples=total_samples,
                        requested_samples=self.config.num_samples,
                        max_physical_transitions=cap,
                    )
                )
            collected, key = iteration(key)  # [steps_per_env, num_envs, ...]
            physical_transitions += block_transitions
            collection_iterations += 1
            data = jax.tree.map(lambda x: x.swapaxes(0, 1), collected)
            dones = data["done"]
            successes = data["success"]
            if not bool(jnp.any(successes)):
                continue

            # Compute episode IDs
            shifted_dones = jnp.pad(dones[:, :-1], ((0, 0), (1, 0)), constant_values=0)
            local_episode_ids = jnp.cumsum(shifted_dones, axis=1)
            max_eps = self.config.steps_per_env + 1
            env_offsets = jnp.arange(self.config.num_envs)[:, None] * max_eps
            global_ids = (local_episode_ids + env_offsets).reshape(-1)

            # Flatten successes and observations
            flat_success = successes.reshape(-1)
            flat_obs = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), data["obs"])

            # Get episodes that ended in success
            success_indices = global_ids[flat_success]
            success_mask = jnp.isin(global_ids, success_indices)  # [steps]
            obsv = jax.tree.map(
                lambda x, sm=success_mask: x[sm], flat_obs
            )  # [steps, ...]

            # Construct target goals: goal for each state is every goal that was not
            # the original episode goal
            num_props = len(env.propositions)
            goals = obsv.goal  # [steps]
            target_goals = jnp.arange(num_props - 1, dtype=jnp.int32)
            target_goals = jnp.where(
                target_goals < goals[:, None], target_goals, target_goals + 1
            ).flatten()  # [steps*(num_props-1)]

            # Repeat observations for each target goal
            repeated_obs = jax.tree.map(
                lambda x, num_props=num_props: jnp.repeat(x, num_props - 1, axis=0),
                obsv,
            )  # [steps*(num_props-1), ...]

            # Obtain values from trained value function for target goals
            obs_with_target = GoalObservation.from_obs(repeated_obs, target_goals)
            values = policy.get_value(obs_with_target)  # [steps*(num_props-1)]

            # Append to dataset
            collected_obs.append(repeated_obs)
            collected_targets.append(target_goals)
            collected_values.append(values)
            total_samples += len(values)

        dataset = GCVFDataset(
            obsv=jax.tree.map(
                lambda *xs: jnp.concatenate(xs, axis=0)[: self.config.num_samples],
                *collected_obs,
            ),
            target_goals=jnp.concatenate(collected_targets, axis=0)[
                : self.config.num_samples
            ],
            values=jnp.concatenate(collected_values, axis=0)[: self.config.num_samples],
        )
        return GCVFCollectionResult(
            dataset,
            GCVFCollectionReport(
                physical_transitions=physical_transitions,
                collection_iterations=collection_iterations,
                generated_samples=total_samples,
                requested_samples=self.config.num_samples,
                max_physical_transitions=cap,
            ),
        )

    def train_gcvf(self, dataset: GCVFDataset, gcvf: GCVF, key: jax.Array) -> GCVF:
        num_samples = dataset.values.shape[0]
        optimizer = optax.adamw(float(self.config.lr))
        state = TrainState.create(gcvf, optimizer)

        @eqx.filter_jit
        def update_epoch(
            state: TrainState, data: GCVFDataset, epoch_key: jax.Array
        ) -> tuple[TrainState, jax.Array]:
            num_batches = num_samples // self.config.batch_size
            num_train = num_batches * self.config.batch_size
            perm = jax.random.permutation(epoch_key, num_samples)
            batches = jax.tree.map(
                lambda x: x[perm[:num_train]].reshape(
                    (-1, self.config.batch_size) + x.shape[1:]
                ),
                data,
            )  # [num_batches, batch_size, ...]

            def loss_fn(model: GCVF, batch: GCVFDataset) -> jax.Array:
                predicted_values = model(batch.obsv, batch.target_goals)
                return jnp.mean((predicted_values - batch.values) ** 2)

            def update_batch(
                state: TrainState, batch: GCVFDataset
            ) -> tuple[TrainState, jax.Array]:
                loss, grads = eqx.filter_value_and_grad(loss_fn)(state.model, batch)
                return state.apply_gradients(optimizer, grads), loss

            state, losses = eqx_utils.filter_scan(update_batch, state, batches)
            return state, jnp.mean(losses)

        for epoch in range(self.config.epochs):
            key, epoch_key = jax.random.split(key)
            state, loss = update_epoch(state, dataset, epoch_key)
            if epoch % 20 == 0 or epoch == self.config.epochs - 1:
                logger.info(f"Epoch {epoch + 1}/{self.config.epochs}: loss={loss:.4f}")
        return state.model
