"""Complete PPO policy bundles with stable contract and source provenance."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import equinox as eqx
import jax

from jaxolotl.alg.contract_ppo.model import ContractModel
from jaxolotl.environments.letter_world.letter_world import LetterWorld
from jaxolotl.experiments.contract_control.config import PPOConfig
from jaxolotl.experiments.contract_control.monitor import MonitorSpec, build_monitor


def file_hash(path: Path) -> str:
    """SHA256 of saved bytes, suitable for explicit manual integrity checks."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_bundle(
    path: Path, carry, config: PPOConfig, monitor: MonitorSpec, metadata: dict
) -> Path:
    """Save model and exact continuation state; publish manifest after all leaves.

    The continuation includes optimizer, collector, observation, PRNG and update
    counter. It is valid only with the same resolved configuration and reset bank.
    No overwriting of an earlier checkpoint is permitted.
    """
    path.mkdir(parents=True, exist_ok=False)
    (path / "monitor.json").write_text(monitor.to_json())
    eqx.tree_serialise_leaves(path / "weights.eqx", carry.train_state.model)
    eqx.tree_serialise_leaves(path / "resume.eqx", carry)
    files = {
        name: file_hash(path / name)
        for name in ("monitor.json", "weights.eqx", "resume.eqx")
    }
    manifest = {
        "schema_version": 1,
        "track": "contract_ppo",
        "config": asdict(config),
        "config_hash": config.content_hash,
        "contract_id": config.contract_id,
        "monitor_hash": monitor.content_hash,
        "complete_policy_bundle": True,
        "training_resume": "same_config_and_scenario_bank",
        "rng": "threefry2x32_legacy_uint32",
        "files": files,
        **metadata,
    }
    # Missing manifest means interrupted/incomplete save, never an evaluable bundle.
    (path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return path


def read_manifest(path: Path) -> tuple[dict, MonitorSpec]:
    """Validate bundle bytes and q-ID meaning before loading neural parameters."""
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("track") != "contract_ppo":
        raise ValueError("Unsupported bundle schema or track")
    if not manifest.get("complete_policy_bundle"):
        raise ValueError("Incomplete policy bundle")
    if set(manifest["files"]) != {"monitor.json", "weights.eqx", "resume.eqx"}:
        raise ValueError("Incomplete file manifest")
    for name, expected in manifest["files"].items():
        if file_hash(path / name) != expected:
            raise ValueError(f"Checkpoint integrity mismatch: {name}")
    monitor = MonitorSpec.from_json((path / "monitor.json").read_text())
    expected = build_monitor(manifest["contract_id"])
    config = PPOConfig(**manifest["config"])
    if (
        monitor.content_hash != manifest["monitor_hash"]
        or monitor.content_hash != expected.content_hash
    ):
        raise ValueError("Checkpoint monitor semantics differ from this runtime")
    # Validate the stored resolved configuration itself. Older policy bundles
    # predate optional logging fields; new defaults must not invalidate weights.
    stored_config_hash = hashlib.sha256(
        json.dumps(manifest["config"], sort_keys=True).encode()
    ).hexdigest()
    if (
        stored_config_hash != manifest["config_hash"]
        or config.contract_id != manifest["contract_id"]
    ):
        raise ValueError("Checkpoint configuration identity mismatch")
    return manifest, monitor


def load_policy(path: Path) -> tuple[ContractModel, dict, MonitorSpec]:
    """Reload a CPU/GPU-produced policy on the current JAX device."""
    manifest, monitor = read_manifest(path)
    env = LetterWorld()
    template = ContractModel(
        env.observation_spec(),
        monitor.num_states,
        jax.random.PRNGKey(manifest["config"]["seed"]),
    )
    model = eqx.tree_deserialise_leaves(path / "weights.eqx", template)
    return model, manifest, monitor
