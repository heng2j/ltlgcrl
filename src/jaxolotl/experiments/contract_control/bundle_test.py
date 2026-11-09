"""Old resolved configurations retain their identity when logging defaults grow."""

import hashlib
import json
from dataclasses import asdict

from jaxolotl.experiments.contract_control.bundle import file_hash, read_manifest
from jaxolotl.experiments.contract_control.config import PPOConfig
from jaxolotl.experiments.contract_control.monitor import build_monitor


def test_pre_tensorboard_bundle_config_hash_remains_loadable(tmp_path):
    legacy_config = asdict(PPOConfig())
    legacy_config.pop("tensorboard_enabled")
    config_hash = hashlib.sha256(
        json.dumps(legacy_config, sort_keys=True).encode()
    ).hexdigest()
    monitor = build_monitor("phi2")
    (tmp_path / "monitor.json").write_text(monitor.to_json())
    for name in ("weights.eqx", "resume.eqx"):
        (tmp_path / name).write_bytes(b"identity-validation-only")
    manifest = {
        "schema_version": 1,
        "track": "contract_ppo",
        "complete_policy_bundle": True,
        "contract_id": "phi2",
        "monitor_hash": monitor.content_hash,
        "config": legacy_config,
        "config_hash": config_hash,
        "files": {
            name: file_hash(tmp_path / name)
            for name in ("monitor.json", "weights.eqx", "resume.eqx")
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    saved, loaded = read_manifest(tmp_path)
    assert saved["config_hash"] == config_hash
    assert "tensorboard_enabled" not in saved["config"]
    assert loaded.content_hash == monitor.content_hash
