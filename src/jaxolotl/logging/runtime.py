"""Record the initialized learner runtime without running a policy or optimizer."""

import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import jax


def record_runtime(directory: Path) -> dict:
    """Save actual JAX devices and installed software in ``runtime.json``.

    Call from the host after learner construction has initialized JAX and before
    compilation. This snapshot remains available when compilation or training
    fails. It does not measure peak memory or infer which device executed every
    operation. No environment variables are recorded.
    """
    packages = {}
    for name in (
        "jax",
        "jaxlib",
        "numpy",
        "equinox",
        "optax",
        "tensorboard",
        "tensorboardX",
        "jax-cuda12-plugin",
        "jax-cuda12-pjrt",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    snapshot = {
        "python": sys.version,
        "executable": sys.executable,
        "machine": platform.machine(),
        "packages": packages,
        "backend": jax.default_backend(),
        "configured_default_device": str(jax.config.jax_default_device),
        "devices": [
            {
                "id": device.id,
                "platform": device.platform,
                "kind": device.device_kind,
                "process_index": device.process_index,
            }
            for device in jax.devices()
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "runtime.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
    pending.replace(target)
    return snapshot
