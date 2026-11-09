"""Report the actual interpreter, packages and JAX backend; never infer a GPU."""

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys


def main() -> None:
    """Probe the selected environment and fail if its backend is unexpected."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-backend", choices=["cpu", "gpu"], required=True)
    args = parser.parse_args()
    report = {"python": sys.version, "machine": platform.machine(), "packages": {}}
    for name in [
        "jax",
        "jaxlib",
        "equinox",
        "optax",
        "distrax",
        "numpy",
        "mujoco",
        "tensorboard",
        "tensorboardX",
    ]:
        report["packages"][name] = importlib.metadata.version(name)
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        report["nvidia_smi"] = {
            "exit_code": gpu.returncode,
            "stdout": gpu.stdout,
            "stderr": gpu.stderr,
        }
    except FileNotFoundError:
        report["nvidia_smi"] = None
    print(json.dumps(report, indent=2), flush=True)
    import jax  # noqa: PLC0415 — preserve diagnostics before backend imports.

    import jaxolotl  # noqa: PLC0415

    env, params = jaxolotl.make("LetterWorld")
    state, observation = env.reset(jax.random.key(0), None, params)
    jax.block_until_ready(observation)
    backend = jax.default_backend()
    print(
        json.dumps(
            {
                "backend": backend,
                "devices": [str(d) for d in jax.devices()],
                "grid_shape": list(observation.features.grid.shape),
                "initial_propositions": env.compute_propositions(
                    state, params
                ).tolist(),
            },
            indent=2,
        ),
        flush=True,
    )
    if backend != args.require_backend:
        raise RuntimeError(f"Expected {args.require_backend}, observed {backend}")


if __name__ == "__main__":
    main()
