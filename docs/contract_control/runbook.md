# Run, score and replay the first specialist

The implemented first slice trains one PPO specialist for `phi2`, saves complete
bundles, evaluates a frozen policy on a development scenario, and replays the saved
trace. Two tiny CPU updates establish execution and checkpoint wiring, not policy
competence. GPU compatibility and learning remain unverified until the manual
Linux packet below is run.

## Source and environment

The Jaxolotl ancestor is `4f03c8fa533512fd5ab1b5885333532f5a03656e`. CRL's selected
implementation authority is `741db42542f07589f464b2633f18fd169c113589`. Do not advance
either source pin. Record the derivative code commit with `git rev-parse HEAD`;
the outer launcher also hashes source/configuration files, including uncommitted
changes. Keep that run commit separate from a later feedback commit.

Use Python 3.12 through Pixi. The locked Mac environment was installed and probed:
Python 3.12.15, JAX/jaxlib 0.7.2, Equinox 0.13.8, Optax 0.2.8, NumPy 2.5.4,
CPU backend on arm64. This does not establish NVIDIA support. Pixi 0.84.1 normalized
the CUDA platform's lockfile identifier from `p1` to `linux-64-cuda`; the package
URLs and versions did not change.

Commands below assume `pixi` is on PATH. The delivered Mac checkout includes an
isolated copy at `.pixi/bin/pixi`; prepend `.pixi/bin` to PATH for this terminal
or replace `pixi` in commands with `./.pixi/bin/pixi`. No global shell startup file
was changed. The project directory is `/Users/zhonghengli/Documents/code/marl/gcrl`.
The original staging checkout and run reports retain their original paths for
provenance; saved bundles and traces load independently of those historical paths.

```bash
export PIXI_NO_CONFIG=1
pixi install --locked -e default
export JAX_PLATFORMS=cpu
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
pixi run --locked python scripts/contract_control/launch.py \
  --report .artifacts/doctor-local --timeout 90 -- \
  python scripts/contract_control/doctor.py --require-backend cpu
```

All output names are create-once. Use a new attempt suffix after failure; retain
the old report. Every launcher report contains command, host, commit/source digest,
status, wall time, stdout and stderr. It survives learner import failures. A hard
outer watchdog and separate compilation/training phase watchdog bound the child.
If interrupted during checkpoint writing, a directory without `manifest.json`
is incomplete and cannot be loaded.
If a hard timeout interrupts a compiled update, the completed counter is a lower
bound: the in-flight block may have executed up to one more rollout. Record this
partial cost as bounded/unknown, not zero. No interrupted bundle is promoted to a
complete matched-budget result. Host peak memory is reported where available;
GPU peak memory remains null until a suitable device measurement is added.

## Freeze physical scenarios once

```bash
pixi run --locked python scripts/contract_control/launch.py \
  --report .artifacts/prepare-local --timeout 120 -- \
  python scripts/contract_control/main.py prepare --output data/contract_control/v1
```

This creates 4,096 training, 16 development and 128 final layouts. The generator
preserves native LetterWorld reset rules and checks serialized physical identities
across splits. All three contracts reuse each split's layouts. Different seeds
alone are not the overlap check. Existing banks refuse replacement. Transfer the
frozen banks manually, with SHA256 checks, when reproducing this exact experiment.
The current single-trace CLI refuses final-bank evaluation; final reporting is a
later frozen-protocol operation, not an accidental debugging command.

## Tiny CPU update and checkpoint pair

```bash
pixi run --locked python scripts/contract_control/launch.py \
  --report .artifacts/ppo-local --timeout 650 -- \
  python scripts/contract_control/main.py train-ppo \
  --config conf/contract_control/ppo_phi2_cpu.json \
  --bank data/contract_control/v1/train.npz \
  --output runs/contract_control/ppo_local
```

The named CPU override performs two rollouts of 4 environments × 16 physical
transitions: 128 transitions total, one PPO epoch and four minibatches per rollout.
Each task episode still has its genuine 75-transition horizon. A 16-step collection
cut does not reset the episode or remove bootstrap. Expected complete bundles:

```text
runs/contract_control/ppo_local/step_000000064/
runs/contract_control/ppo_local/step_000000128/
```

Each has a manifest, monitor table/hash, policy weights and full continuation state.
The latter includes optimizer, collector state, current observations, random key
and update counter. Exact resume requires matching configuration, bank, source
digest and runtime; policy-only replay can change devices. Resume into a new run
directory using `--resume <bundle>`. Parent bundle/hash and cumulative cost remain
in the resulting lineage. Changing the cap/config is a new run design, not exact
continuation under this interface.

## Inspect the same development scenario twice

```bash
pixi run --locked python scripts/contract_control/launch.py \
  --report .artifacts/eval-early --timeout 120 -- \
  python scripts/contract_control/main.py evaluate \
  --bundle runs/contract_control/ppo_local/step_000000064 \
  --bank data/contract_control/v1/development.npz --scenario 0 --seed 0 \
  --output runs/contract_control/ppo_local/early_trace.json

pixi run --locked python scripts/contract_control/launch.py \
  --report .artifacts/eval-later --timeout 120 -- \
  python scripts/contract_control/main.py evaluate \
  --bundle runs/contract_control/ppo_local/step_000000128 \
  --bank data/contract_control/v1/development.npz --scenario 0 --seed 0 \
  --output runs/contract_control/ppo_local/later_trace.json

pixi run --locked python scripts/contract_control/main.py replay \
  runs/contract_control/ppo_local/later_trace.json
```

Add `--render` to the replay command for the native Pygame view. Replay consumes
saved states/actions and does not rerun action selection. The text view is the
headless path. Rich traces include exact policy inputs and available predictions;
the monitor describes logical progress, not neural reasoning. Two checkpoints
may behave identically or both fail. Keep that result.

## Manual Linux GPU calibration: Stage 1

You create the private standalone repository, push, pull on the server, and run
these commands. No remote Codex, scheduler, automatic sync or remote logging is
required. Keep `upstream` pointed at Jaxolotl; public GitHub native forks remain
public. Never place large checkpoints or replay buffers in ordinary Git.

First record source commit, GPU model, driver, CUDA/JAX plugin versions and available
memory. Resolve/install the existing locked GPU environment without advancing JAX
or source pins. Dependency setup/download time is separate from calibration time.

```bash
export PIXI_NO_CONFIG=1
pixi install --locked -e gpu
export JAX_PLATFORMS=cuda
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report .artifacts/doctor-gpu --timeout 300 -- \
  python scripts/contract_control/doctor.py --require-backend gpu
```

Stop on an incompatible driver, failed dependency resolution, CPU fallback or
device initialization failure. Return the small report; do not silently update
the pinned algorithm stack. The actual server GPU/driver is currently unknown.

After copying and checking the frozen banks:

```bash
pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report .artifacts/ppo-gpu-calibration --timeout 2100 -- \
  python scripts/contract_control/main.py train-ppo \
  --config conf/contract_control/ppo_phi2_calibration.json \
  --bank data/contract_control/v1/train.npz \
  --output runs/contract_control/ppo_gpu_calibration
```

This allocation is 15 minutes compilation/initialization, then 20 minutes training
or 1,048,576 physical transitions, whichever occurs first. PPO uses 16 environments,
128 rollout steps, eight epochs and eight minibatches. It saves every 16 rollouts
(32,768 physical transitions) and at completion. The desired 10–20-minute learning
turnaround is a target, not a guarantee. A cap-limited run can still provide a
complete earlier checkpoint; report the cap and the actual interaction count.

Use the evaluation command with `pixi run --locked -e gpu`, the early and last
complete calibration bundles, and the same development bank/scenario/seed. Allocate
at most five minutes to the first development comparison. Manually transfer one
GPU-produced bundle and run CPU evaluation/replay early. A CUDA-produced weights
file being readable is not enough: compare its resulting CPU action distributions
and scores with declared numerical tolerances before claiming portability.

Return the launcher report, `result.json`, resolved `config.json`, `updates.jsonl`,
small traces and a list of bundle hashes through Git. Copy only these small records
into a tracked feedback directory. For a large bundle transfer, use a manual archive
and SHA256 check on both machines; keep the archive outside ordinary Git. No API key
or external experiment-logging service is used.

## Remaining allocation and statuses

The approved executable GPU workload total is at most 90 minutes: inventory 5,
PPO compile/train 35, first development comparison 5, and three remaining path
calibrations of 15 each. Stage 2 will supply those remaining commands after full
execution integration: each allows 10 minutes compilation and five minutes execution,
at most 65,536 physical transitions. GCRL's smoke allowance splits 32,768 primitive
and 32,768 auxiliary transitions, with at most one GCVF fitting epoch. Insufficient
success data means incomplete fit, not an unbounded collection retry.

The later full matrix needs a measured budget proposal. Use an equal aggregate
physical allowance per track family, divide specialist allowances across contracts,
and include every prerequisite collection in native lineage. Keep pilot/failure/
tuning costs separately. No first-slice result establishes full four-track completion.
