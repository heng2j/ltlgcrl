# Run locally, calibrate on Linux, and return inspectable evidence

The first complete path is the `phi2` PPO specialist: configuration → checkpoint
→ development rollout → independent score → saved-trace replay. Its CPU execution
has been checked; GPU compatibility and learned performance remain unestablished.
The other three complete execution integrations are Stage 2 work.

All paths below are relative to the repository root. Commands are manual, with
explicit output directories and caps. TensorBoard reads local files; no external
logging service, remote agent, scheduler, or automatic synchronization is required.

## 1. Prepare an exact source handoff

The implementation authorities remain fixed:

| Source | Commit |
| --- | --- |
| Jaxolotl ancestor | `4f03c8fa533512fd5ab1b5885333532f5a03656e` |
| Selected JaxGCRL CRL recipe | `741db42542f07589f464b2633f18fd169c113589` |

The derivative has its own commit. Record that commit for every run; do not
substitute an upstream pin for the code actually executed. Logging/configuration
changes can change the resolved configuration hash, so read the run's saved
`config.json` and bundle manifest rather than reusing a hash from an older chat.

You create the standalone private repository and push its reviewed source. Keep
upstream history, attribution, and the `upstream` remote. A native GitHub fork of
a public repository is not a private derivative. Do not put checkpoints, replay
buffers, virtual environments, or the whole `runs/` directory in Git.

On the Linux server, use an existing checkout or clone into a new directory.
Replace the quoted placeholders below; they are not literal project values:

```bash
REPO_URL='git@github.com:YOUR_ACCOUNT/YOUR_PRIVATE_REPOSITORY.git'
SERVER_REPO='/absolute/server/path/gcrl'
RUN_COMMIT='REPLACE_WITH_REVIEWED_DERIVATIVE_COMMIT'
git clone "$REPO_URL" "$SERVER_REPO"
cd "$SERVER_REPO"
git checkout --detach "$RUN_COMMIT"
git rev-parse HEAD
git status --short
```

For an existing checkout, use `git fetch origin` and check out the recorded
commit instead of cloning again. Preserve any local changes before switching.
Run from a clean reviewed checkout where practical. The outer launcher also
records a digest of source/configuration/lockfile inputs, so uncommitted changes
remain distinguishable. The later feedback commit is not the training commit.

## 2. Install the locked environment and identify the actual device

Install a Linux Pixi executable using the
[official installation instructions](https://pixi.prefix.dev/latest/installation/),
then open a terminal with `pixi` on PATH. A Mac `.pixi/` environment cannot be
copied to Linux. Python 3.12 and package versions come from this repository's
manifest and lockfile; do not layer an unrelated Python environment over them.

On Linux, from the repository root:

```bash
export PIXI_NO_CONFIG=1
export PIXI_CACHE_DIR="$PWD/.cache/pixi"
pixi --version
pixi install --locked -e gpu
export JAX_PLATFORMS=cuda
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
mkdir -p .cache/matplotlib
nvidia-smi
sha256sum pyproject.toml pixi.lock conf/contract_control/ppo_phi2_calibration.json
```

`--locked` refuses a stale lockfile rather than silently resolving new versions.
Return the error if resolution, installation, or the lockfile fails. Setup and
downloads are recorded separately from executable calibration time. If your
server allocates a particular GPU, set its assigned `CUDA_VISIBLE_DEVICES` before
the device check and record that setting; do not assume device 0 is available.

The locked GPU environment selects JAX's CUDA 12 package support. The installed
driver, GPU architecture, and runtime still have to work together; use the actual
probe and the [JAX installation reference](https://docs.jax.dev/en/latest/installation.html)
to diagnose a failure, without silently advancing the pinned stack.

```bash
pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report .artifacts/doctor-gpu-001 --timeout 300 -- \
  python scripts/contract_control/doctor.py --require-backend gpu
```

Inspect `.artifacts/doctor-gpu-001/report.json`, `stdout.txt`, and `stderr.txt`.
The report should identify the GPU, driver, package versions, JAX devices and
`backend: gpu`, plus a `[7,7,13]` LetterWorld observation and an empty initial
event. A successful import or `nvidia-smi` alone is insufficient. Stop and return
the report on CPU fallback, failed initialization, or incompatible dependencies.

For local CPU development, use `pixi install --locked -e default`, set
`JAX_PLATFORMS=cpu`, omit `-e gpu`, and require backend `cpu`. The delivered Mac
working copy may use `./.pixi/bin/pixi`; this is a local convenience, not a
repository dependency or a global shell configuration change.

## 3. Transfer the frozen scenario banks

The current bank version has 4,096 training, 16 development, and 128 final physical
scenarios. These are shared across contracts and methods. Actual map/start hashes
establish non-overlap; different seed integers alone do not.

If the banks already exist locally, transfer those exact files. From your local
machine, replace the quoted server/path placeholders:

```bash
SERVER='YOUR_USER@YOUR_SERVER'
SERVER_REPO='/absolute/server/path/gcrl'
shasum -a 256 data/contract_control/v1/*.npz
ssh "$SERVER" "mkdir -p '$SERVER_REPO/data/contract_control/v1'"
scp data/contract_control/v1/*.npz "$SERVER:$SERVER_REPO/data/contract_control/v1/"
```

On the server, run `sha256sum data/contract_control/v1/*.npz` and compare all three
digests. Inspect the destination before copying so an existing bank is not
silently replaced. Paths used in these SSH examples should not contain a literal
single quote; adjust quoting explicitly if yours does.

Only when creating a new bank version, use the bounded CPU preparation command
(this explicitly overrides a previously exported CUDA backend):

```bash
JAX_PLATFORMS=cpu pixi run --locked -e default python scripts/contract_control/launch.py \
  --report .artifacts/prepare-local-001 --timeout 120 -- \
  python scripts/contract_control/main.py prepare --output data/contract_control/v1
```

Generate once, record hashes, and transfer. Existing outputs refuse replacement.
Do not regenerate a held-out bank after seeing outcomes. The current single-trace
evaluation command admits development banks only; final-bank reporting is a
later frozen-protocol operation.

## 4. Run the bounded PPO calibration and retain every attempt

Choose a new run ID once per attempt. Reuse it across that attempt's reports,
logs, traces, and feedback export. Run the following on Linux:

```bash
RUN_ID='phi2_gpu_001'
pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report ".artifacts/$RUN_ID-train" --timeout 2100 -- \
  python scripts/contract_control/main.py train-ppo \
  --config conf/contract_control/ppo_phi2_calibration.json \
  --bank data/contract_control/v1/train.npz \
  --output "runs/contract_control/$RUN_ID"
```

This allows **15 minutes compilation/initialization**, followed by **20 minutes
training or 1,048,576 physical transitions**, whichever comes first. Each rollout
collects `16×128=2,048` physical transitions; the configured ceiling is 512
rollouts. The checkpoint interval is 16 rollouts, or 32,768 transitions. Eight PPO
epochs and eight minibatches reuse each rollout; optimizer updates are not new
environment interactions. The desired 10–20-minute learning turnaround remains
a target to investigate.

The outer launcher captures failures even before learner imports succeed. It
also enforces phase limits while a compiled call is in flight. Watch progress
from a second terminal without starting another learner:

```bash
RUN_ID='phi2_gpu_001'
tail -f ".artifacts/$RUN_ID-train/stdout.txt" ".artifacts/$RUN_ID-train/stderr.txt"
```

After the run, inspect these records:

| Location | What it establishes |
| --- | --- |
| `.artifacts/<run-id>-train/invocation.json` and `report.json` | Command, machine, run commit, source digest, exit status, elapsed time and available host memory measurement |
| Launcher `stdout.txt` / `stderr.txt` | Full child output, including import, compiler, device, or runtime failures |
| `<run>/config.json` | Resolved configuration and explicit caps |
| `<run>/updates.jsonl` | Completed rollout updates, physical outcome counters, and finite-state checks |
| `<run>/result.json` | Final run status, cumulative/this-invocation accounting, and complete checkpoint paths, if the learner reached this write |
| `<run>/tensorboard/seed_<seed>/` | Scalar metric JSONL and, when enabled, TensorBoard event files |
| `<run>/step_<physical-count>/manifest.json` | Complete bundle identity, file hashes, training lineage and configuration |

A bundle contains `weights.eqx`, `resume.eqx`, `monitor.json`, and its manifest.
A directory without the manifest is incomplete. A time-limited run may still
have an earlier complete checkpoint. Report the actual status; do not relabel a
cap-limited or insufficient-data stage as completed learning.

If interrupted inside an update, completed counters are a lower bound; an
additional in-flight rollout may have executed. Retain that bounded uncertainty
instead of recording zero cost. Host peak memory is reported where available;
GPU peak memory remains unavailable unless measured explicitly.

All output paths are create-once. A retry gets a new ID and consumes remaining
approved allocation; it does not reset the budget. Exact continuation uses
`train-ppo --resume <complete-bundle>` with the same resolved configuration,
bank, source/runtime requirements, and a new output directory. Changing a cap
or configuration is a new run design rather than an exact resume.

For the tiny local wiring example, replace the GPU config with
`conf/contract_control/ppo_phi2_cpu.json`, use the default CPU environment and a
650-second outer cap. Its two `4×16` rollouts total 128 transitions and create
`step_000000064` and `step_000000128`. This is not a competence test.

## 5. Read training metrics with local TensorBoard

The specialist configuration enables TensorBoard event capture by default via
`tensorboard_enabled`. The writer also preserves a readable `metrics.jsonl`
beside the events under `<run>/tensorboard/seed_<seed>/`. Events are written using
`tensorboardX` and viewed with `tensorboard`; TensorFlow is not needed by this
integration. No data is uploaded. An older run made before instrumentation will
not acquire loss curves merely because TensorBoard is opened later.

For a newly declared run, `tensorboard_enabled: false` disables the optional
writer and diagnostic reduction, so neither event files nor its `metrics.jsonl`
are created. The basic `updates.jsonl`, configuration, and launcher reports
remain. This changes the resolved configuration hash; do not edit it midway
through an exact continuation. Native PPO uses the
separate opt-in setting `tensorboard.enabled` and explicit `record_diagnostics`
collection. Native physical-step logging currently supports GCRL-LTL and StructLTL;
other native algorithms refuse this opt-in until their accounting is audited.
For a prepared native training configuration, set `tensorboard.enabled=true` on
the existing training command. Fresh clones first run `pixi run --locked copy-templates`
to materialize ignored local Hydra configurations; preserve any existing local
configuration edits rather than replacing them. Enabling native logging does not authorize its reference training
budget or complete the common evaluation integration.
`scripts/train.py` enables PPO's `record_diagnostics` automatically for that
TensorBoard opt-in; a second manual diagnostic flag is unnecessary.

Keep the raw JSONL and event files. TensorBoard smoothing is a display choice,
not a change to recorded measurements. Compare runs on physical-transition
counts; read compile time, wall time, and optimizer updates separately. These
are training diagnostics, not independently measured final acceptance rates.
The [TensorBoard guide](https://www.tensorflow.org/tensorboard/get_started)
describes viewing runs from a log directory.

For the specialist, start with `ppo/actor_loss`, `ppo/value_loss`, `ppo/entropy`,
`ppo/approximate_kl`, `ppo/clip_fraction`, `ppo/gradient_norm_pre_clip`, and
`ppo/gradients_finite`. Loss summaries average the optimizer minibatches/epochs;
the `ppo/rollout_values`, `ppo/rollout_targets`, and `ppo/rollout_advantages`
histograms describe the original collected rollout. `train/accepted_episodes`,
`train/rejected_episodes`, and `train/deadline_episodes` count outcomes in that
rollout. `train/acceptance_fraction` is undefined when no episodes finished,
and is not a held-out success rate. `cost/physical_transitions` and
`cost/optimizer_updates` have different units.

The [local writer](../../src/jaxolotl/logging/tensorboard.py) stores undefined or
nonfinite scalar values as JSON `null`, rather than zero; nonfinite values also
produce diagnostic indicators. Histograms report finite/nonfinite counts. They
summarize tensors on device and transfer bounded summaries, not every learner
tensor. The specialist's training timing includes per-update logging and
checkpoint work; the launcher also captures initialization and writer setup.

On the server, in a separate terminal rooted at this checkout:

```bash
export PIXI_NO_CONFIG=1
export PIXI_CACHE_DIR="$PWD/.cache/pixi"
pixi run --locked -e gpu tensorboard \
  --logdir runs/contract_control --host 127.0.0.1 --port 6006
```

On your local machine, keep this SSH tunnel running:

```bash
SERVER='YOUR_USER@YOUR_SERVER'
ssh -N -L 127.0.0.1:6006:127.0.0.1:6006 "$SERVER"
```

Open [the local TensorBoard page](http://127.0.0.1:6006). If local port 6006 is
occupied, change only the first `6006` in the forwarding specification to `6007`
and browse port 6007; the server listener stays on 6006. Stop the viewer and
tunnel with Ctrl-C. The learner does not depend on either process staying open.

Alternatively, manually copy an event directory to your local machine and run
the same TensorBoard command with `-e default` and that local `--logdir`. Serving
copied events runs no policy and requires no checkpoint. Use a narrower logdir
to avoid mixing unrelated experiments in the display.

Coverage must be interpreted per caller:

| Diagnostic | Current capture status | Interpretation |
| --- | --- | --- |
| Specialist PPO loss, entropy, optimization diagnostics and rollout counters | Wired into the specialist training writer | Training-policy/objective diagnostics; full-contract outcome counters are not held-out evaluation |
| Native PPO diagnostics | Opt-in through native `tensorboard.enabled`; diagnostic collection is explicit | Read both physical-interaction and internal-decision axes. Native episode rewards/tasks are not common-evaluator acceptance; logging does not match specialist objectives |
| CRL loss, sampler, duplicate-goal and gradient diagnostics | Reducer/writer components available; complete temporal training loop pending | Available components do not imply existing trained CRL runs or automatically emitted curves |
| Independent acceptance, witness times, physical events and stop reason | Available in specialist saved evaluation traces | The offline verifier is authoritative for these traces; training reward curves do not replace it |
| Native mask, planner and old/next automaton diagnostics | Diagnostic interfaces are available; persisted common execution logging remains Stage 2 work | These are evaluation-controller observations, not PPO-training streams. Missing mask/sequence-switch callbacks are unavailable, not zero |
| Native training epsilon decisions | Captured as internal decisions minus executed physical transitions | An epsilon decision consumes no physical transition; keep the two counters distinct |
| GCVF collection/fitting cost and loss | Wired into opt-in native TensorBoard streams `seed_<id>/gcvf_collection` and `seed_<id>/gcvf_fit`; complete common bundle path pending | Collection uses physical-transition steps; fitting uses optimizer-update steps. Its MSE measures fit to primitive-critic labels, not full-contract acceptance |
| PPO hindsight-goal/InfoNCE diagnostics; CRL GAE; specialist action-mask triggers | Not applicable to those paths | Absence is not zero, success, or a missing algorithmic feature to invent |

Inspect actual emitted tags and JSONL fields when comparing versions. A missing
metric should remain missing; do not fabricate zero values or infer successful
learning from finite losses, retrieval accuracy, or high reward alone.

## 6. Evaluate complete bundles within the existing comparison allowance

The first development comparison has a **five-minute aggregate executable cap**.
It is shared across attempts and any GPU-to-CPU policy check. The commands below
do not authorize extra scenarios, seeds, checkpoint sweeps, or final evaluation.
Choose the first and last complete bundles from the actual `result.json` or
validated manifests; a stopped run may not have reached the planned final count.
Keep `RUN_ID` set to the training attempt's ID in this terminal.

```bash
EARLY_BUNDLE='runs/contract_control/phi2_gpu_001/step_REPLACE_WITH_EARLY_COUNT'
LATER_BUNDLE='runs/contract_control/phi2_gpu_001/step_REPLACE_WITH_LATER_COUNT'
pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report ".artifacts/$RUN_ID-eval-early" --timeout 120 -- \
  python scripts/contract_control/main.py evaluate \
  --bundle "$EARLY_BUNDLE" --bank data/contract_control/v1/development.npz \
  --scenario 0 --seed 0 --output "runs/contract_control/$RUN_ID/early_trace.json"

pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report ".artifacts/$RUN_ID-eval-later" --timeout 120 -- \
  python scripts/contract_control/main.py evaluate \
  --bundle "$LATER_BUNDLE" --bank data/contract_control/v1/development.npz \
  --scenario 0 --seed 0 --output "runs/contract_control/$RUN_ID/later_trace.json"
```

Read both outcomes, including failure, pending-at-deadline, and disagreement
diagnostics. Hold scenario, contract, sampled inference and seed fixed; only the
checkpoint changes. Shared random keys do not force shared trajectories once
action choices diverge. A single accepted episode is not a learning criterion.

```bash
pixi run --locked -e gpu python scripts/contract_control/main.py replay \
  "runs/contract_control/$RUN_ID/later_trace.json"
```

For graphical stepping, copy the trace locally and add `--render`. Saved-trace
replay does not prove that GPU-produced policy weights execute equivalently on
CPU. Transfer one complete bundle separately and, within the remaining approved
allowance, reload/evaluate it with `JAX_PLATFORMS=cpu` on the identical development
scenario/seed. Keep the CPU trace distinct. Compare action distributions and
values with declared tolerances before claiming cross-device numerical parity;
successful file loading alone is weaker evidence. Stop when the remaining
allocation cannot cover another check, and return the existing evidence.

## 7. Export small feedback, and transfer large bundles separately

After the learner exits and its writer closes, export an explicit allowlist.
This command prepares files locally; it does not commit, push, or upload:

```bash
pixi run --locked -e gpu python scripts/contract_control/export_feedback.py \
  --run "runs/contract_control/$RUN_ID" \
  --report ".artifacts/$RUN_ID-train" \
  --trace "runs/contract_control/$RUN_ID/early_trace.json" \
  --trace "runs/contract_control/$RUN_ID/later_trace.json" \
  --output "reports/contract_control/$RUN_ID"
```

Pass only traces that actually exist. Repeated `--trace` flags name the precise
JSON files to include. The exporter uses bounded file/size rules and refuses an
existing output directory; it does not recursively copy arbitrary run contents,
checkpoint weights, continuation state, or replay buffers. Inspect its manifest
and exclusions. Its packet contains a README, run/configuration identity and file
hashes, bounded launcher outputs, update/scalar JSONL, per-seed TensorBoard events,
the explicitly selected traces, and checkpoint manifests/monitor records only.
The copied-input cap is **32 MiB and 256 files**, plus a small generated README
and feedback manifest. If a size limit prevents export, retain the
error and original logs; do not silently truncate evidence or expand the cap.
If failure occurred before the run directory existed, return the launcher
report directly rather than manufacturing missing run outputs.

Return the following evidence, whether the run succeeded or failed:

| Evidence | Why it is needed |
| --- | --- |
| Training launcher report, invocation and stdout/stderr | Exact command, source identity, environment failure details and time/cost |
| Resolved config, result if present, update log and scalar metrics | Actual settings, completed work, incomplete-run boundaries and learning diagnostics |
| TensorBoard event files within export limits | Local visualization of the same scalar history; JSONL remains inspectable |
| Complete bundle manifests and file hashes | Which learned components were evaluated and how to verify a later transfer |
| Explicit development traces | Independent semantic verdict, actions, observations, predictions and stopping evidence |
| Device-check and evaluation launcher reports | Actual GPU/package compatibility and accounting of comparison work |
| A short note | What ran, what failed, any manual setting changes, remaining budget, and the next concrete question |

The run exporter starts from the specified training report; also retain the
device-check and evaluation report directories. Copy those small reports into
clearly named feedback subdirectories, or send them separately if the exporter
does not include them. Do not add secrets, whole environments, or unrelated files.

The user performs Git publication. From the server checkout after inspecting the
prepared packet, for example:

```bash
git switch -c "feedback/$RUN_ID"
git add "reports/contract_control/$RUN_ID"
git diff --cached --stat
git diff --cached
git commit -m "Add calibration feedback for $RUN_ID"
git push -u origin "feedback/$RUN_ID"
```

On the local checkout, fetch that branch and inspect the packet, or cherry-pick
its feedback-only commit onto the intended branch. Keep the run's recorded code
commit intact; the feedback commit merely transports observations. The agent
does not push or launch another run from these instructions.

After pushing, send the repository name, feedback branch or commit, packet path
and your concrete question in this chat. Those pointers identify the exact data
to fetch and review. Include the run's code commit and remaining allocation in
your note so a recommendation cannot silently expand the experiment budget.

For one selected complete bundle, make an archive outside ordinary Git on the
server, retaining all four bundle files:

```bash
tar -czf "runs/contract_control/$RUN_ID-selected-bundle.tar.gz" -C "$LATER_BUNDLE" \
  manifest.json monitor.json weights.eqx resume.eqx
sha256sum "runs/contract_control/$RUN_ID-selected-bundle.tar.gz"
```

Copy that explicit archive manually, compare its SHA256 locally using
`shasum -a 256`, and extract into a new directory. Internal bundle hashes provide
another integrity check when loading. Do not substitute a later GCVF or other
auxiliary component into an earlier-budget native bundle. Replay buffers and
additional checkpoints stay remote unless an explicit transfer is needed.

## 8. Preserve the remaining allocation and claim limits

The approved aggregate GPU executable ceiling is still 90 minutes:

| Stage | Ceiling | Current readiness |
| --- | --- | --- |
| Device/dependency inventory | 5 minutes | Manual probe above |
| First PPO calibration | 15 minutes initialization/compile + 20 minutes training | Capped specialist command above |
| First development comparison | 5 minutes total | Complete bundle evaluation/replay; no additional campaign |
| Native GCRL-LTL calibration | 10 minutes compile + 5 minutes execution | Awaiting full Stage 2 path; ≤65,536 physical transitions split 32,768 primitive + 32,768 auxiliary, ≤1 GCVF fit epoch |
| Categorical CRL calibration | 10 minutes compile + 5 minutes execution | Awaiting full temporal loop; ≤65,536 physical transitions |
| Native StructLTL calibration | 10 minutes compile + 5 minutes execution | Awaiting common execution/bundle path; ≤65,536 physical transitions |

Setup/download time is recorded separately. Failures and discarded attempts
remain in the development cost ledger. Native reference configurations with
larger training allowances are not the approved calibration commands.

Before the full demonstration matrix, use measured calibration cost to propose
an equal aggregate interaction allowance per track family. Divide each specialist
family across its three contracts and include native prerequisite/auxiliary
collection. Keep implementation validation, completed authorized execution, and
behavioral learning as separate statuses. TensorBoard makes a run inspectable;
it does not establish any of those statuses by itself.
