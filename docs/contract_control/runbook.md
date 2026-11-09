# Run locally, calibrate on Linux, and return inspectable evidence

The first complete path is the `phi2` PPO specialist: configuration → checkpoint
→ development rollout → independent score → saved-trace replay. Its CPU execution
has been checked; GPU compatibility and learned performance remain unestablished.
The other three complete execution integrations are Stage 2 work.

All paths below are relative to the repository root. Commands are manual, with
explicit output directories and caps. TensorBoard reads local files; no external
logging service, remote agent, scheduler, or automatic synchronization is required.

Each launcher invocation writes its reviewable report directly to
`reports/contract_control/<unique-invocation-id>/`. You supply the ID through
the required `--report` argument; the launcher does not generate IDs. Raw learner
outputs stay in `runs/`. Report preparation does not run an evaluation or consume
an additional policy rollout.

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
  --report reports/contract_control/doctor-gpu-001 --timeout 300 \
  --purpose 'Check the assigned GPU, locked dependencies, and native LetterWorld inputs' -- \
  python scripts/contract_control/doctor.py --require-backend gpu
```

Inspect `reports/contract_control/doctor-gpu-001/README.md`, `report.json`,
`stdout.txt`, and `stderr.txt`, including the artifact-capture status.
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
  --report reports/contract_control/prepare-local-001 --timeout 120 \
  --purpose 'Generate the frozen native scenario banks before policy outcomes' -- \
  python scripts/contract_control/main.py prepare --output data/contract_control/v1
```

Generate once, record hashes, and transfer. Existing outputs refuse replacement.
Do not regenerate a held-out bank after seeing outcomes. The current single-trace
evaluation command admits development banks only; final-bank reporting is a
later frozen-protocol operation.

## 4. Run the bounded PPO calibration and retain every attempt

Choose a new run ID once per training attempt. Give each command its own report
ID: the examples use the training ID plus `-train`, `-eval-early`, or
`-eval-later`. Every retry needs a new invocation ID. Run the following on Linux:

```bash
RUN_ID='phi2_gpu_001'
pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report "reports/contract_control/$RUN_ID-train" --timeout 2100 \
  --purpose 'Calibrate phi2 exact-acceptance PPO within the approved first-run cap' -- \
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

The launcher infers the raw run directory from `train-ppo --output` and prepares
the report after the child exits. No separate export command is needed. It
captures failures even before learner imports succeed and enforces phase limits
while a compiled call is in flight. Watch progress
from a second terminal without starting another learner:

```bash
RUN_ID='phi2_gpu_001'
tail -f "reports/contract_control/$RUN_ID-train/stdout.txt" "reports/contract_control/$RUN_ID-train/stderr.txt"
```

After the run, inspect these records:

| Location | What it establishes |
| --- | --- |
| `reports/contract_control/<run-id>-train/README.md` | Purpose, report-reading guidance and operator-note area |
| Report `invocation.json`, `manifest.json`, `environment.json`, and `report.json` | Command, machine, run commit, source digest, command/capture status, separate execution/capture time and available host memory measurement |
| Launcher `stdout.txt` / `stderr.txt` | Full child output, including import, compiler, device, or runtime failures |
| Report `updates.jsonl`, `episodes.jsonl`, and `summary.json` | Captured update evidence and summary; a training-only invocation has no evaluation episodes |
| Report `artifact-manifest.json`, `traces/`, and `tensorboard/` | Captured artifact paths/hashes, explicitly selected or inferred traces, and finalized local metric copies |
| `<run>/config.json` | Resolved configuration and explicit caps |
| `<run>/updates.jsonl` | Completed rollout updates, physical outcome counters, and finite-state checks |
| `<run>/result.json` | Final run status, cumulative/this-invocation accounting, and complete checkpoint paths, if the learner reached this write |
| `<run>/tensorboard/seed_<seed>/` | Scalar metric JSONL and, when enabled, TensorBoard event files |
| `<run>/step_<physical-count>/manifest.json` | Complete bundle identity, file hashes, training lineage and configuration |

Inspect both command and capture results. `report.json` keeps the child
`exit_code` and execution `status`, with artifact packaging under
`artifact_capture`. If the child succeeds but capture is partial or fails,
`launcher_exit_code` is 1 so the missing evidence is actionable; a nonzero child
exit remains nonzero. `wall_seconds` describes child execution and
`capture_seconds` describes report finalization. The summary also keeps
`command_status` separate from capture status.

Completed, failed, and timed-out child commands all attempt report finalization.
Ctrl-C while the launcher is supervising the child terminates its process group
and attempts an `interrupted` report. Killing the launcher itself, host loss, or a
hard kill can prevent finalization; a still-running manifest is incomplete
evidence, not a finished report. Raw run outputs and launcher logs remain useful
when copying artifacts fails.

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

For recognized specialist training and evaluation commands, the launcher
refuses a preexisting `--output` before executing the child. It retains an
`input_refused` report instead of treating stale files as evidence from a new
invocation. An explicit existing `--trace` is allowed, but is marked
`linked_existing` rather than counted as an episode executed by this invocation.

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

For an already approved native `scripts/train.py` invocation, give the launcher
`--run` with the **absolute actual Hydra run directory**, and place `--report`
under `reports/contract_control/<unique-invocation-id>`. The launcher cannot infer
Hydra's output directory from native overrides. Pointing `--run` at the checkout
or the wrong run can leave metrics uncaptured; inspect `artifact_capture`.
Keep that command's existing approved timeout and training overrides. Native
common-runner and complete-bundle integration is still Stage 2 work.
Keep the native `tensorboard.directory` at its default `tensorboard` for this
capture path; the report collector discovers that directory beneath `--run`.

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

Use `<raw-run>/tensorboard/` for live viewing. The launcher copies TensorBoard
files into `<report>/tensorboard/` only during finalization; that report copy is
a snapshot, not a live mirror. After finalization, a returned training report can
be viewed locally with:

```bash
RUN_ID='phi2_gpu_001'
pixi run --locked -e default tensorboard \
  --logdir "reports/contract_control/$RUN_ID-train/tensorboard" \
  --host 127.0.0.1 --port 6006
```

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
  --report "reports/contract_control/$RUN_ID-eval-early" --timeout 120 \
  --purpose 'Evaluate the selected early checkpoint on fixed development scenario 0, seed 0' -- \
  python scripts/contract_control/main.py evaluate \
  --bundle "$EARLY_BUNDLE" --bank data/contract_control/v1/development.npz \
  --scenario 0 --seed 0 --output "runs/contract_control/$RUN_ID/early_trace.json"

pixi run --locked -e gpu python scripts/contract_control/launch.py \
  --report "reports/contract_control/$RUN_ID-eval-later" --timeout 120 \
  --purpose 'Evaluate the selected later checkpoint with the same development scenario and seed' -- \
  python scripts/contract_control/main.py evaluate \
  --bundle "$LATER_BUNDLE" --bank data/contract_control/v1/development.npz \
  --scenario 0 --seed 0 --output "runs/contract_control/$RUN_ID/later_trace.json"
```

The launcher captures each `evaluate --output` trace automatically. Each
evaluation has its own report and episode record, linked to the checkpoint named
in that invocation and trace. The earlier training report is not retrospectively
rewritten, and it contains no evaluation episodes. Report preparation performs
no automatic extra evaluation. Repeated launcher `--trace <json>` flags can
include additional already-existing, explicitly selected traces without running
their policies again.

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

## 7. Review the automatic reports and transfer selected evidence

No export step is required for new launcher runs. After each invocation finishes,
inspect its existing `reports/contract_control/<invocation-id>/` directory and add
operator notes to its README: purpose, manual changes or interruptions, unusual
device conditions, remaining allocation, and the concrete question to investigate.

The launcher keeps these controls explicit:

| Option | Meaning |
| --- | --- |
| `--report <directory>` | Required create-once report destination; choose a unique invocation ID |
| `--timeout <seconds>` | Existing outer execution ceiling; phase limits still apply |
| `--cwd <directory>` | Child working directory; defaults to the launcher's current directory |
| `--run <directory>` | Raw learner directory; inferred for specialist `train-ppo`, explicit absolute path for native Hydra runs |
| `--trace <json>` | Repeatable extra trace input; specialist evaluation output is already inferred |
| `--purpose <text>` | Why this invocation is being run; retained in the report |
| `--max-report-bytes <bytes>` | Copied-input ceiling, default 33,554,432 bytes (32 MiB) |

Keep report and raw run directories separate. When `--cwd` differs from the
current terminal directory, use absolute `--run` and `--trace` paths to avoid
ambiguity. Only selected small artifacts are copied; model weights, continuation
state and replay buffers are excluded. The raw inputs are retained.

A finalized report uses this layout; optional sources can be absent without
inventing their contents:

```text
reports/contract_control/<unique-invocation-id>/
├── README.md
├── manifest.json
├── environment.json
├── updates.jsonl
├── episodes.jsonl
├── summary.json
├── traces/
├── tensorboard/
├── checkpoints/              # Small manifests and monitor records, when available
├── artifact-manifest.json
├── invocation.json
├── report.json
├── report.txt
├── stdout.txt
└── stderr.txt
```

The launcher can also retain `phase.json` when the child reports execution
phases. Environment capture incorporates the child's runtime details when
available; a failure before those details are written remains explicit.
An existing native `--run` is flagged `raw_run_preexisting`. Prefer a new actual
Hydra run directory so per-invocation metrics and cost cannot be confused with
older work.

Interpret `summary.json` by its actual denominator. Its top-level
`acceptance_rate` is intentionally null. `evaluation_groups` separates checkpoint,
contract and formula hash, scenario-bank hash and split, inference convention,
and `evidence_scope`; each
group's rate is accepted traces divided by its `scored_episodes`, including
rejected, deadline, and other pending outcomes. Exact duplicate trace hashes are
deduplicated. `counts.requested_traces`, `scored_episodes`, `captured_traces`,
`unscored_trace_requests`, `duplicate_trace_requests`, `this_invocation_episodes`,
and `linked_existing_episodes` expose missing capture and historical links.
`captured_traces` counts rich files; a valid compact episode can remain scored
when its rich file exceeds the copy cap. A partial report's scored subset is not the denominator
of a complete planned evaluation, and linked traces add no new physical exposure.

Episode records summarize the trace's recorded independent-verifier outcome.
Report capture checks hashes and schema; it does not rerun physical or temporal
semantics. Its `scoring_provenance` states that limit. Training outcome curves and
their denominators remain distinct from these evaluation groups. Update-record
counts are also not interaction counts: read recorded physical transitions,
internal decisions, optimizer updates and per-invocation versus lineage cost in
their own units.
The `training` summary adds the specialist's per-update outcome counts before
calculating its training rate. It retains the latest cumulative transition
counter rather than summing repeated cumulative snapshots. Native rows keep
their writer metadata and separate step axes; they are not pooled across seeds
or GCVF stages. Missing counters and zero-denominator rates remain null.

The **32 MiB limit applies to copied inputs, not total report size**. Captured
`stdout.txt` and `stderr.txt` are currently uncapped, and generated JSON metadata
is outside that limit. A verbose command can therefore produce a larger report.
Inspect size and content before Git staging. If capture reaches its limit or
fails, inspect the explicit `artifact_capture` status and error in `report.json`;
retain the raw evidence rather than silently truncating it or increasing limits.

Return the relevant invocation reports, whether commands succeeded or failed:

| Evidence | Why it is needed |
| --- | --- |
| Training launcher report, invocation and stdout/stderr | Exact command, source identity, environment failure details and time/cost |
| Resolved config, result if present, update log and scalar metrics | Actual settings, completed work, incomplete-run boundaries and learning diagnostics |
| TensorBoard event files within capture limits | Finalized local snapshot of the same scalar history; JSONL remains inspectable |
| Complete bundle manifests and file hashes | Which learned components were evaluated and how to verify a later transfer |
| Each evaluation report and captured development trace | Independent semantic verdict, actions, observations, predictions and stopping evidence linked to its checkpoint |
| Device-check and evaluation launcher reports | Actual GPU/package compatibility and accounting of comparison work |
| A short note | What ran, what failed, any manual setting changes, remaining budget, and the next concrete question |

Keep device-check, training, and evaluation reports as separate invocation
directories. A training report does not claim evaluation results, and a failed
import does not manufacture missing learner outputs. Do not add secrets, whole
environments, or unrelated files.

`scripts/contract_control/export_feedback.py` remains an optional legacy tool for
older runs/reports. It creates its historical nested feedback packet using an
explicit allowlist and separate output directory. It is not required after the
new automatic reporting path and does not add evaluation. Consult
`export_feedback.py --help` when recovering an older packet.

The user performs Git publication. From the server checkout after inspecting the
prepared packet, for example:

```bash
git switch -c "feedback/$RUN_ID"
git add "reports/contract_control/$RUN_ID-train" \
  "reports/contract_control/$RUN_ID-eval-early" \
  "reports/contract_control/$RUN_ID-eval-later"
git diff --cached --stat
git diff --cached
git commit -m "Add calibration feedback for $RUN_ID"
git push -u origin "feedback/$RUN_ID"
```

On the local checkout, fetch that branch and inspect the packet, or cherry-pick
its feedback-only commit onto the intended branch. Keep the run's recorded code
commit intact; the feedback commit merely transports observations. The agent
does not push or launch another run from these instructions.

After pushing, send the repository name, feedback branch or commit, report paths
and your concrete question in this chat. Those pointers identify the exact data
to fetch and review. Include the run's code commit and remaining allocation in
your note so a recommendation cannot silently expand the experiment budget.

Stage only the named reports that actually exist and have been reviewed. Add a
device-check report explicitly if it is relevant; do not use a blanket
`git add reports/`. The user performs any commit and push manually. Neither the
launcher nor the agent publishes these files.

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
