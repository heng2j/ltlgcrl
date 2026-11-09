# Start with one saved LetterWorld episode

The first CPU checkpoint-to-replay slice works. Two PPO checkpoints, after 64
and 128 training transitions, both satisfy `phi2` on one development scenario:
`d` at physical transition 33, then `b` at 34. Their sampled actions are identical.
The training log contains zero acceptances and seven rejections, so this example
does not establish learned performance or improvement.

The 2026-11-08 CPU milestone passed 130 targeted checks. Resuming the earlier
checkpoint reproduced the later weights and complete optimizer/collector state
byte-for-byte. These are historical CPU results; they do not validate a later
change, NVIDIA execution, or the full four-track experiment.
The [historical verification record](docs/contract_control/assets/reference_cpu_verification.json)
retains the original machine, commands and source identities, including failures.

## Read and replay

Run commands from the repository root, wherever this checkout lives. Use `pixi`
on PATH; the delivered Mac working copy also has `.pixi/bin/pixi`. That local
binary and its environment are not portable to Linux. Install the appropriate
Pixi executable there and use the committed lockfile.

The repository includes a
[reference trace](docs/contract_control/assets/reference_phi2_trace.json), copied
from the later CPU checkpoint's saved episode:

```bash
PIXI_NO_CONFIG=1 PIXI_CACHE_DIR="$PWD/.cache/pixi" JAX_PLATFORMS=cpu pixi run --locked -e default python \
  scripts/contract_control/main.py replay \
  docs/contract_control/assets/reference_phi2_trace.json
```

This replay needs no checkpoint. Fresh Git clones do not contain the original
ignored `runs/` directory; the guided lesson's original early/later artifacts can
be transferred separately when needed. The [runbook](docs/contract_control/runbook.md)
explains artifact transfer and running a new bounded example. Add `--render` for the native graphical view.
Rendering all 35 saved frames was checked headlessly at the first milestone;
interactive key handling was not manually tested.

![Native renderer at acceptance, physical transition 34](docs/contract_control/assets/reference_phi2_accepting_frame.png)

Read the [guided lesson](docs/contract_control/lesson.md) next. It follows the
events to monitor progress, actual policy inputs, rewards, value targets, and
contrastive learning mathematics. The
[experiment specification](docs/contract_control/experiment.md) records the
contract semantics, information boundaries, source pins, and comparison limits.

## What is ready, and what comes next

| Path | Current scope |
| --- | --- |
| Exact-acceptance PPO specialist | CPU training, complete bundles, exact CPU continuation, independently scored development rollout, and saved-trace replay |
| Local training visualization | TensorBoard event files and JSONL metric capture; see the runbook's coverage table for which callers emit each diagnostic |
| Automatic invocation reports | The launcher prepares a reviewable report after each supervised command; training and evaluation reports remain separate |
| Native GCRL-LTL and StructLTL | Native code and selected corrections/diagnostics exist; complete common-runner and bundle integration remains Stage 2 work |
| Categorical temporal CRL | Losses, categorical gradients, replay, and diagnostic components exist; complete temporal training/evaluation integration remains pending |
| GPU compatibility and learning | Not established by the CPU milestone; require the bounded manual calibration and its returned evidence |

For the remote server, follow the runbook in order: record the exact derivative
commit, install the locked GPU environment, verify the actual device, run the
approved capped PPO calibration, then inspect its complete bundles. View locally
written TensorBoard data through an SSH tunnel or copy it back. Return reviewed
invocation reports through Git; transfer a selected large bundle separately.

## One report for each command

Use the launcher's required `--report` argument to name a new directory under
`reports/contract_control/<unique-invocation-id>/`. IDs are supplied by you and
must not be reused. The runbook's bounded commands now prepare reports directly,
so new runs need no separate export step.
Recognized specialist commands also refuse a preexisting raw `--output`, keeping
an `input_refused` report instead of attributing stale artifacts to a new command.

| Location | Contents and timing |
| --- | --- |
| `runs/contract_control/<run-id>/` | Raw training outputs, complete checkpoints, and live TensorBoard logs |
| `reports/contract_control/<run-id>-train/` | Training invocation, environment, update evidence, summary and finalized metric copies; no evaluation episodes |
| `reports/contract_control/<run-id>-eval-early/` or `-eval-later/` | One explicit evaluation invocation and its captured trace/episode, linked to the selected checkpoint |

The launcher infers specialist `train-ppo --output` and `evaluate --output`.
Native `scripts/train.py` requires explicit `--run` pointing to its actual
absolute Hydra output directory. Optional `--purpose` records intent, and
repeatable `--trace` selects additional existing JSON traces. Capturing a report
does not run extra evaluations or complete the pending native common-runner.
An explicitly linked existing trace is labeled separately from episodes executed
by this invocation; a preexisting native raw run is flagged too.

Read `README.md`, `summary.json`, and `report.json` before sharing. Inspect both
the command status and `artifact_capture`: a successful child with partial or
failed capture makes `launcher_exit_code` nonzero. Completed, failed, and timed-out
commands attempt finalization; caught Ctrl-C does too. A hard-killed launcher or
lost host may leave a running, incomplete report.

The summary groups acceptance rates by checkpoint, contract, scenario bank,
inference convention, and evidence scope; its overall rate stays null. Each denominator
counts validated compact episode records. `scored_episodes` and `captured_traces`
distinguish those rows from copied rich files, so inspect capture errors and requested
versus scored counts before treating a report as complete. Linked historical traces
add no new evaluation exposure. Packaging checks hashes and schema and summarizes
recorded verifier outcomes; it does not rerun their semantics.

The default `--max-report-bytes` is 32 MiB for copied inputs. Weights and replay
are excluded, but stdout, stderr and generated metadata are outside that limit;
it is not a total-directory size cap. Raw files are retained when capture fails.
Use raw-run TensorBoard logs while training. The report's `tensorboard/` copy is
available after finalization and does not update live.

Add operator notes, inspect the report's contents and size, then manually stage
only the relevant report directories for your feedback commit. No launcher or
agent pushes them. The [runbook](docs/contract_control/runbook.md) gives the exact
GPU commands and transfer workflow; the legacy exporter remains optional for
older runs.

The aggregate approved GPU executable ceiling remains **90 minutes**, including
failed attempts. Only the first PPO path is currently ready for that packet.
The remaining three path calibrations await integration. The later full training
matrix needs a measured allocation; neither this guide nor enabling TensorBoard
adds runs, tuning, or evaluation draws to the approved budget.
