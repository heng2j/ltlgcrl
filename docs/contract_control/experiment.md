# LetterWorld contract-control experiment

This educational experiment compares four systems on three complete temporal
contracts. The first deliverable is a truthful PPO path from configuration to
checkpoint, physical rollout, independent score, and replay. It does not require
successful learning before a failed or unfinished experiment can be inspected.

As of 2026-11-08, the Stage 1 CPU checkpoint-to-replay path is verified: 130 targeted
checks pass, two tiny phi2 PPO updates produced complete bundles, and independent
scoring agrees with their saved development traces. Exact CPU continuation also
reproduced the later checkpoint and full collector/optimizer state byte-for-byte.
Categorical CRL components and the
native corrections have unit-test evidence; their complete collection, training,
checkpoint, and common-evaluation paths remain Stage 2 work. No GPU calibration
or behavioral-learning result is established. Runtime reports, including failed
attempts, identify the machine, command, source commit, modified-source hash,
exit status, and cost. A CPU check does not establish GPU compatibility.

Local scalar capture writes TensorBoard events and JSONL without a remote logging
service. The specialist enables event capture by default; native PPO capture is
opt-in. These training metrics retain each method's objective and step meanings.
CRL diagnostic reducers/writer components do not yet constitute a complete
temporal training loop, and native controller event capture awaits common
evaluation integration. The [runbook coverage table](runbook.md#5-read-training-metrics-with-local-tensorboard)
separates wired streams, available components, and inapplicable diagnostics.
The 130-check count above belongs to the first CPU milestone; instrumentation
changes require their own recorded validation.

## Sources and permitted deviations

The implementation authorities are fixed, not moving branches:

- [Jaxolotl `4f03c8fa533512fd5ab1b5885333532f5a03656e`](https://github.com/jaxolotl-rl/jaxolotl/tree/4f03c8fa533512fd5ab1b5885333532f5a03656e).
- [JaxGCRL `741db42542f07589f464b2633f18fd169c113589`](https://github.com/MichalBortkiewicz/JaxGCRL/tree/741db42542f07589f464b2633f18fd169c113589).

Preserve upstream history, the root [MIT notice](../../LICENSE), existing
[third-party notices](../../THIRD_PARTY_NOTICES.md), and
[Apache-2.0 text](../../LICENSES/Apache-2.0.txt). JaxGCRL-derived CRL modules retain
FLAIR attribution, the source pin, and modification descriptions. Existing
third-party components keep their own licenses; the root license does not
relicense the optional SemML submodule. Native reference configurations remain
under `conf/experiment/letter_world/`; demonstration overrides are named files
under `conf/contract_control/`.

Use **SOURCE-REPORTED** for paper claims, **CODE-INSPECTED** for observed source
behavior, **DERIVED-UNDER-ASSUMPTIONS** for mathematical implications, **PROPOSED**
for unvalidated adaptations, **LOCALLY-VERIFIED** only with an executable record,
and **UNKNOWN** where evidence is absent. Approval authorizes implementation and
bounded checks; it does not validate a scientific claim.

| Source or owner | Inherited behavior | Explicit adaptation and consequence | Deciding check |
| --- | --- | --- | --- |
| `environments/letter_world/letter_world.py` | Native resets, toroidal movement, grid observation, propositions, zero task reward | Frozen scenario banks; no dynamics or proposition change | Known-map event, movement, and observation fixtures; bank identity checks |
| `rl/ppo.py` and `alg/contract_ppo/{model,wrapper}.py` | Native clipped PPO and GAE | Exact full-contract monitor, time input, acceptance-only reward, gamma=1, no initial time staggering; changes the task/objective explicitly | Terminal versus collection-cut masks, transition-75 reward, auto-reset terminal frame |
| `experiments/contract_control/training.py` | Native PPO rollout/update functions | Host admits an exact number of rollout updates; avoids native callback rounding beyond a nominal cap | Config cap validation, saved counters, outer watchdog |
| `alg/deep_ltl/wrappers/ldba_wrapper.py` | Native automaton and epsilon machinery | Sink membership uses the selected next state, fixing one-transition-late termination; old/next states and old/new sink evidence are logged | Physical and epsilon sink-entry tests, including transition 75 |
| `alg/deep_ltl/wrappers/{ldba,sequence}_wrapper.py` | Epsilon preserves physical state/time | `physical_transition_executed` identifies discarded physical-branch info; common traces must omit that info on epsilon | State/time/event preservation and trace-adapter tests |
| `alg/gcrl_ltl/eval/agent.py` | Native planner, values, epsilon handling and mask-on default | Optional mask-off plus `get_action_with_diagnostics`; only physical-logit modification changes | Frozen values/sequence, threshold cases, pre/post distributions and epsilon invariance |
| `alg/gcrl_ltl/training/train_gcvf.py` | Successful-episode labels from the final primitive critic; native collection blocks | Explicit per-seed physical cap; whole-block admission; insufficient-data error instead of an unbounded loop | No-success/partial-success caps and sample-versus-transition accounting |
| JaxGCRL `agents/crl/{crl,losses,networks}.py`; local `alg/categorical_crl/` | Selected forward-InfoNCE, negative-norm energy, regularizer, future-goal actor updates | Equinox, categorical actions, monitor goals, complete-episode host replay and terminal frames; this is a derived method | Source-expression numerical checks, exact actor gradients, replay boundary/reload checks |

Paths in this table are relative to `src/jaxolotl/` unless stated otherwise.
The [StructLTL v2 paper, §4](https://arxiv.org/html/2602.14344v2#S4) supports the
later Boolean hierarchy and temporal attention architecture. Its main experiments
use ZoneEnv-NM and Warehouse; this project uses Jaxolotl's LetterWorld reference,
not a direct reproduction of those experiments. GCRL-LTL's conceptual background is
its [NeurIPS 2023 paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/7b35a69f434b5eb07ed1b1ef16ace52c-Paper-Conference.pdf);
the pinned Jaxolotl implementation governs the native code path.

## Contracts and the common physical protocol

The selected published subset is preserved in
[`contracts.py`](../../src/jaxolotl/experiments/contract_control/contracts.py) and
the native [finite formula list](../../conf/formulas/letter_world/finite.yaml).

| ID | Exact formula | Monitor states |
| --- | --- | --- |
| phi1 | `F (a & (!b U c)) & F d` | 6; no irreversible rejection state |
| phi2 | `(F d) & (!f U (d & F b))` | 4 |
| phi4 | `!a U (b & (!c U (d & (!e U f))))` | 9 |

Strong until permits its right endpoint immediately and forbids its left-hand
violation only before that endpoint. Alternative witnesses remain live. Thus
phi1 accepts `a,b,a,c,d` but not `a,b,c,d`; phi2 accepts `b,d,b` and `d,f,b`, but
rejects `f,d,b`; phi4 accepts `b,c,b,d,f` when conflicting events are absent.
A failed candidate witness or selected plan is not automatically full-contract
rejection.

Every system uses the native 7×7 toroidal map, twelve letters with two placements
each, and four actions in order: right, down, left, up. The actor's physical
observation is the native agent-centered integer grid, shape `[7,7,13]`. Layout
and absolute position in traces are inspection data, not additional policy inputs.

Record and process the initial label `L(s0)`, then one post-action label for every
executed physical transition. Frozen native starts are empty; inserting that
empty event is neutral for these contracts. Starts on letters require a named
intervention and consistent initialization. The horizon is **75 executed physical
transitions**. Process transition 75's label before assigning the deadline.
Pending at the deadline means unsuccessful within this horizon, not logically
irreparable on every infinite continuation.

Default evaluation samples the policy; greedy inference is a named variant.
Epsilon is an internal symbolic decision, not a fifth physical action, wait, or
new proposition event. Native integration must separately count controller
decisions, enforce at most 16 consecutive epsilon operations and 1,024 total
controller decisions, and report a computation limit separately from a physical
deadline. Discarded simulator branches count
as computation, not physical experience. Native controller stopping is retained,
apart from the disclosed sink correction; the independent verifier never repairs
a plan or continues an aborted episode.

[`monitor.py`](../../src/jaxolotl/experiments/contract_control/monitor.py) builds
int32 transition tables `[Q,13]`, where `Q` is 6, 4, or 9 and columns are singleton
a through l followed by the empty event. State IDs, names, formula, alphabet,
initial/terminal states, event convention, and table are serialized and hashed.
Reload requires an exact supported encoding, even if an altered record has a
new internally consistent hash. Replay and checkpoints must retain that identity.

[`verify.py:verify`](../../src/jaxolotl/experiments/contract_control/verify.py)
independently searches witness intervals in the physical event history; it does
not import the online monitor or read rewards, native sink flags, or controller
plans. [`trace.py:extract_propositions`](../../src/jaxolotl/experiments/contract_control/trace.py)
checks events against the physical map. Report semantic status, earliest accepting
prefix, witness/clause diagnostics, execution stop reason, and native metrics
separately. Later native failure cannot undo acceptance of these co-safe tasks.

## Two panels, one set of trained bundles

**Panel A** compares four complete systems on the same physical scenarios and
contracts. Native GCRL-LTL and StructLTL keep their task representations,
curricula, value machinery, and controllers. This measures algorithm packages,
not identical neural inputs or training objectives.

**Panel B** compares PPO and CRL specialists. For each contract they share native
physical inputs, deterministic complete-contract monitor, normalized remaining
time, four actions without a physical action filter, reset bank, and collection
task. Both stop at first genuine acceptance, first irreversible full-contract
rejection, or the processed deadline. Objectives, replay, hindsight supervision,
entropy and critic architecture remain intentional differences. Both panels must
use the same final checkpoints; no panel-specific retraining is permitted.

Let `x=(o,one_hot(q),(75−t)/75)`: physical observation `o`, full-contract monitor
`q`, and executed physical count `t`. Batch shapes are `[B,7,7,13]`, `[B,Q]`, and
`[B,1]` respectively.

| Information consumed | PPO specialist | Native GCRL-LTL | Categorical CRL specialist | Native later StructLTL |
| --- | --- | --- | --- | --- |
| Policy inputs | `x`; contract fixed by checkpoint | Grid and current proposition ID | `x` and Q-wide commanded goal; acceptance at collection/deployment | Grid, selected remaining Boolean reach/avoid sequence, epsilon-validity context |
| Critic/auxiliary inputs | Same `x`, scalar return value | Primitive critic: grid/current proposition. Separate GCVF: grid/source/target proposition | State-action encoder: flattened grid, q, time, valid one-hot action. Goal encoder: monitor goal only | Grid and selected sequence; epsilon-validity context is not consumed by critic |
| Controller inputs | None beyond categorical policy sampling | Disclosed automaton state, candidate sequences, observed propositions, primitive/GCVF predictions; learned physical mask | None beyond sampling; monitor never scripts an action | Disclosed automaton/candidate sequences, observations and sequence-value predictions |
| Training-only labels | Acceptance reward, terminal flags, GAE/return targets | Primitive rewards; successful-episode samples and frozen primitive-critic labels for GCVF | Actual same-episode future monitor states, pair IDs/masks; scalar environment reward unused by selected losses | Sampled-sequence completion/avoidance rewards and PPO targets |

No pathway receives hidden state, future physical outcomes, shortest paths,
demonstrations, or online simulator lookahead. A logical plan describes the
disclosed contract; it is not a prediction of future physical events.

The PPO and CRL actors use native 16/32/64-channel convolutions with 2×2 kernels
and three 64-wide ReLU layers. The 7×7 grid encoder produces 1,024 features. PPO
shares its physical encoder with a `[64,64]` tanh value head. CRL has separate
actor/critic parameters; its critic uses flattened observations and two 256-wide
Swish layers producing 64-dimensional state-action and goal representations.
Its extra goal input means matched widths do not imply identical parameter counts.
Record actual counts in every bundle. These are feedforward policies; native
StructLTL uses within-sequence ALiBi attention, not recurrent episode memory.

Native GCRL-LTL and StructLTL both use reference PPO gamma `.94` and nominal
20-million-step configurations, which are **not approved demonstration budgets**.
GCRL trains random proposition goals with reward +1 on reaching them. StructLTL
trains sequence curricula of depths 1→2→3, rewarding +1 for completion and −1 for
an avoid hit. Their native timeout bootstrap conventions remain intact. Neither
native neural pathway consumes remaining time. Adding specialist monitor/time
inputs would create an explicitly adapted variant.

## Specialist objectives and boundaries

[`ContractWrapper`](../../src/jaxolotl/alg/contract_ppo/wrapper.py) gives reward
one exactly once on full-contract acceptance and zero otherwise. With gamma=1
and the declared finite stopping convention,

\[
G=\sum_{t=0}^{T-1}r_t=\mathbf1\{\text{accepted by }75\},\qquad
\mathbb E[G]=\Pr(\text{accepted by }75).
\]

This identity concerns expected environment return, not PPO's ability to optimize
it. The named specialist retains GAE lambda `.95`, entropy coefficient `.05`,
clipping `.2`, and learning rate `3e−4`; see the resolved
[`PPOConfig`](../../src/jaxolotl/experiments/contract_control/config.py). Genuine
acceptance, rejection, and deadline terminate value targets. Ordinary rollout
cuts bootstrap. Native `PPO._calculate_gae` distinguishes termination from
truncation and uses the saved terminal observation; the specialist marks its
genuine deadline terminal as well. Auto-reset must not replace that terminal
frame with the next episode's reset. Initial time staggering is disabled.

The derived CRL method is named **JaxGCRL-derived categorical CRL with
contract-monitor goals**. It is a proposed temporal abstraction on a finite-horizon
monitor-augmented MDP, not native JaxGCRL temporal support or a zero-shot LTL
generalist. Separate models and replay namespaces belong to each contract.
Collection and deployment command the canonical accepting monitor goal.
Actor and critic updates use actual sampled future monitor goals, including
unchanged, intermediate, and rejecting states; no goals are filtered or
duplicates rebalanced. Before a successful trajectory exists, the acceptance
command may receive no direct actor training.

The selected source recipe uses forward InfoNCE and energy
`−sqrt(sum((state_action_repr−goal_repr)**2)+1e−6)`. The regularizer is `.1` times
mean squared row-logsumexp, retaining the source's separate `1e−6` logit shift.
Only this recipe is ported. Selected code uses future goals for actor training;
the original [CRL paper, Appendix F.3](https://arxiv.org/html/2206.07568v2) used random
actor goals and reported weaker future-only results in its experiments. Preserve
the selected code recipe and disclose that difference.

For four valid one-hot actions, the actor minimizes the exact expectation

\[
L_\pi=\mathbb E_{x,g}\sum_{a=1}^4\pi(a\mid x,g)
\left[\alpha\log\pi(a\mid x,g)-f(x,a,g)\right].
\]

`MonitorCritic.action_scores` evaluates each one-hot action separately; a
probability vector is never treated as a relaxed physical action. `actor_loss`
stops critic-score and temperature gradients, while gradients pass through all
actor probabilities. Critic loss updates only critic parameters. Temperature
updates only `log_alpha`, starting at zero (`alpha=1`), with target entropy
`log(2)` nats inside `[0,log(4)]`. Its loss is
`alpha * stop_gradient(H−target)`, so descent increases alpha when entropy is too
low. Separate optimizer ownership must be preserved by the Stage 2 learner.

## CRL estimand card: the actual full-episode sampler

[`FullEpisodeReplay`](../../src/jaxolotl/alg/categorical_crl/replay.py) stores
complete episodes with `T` real actions and `T+1` real frames, including the actual
terminal next-observation. The host FIFO capacity is 65,536 physical transitions,
prefill 2,048; whole episodes are evicted together. Sampling is with replacement,
uniform over retained real action records, not over episodes. Longer episodes
therefore contribute more anchors. The runner owns unfinished episode assembly
and must checkpoint it separately.

For anchor `t<T`, every real future frame `k∈{t+1,…,T}` is eligible, including the
terminal frame for the final action. Weight is `gamma^(k−t)`, gamma `.99`.
The source self-weight `epsilon=1e−5` remains on frame `t`, so self-pairs remain
possible. There are no action-bearing terminal frames, no reset/padding pairs,
no fabricated repeated absorbing frames, and no admitted anchors without a
future frame. Valid masks select contiguous prefixes. The same sampled goal is
used by actor and critic updates.

Let `h(x)=one_hot(q)` with genuine accepting states canonicalized. Conditional on
the retained replay population and its mixture of behavior policies, the positive
goal statistic for a given anchor is

\[
p_{\rm samp}(g\mid x_t,a_t)=\mathbb E_{\rm replay}\!\left[
\frac{\epsilon\mathbf1\{h(x_t)=g\}+
\sum_{k=t+1}^{T}\gamma^{k-t}\mathbf1\{h(x_k)=g\}}
{\epsilon+\sum_{j=t+1}^{T}\gamma^{j-t}}
\;\middle|\;x_t,a_t\right].
\]

Here `T≤75` is first acceptance, irreversible full-contract rejection, or the
deadline. The normalization is inside the expectation because episode length and
future labels vary. This statistic is a discounted, episode-normalized future
monitor occupancy, not contract-acceptance probability. A monitor goal may denote
many physical states. InfoNCE offsets and regularization further limit numerical
interpretation of learned energy scores.

For a two-action episode with monitor frames `q0,q1,accept`, anchor zero has
weights `0.00001,0.99,0.9801`, normalized by `1.97011`. An accepting terminal goal
therefore receives about half the positive mass despite certain acceptance in
this example. Under terminal-only acceptance, a branch accepting in one step
with probability `.5` has accepting-positive mass approximately `.5`, whereas a
branch guaranteed to accept only after 20 steps has mass approximately `.045`.
This possible proxy-ranking reversal is a consequence of the sampler assumptions,
not a prediction of learned LetterWorld behavior. Matching discounts does not
remove it.

Track valid and terminal pairs, self-pair frequency, changed/unchanged monitors,
goal frequencies and duplicate columns, acceptance critic positives and actor
updates separately, action-score sensitivity at the accepting command, entropy,
loss components, finite gradients, and update counts. If all B goal columns are
identical, the InfoNCE classification term is `log(B)` with zero discriminative
parameter gradient; the regularizer remains separate. Partial duplication does
not imply this result. Diagonal retrieval accuracy is not a learning-success gate.

## Native corrections and required diagnostics

The GCRL-LTL mask triggers only when an avoid-goal value exceeds both `.95` and
the current reach-goal value. It removes the modal physical action toward the
highest-valued avoid proposition. It is a learned heuristic, not a certified
shield. The required frozen-checkpoint ablation changes
`physical_mask_enabled` only. Log threshold, trigger, applied status, affected
action and pre/post physical distributions. `proposed_action` stays null unless
an action was actually proposed; a distribution is not a sampled proposal.

The corrected LDBA wrapper stops on sink entry rather than checking the old
automaton state. Log `old_ldba_state`, `next_ldba_state`, `old_is_sink`, and
`is_sink` (the selected next state's flag). This is a behavioral correction.
Epsilon validity logging does not invent neutral values for unknown inner info:
the common runner must omit discarded fields when
`physical_transition_executed=False`.

GCVF defaults request 200,000 supervised samples, 100 fit epochs, and collection
blocks of `16×2048=32,768` physical transitions. Successful observations yield
labels for other propositions; supervised count is not physical count.
`collect_dataset_with_report` counts every admitted block, including unsuccessful
ones. `max_physical_transitions=None` permits reading a reference config but
refuses collection/training admission. Insufficient data raises
`GCVFCollectionIncompleteError` with its cost report, without fitting that
incomplete dataset. A final policy and its fitted GCVF form one bundle; attaching
a later auxiliary fit to an earlier policy does not create an earlier-budget
result. Native common-runner and complete-bundle integration remain Stage 2.

## Scenario banks, budgets and reporting

Generated banks under `data/contract_control/v1/` contain **4,096 training, 16
development, and 128 final physical scenarios**. Seeds 42/43/44 are generation
settings; canonical map/start hashes establish identities and cross-split
deduplication. Each physical bank is shared across the three contracts and all
systems. These counts are not separate independent training replicates.
[`scenarios.py`](../../src/jaxolotl/experiments/contract_control/scenarios.py)
samples native resets, removes only duplicate identities, and refuses overwrite.
No scenario is excluded after observing a method's outcome.

Use development scenarios for examples, debugging and checkpoint selection.
The current evaluation command admits development banks only. Before final
reporting, freeze selection rules, inference draws, and the full evaluation
protocol. Inspecting final traces after the frozen report is allowed; using them
to tune requires recording that feedback and reserving a fresh untouched bank.

The local milestone permits one executable CPU process, at most 30 minutes
including compilation, at most 8,192 executed physical transitions, and at most
four PPO rollout updates or 32 CRL learner iterations. Setup/download time is
recorded separately. The named tiny PPO config is narrower: two updates of
`4×16` transitions, 128 total. Source inspection and passing tests are not
evidence of learned behavior.

The approved user-operated GPU calibration packet has a 90-minute aggregate
executable ceiling; stage limits are ceilings, not promised runtimes:

| Stage | Time cap | Interaction/update cap and output |
| --- | --- | --- |
| Hardware/dependency inventory | 5 minutes | Device/driver/CUDA/JAX report; no learning claim |
| First phi2 PPO calibration | 15 minutes compile + 20 minutes training | 1,048,576 physical transitions; 512 rollouts of 16×128; save every 16 updates |
| First development replay | 5 minutes | Complete bundle reload, independently scored trace and replay |
| GCRL-LTL path calibration | 10 minutes compile + 5 minutes execution | At most 65,536 physical transitions: 32,768 primitive + 32,768 auxiliary; at most one GCVF fit epoch |
| Categorical CRL path calibration | 10 minutes compile + 5 minutes execution | At most 65,536 physical transitions; sampler/gradient/cost reports |
| StructLTL path calibration | 10 minutes compile + 5 minutes execution | At most 65,536 physical transitions; sequence/controller/cost reports |

The remaining three path commands become executable only after Stage 2
integration and correctness checks. Remote execution is manual; no remote agent,
logging service, paid-resource launch, push, or automatic synchronization is
authorized by this specification. The 10–20-minute training target excludes
separately recorded compilation and remains a hypothesis to measure.

The full demonstration matrix budget is not yet approved. After calibration,
propose a measured equal aggregate physical allowance per track family, dividing
specialist allowance across its three contracts and including native prerequisite
and auxiliary collection. One replicate comprises three PPO specialists, one
GCRL-LTL policy plus GCVF, three CRL specialists, and one StructLTL bundle: eight
final policies plus auxiliaries, not eight total jobs. Native systems receive
broader curricula; the common generalization claim is new physical scenarios for
three known contracts.

Maintain two cost ledgers: every evaluated bundle's complete training lineage,
and total development/tuning cost including failed or discarded work. Count
physical transitions, internal decisions, optimizer updates, replay reuse,
compilation, training and evaluation time, hardware and available memory measures.
Preserve the run's code commit separately from later feedback commits; dirty
working trees require a source snapshot hash. Large checkpoints/replay stay
outside ordinary Git and move through explicit transfers with integrity checks.

Report three statuses independently: **implementation/adapter validated**,
**authorized training and complete-contract evaluation finished**, and
**behavioral learning criterion met**. The final MVP requires all four trained
systems to execute and evaluate every selected contract. Poor learning can be a
valid result; invalid semantics, gradients, reset boundaries, or undisclosed
algorithm changes cannot. One training replicate supports demonstration-mode
results only; episode-level uncertainty does not measure training reproducibility.
