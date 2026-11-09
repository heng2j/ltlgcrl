# A successful rollout is not yet evidence of learning

The [early trace](assets/reference_phi2_early_trace.json)
and [later trace](assets/reference_phi2_trace.json)
both satisfy `phi2` on development scenario 0: they encounter `d` at physical
transition 33 and `b` at 34. Their 34 actions and physical positions are identical.
The checkpoints contain 64 and 128 training transitions respectively. The
[training log](assets/reference_phi2_updates.jsonl) records
zero acceptances and seven rejections across two updates. These observations
establish a working checkpoint-to-replay example, not improved acceptance probability.

From the repository root, inspect the saved result without running another policy:

```bash
PIXI_NO_CONFIG=1 PIXI_CACHE_DIR="$PWD/.cache/pixi" JAX_PLATFORMS=cpu pixi run --locked -e default python scripts/contract_control/main.py replay \
  docs/contract_control/assets/reference_phi2_trace.json
```

Add `--render` for native LetterWorld frame stepping. The text view works without
a display. Both views read saved states; they do not consume new physical experience.

## Follow the action, event, and contract

The contract is `(F d) & (!f U (d & F b))`. A valid `d` witness must occur before
any earlier `f`; a `b` must occur at or after that `d`. Earlier `b` events are
allowed, and `f` after the chosen `d` no longer invalidates it. Strong until
excludes its right endpoint from the avoidance interval.

In these traces, no `f` occurs before transition 33. The monitor stays in
`wait_d_avoid_f`, enters `wait_b` after `d`, and accepts after `b`.
Before action 34, the policy therefore receives monitor state 1 and remaining
time `42/75`. It samples **down**, reaches `b`, receives reward 1, and stops.
The final frame retains accepting state 2 and remaining time `41/75`; it is not
replaced by a reset frame.

[`ContractWrapper.step`](../../src/jaxolotl/alg/contract_ppo/wrapper.py) produces
the reward and progress. Separately,
[`verify`](../../src/jaxolotl/experiments/contract_control/verify.py) searches the
recorded event intervals and returns witnesses `{d: 33, b: 34}`. It reads neither
the reward nor the monitor's acceptance flag. The agreement is useful precisely
because these implementations answer the question differently.

Changing only the checkpoint changes predictions even though the sampled actions
remain identical:

| Recorded prediction | After 64 training transitions | After 128 |
| --- | ---: | ---: |
| Initial probability of up | 0.250358 | 0.254531 |
| Initial value estimate | −0.074445 | −0.042971 |
| Final probability of down | 0.240950 | 0.240824 |

The scenario, contract, inference convention, and evaluation seed 0 are held fixed.
The final down action is not the most probable action in either checkpoint.
[`rollout_policy`](../../src/jaxolotl/experiments/contract_control/rollout.py)
samples the categorical distribution; it does not select its largest entry.
Small probability changes can leave every sampled action unchanged under the
same random keys. These observations reveal predictions and behavior, not the
policy's internal reasoning.

## Why the policy receives progress and time

The physical grid alone cannot distinguish “have already visited a valid `d`”
from “still need `d`.” The monitor compresses the relevant event history into
`q_t`. For this contract its four states are waiting for `d`, waiting for `b`,
accepted, and irreversibly rejected.

The specialist input is

\[
x_t=(o_t,\operatorname{onehot}(q_t),(75-t)/75).
\]

Here `t` counts executed physical transitions, and `o_t` is the native
agent-centered `[7,7,13]` grid: twelve letter channels and one agent channel.
Global translations are irrelevant to native toroidal movement. Assuming this
physical observation is sufficient for its dynamics, the exact monitor retains
the history needed for future contract satisfaction. Time completes the
finite-horizon state: the same physical situation can have different value with
one transition remaining versus forty.

[`ContractModel._compute_common_features`](../../src/jaxolotl/alg/contract_ppo/model.py)
concatenates the convolutional grid encoding, monitor vector, and time.
[`build_monitor`](../../src/jaxolotl/experiments/contract_control/monitor.py)
constructs the transition table in Python. Inside JAX execution, monitor/event
IDs are array values indexing that table; episode progress is not JAX-static.
The table tracks semantics and never chooses movement actions.

## What PPO's target means

Let `T≤75` be the stopping transition and let `A` mean acceptance by the deadline.
With reward 1 exactly once on acceptance, zero otherwise, and discount `gamma=1`,

\[
G=\sum_{t=0}^{T-1}r_{t+1}=\mathbf1_A,
\qquad \mathbb E_\pi[G]=\Pr_\pi(A).
\]

This identifies the environment-return objective. It does not guarantee PPO
optimization, remove entropy regularization, or calibrate the learned value head.
The negative recorded values are possible because that head is an unconstrained
approximation, even though the true expected return lies in `[0,1]`.

The CPU configuration collects 16 transitions per environment before each update.
That collection boundary is not the task's 75-transition deadline. In
[`PPO._calculate_gae`](../../src/jaxolotl/rl/ppo.py), the temporal-difference residual is

\[
\delta_t=r_{t+1}+\gamma(1-d_t)V(x_{t+1})-V(x_t),
\]

where `d_t` marks genuine termination. Acceptance, irreversible rejection, and
the actual deadline suppress bootstrap. A collection cut leaves the episode
alive and bootstraps from its last observation. GAE combines these residuals
with `lambda=.95`, stopping propagation across episode boundaries. Auto-reset
must preserve terminal observations so another episode's state cannot supply
the preceding episode's target.

Zero observed training acceptances does not imply zero parameter changes:
bootstrapped advantages, value fitting, and entropy terms can still update the
model. Nor does it prove that nothing was learned from failures. This tiny run
simply cannot establish why the evaluation succeeded or whether success became
more likely.

## How the proposed contrastive target differs

Categorical CRL components exist, but their complete temporal collection/training/
evaluation path has not yet been integrated and trained. The following explains
the implemented component mathematics, not a CRL behavioral result.

[`FullEpisodeReplay`](../../src/jaxolotl/alg/categorical_crl/replay.py) retains
`T` real actions and `T+1` real frames. An action anchor `t<T` samples a goal from
its complete remaining episode: future frame `k` has weight `.99^(k−t)`, and
the anchor itself retains source self-weight `ε=10⁻⁵`. Terminal frames are goals,
never extra action anchors; resets and padding cannot cross the boundary.

With achieved goal `h(x)=onehot(q)`, the sampler's positive-goal statistic is

\[
p_{\rm samp}(g\mid x_t,a_t)=\mathbb E_{\rm replay}\!\left[
\frac{\epsilon\mathbf1_{h(x_t)=g}+\sum_{k=t+1}^{T}.99^{k-t}\mathbf1_{h(x_k)=g}}
{\epsilon+\sum_{k=t+1}^{T}.99^{k-t}}
\;\middle|\;x_t,a_t\right].
\]

The expectation depends on retained episodes and their behavior policies.
Applied hypothetically to this saved trajectory's anchor 32, the two future
monitor goals receive weights `.99` for waiting-for-`b` and `.9801` for acceptance.
Acceptance therefore receives about `.4975` of the normalized positive mass,
although this trajectory certainly accepts. The final action's acceptance weight
is almost one. This window-dependent statistic is not acceptance probability.

[`forward_infonce`](../../src/jaxolotl/alg/categorical_crl/losses.py) contrasts each
anchor's paired goal against `B` batch goal columns:

\[
L_{\rm NCE}=-\frac1B\sum_i\log\frac{e^{f(x_i,a_i,g_i)}}{\sum_j e^{f(x_i,a_i,g_j)}}.
\]

The selected energy is smoothed negative Euclidean distance; a separate `.1`
squared-logsumexp regularizer also trains the critic. If all goal columns are
identical, each row's scores coincide: classification equals `log B`, with no
discriminative parameter gradient through the shared encoders. The regularizer
can still act. Partial duplication alone does not imply zero gradient.

The categorical actor evaluates the critic on all four one-hot actions and minimizes

\[
L_\pi=\mathbb E_{x,g}\sum_a\pi(a\mid x,g)
[\alpha\log\pi(a\mid x,g)-f(x,a,g)].
\]

Critic scores and temperature are held fixed during this update; gradients flow
through every actor probability. There is no differentiation through a sampled
action or treatment of the probability vector as a physical action. Entropy
`H` lies in `[0,log 4]`; the proposed target is `log 2`. The implemented temperature
loss is `alpha * stop_gradient(H−log 2)`, so descent increases alpha when entropy
is too low. Energy scores remain uncalibrated, and acceptance-command actor
updates may be absent before accepting trajectories enter replay.

A next declared intervention could hold one checkpoint and scenario fixed while
varying only the sampling seed. A learning comparison instead needs checkpoints
evaluated across a predeclared development bank and sampling seeds. Neither
intervention has been run here. Keep final scenarios untouched while this lesson
guides further debugging or design changes.
