# Joint Gaussian noise on the three E8 environments

This experiment addresses the original HDEIRL question independently of the
Kuramoto feedback controller. `latent_factor` receives the existing E8 actor
latent `z` and learns one signed loading per action. It has no access to action
labels, a graph, phases, uncontrolled nodes, dynamics, simulator internals,
future observations or evaluation rewards. E8 itself receives its ordinary
observations and actuator mapping in both arms. The same algorithm and numerical
hyperparameters fit a separate policy in each task.

## Distribution and learning rule

For action dimension $D$, let $u=0.8\tanh(W\,\mathrm{stopgrad}(z)+b)$ and
$R=\mathrm{diag}(1-u_i^2)+uu^\top$. Thus $R_{ii}=1$, $R_{ij}=u_i u_j$
for distinct indices, and $\lambda_{\min}(R)\ge0.36$. At fixed actor outputs,
all univariate Gaussian and squashed action distributions are preserved. The
module can express positive or negative pairwise correlations consistent with
one factor. At $u=0$ it recovers independent noise. We initialize $W=0$ and
$u_i=0.35$ for every actuator. This gives an identical starting correlation of
0.1225 in each task, enables a nonzero learning signal, and consumes no extra
random initializations. The trainable parameter count is $D(\dim(z)+1)$.

One equivalent construction is $\eta_i=\sqrt{1-u_i^2}\,\epsilon_i+u_i\xi$,
where all innovations are independent standard Gaussians. The implementation
uses exactly $D$ draws to match the native stochastic inputs. Set
$d_i=1-u_i^2$, $w_i=u_i/\sqrt{d_i}$, then

$$\eta=\mathrm{diag}(\sqrt d)\left[\epsilon+
 w\frac{w^\top\epsilon}{1+\sqrt{1+\|w\|^2}}\right],\qquad
\log |\det T|=\tfrac12\left(\sum_i\log d_i+\log(1+\|w\|^2)\right).$$

Sample the original squashed/affine action using $\mu+\sigma\odot\eta$.
The reference squashing and scale Jacobians and the exact factor correction
enter the E8 entropy. The factor is fitted through the original scaled-Q and
joint entropy objective. Collection, TD target and actor update use the same
learned policy. The original mean and scale heads train as usual, with identical
architecture and initialization in the two arms. The covariance transform uses
linear time and storage in $D$ given the loadings, in addition to one latent
linear projection. `rms_offdiagonal` is measured on spaced observations from
the last three collected episodes.

## When can correlation help?

For one fixed state, let $F(x)=Q(s,a(x))$ include the original mean, scales,
squash and action bounds. Along $R_t=I+t(R-I)$, differentiating the Gaussian
expectation in its off-diagonal covariances gives, for sufficiently regular $F$,

$$\mathbb E_R F-\mathbb E_I F=\sum_{i<j}R_{ij}
\int_0^1\mathbb E_{R_t}[\partial_{ij}F]dt.$$

This is an application of Price's theorem. Interactions can have different signs
across states and tasks. An additive $F$ has zero difference. At matched
marginals the exact change in joint action entropy is $\tfrac12\log\det R\le0$,
since expectations of all univariate squash Jacobians agree. A correlation
therefore needs sufficient action interaction to improve a fixed-state
entropy-regularized objective. Trajectory exploration and improving a trained
policy still require independent experiments.
[General statement of Price's theorem](https://link.springer.com/article/10.1007/s10959-020-01017-w)

## Paired screening protocol

`joint_noise.json` fixes the three upstream E8 tasks, six training seeds, six
shared held-out resets per task, native 5,000-step warmup, 6,300 real transitions
and 1,301 learner updates per training run. The two arms use eager FP32 and batch
32. The short learning window defines a screen. The frozen topology, reward and
reset law are those shipped by NetCC-RL. Each training seed's two arms share one idle physical card and alternate
launch order across seeds. Three seed pairs can run in parallel in each task. Each job has a
600-second timeout. A failed queue stops new dispatch for its environment.

The **primary** evaluation uses the learned marginal heads and independent
innovations for both arms, including at initialization. This controls for changing
test-time randomness. Correlation is active during collection and learner updates.
The **secondary** final evaluation deploys the learned joint distribution. Each
paired run must match its native initial evaluation and every complete random
warmup episode. Compare the final return and the latest complete evaluation at
the shorter wall-clock deadline for that seed. The timed path includes specified
evaluations and preceding checkpoints. Final secondary deployment and diagnostics
are outside the timed window. We retain per-seed outcomes, throughput, peak
allocated CUDA memory, host RSS and cutoff steps.

Each environment needs positive lower paired 95% bounds at equal transitions
**and** equal time, plus a median paired slowdown at most 10%. The cross-task
gate requires every environment to pass. Higher-is-better returns stay in their
native units. A miss provides no basis for promoting this candidate to E0.

The local study used devices 1 and 2 for Kuramoto and SIS, and devices 0 and 3
for Swing. Each selected seed pair shares its physical device. A rerouted Swing
control retains both original and replacement run directories; the assignment
ledger records the reason and timing.

## Frozen-policy strength selection

The follow-up uses the original final checkpoints, their last eight training
episodes, and the same strength grid in every task. Choose a scalar
$\lambda\in\{0,0.25,0.5,1\}$ for each trained factor from the original actor
objective with $R_\lambda=I+\lambda(R-I)$. On each of four fixed states per
episode, draw 32 antithetic pairs and share the Gaussian innovations across
strengths. Average the decoded online critic ensemble. The expected change in
the joint entropy term is analytic. In the upstream actor's units the estimated
gain is

$$G(\lambda)=\mathbb E[(Q(s,a_\lambda)-Q(s,a_0))/S]
                  +\frac{\alpha}{2D}\mathbb E[\log\det R_\lambda],$$

where $S$ is the checkpoint's running Q scale. Keep a positive strength only
when its average gain is positive on both chronological halves. Among eligible
strengths choose the largest overall estimated gain, breaking ties toward a
smaller strength. Otherwise deploy $\lambda=0$. All weights stay fixed. The
critic needs only recorded training states to select the coefficient and is
unused during deployment. The retrospective gate can change executed actions
but cannot alter which transitions were used to train these checkpoints.

On 12 previously unused simulator resets per task, execute the independent
baseline, the factor-trained policy at zero, full and selected strength. Every
arm shares the same reset and action-noise seeds on the same CPU. Report paired
differences in original return units. Resample training seeds and evaluation
resets as two crossed factors to obtain percentile intervals. Reused selections
of zero or one reuse the corresponding rollout exactly. The short training
screen and this fresh-reset validation answer different questions.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hdeirl.factor_gate --out runs/three-environment-factor-gate-v1
```

The frozen diagnostic verifies the source protocol, worker revision and
checkpoint identity before evaluation. Each completed seed and environment can
be recovered from its ledger after interruption. See [the strength protocol](factor_gate.json).

## A direction estimated from the native critic

This independent follow-up uses only the original **independently trained** E8
policy. It tests a limitation of the uniformly positive factor initialization
with an explicit value-guided alternative. Let $F_s(e)=Q(s,a(e))/S$ include
squashing, the native actor scales and the checkpoint Q scale. Estimate

$$B=\operatorname{offdiag}\,\mathbb E_{s,e}[\nabla_e^2 F_s(e)]$$

on 16 recorded states from four complete post-warmup episodes, with an
antithetic pair per state. Average all decoded online critics. For a factor
direction $u$ and $R_\lambda=I+\lambda(uu^\top-\mathrm{diag}(u^2))$, the
fixed-state objective derivative at independence is $u^\top B u/2$.
The entropy derivative is zero there. Take a leading eigenvector of the
estimated $B$, rescale its largest absolute entry to 0.7, and use zero if
there is no positive eigenvalue. This maximizes the *estimated* Rayleigh
quotient on the fit states before rescaling. It can assign opposite signs
without actuator metadata. Each environment uses exactly the same rule.

Use four different, later replay episodes to choose strength with the same
two-half objective check. The grid is 0, .01, .1, .5, 1. The primary outcome
compares the selected strength with the native diagonal on 12 new paired resets
starting at 631000. Full-strength is a diagnostic. The stored mean actor, scales
and training transitions stay fixed. A derived critic direction predicts a
local value change, while these fresh simulator returns measure deployment.
For this follow-up a common benefit requires all three selected-strength
crossed 95% lower bounds to exceed zero. The source learner and both CPU
diagnostics may run concurrently on different completed checkpoints.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hdeirl.interaction_direction
```

[Interaction-direction protocol](interaction_direction.json)

## Reproduce or verify on another host

After installing the pinned NetCC-RL checkout and dependencies as described in
[the experiment manual](README.md), run training in its frozen source checkout.
The commands below start in HDEIRL main and assume the prepared Python environment
is active. Select idle physical cards from the authorized set at launch.

```bash
project_root=$(pwd -P)
worker_dir="$project_root/.cache/joint-training-source"
git worktree add --detach "$worker_dir" 942fba88127aea79fcbafb996a99b1e33ee075c4
mkdir -p "$worker_dir/.cache" "$project_root/runs"
ln -s "$project_root/.cache/NetCC-RL" "$worker_dir/.cache/NetCC-RL"
ln -s "$project_root/runs" "$worker_dir/runs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$worker_dir" && python -m hdeirl.joint_screen --out "$project_root/runs/three-environment-joint-noise-v1" --gpus 1 2)
python -m hdeirl.factor_gate
python -m hdeirl.interaction_direction
python -m hdeirl.joint_report
```

For an existing interrupted training queue, run
`python -m hdeirl.recover_joint --worker-root "$worker_dir"` from main with the
same Python environment. It can recover an idle-device admission refusal or a
checkpointed timeout within the original launch limit. It checks physical
availability before a retry, records discarded wall time, and leaves other
failures visible. A completed training queue and both frozen-policy studies can
be reanalyzed without training. The generated local report includes filenames
and hashes in `runs/three-environment-joint-noise-v1/HANDOFF.json`. Historical
per-attempt errors remain available in the preserved operational ledgers.
