# Reproducing the HDEIRL screens

The [three-environment protocol](joint_noise.md) specifies the task-independent noise module, paired training comparison and fresh-reset evaluation. The older Kuramoto-only experiments are described below.

Use Python 3.10 and the direct dependency versions in the pinned NetCC-RL
`constraints.txt`. The measured local environment uses PyTorch 2.4.0 with CUDA
12.1. On this host the prepared interpreter is available in the sibling
`.venv-exp000-gpu/bin/python` environment. Set up a checkout from the HDEIRL root.

```bash
git clone https://github.com/jodyyyyy/NetCC-RL.git .cache/NetCC-RL
git -C .cache/NetCC-RL checkout --detach 97e1392baf658f6493ceb062458a64399b417708
# In an isolated environment with an appropriate PyTorch 2.4.0 installation
python -m pip install -c .cache/NetCC-RL/constraints.txt './.cache/NetCC-RL[test]'
CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python -m pytest -q
python -m hdeirl.baseline --gpu 0 --seed 0
```

The upstream smoke command trains for 152 transitions and independently reloads
its final weights. The HDEIRL screen uses the serial E8 collector, eager FP32,
H=3, UTD=1, 150 warmup transitions and minibatches of 32. The formal E8 profile
uses 5,000 warmup transitions, minibatches of 512 and compiled CUDA execution.
The shorter profile tests the exploration mechanism at a different budget.

## Rebuild the feedback experiments from a clean clone

Use the pinned environment and dependencies above. These commands are in
dependency order. The first creates the reference screen consumed by the audit.
The recorded same-host GPU confirmation uses physical cards 0, 1 and 2. A fresh
queue may select other idle cards from the authorized range. Use the original
device list and source revision for a partially completed queue. The phase
experiments use one CPU thread and can start once their input evidence exists.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m hdeirl.queue --protocol experiments/screen.json --out runs/kuramoto-e8-screen-v1 --gpus 0 1 2
python -m hdeirl.feedback_loop --out runs/policy-feedback-v2 --gpus 0 1 2
python -m hdeirl.phase_reference --out runs/phase-reference-v1
python -m hdeirl.phase_transfer --out runs/phase-transfer-v1
python -m hdeirl.phase_gain_check --out runs/phase-gain-check-v1
```

The second command resumes the active stage from its saved evidence. The third
reads its pilot evidence, and the fourth consumes the third run's promotion
decision. The last command evaluates a two-by-two ablation of the frozen
policies. Timing and matched-clock checkpoints can vary between hardware runs.
See [whole-policy confirmation](feedback.md) and [reference selection and transfer](phase_reference.md).

## Prespecified pilot

`screen.json` freezes six training seeds (0–5), four arms, 600 transitions and
451 learner updates per run. All arms see the same three stochastic evaluation
seeds (202600–202602) at steps 0, 150, 300, 450 and 600. Each return sums the
original synchronization reward and control cost over a full episode. The
training seed is the statistical unit. Evaluation episodes share one trained
model, so they are averaged within seed.

- **Equal transitions.** Compare final mean evaluation return at step 600
  against independent noise, pairing by training seed.
- **Equal wall time.** Within each seed take the smallest final evaluation
  completion time across all four arms. For each arm use its most recent fully
  completed evaluation by that deadline. Report the actual steps selected.
  The active clock includes collection, updates, evaluations and preceding
  checkpoint writes. Process startup and the final checkpoint follow separate
  accounting in the launch and run summaries. A coarse evaluation grid can
  select adjacent checkpoints for runs with nearly equal throughput.
- **Uncertainty.** Retain all six paired differences, sample SD and a
  two-sided 95% paired Student-t interval (5 degrees of freedom). Enumerate the
  64 sign assignments as a sensitivity check, conditional on exchangeable signs.
  Use the pilot to decide whether to spend more compute.
- **Promotion.** A separated arm must have positive lower interval bounds on
  both return comparisons, gains in at least five of six seeds on both axes,
  finite diagnostics and median paired end-to-end slowdown at most 10%. Otherwise
  stop before multi-hour runs or E0 transfer. A failed gate applies to this
  screen's precision, simulator and budget.
- **Cost.** Record real transitions/s, learner updates/s, peak CUDA allocation,
  peak host RSS, sampled action saturation, order-parameter range and threshold
  crossings. Phase and pair sampling are linear in actuator count. Q-guided
  transport additionally needs 20 field evaluations per policy action and 20
  critic input gradients on a minibatch every eighth learner update. Use the
  observed wall clock to quantify those differences.

## Run, interrupt and resume

```bash
python -m hdeirl.screen --seed 0 --method phase --gpu 0 --out runs/example
python -m hdeirl.queue --out runs/screen-01 --gpus 0 1 2 3
python -m hdeirl.score runs/screen-01
python -m hdeirl.diagnose runs/screen-01 --seed 0 --gpu 0
```

GPU numbers refer to physical `nvidia-smi` indices. Each worker checks
utilization and compute processes, locks its assigned slot, and exposes only
that GPU's UUID. Omitting GPU arguments selects CPU. Every queue dispatches
one seed block at a time, rotates methods across cards and waits for all
started processes in a block. Failed blocks stop further dispatch. The default
pilot contains 24 runs with a 480-second per-launch ceiling. Inspect any failed
launch log before using the same queue command with `--resume`. A queue allows
at most two explicit launches per job and retains all attempt logs.

To keep a queue alive across chat or terminal disconnects, use a detached
`tmux` session on hosts with tmux, for example after activating the environment.

```bash
tmux new-session -d -s hdeirl-screen 'python -m hdeirl.queue --out runs/screen-02 --gpus 0 1 2 3'
```

For an exact continuation check, run two identical configurations in distinct
directories, first continuously, then with `--stop-after 300` followed by
`--resume` against the second directory. Compare both `last.pt` files with
`python -m hdeirl.verify runs/whole runs/split`. The screen checkpoints at
episode boundaries and stores the full retained episode history for these short
budgets, both Adam states keyed by parameter name, model and target critics,
running Q scale, transport state, simulator and policy RNGs, and training
counters. Recovery rebuilds replay and resets the next episode using the saved
simulator streams. Resume uses the original source revision and runtime. Only
load locally generated, trusted checkpoints.

The queue directory contains its frozen protocol, state, per-launch commands
and logs, and separate directories for each seed/arm. Each run owns its
manifest, hardware, code revision, configuration hashes, metrics and checkpoint.
Raw artifacts and numerical scoreboards live under the ignored `runs/` tree.

The diagnostic command reads the four final checkpoints for one seed and probes
the same five warmup observations for all arms. It computes the analytic
pre-squash noise spectrum for the Gaussian arms and empirical within-state
action correlations for all arms. It times serial policy calls and full learner
updates in memory on one device. Its separate run directory records the source
queue, hardware, timing budget and results.

## Cross-task covariance decision

The three-environment behavior-only screen and the independent Swing
replication share a native E8 learner. The historical Swing factorial has
an exact GPU condition and a separate CPU sensitivity condition. The frozen
reward copula is evaluated first on disjoint stored warmups and then on real
simulator branches using new resets. The [online and replay settings](noise_paths.md)
and [reward direction protocol](reward_copula.md) record the dependency order.

After the ledgers finish, generate the detailed fixed-data reports and the
private cross-task decision from the study host.

```bash
python -m hdeirl.noise_paths_report
python -m hdeirl.noise_paths_report --replay runs/swing-cpu-paths-v1 --out runs/noise-cpu-sensitivity-report-v1
python -m hdeirl.noise_decision
```

The decision generator also computes a post-hoc linear interpolation of the
two observed returns bracketing the common training-time deadline. The original
last-completed-checkpoint comparison stays in its own column. The local
`runs/noise-paths-v1/DECISION_DATA.zip` carries the concise report, evidence,
per-reset direct comparisons and their SHA-256 index. Model payloads are
indexed by the larger local handoff manifests.
