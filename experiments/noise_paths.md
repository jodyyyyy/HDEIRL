# Separating the collection and learning paths

## Chronological replay of the original Swing experiment

Use the six archived independent and latent-factor Swing training histories,
seeds 610–615. Cross the two data sources with the two original learners in a
2 × 2 design. Replay episodes enter the buffer only when they originally ended.
Match initialization, the online action draw stream, minibatch sampling, learner
draws, optimizer cadence, evaluation policy and budgets. For each diagonal cell,
require exact original model, both Adam states, running Q scale, and learner RNG
agreement on the original GPU class. Evaluate all cells with diagonal innovations.
Use 12 fresh common resets beginning at 641000. Report simple effects, their
interaction and a symmetric allocation of the end-to-end change. This intervention
changes the replay history available to the learner. A joint-data effect can
contain all historical effects of the policy that collected those data.

## A new behavior-only online intervention

At the first learned action and then each new episode, use only the last four
complete training episodes. At 15 ten-step-spaced offsets compare the current
native squashed policy location at the observed state and five transitions later.
Let X contain those within-episode coordinate changes after column centering
and normalization to unit Euclidean norm. Constant columns remain independent.
Use the empirical correlation C with diagonal one and off-diagonal entries
from the Gram matrix of X. Set R = 0.75 I + 0.25 C and let L be its Cholesky
factor. The collector uses L times the same standard normal innovations as
the native E8 actor. The learner, TD target, actor density, optimizers and all
evaluation actions use the original diagonal policy. No task features or
reward labels enter this estimator. Each univariate marginal is conserved and
the smallest eigenvalue of R is at least 0.75. The empirical action directions
may prioritize changes that the mean already expresses; real returns test their
exploratory value.

The fresh E8 screen uses six paired seeds (710–715) per environment, 6,300
transitions, 5,000 native warmup steps, and 1,301 updates per run. Both arms use
the same single CPU core within a pair, alternating order over seeds. The
complete warmup trajectories and initial evaluated policies must agree. Compare
equal steps, a common training time deadline, and 12 additional held-out resets
per seed (652000–652011) outside the timed window. Require positive lower 95%
bounds in all three comparisons, and median training slowdown at most 10%,
in each environment before advancing. Equal-step and equal-time intervals pair
training seeds. The held-out interval resamples seeds and resets as crossed
factors. No formal training uses the new validation resets.

The two studies use different seeds, noise modules and hardware objectives.
Inference about the original training path comes from swapping its data and
learner. The online intervention asks whether collecting with a new correlated
behavior policy can improve a native learner. Both studies are finite and save
state and evidence on the research host.

```bash
python -m hdeirl.collection_study --cores 0 1 2 3 4 5
```

Choose available physical CPU cores on the executing host. Reuse the same cores
and source revision for a resumption. Each training arm writes episode-boundary
checkpoints and a per-attempt log. The frozen online settings are in
[collection_only.json](collection_only.json).

Run the fixed-data experiment from the new study's source with access to the
original Swing checkpoints and their hashes in the preceding study's HANDOFF
file. A checkout on another host can regenerate the original evidence first.
The eligible device list is admission-checked. All four cells for each seed
share one physical card.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hdeirl.replay_paths --gpus 0 1 2 3
```

The worker saves learner state, both optimizers, evaluation trace, random
streams and elapsed time. On the two original cells each seed also has to
replicate every recorded evaluation return. The fixed-data equal-time comparison
uses cumulative replay-run wall time on a common checkpoint grid. Environment
collection time belongs to the separate online study.
[Fixed-data protocol](swing_replay_paths.json)

## Independent replication of the Swing collector

The first Swing screen motivates an independent check for a benefit confined
to a subset of training seeds. This is a discovery-informed follow-up. The
replication selects Swing and freezes the same 0.25 shrinkage, episode window,
learner, evaluation cadence, transition budget and paired ordering before
running the new seeds. Use 12 new seeds (730–741), a separate tracking panel
beginning at 661000 and 12 fresh validation resets beginning at 662000. The
original three-environment screen retains its declared pass criteria. Judge
the new Swing replication separately using its own paired equal-step and
equal-time intervals, crossed held-out interval and the same 10% cost limit.
The full seed differences and median describe possible concentration in a few
seeds. A replication on one environment cannot establish cross-task benefit.

```bash
python -m hdeirl.collection_study --protocol experiments/swing_collection_replication.json --out runs/swing-collection-replication-v1 --cores 12 16 20
```

[Replication settings](swing_collection_replication.json)


The local combined report is generated by `python -m hdeirl.noise_paths_report`
after the three independent ledgers succeed. A finite `--wait-seconds` can
keep the reporter waiting for existing jobs. On the study host, the online
worker is pinned at `ce176ea` for both the main and replication runs; the
historical replay worker is pinned at `95faa57`. Numerical results and file
digests live in `runs/noise-paths-v1/`.

## Fixed-history CPU sensitivity

When the authorized GPUs still have other active users after 20 minutes, a
separate bounded CPU study can reuse the same historical Swing datasets and
the same factorial design. The historical GPU jobs use their own ledger.
First reproduce a native CPU training run from seed 710 and require exact
model, optimizer, Q scale, random-state and evaluation agreement. Then train
each historical dataset with both learners, keeping the core and all
initializations within a seed paired. The CPU random stream differs from the
historical GPU run. This estimates fixed-data sensitivity to the learner on
another backend. Only the original GPU study tests historical path attribution.
The CPU protocol allows a maximum of 25 fits, including the positive control.

```bash
python -m hdeirl.replay_cpu_control
python -m hdeirl.noise_paths_report --replay runs/swing-cpu-paths-v1 --out runs/noise-cpu-sensitivity-report-v1
```

[CPU settings](swing_cpu_paths.json)

## Final collector geometry

Run `python -m hdeirl.collection_geometry` after the three-environment study.
For each of the 18 trained collectors, compare the actually sampled Cholesky
factor to independence. Gaussian KL, participation ratio and innovation
Wasserstein distance use the eigenvalues of its correlation matrix. On the
final collector's four most recent episodes, use the final actor at 60 stored
states and 64 matched innovations to measure action displacement relative to
the physical range. Two fresh independent draws provide the native action standard
deviation on the same states. The coefficient producing a 0.125-nat cap is a
geometric calculation. Its return is unevaluated.

The independent follow-up estimates a candidate direction directly from
actions and observed rewards. [Reward-weighted covariance](reward_copula.md)
