# Reward-weighted covariance from uniform warmup

A generic return-weighted Gaussian copula targets empirical interactions in real
rewards. All three E8 random warmups draw each raw action coordinate uniformly
on the box [-1,1], independently of the other coordinates, current state and
previous actions. Map each raw coordinate to z using its uniform CDF then the
standard normal quantile. Only complete, fully random episodes enter this study.
It requires recorded actions and rewards ordinarily available during training.

For one intervention at time t, let G be the next ten discounted rewards under
the original continuation. For R(tau) = I + tau B with zero-diagonal symmetric
B, differentiating the Gaussian density at independence gives a directional
derivative of one half the expectation of (G-b) times z-transpose B z. The
per-timestep reward baseline b is constant with respect to the current action.
Estimate the off-diagonal score matrix with 33 warmup episodes from one seed.
Use its leading positive eigenvector v and B = vv-transpose minus diag(v²).
The off-diagonal score has positive inner product with this B when the top
eigenvalue is positive. Choose the largest nonnegative strength satisfying a
joint KL limit of 0.125 nat and an eigenvalue interval of [0.75,1.75]. These
limits preserve marginal distributions and bound the second moment of
importance weights. Use identity when the estimated direction vanishes.

Fit six separate directions using seeds 610–615. For each, evaluate on the
random warmup trajectories of each of six disjoint seeds 710–715. On the
untouched actions compute the exact single-action density ratio of N(0,R) to
N(0,I). Average (w-1)(G-b) over episode positions and episodes within each
test seed. The comparison with an equally concentrated null flips coordinate
signs using an independent seed fixed by the protocol, keeping the spectrum
and marginal distributions identical. Check training/test trajectory
fingerprints, mean weights, analytic and empirical effective sample sizes.
Resample the six fit and six validation seeds as crossed factors. Reward labels
from test seeds never enter the direction, strength, or reward baseline.

This retrospective test measures a single changed action with uniform future
actions on random-policy states. Promotion to an online paired study requires
a positive crossed 95% lower bound versus identity and versus the matched
random orientation, and empirical effective sample fraction at least 0.50
for both distributions in all seed pairs, in each environment. A failed
environment ends promotion as a common exploration module in this round.
No extra training transitions, GPU work or private simulator variables are used.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hdeirl.reward_copula
```

[Frozen settings](reward_copula.json)

## Direct simulator validation

This follow-up was designed after the archive screen because some importance
weights concentrated in a small number of observations. Keep all 18 fitted
covariances, sign-shuffled controls, horizon and discount unchanged. Evaluate
them with no density weighting on 24 new common resets. Sample a time uniformly
from the 141 eligible positions. Replay a common sequence of independent
uniform actions through the public reset/step interface. Change only the action
at the selected position, use nine common future actions, and record the ten
discounted rewards. The interventions apply the symmetric square roots of
identity, fitted R and sign-shuffled R to identical standard normal draws,
then map through the normal CDF to the uniform action box. Average a plus/minus
antithetic pair before resampling the six fitted directions and 24 shared
reset/action blocks. Confirm equal state at the intervention for all six
rollouts in a block. Matched randomization is solely an evaluation device.
Direct effects apply to a single action under uniform continuation. The frozen
archive gate and online E8 decision are preserved. The direct experiment
requires real simulator evaluation transitions and zero training updates.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hdeirl.direct_copula --cores 0 1 2 3 4 5
```

[Direct settings](direct_copula.json)
