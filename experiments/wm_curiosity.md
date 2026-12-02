# Train exploration covariance against world-model prediction error

Previous latent-factor training updates the covariance through the extrinsic
actor objective and joint entropy. Here the behavior distribution has a
separately parameterized, state-conditioned rank-one correlation. A Gaussian
with loading u has R = diag(1-u²) + uuᵀ. Single-coordinate action marginals
match the native squashed actor. Each loading is bounded by 0.5 and their
joint Euclidean norm is bounded by 0.95. A linear head uses eight projected
features of the detached native latent state. Its seeded initialization and
projection are independent of the native learner's random stream.

At each real training transition, before the native learner update, compute
e = mean((F(E(s),a) - E(s'))²). The noise head receives the log of this error.
Standardize it using running moments from preceding blocks, initially estimated
from four complete parent replay episodes. Clip standardized errors at ±3.
For each nonoverlapping block of 30 on-policy draws compute up to five
discounted intrinsic rewards per draw (discount 0.9, divide by available sum
of discounts). Maximize this detached advantage times the exact Gaussian log
density of the *sampled standardized joint innovation*, minus 0.02 times
KL(N(0,R) || N(0,I)). Make one Adam update per block. Train the native world
model, mean actor and critic on their original objectives, batch size and real
extrinsic rewards. Evaluation of task return uses the native diagonal actor
in both arms. No task label, simulator state, future observation at decision
time, or parameter gradient from curiosity enters the task learner.

Reuse six CPU-native E8 checkpoints per environment. Restore the full native
model, both Adam optimizers, Q scale, all 42 previously collected episodes,
and training, simulator and evaluation random streams. Set replay capacity
to the shared extended horizon, retain every parent transition and append
1,500 real steps and 1,500 native updates per branch. The uncertainty objective
trains the noise head for 50 updates. The two arms share a CPU core within a
seed; their order alternates. All six checkpoint seeds were used in previous
research, whereas the continuation, intrinsic objective and reset panels are
new. This compares adaptation from a trained E8 world model.

The task gate requires each environment's paired lower 95% return bound to
exceed zero at equal added steps and equal active time, its held-out crossed
lower bound to exceed zero on 12 fresh resets, and median training overhead at
most 10%. Record a post-hoc linear interpolation alongside the pre-specified
last available evaluation for equal time. Compare throughput and peak memory.
The native arm requires no curiosity inference or updates.

After training, freeze the same curiosity-branch actor and world model to
compare the trained head, identity and a coordinate-sign-flipped head with
the same correlation spectrum at each state. Use eight new common resets and
common normal draws. Positive crossed lower bounds in log prediction error
against both controls test targeting. A separate panel from the parent native
policy compares final world-model prediction errors on exactly the same real
transitions, normalized by the corresponding encoder's persistence-prediction
MSE. Also score the actual newly acquired data of both arms under the common
frozen parent world model. Report targeting, predictive accuracy and true
task return separately. Raw forecast error includes irreducible variation.
This bounded study does not run a model ensemble.

[Registered settings](wm_curiosity.json)

```bash
python -m hdeirl.collection_study --protocol experiments/wm_curiosity.json --out runs/three-environment-wm-curiosity-v1 --cores 3 12 19 1 2 15
```

The stored CPU parents are indexed by `runs/noise-paths-v1/HANDOFF.json`.
For a fresh host reproduce those source checkpoints first. For interruption
recovery, keep the same experiment directory, physical cores and source
revision. Training throughput counts only transitions and updates after the
branch. The state fork has a regression check against uninterrupted native
training, and the curiosity head and its Adam state are restored exactly in a
separate interrupted run.

### Same-encoder test of the learning value of the acquired data

Before either arm completed the first task, register an additional mechanism
diagnostic. Copy the parent dynamics predictor twice and freeze one common
parent encoder. Fit each copy for 30 Adam updates on 64 samples drawn from
the respective 1,500 new real transitions. Start from the same parameters,
use the same minibatch indices, learning rate 0.0001, and the original
one-step latent loss. Evaluate both on the identical new parent-policy panel.
A positive log MSE ratio (native-data model / curiosity-data model) means
the curiosity-collected data improved this common predictor more on that
panel. This diagnostic does not affect either online arm or its promotion
criterion. It avoids comparing errors across changing latent coordinates.

[Probe settings](wm_curiosity_probe.json)
