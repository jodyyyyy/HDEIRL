# Self-feedback experiment on the complete policy

The supervisor reads the last E8 screen, decomposes the return change, probes
two observation-derived feedback directions, trains a shared mean from episode
returns, and compares that policy with native E8. It writes the actual evidence
and decision before dispatching another stage. The ledger is local because it
contains research measurements.

```bash
python -m hdeirl.feedback_loop --out runs/policy-feedback-v2 --gpus 0 1 2
```

On the same host this command continues at the recorded stage. Inspect
`state.json` for the last decision and the active question. Each stage owns its
`evidence.json`. A file lock excludes overlapping supervisors, a configuration
hash prevents silent protocol changes, and a finite attempt budget bounds
recovery. A stage may use a new code revision after a completed stage; each
evidence record identifies its own source revision.

## Questions and decision rule

1. Attribute the first screen's change to synchronization and energy cost.
   Probe stochastic and zero-noise versions of the frozen policies, zero actuation,
   and positive/negative feedback using either the global phase or graph neighbors.
   Use eight development resets to rank the two features.
2. Start a scalar gain at zero. For each of six antithetic episode pairs, perturb
   the gain either coherently across all actuators or independently per actuator.
   Both arms have the same marginal perturbation size and temporal persistence.
   Use only the two training returns to update the mean. Repeat for six training
   seeds and evaluate every pair. If neither arm clears the zero-control return
   by five points at the lower paired 95% interval, try the other observation
   feature once. A second miss completes a bounded negative experiment.
3. For a qualifying feature, use fresh training/evaluation seeds. Compare native
   E8, independent calibration with a residual E8 actor, and coherent calibration
   with the same residual actor. Calibration fills the first 1,800 real training
   transitions of the 5,000-step warmup. All arms have 6,300 real transitions,
   1,301 updates, equal batch size and the same original task. Evaluate every
   75 steps after warmup. Score final and latest completed evaluations at the
   common wall deadline. Count calibration in both budgets.
4. The winning development calibration is fixed before confirmation. Transfer
   the residual candidate to E0 only if its paired 95% lower bounds beat native
   E8 on both axes, the final residual also beats its own gain-only policy,
   and median paired slowdown is at most 20%. Otherwise test the compact policy
   on eight fresh training seeds and 24 untouched evaluation resets, alongside
   fixed-gain and zero-action controls. Keep a numerical distinction between
   the benefit of the observation feature, learning the gain, the covariance
   of perturbations, and the neural residual.

Training seeds are the units for algorithm uncertainty. Shared evaluation
resets reduce sampling noise. Per-reset intervals from static controllers and
one historical million-step curve describe their own evaluation conditions.
The phase features use the task's rotational symmetry. The neighbor feature
also uses the frozen graph. A conclusion on these features is specific to the
Kuramoto simulator.

## Exact restoration check

`feedback_resume_check.json` freezes the small restoration protocol. Use an
idle authorized GPU or omit `--gpu` on every invocation to test CPU. Run the
same seed to completion once, then pause a second trajectory mid-calibration
and again after the first Adam update. The verifier compares learned weights,
optimizers, replay, calibration history, RNG streams and evaluation actions'
returns. Active wall times depend on the execution and are omitted.

```bash
screen=(python -m hdeirl.screen --protocol experiments/feedback_resume_check.json --seed 42 --method feedback_shared --gpu 1)
"${screen[@]}" --out runs/restore-example/continuous
"${screen[@]}" --out runs/restore-example/resumed --stop-after 150
"${screen[@]}" --out runs/restore-example/resumed --resume --stop-after 300
"${screen[@]}" --out runs/restore-example/resumed --resume
python -m hdeirl.verify runs/restore-example/continuous runs/restore-example/resumed
```
