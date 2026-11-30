# Which oscillators should define the mean action?

The pilot's return-trained policy acts on 50 of 100 Kuramoto oscillators. Each
reset permutes an evenly spaced phase grid. Its initial global order is near
zero, so the phase used by the global feedback controller is poorly determined
at the start. A reference from the unactuated oscillators might pull the fast,
directly controlled population toward the slower population. The actuated-only
reference controls for a nonzero initial resultant from an equally sized subset.
All three use current observations, the same known actuator mask, normalized
phase error, bounded actions and the same per-episode gain search.

The development comparison uses the eight earlier development resets and the
median shared gain learned in the earlier pilot. The two new references must
gain at least one point in mean return and have a positive paired lower 95%
bound before one can advance. Select the largest eligible mean gain. Record
initial reference strength and mean pre-action order over the first 25 steps.

Confirmation starts the global and selected controllers from zero gain, on
eight new training seeds and 32 disjoint evaluation resets. Each arm spends
1,800 real transitions on six antithetic episode pairs. For each paired training
seed, evaluate the last completed pair at the common training-wall deadline and
the final pair at equal transitions. Both use identical evaluation actions'
Gaussian innovations. Evaluation occurs after training, on separate resets;
seed manifests also record its duration. The promotion gate requires a lower
95% crossed bootstrap bound above one return point under **both** budgets,
and a median training slowdown of at most 20%. Bootstrap rows are training
seeds and columns are shared resets. They are independently resampled as two
factors. This experiment fixes the graph, dynamics, and controlled population.

```bash
python -m hdeirl.phase_reference --out runs/phase-reference-v1
```

The runner loads `runs/policy-feedback-v2/pilot/evidence.json` and the pinned
upstream simulator. The same locked stage ledger as the E8 feedback loop
supports recovery. A failed shortlist or failed holdout terminates the round.

## Frozen-policy transfer

After promotion, freeze the first protocol training seed (320) for both the
selected and all-node policies. Each fixed controller costs 1,800 training
steps. The transfer experiment has no updates. It draws eight new physical
systems using the upstream ER graph, natural-frequency and grounded-Laplacian
actuator selector, using 16 matched fresh resets per system. Check the hashes
of the graph/physics and driver masks. Require positive mean differences in
at least six systems and a lower crossed 95% bound above one return point.
Then evaluate both frozen policies on 128 new resets of the original system.
Compare the selected policy with the upstream E8 and E0 million-step archive
on its exact 20 reset IDs. Those last intervals measure episode variation for
one checkpoint per method. They cannot estimate neural training-seed variation.

```bash
python -m hdeirl.phase_transfer --out runs/phase-transfer-v1
```

The generated `policy.json` is directly usable with
`hdeirl.phase_transfer.evaluate_policy(env, cfg, policy, reset_seeds)`.
Its observation-only rule uses the ordered actuator mask for the current system.

A separate attribution study freezes both selected policies, then replaces the
learned gain by 1 independently in each reference group. The four policies use
identical innovations and 64 further evaluation resets, with no training or
model selection. Contrasts describe these fixed policies on the original
physical system. The previously frozen evaluation protocols remain reproducible.

```bash
python -m hdeirl.phase_gain_check --out runs/phase-gain-check-v1
```
