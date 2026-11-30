# HDEIRL

**High-Dimensional Exploration in Reinforcement Learning**  
**高维探索强化学习**

HDEIRL is an independent research project investigating structured and correlated exploration noise for high-dimensional, strongly coupled continuous-control systems.

## Research question

Can an explicit model of cross-action correlations in Gaussian-policy exploration noise improve exploration efficiency and RL performance without materially slowing training?

The initial preference is to keep the mean actor unchanged and model exploration noise separately. The first validation target is the fast NetCC-RL configuration:

**Global MLP Encoder + World Model (WM) + Shared Actor**

This is a research hypothesis, not a predetermined answer. The project will compare independent noise, separated correlated-noise methods, a verified QFlex-related/joint mean-noise baseline, and independently developed alternatives.

## Start here

- [Current handoff](docs/STATUS.md) — resume from the latest verified stage and locate local experiment records.
- [Research brief](docs/RESEARCH_BRIEF.md) — full research goals, hypotheses, work packages, evaluation plan, project boundaries, and deliverables.
- [Agent instructions](AGENTS.md) — operating rules for Codex and other coding agents.
- [Codex start prompt](CODEX_START.md) — initial handoff instruction.

## Reference codebase

- [NetCC-RL](https://github.com/jodyyyyy/NetCC-RL) — read-only reference during the initial research phase.

## Research principles

- Audit and reproduce the baseline before implementing a speculative method.
- Start with the fast configuration; transfer to the main configuration only after evidence supports it.
- Measure both equal-transition performance and equal-wall-clock performance.
- Keep experiments reproducible and preserve negative results.
- Do not claim improvements from smoke tests, short runs, or a single seed.
- Keep HDEIRL independent from NetCC-RL.

## Current status

The first bounded Kuramoto E8 screen is complete. The handoff identifies the pinned source revisions, experiment registry and reproduction commands.
