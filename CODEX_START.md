# Codex handoff — start HDEIRL

The project is [jodyyyyy/HDEIRL](https://github.com/jodyyyyy/HDEIRL) on `main`.
The canonical checkout on the research host is `/media/hk/soft/wxd/HDEIRL`.
Open `runs/noise-paths-v1/DECISION.md` there for the current three-environment
decision. The adjacent `DECISION_INDEX.json` lists evidence hashes. A small
portable `DECISION_DATA.zip` contains the numerical decision and associated
evidence for a new conversation on another host. Weights and full replay
remain in the research host's `runs` directory. The GitHub repository stores
the engineering source, upstream pin and frozen protocols.

[Current status](docs/STATUS.md) lists the worker revisions and study stages.
The [experiment manual](experiments/README.md) gives commands for a fresh clone.
The previous trained factor and critic diagnostics are in
`runs/three-environment-joint-noise-v1/REPORT.md`. The earlier task-specific
controller is in `runs/policy-feedback-v2/REPORT.md`.

You are now taking over HDEIRL as its autonomous research lead and engineering lead.

Before acting, read:
1. `AGENTS.md`
2. `docs/RESEARCH_BRIEF.md`

For a first setup with no prior audit, start WP0 and WP1.

Your first tasks are to:
- inspect `jodyyyyy/NetCC-RL` read-only and record the exact main commit SHA;
- map the actual Gaussian Actor mean/noise, sampling, log-probability, entropy, loss, and fast configuration;
- reproduce the smallest meaningful baseline and measure throughput;
- identify and verify the exact QFlex paper and review related literature;
- propose several competing correlated-exploration methods, prioritizing a separate noise module while keeping the mean actor unchanged;
- design lightweight, multi-seed evaluation and measure wall-clock overhead;
- establish experiment tracking, checkpoint/resume, and bounded automatic continuation.

Do not stop at a plan. Make ordinary research and engineering decisions autonomously, record them, and continue through implementation and controlled experiments.

Respect all boundaries in `AGENTS.md`: keep NetCC-RL read-only, preserve this repository's existing visibility, do not commit secrets, do not publish results without approval, and do not use unapproved paid compute. Never claim success without reproducible evidence.

At the end of the first pass, summarize the baseline audit, QFlex verification, candidate methods, minimal evaluation plan, estimated overhead/budget, blockers, and next actions. Then keep progressing within the approved limits.
