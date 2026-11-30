# Codex handoff — start HDEIRL

For an existing checkout, read [the current handoff](docs/STATUS.md) before
using the original start-up sequence below. It records completed runs and the
exact source revisions required to continue them.

You are now taking over HDEIRL as its autonomous research lead and engineering lead.

Before acting, read:
1. `AGENTS.md`
2. `docs/RESEARCH_BRIEF.md`

Then start WP0 and WP1 immediately.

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
