# Codex handoff — start HDEIRL

For a project handoff, start with [the current status](docs/STATUS.md). The
canonical checkout on the research host is `/media/hk/soft/wxd/HDEIRL`. For the task-independent noise question, open
`runs/three-environment-joint-noise-v1/REPORT.md` there for the completed three-environment results. The adjacent `HANDOFF.json` indexes the evidence and checkpoints.
The two frozen-policy ledgers are `runs/three-environment-factor-gate-v1/state.json` and
`runs/three-environment-interaction-direction-v1/state.json`.
The following causal follow-up has three durable ledgers under `runs/`: `swing-replay-paths-v1`,
`three-environment-collection-only-v1`, and `swing-collection-replication-v1`.
For their combined science and archived file hashes open `runs/noise-paths-v1/REPORT.md`
and `HANDOFF.json` from that directory when complete.
The earlier Kuramoto-specific controller study is in `runs/policy-feedback-v2/REPORT.md`. A completed ledger is ready for
analysis. An interrupted ledger records its current stage, attempt and source
revision. The [experiment manual](experiments/README.md) gives a fresh clone
the dependency order for reproducing the study on a different host.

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
