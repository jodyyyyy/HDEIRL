# HDEIRL 交接

更新于 2026-11-30。项目入口是 GitHub 的 `jodyyyyy/HDEIRL` 仓库及其
`main` 分支。新对话先看本页、`AGENTS.md` 和研究任务书。相同主机上可以
直接使用原工作区，跨主机可重新克隆代码和冻结的实验协议。

## 自反馈实验交接

本机工作区为 `/media/hk/soft/wxd/HDEIRL`。在本机读取下列三个 `state.json`，
其 `history` 记录每次决策、所用提交、支持证据和分支理由，`attempts` 保留失败及重启。
若状态为 `succeeded` 且阶段为 `done`，可直接阅读对应证据。研究报告、实际策略参数、
模型及原始回合数据保存在本机的 `runs/` 并随对话关闭保留。

- `runs/policy-feedback-v2/` 包含首轮回报分解、冻结策略诊断、整回合探索、原生 E8
  与校准残差的确认实验及后续分支。GPU 队列的锁定代码是 `b20bf55`。查看
  `confirm/queue/queue.json` 可获得每个种子、GPU、命令、重试与权重路径。
  [整体策略实验](../experiments/feedback.md)
- `runs/phase-reference-v1/` 保存参考相位的候选筛选与独立验证。代码 `e2d4aff`。
  `holdout/` 内每个训练种子的每次增益更新与评估回合均可复查。
  [相位参照实验](../experiments/phase_reference.md)
- `runs/phase-transfer-v1/` 保存预先指定种子的冻结策略、新物理系统快照和原环境
  评估。代码 `3d4a2e8`。`policy.json` 与 `hdeirl.phase_transfer.evaluate_policy`
  可直接用于复测。完整汇总位于本机 `runs/policy-feedback-v2/REPORT.md`。

获得全新克隆时，按实验手册的依赖顺序从首轮开始重建。恢复中断的已有 GPU 队列时，
使用其 `queue.json` 指定的源提交、设备和原有目录。各协议的开发种子及独立验证种子
均已固定，后续比较应另取未参与本轮选择的种子。

## 首轮审计与筛选

- **首轮代码版本** `389df0bd37d930a489ec06ea04b3cf6f807bf1e7`。
- **固定上游** `jodyyyyy/NetCC-RL@97e1392baf658f6493ceb062458a64399b417708`。
  本项目仅读取这一版本。工作区内的检出位置为 `.cache/NetCC-RL`。
- **工作进度** 已完成原版 E8 训练与独立重载、QFlex 核验、三种对照的实现、
  分布正确性测试和跨进程精确续训检查。首轮 Kuramoto 四臂、六种子队列已结束。
  本轮止于快筛，未安排百万步训练或 E0 迁移。
- **本机运行记录** `runs/kuramoto-e8-screen-v1/queue.json` 保存逐任务退出状态。
  同目录的 `REPORT.md` 是本机研究报告，`scoreboard.json` 保存配对差值、
  区间、共同时间预算和资源消耗。条件噪声谱和策略/learner 耗时位于
  `runs/20261130T143149Z-diagnostic-s0-ad6f32ef/diagnostics.json`。
  `runs/verify-named-v1/` 保存两种方法的连续与断点对照。早期失败的恢复试验
  保存在 `runs/validation-20261130T104350Z/`。原版基线清单位于
  `runs/20261130T103847Z-upstream-E8-s0-547bab00/manifest.json`。
- **资源与数据** 仅使用本机空闲的物理 GPU 0–3。工作进程检查卡的 UUID、利用率
  和计算进程。研究数值、权重及原始日志保存在本机，GitHub 保存代码、协议、
  资料出处及交接入口。

[项目仓库](https://github.com/jodyyyyy/HDEIRL) ·
[代码审计](BASELINE_AUDIT.md) · [文献核验](LITERATURE_REVIEW.md) ·
[方法与决策](DECISIONS.md) ·
[实验手册](../experiments/README.md) ·
[首轮代码](https://github.com/jodyyyyy/HDEIRL/commit/389df0bd37d930a489ec06ea04b3cf6f807bf1e7)
