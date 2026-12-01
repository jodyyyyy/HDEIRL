# HDEIRL 交接

更新于 2026-12-01。项目入口是 GitHub 的 `jodyyyyy/HDEIRL` 仓库及其
`main` 分支。新对话先看本页、`AGENTS.md` 和研究任务书。相同主机上可以
直接使用原工作区，跨主机可重新克隆代码和冻结的实验协议。

## 三环境联合噪声

当前问题为在 Kuramoto、SIS、Swing 上使用相同的联合噪声模块。此前相位参照实验提供的是任务专用的均值控制对照。本轮 E8 的共享均值和尺度头沿用原实现，因子只读取已有隐状态。运行账本位于 `runs/three-environment-joint-noise-v1/state.json`，每个环境保留成对种子、共同评估分布和两种预算的独立证据。冻结模型的新初态评估账本为 `runs/three-environment-factor-gate-v1/state.json`，每个种子的文件记录了仅用训练回放选出的相关强度以及逐回合回报。
[三环境协议与数学定义](../experiments/joint_noise.md)

## 自反馈实验交接

本机工作区为 `/media/hk/soft/wxd/HDEIRL`。在本机读取下列各目录的 `state.json`，
其 `history` 记录每次决策、所用提交、支持证据和分支理由，`attempts` 保留失败及重启。
若状态为 `succeeded` 且阶段为 `done`，可直接阅读对应证据。研究报告、实际策略参数、
模型及原始回合数据保存在本机的 `runs/` 并随对话关闭保留。

四份账本均已正常结束，GPU 队列已释放。后续对话可直接从本机报告与对应的
逐回合数据接手。`runs/policy-feedback-v2/HANDOFF.json` 保存代码版本、各证据文件
和可部署策略的 SHA-256。下一项可证伪的问题是，在只给观测和动作交互、不显式提供
可控节点标签时，能否学到同样有效的参照。当前协议记录了已知执行器掩码条件。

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
- `runs/phase-gain-check-v1/` 在独立初态上交叉对照两种参照和固定、学习增益，
  代码 `09a0b68`。最终评估回合与逐项归因位于 `gain_check/`。

评分恢复修复在 `85bb683`。确认队列训练完成后遇到判断值 JSON 序列化错误。
恢复过程复核原提交、配置散列和已完成清单，读取原运行记录继续分析。精确续训核验
位于 `runs/feedback-gpu-restore-v2/agreement.txt` 和 `runs/feedback-runner-check-v2/`，
短协议及可重复执行的命令见[恢复检查](../experiments/feedback.md#exact-restoration-check)。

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
