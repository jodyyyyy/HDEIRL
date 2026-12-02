# HDEIRL 交接

更新于 2026-12-02。项目入口是 GitHub 的 `jodyyyyy/HDEIRL` 仓库及其
`main` 分支。新对话先看本页、`AGENTS.md` 和研究任务书。相同主机上可以
直接使用原工作区，跨主机可重新克隆代码和冻结的实验协议。

## 三环境采集、学习规则与真实奖励方向

当前数值决策位于本机 `/media/hk/soft/wxd/HDEIRL/runs/noise-paths-v1/DECISION.md`。
相邻的 `DECISION_INDEX.json` 给出校验哈希，`DECISION_DATA.zip` 可用于跨主机交接。
两份详细回放报告位于 `runs/noise-paths-v1/REPORT.md` 和
`runs/noise-cpu-sensitivity-report-v1/REPORT.md`，各自的 `HANDOFF.json` 同时索引完整权重。

- 三环境在线采集与 12 种子 Swing 独立复验的工作提交为 `ce176ea`，账本为
  `runs/three-environment-collection-only-v1/` 和 `runs/swing-collection-replication-v1/`。
- 原 GPU 固定回放工作提交为 `95faa57`，账本为 `runs/swing-replay-paths-v1/`。CPU 重训及其原生阳性对照使用 `ccc5355`，账本为 `runs/swing-cpu-paths-v1/`。
- 随机预热的奖励方向协议先冻结在 `ddbf545`。归档估计和几何诊断工作提交为 `4e3b727`，
  证据存于 `runs/warmup-reward-copula-v1/` 以及 `runs/collection-geometry-v1/`。
- 直接模拟器对照协议为 `5d14c8c`，工作提交为 `fa1b4d7`。账本 `runs/warmup-reward-direct-v1/` 保存未见初态的逐次干预回报及真实转移数。
- 新对话可从上述决策恢复背景，使用 `python -m hdeirl.noise_decision` 重建汇总。原 GPU 等待超时后按原配置恢复，成功状态及各组合的校验保留在账本中。

[在线采集与固定回放](../experiments/noise_paths.md) · [奖励方向检验与直接确认](../experiments/reward_copula.md)

## 三环境联合噪声

Kuramoto、SIS 和 Swing 的成对训练、冻结策略强度检验、原生 critic 方向检验均已完成。三轮所用的源提交依次为 `942fba8`、`6f8f4e3`、`55b4ede`。对于跨任务噪声问题，从本机 `/media/hk/soft/wxd/HDEIRL/runs/three-environment-joint-noise-v1/REPORT.md` 开始。该报告含训练、同一权重开关噪声、价值方向、访问距离、两种墙钟口径与阶段决策。相邻的 `HANDOFF.json` 保存逐运行权重、证据及报告的 SHA-256。

- `runs/three-environment-joint-noise-v1/` 保存训练队列、逐回合评估、每对种子的设备和超时续训记录。一项 Swing 对照在空闲设备上重测，原测量和转移账本均已保留。
- `runs/three-environment-factor-gate-v1/` 保存冻结联合训练策略的三环境逐种子评估和强度决策。
- `runs/three-environment-interaction-direction-v1/` 保存原生独立策略的 critic 相互作用方向、校准强度及另一组新初态的评估。

同机接手可直接验证哈希和读取结论。GitHub 的 main 提供代码、锁定的上游版本和新主机复现步骤；研究回报、模型和原始日志按项目权限保存在本机。
[统一协议与复现步骤](../experiments/joint_noise.md)

## 自反馈实验交接

本机工作区为 `/media/hk/soft/wxd/HDEIRL`。在本机读取下列各目录的 `state.json`，
其 `history` 记录每次决策、所用提交、支持证据和分支理由，`attempts` 保留失败及重启。
若状态为 `succeeded` 且阶段为 `done`，可直接阅读对应证据。研究报告、实际策略参数、
模型及原始回合数据保存在本机的 `runs/` 并随对话关闭保留。

四份账本均已正常结束，GPU 队列已释放。后续对话可直接从本机报告与对应的
逐回合数据接手。`runs/policy-feedback-v2/HANDOFF.json` 保存代码版本、各证据文件
和可部署策略的 SHA-256。该相位参照研究留下的问题是，在只给观测和动作交互、不显式提供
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

## 预测误差驱动的联合噪声

这一轮对三组原生 E8 模型分别进行独立噪声与 curiosity 噪声的配对续训。工作账本位于 `runs/three-environment-wm-curiosity-v1/state.json`，每个作业保留父权重 SHA、完整回放和新增噪声 Adam 状态。实验协议及判断标准见[预测误差驱动的联合协方差](../experiments/wm_curiosity.md)。
