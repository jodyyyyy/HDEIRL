# HDEIRL 交接

更新于 2026-11-30。项目入口是 GitHub 的 `jodyyyyy/HDEIRL` 仓库及其
`main` 分支。新对话先看本页、`AGENTS.md` 和研究任务书。相同主机上可以
直接使用原工作区，跨主机可重新克隆代码和冻结的实验协议。

**第二轮入口** 为 `hdeirl.feedback_loop`。当前工作转向整体策略、均值学习与
结构化探索之间的可区分贡献。新对话先读本机 `runs/policy-feedback-v2/state.json`，
其中有已完成阶段、证据路径、当前阶段与下一步选择。同一条启动命令可接续。
[分支条件、运行指令与冻结协议](../experiments/feedback.md)

- **实验代码版本** `389df0bd37d930a489ec06ea04b3cf6f807bf1e7`。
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
- **继续接手** 在同机先读取以上清单。若只有全新克隆，按实验手册获取上游和
  指定版本的依赖，选择新运行目录可以复现实验。首轮已完成晋级判断。若开展
  新一轮，先用独立基线校准 warmup 后的学习窗口，并提高等时比较的评估密度，
  然后再冻结新协议。重新打开对话不需要重跑。
- **资源与数据** 仅使用本机空闲的物理 GPU 0–3。工作进程检查卡的 UUID、利用率
  和计算进程。研究数值、权重及原始日志保存在本机，GitHub 保存代码、协议、
  资料出处及交接入口。

[项目仓库](https://github.com/jodyyyyy/HDEIRL) ·
[代码审计](BASELINE_AUDIT.md) · [文献核验](LITERATURE_REVIEW.md) ·
[方法与决策](DECISIONS.md) ·
[实验手册](../experiments/README.md) ·
[首轮代码](https://github.com/jodyyyyy/HDEIRL/commit/389df0bd37d930a489ec06ea04b3cf6f807bf1e7)
