# Kuramoto E8 基线审计

2026-11-30 检查了 NetCC-RL 的 `main`，提交为
`97e1392baf658f6493ceb062458a64399b417708`，提交时间 2026-11-28 12:29 +08。
引用仓库在独立目录中保持干净。首轮选择 100 个振子、50 个固定执行器的 Kuramoto
同步任务，评价为每回合同步奖励减去控制代价后的累计回报。
[冻结的上游代码](https://github.com/jodyyyyy/NetCC-RL/tree/97e1392baf658f6493ceb062458a64399b417708)

## 从真实观测到部署动作

1. `netcc_rl.train` 经 `load_config → matrix.expand → make_env` 解析 E8。
   解析器覆盖默认配置中的采集后端，选用串行单环境。完整配置在每次上游训练
   的 `config.yaml` 中。正式 E8 启用编译与 CUDA Graph。短测显式使用 eager。
   [配置解析](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/matrix.py)
2. 每个节点的相位转换为正弦、余弦。全局编码器按物理节点顺序展平为 200 维，
   经过宽度 512 的 MLP 和 SimNorm，输出 64 维共享状态。每个执行器按冻结的
   driver 顺序取两维局部特征，拼接同一个全局状态，调用同一组 Actor 权重，
   输出一个位置参数和一个尺度原值。
   [全局编码器](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/ablation/variants.py)
   · [共享 Actor](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/models/graph_networks.py)
3. `WorldModel.pi` 将原值映射为 `log_std = −10 + 12(½ + atan(raw)/π)`。
   采样 50 维独立标准正态，经逐维缩放和平移得到预压缩动作，再执行 tanh 和
   区间仿射变换。此任务的策略边界为 [−1, 1]。理论均值指预压缩高斯的位置；
   上游 `info["mean"]` 是位置参数经 tanh 后的值。环境将归一化动作送到冻结的
   执行器并作用于振子。默认评估是带独立种子流的随机策略。
   [策略采样与熵](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/models/world_model.py)
   · [动作密度](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/utils/math.py)

## 学习路径

- 每个回合先存初始观测，再存执行动作、奖励和下一观测。完整回合进入 replay。
  抽样得到 `obs[H+1,B,100]` 与 `action[H,B,50]`。H=3，回合尾部的填充由
  掩码排除。warmup 中执行环境随机动作，从达到 warmup 的那个转移起每步更新一次。
  串行路径在主机推进模拟器，并把 Actor 动作拷回主机。
  [训练循环](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/runner.py)
  · [回放边界](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/replay/buffer.py)
- D1 预测后续隐状态和奖励。五个 Critic 用离散分布表示回报，学习单步 TD 目标。下一真实状态
  从当前策略采样动作，随机选两个目标 Critic 取较小值。训练使用 101 桶 two-hot
  交叉熵，rollout 价值损失加 0.25 倍真实编码状态上的辅助损失。还优化奖励、
  隐状态一致性并软更新目标网络。部署入口直接执行 Actor，关闭了 MPC。
- Actor 更新从真实观测重新计算节点特征和全局状态，两者 detach。采样动作对
  高斯参数保留重参数化梯度，随机两个在线 Critic 的平均值对动作可导，Critic
  权重在此路径 detach。目标使用运行尺度归一化 Q、逐步衰减权重及每维熵。
  熵样本等于负联合 log-prob，包含 tanh 与仿射的 Jacobian，再除以 50。因而
  改变噪声协方差须同步校正联合密度。均值头共享权重，但独立噪声只在给定
  状态时独立；跨状态混合后的动作相关系数不能直接用于验证噪声结构。
  [Actor、TD 目标与世界模型更新](https://github.com/jodyyyyy/NetCC-RL/blob/97e1392baf658f6493ceb062458a64399b417708/netcc_rl/algorithms/proposed/agent.py)

## 复现边界与证据

原版训练、独立进程重载和对照 runner 的验证均已执行。上游最小短测采用 152
个真实环境步、150 步 warmup、小批量 8 和 1 个评估回合。复现器会同时检查
真实步数、3 次 learner 更新以及重载前后的逐回合回报。另一个 CPU 集成检查
在 300 步、4 次真实更新下比较原生训练与 HDEIRL 的独立噪声路径，逐个比较全部
评估点和最终模型张量。冻结的正式 100 万步基准仍是独立的验证任务。

训练吞吐、更新吞吐、CUDA 峰值、版本和配置摘要在本机清单及上游
`train/summary.json` 中。默认峰值是 PyTorch 分配量。上游 v5 权重恢复服务于
评估，HDEIRL 的独立断点还保存 Adam、回放、模拟器随机流和进度。
[运行位置与复现入口](STATUS.md)

2026-12-01 再次只读核对 NetCC-RL，本机检出和远端 `main` 都指向
`97e1392baf658f6493ceb062458a64399b417708`，上游工作树干净。第二轮保留了
原始 warmup 的 5,000 步，各神经对照组使用相同的 eager FP32 和 batch 32。
比较覆盖采集、TD 目标和 Actor 更新路径，归档的百万步结果单独标注训练种子。
[整体策略对照协议](../experiments/feedback.md)

## 2026-12-01 · 三个 E8 的原生入口

复核上游 main 为 `97e1392baf658f6493ceb062458a64399b417708`。使用上游训练入口分别运行
Kuramoto、SIS、Swing 三份 E8 配置，并用上游评估入口重新载入权重。前两者有
50 个动作坐标，Swing 有 19 个。三者使用相同的对角高斯 Actor、评估随机数流、
动作压缩和 E8 学习目标。运行标识为本机 `runs/20261201T035643Z-upstream-*-E8-s410-*/`。
本项目的非干预测试核对原生训练权重和回报。三个任务的 GPU 恢复验证位于
`runs/joint-noise-restore-v1/{kuramoto,sis,swing}/agreement.txt`，涵盖模型、优化器、
回放、随机数和评估轨迹。任务配置继续由只读上游提供。
[原生 E8 配置](https://github.com/jodyyyyy/NetCC-RL/tree/97e1392baf658f6493ceb062458a64399b417708/configs/ablation)

## Curiosity 续训入口

2026-12-02 再次只读核对上游 main 为 `97e1392baf658f6493ceb062458a64399b417708`。E8 的真实观测进入同一全局编码器，`WorldModel.next` 将隐状态与当前动作拼接后预测下一隐状态。原生多步一致性损失以真实后继观测的无梯度编码为目标。新采集器在单步真实转移完成后、当前 learner 更新前计算相同定义的残差。小型基线实测按父断点分叉续训与一次连续的原生训练可逐位对上模型、优化器、回放及随机状态。
