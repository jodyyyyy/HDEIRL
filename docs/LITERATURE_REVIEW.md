# 探索噪声与 QFlex

核验日期为 2026-11-30。以下比较关注随机性进入哪一层、是否导致给定状态下
不同动作维度相关，以及 E8 需要付出的计算成本。

## QFlex 身份与实现

Yunyue Wei、Chenhui Zuo、Yanan Sui，*Scalable Exploration for High-Dimensional
Continuous Control via Value-Guided Flow*，ICLR 2026，arXiv:2601.19707v1。
论文用可学习高斯产生源动作，从这些点沿动作梯度 ∇aQ 做有限步上升，生成目标
动作。状态条件速度场在源与目标的线性插值处拟合二者之差，执行时用 Euler 积分
传输整个动作样本。论文实验使用 20 次梯度更新、初始步长 0.01 和 20 次 Euler 步。
这一传输能同时改变动作的位置和形状。它为“只改噪声”提供了有意义的竞争假设。
[ICLR 正式论文](https://openreview.net/pdf?id=kIYNtxE13h) · [版本记录](https://arxiv.org/abs/2601.19707v1)

作者代码固定在 `a028cfa76525a62bfb90d76c6f1535f697121383`。训练文件能追踪到
双 Q 取小、动作梯度上升、detach 目标和速度回归；推理网络提供参考高斯与流动作。
论文正文描述以批归一化稳定 Q，所查代码还维护软更新的目标参数。因此复现实验
应注明选用论文描述还是代码快照。E8 的 `qflow` 保留高斯初始化、梯度教师、
流匹配与 Euler 采样，复用 E8 的世界模型和 Critic；每八次更新拟合一次，在边界
逐步投影。它是计算受控的迁移对照，原作者完整算法的复现仍待单独验证。
[作者训练代码](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/algorithm/flow_exp.py)
· [作者采样代码](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/network/flow.py)

## 相关方法与本项目的取舍

- **Lattice。** Alberto Silvio Chiappa、Alessandro Marin Vargas、Ann Zixiang Huang、
  Alexander Mathis，*Latent Exploration for Reinforcement Learning*，NeurIPS 2023，
  arXiv:2305.20065。将噪声注入策略隐层，由输出映射产生执行器间的协变，另有
  时间相关性。论文使用 PyBullet 与 MyoSuite。它是最直接的空间相关先例。
  E8 的共享输出头逐节点生成两个标量，显式执行器因子能单独检验协方差机制。
  [论文](https://arxiv.org/abs/2305.20065v2) · [作者实现](https://github.com/amathislab/lattice)
- **gSDE。** Antonin Raffin、Jens Kober、Freek Stulp，*Smooth Exploration for
  Robotic Reinforcement Learning*，CoRL，PMLR 164，2022，arXiv:2005.05719。
  特征乘随机权重矩阵，矩阵在若干步内复用，控制动作随状态与时间平滑变化。
  各动作列独立时，单时间步的条件协方差仍可为对角形。适合作为第二因素检验。
  [正式论文](https://proceedings.mlr.press/v164/raffin22a.html)
- **参数空间噪声。** Matthias Plappert 等，*Parameter Space Noise for Exploration*，
  ICLR 2018，arXiv:1706.01905。扰动整套策略参数会产生一致的轨迹级行为；
  振幅可按动作偏移量调节。共享参数会把扰动带到多个执行器，也引入时间持续性。
  [论文](https://arxiv.org/abs/1706.01905v2)
- **时间有色噪声。** Onno Eberhard、Jakob Hollenstein、Cristina Pinneri、
  Georg Martius，*Pink Noise Is All You Need: Colored Noise Exploration in Deep
  Reinforcement Learning*，ICLR 2023。通过时间频谱改变连续控制中的探索轨迹。
  若各维生成独立序列，时间相关性可以在空间协方差仍为对角形时出现。
  [作者论文](https://onnoeberhard.com/bib/eberhard-2023-pink/doc.pdf)
- **共享潜变量。** Anuj Mahajan、Tabish Rashid、Mikayel Samvelyan、Shimon Whiteson，
  *MAVEN: Multi-Agent Variational Exploration*，NeurIPS 2019，arXiv:1910.07483。
  高层策略给多智能体共享潜变量，使联合行为在一段时间内保持一致。原实验为
  离散合作控制；移植到连续 E8 需要额外定义动作密度、尺度与保持时长。
  [正式论文](https://papers.neurips.cc/paper_files/paper/2019/hash/f816dc0acface7498e10496222e9db10-Abstract.html)

这些论文支持对空间、时间、均值传输分别设对照。Kuramoto 上的净收益由本项目
按相同边缘尺度、真实转移预算和实际耗时独立检验。

## 直接学习均值和神经残差

- Horia Mania、Aurelia Guy、Benjamin Recht 在 NeurIPS 2018 研究用参数空间的
  随机搜索训练低维连续控制策略，并通过大量随机种子检查评估波动。本项目在
  固定的相位特征上用正负整回合回报拟合一个增益，同时比较执行器间共享或独立
  的扰动方向。动作有界、扰动分布及更新规则见本项目协议。
  [NeurIPS 论文](https://proceedings.neurips.cc/paper_files/paper/2018/hash/7634ea65a4e6d9041cfd3f7de18e334a-Abstract.html)
- Tobias Johannink 等研究将常规反馈控制器与强化学习训练的残差组合。这里以
  有界凸组合将校准策略接入 E8，并单独评估关闭残差与仅执行校准策略的回报，
  用于检验神经修正的额外贡献。
  [作者论文](https://arxiv.org/abs/1812.03201)

## 哪些结论可跨任务使用

Felix Voigtlaender 的一般形式 Price 定理给出了高斯期望对协方差的导数。
把压缩、尺度和动作区间纳入固定状态的价值函数后，非对角协方差方向的一阶
效应由对应的混合偏导决定。沿独立到联合的协方差路径积分可得到有限变化。
这给出了本项目按任务验证相互作用符号的依据；学习后的状态访问和长期回报仍需实验。
[原文](https://arxiv.org/abs/1710.03576)

Lattice 在肌骨控制中通过潜在空间噪声形成协同动作，并研究时间相关性。本项目
控制每个执行器的边缘分布，逐时间步重采样，单独测试空间相关结构。两者共享
跨维噪声的动机，任务与评估变量不同。
[作者论文](https://arxiv.org/abs/2305.20065) · [本项目的数学协议](../experiments/joint_noise.md)


Haarnoja 等的 Soft Actor-Critic 从回放进行离策略更新，并以熵正则化学习随机
策略。该工作是将行为采集与学习目标作为独立实验因素的背景。这里的在线采集器
从既有 Actor 的动作位置变化估计相关矩阵，三环境收益由本项目另行检验。
[ICML 原文](https://proceedings.mlr.press/v80/haarnoja18b.html)

## 用真实奖励估计协方差方向

Wierstra 等给出搜索分布的得分函数梯度，并推导高斯均值和协方差的更新。本项目只借用得分函数恒等式，在单位相关矩阵处估计非对角方向。Precup、Sutton 和 Singh 从行为与目标策略的似然比推导离策略估计。本文归档预热检验只改一个时点的动作分布，后续动作仍从原行为分布采样，相应的似然比只含该步。等谱随机方向对照、KL 限额和训练种子划分是本项目的实验设计。
[Natural Evolution Strategies](https://jmlr.org/papers/v15/wierstra14a.html) · [Eligibility Traces for Off-Policy Policy Evaluation](https://papersdb.cs.ualberta.ca/~papersdb/uploaded_files/467/paper_PSS-00.pdf)

## 用世界模型误差训练行为噪声

Pathak 等在自监督特征空间用前向预测误差构造内在奖励。这里直接使用 E8 对真实下一隐状态的预测残差，梯度只更新采集噪声头。Pathak 等的后续工作用多个模型的预测分歧驱动探索，区分了随机转移带来的误差与模型知识不足。Plan2Explore 在潜在世界模型中为探索行为优化预测分歧。本轮注册的是单模型实际误差，三个目标分别由误差定向、共同数据上的模型误差和外在任务回报检验。
[Curiosity-driven Exploration by Self-supervised Prediction](https://proceedings.mlr.press/v70/pathak17a.html) · [Self-Supervised Exploration via Disagreement](https://proceedings.mlr.press/v97/pathak19a.html) · [Planning to Explore via Self-Supervised World Models](https://proceedings.mlr.press/v119/sekar20a.html)
