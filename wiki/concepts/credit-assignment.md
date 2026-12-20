---
title: 信用分配（Credit Assignment）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [reinforcement-learning, alignment, optimization, reasoning]
sources: []
---

# 信用分配（Credit Assignment）

**一句话定义**：当模型生成了一整段几千 token 的推理或执行了十几步 Agent 操作，最后只拿到一个「对 / 错」的终局分数时，怎么把这份功劳或过错精准分摊到具体哪一步、哪几个 token 上——这就是强化学习里最核心的信用分配问题。

## 核心机制与直觉

在策略梯度公式里，每个动作（token）$a_t$ 的更新方向和力度由「优势（Advantage）」$A_t$ 决定：

```text
∇_θ J(θ) = E [ Σ_t  A_t · ∇_θ log π_θ(a_t | s_t) ]
```

如果只有整条轨迹结束时的稀疏结果奖励 $R$（Outcome Reward），最偷懒的做法是把同一个 $R$ 原封不动塞给轨迹里的每一个 token：

```text
Token 1   Token 2   ...   Token 48 (关键转折错)   ...   Token 500
  │         │                   │                        │
  ▼         ▼                   ▼                        ▼
[R = 0]   [R = 0]           [R = 0]                  [R = 0]   <-- 全员连坐，梯度噪声极大
```

这种「大锅饭式」分配会导致方差爆炸：前面 47 个完全正确的推理步骤，因为第 48 步算错了一个符号而被一并惩罚。为了把「功过」拆细，业界形成了三条主要技术路线：

| 信用分配方式 | 粒度 | 核心机制 | 优点 | 代价与风险 |
|---|---|---|---|---|
| **REINFORCE + 序列级基线 / GRPO** | 序列级（广播到所有 token） | 用同组多条轨迹的平均分做基线 $A_i = (R_i - \bar{R})/\sigma$ | 无需 Critic 模型，省显存、实现极简 | 无法区分轨迹内部的「好步骤」与「坏步骤」；易受长度归一化偏差影响 |
| **Actor-Critic + GAE（PPO）** | Token 级 | 用价值网络 $V_\phi(s_t)$ 估计每步期望回报，算时序差分残差 $\delta_t$ | 能给出逐 token 的细粒度功过评估 | Critic 训练本身很难且耗显存；值函数不准会引入系统偏差 |
| **过程奖励模型（PRM）** | 步骤级（Step-level） | 在推理的每个逻辑步骤打分，提供密集监督 | 精准定位出错的推理步，推理任务提效显著 | 过程标注极其昂贵；PRM 自身容易被策略刷分（Reward Hacking） |

## 关键判别点与边界

- **方差与偏差的永恒拉扯**：蒙特卡洛终局回报（无 Critic）**无偏但方差极大**；用 Critic 或 PRM 做自举（bootstrapping）能大幅压低方差，但一旦估值模型有偏，策略就会顺着假信号学歪。[[gae-advantage-estimation|GAE]] 的 $\lambda$ 参数本质上就是这条偏差-方差光谱上的滑块。
- **长度偏差（Length Bias）是隐蔽的信用扭曲**：在 [[grpo|GRPO]] 等序列级方法里，如果按「每条回复内部取 token 平均」来聚合损失，长回复里每个 token 分到的梯度权重是短回复的 $1/L$——结果就是「答错时尽量写长来摊薄惩罚，答对时反而偏向写短」，工程上（如 Dr. GRPO）需改为按全局固定常数归一化。
- **并非所有 token 都该均分信用**：一句自然语言里，大量 token 只是语法连接词（entropy 很低），真正决定逻辑走向的往往是少数高熵分支点（forking tokens）；把稀疏奖励均摊给所有 token，天然会把大部分梯度浪费在无关紧要的套话上。

## 相关概念与实体

- [[gae-advantage-estimation]]：在 Actor-Critic 框架下，通过 $\lambda$ 指数加权多步 TD 残差来平衡信用分配的偏差与方差。
- [[grpo]]：放弃 Critic、改用组内相对回报做序列级信用分配的代表算法，并引出了长度偏差的深入讨论。
- [[ppo-clipping]]：承接优势估计 $A_t$，在稳定信任域内完成策略参数更新。
- [[rlhf]]：早期大模型对齐采用终局 RM + PPO Critic 的完整 token 级信用分配链路。
- [[exposure-bias-dagger]]：解释了为什么从逐步监督（SFT/DAgger）跨到终局监督（RL）后，信用分配才成为核心瓶颈。

## 关联伴读笔记

- [[2026-08-02-token-credit-assignment]]
- [[2026-08-16-dagger-to-rl-on-policy]]
- [[2026-08-18-gae-advantage-bias-variance]]
- [[2026-08-19-grpo-group-relative-baseline]]
- [[2026-08-21-grpo-length-bias-token-policy-gradient]]
