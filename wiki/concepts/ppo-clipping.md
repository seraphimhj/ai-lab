---
title: PPO 与概率比裁剪（PPO Clipping）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [reinforcement-learning, alignment, optimization, llm]
sources: []
---

# PPO 与概率比裁剪（PPO Clipping）

**一句话定义**：PPO（Proximal Policy Optimization）是一种在策略梯度更新中通过**裁剪新旧策略概率比**来限制单步更新幅度的强化学习算法，核心痛点是在复用同一批采样数据做多轮梯度更新时，防止策略偏离采样分布过远导致训练崩溃。

## 核心机制与直觉

在标准 On-policy 策略梯度中，每采一批轨迹只能做一次梯度更新，样本效率极低。为了把同一批旧策略 $\pi_{\theta_{\text{old}}}$ 采出的数据反复更新几个 epoch，必须引入[[importance-sampling|重要性采样]]权重：

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

但如果直接最大化 $r_t(\theta) \hat{A}_t$，当某条样本的旧概率很小而优势 $\hat{A}_t > 0$ 时，优化器会把 $r_t(\theta)$ 拉爆，策略一步迈出“信任区域”直接训崩。TRPO 用二阶共轭梯度硬解 KL 约束，计算开销在大模型上难以承受；PPO-Clip 则改用一阶可微的悲观下界目标：

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\Big( r_t(\theta)\hat{A}_t,\; \operatorname{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t \Big) \right]$$

直觉上，它给策略更新装了一个“单向限速阀”：

| 优势符号 $\hat{A}_t$ | 我们希望 $r_t(\theta)$ 怎么变 | 触发裁剪的条件 | 裁剪后效果 |
|---|---|---|---|
| $\hat{A}_t > 0$（好动作） | 增大概率（$r_t > 1$） | $r_t > 1 + \epsilon$ | 目标变平，不再继续推高概率（防止过拟合单批好样本） |
| $\hat{A}_t < 0$（坏动作） | 压低概率（$r_t < 1$） | $r_t < 1 - \epsilon$ | 目标变平，不再把概率压死（保留探索与分布稳定） |

注意 `min` 保证了**不对称安全**：如果更新方向走反了（比如好动作概率反而下降到 $r_t < 1-\epsilon$），未裁剪项更小，梯度依然存在，能把策略拉回来；只有顺着优势方向冲过头时，梯度才归零。

```text
  L_clip (A > 0)                     L_clip (A < 0)
        ^                                  ^
        |        ________                  |
        |       /                          |________
        |      /                           |        \
  ------+-----+----+-----> r_t       ------+----+----+-----> r_t
        0    1-ε  1+ε                      0   1-ε  1+ε
```

在 LLM 的[[rlhf|RLHF]]训练中，PPO 通常配合四个模型协同工作：Actor（策略）、Critic（价值网络，用于计算[[gae-advantage-estimation|GAE]]优势）、Reward Model（打分）和 Reference Model（通过[[kl-divergence-regularization|KL 散度正则化]]防止策略偏离 SFT 基座太远）。

## 关键判别点与边界

- **PPO 是近似 On-policy，不是 Off-policy**：裁剪只在 $\pi_\theta$ 离 $\pi_{\theta_{\text{old}}}$ 不远时有效。如果数据过旧（staleness 太高、epoch 过多），大量 token 落入裁剪区导致梯度消失，有效样本量骤降。
- **Clip ratio 是核心健康指标**：工程上通常监控 `clip_fraction`（一般维持在 10%–20% 较健康）与近似 KL；如果 `clip_fraction` 飙升，应降低学习率、减小 mini-batch 复用轮数或收紧 KL 惩罚。
- **LLM 场景下的显存瓶颈**：PPO 必须额外维护与 Actor 同量级的 Critic 网络，训练显存和计算开销高；在可验证奖励（如数学、代码）任务中，工业界常改用无 Critic 的[[grpo|GRPO]]来换取更高的吞吐与显存效率。
- **裁剪上下界可非对称**：在长推理链 RL 中（如 DAPO 实践），适当放宽上界 $\epsilon_{\text{high}}$（Clip-Higher）有助于低概率高价值推理 token 获得足够更新，缓解熵塌缩。

## 相关概念与实体

- [[importance-sampling|重要性采样]]：PPO 概率比 $r_t(\theta)$ 的数学来源，使旧策略数据能用于新策略更新。
- [[gae-advantage-estimation|GAE 与优势估计]]：为 PPO 目标函数提供低方差、低偏差的 token 级优势 $\hat{A}_t$。
- [[kl-divergence-regularization|KL 散度正则化]]：与概率比裁剪形成双保险，约束策略不偏离参考模型。
- [[rlhf|RLHF]]：PPO 在大模型对齐领域最经典的应用范式。
- [[grpo|GRPO]]：保留 PPO 概率比裁剪形式，但用组内相对基线替代 Critic 网络。
- [[openai|OpenAI]]：提出 PPO 算法并将其推向 InstructGPT 与 RLHF 工业标准的机构。

## 关联伴读笔记

- [[2026-07-18-dpo-kto-grpo-family]]
- [[2026-08-02-token-credit-assignment]]
- [[2026-08-16-dagger-to-rl-on-policy]]
- [[2026-08-17-ppo-clipping-stale-policy-data]]
- [[2026-08-18-gae-advantage-bias-variance]]
- [[2026-08-19-grpo-group-relative-baseline]]
