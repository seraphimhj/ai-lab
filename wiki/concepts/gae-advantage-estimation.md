---
title: GAE 与优势估计（Generalized Advantage Estimation）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [reinforcement-learning, optimization, alignment, llm]
sources: []
---

# GAE 与优势估计（Generalized Advantage Estimation）

**一句话定义**：GAE（Generalized Advantage Estimation）是一种通过指数加权平均把多步 TD 误差融合起来的优势估计方法，核心解决策略梯度中**“单步估计偏差大、整条轨迹蒙特卡洛方差大”**的两难权衡。

## 核心机制与直觉

策略梯度真正需要的是**优势函数（Advantage）** $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$，即“在状态 $s_t$ 选动作 $a_t$ 比平均水平好多少”。直接用整条轨迹的累积回报 $G_t - V(s_t)$ 虽然无偏，但在长序列里噪声叠加严重，梯度剧烈抖动；只看一步的 TD 误差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 方差很低，但完全依赖尚未训准的价值网络 $V$，偏差极大。

GAE 的巧妙之处在于把所有 $k$-step 优势估计按衰减因子 $\lambda \in [0, 1]$ 做指数加权平均，化简后得到极其简洁的反向递推形式：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \delta_{t+l} = \delta_t + \gamma \lambda \hat{A}_{t+1}^{\text{GAE}}$$

```text
  t=0        t=1        t=2        ...        t=T (EOS, 终局奖励 R)
   |-- δ_0 -->|-- δ_1 -->|-- δ_2 -->           |
   A_0 = δ_0 + (γλ)δ_1 + (γλ)^2 δ_2 + ... + (γλ)^T δ_T
         ▲                     ▲
     低方差(靠 V)          低偏差(靠真实回报)
```

超参数 $\lambda$ 直接扮演了**偏差-方差旋钮**：

| $\lambda$ 取值 | 退化形式 | 偏差（Bias） | 方差（Variance） | 适用直觉 |
|---|---|---|---|---|
| $\lambda = 0$ | 1-step TD（$\hat{A}_t = \delta_t$） | 高（完全依赖 Critic 精度） | 极低 | Critic 非常准或即时奖励密集时 |
| $0 < \lambda < 1$（常用 0.95） | GAE 指数平滑 | 折中可控 | 折中可控 | 经典控制与通用[[ppo-clipping|PPO]] |
| $\lambda = 1$ | 蒙特卡洛（$G_t - V(s_t)$） | 极低（无自举偏差） | 较高 | LLM 稀疏终局奖励场景常见 |

在 LLM 的[[rlhf|RLHF]]训练中，大多数中间 token 的外部奖励 $r_t$ 只有 KL 惩罚项，真正的任务奖励直到最后一个 EOS token 才给。此时 $\delta_t$ 刻画的是“每吐出一个新 token，Critic 对最终能拿高分的预期变化了多少”，GAE 把终局信号沿着序列平滑地反向回传到每一个关键决策 token。

## 关键判别点与边界

- **Critic 质量决定 GAE 上限**：当 $\lambda < 1$ 时，如果 Critic 网络刚初始化还没训准，GAE 会把错误的价值估计自举放大，导致 Actor 学偏；工程上常先对 Critic 做几步 warmup，或在早期使用较大 $\lambda$（甚至 $\lambda = 1.0, \gamma = 1.0$）。
- **$\gamma$ 与 $\lambda$ 职责不同**：折扣因子 $\gamma$ 定义的是“问题本身有多在乎远期奖励”（LLM 序列生成中通常设 $\gamma = 1.0$，因为末尾推理结论和开头同样重要）；$\lambda$ 则纯粹是估计器的偏差-方差调节器。
- **优势归一化必不可少**：算出一个 batch 内的 $\hat{A}_t$ 后，通常要做白化（减均值、除标准差），稳定策略梯度尺度，防止奖励量纲变化导致学习率失效。
- **与无 Critic 方案的取舍**：GAE 需要额外训练和维护 Critic 网络，显存几乎翻倍；当任务允许对同一 prompt 并行采样多条完整回复并直接打分时，[[grpo|GRPO]]用组内相对回报跳过 Critic 与 GAE，但代价是放弃了 token 级别的细粒度价值基线。

## 相关概念与实体

- [[ppo-clipping|PPO 与概率比裁剪]]：GAE 最主要的消费方，直接将 $\hat{A}_t$ 代入裁剪策略梯度目标。
- [[credit-assignment|信用分配]]：GAE 解决的根本问题——把稀疏终局奖励准确归因到序列中的每个 token。
- [[grpo|GRPO]]：省去 Critic 与 GAE、改用组内统计量构造优势的替代路线。
- [[rlhf|RLHF]]：GAE 在大模型后训练中的核心落地框架。
- [[openai|OpenAI]]：Schulman 等人在 2016 年提出 GAE 并在后续 PPO/RLHF 体系中普及。

## 关联伴读笔记

- [[2026-08-02-token-credit-assignment]]
- [[2026-08-18-gae-advantage-bias-variance]]
- [[2026-08-19-grpo-group-relative-baseline]]
