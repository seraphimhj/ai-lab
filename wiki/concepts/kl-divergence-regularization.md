---
title: KL 散度与信任域正则
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [optimization, alignment, reinforcement-learning, training]
sources: []
---

# KL 散度与信任域正则

**一句话定义**：KL 散度（Kullback–Leibler Divergence）衡量两个概率分布之间的「信息失配代价」；在 LLM 对齐与强化学习中，它充当「信任域锚绳」，防止策略为了刷高代理奖励而跑偏到预训练分布之外的荒野。

## 核心机制与直觉

给定目标/参考分布 $P$ 和当前分布 $Q$，KL 散度定义为：

```text
KL(P || Q) = E_{x ~ P} [ log( P(x) / Q(x) ) ] >= 0
```

当且仅当 $P = Q$ 时为 0。它**不对称**，且方向决定了优化器完全不同的性格：

| 方向 | 名称 | 直观效果 | 典型场景 |
|---|---|---|---|
| `KL(π_θ \|\| π_ref)` | Reverse KL（模态寻找 / mode-seeking） | 只要 `π_ref` 概率小的地方，`π_θ` 就必须压成 0；宁可少覆盖几个峰，也不敢胡说 | RLHF / PPO / GRPO 正则项 |
| `KL(π_ref \|\| π_θ)` | Forward KL（均值覆盖 / mean-seeking） | 只要 `π_ref` 有概率的地方，`π_θ` 都得给概率；宁可铺平稀释，也不能漏掉真实支撑集 | SFT / 最大似然 / 知识蒸馏 |

在对齐与 RL 里，完整的正则化目标写成：

```text
max_{π_θ}  E_{y ~ π_θ(·|x)} [ r(x, y) ]  -  β · KL( π_θ(·|x) || π_ref(·|x) )
```

这条式子有闭式最优解：$\pi^*(y|x) \propto \pi_{\text{ref}}(y|x)\exp(r(x,y)/\beta)$。

- **为什么必须拴这根锚绳？** Reward Model 只是真实人类偏好的近似代理（proxy）。没有 KL 约束，策略会迅速找到 RM 的高分漏洞（Reward Hacking），输出乱码、复读或讨好模板。
- **$\beta$ 不是学习率，是锚绳松紧**：$\beta$ 越大，信任域（trust region）越窄，策略贴紧 $\pi_{\text{ref}}$、保守稳健；$\beta$ 越小，探索空间越大，但越容易过优化噪声奖励。

从更广的闭环看，同一个 KL 在三个工位扮演三副面孔：
1. **蒸馏端是「目标」**：主动最小化 `KL(teacher || student)`，把软分布暗知识迁给学生。
2. **对齐端是「锚」**：被动约束 `KL(π_θ || π_ref)`，守住语言流利度与基座能力。
3. **评测端是「尺」**：严格适当评分规则（log loss）的超额风险就是 `KL(q || p)`，刻度概率是否诚实。

## 关键判别点与边界

- **无偏与低方差估计器（k1 vs k3）**：在 RL 采样中，直接用 $\log(\pi_\theta/\pi_{\text{ref}})$（k1）虽然无偏但方差大且单样本可能为负；工程上（如 GRPO）常改用 Schulman 的 $k_3$ 估计器：$(\pi_{\text{ref}}/\pi_\theta) - \log(\pi_{\text{ref}}/\pi_\theta) - 1$，保证非负且方差显著更低。
- **KL 惩罚 vs 比率裁剪（Clipping）**：KL 惩罚是「软约束」，拉住与初始参考模型 $\pi_{\text{ref}}$ 的长期距离；PPO 的 clip 是「硬护栏」，限制单步更新与采样策略 $\pi_{\text{old}}$ 的短期步幅，两者解决的是不同时间尺度的信任域问题。
- **参考模型过旧的代价**：在长程推理 RL（如数学/代码）中，策略需要大幅演化出全新的思维链分布；如果死守早期 SFT 的 $\pi_{\text{ref}}$ 且 $\beta$ 过大，反而会锁死能力上限，因此实践中常调低 $\beta$ 或周期性重置参考模型。

## 相关概念与实体

- [[rlhf]]：最早将 KL 正则作为标准防 Reward Hacking 护栏的大模型对齐框架。
- [[dpo]]：利用 KL 正则化目标的闭式解，把 KL 锚内生化进隐式奖励定义中。
- [[ppo-clipping]]：用单步比率裁剪近似信任域约束，常与参考模型 KL 惩罚联合使用。
- [[grpo]]：在组相对优势之外，直接将低方差 KL 项加入策略损失而非奖励中。
- [[probability-calibration]]：在评测端把 log loss 的超额风险推导为 `KL(q || p)`。
- [[infonce-contrastive-learning]]：可视为目标分布退化为 one-hot 的特例 KL 最小化。

## 关联伴读笔记

- [[2026-07-13-infonce-vs-kl]]
- [[2026-07-18-dpo-kto-grpo-family]]
- [[2026-07-31-proper-scoring-rules-honest-probabilities]]
- [[2026-08-13-kl-regularization-trust-region]]
- [[2026-08-16-dagger-to-rl-on-policy]]
- [[2026-08-17-ppo-clipping-stale-policy-data]]
