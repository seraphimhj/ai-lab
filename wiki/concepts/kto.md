---
title: KTO — 非配对偏好优化（Kahneman-Tversky Optimization）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [alignment, fine-tuning, optimization, llm]
sources: []
---

# KTO — 非配对偏好优化（Kahneman-Tversky Optimization）

**一句话定义**：KTO（Kahneman-Tversky Optimization）是一种**不需要成对“好/坏回答”**、仅凭单条样本的“点赞/点踩”二元反馈就能对齐大模型的方法，灵感来自行为经济学的前景理论（Prospect Theory）。

## 核心机制与直觉

[[dpo|DPO]] 虽然省去了强化学习，但它强依赖成对偏好数据 $(x, y_w, y_l)$——同一个问题必须同时有一个好回答和一个坏回答。然而现实业务里最廉价、最海量的反馈信号往往是**非配对的二元信号**（如用户对单条回复点👍或👎、客服工单是否解决、代码是否通过单测）。

KTO 的核心洞察是：人类决策并非最大化期望收益，而是遵循卡尼曼与特沃斯基提出的**前景理论**——对“损失”的敏感度高于等量的“收益”（损失厌恶，Loss Aversion）。据此，KTO 借用 DPO 的隐式奖励定义 $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，并引入一个参考点 $z_0 = \text{KL}(\pi_\theta \| \pi_{\text{ref}})$（在当前 batch 中用非配对样本估计，不反传梯度），构造非对称价值函数：

$$v(x, y) = \begin{cases} \lambda_D \,\sigma\big(r_\theta(x, y) - z_0\big), & \text{if } y \text{ is desirable (点赞)} \\ \lambda_U \,\sigma\big(z_0 - r_\theta(x, y)\big), & \text{if } y \text{ is undesirable (点踩)} \end{cases}$$

训练目标是最小化 $L_{\text{KTO}}(\theta) = \mathbb{E}_{(x,y)}[\lambda_y - v(x, y)]$。

```text
  隐式奖励 r_θ(x,y) 相对参考点 z_0 的偏移:
   - 好样本 (y ∈ D): 推高 r_θ(x,y) > z_0   (权重 λ_D)
   - 坏样本 (y ∈ U): 压低 r_θ(x,y) < z_0   (权重 λ_U)
   - 参考点 z_0: 由同 batch 的 KL 散度动态锚定，避免只靠单边样本拉偏分布
```

| 对比维度 | DPO | KTO | PPO / GRPO |
|---|---|---|---|
| 数据形态 | 必须成对 $(x, y_w, y_l)$ | **单条二元标签** $(x, y, \pm)$ | Prompt + 奖励函数/模型 |
| 数据获取成本 | 高（需同题双写与对比标注） | 低（直接复用线上赞/踩日志） | 视验证器或 RM 成本而定 |
| 类别不平衡容忍度 | 天然 1:1 平衡 | 强（通过 $\lambda_D / \lambda_U$ 调节） | 在线采样自适应 |
| 优化性质 | 离线偏好优化 | 离线偏好优化 | 在线策略探索 |

## 关键判别点与边界

- **正负样本比例调节**：KTO 对赞/踩极度不平衡（例如 1:9）的数据很鲁棒，工程上建议保持 $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 1.5]$，既体现“损失厌恶”，又不至于让数量占优的一方淹没梯度。
- **参考点 $z_0$ 的 Batch 依赖**：$z_0$ 是用一个 micro-batch 内的其他样本配对估算的[[kl-divergence-regularization|KL 散度]]。因此 KTO 的 batch size 不能太小（过小会导致 $z_0$ 估计方差极大、训练震荡），且每个 batch 内最好同时包含正负样本。
- **何时选 KTO 而不是 DPO**：如果手里已有高质量成对偏好数据，DPO 在细粒度区分同一问题的好坏差异上通常更直接；但如果手里只有线上二元日志，或者负样本远多于正样本，KTO 能直接消化全部数据而无需昂贵的配对重构。
- **同样存在离线分布偏移局限**：与 DPO 一样，KTO 属于离线对齐算法，不会在训练中在线生成新回答探索未知解空间；在复杂推理任务上，上限通常弱于在线[[rlhf|RLHF]]或[[grpo|GRPO]]。

## 相关概念与实体

- [[dpo|DPO]]：KTO 的直接前身，KTO 沿用了其隐式奖励参数化，但解除了“成对数据”约束。
- [[rlhf|RLHF]]：KTO 所替代的传统在线对齐框架，提供偏好优化的理论基准。
- [[kl-divergence-regularization|KL 散度正则化]]：在 KTO 中不仅起防偏离作用，还直接充当动态参考点 $z_0$。
- [[grpo|GRPO]]：同为对齐优化家族成员，代表在线组相对强化学习分支，与 KTO 的离线二元优化互补。

## 关联伴读笔记

- [[2026-07-18-dpo-kto-grpo-family]]
