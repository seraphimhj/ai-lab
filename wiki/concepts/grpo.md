---
title: GRPO — 组相对策略优化（Group Relative Policy Optimization）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [reinforcement-learning, alignment, reasoning, llm]
sources: []
---

# GRPO — 组相对策略优化（Group Relative Policy Optimization）

**一句话定义**：GRPO（Group Relative Policy Optimization）是由[[deepseek|DeepSeek]]提出的无 Critic 强化学习算法，通过对同一 prompt 采样一组回复并用**组内相对奖励**直接估计优势，砍掉了[[ppo-clipping|PPO]]中昂贵的价值网络，大幅降低了推理模型 RL 训练的显存与计算成本。

## 核心机制与直觉

在标准 PPO 中，为了给每个 token 算[[gae-advantage-estimation|GAE]]优势，必须额外训练一个和 Actor 一样大的 Critic 网络。在动辄数十亿到数百亿参数的 LLM 上，Critic 既吃显存又难训稳，尤其是数学、代码这类只有最后一步才有对错分（Outcome Reward）的任务。

GRPO 的核心直觉非常朴素：**既然不知道单条回复绝对值多少分，那就让模型对同一个问题一口气答 $G$ 次，自己跟自己比！**

具体流程如下：
1. 对每个问题 $q$，用旧策略 $\pi_{\theta_{\text{old}}}$ 采样一组 $G$ 条输出 $\{o_1, o_2, \dots, o_G\}$；
2. 用规则验证器或奖励模型给每条输出打分 $\{r_1, r_2, \dots, r_G\}$；
3. 计算每条输出的**组内归一化优势**，并广播给该条输出里的所有 token：

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \varepsilon}$$

4. 代入带[[ppo-clipping|概率比裁剪]]和显式[[kl-divergence-regularization|KL 散度正则化]]的目标函数（注意 KL 是直接加在 Loss 里，而非混入 reward）：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\big(r_{i,t}\hat{A}_i,\; \operatorname{clip}(r_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$

| 维度 | PPO | GRPO | DPO |
|---|---|---|---|
| 是否需要 Critic 网络 | 需要（显存接近翻倍） | **不需要** | 不需要 |
| 采样方式 | 每 prompt 通常 1 条 | 每 prompt 采样一组 $G$ 条（如 8–64） | 离线成对偏好数据 |
| 优势粒度 | Token 级（靠 Critic + GAE） | 序列级（广播到全序列 token） | 隐式奖励差 |
| 典型场景 | 通用对话对齐 | 数学、代码、长推理链 RLVR | 离线偏好微调 |

## 关键判别点与边界

- **组内全对或全错时梯度为零**：如果一组 $G$ 条回复得分完全相同（$\operatorname{std}=0$），则 $\hat{A}_i = 0$，该 prompt 不产生任何策略梯度。因此 GRPO 极度依赖**题库难度与模型能力匹配**，工程上常配合动态过滤（Dynamic Sampling）剔除全对/全错样本。
- **序列长度偏差（Length Bias）**：原始 GRPO 公式中对每条回复除以 $|o_i|$（Sequence-level 均值），再除以组内标准差。这会带来微妙的副作用：对于**答错的样本**（$\hat{A}_i < 0$），回复越长，单个 token 分摊到的负惩罚越小，模型反而可能学会“答不对就写废话凑长”；而对**答对的样本**，短回复单 token 梯度更大。后续改进（如 Dr. GRPO、DAPO）通过改用 token-level 损失聚合和移除标准差除项来修正这一偏差。
- **粗粒度信用分配**：同一条长推理链里，哪怕只有最后一步算错，整条轨迹的所有 token 都会吃到相同的负优势 $\hat{A}_i$，属于序列级[[credit-assignment|信用分配]]；这在可验证任务中靠大组采样可以统计抵消，但在细粒度步骤纠错上仍弱于过程奖励（PRM）。
- **推理吞吐成为新瓶颈**：虽然省了 Critic 显存，但每个 prompt 要 rollout $G$ 条长序列，训练整体时间往往卡在在线推理采样阶段，高度依赖高吞吐推理引擎的协同调度。

## 相关概念与实体

- [[deepseek|DeepSeek]]：在 DeepSeekMath 中提出 GRPO，并在 DeepSeek-R1 中验证了其大规模推理强化学习威力。
- [[ppo-clipping|PPO 与概率比裁剪]]：GRPO 沿用了 PPO 的概率比裁剪机制来保证多步更新稳定。
- [[gae-advantage-estimation|GAE 与优势估计]]：GRPO 用组内相对基线替代了 PPO+GAE 对 Critic 网络的依赖。
- [[kl-divergence-regularization|KL 散度正则化]]：GRPO 采用无偏 KL 估计器直接作为损失正则项约束策略漂移。
- [[credit-assignment|信用分配]]：GRPO 将序列终局优势均匀分配给所有 token，由此引出长度偏差与步骤归因讨论。
- [[dpo|DPO]]：同属无 Critic 路线，但 DPO 是离线成对优化，GRPO 是线上 On-policy 探索。

## 关联伴读笔记

- [[2026-07-18-dpo-kto-grpo-family]]
- [[2026-08-02-token-credit-assignment]]
- [[2026-08-19-grpo-group-relative-baseline]]
- [[2026-08-21-grpo-length-bias-token-policy-gradient]]
