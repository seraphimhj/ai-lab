---
title: Exposure Bias、Teacher Forcing 与 DAgger
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [training, reinforcement-learning, alignment, llm]
sources: []
---

# Exposure Bias、Teacher Forcing 与 DAgger

**一句话定义**：Teacher Forcing 在训练时永远给模型喂「标准答案前缀」，导致模型从未见过自己犯错后的烂摊子；推理时一旦自回归走出一步小错，就会滚雪球进入陌生状态——这种训练/推理分布错位叫 Exposure Bias，而 DAgger 与在线 RL 正是按「让模型走自己的路、再给反馈」的思路来补这个坑。

## 核心机制与直觉

自回归语言模型或序列决策策略在训练与推理时，面临的是两个不同的状态分布：

```text
训练期（Teacher Forcing）：
  s_1* ──► 预测 y_1  (哪怕猜错，下一步依然喂标准答案 s_2*)
  s_2* ──► 预测 y_2  (永远在专家轨迹的「温室」里)

推理期（Autoregressive Rollout）：
  s_1* ──► 预测 y_1 (小偏差) ──► s_2' (从未见过的状态!)
  s_2' ──► 预测 y_2 (更大偏差) ──► s_3'' ──► 雪崩式跑偏
```

这种误差累积在模仿学习（Imitation Learning）理论中被称为**协变量偏移（Covariate Shift）**：若单步出错率为 $\epsilon$，在长度为 $T$ 的序列上，纯行为克隆（BC / Teacher Forcing）的期望总误差可达 $O(\epsilon T^2)$（二次方恶化），而不是直觉以为的 $O(\epsilon T)$。

为了弥合这条分布鸿沟，历史上演化出三级递进方案：

| 方案 | 怎么采前缀（状态） | 怎么给监督信号 | 能否根治分布偏移 | 典型瓶颈 |
|---|---|---|---|---|
| **Teacher Forcing / SFT** | 全用专家标准前缀 | 专家下一步 token（交叉熵） | 否（$O(\epsilon T^2)$ 误差） | 没学过「犯错后怎么兜底」 |
| **Scheduled Sampling** | 按退火概率混用专家与模型预测 | 依然强行对齐原专家下一步 | 部分缓解（有偏） | 模型走出新路径后，原专家标签已对不上号 |
| **DAgger（Dataset Aggregation）** | 让当前策略自己 rollout 走出真实状态 | 请专家对这些**新状态**重新标注最优动作 | 是（误差降至 $O(\epsilon T)$） | 需要在线可查询的「交互式专家」 |
| **On-Policy RL（PPO / GRPO）** | 让当前策略自己 rollout 完整轨迹 | 不需要逐步专家，只需结果奖励或偏好 | 是（且可超越专家） | 信用分配难、方差大、算力贵 |

DAgger 的核心循环非常朴素：**用当前策略跑轨迹 $\rightarrow$ 问专家「落到这步田地该怎么救」$\rightarrow$ 把新数据并入训练集重训**。而当专家标注太贵、或者我们希望模型超越人类示范时，就把「逐步专家」换成「终局评分器」，自然过渡到 On-Policy RL。

## 关键判别点与边界

- **为什么 Scheduled Sampling 在语言模型里很少用？** 在机器翻译或自由文本生成里，第一步换了个同义词后，整句的合法续写都变了；强行拿原参考句的第 $t$ 个词去监督新前缀，反而是在教模型胡言乱语。
- **SFT 不是完全无效，而是有明确天花板**：当任务短、格式规范、单步错误率 $\epsilon$ 极低时，Teacher Forcing 极其高效且稳定；但在长链推理、多轮 Agent 工具调用等长视距（long-horizon）任务中，一旦进入错误分支不会自我纠偏，就必须引入 on-policy 数据或 RL。
- **从「模仿」到「强化」的本质跃迁**：DAgger 依然受限于专家的水平上限（只能学专家怎么救场）；只有把监督从「动作模仿」换成「结果奖励」，策略才有可能在自己探索出的轨迹上发现比专家更好的解法。

## 相关概念与实体

- [[instruction-tuning]]：本质上是大规模 Teacher Forcing / 行为克隆，高效但天然带有 Exposure Bias。
- [[rlhf]]：在 SFT 之后引入 on-policy 采样与奖励反馈，直接突破模仿学习的分布偏移与专家上限。
- [[kl-divergence-regularization]]：从 SFT 切到 on-policy RL 时，用 KL 锚防止策略在探索中忘掉基础语言能力。
- [[ppo-clipping]]：在线 RL 中稳定利用当前策略 rollout 轨迹的核心更新机制。
- [[credit-assignment]]：摆脱逐步专家监督、改用终局奖励后，必须面对的核心难题。

## 关联伴读笔记

- [[2026-08-14-teacher-forcing-exposure-bias]]
- [[2026-08-15-scheduled-sampling-dagger-distribution-shift]]
- [[2026-08-16-dagger-to-rl-on-policy]]
