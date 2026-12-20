---
title: 预训练数据配比与 DoReMi
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [data, training, optimization, llm]
sources: []
---

# 预训练数据配比与 DoReMi

**一句话定义**：预训练数据配比决定了模型把有限的 token 预算分给网页、代码、书籍、学术论文等不同数据域的比例；DoReMi（Domain Reweighting with Minimax Optimization）用一个小代理模型自动找出「最值得多学」的域权重，再迁移去训大模型，省去昂贵的人工盲试。

## 核心机制与直觉

在 [[scaling-laws|Scaling Laws]] 里，人们常关注「参数量 $N$ 和总 token 数 $D$ 的配比」，但同等预算下，**数据域配比（Data Mixture）**往往能带来等价于几倍算力的性能差距：给太多低质网页会稀释推理能力，给太多重复小域又会快速过拟合。

为什么不能直接按「哪个域的绝对 loss 高就多给权重」？因为不同域的**固有熵（不可压缩噪声）**不同——随机网页文本的绝对 loss 天生比结构严谨的代码高，按绝对 loss 加权只会把算力全浪费在不可预测的噪声上。

DoReMi 的核心巧思是把优化目标换成**超额损失（Excess Loss）**，并做 Group DRO（极小极大优化）：

```text
excess_loss_k(θ) = L_k(θ) - L_k(θ_ref)
```

其中 $L_k(\theta_{\text{ref}})$ 是按初始经验配比训好的同尺寸参考模型的损失，用来**减掉每个域的固有难度底座**。剩下大于 0 的部分，代表「当前代理模型相比参考模型还落后、但确实学得会」的边际空间。

```text
Step 1: 用初始配比 α_0 训一个小参考模型 M_ref（如 280M）
Step 2: 训同尺寸代理模型 M_proxy，交替更新：
        ├─ 内层：调高 excess_loss 大的域权重 α_k（Exponentiated Gradient）
        └─ 外层：按当前 α_k 采样更新 M_proxy 参数 θ
Step 3: 对训练全程的 α_k 取平均，得到最终配比 α*
Step 4: 用固定配比 α* 正式训练大模型（如 8B+）
```

| 方案 | 做法 | 优点 | 局限 |
|---|---|---|---|
| **启发式手调** | 凭经验对高质量域上采样（如 LLaMA / Gopher） | 零额外算法复杂度 | 域增多后组合爆炸，无法保证最优 |
| **按绝对 Loss 重加权** | 哪域 loss 高就多采 | 实现简单 | 严重偏向高噪声/高熵脏数据 |
| **DoReMi（超额损失 DRO）** | 最小化最差域的超额损失 | 自动剔除固有熵干扰；小模型权重可跨尺度迁移 | 需要先训参考模型；极小域可能被过度上采样 |

## 关键判别点与边界

- **配比即隐式目标函数**：调整数据域权重 $\alpha_k$ 本质上是在改变预训练的总体期望损失 $\sum_k \alpha_k L_k(\theta)$；不同的下游目标（通用对话 vs 代码 vs 数学）对应不同的最优配比，不存在放之四海而皆准的唯一黄金比例。
- **跨尺度迁移的隐含假设**：DoReMi 之所以省钱，依赖「280M 小模型上算出的最难学且可学的域，在 8B/70B 大模型上依然成立」。但当某些高阶推理能力只在百亿参数后才涌现时，小代理模型可能根本看不出那个域的边际收益。
- **与课程学习（Curriculum / Annealing）的分工**：DoReMi 产出的是全程静态配比；现代大模型训练（如 mid-training / cooldown 阶段）通常还会在最后 5%–10% 的 token 里把高质量数学、代码、合成数据权重拉高，把「静态配比」和「动态退火」结合起来。
- **域划分粒度决定上限**：DoReMi 只能在预设的域边界内调权重；如果域本身混杂了大量低质与高质数据，必须先做数据过滤/聚类细分，再谈配比优化。

## 相关概念与实体

- [[scaling-laws]]：揭示算力、参数与数据量的宏观幂律，数据配比则决定同样 token 下的有效信息密度。
- [[chinchilla]]：确立计算最优的 token/参数比后，业界焦点自然从「喂多少」转向「喂什么比例」。
- [[importance-sampling]]：从分布视角看，改变数据域采样权重与损失加权本质上是同一套目标改写机制。
- [[hard-negatives-mining]]：与 DoReMi 同属「非均匀采样以提升边际信息量」，同样面临噪声样本被放大的陷阱。
- [[kl-divergence-regularization]]：DoReMi 在更新域权重时通过指数梯度隐含了 KL 步长约束，防止配比剧烈震荡。

## 关联伴读笔记

- [[2026-07-16-chinchilla-scaling-laws]]
- [[2026-08-03-doremi-data-mixture-objective]]
- [[2026-08-11-hard-negatives-false-negatives]]
- [[2026-08-12-importance-sampling-hidden-objective]]
