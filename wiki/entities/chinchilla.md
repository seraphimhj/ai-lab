---
title: Chinchilla
created: 2026-12-20
updated: 2026-12-20
type: entity
tags: [model, training, llm, optimization]
sources: []
---

# Chinchilla

**一句话定义**：Chinchilla 是 [[google-deepmind|Google DeepMind]] 于 2022 年发布的 70B 参数大语言模型及其同名 Scaling Laws 研究，它用与 280B 参数 Gopher 相同的训练算力、4 倍的训练数据量（1.4T tokens）反超后者，彻底改写了行业“盲目堆参数、喂数据不足”的预训练范式。

## 核心机制与直觉

在 Chinchilla 之前，行业普遍沿用 OpenAI 2020 年 Kaplan Scaling Laws 的结论，认为算力增加时应把绝大部分预算砸向更大的参数量 $N$，导致 GPT-3（175B / 300B tokens）和 Gopher（280B / 300B tokens）都处于严重的**欠训练（under-trained）**状态。

DeepMind 团队在固定训练算力预算 $C \approx 6ND$ 下，系统拟合了超过 400 个不同规模模型的最终交叉熵损失：

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \quad \alpha \approx 0.34,\; \beta \approx 0.28$$

由此得出核心结论：**计算最优（Compute-Optimal）的预训练要求模型参数量 $N$ 与训练 token 数 $D$ 按近乎 1:1 等比例同步放大**（$N_{\text{opt}} \propto C^{0.5},\; D_{\text{opt}} \propto C^{0.5}$），对应经验法则约为**每 1B 参数至少配 20B 训练 tokens**（$D \approx 20N$）。

| 模型 | 参数量 ($N$) | 训练数据量 ($D$) | $D/N$ 比例 | 训练算力 | MMLU 表现 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gopher** | 280B | 300B tokens | ~1.1 | 基准 $1\times$ | 60.0% |
| **GPT-3** | 175B | 300B tokens | ~1.7 | ~0.6× | 43.9% |
| **Chinchilla** | **70B** | **1.4T tokens** | **20.0** | **同 Gopher ($1\times$)** | **67.5%** |

为什么 Kaplan 当年算偏了？核心在于学习率调度与词表嵌入参数统计方式：Kaplan 实验固定了过长的学习率衰减步数，让小模型在相同算力下没来得及充分收敛，系统性地低估了数据量的边际收益。

## 关键判别点与边界

- **“训练算力最优”不等于“全生命周期总成本最优”**：Chinchilla 最优解只最小化**单次预训练**的 FLOPs。在实际工业部署中，模型会被推理调用数十亿次；因此后续开源模型（如 [[llama|LLaMA]] 3 8B 训练 15T tokens，$D/N \approx 1875$）刻意采用 **Over-training（过训练）** 策略——多花训练算力把小模型喂到极致，换取推理阶段永久更低的显存与延迟成本。
- **数据质量与配比会移动前沿曲线**：Chinchilla 假设数据分布同质且无限供应；当高质量公开文本见底、需要多 epoch 重复训练或调整领域配比（如 DoReMi）时，单纯按 $20N$ 堆低质数据会迅速遭遇边际收益递减。
- **架构变化会改写有效算力公式**：$C \approx 6ND$ 针对稠密 Transformer；对于 [[mixture-of-experts|MoE]] 稀疏模型，总参数量（容量）与激活参数量（单 token 算力）解耦，Scaling Law 需要将稀疏度与路由效率纳入联合建模。
- **常见误区**：把“20 tokens/param”当成绝对天花板，认为训练超过 $20N$ 就会过拟合。实际上在大规模语料上，模型远在 $20N$ 之后仍持续下降 Loss，只是单位训练 FLOPs 的收益斜率变缓。

## 相关概念与实体

- [[scaling-laws|Scaling Laws]] — Chinchilla 所修正并重新定义的神经网络规模缩放定律
- [[google-deepmind|Google DeepMind]] — Chinchilla 论文与 70B 模型的研发机构
- [[llama|LLaMA]] — 将 Chinchilla 洞察推向极致的“小模型过训练”开源代表家族
- [[mixture-of-experts|Mixture of Experts]] — 通过解耦容量与算力突破稠密模型 Chinchilla 边界的架构路线
- [[data-mixture-doremi|DoReMi 数据配比优化]] — 在固定 token 预算下通过优化领域权重进一步拉低损失的方法
- [[gpt-3|GPT-3]] — Chinchilla 之前“大参数、少数据”范式的典型对照组

## 关联伴读笔记

- [[2026-07-16-chinchilla-scaling-laws]]
- [[2026-07-29-moe-capacity-compute-routing]]
- [[2026-08-03-doremi-data-mixture-objective]]
