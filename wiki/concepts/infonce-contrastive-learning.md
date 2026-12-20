---
title: InfoNCE 与对比学习
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [embedding, retrieval, optimization, training]
sources: []
---

# InfoNCE 与对比学习

**一句话定义**：对比学习通过「把语义相近的正样本对拉近、把无关负样本推远」来学习表征，而 InfoNCE（Info Noise-Contrastive Estimation）是其标准损失函数——本质上是把一个检索/匹配任务伪装成「从 1 个正样本 + K 个负样本里做 (K+1) 分类」的交叉熵。

## 核心机制与直觉

给定查询（anchor）$q$、正样本 $d^+$ 以及一批负样本 $\{d_1^-, \dots, d_K^-\}$，用双塔编码器算出相似度 $s(q, d)$（通常是余弦相似度），InfoNCE 损失定义为：

```text
L_InfoNCE = -log [ exp(s(q, d+) / τ) / ( exp(s(q, d+) / τ) + Σ_j exp(s(q, d_j-) / τ) ) ]
```

把这条式子拆开看，它做了三件关键的事：

1. **本质是 one-hot 目标的 KL / 交叉熵**：softmax 后的概率分布被拉向 `[1, 0, 0, ..., 0]`。这和知识蒸馏里用交叉熵拉向教师软分布 `t` 共享同一副骨架，区别只在于目标是「非黑即白的硬标签」还是「带梯度的软排序」。
2. **温度系数 $\tau$ 控制「罚谁罚得重」**：$\tau$ 越小，softmax 越尖锐，梯度几乎全集中在**最难的少数负样本**（相似度最接近 $d^+$ 的那些）上；$\tau$ 越大，所有负样本被雨露均沾地推开。
3. **最大化互信息下界**：理论可证明，最小化 InfoNCE 等价于最大化 $q$ 与 $d^+$ 之间互信息 $I(q; d^+)$ 的下界，且负样本数 $K$ 越大，下界越紧（这就是为什么对比学习天然喜欢大 batch 或队列）。

```text
               pull (拉近)
   d+  <======================>  q (anchor)
                                  |   \
                     push (推远)  |    \  push (推远，难负例梯度最大)
                                  v     v
                                d_1-   d_hard-
```

| 维度 | InfoNCE（硬正负例） | KL 蒸馏（软分布监督） |
|---|---|---|
| 目标分布 | one-hot（仅 1 个正例为 1） | 教师打分归一化后的软分布 $t$ |
| 保留信息 | 只表达「谁最对」 | 保留「次优项有多接近」的暗知识 |
| 对假负例敏感度 | 高（误标负例会被狠推） | 低（教师会给假负例分配合理概率） |

## 关键判别点与边界

- **只学相对次序，不保证绝对校准**：InfoNCE 里的分数 $s(q, d)$ 只受同一 batch 内相对差值约束，因此双塔相似度适合做排序召回，不能直接当成「相关概率」使用。
- **双塔压缩瓶颈**：查询和文档各自独立编码成单一向量再做内积，细粒度的实体匹配（如长尾专有名词、数值条件）容易在池化时丢失，形成召回天花板。
- **负样本质量决定表征上限**：batch 内随机负样本（in-batch negatives）前期提效快、后期梯度几乎归零；引入难负例能大幅提分，但同时会把「假负例（其实是正例但被标成负例）」的噪声放大，工程上通常要结合 Cross-Encoder 蒸馏或假负例过滤。
- **$\tau$ 过小的坍缩风险**：$\tau$ 调得太小会导致局部梯度爆炸、过度拟合噪声难负例，使表征空间失去全局均匀性（uniformity）。

## 相关概念与实体

- [[text-embedding]]：InfoNCE 是现代文本向量模型（双塔检索器）最核心的训练目标。
- [[hard-negatives-mining]]：决定 InfoNCE 梯度信噪比的关键杠杆，也是假负例冲突的源头。
- [[kl-divergence-regularization]]：与 InfoNCE 共享 softmax 交叉熵骨架，将目标从 one-hot 换成软分布即得 KL 蒸馏。
- [[dense-passage-retrieval]]：InfoNCE 配合 in-batch negatives 与 BM25 难负例的经典检索范式。
- [[cross-encoder-reranking]]：常作为教师模型，用软分数弥补双塔 InfoNCE 的交互瓶颈与假负例问题。
- [[clip]]：将对称 InfoNCE 推广到图文跨模态对齐的代表性模型。

## 关联伴读笔记

- [[2026-07-13-infonce-vs-kl]]
- [[2026-07-22-embedding-entity-mismatch]]
- [[2026-08-07-cross-encoder-reranking-recall-ceiling]]
- [[2026-08-11-hard-negatives-false-negatives]]
