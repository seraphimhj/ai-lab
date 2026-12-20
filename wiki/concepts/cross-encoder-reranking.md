---
title: Cross-Encoder 重排与召回上限
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [retrieval, rag, nlp, architecture]
sources: []
---

# Cross-Encoder 重排与召回上限

**一句话定义**：Cross-Encoder 重排（Reranking）是将查询（Query）与候选文档（Passage）拼接后共同送入 Transformer 做全 token 交叉注意力打分的精排技术；它能大幅提升 Top-K 排序精度，但**严格受限于上游召回阶段给定的候选集上限（Recall Ceiling）**。

## 核心机制与直觉

信息检索的经典漏斗是“粗排召回（Bi-Encoder / BM25）→ 精排重排（Cross-Encoder）”。两者本质差异在于交互发生的时机：

```text
Bi-Encoder（独立编码，可预计算索引）：
  Query ──► [Encoder] ──► v_q ──┐
                                ├─► cos(v_q, v_d)   # 信息被压缩进单个向量
  Doc   ──► [Encoder] ──► v_d ──┘

Cross-Encoder（拼接交互，在线实时算）：
  [CLS] Query [SEP] Doc [SEP] ──► [Transformer 全层交叉注意力] ──► Score
                                  # 每个 query token 都能直接盯住每个 doc token
```

为什么 Cross-Encoder 准得多？因为 Bi-Encoder 必须在不知道用户会问什么之前，就把整篇文档压成一个固定向量，大量细粒度条件、否定词、实体绑定关系被信息瓶颈抹平；而 Cross-Encoder 让 Query 和 Doc 在每一层 Self-Attention 里直接逐词比对，能精准分辨“A 收购了 B”和“B 收购了 A”。

代价是**无法离线建索引**：面对 $N$ 篇文档，Cross-Encoder 需要在线做 $N$ 次前向推理，延迟随候选数线性增长，因此只能对上游召回的 Top-50 ~ Top-200 做精排。

| 架构范式 | 交互粒度 | 能否离线索引 | 推理延迟 | 典型角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Bi-Encoder（Dense）** | 单向量点积 | 能（ANN 毫秒级） | 极低 | 一阶段全库召回 |
| **Late Interaction（ColBERT）** | Token 级 MaxSim | 能（多向量索引） | 中等 | 介于粗排与精排之间的折中 |
| **Cross-Encoder** | 全层全 Token 注意力 | 不能 | 高（线性于候选数） | 二阶段精排（Reranker） |

## 关键判别点与边界

- **召回上限铁律（Recall Ceiling）**：Reranker 只能对**已经召回的候选**重新洗牌，无法无中生有。如果一阶段召回的 Recall@50 只有 70%，哪怕接一个神级 Cross-Encoder，最终送给 LLM 的证据覆盖率也绝不可能超过 70%。优化检索时必须先查 Recall@K，再调 Reranker。
- **训练数据的假负例陷阱**：Cross-Encoder 往往用难负例（Hard Negatives）做对比学习或蒸馏训练；如果标注不严，把“其实相关但未标为正例”的文档当成难负例（False Negatives），模型会被训傻，学会惩罚真正相关的好文档。
- **延迟预算与截断长度**：重排延迟与 `候选文档数 × (Query 长度 + 文档长度)^2` 强相关。工程上常通过限制重排候选数（如 Top-30~50）、截断文档窗口或改用轻量级 Cross-Encoder / Listwise LLM Reranker 来守住 P99 延迟。
- **单点打分 vs 列表多样性**：标准 Pointwise Cross-Encoder 独立给每篇文档打分，容易把内容高度重复的 5 个切片全排进 Top-5，挤占上下文窗口；在多跳问答里常需搭配去重或 MMR（最大边际相关性）。

## 相关概念与实体

- [[hybrid-retrieval-rrf|混合检索与 RRF]]：一阶段提升召回上限的标准手段，为 Cross-Encoder 提供更全的候选池。
- [[dense-passage-retrieval|Dense Passage Retrieval]]：典型的 Bi-Encoder 架构，与 Cross-Encoder 构成速度与精度的经典互补。
- [[colbert-retrieval|ColBERT]]：延迟交互（Late Interaction）范式，试图在离线可索引与细粒度交互之间取中间解。
- [[muvera-fde|MUVERA 与 FDE]]：把多向量延迟交互压缩回单向量检索空间，进一步弥合召回与精排的效率鸿沟。
- [[hard-negatives-mining|难负例挖掘]]：决定 Cross-Encoder 判别边界锐度的核心训练环节，需警惕假负例污染。
- [[infonce-contrastive-learning|InfoNCE 对比学习]]：检索与重排模型常用的对比排序优化目标。

## 关联伴读笔记

- [[2026-07-13-infonce-vs-kl]]
- [[2026-07-24-late-interaction-muvera]]
- [[2026-08-06-hybrid-retrieval-score-fusion]]
- [[2026-08-07-cross-encoder-reranking-recall-ceiling]]
- [[2026-08-11-hard-negatives-false-negatives]]
