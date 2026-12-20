---
title: ANN 向量检索（MIPS / FAISS / HNSW）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [retrieval, embedding, infra, rag]
sources: []
---

# ANN 向量检索（MIPS / FAISS / HNSW）

**一句话定义**：ANN（Approximate Nearest Neighbor，近似最近邻）检索在海量向量中快速找出与查询向量最相似的 Top-K。它用少量召回损失换取数量级的速度提升；按内积找最相似时也叫 **MIPS**（Maximum Inner Product Search）。FAISS、ScaNN、HNSW 是最常用的工具和索引结构。

## 核心直觉

精确检索要把查询和库里每个向量都算一遍：千万级库、每秒上千请求时，这个成本扛不住。ANN 的思路是**先缩小范围再精算**：

- **图索引（HNSW）**：把向量连成多层"小世界"图，从入口点沿邻居贪心走向更近的点，只访问一小部分节点。
- **倒排聚类（IVF）**：先用 k-means 把库分成若干簇，查询时只搜最近的几个簇。
- **量化压缩（PQ）**：把向量切段、每段用码本编号代替原始浮点，内存可压缩一个数量级以上，距离用查表近似。

```text
查询向量 q → [索引结构：HNSW / IVF] → 候选集（访问远小于 N 个点）
           → [PQ 近似距离 / 原始向量精算] → Top-K
```

## 关键判别点与边界

- **ANN 只能检索"能写成内积或距离"的相似度**：这正是单向量双塔能直接上 FAISS 的原因。ColBERT 的 MaxSim 是"先取 max 再求和"的非线性聚合，没法直接放进 MIPS 索引。MUVERA 的 FDE 就是要把它压回一次内积。
- **召回损失要单独测**：ANN 引入的是"检索误差"，和模型本身的表示误差是两回事。评估时要拿 ANN 的 recall@K 对照精确检索，否则会把索引参数没调好误判成 embedding 不好。
- **召回上限传导到下游**：ANN 漏掉的文档，后面的重排和生成都救不回来（见 [[cross-encoder-reranking]] 的召回上限讨论）。
- **索引维护成本**：库频繁更新时，图索引的增删和 IVF/PQ 码本的重训都有成本。TIGER 这类生成式检索的动机之一，就是想绕开"巨大的嵌入表 + ANN 索引"。

## 相关概念与实体

- [[dense-passage-retrieval|DPR / 双塔检索]]：最典型的 ANN 使用方，文档向量离线建索引。
- [[muvera-fde|MUVERA 与 FDE]]：把多向量 Chamfer 相似度归约成单向量 MIPS，以复用 FAISS / ScaNN / HNSW。
- [[colbert-retrieval|ColBERT Late Interaction]]：多向量检索，原生需要 PLAID 等定制索引。
- [[residual-quantization-semantic-id|残差量化与 Semantic ID]]：RQ 与 PQ 的对照，以及不依赖 ANN 的生成式检索。
- [[hybrid-retrieval-rrf|混合检索]]：ANN 稠密召回常与 BM25 稀疏召回并联，再做融合。
- [[text-embedding|文本嵌入]]：被索引的向量来自嵌入模型，模型版本一换，索引通常要重建。

## 关联笔记

- [[20260528T003300--paper-muvera__paper]]：MUVERA 论文精读（FDE + MIPS 两阶段召回、叠 PQ 压缩）
- [[20260526T155343--paper-tiger__paper]]：TIGER 论文精读（生成式检索不再需要 ANN 索引）
- [[2026-07-24-late-interaction-muvera]]
- [[2026-08-07-cross-encoder-reranking-recall-ceiling]]
