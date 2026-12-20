---
title: SPLADE
created: 2026-12-20
updated: 2026-12-20
type: entity
tags: [model, retrieval, nlp, rag]
sources: []
---

# SPLADE

**一句话定义**：SPLADE（Sparse Lexical and Expansion Model）是由 Naver Labs Europe 提出的学习型稀疏检索模型家族，它复用预训练编码器的 MLM（Masked Language Modeling）预测头，把文本映射为词表维度的稀疏权重向量，让倒排索引同时拥有神经语义扩展与精确字面匹配能力。

## 核心机制与直觉

传统 BM25 只能做精确词项匹配，遇到同义词就漏召回（vocabulary mismatch）；而纯稠密检索（Dense Retrieval）把整段话压成几百维浮点向量，又容易在专有名词、错误码、型号编号上“语义漂移”。SPLADE 走了第三条路：**用 Transformer 预测每个词表词项（约 30k 维）对当前文本的重要性，并强制绝大部分维度为 0**。

对输入序列中的每个 token $i$，经过 BERT 编码与 MLM Head 输出词表 logits $w_{ij}$，SPLADE 通过两步构造稀疏文档/查询表示：

$$w_j = \max_{i \in t} \log\big(1 + \text{ReLU}(w_{ij})\big)$$

- **$\log(1 + \text{ReLU}(\cdot))$ 饱和变换**：保证权重非负（天然适配倒排索引打分），同时压制单个高频词的权重爆炸。
- **Max Pooling（SPLADE v2 起取代 v1 的 Sum Pooling）**：取整段文本中对词表词项 $j$ 激活最强的 token 得分，避免长文档天然权重膨胀。
- **FLOPS 正则化**：直接惩罚词项在 batch 内的平均激活平方和，逼迫模型只保留几十到一百多个真正关键的词（包括原文词与语义扩展词），把倒排链长度压到工程可接受的范围。

| 演进版本 | 核心改进 | 工程意义 |
| :--- | :--- | :--- |
| **SPLADE v1** | MLM Head + Sum Pooling + FLOPS 正则 | 证明端到端可微的词项扩展 + 权重学习可行 |
| **SPLADE v2 (SPLADE-max)** | 改用 Max Pooling，引入文档扩展与异步蒸馏 | 显著提升零样本泛化与召回精度 |
| **DistilSPLADE / SPLADE++** | 用 Cross-Encoder 软标签蒸馏 + 难负样本挖矿 | 在 MS MARCO 与 BEIR 基准上全面超越 BM25，逼近强稠密模型 |

## 关键判别点与边界

- **天然兼容倒排索引，但检索延迟受“Posting List 长度”支配**：SPLADE 向量可以直接存入 Lucene / Elasticsearch / Qdrant 稀疏索引，用点积打分。但如果 FLOPS 正则系数调得过小，模型会给常见功能词赋非零权重，导致倒排链暴涨、查询延迟恶化。
- **专有名词与 OOV 的隐性短板**：SPLADE 依赖 WordPiece / BPE 子词表，遇到词表里没有的新造缩写、罕见产品代码时，子词切分仍可能削弱精确匹配效果；此时常需与 BM25 或字符级规则互补。
- **查询侧稀疏度更关键**：工程上常采用不对等正则（对 Query 施加更强的稀疏惩罚，甚至用固定词袋的 SPLADE-doc 变体），牺牲少量扩展换取毫秒级在线检索速度。
- **在混合检索中的定位**：SPLADE 不是为了完全取代 Dense Embedding，而是作为**高语义密度的稀疏通道**，与稠密向量做 RRF 或线性融合，专治实体错配与长尾术语漏召回。

## 相关概念与实体

- [[sparse-retrieval|稀疏检索]] — SPLADE 所属的学习型稀疏检索范式，与 BM25 形成对比
- [[bert|BERT]] — SPLADE 的骨干编码器，其预训练 MLM Head 是词表扩展能力的来源
- [[hybrid-retrieval-rrf|混合检索与 RRF]] — SPLADE 与稠密检索融合提升召回上限的标准工程架构
- [[dense-passage-retrieval|稠密段落检索]] — 与 SPLADE 互补的语义向量检索路线
- [[hard-negatives-mining|难负样本挖掘]] — SPLADE++ / DistilSPLADE 蒸馏训练提分的关键数据技术
- [[retrieval-augmented-generation|RAG]] — SPLADE 作为核心召回组件服务的典型下游系统

## 关联伴读笔记

- [[2026-07-15-splade-learned-sparse-retrieval]]
- [[2026-07-19-splade-mlm-head-term-scoring]]
- [[2026-07-22-embedding-entity-mismatch]]
- [[2026-08-06-hybrid-retrieval-score-fusion]]
