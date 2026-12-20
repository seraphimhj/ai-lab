---
title: RAG 评测与因果故障分解
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [rag, benchmark, retrieval, llm]
sources: []
---

# RAG 评测与因果故障分解

**一句话定义**：RAG 评测不能只看端到端答案对不对，而必须沿着“检索 → 重排 → 上下文组装 → 生成”的因果链路拆解故障归因，分清错误究竟是**没找着证据（检索失败）**、**找着了没排上来（重排/截断失败）**，还是**喂到嘴边还答错（生成幻觉）**。

## 核心机制与直觉

RAG 是一个多阶段串联系统。如果只盯一个端到端准确率（End-to-End Accuracy），团队很快就会陷入盲调：明明是文档切片把关键表格切烂了导致召回失败，大家却在死磕 System Prompt 和换更贵的生成模型。

**因果故障分解（Causal Failure Decomposition）** 把一次答错沿着数据流拆成可独立定位的环节：

```text
用户 Query
  │
  ├─► [1. 检索与重排] ──► 黄金证据进 Top-K 了吗？ ──(否)──► Context Recall 故障（调切片/混合检索/重排）
  │         │ (是)
  ├─► [2. 上下文信噪比] ─► 噪声文档淹没证据了吗？ ──(是)──► Context Precision 故障（调重排阈值/压缩）
  │         │ (否)
  └─► [3. LLM 生成] ────► 回答是否忠实于证据且切题？─(否)──► Faithfulness / Relevance 故障（调 Prompt/模型）
```

围绕这条链路，业界形成了著名的 **RAG Triad（评测三元组）** 与经典检索指标的组合：

| 评测维度 | 核心问题 | 典型指标 | 归因指向 |
| :--- | :--- | :--- | :--- |
| **Context Recall（上下文召回）** | 回答所需的全部关键证据都被捞上来了吗？ | Recall@K、MRR、NDCG@K | 切分策略、Embedding、混合检索 |
| **Context Precision（上下文精确率）** | 排在最前面的文档是不是都真有用、少噪音？ | Precision@K、MAP | 重排模型、相似度截断阈值 |
| **Faithfulness（忠实度 / Groundedness）** | 生成的每条陈述能否在召回上下文里找到依据？ | NLI / LLM-as-judge 声明核验 | 生成器幻觉、指令遵循 |
| **Answer Relevance（答案相关性）** | 回答有没有正面、完整地解决用户原问题？ | 反向问题生成 / Rubric 打分 | Prompt 设计、拒答策略 |

## 关键判别点与边界

- **“反事实隔离测试”是最强的诊断工具**：把检索器临时换成**人工标注的黄金上下文（Oracle Context）**跑一遍生成，立刻就能算出生成器的理论上限；用“Oracle 得分 − 真实端到端得分”就能精确量化检索环节拖了多少后腿。
- **参数记忆泄漏（Parametric Knowledge Leakage）会伪造高分**：如果测试题的答案早就在 LLM 预训练语料里背过，哪怕检索器返回一堆垃圾文档，模型依然能答对——端到端看似 90%，一上私有业务数据立刻崩盘。评测集必须包含私有知识、时效性事实或反事实扰动题。
- **忠实度高不等于答对了**：当检索没找着证据，模型老老实实回答“根据提供的资料无法回答”时，Faithfulness 是满分，但用户需求没满足；因此必须把 Faithfulness 与 Context Recall、Answer Relevance 联合判读，不能单指标优化。
- **警惕 LLM-as-judge 的裁判误差放大**：RAGAS、TruLens 等框架大量使用 LLM 拆解声明（Claim Decomposition）再逐条核验忠实度，如果裁判模型本身偏弱或存在偏置，指标波动会掩盖真实系统改动。

## 相关概念与实体

- [[retrieval-augmented-generation|RAG]]：本评测框架所对应的核心架构范式。
- [[hybrid-retrieval-rrf|混合检索与 RRF]]：解决 Context Recall 故障（尤其是实体错配与词汇鸿沟）的核心工程手段。
- [[cross-encoder-reranking|Cross-Encoder 重排]]：决定 Context Precision 与证据排序上限的关键环节。
- [[llm-as-judge|LLM-as-judge]]：Faithfulness 与 Answer Relevance 等无参考自动指标的底层裁判机制及其偏置来源。
- [[self-rag|Self-RAG]]：在推理时显式引入检索必要性与忠实度自评反思的 Agentic RAG 范式。
- [[benchmark-evaluation|Benchmark Evaluation]]：评测集构建、污染防范与指标设计的通用方法论。

## 关联伴读笔记

- [[2026-07-26-self-rag-crag-agentic-retrieval]]
- [[2026-08-05-rag-evaluation-causal-decomposition]]
- [[2026-08-06-hybrid-retrieval-score-fusion]]
- [[2026-08-07-cross-encoder-reranking-recall-ceiling]]
