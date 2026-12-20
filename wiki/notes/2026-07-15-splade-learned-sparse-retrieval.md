# SPLADE：把“查询扩展”学进 30K 维词表

> 脉络：[[retrieval-augmented-generation|RAG]] / 检索 / [[text-embedding|Embedding]] 主线，承接 2026-07-13 的 [[infonce-contrastive-learning|InfoNCE]] 讨论；回答 dense 与 sparse 真正的分界在哪。
> 参考：Formal et al., *SPLADE v2: Sparse Lexical and Expansion Model for Information Retrieval*, arXiv:2109.10086。

做 RAG 检索选型时，最常见的二分法是：“[[sparse-retrieval|BM25]] 是关键词匹配、没语义；dense embedding 有语义、但精确词容易漏。”可一旦碰上 **[[splade|SPLADE]]** 这类 learned sparse retrieval 模型，这套二分法就失效了——它底层明明也是 [[bert|BERT]]，能做语义泛化，但输出却是稀疏词表向量，直接进倒排索引。

**核心结论**：dense 和 sparse 的真正分界不是“有没有语义”，而是**语义最后被投进什么坐标系、交给什么检索引擎执行**。Dense 把语义压进几百到几千个无名潜在维度，靠 ANN 做几何近邻；SPLADE 用 BERT 理解上下文，再借 MLM head 把结果展开回 30,522 维 WordPiece 词表，只激活少数词项，于是同时拿到语义扩展与倒排索引的精确匹配。

```text
BM25：    原文词项 → 词频/IDF 权重 → 稀疏词表向量 → 倒排索引
            （痛点：vocabulary mismatch，意思一样但字面不同就漏召回）

SPLADE：  上下文 token → BERT → MLM head 对整张词表打分
                                  ├── 原词重加权（term weighting）
                                  └── 激活未出现但相关的词（expansion）
                                → 稀疏词表向量 → 倒排索引

Dense：   整段文本 → encoder → 低维稠密隐空间 → ANN 向量索引
```

---

## 一、拆掉误区：sparse 不等于“没有语义”

把两种表示摆在一起看就很清楚：

```text
Dense：  文本 → [0.12, -0.37, 0.08, ...]          （潜在坐标，单维不可读）
SPLADE： 文本 → {"retrieval": 2.1, "search": 1.4, "document": 0.8, ...} （词表坐标）
```

SPLADE 的目标正如论文所述，是学出一种稀疏表示，既保留 [[transformer-architecture|Transformer]] 的上下文理解，又继承词袋模型的精确匹配与倒排索引效率（“exact matching of terms and the efficiency of inverted indexes”）。

准确地说，SPLADE 做的是 **learned lexical retrieval（学习式词汇检索）**：匹配仍然发生在词汇坐标上，但**哪些词该被激活、权重该给多大**，全是从检索数据里端到端学出来的。

---

## 二、核心机制：借 MLM head 让每个位置对词表“联想”

给定输入文本，BERT 为第 `i` 个 token 产出上下文表示 `h_i`，然后直接复用预训练的 **MLM head（masked language model head）**，对词表中每个词 `j` 打分：

```text
w_ij = MLM-logit(h_i, vocabulary-term j)
```

可以把它理解成“站在当前上下文位置，词表里的每个词有多相关”。比如原文出现 `car`，在合适语境下 MLM head 可能给出：

```text
car        高分  ← 原词重加权（term weighting）
vehicle    高分  ← 语义扩展（expansion）
automobile 中分  ← 语义扩展
engine     中分  ← 相关概念
banana     负分  ← ReLU 后归零
```

SPLADE 把负分用 `ReLU` 砍掉，用 `log(1 + x)` 压制极端大值，再沿所有输入位置聚合。v2 的默认聚合方式是 **max pooling**：

```text
w_j = max_i log(1 + ReLU(w_ij))
```

整段文本最终变成一个 30,522 维向量，绝大多数维度为 0，少数非零项同时完成了**原词加权**与**同义/相关词扩展**两件事。

> **注意**：MLM 预训练原本回答的是“被遮住的位置最可能填什么词”；SPLADE 只是借用它的词表投影层和语言先验，再通过检索排序目标端到端微调。最终权重应理解为**检索词项重要度**，不是校准过的完形填空概率。

### 它怎么解决 vocabulary mismatch？

假设 query 是 `treatment for a heart attack`，文档原文写的是 `managing myocardial infarction`。BM25 几乎找不到共享实词；而 SPLADE 可以在两侧各自扩展出相关词项：

```text
query:    {heart, attack, treatment, myocardial, infarction, ...}
document: {managing, myocardial, infarction, heart, attack, treatment, ...}

score(q, d) = sum_j (w_qj * w_dj)
```

打分依然是稀疏向量的点积，倒排索引只需为非零词项维护 posting list。（上面词项仅为机制示意，真实扩展取决于训练数据、负样本和稀疏正则。）

---

## 三、为什么必须把“稀疏”写进训练目标？

如果只优化相关性，模型最偷懒的策略就是给每段文本激活一大堆相关词。召回也许涨了，但每个词的 posting list 会急剧膨胀，每个 query 要扫的倒排表暴增，倒排索引的速度优势就彻底没了：

```text
扩展太少 → vocabulary mismatch 仍在 → 漏召回
扩展太多 → posting list 爆炸        → 延迟与索引体积失控
```

因此 SPLADE 的完整训练目标是相关性与稀疏正则的联合优化：

```text
L_total = L_rank + lambda_q * L_sparse(query) + lambda_d * L_sparse(document)
```

- **`L_rank`**：论文用的是 in-batch contrastive loss（正文档 vs [[hard-negatives-mining|hard negatives]] + batch negatives），与 [[2026-07-13-infonce-vs-kl]] 中的 InfoNCE 是同一副骨架。
- **`L_sparse`（FLOPS regularizer）**：它不像 L1 那样只数“非零项有多少”，而是惩罚单个词在 batch 里的平均激活平方：

```text
L_FLOPS = sum_j (mean_activation(term j))^2
```

为什么用 FLOPS 而不用 L1？只用 L1 时，模型可能虽然激活词少，但大家都挤在少数热门词上，导致那几条 posting list 超长；FLOPS 对高频激活做平方惩罚，直接把热门词压散，更贴近倒排引擎的真实计算成本。

此外，论文特意给 query 和 document 设了不同的权重 `lambda_q`、`lambda_d`，因为两边成本不对称：文档离线编码一次即可，而 query 每次在线到来，多激活一个词就要在线多扫一条 posting list。

这也说明一个经常被忽略的评测盲区：**如果两个模型离线 nDCG 相同，但一个平均每个 query 激活 20 个词，另一个激活 200 个词，它们在线上绝不是同等质量的检索器。**

---

## 四、SPLADE v2 的三项关键改动

1. **Sum pooling → Max pooling**：原版把不同位置对同一词的贡献相加，v2 取最大值——保留最强的一次语义证据，而不是靠重复累加。单这一改，MS MARCO MRR@10 从 0.322 提到 0.340，TREC DL 2019 nDCG@10 从 0.665 提到 0.684。
2. **SPLADE-doc（只扩展文档、不扩展查询）**：query 侧保持原始词项，直接按 `score(q, d) = sum_{j in q} w_dj` 打分。这样在线查询完全不需要跑 BERT，所有重计算都离线烘焙进文档索引，用一定召回上限换极低的在线延迟。
3. **Hard negatives + [[cross-encoder-reranking|Cross-encoder]] distillation**：先用 SPLADE 自己挖难负样本，再用 cross-encoder 教师打分，以 **Margin-MSE** 拟合教师的正负分差（从 InfoNCE 的“谁该赢”进一步学到“该赢多少”）。

### 论文结果与边界

| 模型 | MS MARCO MRR@10 | TREC DL 2019 nDCG@10 |
|---|---:|---:|
| BM25 | 0.184 | 0.506 |
| SPLADE | 0.322 | 0.665 |
| SPLADE-max | 0.340 | 0.684 |
| SPLADE-doc | 0.322 | 0.667 |
| DistilSPLADE-max | 0.368 | 0.729 |

在论文使用的 BEIR 子集上，DistilSPLADE-max 平均 nDCG@10 达到 0.500（同表 [[colbert|ColBERT]] 0.455、BM25 0.440、TAS-B 0.435），证明词汇坐标并不会封死语义泛化能力。

但别把这张表读成“SPLADE 全面碾压 dense”：
- 这是 2021 年的时间切片，不覆盖后续一代 dense / multi-vector 模型；
- DistilSPLADE-max 的大涨，很大一部分归功于 hard negatives + cross-encoder 蒸馏，而不只是“稀疏表示”本身；
- 训练时的 FLOPS 只是代理指标，不等价于生产引擎上的真实 P95/P99 延迟；
- WordPiece 切分碎片、误扩展和领域偏移同样会让所谓“词表可解释性”失真。

---

## 五、RAG 工程选型：BM25、SPLADE、Dense 还是 Hybrid？

把 SPLADE 看成一个**可学习的编译器**会很好理解：BERT 上下文表示是高级 IR，稀疏词表向量是倒排引擎能执行的指令，倒排索引是现成的成熟后端。它的强项和短板都来自这层编译目标（词表本身）。

| 方案 | 索引看到什么 | 优势 | 主要风险 |
|---|---|---|---|
| **BM25** | 原始词项 | 精确、便宜、零编码成本 | vocabulary mismatch |
| **SPLADE** | 学出来的词项与权重 | 语义扩展 + 倒排过滤 + 可检查命中词 | 索引膨胀、热门扩展词、文档更新需重编码 |
| **Dense** | 稠密向量 | 强跨措辞语义压缩 | 精确实体/编号易丢、可解释弱、ANN 近似误差 |
| **Hybrid** | 词项 + 向量双通道 | 召回信号互补、容错高 | 链路成本翻倍、分数融合与校准复杂 |

实操选型经验：
1. 业务里**实体名、SKU、错误码、法条号**很重要 → 必须保住 lexical 通道（BM25 或 SPLADE）。
2. **自然语言改写多、措辞差异大** → 需要 dense 或 SPLADE 补 vocabulary mismatch。
3. 已有成熟倒排基础设施（如 Elasticsearch/Lucene），且重度依赖结构化过滤 → SPLADE 接入顺滑。
4. **文档高频更新** → 要把 SPLADE 文档编码和索引重建成本算进闭环（比 BM25 贵得多）。
5. 高容错线上系统 → hybrid 通常最稳，但必须靠消融确认新增通道的 recall 增益值回票价。

以后再遇到任何“sparse embedding”方案，直接核对四件事：**坐标轴是词表还是无名隐空间？非零项是原词、规则还是学出来的？稀疏约束只看 L1 还是逼近 posting/FLOPS 成本？最终跑在倒排索引还是 ANN 上？**

---

## 延伸思考

1. 假设 SPLADE 给一篇原文只写了 `myocardial infarction` 的医学文档扩展出了 `heart attack`：这个扩展词适合用来解释“为什么被召回”，但绝不能当成“文档真的说过这句话”。把语义投回固定词表，究竟是保住了可解释性，还是把 latent space 换成了一套看起来更像人话的代理坐标？
2. 当检索器可以隐式给文档“补词”时，RAG 的 provenance（来源可追溯性）应该退回到哪一层，才能避免把**召回路由标签**误当成**回答证据**？

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| learned sparse retrieval | 学习式稀疏检索 | 用模型学习词表维度上的稀疏权重 |
| vocabulary mismatch | 词汇错配 | query 与相关文档语义相近但字面词项不重合 |
| MLM head | 掩码语言模型预测头 | 把上下文表示投影到完整 WordPiece 词表 |
| expansion | 扩展 | 激活输入中未出现但有助匹配的词项 |
| term weighting | 词项加权 | 学习原有或扩展词项的检索重要性 |
| inverted index | 倒排索引 | 从词项映射到包含该词项的文档及权重 |
| posting list | 倒排表 | 某个词项对应的文档列表 |
| FLOPS regularizer | FLOPS 稀疏正则 | 近似惩罚检索计算，尤其抑制普遍激活的维度 |
| max pooling | 最大池化 | 对每个词表维度保留所有输入位置中的最强证据 |
| hard negative | 难负样本 | 与 query 很像但不相关、最能提供排序梯度的文档 |
| distillation | 知识蒸馏 | 用 cross-encoder 等教师的细粒度分数训练检索器 |

## 下一步线索

接下来直接看 *An Efficiency Study for SPLADE Models*（SIGIR 2022）里关于 regularization strength 与 effectiveness-efficiency Pareto frontier 的部分，重点核查一个问题：**训练期的 FLOPS 代理指标，在真实倒排引擎上到底能不能准确预测延迟、索引体积和吞吐？**
