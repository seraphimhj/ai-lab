# Cross-Encoder 为什么更准，却不能直接替代召回？

> 脉络：[[retrieval-augmented-generation|RAG]] / 检索 / [[text-embedding|Embedding]] + 端到端闭环。锚定 Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*（EMNLP 2019），承接[[2026-08-06-hybrid-retrieval-score-fusion|昨日的 hybrid retrieval]]，把 bi-encoder / cross-encoder 放回现代 RAG 的 retrieve-then-rerank 管线里重读。

很多人第一次测完 [[cross-encoder-reranking|cross-encoder reranker]] 都会冒出一个念头：既然它比 embedding 检索准这么多，为什么不干脆全库用 cross-encoder 扫一遍？

原因恰恰和它变准的原因是同一件事：**cross-encoder 让 query 和 document 的 token 在打分前逐层交互，所以准；也正因如此，文档表示高度依赖当前 query，每个 query-document 对都得重新前向计算，无法离线建索引。** 更要命的是，在两阶段管线里，reranker 再强，也永远无法找回召回阶段漏掉的文档。

```text
离线阶段
  document d
      |
      v
  bi-encoder ----> doc vector ----> ANN index

在线阶段
  query q
      |
      v
  query vector ---- ANN search ----> top-K candidates
                                       |
                                  recall ceiling
                                       |
                                       v
                 [q; d1] [q; d2] ... [q; dK]
                       \    |          /
                        cross-encoder
                              |
                              v
                         reranked top-N
                              |
                              v
                           generator
```

---

## 一、分界不在模型名字，而在 query 和 document 何时见面

两者都可以用 [[bert|BERT]] 类骨干，真正的分界是**交互发生在压缩之前还是之后**：

- **[[dense-passage-retrieval|Bi-Encoder（双编码器）]]**：query 和 document 分别编码成固定维向量，再用点积或余弦相似度打分。文档向量可以离线算好并建索引。
- **Cross-Encoder（交叉编码器）**：把 query 和 document 拼成联合输入，让 [[transformer-architecture|Transformer]] 的 self-attention 在两侧 token 之间直接交叉交互，最后输出相关性分数，不产出可独立索引的文档向量。

```text
Bi-Encoder:     q -- Encoder --> u --+
                                      +--> sim(u, v) --> score
                d -- Encoder --> v --+

Cross-Encoder:  [CLS] q [SEP] d [SEP] --> joint Transformer interactions --> score
```

Sentence-BERT 论文一句话点破了原始 BERT 配对计算的死穴：

> “It requires that both sentences are fed into the network, which causes a massive computational overhead.”

“同时送入”不是输入格式的小差异，而是说文档 `d` 的内部表示依赖当前查询 `q`——换一个 query，所有文档表示全部作废。**表示能否复用**与**交互是否充分**是一组直接 trade-off，不是两个独立的工程参数。

---

## 二、更准的来源：从静态几何距离变成条件化判断

看一个多约束查询：

```text
q = “支持 CUDA 12、显存低于 16GB、可离线部署的 reranker”
```

对比两篇候选文档：

- **文档 A**：“该模型支持 CUDA 12，可离线部署，[[model-quantization|INT8]] 后占用 11GB 显存。”
- **文档 B**：“该模型支持 CUDA 12，效果优秀；24GB 显卡可流畅运行。”

两篇文档都在同一个主题簇里。bi-encoder 的打分是 `score_bi(q, d) = sim(E_q(q), E_d(d))`，必须在不知道未来查询的前提下，提前决定把文档的哪些细节压进一个向量，再用一次整体相似度汇总。满足三个条件中两个的文档 B，很容易因为整体语义更接近而排在真正满足全部条件的 A 前面。

cross-encoder 学的是 `score_cross(q, d) = f([q; d])`，可以在每一层注意力里逐项核对：

```text
支持 CUDA 12?     A=yes, B=yes
低于 16GB?        A=yes, B=no
可离线部署?        A=yes, B=unclear
硬约束全满足?      A=yes, B=no
```

这不是说 cross-encoder 天然会做符号逻辑，而是联合编码允许 query token 对 document token 做条件化匹配。

如果把 **[[colbert-retrieval|Late Interaction]]（如 [[colbert|ColBERT]]）** 放进来，三者其实落在同一根轴上——你愿意在多早的时候丢掉细粒度信息，去换可索引性？

```text
交互更早、更充分、更贵
  Cross-Encoder              联合编码，token 在 Transformer 各层充分交互
        |
  Late Interaction (ColBERT) 独立编码，保留 token vectors，检索时做 MaxSim
        |
  Bi-Encoder                 独立编码，每侧压成 single vector，只做一次 sim
交互更晚、更受限、更便宜
```

---

## 三、计算债：为什么不能让 cross-encoder 扫全库

Sentence-BERT 给过一个直观量级：在 10,000 个句子里找最相似句对，cross-encoder 逐对比较约需 5,000 万次推理，估算耗时约 65 小时；独立编码成向量后，相似度搜索降到秒级。

落到 RAG 线上查询，设语料文档数为 `N`，候选数为 `K`（`K << N`）：

- 全库 cross-encoder：每个 query 做 `N` 次联合前向；
- 两阶段系统：ANN / [[sparse-retrieval|lexical]] 找 `K` 个候选 + cross-encoder 做 `K` 次联合前向。

百万级知识库（`N = 1,000,000`）配 `K = 100`，仅配对计算量就缩减了 **10,000 倍**。而且 bi-encoder 把文档编码挪到了离线：文档更新时付一次编码成本，用户查询时只需编码 query 加 ANN 搜索。

---

## 四、召回上限：精排能改顺序，不能复活缺席者

设某个 query 真正需要的证据集合是 `R`，召回阶段交给 reranker 的候选集合是 `C_K`：

```text
Recall@K = |R ∩ C_K| / |R|
```

reranker 只能重排 `C_K` 里的文档。只要关键文档 `d*` 没进 `C_K`，下游无论多强都无从打分、无法进入 top-N、生成器更不可能读到。因此两阶段系统有一条硬性集合约束：

```text
最终 evidence recall@N <= 候选 evidence recall@K
```

### 一个容易误判的离线现象

假设加上 reranker 后，离线 `MRR` 从 `0.42` 飙升到 `0.68`，团队很容易判断“瓶颈已经从召回转移到生成”。但如果此时 `candidate recall@100` 只有 `0.75`，意味着四分之一的目标证据根本没参赛——`0.68` 只是接近了候选上限，不代表系统够好。

正确的分层诊断顺序必须是：

1. 目标证据进没进 candidate set？（`recall@K`）
2. 进去后排没排到 generator 可见位置？（`recall@N` / `MRR` / `nDCG`）
3. 看见后 generator 用没用上？（[[rag-evaluation|faithfulness]] / citation）

如果相关文档已经在 top-100 却被 reranker 从第 40 位打到第 80 位，修 reranker；如果从未进入 top-100，换再强的 reranker 也没用。

**那把 `K` 一直调大不就行了吗？** 不是免费午餐：`K` 增大时，候选召回通常上升，但 reranker 计算近似线性增长，难负例和近重复文档同步变多；如果送进 generator 的 `N` 也跟着涨，上下文噪声和延迟成本都会抬头。`K` 是漏检成本、精排预算和尾延迟之间的决策变量，不是越大越好的常数。

---

## 五、训练闭环：召回器找“可能对的”，精排器学“细微差别”

两阶段模型面对的数据分布完全不同，不能各自孤立训练完硬拼在一起：

- **召回器**面对 `1 positive vs millions of mostly obvious negatives`，职责是高覆盖缩小搜索空间，常用[[infonce-contrastive-learning|对比损失]]：
  ```text
  L_retriever = -log [ exp(s(q, d+)) / (exp(s(q, d+)) + sum_j exp(s(q, d_j-))) ]
  ```
- **Reranker** 面对召回器挑出的 `1 positive vs K highly confusing negatives`，职责是学细粒度判别。

如果拿随机文档训 reranker，比如对 query `“Python asyncio timeout 如何取消任务”` 配负例 `“法国葡萄酒产区介绍”`，模型只看主题就能赢。但线上真正的混淆候选是：

- `asyncio timeout` 示例，但没有取消 pending task；
- 取消 task 的示例，但针对的是 thread 而非 coroutine；
- 已被新版本弃用的旧 API。

因此，真正有价值的 **[[hard-negatives-mining|hard negatives]]** 必须来自实际召回器（尤其是“retriever 打高分但人工判不相关”的候选），让训练分布接上部署分布。

### 警惕上游偏差固化

两阶段一旦进入线上迭代，就会形成反馈闭环：

```text
retriever 当前偏好 -> 产生 top-K 与 hard negatives -> 训练 reranker 边界
       ^                                                      |
       +------------- 新日志再训练 retriever & reranker <------+
```

如果初始 retriever 系统性漏掉某类文档，这类文档既进不了 reranker，也很难在线上日志里成为正例，上游盲区会被一轮轮固化。打破闭环需要四个动作：

- 合并 BM25、dense、规则检索等多路候选，提高训练候选多样性；
- 针对未命中 slice 人工或程序化补正例；
- 用 teacher cross-encoder 蒸馏 retriever，同时保留独立的召回评测；
- 按实体、时间、语言、长文档、多跳查询分层监控 `recall@K`。

---

## 六、架构本质：把有限计算花在最值钱的 pair 上

两阶段系统不是妥协式拼装，而是清晰的计算预算分配：

- **便宜模型看全库**：追求别漏（[[hybrid-retrieval-rrf|hybrid retrieval]] 解决“谁有资格进场”）；
- **昂贵模型看小集**：追求别排错（cross-encoder 解决“进场后谁真正满足 query”）；
- **生成模型看更小集**：追求读懂并忠实作答。

两者之间的接口不只是一个 top-K 列表，而是一条硬性的性能上限。

---

## 延伸思考

每个 query 的难度天差地别——简单查询 top-10 已经足够，复杂多跳查询 top-500 仍可能漏证据。固定 `K` 本身是不是一种过早聚合？系统能否根据召回分数间隔、多路一致性或 query 类型，动态决定“要不要继续找”以及“给 reranker 分配多少计算预算”？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| Bi-Encoder | 双编码器 | 独立编码 query/document，产生可索引向量 |
| Cross-Encoder | 交叉编码器 | 联合编码 q-d pair，输出相关性分数 |
| Joint Encoding | 联合编码 | 两侧 token 在编码层中直接交互 |
| Candidate Set | 候选集 | 召回阶段交给 reranker 的 top-K 文档 |
| Recall Ceiling | 召回上限 | 下游输出受候选集合覆盖率硬约束 |
| Hard Negative | 难负例 | 与 query 很像但不满足真实相关条件的负样本 |
| Retrieve-then-Rerank | 先召回后精排 | 便宜全库搜索与昂贵局部判断的组合 |

## 延伸阅读

- Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*（EMNLP 2019）：对照原始 BERT 配对推理与双塔向量的计算量级差异。
- 沿“动态 K”继续推进：可以对照 **adaptive retrieval / dynamic top-k**（用置信度决定搜索预算）与 **[[self-rag|Self-RAG]]** 的 reflection token（动态决定是否需要外部证据），两者都在把固定管线改造成可决策动作。
