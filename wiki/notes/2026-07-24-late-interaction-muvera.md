# Late Interaction 与 MUVERA：交互究竟该发生在哪一步？

> 脉络：[[retrieval-augmented-generation|RAG]] / 检索 / [[text-embedding|Embedding]] 主线——补齐 dense、sparse 之外的第三条召回路，把 [[2026-07-15-splade-learned-sparse-retrieval|07-15]] [[splade|SPLADE]] 的“表示放哪”推进到“query 和 document 何时真正见面”。

做检索架构选型时，两边都是极端：dense [[dense-passage-retrieval|bi-encoder]] 离线把每篇文档压成一个向量，线上毫秒级扫百万库，但一碰专名、数字、否定词就容易翻车；[[cross-encoder-reranking|cross-encoder]] 把 query 和文档拼在一起过整套 [[transformer-architecture|Transformer]]，精度拉满，却根本没法扫全库。

**[[colbert|ColBERT]] 在中间劈出第三条路：编码照样各自独立，但不急着压成单点，而是保留逐 token 向量，等到检索打分时再做 [[colbert-retrieval|MaxSim]] 交互；[[muvera-fde|MUVERA]] 则进一步把这种昂贵的多向量相似度近似“编译”成单个固定维向量的内积（FDE），让工业界现成的 MIPS 索引重新跑起来。**

```text
原始文本
   |
   +-- Dense bi-encoder ------> 先聚合成单向量 ------> q dot d
   |
   +-- SPLADE ---------------> 投到词表稀疏维度 ----> 倒排 / 稀疏点积
   |
   +-- ColBERT --------------> 保留 token 向量 ------> sum(MaxSim)
                                      |
                                      +-- MUVERA FDE --> 近似单向量内积 --> MIPS 粗召回
                                                            |
                                                            +--> 精确 ColBERT 重排
```

真正决定检索架构的轴，不是“稀疏还是稠密”，而是：**query 和 document 的细粒度交互，被安排在了链条的哪一步？**

---

## 一、Dense bi-encoder 的硬伤：不可逆的“提前结算”

Dense bi-encoder 的快，来自一笔提前结算：文档离线编码成一个固定维向量存进 ANN 索引，线上来 query 只算一次 query 向量，做近邻搜索即可。

代价也藏在“提前”二字里。编码文档时，模型完全不知道未来用户会问什么，只能把实体、动作、时间、否定、数字全揉进同一个点。拿“苹果公司 2025 年在中国区的营收下降”为例，当 query 只改了一个词变成“微软公司 2025 年在中国区的营收下降”，单向量接口只能比整体方向，没法逐项核对“微软公司到底有没有被文档里的某个 token 支撑”。

这不是把 mean pooling 换成 `[CLS]` 或 learned pooling 就能根治的问题。**只要接口是单向量，无数局部约束就必须挤进同一个有限表示里**——信息一旦过早聚合，就再也拆不回来了。

---

## 二、ColBERT：独立编码，但把交互推迟到 token 级

ColBERT 的论文摘要把核心设计讲得很干脆：

> “ColBERT independently encodes the query and the document using [[bert|BERT]], and then employs a cheap yet powerful interaction step that models their fine-grained similarity.”

它引入两个核心机制：

- **Late interaction（后期交互）**：query 和 document 依然各自独立过 BERT（文档照样可以离线算好），只是不立刻池化成单向量，把交互推迟到打分阶段。
- **MaxSim（最大相似匹配）**：设 query 的 token 向量集合为 $Q$，document 的 token 向量集合为 $D$。对每个 query token，去文档所有 token 里找最相似的一个，再把所有最佳匹配分加起来：

```text
S(Q, D) = sum over q_i in Q [ max over d_j in D (q_i dot d_j) ]
```

Dense 的逻辑是“先把两段话各自写成一句总评，再比总评”；ColBERT 的逻辑是“把 query 拆成一份检查清单，让每一项自己去文档里找最强证据”：

```text
query token              document 中的最佳匹配
-----------              ---------------------
苹果公司      ---------> 苹果公司
2025          ---------> 2025 年
中国区        ---------> 中国市场
营收          ---------> 收入
下降          ---------> 下滑

总分 = 每行最佳匹配分数之和
```

注意别把“late”误解成“最后才跑神经网络”。BERT 编码仍是独立发生的，推迟的只是 **cross-document interaction**——比 cross-encoder 早（不用把 query 和每篇文档拼起来重跑 Transformer），又比 bi-encoder 晚（没在编码后立刻池化）。

### 一个手算对比与随之而来的账单

假设 query 有三个检查项 `Q = [公司实体, 营收, 下降]`。候选 A 讲对了公司，候选 B 讲错了公司，但两篇都在聊“营收下降”。单向量模式下，整体话题相似度极近，分数可能黏在一起：

```text
Dense:
  score(A) = 0.89
  score(B) = 0.87
```

换到 ColBERT，局部分数摊开后，决定性的实体信号有了自己独立的一票：

```text
                 公司实体   营收   下降    sum
候选 A 最佳匹配     0.95     0.91   0.90   2.76
候选 B 最佳匹配     0.18     0.94   0.92   2.04
```

但推迟聚合不是免费的：

1. **存储与计算账**：query 有 $m$ 个向量、文档有 $n$ 个向量，朴素打分要算 $m \times n$ 次点积；索引存的不再是“一篇文档一个点”，而是“一篇文档一组点”。
2. **结构性盲区**：MaxSim 只管每个 query token 能不能在文档某处找到最佳匹配，不管这些局部证据在文档里是不是拼成同一个命题。如果一篇垃圾文档在不同段落散落着 query 的所有关键词，却讲的是完全不相干的关系，MaxSim 依然可能给高分。所以 ColBERT 适合召回或初排，涉及复杂否定、跨句推理时，后面仍常接 cross-encoder 或 LLM 重排。

---

## 三、MUVERA：把多向量相似度“编译”回单向量 MIPS

ColBERT 准归准，多向量索引运维起来比普通单向量 ANN 麻烦得多。MUVERA（NeurIPS 2024）瞄准的正是这个工程痛点：

> “MUVERA asymmetrically generates Fixed Dimensional Encodings (FDEs) of queries and documents, whose inner product approximates multi-vector similarity.”

它的目标很明确：构造一对非对称编码函数 $F_q$ 和 $F_d$，把变长的多向量集合编译成定长的单个向量 **FDE（Fixed Dimensional Encoding）**，让两者的内积直接逼近原始的 ColBERT / Chamfer 相似度：

```text
ColBERT / Chamfer score(Q, D)
    = sum_i max_j (q_i dot d_j)
    ~= Fq(Q) dot Fd(D)
```

一旦成立，文档侧的 $F_d(D)$ 就可以直接丢进成熟的 **MIPS（Maximum Inner Product Search）** 单向量索引里粗召回，再只对 Top-K 候选算精确 MaxSim。

### 它和普通 pooling 差在哪？

MUVERA 的直觉可以拆成四步：

1. **随机空间分桶**：用随机哈希/空间分区把向量空间切成若干桶，语义相近的 token 向量大概率掉进同一个桶。
2. **文档侧按桶聚合**：把落入每个桶的文档 token 向量聚合进固定槽位，空桶按规则补齐。
3. **查询侧非对称编码**：query 和 document 不能用同一种平均法，因为 $\max$ 本身是不对称的非线性运算，必须用与 MaxSim 目标相配的非对称编码。
4. **拼接与降维**：把各桶槽位拼成长向量，再用随机投影降维，并做多次独立分区来压低哈希碰撞误差。

```text
多向量集合
   |
   +--> 随机空间分桶 --> 每桶聚合/补位 --> 拼接 --> 随机投影 --> FDE 单向量
                                                                  |
                                                                  +--> MIPS 索引
```

这里最容易产生一个反驳：**“最后又压成一个向量，岂不是把 ColBERT 刚保住的 token 信息又压没了？”**

区别在**压缩目标**：

```text
Dense pooling:  优化一个通用语义点，指望 q dot d 直接等于相关性
MUVERA FDE:     优化一个代理数据结构，只要求 Fq dot Fd 逼近原 MaxSim
```

这叫 **similarity-preserving compilation（保相似度的编译）**——FDE 保留的不是 token 原貌，而是“将来算 MaxSim 时够用的统计骨架”（换一种相似度函数，编码就得重写）。而且工程上并不指望 FDE 直接出最终排序，只拿它做粗召回，后面依然接精确 MaxSim 重排。因此验收 MUVERA 看的是 **recall@K**（好文档进没进候选集），而不是代理分数的绝对误差。

---

## 四、把几条召回路放到同一根轴上

| 方法 | 文档表示 | 交互发生处 | 擅长保留 | 主要账单 |
|---|---|---|---|---|
| Dense bi-encoder | 1 个稠密向量 | 编码后单次点积 | 整体语义 | 局部约束被聚合丢失 |
| SPLADE | 词表维稀疏向量 | 稀疏点积 / 倒排索引 | exact match + 语义扩展 | 词表绑定、索引膨胀 |
| ColBERT | 每 token 1 个向量 | 检索时 MaxSim | 实体与局部证据 | 存储与多向量计算 |
| MUVERA | FDE 代理 + 原多向量 | MIPS 粗召回 + 精打分 | 绝大部分 MaxSim 排序 | 近似误差与双份表示 |
| Cross-encoder | query-doc 联合序列 | Transformer 内部全交互 | 复杂关系与组合语义 | 无法全库逐篇扫描 |

注意别把 MUVERA 当成和 ColBERT 竞争的第四种 encoder，它们处在上下两层：

- **ColBERT** = 表示模型 + 精确打分函数；
- **MUVERA** = 为这类多向量打分函数设计的代理索引 / 检索算法。

落地到 RAG 管线里，典型组合是这样的：

```text
query
  |
  +--> ColBERT query token vectors
             |
             +--> Fq(Q) --> MIPS 找 Top-K 候选
                              |
                              +--> 原 ColBERT MaxSim 重排
                                              |
                                              +--> 可选 cross-encoder / LLM
```

### 一个跨域同构：数据库的延迟物化

这套取舍和数据库查询优化里的 **late materialization（延迟物化）** 是同一个结构：过早把多列拼成完整行记录，后续算子简单但白白搬运大量无用列；保留分列存储到真正过滤后再物化，保住了选择性，但执行器更复杂。

```text
越早聚合 --> 接口简单、规模便宜、局部信息不可逆
越晚聚合 --> 信息丰富、决策更准、存储与计算更贵
```

MUVERA 就像在中间加了一层专门服务检索的“物化视图”：不恢复全部交互，但提前算好一个足以高效筛候选的代理结构。

---

## 延伸思考

MaxSim 保住了每个 query token 的“最佳局部证据”，却几乎不检查这些证据在文档里是否构成正确的组合关系。如果下一代检索器要同时守住实体级精确匹配和关系级组合约束，它应该把什么推迟到检索时算，又必须把什么提前算进索引？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| bi-encoder | 双编码器 | query 与 document 独立编码，便于离线建库 |
| late interaction | 后期交互 | 独立编码后保留多向量，到打分阶段才逐 token 交互 |
| MaxSim | 最大相似匹配 | 每个 query token 找文档中最佳 token 匹配后求和 |
| Chamfer similarity | Chamfer 相似度 | 集合间逐元素找最佳匹配再聚合；MUVERA 的近似目标 |
| FDE | 固定维编码 | 用单向量内积近似多向量相似度的代理编码 |
| MIPS | 最大内积搜索 | 可直接复用成熟 ANN 索引的候选检索范式 |
| reranking | 重排序 | 对粗召回的少量候选启用更贵、更准的打分器 |

## 延伸阅读与来源

- Khattab & Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*（arXiv:2004.12832）——重点看第 3 节架构与 MaxSim。
- Dhulipala et al., *MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings*（arXiv:2405.19504，NeurIPS 2024）——重点看第 2 节 FDE 构造，带着一个问题读：query 和 document 编码为何必须非对称。
- 下一篇自然衔接：**把“逐 token MaxSim”和“slice-based evaluation”对照看**——编码端和评测端为什么都会被过早平均伤害。
