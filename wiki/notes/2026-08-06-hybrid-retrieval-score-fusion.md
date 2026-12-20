# BM25 的 12 分和 Dense 的 0.82，为什么不能直接相加？

> 脉络：[[retrieval-augmented-generation|RAG]] / 检索 / [[text-embedding|Embedding]] + 统一数学框架 + 端到端闭环。锚定 Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*（SIGIR 2009），承接[[2026-08-05-rag-evaluation-causal-decomposition|昨日 RAG 故障定位]]，将 [[hybrid-retrieval-rrf|RRF]] 放回今天的 [[sparse-retrieval|BM25]] + [[dense-passage-retrieval|dense]] hybrid retrieval 管线重读。

做混合检索时，同一个文档在两路召回里经常打出这样的分数：

```text
BM25 score       = 12.0
Dense similarity = 0.82
```

最容易踩的坑是觉得“反正都是相关性分数，直接相加或加权一下就行”。但混合检索真正的难题不是“同时跑 BM25 和向量检索”，而是：**两套分数没有共同单位，系统必须先决定相信谁、相信到什么程度**。Reciprocal Rank Fusion（RRF）用名次绕开了量纲问题，但代价是丢掉了分差和置信度。

```text
查询 q
  |
  +--> BM25 ----------> lexical score ----> rank_B
  |      字面匹配                             |
  |                                          +-->
  +--> Dense ---------> cosine/dot score --> rank_D
         语义匹配                             |
                                             v
                                      fusion rule
                                   /       |       \
                            score sum   normalized   RRF
                                |          score     rank
                                +-----------+---------+
                                            |
                                            v
                                      fused top-k
                                            |
                                            v
                                         reranker
                                            |
                                            v
                                         generator
```

---

## 一、看起来都是数字，却不是同一种物理量

`12.0 + 0.82` 在算术上合法，在语义上却像 `12 摄氏度 + 0.82 米`。三类常见分数的底层尺度完全不同：

- **BM25 score**：由查询词频、文档词频、逆文档频率和长度归一化算出，随查询长度、语料统计和实现参数变化，不是概率。
- **cosine similarity（余弦相似度）**：比较向量夹角；归一化后虽落在有限区间，但有效分布区间高度依赖 embedding 模型与语料。
- **dot product（点积）**：还受向量模长影响，与余弦相似度都不在同一几何尺度上。

更隐蔽的坑是 **min-max normalization**：把两路分数都压到 `[0, 1]` 并不等于完成了 **[[probability-calibration|score calibration（分数校准）]]**。min-max 只是把当前候选集的最大值映到 1、最小值映到 0，无法证明两路的 0.8 代表相同置信度；只要候选集里出现一条异常高分文档，其余文档的相对差异就会被整片压扁。

因此，写下 `alpha * dense + (1 - alpha) * BM25` 时必须反问：`alpha` 真的是“语义与字面的业务权重”，还是在暗中补偿两套分数任意的数值尺度？一旦换了 embedding 模型版本，原来的 `alpha` 往往立刻失效。融合不是排序后的小修小补，而是在给不同证据系统分配解释权。

---

## 二、RRF：不问考了多少分，只问排第几

**Reciprocal Rank Fusion（倒数排名融合，RRF）**的做法非常克制：它不试图把 BM25 的 12.0 翻译成 dense 的 0.82，也不声称在估计真实相关概率，而是只保留每一路最稳定、最可比较的信息——**顺序**。

公式为：

```text
RRF(d) = sum over retrievers i of 1 / (k + rank_i(d))
```

- `rank_i(d)`：文档 `d` 在第 `i` 路检索中的名次；
- `k`：平滑常数，控制榜首相对后续名次有多大优势；
- 未进入某一路候选集的文档，该路贡献记为 0。

注意这里的 *reciprocal* 是数学上的“倒数”而非“互惠”：`rank = 1` 对应 `1 / (k + 1)`，名次越靠后，权重按倒数衰减。

把两路检索器想象成两个评分标准不同的评委——一个打百分制，一个打五星制。直接加原始分会让量纲大的评委独占话语权；RRF 要求每人只交名次表，按名次投票：

```text
BM25 榜： A, B, C, ...
Dense榜： C, A, D, ...

A、C：两边都靠前 -> 获得两份强支持
B   ：只在 BM25 靠前 -> 保住字面匹配的少数信号
D   ：只在 Dense 靠前 -> 保住语义匹配的补充信号
```

RRF 的鲁棒性正来自这里：只要各路内部名次不变，无论原始分数怎么缩放、平移、变形，融合结果都完全不变。这和集成学习里的 ensemble voting 是同一个形状——当基模型的 logit 未校准到同一尺度时，聚合偏序比硬加原始分更稳健。

---

## 三、实体查询 vs 自然语言查询：互补的真实样子

看一个典型查询：

```text
“ACME-XG42 逆变器故障码 E17”
```

两路检索器的榜单往往长这样：

```text
BM25
1. ACME-XG42 手册：E17 温度传感器异常
2. ACME-XG42 安装指南
3. ACME-XG41 故障码表

Dense
1. 光伏逆变器常见温度故障排查
2. 传感器断路诊断流程
3. ACME-XG42 手册：E17 温度传感器异常
```

BM25 死死抓住型号与故障码这类低频、高信息 token；dense 抓住“逆变器—温度—传感器—排查”的语义同构。真正包含答案的文档在两边都靠前，RRF 把这种跨系统一致性放大成强信号。

但如果用户换成口语描述：

```text
“设备一热就停机，面板提示传感器异常，怎么排查？”
```

没有精确型号和错误码时，dense 的同义匹配价值上升；面对精确工单号、药品名或 API symbol 时，BM25 的 exact match 价值更高。最优融合权重本身依赖查询特征：

```text
查询特征
  |
  +--> 专名/编号/代码多 ----> lexical 倾向更强
  +--> 描述性自然语言 ------> semantic 倾向更强
  +--> 两者兼有 ------------> 保持互补，交给 reranker 精排
```

融合的价值不在“平均两套答案”，而在让两类互补证据都有机会进入后续判断。

---

## 四、RRF 的代价与边界

只看名次的代价是**丢失分差和置信间隔**。下面两种榜单在 RRF 眼里一模一样：

```text
情形 A：第 1 名与第 2 名分数几乎相同（险胜）
情形 B：第 1 名远高于第 2 名，其余全是噪声（碾压）
```

把四类融合方法的假设与风险摆在一起，取舍一目了然：

| 方法 | 保留什么 | 依赖什么假设 | 主要风险 |
|---|---|---|---|
| 原始分数加权 | 名次 + 分差 | 各路分数天然可比 | 量纲支配结果 |
| 归一化后加权 | 名次 + 候选集内相对分差 | 归一化后尺度近似可比 | 对候选集和异常值敏感 |
| RRF | 名次 | 各路内部排序有信息 | 丢掉置信间隔 |
| 学习融合 / reranker | 查询、文档及多路特征 | 有代表性的监督数据 | 过拟合与分布漂移 |

### 两个常见误区

1. **“有 [[cross-encoder-reranking|cross-encoder reranker]] 了，干嘛还要融合？”**
   reranker 只能重排有限候选集，不能复活**从未进入候选集**的文档。融合首先承担的是候选覆盖职责：
   ```text
   召回 / 融合：宁可多带几个有希望的候选，控制漏检
   reranker   ：在有限候选里做昂贵精排，控制误排
   ```
   如果 BM25 top-k 与 dense top-k 在融合前就截得太浅，RRF 再优雅也只是在给两个残缺榜单投票。结合昨日的 RAG 故障定位：先测各路和并集的 [[rag-evaluation|evidence recall]]，再评融合后的 [[benchmark-evaluation|nDCG/MRR]]，最后看生成答案。

2. **“两路都排第一，肯定是对的。”**
   如果同一份错误知识库被 BM25 和 dense 同时索引，两路一致赞成只代表**检索器共识**，不代表世界真相。RRF 修的是跨分数尺度，不修语料错误、候选缺失和生成器不会用证据。

---

## 五、把融合放回端到端验证

调融合时，最怕只报一个总体平均分。建议按五层做分层验证：

```text
第一层：单路召回   -> BM25 evidence recall@k、Dense evidence recall@k
第二层：候选互补   -> union recall@k、两路重合率、仅 BM25 / 仅 Dense 命中的关键证据比例
第三层：融合排序   -> fused MRR / nDCG（按 query slice 分层）
第四层：精排与生成 -> reranker 是否保住关键证据、generator 有效召回与忠实度
第五层：线上漂移   -> 新实体/长尾编号是否推高 lexical 权重；口语查询是否推高 semantic 贡献
```

评测集至少按五类 **query slice** 切开：

- 精确实体、型号、错误码；
- 同义改写、口语描述；
- 多约束组合查询；
- 时间敏感或版本敏感查询；
- 需要多跳证据的查询。

否则，总体平均分最优的融合规则，很可能正在系统性牺牲业务里最关键的长尾实体。

---

## 延伸思考

既然查询类型决定了该更信 lexical 还是 semantic，而查询类型本身又需要模型来预测，那么引入“动态融合器”是不是等于引入了一个会漂移、会误判的新路由器？你会如何设计实验，证明动态融合的收益大于新增的路由错误？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| hybrid retrieval | 混合检索 | 联合使用字面与语义等异构召回器 |
| lexical retrieval | 词法检索 | 依赖词项匹配与语料统计的召回（如 BM25） |
| dense retrieval | 稠密检索 | 用稠密向量做语义召回 |
| score calibration | 分数校准 | 让数值对应可跨系统解释的置信含义 |
| Reciprocal Rank Fusion | 倒数排名融合 | 将各路名次转为倒数权重后求和 |
| reranker | 重排序器 | 对有限候选集做更昂贵、更细的相关性判断 |
| union recall | 并集召回率 | 多路候选合并后覆盖关键证据的比例 |
| query slice | 查询切片 | 按实体、改写、多跳等属性划分的评测子集 |

## 延伸阅读

- Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*（SIGIR 2009）：重点读 RRF 定义与不同融合方法的对照实验。https://doi.org/10.1145/1571941.1572114
- Nogueira & Cho, *Passage Re-ranking with [[bert|BERT]]*：接着看为什么融合之后仍需要 cross-encoder，以及“召回覆盖”和“精排准确”如何分工。https://arxiv.org/abs/1901.04085
