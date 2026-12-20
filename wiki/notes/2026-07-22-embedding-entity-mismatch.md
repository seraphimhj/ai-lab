# Embedding 为什么会认错实体？

> 脉络：[[retrieval-augmented-generation|RAG]] / 检索 / [[text-embedding|Embedding]] 主线——专名、型号、数字这类低频高信息 token 在 dense 单向量检索里为什么容易丢，以及如何从词表、匹配、训练三处补回来。

做 RAG 检索时，几乎每个人都遇过这种抓狂的 case：用户问 `A 公司 2025 年营收是多少？`，库里有两篇文档：

- D1：`B 公司发布 2025 年财报，全年营收……`
- D2：`A 公司发布 2024 年财报，全年营收……`

结果 dense embedding 经常把 D1 排在 D2 前面，甚至稳居 top-1。直觉会让人骂一句“模型连 A 和 B 都分不清”，但根因通常不是模型不认识这两个名字，而是**系统把整段文本压成一个相似度分数时，话题相似压过了身份差异**。要修这个问题，hybrid exact-match、[[colbert-retrieval|late interaction]] 和 entity-aware [[hard-negatives-mining|hard negatives]] 分别从词表层、匹配层和训练目标层把身份信号补回来。

```text
输入文本
  |
  +-> tokenizer / encoder --------> 实体信号是否已被上下文稀释？
  +-> pooling 成单向量 -----------> 一个点能否同时保存话题、实体、数字、关系？
  +-> cosine / dot-product 排序 --> 训练是否教过模型：只换实体就必须降分？

三条补救路径
  +-> 稀疏 exact-match：在词表层保住字面身份
  +-> late interaction：在匹配层保住 token 级对齐
  +-> entity-aware hard negatives：在训练层改写相似性边界
```

---

## 一、模型错的不是“语义”，而是“检索任务里的相关性”

回到上面 D1 和 D2 的例子。如果问人“哪篇话题更像”，D1 和查询几乎全中——公司、2025、财报、营收都对得上，只错了一个名字。这暴露了两个常被混为一谈的概念：

- **semantic similarity（语义相似）**：两段话聊的是不是一类事。
- **retrieval relevance（检索相关性）**：这段话能不能回答这个具体查询。

通用 dense embedding 往往是按前者训出来的，上线后却被拿来做后者。模型给 D1 打高分，未必是它没看见 A 和 B 不同，而是训练目标告诉它：共享“2025 年公司财报营收”这个大主题，比专名变化更值钱。

### 别把锅全甩给 mean pooling

圈里常见的解释是“mean pooling 把实体 token 平均掉了”。这话只对了一半：

- 不是所有 dense encoder 都用 mean pooling，很多模型取 `[CLS]` 或做 learned pooling；
- 就算用 mean pooling，也不是把原始 token 机械等权相加——经过多层 self-attention 后，每个 token 的 contextual embedding 里早就混进了整句信息。

更准确的根因叫 **single-vector bottleneck（单向量瓶颈）**：系统硬性要求模型把话题、实体、时间、数字、关系这些可能互相冲突的信号，全压进一个固定维度的点里，再用一个全局内积或余弦相似度排序。训练时哪个信号更能降 loss，哪个就抢占了这个点的主导方向。

问题可能出现在编码链的任意一环：

```text
tokenization -> contextual encoding -> pooling -> similarity objective
     |                 |               |              |
实体被切碎       实体受上下文稀释    压缩时竞争     loss 不惩罚换实体
```

还要注意一点：**“只换一个实体，向量就该大幅拉开”并不永远成立。** 如果是做新闻聚类，`A 公司收购 C 公司` 和 `B 公司收购 C 公司` 靠近反而是合理的；但如果是做问答检索“A 公司收购了谁”，它们就必须拉开。排查 entity mismatch 的第一步，不是嫌模型不够大，而是确认：**在你的业务里，实体变化到底属于该忽略的扰动，还是必须翻转答案的边界？**

---

## 二、实体信号是怎么一路失去话语权的

把查询简化成 `A 公司 营收`。模型学出的空间里，往往有一根很强的“公司财务/营收”主方向，外加一根很弱的“A 公司身份”方向。候选 `B 公司 营收` 和查询共享那根强方向，只在弱方向上有差异，最终 cosine similarity 依然高得危险。

身份方向之所以弱，通常由五个因素叠加造成：

1. **训练频率不对称**：“财报”“营收”这类高频关系词在海量样本里反复提供稳定梯度；长尾专名和型号出现次数少得多。
2. **负例太容易**：如果训练里的负例都是体育新闻、娱乐八卦，模型只要学会区分话题就能把 loss 降到底，根本没必要学怎么区分同行公司。
3. **池化与归一化压缩**：多个局部信号共用一个向量、一个总分，局部差异没有独立的匹配通道。
4. **标注口径含混**：通用语义相似数据集里，换个实体的两个句子常被标成“高度相似”，和问答检索的要求正好相反。
5. **ANN 索引只是忠实执行几何**：近似最近邻检索会带来召回误差，但它不会凭空制造实体盲区——它只是忠实返回 embedding 空间里本来就挤在一起的点。

---

## 三、修法一：hybrid exact-match，在词表层保住身份

[[hybrid-retrieval-rrf|Hybrid retrieval]]（混合检索）最直接，同时算两路分数再融合：

```text
final_score = alpha * dense_score + beta * sparse_score
```

两路各司其职：

- **dense score**：兜住同义改写、语义近邻和表达变化；
- **sparse score**：钉住专名、型号、代码、数字这类字面锚点。

[[sparse-retrieval|BM25]] 直接靠词项重合打分；[[splade|SPLADE]] 则是把上下文语义投回词表空间——哪怕原文没出现某个词，模型也可能点亮相关词项，但结果仍是可走倒排索引的稀疏表示。两者都是在 dense 单向量之外，单独开出一条“身份通道”：

```text
单向量语义通道 ------------------+
                                  +-> 分数融合 -> 排序
词项 / exact-match 身份通道 ------+
```

它不强迫 dense 向量扛下所有责任，而是在排序层显式引入一条归纳偏置：某些字面重合不只是表面相似，而是相关性的硬条件。

**明显短板**：遇到别名、缩写、旧名、音译、拼写错误（比如 `IBM` 和 `International Business Machines`、`GPT-4o` 和常见误写、中英文混用），纯 exact-match 会漏召回。这也是为什么要做 hybrid 而不是退回纯 BM25，并且实战中常需要配合实体规范化或别名表。

**优先适用场景**：商品型号、公司名、人名、药名、错误码、合同编号，以及任何“差一个字符就是另一个对象”的语料。成本最低、可解释性最强，通常是第一选择。

---

## 四、修法二：late interaction，把交互推迟到 token 级

Dense [[dense-passage-retrieval|bi-encoder]] 的压缩发生得太早：

```text
Dense single-vector:
  所有 token -> 先压成一个点 -> 再算 sim(q, d)

Late interaction (ColBERT):
  所有 token -> 分别保留 -> 检索时逐 token 匹配 -> 再汇总
```

[[colbert|ColBERT]] 类 late interaction（后期交互）模型为 query 和 document 保留多个 token 向量，检索时用 MaxSim 打分：对 query 里的每个 token，去文档的所有 token 里找最相似的那一个，最后把这些最高分加起来：

```text
score(q, d) = sum_i max_j sim(q_i, d_j)
```

这样一来，查询里的实体 token 不用先和“营收、年份、公司”熔成一个点，它可以单独去问文档：**里面到底有没有一个 token 能和我这个实体对得上？** 实体、型号和数字因此拿到了独立影响总分的一票。

**代价也很实在**：

- 每篇文档要存整套 token 向量，存储开销成倍上升；
- 检索和[[cross-encoder-reranking|重排]]比单向量 MIPS 复杂得多；
- MaxSim 仍不是完整 cross-encoder，没有在 query 和 document 之间重跑全量 self-attention，对复杂关系约束依然有限；
- 如果 tokenizer 把罕见实体切得太碎，实体信号还是会发散。

因此工程上通常把它放在精排或高精度召回层，而不是无脑替换全库单向量索引。

---

## 五、修法三：entity-aware hard negatives，让“换实体”真正产生梯度

对比一下训练里的两种负例（假设 query 是 `A 公司 2025 年营收`，正例是 `A 公司 2025 年财报`）：

- **easy negative**：某场足球比赛报道；
- **entity-hard negative**：`B 公司 2025 年财报`。

只用 easy negative 时，模型靠区分“财报 vs 足球”就能把 loss 降得很漂亮，毫无动力分辨 A 和 B。换上 entity-aware hard negative（实体感知难负例）后，话题、句式、年份、关系全被控制住了，**唯一能用来区分正负的只剩实体身份**。此时 [[infonce-contrastive-learning|InfoNCE]] / softmax 对比损失才会把梯度精准压到薄弱处：

```text
希望：score(query, A-company-doc) > score(query, B-company-doc)
```

这本质上就是实验设计里的控制变量：把捷径全堵死，模型才不得不学真正决定答案的特征。

### 四种构造难负例的常用路子

1. **实体替换**：句法和关系不动，把主体或客体换成同类型实体。
2. **同槽位挖掘**：从同行业公司、同系列型号、同姓人名里找近邻。
3. **当前模型挖掘**：拉出线上 dense 模型排得很靠前、但实体不匹配的结果，再经规则或标注过滤。
4. **关系约束**：不只要求实体同类型，关系上下文也要对齐（比如两篇都在聊营收，而不是一篇聊营收、一篇聊创始人）。

### 最危险的坑：false negative

如果 `B 公司 2025 年财报` 里恰好提到了竞争对手 A 公司的营收，或者查询本身允许同类对比答案，那这条“难负例”其实是正例。把假负例喂进对比学习，模型会被教坏去排斥真正相关的文档。所以难负例不是越难越好，底线是：**在业务相关性定义下确实为负，同时尽量堵死实体之外的捷径。**

---

## 六、怎么诊断与组合：三条路是三个拦截点

| 观察到的错误 | 先查什么 | 优先修法 | 原因 |
|---|---|---|---|
| 专名、型号、错误码常被相近主题覆盖 | 字面命中能否区分答案 | BM25 / SPLADE hybrid | 最快补回身份锚点 |
| 长查询里多个实体与属性要分别对齐 | 单向量是否过早压缩 | late interaction | 每个 query token 有独立匹配机会 |
| 模型总把同行、同类产品互相混淆 | 训练负例是否只区分了话题 | entity-aware hard negatives | 迫使模型学“换实体即负” |
| 别名、缩写、音译导致漏召回 | 实体规范化是否缺失 | alias normalization + hybrid | 纯 exact-match 跨不过别名 |
| 精排能纠偏，但召回压根没捞到正确文档 | top-k 候选中是否有正确答案 | 改召回，不只改 reranker | 精排救不回未召回的文档 |

三种方法改的是不同环节——候选从哪来、分数怎么算、模型学什么——可以叠加而不是三选一。一套务实的线上架构通常是：

```text
query
  |
  +-> dense retrieval --------+
  |                            |
  +-> sparse retrieval -------+-> union / fusion
                                   |
                                   +-> token-level or cross-encoder rerank
                                   |
                                   +-> answer generation
```

同时把线上捕获的实体混淆 case 清洗后回流成 entity-aware hard negatives，定期微调 dense 模型，形成闭环。

---

## 七、更深一层：本质是“不变量”定义错了

Embedding 训练一直在隐式回答一个问题：**输入怎么变，文本仍算“相同”？怎么变，必须分开？**

图像对比学习里，裁剪和颜色抖动被定义成不改变身份的数据增强（augmentation）。检索里，同义改写通常也该保持相关性，但实体替换不行：

- `A 公司收入` -> `A 企业营收`：字面变了，对象没变，应该靠近；
- `A 公司收入` -> `B 公司收入`：字面几乎没变，对象变了，在实体检索里必须拉开。

表面改动更小，任务含义却翻转了——这就是 entity mismatch 难学的原因：语言模型天生擅长抓大面积共享语义，而业务相关性偏偏由一个很短的 token 一锤定音。

从因果推断的视角看，entity-aware hard negative 就是一个最小干预实验：

```text
原样本：entity=A, context=C -> relevant
干预后：entity=B, context=C -> irrelevant
```

只换实体、固定上下文 C，如果模型打分纹丝不动，就说明它依赖的是背景 C 而不是决定答案的实体。这比盯着 attention 热力图猜模型“看了哪里”直接得多——你测的是“改哪里会让结论翻转”。

因此，遇到实体错认，**别第一时间盲目换更大的 embedding 模型**，按这个顺序动手更稳：

1. 明确业务上哪些实体变化必须翻转相关性；
2. 建一个 entity-swap 切片评测集；
3. 查清正确答案是在召回阶段就丢了，还是进候选后被排序压低了；
4. 在对应环节上 sparse 身份通道、token 级交互或实体难负例；
5. 同时验收整体召回和 entity-swap 切片，确认没顾此失彼。

---

## 延伸思考

同一个实体，在问答检索里是硬边界，在主题聚类里又可能该被忽略。那我们还能指望一个固定的通用 embedding 空间同时服务问答、聚类、推荐和去重吗？还是说，“相似性”本来就必须由任务条件化？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| semantic similarity | 语义相似 | 两段文本谈论的话题或内容接近 |
| retrieval relevance | 检索相关性 | 文档能否满足具体查询的需求 |
| single-vector bottleneck | 单向量瓶颈 | 多种可能冲突的信号被压进一个向量和一个总分 |
| exact match | 精确字面匹配 | 靠实体、型号等词项重合保住身份 |
| hybrid retrieval | 混合检索 | 融合 dense 与 sparse 两路检索结果 |
| late interaction | 后期交互 | 保留 token 向量，到检索时才逐 token 匹配 |
| MaxSim | 最大相似度聚合 | 每个查询 token 找文档中最相似 token 后求和 |
| entity-aware hard negative | 实体感知难负例 | 话题、句式高度相似但关键实体不同的负样本 |
| false negative | 假负例 | 被标成负例、实际却相关的文档 |
| invariance | 不变量 | 哪些输入变化不应改变模型判断 |

## 延伸阅读

下一篇最值得接着看 **ColBERT 的 MaxSim 与 [[muvera-fde|MUVERA]] 的 Fixed Dimensional Encoding**：多向量保留 token 信号能救实体，但存储账有多贵？MUVERA 又是如何把多向量检索近似编译回固定维单向量，同时尽量保住 late interaction 优势的？

参考入口：

- Khattab & Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* (2020)
- Formal et al., *SPLADE v2: Sparse Lexical and Expansion Model for Information Retrieval* (2021)
- Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020)
