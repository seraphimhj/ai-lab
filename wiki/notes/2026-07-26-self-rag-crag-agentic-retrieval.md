# Self-RAG 与 CRAG：把检索从静态管道改成可纠错的动作

> 脉络：[[retrieval-augmented-generation|RAG]] / 检索主线 + [[agent-loop-taor|Agent]] / [[context-engineering|上下文工程]]主线——补齐从“怎么把候选排准”（[[splade|SPLADE]] / [[colbert|ColBERT]] / [[muvera-fde|MUVERA]]）到“何时检索、检索错了怎么办”的断层，并承接 [[2026-07-20-react-agent-error-compounding|07-20]] 的 Agent 误差复合。来源：Asai et al., *Self-RAG*（arXiv:2310.11511）；Yan et al., *Corrective Retrieval Augmented Generation (CRAG)*（arXiv:2401.15884）。

传统 RAG 最尴尬的翻车方式不是“没搜到”，而是“搜错了一篇高度相似的文档，然后模型拿着它自信满满地胡说”。检索错误不是普通噪声——一旦被拼进上下文，它立刻披上了“权威证据”的外衣，把模型原本的“不知道”升级成了“有理有据地答错”。

**[[self-rag|Self-RAG]] 和 CRAG 的核心变化，不只是多挂一个打分器，而是改写了控制流**：它们把“要不要检索、文档相不相关、答案有没有被证据撑住”变成显式判断，让检索从一次性的预处理管道，变成可以跳过、重做、降权和纠错的可控动作。

```text
传统 RAG：
  query -> 固定检索 top-k -> 全部拼进 prompt -> 生成
                |
                +-- 错文档也会披上“权威证据”的外衣

Self-RAG（生成内自反控制）：
  当前生成状态 -> 要检索吗? -> 检索 -> 相关吗? -> 生成一个片段
         ^                                       |
         +---------- 有支持吗? 有用吗? <---------+

CRAG（生成前检索纠错）：
  query -> 初次检索 -> 外置 evaluator
                         |
            +------------+------------+
            |            |            |
         Correct      Ambiguous     Incorrect
            |            |            |
         精炼文档      双路并用       丢弃并查 Web
            +------------+------------+
                         |
                       生成
```

---

## 一、真正的病灶：召回是候选生成，不是事实认证

Self-RAG 原论文一针见血地指出了静态 RAG 的问题：

> “However, indiscriminately retrieving and incorporating a fixed number of retrieved passages, regardless of whether retrieval is necessary, or passages are relevant, diminishes LM versatility or can lead to unhelpful response generation.”

不加区分地（indiscriminately）对每个问题固定取 top-k 塞进上下文，暗含了两个从未校验的前提：一、这个问题确实需要外部知识；二、向量空间里最像的文档就足以支撑答案。

前面讲的 SPLADE、ColBERT、MUVERA 优化的都是“把更相关的候选排前面”，但就算 Recall@k 拉满，也没回答另一个更关键的问题：

```text
retrieval relevance（检索相关性）: 文档和问题聊的是同一件事吗？
claim support（论断支持度）:       文档里的内容能推出这句回答吗？
```

一篇介绍乔布斯生平的文章，对“乔布斯哪年出生”高度相关；但如果截取出来的段落里压根没写出生年份，它对这个 claim 依然是“相关但不支持”。

---

## 二、Self-RAG：把检索与批评写进生成序列

Self-RAG 的做法是让模型在生成过程中交替输出 **reflection tokens（反思标记）** 与任务内容：

> “SELF-RAG retrieves on demand and generates outputs through an iterative process of generating reflection tokens and task outputs.”

注意别把 reflection token 理解成模型写给用户看的一段“我反思一下”。它是参与控制检索和解码的离散控制信号，把原本藏在工程代码里的 `if/else` 变成了模型可预测、可训练的控制变量（和 [[react-agent|ReAct]] 同构，只是 ReAct 插入的是通用[[tool-use|工具调用]]，Self-RAG 聚焦在 retrieval 与 evidence 上）：

```text
生成状态
  |
  +-- [Retrieve=No]  ----> 直接继续生成
  |
  +-- [Retrieve=Yes] ----> 取回文档 -> [ISREL] -> 生成内容片段 -> [ISSUP] + [ISUSE]
                                                                        |
                                                              继续 / 换证据 / 降权
```

### 为什么四个判断不能合成一个“confidence”？

把四种信号揉成一个总置信度，丢掉的是故障位置：

| 反思标记 | 真正问的事 | 失败时该触发什么动作 |
|---|---|---|
| `Retrieve` | 此刻是否需要外部知识 | 跳过检索或触发检索 |
| `ISREL` | 取回的段落与问题相关吗 | 丢弃或换文档 |
| `ISSUP` | 当前生成内容被该段落支持吗 | 改写 claim 或补证据 |
| `ISUSE` | 这段回答对用户任务有用吗 | 重组答案、补全遗漏 |

现实里完全可能出现 `ISREL=是、ISSUP=是、ISUSE=否`——比如用户问“这个报错怎么修”，模型引经据典讲了一段完全正确的原理史，事实没错但任务没完成。反过来，答案也可能非常“有用”，却越过了所引材料的证据边界。

### 压力测试：模型自己评自己，为什么会更可靠？

最直接的质疑是：“判断证据好坏的还是模型，原本就会犯错，多吐几个自评 token 凭什么更准？”

答案不是模型突然长出了“自知之明”。Self-RAG 在训练期先用独立的 critic 模型为数据标出反思信号，再训练 generator 学会预测这些标记；推理期再用多维反思分数参与候选排序（beam scoring）。它提供的是**可监督、可观测、可接入控制流的判断接口**，而不是 truth oracle：

```text
reflection token != truth oracle
reflection token == 可训练、可观测、可用于控制的判断接口
```

如果自评和生成同源共错，它依然会放过错误，只是把错误包得更有结构。

---

## 三、CRAG：在生成器外面加一道三态质检站

CRAG 不让生成模型一个人扛下所有控制，而是在 retriever 和 generator 之间塞进一个轻量的外置评估器（retrieval evaluator）：

> “A lightweight retrieval evaluator is designed to assess the overall quality of retrieved documents for a query, and different knowledge retrieval actions are triggered based on the confidence degree.”

它把初次召回的整批文档分成三种状态，分别触发不同动作：

- **Correct**（至少有高置信文档）：保留内部文档，但不是整篇硬塞，而是拆成更细的知识片段逐条评分过滤，再重组成精炼证据（knowledge refinement），剔除长文里的无关段落。
- **Incorrect**（全员低置信）：直接丢弃这批内部结果，转去 Web 搜索等外部知识源补救。
- **Ambiguous**（拿不准对错）：**拒绝武断（abstention）**，同时保留精炼后的内部知识和外部补检结果，走成本更高但更稳妥的双路策略。

顺便分清 **[[cross-encoder-reranking|reranker]]** 和 **CRAG evaluator** 的差别：

```text
reranker:        在现有候选里重排——“这批里谁最好？”
CRAG evaluator:  评估整批候选的可用性——“这批还能不能用？”
```

候选池整体跑偏时，reranker 只能矮子里拔将军；CRAG 的 `Incorrect` 分支允许系统承认“库里没捞到”，主动换知识源。这是从排序（ranking）跨到控制（control）的关键一步。

---

## 四、两道不同的保险丝，不是替代关系

| 维度 | Self-RAG | CRAG |
|---|---|---|
| 控制者 | 生成模型自身预测反思标记 | 外置轻量检索评估器 |
| 介入时点 | 生成过程中，按需多次 | 初次检索后、生成前 |
| 检查对象 | 检索必要性、相关性、claim 支持度、效用 | 整批检索质量与纠错路由 |
| 训练侵入性 | 较高，需专门训练反思行为 | 较低，可插拔挂在任意生成器前 |
| 典型风险 | 自评与生成同源共错 | 阈值失准、Web 来源质量不稳 |

把两者拼进同一条管线，正好堵住两个不同故障面，也接上了 07-20 的误差复合防线：

```text
query -> retriever -> [CRAG evaluator: 拦住坏证据进上下文]
                   -> generator
                   -> [Self-RAG ISSUP: 拦住答案越过证据边界]
                   -> answer
```

这和编程语言里的类型系统是同一个设计哲学：静态 RAG 相当于把不可信的外部输入直接强转成可信类型；evaluator 是边界校验；`Ambiguous` 就像 `Option` / `Result`——不许“不确定”悄悄伪装成确定值往下传。

---

## 五、工程落地：按四级成熟度渐进，别上来就复刻训练

实际业务里，没必要一开始就从头训一个 Self-RAG 模型，按四层往上搭更稳：

1. **Level 0 — 先把检索链变透明**：记录为什么触发检索、query 怎么改写、top-k 及各阶段分数、最终每个 claim 引用了哪个片段、哪些 claim 没有证据支撑。没有日志，加 evaluator 只是在黑箱上再套黑箱。
2. **Level 1 — 规则或小模型做门控**：先砍两类高收益问题——纯改写/格式转换这类压根不该检索的请求，以及实体错位、关键字段缺失的明显烂召回。
3. **Level 2 — 上三态路由，按业务损失定阈值**：高分精炼使用，低分换 query/索引/来源，中间态双路补检并显式表达不确定性。阈值别只看 evaluator 离线准确率——错答代价高的场景抬高 `Correct` 门槛，延迟敏感场景收紧 `Ambiguous` 的昂贵补检。
4. **Level 3 — 做 claim-level support 核验**：把生成的回答拆成可核验的独立 claim，逐条对证，把验收从“文档看着相关”推进到“每句话都没越过证据边界”。

**Agentic RAG 的分水岭只有一条：评价结果到底改不改变下一步控制流。** 只让模型在 prompt 里写一段“自我反思”而不改变动作，那只是装饰，不是纠错。

---

## 工程压力测试：当“可靠性”和“时效性”打架

假设内部知识库召回了一篇来源可靠但时间过期的旧文档，Web 搜索找回了一篇时间最新但来源可疑的新文档：

```text
内部文档：来源可靠，时间过期
Web 文档：时间最新，来源可疑
```

此时 CRAG 的 `Correct / Ambiguous / Incorrect` 单轴三态不够用了——相关性、时效性、来源可靠性被压成了一个分数。如果图省事做“加权求和”，就会重演 07-25 讨论过的老毛病：平均值把决定性的少数信号抹掉。你会把 evaluator 拆成哪几个独立维度？维度冲突时，应该由谁按什么规则拍板？

## 延伸思考

如果检索器、评估器和生成器都来自相近的预训练分布与对齐方式，它们很可能在同一个盲区里齐刷刷判错。一个闭环系统需要引入什么样的异质性，才能让 evaluator 真正扮演纠错者，而不是 generator 的回声筒？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| on-demand retrieval | 按需检索 | 由当前生成状态动态决定是否检索，而非固定 top-k |
| reflection token | 反思标记 | 表达检索需求、相关性、支持度、效用的离散控制标记 |
| retrieval evaluator | 检索评估器 | 位于召回后、生成前的轻量质检器，负责触发路由动作 |
| knowledge refinement | 知识精炼 | 把文档拆成细粒度片段评分、过滤并重组 |
| claim support | 论断支持度 | 证据是否足以推出回答中的具体陈述 |
| abstention | 拒绝武断 | 允许系统停在“不确定”态，触发更保守的双路策略 |

## 延伸阅读

- Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*（arXiv:2310.11511）——精读 reflection tokens 的训练与 inference-time beam scoring，看批评信号如何进入目标函数和候选排序。
- Yan et al., *Corrective Retrieval Augmented Generation*（arXiv:2401.15884）——精读 retrieval evaluator 与 triggered actions，对照看同一件事如何分别做成“模型内控制变量”与“模型外系统路由”。
