# 同一段系统提示词，为什么还要算一千遍？——Prefix Caching 与共享上下文的复用边界

> 脉络：推理系统 + [[agent-loop-taor|Agent]] / [[context-engineering|上下文工程]] + 端到端闭环。承接 [[2026-07-14-kv-cache-paged-attention|07-14]] 的“单请求 [[kv-cache-paged-attention|KV cache]]”，推进到“跨请求复用”：上下文越写越长，不只改变模型行为，也在直接改写 serving 的算力账与调度方式。

一个企业级 Agent 每次请求动辄带上 3K token 系统规则、5K token 工具 schema、10K token 领域手册，外加 2K token 的用户问题。一百个请求进来，如果各自独立算一遍 prefill，系统要处理 2,000K input tokens——其中 90% 是完全一模一样的内容。

**[[prefix-caching|Prefix caching]]** 解决的正是这笔重复账：把多个请求完全相同的 token 前缀产生的 KV 状态只算一次、跨请求复用。但它省掉的是 **prefill 计算**而非 **decode 计算**；复用成立的前提也不是“两段话意思差不多”，而是模型、token、位置及相关执行条件全部精确兼容。

```text
输入 token --------------------------> 首个输出 token -> 后续输出
              prefill                      decode
              高并行计算                   逐 token 串行
                    |                            |
                    |                            `-- 请求内 KV cache：避免重算自身历史
                    `-- prefix cache：跨请求复用相同前缀

共享系统提示 / 工具定义 / 手册 -> 按 token block 建索引
                                        |
                                 +------+------+
                                 |             |
                              cache hit     cache miss
                              复用已有 KV   计算新 KV 并入缓存
                                 |             |
                                 +------> 继续 prefill 私有后缀 -> decode
```

---

## 一、先拆清两阶段与两种 KV cache

一次 LLM 请求包含两个资源画像截然不同的阶段：

- **Prefill（预填充）**：并行读取全部输入 token，计算每层 attention 的 key/value，生成首个输出 token 前的内部状态。输入越长，算力消耗越大。
- **Decode（解码）**：一次生成一个新 token，每步依赖上一步，串行性强，通常更受显存带宽与调度制约。

对应地，存在两种不同层级的 KV cache：

1. **In-request KV cache（请求内 KV 缓存）**：同一请求生成下一个 token 时，不再重算此前 token 的 key/value。
2. **Cross-request prefix cache（跨请求前缀缓存）**：新请求若以完全相同的 token 序列开头，直接继承这段前缀已算好的 KV，跳过对应的 prefill。

```text
请求 A: [共享前缀 P][用户问题 A][输出 A1 A2 ...]  <-- 请求内 KV cache 服务 A 的逐步 decode
请求 B: [共享前缀 P][用户问题 B][输出 B1 B2 ...]  <-- prefix cache 让 B 直接继承 P
```

举个具体例子：请求输入 20K token、输出 50 token，prefix cache 命中了前 18K。它主要缩短的是首 token 延迟（**TTFT**, time to first token）并释放 prefill 占用的 GPU 算力，但**并没有消灭后续 50 次自回归 decode**，也没有缩小这些输出步骤仍需读取的 KV 状态。

---

## 二、算一笔共享 Agent 上下文的账

回到开头那套企业 Agent 配置：

```text
系统规则            3K tokens
工具 schema         5K tokens
固定领域手册       10K tokens
会话历史与问题      2K tokens
----------------------------
总输入             20K tokens（前 18K 跨请求共享）
```

100 个请求的处理量对比：

- **无前缀缓存**：`100 * 20K = 2,000K` input tokens；
- **有前缀缓存（理想上界）**：首次 `20K` + 后续 `99 * 2K = 218K` input tokens。

现实中还要扣除缓存容量、驱逐、并发排队、块粒度、模型并行与 decode 竞争的损耗，但这笔数量级账说明了一个转折：**长系统提示词不必在每次请求中都付全额计算费，只要请求真的共享同一段精确前缀。**

---

## 三、为什么“意思一样”依然不能复用？

在因果 attention 中，第 `i` 个位置的 KV 状态不仅取决于当前 token，还取决于它前面的整条前缀路径与执行配置：

```text
KV_i = F(model, tokens_1...i, positions_1...i, execution_config)
```

下面两句话在人眼里几乎同义，对缓存来说却是完全不同的计算图：

```text
A: You must answer concisely.
B: Keep your answers brief.
```

Prefix cache 不是 [[text-embedding|embedding]] 检索，绝不能因为语义相近就拿 B 的 KV 冒充 A。它和编译器的**公共子表达式消除（CSE）**是同一个逻辑：靠的是 **referential stability（引用稳定性）**——完全相同的输入在相同条件下产生可复用的中间状态。

工程上，精确复用通常要求同时满足：

- 同一模型及权重版本；
- 同一 tokenizer 与 chat template；
- 兼容的位置编码与起始位置；
- 兼容的 adapter / [[lora|LoRA]] 等运行配置；
- 不违反安全隔离策略。

这也直接决定了 prompt 排布的生死线——只要在共享前缀中间插一个动态字段，插入点之后全部失去复用：

```text
差的排布：[固定系统提示][user_id][固定工具 schema][固定手册][问题]
                           ^-- 从这里分叉，后面全失效

好的排布：[固定系统提示][固定工具 schema][固定手册][user_id][问题]
                                                   ^-- 尽量晚分叉
```

但系统优化不能越权：如果安全规则要求身份信息必须在某些指令之前生效，语义与安全约束永远高于缓存命中率。

---

## 四、底层如何定位“共享了多长的前缀”？

推理引擎通常不会把整段前缀当成一个大对象，而是按固定大小的 **token block** 切分，用链式哈希标识每个 block：

```text
block_1_hash = H(model_config, tokens_1)
block_2_hash = H(block_1_hash, tokens_2)
block_3_hash = H(block_2_hash, tokens_3)
```

链式哈希保证了即便两个请求的第 3 块 token 碰巧一样，只要前面路径不同，就绝不会被错认成同一个 KV 状态。

另一种直观数据结构是 **radix tree（基数树 / 前缀树）**：

```text
ROOT
  +-- shared system prompt
        +-- tool schemas
              +-- handbook v1
              |     +-- user A suffix
              |     `-- user B suffix
              `-- handbook v2
                    `-- user C suffix
```

调度器沿树做最长前缀匹配：分叉前共享，分叉后各自计算。缓存满时还要做驱逐决策（最近最少使用、重算代价最高，还是即将被下一批请求复用）。因此 prefix cache 不只是哈希表问题，它与 **prefix-aware routing（前缀感知路由）** 强绑定——算好的 KV 留在哪张卡、新请求发到哪张卡，直接决定真实命中率。

---

## 五、上下文工程变成 serving 接口的一部分

有了 prefix caching，写 prompt 除了考虑“模型能不能读懂”，还必须回答三个系统问题：哪些内容跨请求稳定？第一个动态 token 出现在哪里？稳定内容多久变一次版本？

除了把排布整理成 `stable -> dynamic`，更关键的是 **canonicalization（规范化）**——防止无语义差异把缓存击穿：

- 工具 schema 按稳定键序序列化；
- 禁止在共享区塞入每次变化的时间戳、request ID；
- 固定 chat template 与空白格式；
- 领域手册按版本发布，而非每次动态重排全文；
- 个性化记忆放到共享前缀之后。

一个反直觉的事实是：**[[retrieval-augmented-generation|RAG]] 检索出的文档即便高频重复，也未必自然形成 prefix hit**。只要每个请求召回的文档集合或排序不同，分叉点就会非常靠前。要提高复用，可以设计稳定的公共知识前缀或 cache-aware document ordering，但排序首要服从答案质量，不能为了凑缓存命中把关键证据塞到模型容易忽略的中间位置。

---

## 六、命中了，也不等于赚到了：三个工程陷阱

1. **命中收益与排队成本打架**：GPU A 持有目标前缀但队列很长，GPU B 没缓存却空闲立即可算。路由若盲目追逐命中率，会立刻制造热点；成熟调度器必须比较“去 A 的等待时间”与“去 B 重算 prefill 的时间”。
2. **一次性大前缀污染缓存**：一个只用一次的超长文档会占掉大量 KV 显存，把高频复用的系统前缀挤出去。驱逐策略要看复用概率和重算代价，不能只看长度。
3. **跨租户共享的安全边界**：即使只复用内部 KV、不返回原文，跨租户共享仍面临 **timing side channel（计时侧信道）**——通过响应延迟差就能探测某个前缀是否存在。cache key 必须纳入租户、adapter、权限与模型版本，缓存清理也要遵守数据保留策略。物理上能复用，不等于治理上允许复用。

如果团队把 `cache hit rate` 设成唯一 KPI，工程师很快就会为了刷命中率塞进更多静态废话、减少个性化、拖延知识库更新、甚至把请求硬塞给排队更长的 GPU——这是典型的 Goodhart 定律。

---

## 七、端到端闭环：缓存 KPI 会反过来改写 prompt

```text
Prompt 结构与版本策略 -> 共享前缀长度与更新频率 -> cache 命中、KV 占用、GPU 路由
         ^                                                       |
         `------------ 团队优化 KPI 与模板设计 <---- TTFT、吞吐与成本
```

上下文工程、推理系统与组织 KPI 是同一条控制回路上的三个节点。真正该优化的不是孤立的命中率，而是带约束的系统目标：

```text
最小化：端到端延迟 + GPU 成本
约束条件：答案质量、安全隔离、知识新鲜度不低于阈值
```

共享计算必须被上下文结构显式暴露，系统才能可靠复用；而任何复用策略都会反向塑造内容的组织方式。

---

## 延伸思考

缓存收益天然鼓励团队把知识、工具和规则做成长期稳定的大前缀，而安全与业务新鲜度又要求它们及时更新。你会如何为“稳定可复用”和“及时失效”设计同一套版本协议，让系统既不反复重算，也不会继续复用已经过期的认知？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| prefill | 预填充 | 并行处理输入并建立 KV 状态的阶段 |
| decode | 解码 | 逐 token 自回归生成阶段 |
| in-request KV cache | 请求内 KV 缓存 | 同一请求生成时复用自身历史状态 |
| prefix caching | 前缀缓存 | 跨请求复用相同 token 前缀的 KV |
| TTFT | 首 token 延迟 | 请求到首个输出 token 的时间（time to first token） |
| radix tree | 基数树 / 前缀树 | 组织和匹配共享 token 路径的数据结构 |
| canonicalization | 规范化 | 稳定序列化，避免无语义差异击穿缓存 |
| prefix-aware routing | 前缀感知路由 | 把请求送到持有可复用 KV 的设备 |
| timing side channel | 计时侧信道 | 通过延迟差推断缓存状态或内容存在性 |

## 延伸阅读

- **SGLang RadixAttention**：看它如何把多请求的共享前缀组织成 radix tree 并在调度中复用 KV。
- **[[vllm|vLLM]] Automatic Prefix Caching 文档**：重点看 block hash 组成、完整 block 才能缓存的粒度约束，以及 cache-aware routing 与负载均衡的权衡。
- 落地到自己的 Agent 前，先埋点观察三项分布：`可缓存前缀长度 / 总输入长度`、实际 cache hit token 数、命中后 TTFT 的变化——三项合看，才能确认复用是否真的穿透到了用户体验。
