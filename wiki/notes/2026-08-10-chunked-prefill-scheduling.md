# 长 Prompt 为什么会堵住整张卡？——Chunked Prefill 与推理调度的队头阻塞

> 脉络：推理系统 + [[agent-loop-taor|Agent]] / [[context-engineering|上下文工程]] + 端到端闭环。承接昨日的 [[prefix-caching|Prefix Caching]]：如果缓存命中了，重复 prefill 可以跳过；本文推进到缓存未命中之后——即使总算力足够，一个超长输入仍可能因为调度粒度不对，把整张卡上的短请求全部拖慢。

假设一个流式聊天请求正在顺利输出，每 40 ms 吐一个 token。这时同张 GPU 上插进来一个带 64K 工具日志的 Agent 请求，调度器启动一段耗时 800 ms 且不可打断的整段 prefill。结果不只是新请求首 token 慢——**卡上正在生成的所有短对话都会突然卡死 800 ms**。

**[[chunked-prefill|Chunked Prefill]]（分块预填充）**把长输入的 prefill 切成可调度的小块，让调度器在块与块之间插入正在 decode 的请求。它**不减少总计算量**，解决的是长 prefill 独占 GPU 引起的**队头阻塞（head-of-line blocking）**，并把吞吐、首 token 延迟（TTFT）和 token 间延迟（ITL）放进同一张预算表。

```text
朴素调度: [--------- long prefill ---------][D][D][D]...
                  `-- decode 请求长时间被堵住

分块调度: [chunk][D][chunk][D][D][chunk][D]...
                  +-- 长 prompt 仍被完整计算，但不再独占整段调度周期
                  `-- 每轮 token budget 控制延迟与吞吐的权衡
```

---

## 一、Prefill 和 Decode 争夺的不是同一种资源

一次生成请求的两阶段在资源画像和延迟目标上天然不对称：

- **Prefill（预填充）**：一次并行处理大批输入 token，容易吃满矩阵计算单元，偏 **compute-bound**；用户最关心 **TTFT（Time To First Token，首 token 延迟）**。
- **Decode（解码）**：每轮为每条序列前进一步，串行依赖强，每步都要读取权重和不断膨胀的 [[kv-cache-paged-attention|KV cache]]，偏 **memory-bound**；用户最关心 **ITL（Inter-Token Latency，token 间延迟）**，即文字流会不会突然卡顿。

虽然模型大小、batch 和硬件会移动具体瓶颈位置，但基本矛盾不变：**同一张 GPU 上同时排着两种资源画像和延迟目标截然不同的任务**。共享加速器上，一个请求的输入形状会直接外溢成其他用户的延迟体验。

---

## 二、队头阻塞：问题不在算力不够，而在让出粒度太大

假设 GPU 上有 32 条正在 decode 的短会话，此时进来一个未命中缓存的 64K Agent 请求。如果调度器把 64K prefill 当成不可分割的原子任务：

```text
时间 --->
短请求 decode:  D D D D |.........................| D D D
长请求 prefill:          |PPPPPPPPPPPPPPPPPPPPPPPPP|
                         ^                         ^
                         开始                      完成
```

点线区间里，32 条短请求全部干等。这和网络路由器里巨型数据包堵住小包、操作系统里长任务占满 CPU 时间片完全同构：不是总资源不够，而是**资源让出的最小粒度太大**。

这也划清了它和 Prefix Caching 的分工：Prefix Caching 删掉的是“算过且可复用”的 prefill；缓存没命中时，这 64K 必须实打实算完，此时轮到 Chunked Prefill 决定是否允许它连续独占 GPU。

---

## 三、Chunked Prefill：不省 FLOPs，只缩短不可抢占区间

Chunked Prefill 把长输入切分成多个 token chunk：算完一块、保存已建立的 KV 状态，下一轮先服务 decode，再回来算下一块。

```text
原输入:         [P1 P2 P3 P4 P5 P6 P7 P8]
chunked prefill: [P1 P2][decode][P3 P4][decode][P5 P6][decode][P7 P8]
```

P1 到 P8 一个都没少算，变化只发生在**何时算**与**一次连续算多少**。它更像操作系统的**抢占式时间片**（保存上下文状态 -> 让出设备 -> 恢复执行），而非算法复杂度优化。

因此很容易出现一个反直觉现象：开启 Chunked Prefill 后，平均 `token/s` 吞吐几乎没变（甚至因为调度和 kernel 边界略有下降），但线上 **P99 ITL** 却大幅改善。这恰恰说明它拿回的不是 FLOPs，而是长尾卡顿。

当然，GPU 不是 CPU——kernel 启动、张量并行通信和批形状重组都有固定开销。chunk 切得太细会把算力浪费在切换和低效小算子上，切得太粗又会退回队头阻塞。

---

## 四、真正的旋钮：每轮 token budget

调度器核心配置不是布尔开关“开不开分块”，而是每轮迭代允许处理的 **token budget**。

例如每轮预算 `2048` tokens：

```text
[512 decode tokens][1536 prefill tokens]   <-- 单轮迭代预算 2048
```

先给 512 条正在 decode 的序列各分 1 个 token，剩余 1536 个名额分给一个或多个 prefill chunk，超出的长 prompt 留到下一轮。

这背后是四方拉扯：

- **chunk 太大**：prefill 矩阵计算效率高，但 decode 等待更久；
- **chunk 太小**：decode 流畅，但调度开销大、prefill 吃不满 GPU；
- **decode 优先级过高**：老用户很丝滑，新请求 TTFT 被饿死；
- **prefill 优先级过高**：新请求首字快，老用户流式输出频频抖动。

评测时必须同时看 **TTFT、ITL/TPOT、Throughput**，而且必须看 **P50 / P95 / P99**。队头阻塞专藏在长尾里，均值会把偶发卡顿彻底抹平。如果团队把“总 token/s”当唯一 KPI，必然选出大 chunk 策略，牺牲交互式 P99 ITL；预算必须与 SLO 和工作负载类型绑定，交互聊天、离线批处理、代码 Agent、长文档摘要不该共用同一优先级。

---

## 五、三种推理优化的清晰分工

把 Prefix Caching、Chunked Prefill 和 [[continuous-batching|Continuous Batching]] 放进同一条请求链路，三者各管一笔账，互为补充：

```text
请求到达 -> 有相同前缀？ --(yes)--> Prefix Caching（跳过可复用 prefill）
               | (no / 剩余后缀)
               v
            输入很长？ -----------> Chunked Prefill（切块并与 decode 交错）
               |
               v
            持续服务循环 ---------> Continuous Batching（完成即退，新请求补位）
```

| 机制 | 它问的问题 | 主要拿回什么 |
|---|---|---|
| Prefix Caching | 这段输入以前算过吗？ | 重复 prefill 计算 |
| Chunked Prefill | 必须算的长输入能否分段让路？ | 队头阻塞与 ITL 长尾 |
| Continuous Batching | 序列完成后能否立刻换入新请求？ | 静态 batch 的空泡 |

---

## 六、正确性与资源边界：切块不是字符串分片

Chunked Prefill 必须满足一条硬性正确性条件：**在允许的数值误差范围内，分块预填充与整段预填充必须产生等价的后续生成分布。**

对因果语言模型，后续 chunk 的每个 token 必须能注意到前面所有已处理 token：

```text
chunk 1: token 1 ... 1024  --> 保留每层 KV
chunk 2: token 1025 ... 2048 --> 在 causal mask 下同时关注 1 ... 2048
```

实现上必须保证：每层 KV 完整保留、绝对/相对位置编码不重置、causal mask 范围正确、张量并行/流水线并行下各卡状态一致，且能正确处理变长块与动态 batch 重组。

同时，分块**没有消除 KV 显存压力**。每算完一块，长请求的 KV 照样增长，调度器仍要处理：显存不足时的 preemption / swap、超长请求占满 block 挤出短请求、prefill/decode 混批的 kernel 效率、多 [[lora|LoRA]]/多租户混批隔离，以及请求取消后已分配 KV 的及时回收。

---

## 七、端到端闭环：警惕“长度方差”的均值陷阱

```text
Agent 设计（工具数、历史、RAG、轨迹日志） -> 输入长度与长度方差 -> prefill 与 KV 占用
      ^                                                                     |
      `----------- 产品超时与上下文裁剪策略 <---- TTFT / ITL / 吞吐 / 成本 <-+
```

线上最容易漏看的不是平均长度，而是**长度方差**：

```text
系统 A：几乎所有请求都是 4K
系统 B：99% 是 1K，1% 是 301K
```

两套系统的平均输入长度都接近 4K，但系统 B 那 1% 的超长请求会同时引爆 prefill 阻塞与 KV 显存尖峰。用“固定 4K”合成请求压测，根本测不出真实长尾风险。这和评测里“平均准确率掩盖失败切片”完全同构——serving 侧也必须按输入长度、输出长度、是否 cache hit、交互/批处理、租户做切片监控。

可执行的服务治理策略：

1. 为交互式 decode 保留最低服务份额，防止被长 prefill 饿死；
2. 超长 prefill 强制分块，并按 SLO 设定 chunk 上限；
3. 离线长文任务隔离到独立队列或设备池；
4. 先查 prefix cache，只对未命中后缀做分块；
5. 用真实长度联合分布压测，而非固定长度；
6. 联合验收 TTFT、ITL、吞吐、KV 占用与取消回收。

上下文越长，模型可能知道得越多，但在共享调度下，[[long-context-extension|长上下文]]还会把等待成本外溢给同卡上的其他用户。

---

## 延伸思考

如果超长上下文能提高单个 Agent 的任务成功率，却会占用大量 KV 显存并拖慢同机其他用户，那么“允许一个请求使用多长上下文”究竟应该由模型能力决定、由付费等级决定，还是由它给共享系统造成的边际外部成本决定？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| prefill | 预填充 | 并行读取输入并建立 KV 状态的阶段 |
| decode | 解码 | 逐 token 自回归生成阶段 |
| TTFT | 首 token 延迟 | 从请求到达至首个输出 token 的时间 |
| ITL | token 间延迟 | 流式输出相邻 token 之间的等待 |
| head-of-line blocking | 队头阻塞 | 长任务占住服务位置，使后续短任务等待 |
| chunked prefill | 分块预填充 | 把长输入切成可交错调度的小块 |
| token budget | token 预算 | 每个调度轮次允许处理的 token 总量 |
| continuous batching | 连续批处理 | 序列完成即退出，新请求即时补位 |
| preemption | 抢占 | 暂停一个请求并让资源给其他工作 |
| SLO | 服务等级目标 | 延迟、可用性等线上目标约束 |

## 延伸阅读

- **Sarathi-Serve**（*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*）：重点看 chunked-prefills 如何缓解 pipeline bubbles，并用 stall-free batching 处理 prefill/decode 干扰。
- **[[vllm|vLLM]] Chunked Prefill 文档与 scheduler 配置**：重点看 `max_num_batched_tokens` 如何牵动 ITL、TTFT 与吞吐。
- 落地前先从线上日志画四张联合分布：`input tokens`、`output tokens`、`cache hit tokens`、`P99 ITL`，尤其把超长请求出现时其他请求的 ITL 叠加画出来，确认队头阻塞是否真实存在。
