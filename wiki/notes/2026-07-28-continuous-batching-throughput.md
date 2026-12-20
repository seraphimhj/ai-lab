# Continuous Batching：如何把 GPU 从空转里救回来

> 脉络：推理系统主线。承接 [[2026-07-14-kv-cache-paged-attention|07-14]] 的「显存账」（[[kv-cache-paged-attention|PagedAttention]]）与 [[2026-07-23-speculative-decoding-latency|07-23]] 的「延迟账」（[[speculative-decoding|Speculative Decoding]]），补齐生产 serving 的第三本账——**吞吐账**。参考：Orca (OSDI 2022) / [[vllm|vLLM]] [[continuous-batching|continuous batching]]。

线上部署 [[llm-inference-serving|LLM serving]] 时，经常遇到一个反直觉的现象：请求队列排着长队，batch size 也不算小，但 GPU 吞吐就是上不去。问题往往不在“batch 调得不够大”，而在传统 batching 的调度边界太粗——整个 batch 被最慢的那条请求绑死了。

**一句话结论**：Continuous batching 的核心不是把 batch 调大，而是把调度粒度从**整条请求**下沉到**每一次 token 迭代**；短请求一到 EOS 立刻退场，排队请求马上补位，不再让空槽陪跑最长序列。

```text
request arrives
      |
      v
+-------------+       memory allows?
| waiting q   | --------------------------+
+-------------+                           |
                                          v
                                  +---------------+
                                  | current batch |
                                  +---------------+
                                          |
                                  one model iteration
                                          |
                                          v
                           +-----------------------------+
                           | emit token / update KV cache|
                           +-----------------------------+
                              |                    |
                         reached EOS?          not finished
                              |                    |
                              v                    +-----> next iteration
                         remove slot
                              |
                              v
                       admit waiting request
```

把推理系统的三本账拼在一起，它们分别卡在不同的乘法因子上：

```text
07-14  PagedAttention       : 同样显存能容纳多少条活跃序列？
07-23  Speculative decoding : 单条序列走完要等多少次大模型前向？
07-28  Continuous batching  : 每次前向中的 batch 槽位有多少在干活？

memory capacity  x  iterations per request  x  useful slots per iteration
       ^                    ^                         ^
 PagedAttention       speculative decoding     continuous batching
```

---

## 1. 为什么传统 Static Batching 在生成任务上会失效

分类模型做推理，每个样本只跑一次前向，batch 里的样本一起进、一起出，没什么浪费。但自回归生成是一个长度未知的循环：

```text
prompt -> prefill -> token 1 -> token 2 -> ... -> EOS
```

每条请求何时吐出 EOS 事先根本不知道。同一个 batch 里，有人生成 20 个 token 就结束，有人要生成 800 个 token。Orca 对旧式 **static batching（静态批处理）** 的诊断一针见血：

> "Requests that have finished earlier than other requests in a batch cannot return to the client, while newly arrived requests have to wait until the current batch completely finishes."

静态批处理把若干请求绑成一支不可变的小队，必须等最慢的成员走完才能集体散场。这就是生成场景下的 **head-of-line blocking（队首阻塞）**——短请求提前结束，空出来的槽位却无法释放；排队的新请求明明能用这些槽位，却被挡在 batch 边界之外。

**常见反驳**：“短请求到了 EOS，拿 padding 补齐形状不就行了？mask 掉之后 kernel 也未必算无用 token。”

这只说对了一半。mask 确实能防止 padding 污染语义，有些算子也能跳过无效位置，但空槽依然没有变成另一条真实请求。**语义上不算 padding，不等于调度上没有机会成本。** 只要容器在整批结束前不能换人，你把 batch size 调得再大，也只是把容器做大，没有解决容器里有人干完活占着茅坑不拉屎的问题。

---

## 2. Iteration-level Scheduling：把控制权每步收回来一次

Orca 的解法是 **iteration-level scheduling（迭代级调度）**——调度器不再对执行引擎说“这四条请求全跑完再找我”，而是说“先让它们各走一步，一步之后把控制权还给我”。

每跑完一次模型迭代，调度器检查：谁到 EOS 了？谁在排队？KV cache 显存够不够？立刻踢掉完成的、补进等待的，再组下一轮 batch：

```text
static batching

schedule [A B C D] ---------------------------------> all done
                    batch membership is frozen

iteration-level scheduling

iter 1 [A B C D]
iter 2 [A B C D]
iter 3 [E B C D]    A ended; E enters immediately
iter 4 [E F C D]    B ended; F enters immediately
...
```

业界常说的 **continuous batching（连续批处理）**、**in-flight batching（飞行中批处理）** 讲的都是这件事。注意别被 “continuous” 字面误导——它不是指 GPU 永远 100% 满转，而是指 **admission（准入）** 连续发生，不必等上一整批彻底清场。

当然，控制权收回来之后，调度器也要扛新责任：谁先准入、谁被暂停、prefill 和 decode 谁优先。吞吐优化从此不只是写更快的 kernel，也变成了排队论与资源策略问题。

---

## 3. 算一笔「槽位-迭代」账

假设 batch 最多装 4 条请求，A/B/C/D 分别还要生成 2、4、7、9 个 token。先做个简化假设：每轮每条活跃序列生成 1 个 token，每个槽位成本相同。

```text
request       A   B   C   D
output steps  2   4   7   9
```

有效工作量是 `2 + 4 + 7 + 9 = 22` 个 slot-iterations。但静态批处理必须陪 D 走到第 9 步：

```text
iteration  1 2 3 4 5 6 7 8 9
A          X X . . . . . . .
B          X X X X . . . . .
C          X X X X X X X . .
D          X X X X X X X X X
```

总容量消耗是 `4 x 9 = 36` 个 slot-iterations，平白浪费了 14 个槽位迭代，有效率只有 `22 / 36 = 61.11%`。图里的 `.` 不是“生成了 padding”，而是本来可以服务排队请求、却因为 batch 封死而被白白闲置的执行槽位。换成 continuous batching，A 退场立刻补 E，B 退场立刻补 F，只要队列非空且显存够，就能贴着 4 条活跃序列满编跑。

**注意别把 61.11% 当真实 GPU 利用率**。这个玩具账本只是把结构性空泡算清楚；真实每轮成本并不均等——prefill 和 decode 的计算形态不同，序列长度会改变 attention 和 KV 访存开销，batch 形状也会影响 kernel 效率。

---

## 4. Continuous Batching 与 PagedAttention：各救一维，互相成就

vLLM 把两者放在一起带火了，导致很多人误以为它们是同一个东西。其实它们管的是完全正交的两层，拿酒店打个比方就清楚了：

- **Continuous batching 管前台排房**：客人退房后，能不能立刻让大堂排队的客人入住。
- **PagedAttention 管房间切分与账册**：是不是必须按最长入住天数提前锁死一整层，零散空房能不能拼起来用。

```text
                     scheduling slots
                           |
                           v
continuous batching: finished sequence out, waiting sequence in

PagedAttention:      allocate KV cache in non-contiguous blocks
                           ^
                           |
                       memory slots
```

缺任何一边都会卡脖子：
- 有 continuous batching、没灵活 KV 管理：调度器想补人，却因为连续显存碎片或过度预留，新请求根本进不来。
- 有 PagedAttention、没 continuous batching：显存能多塞序列，但静态 batch 里的空槽照样要等最长序列结束才能重用。

这和操作系统的「页式虚拟内存 + 进程调度」是同一个结构：内存管理回答“状态放哪”，调度器回答“下个时间片跑谁”。合并 07-14 和今天，一句话就能分清：**PagedAttention 让更多请求“住得下”，continuous batching 让住得下的请求“接得上”。**

排查线上瓶颈时这个区分很管用：如果监控显示 GPU 显存快满了，算力利用率却很低，别急着加卡或加显存——先查活跃序列数、每轮 batched tokens、waiting/running 队列长度，以及 prefill/decode 的比例。显存满只代表状态塞满了，不代表算力每轮都在干活。

---

## 5. 真实生产里的四个硬约束

把论文机制搬到线上，远不止“有空位就补人”这么简单。

1. **Prefill 和 decode 是两种完全不同的计算形态**
   Prefill 一次算完整个 prompt，并行度高、偏 compute-bound；decode 每条序列每轮只推一个 token，偏 memory-bandwidth-bound（读权重和 KV cache）。如果一个超长 prompt 的 prefill 突然插进来，单轮执行时间会被拉得很长，直接把正在流式 decode 的用户的 **ITL（inter-token latency，token 间延迟）** 打爆。因此现代引擎会做 **[[chunked-prefill|chunked prefill]]**，把长 prompt 切块，按每轮的 token budget 精细分配，而不是只盯着“填满 batch size”。

2. **吞吐和延迟是冲突的多目标优化**
   多等一会儿攒更大的 batch 可以拉高 tokens/s，但会恶化 **TTFT（time to first token，首 token 延迟）**；一味优先 decode 能保证流式输出顺滑，又会让新请求的 prefill 饥饿。调度器实际在解的是带约束优化：
   ```text
   maximize   total tokens / second
   subject to TTFT SLO
              ITL SLO
              KV-cache capacity
              fairness / priority
   ```

3. **“请求数”不是稳定的 batch 度量**
   一条 8K prompt 的 prefill 和一条单 token decode 都算 1 个 request，计算开销差了几个数量级。线上调度上限必须同时卡活跃序列数和本轮 batched tokens，而不能只配一个 `batch_size = N`。

4. **高负载下的抢占（preemption）**
   活跃序列不断增长，KV cache 随时可能见底。此时引擎不得不暂停或抢占部分序列（换出到 CPU 内存或直接丢弃 KV 稍后重算）。iteration-level 给了调度器高频决策点，但也把公平性、优先级和重算开销摆上了台面。

---

## 6. 顺手照见的一个同构：Agent [[context-engineering|上下文工程]]

[[2026-07-27-context-engineering-error-firebreaks|07-27]] 讲 [[agent-loop-taor|Agent]] 的 compaction、子代理隔离、按需检索，本质是不让过期观测永久霸占 context window；今天的 continuous batching，本质是不让已结束请求永久霸占执行 batch。

```text
LLM serving                 Agent context
------------------------    -------------------------
finished request            stale observation
occupies batch slot         occupies context window
iteration-level eviction    compaction / isolation
admit waiting request       admit task-relevant evidence
```

容量有限的系统里，永远不只问“能装多少”，还要问**“何时释放、由谁补位”**。

---

## 7. 三个常见误判

1. **“Continuous batching 能缩短单条请求的生成步数。”**
   错。它回收的是并发空槽，提升系统吞吐；压缩单条序列的串行步数是 speculative decoding 的事。
2. **“PagedAttention 提高了吞吐，所以它就是 continuous batching 的一种实现。”**
   错。前者管 KV cache 内存块，后者管每轮执行集合，属于不同层次，只是合起来效果相乘。
3. **“GPU utilization 越高，用户体验一定越好。”**
   错。激进地混入 prefill 可以把吞吐和卡利用率拉满，但 TTFT 或 ITL 可能同时恶化。比较吞吐必须锚定在相同的延迟 SLO 下。

---

## 留个思考

- 结合你自己的服务场景想想：iteration-level scheduling 回收了空槽之后，线上真正卡住吞吐上限的通常是哪一层（显存容量、token 预算、prefill 抖动还是排队策略）？
- 当调度器能在每个 token 边界重新决定“谁继续、谁暂停、谁准入”时，它实际上在重新分配不同用户的等待时间。**如果总 tokens/s 最大化与尾延迟、公平性冲突，什么才是合理的目标函数？**

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| static batching | 静态批处理 | batch 成员固定到整批全部结束 |
| iteration-level scheduling | 迭代级调度 | 每次模型迭代后重新安排执行集合 |
| continuous batching | 连续批处理 | 生成途中持续移出完成请求、准入等待请求 |
| head-of-line blocking | 队首阻塞 | 最长生成序列拖住资源释放与新请求准入 |
| prefill | 预填充 | 对 prompt 做初始并行计算并建立 KV cache |
| decode | 解码 | 基于已有 KV cache 逐 token 自回归生成 |
| TTFT | 首 token 延迟 | 从请求到达至输出第一个 token 的时间 |
| ITL | token 间延迟 | 流式生成相邻 token 的等待间隔 |
| PagedAttention | 分页式注意力内存管理 | 以非连续块动态管理 KV cache |

## 延伸阅读

1. **Orca (OSDI 2022)**：重点读 Section 3 的 iteration-level scheduling 与 selective batching，看不同 token position 的请求如何拼进同一轮执行。
2. **vLLM / PagedAttention 论文**：重点看 scheduler 与 block manager 的交界处——调度器想准入新序列时，KV block 的可分配性如何成为硬约束。
