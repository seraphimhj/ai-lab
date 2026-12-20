# 为什么生成比训练慢：KV cache 的内存账与 PagedAttention

> 脉络：推理系统专题；把“自回归 decode 为何慢 → [[kv-cache-paged-attention|KV cache]] 为何吃光显存 → PagedAttention 究竟省了什么 → 吞吐如何上来”串成一条因果链。
> 参考：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, arXiv:2309.06180。

线上部署大模型时，最直观的困惑往往是：明明推理只做前向传播、不用算梯度，为什么按 token 吞吐算，生成阶段（decode）反而很难把 GPU 算力吃满？更反直觉的是，我们明明加了 KV cache 避免重复计算，结果显存却先被 KV cache 撑爆，batch 根本开不大。

**核心结论**：decode 慢不是因为“重算了全文”，而是因为每步只产出一个 token，却必须把庞大的模型权重和不断膨胀的历史 KV cache 从显存搬一遍——这是典型的 **memory-bound**。想靠 dynamic batching 摊薄权重搬运，又会被传统连续预分配造成的 60%–80% KV 显存浪费卡死。**PagedAttention 并没有把单个有效 token 的 KV 变小，而是借用操作系统的分页机制消灭预留与碎片，让同等显存装下更大的 batch，最终换来吞吐提升。**

```text
训练 / prefill：整段 token 并行 → 大矩阵乘大矩阵 → compute-bound（GPU 易吃满）

decode：逐 token 串行依赖
  → 每步只算极少新 token，却要反复搬运权重 + 全量历史 KV → memory-bound
  → 想用 dynamic batching 摊薄权重搬运
  → batch 上限被 KV cache 显存和碎片卡死
  → PagedAttention：固定 block + 按需分配 + 非连续物理存储
  → 同等显存装入更多请求 → 更大 batch → 更高吞吐
```

---

## 一、先校正说法：不是“训练快”，而是 decode 吃不满算力

单论绝对耗时，一次训练当然比生成一个 token 贵得多。工程上说“生成比训练慢”，特指**单位 token 吞吐下，尤其小 batch 时，decode 远不如训练或 prompt prefill 容易榨满 GPU FLOPS**。

- **训练与 prefill**：整段序列的所有位置已知，可以一次性并行计算，核心是大规模 GEMM（矩阵-矩阵乘），算术强度高，能把显存搬运时间盖住。
- **decode**：第 `t+1` 个 token 必须等第 `t` 个 token 出来才能算，每步对每条请求只新增 1 个 token，计算退化成很“瘦”的矩阵-向量乘。GPU 每步仍要把整个模型权重和此前所有 token 的 KV cache 从 HBM 读进片上，却只产出极少计算量，算力单元大部分时间在等数据喂进来。

> “This sequential generation process makes the workload memory-bound, underutilizing the computation power of GPUs.”

那为什么加了 KV cache 反而成了瓶颈？因为 KV cache 本质上是经典的**空间换计算**：没有它，第 `t` 步得重算前 `t` 个 token 的 K、V；有了它，每步只算新 token 的 K、V，但代价是必须把全部历史 K、V 留在显存里，并且每生成一步都要重新读一遍。它把“重复算”换成了“持续占显存 + 持续搬数据”。

---

## 二、算一笔 70B 模型的 KV cache 显存账

以常见的 [[llama|Llama]] 2 70B 架构为例（80 层、8 个 KV heads 用了 GQA、每个 head 维度 128、K 和 V 各一份、FP16/BF16 每元素 2 bytes）：

```text
单 token KV cache
= 2 (K/V) × 80 (层) × 8 (KV heads) × 128 (head dim) × 2 bytes
= 327,680 bytes = 320 KiB / token
```

单条请求的 KV cache 占用随总长度（prompt + 已生成 output）线性增长：

| 总序列长度 | 单请求 KV cache |
|---:|---:|
| 4,096 tokens | 1.25 GiB |
| 8,192 tokens | 2.50 GiB |
| 32,768 tokens | 10.00 GiB |

这还没算权重（70B FP16/BF16 约 130.4 GiB）、临时 activation 和 CUDA workspace。即使用 tensor parallel 把权重和 KV 按注意力头切到多卡上，**集群总显存账不会凭空消失**。

对比论文里的 OPT-13B（没有 GQA）：虽然参数量小得多，但单 token KV 高达 800 KB，2048 tokens 一条请求就要 1.6 GB。**KV 大小由层数、KV head 数、head dim 和精度共同决定，不能只看参数规模**——这也是 GQA/MQA 成为现代大模型标配的原因。

---

## 三、旧系统浪费掉的 60%–80% 显存去哪了？

普通深度学习算子习惯读写连续 tensor，所以旧式 serving 系统会按最大可能长度，给每条请求预先划出一整块连续显存。但生成长度事前根本不知道，于是出现三类浪费：

```text
一块预分配的连续 KV 空间：
[已写入的 token][未来可能写入][最终永远用不到][空洞]
     有效          reservation    内部碎片     外部碎片
```

1. **Reservation（预留浪费）**：给未来可能生成的 token 留着坑，当前别的请求用不了。
2. **Internal fragmentation（内部碎片）**：按最大长度申请，实际提前结束，尾部永远空着。
3. **External fragmentation（外部碎片）**：空闲显存总量够，但被切碎成不连续的小洞，塞不进新的大连续块。

论文 profiling 显示，旧系统中只有 **20.4%–38.2%** 的 KV cache 显存真正存了有效 token 状态，其余 60%–80% 全耗在分配方式上。

有人会问：既然碎片多，定期做一次内存整理（compaction）不行吗？不行。KV cache 体积太大，在线搬动会制造昂贵的拷贝开销和延迟毛刺；更致命的是，**整理解决不了“为未知的未来长度提前占位”**。病根不在房间乱，而在租房制度错了——不该让每个请求一进门就包下一整层。

---

## 四、PagedAttention：把操作系统分页搬进 KV cache

PagedAttention 的核心设计只有一句话：**解除“逻辑连续”与“物理连续”的绑定**。它把每条序列的 KV cache 切成固定 token 数的逻辑块（block），允许它们散落在物理显存任意位置，用每条请求各自的 block table 做地址映射：

```text
请求看到的逻辑 KV：  [L0] [L1] [L2] [L3]
                       │    │    │    │
block table            ▼    ▼    ▼    ▼
GPU 物理显存：        [P7] [P1] [P8] [P3]
```

就像论文说的：“One can think of blocks as pages, tokens as bytes, and requests as processes.” 这一步直接带来四个收益：

1. **按需分配**：生成满一个 block 再申请下一个，彻底干掉预留浪费。
2. **消灭外部碎片**：物理 block 等大，任何空闲块都能直接复用。
3. **压低内部碎片**：每条序列最多只浪费最后一个没填满的 block。
4. **天然支持共享**：并行采样、beam search 或共享 system prompt 时，多条逻辑块可以直接指向同一物理块，真正分叉写入时再触发 **copy-on-write**。

代价也很明确：多了间接寻址、block table 管理和定制化的 attention kernel。它不是免费午餐，而是用一层轻量索引换回显存利用率。

> **顺手区分一个容易混淆的概念**：[[retrieval-augmented-generation|RAG]] 里的 chunking 和 PagedAttention 的 blocking 看起来都是“切块 + 索引”，但目标完全相反——chunking 是为了**语义选择**（问“哪些块相关”），blocking 是为了**物理分配**（问“这些块放哪儿”）。

---

## 五、从“省显存”到“提吞吐”的闭环与边界

PagedAttention 的收益最终这样兑现到线上指标：

```text
KV 浪费骤降（有效占比从 20.4%–38.2% 提到 ~96.3%）
  → 同等显存容纳更多并发请求
  → dynamic/continuous batch 显著扩大
  → 一次搬运模型权重可以同时服务更多 token
  → 单 token 分摊的权重搬运成本下降 → 吞吐上升
```

在论文的实验条件下，[[vllm|vLLM]] 在相近延迟下相对当时的 FasterTransformer 和 Orca 取得 **2–4 倍吞吐提升**，尤其在长序列、大模型和复杂 decoding 场景下收益更突出。

但有两个硬边界必须记牢：

1. **它主要提吞吐，不保证 batch=1 的单请求延迟下降**：并发低时，省出来的显存转化不成更大的 batch，甚至可能略受间接寻址开销拖累。
2. **它没有打破自回归的串行依赖**：下一个 token 依然要等上一个；它优化的是历史状态管理与并发密度，而不是把 decode 变成训练式全并行。

**压力测试**：既然现代模型都上了 GQA（70B 在 4K 上下文单请求只需 1.25 GiB），PagedAttention 还有那么关键吗？
GQA 确实砍掉了单 token 有效状态的大头，但它没改变三件事：高并发下 1.25 GiB 会线性放大；上下文拉到 32K 又会再涨 8 倍；output 长度依然不可预知，预留与碎片照样存在。不过这个反驳也有价值——**如果业务是短上下文、低并发、KV [[model-quantization|量化]]充分且显存富余，系统会从 memory-bound 退回 compute-bound，PagedAttention 的边际收益自然会变小**（论文自己也观察到了这一点）。

---

## 六、一套通用的推理优化诊断框架

以后看到任何推理优化方案，别只问“省了多少显存”，按下面四类对号入座，再看它最终改善哪个指标：

```text
它减少的是：
  A. 有效状态本身？        → GQA、MQA、KV quantization
  B. 无效分配与碎片？      → PagedAttention
  C. 重复计算或重复存储？  → prefix caching、copy-on-write
  D. 权重搬运的摊销成本？  → continuous batching

最终改善的指标：
  TTFT（首 token 延迟）/ TPOT（每 token 延迟）/ 吞吐 / 单位成本
```

PagedAttention 的主战场是 **B**，并通过撑大 batch 间接拉动 **D**，最终落脚在**吞吐**。

---

## 延伸思考

如果线上 SLO 从“最大吞吐”改成“严格卡住 P99 延迟”，你还会把 PagedAttention 释放出的显存全拿去塞更多请求吗，还是应该留一部分作调度余量？局部资源利用率拉满，并不等价于端到端服务目标最优。

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| decode | 解码/生成阶段 | 自回归地一次生成一个 token |
| prefill | 预填充阶段 | 并行处理整段 prompt，建立初始 KV cache |
| KV cache | 键值缓存 | 保存历史 token 在各层注意力中的 K、V 状态 |
| memory-bound | 内存带宽受限 | 算力在等数据搬运，而非计算单元已满载 |
| dynamic/continuous batching | 动态/连续批处理 | 每个迭代移除完成请求、加入新请求 |
| internal fragmentation | 内部碎片 | 已分配块内部最终未使用的空间 |
| external fragmentation | 外部碎片 | 空闲空间总量够但不连续，无法满足大块申请 |
| PagedAttention | 分页注意力 | 让逻辑连续 KV 存在非连续物理块上的 attention 方法 |
| copy-on-write | 写时复制 | 共享块保持共用，真正分叉写入时才复制 |

## 下一步线索

继续读原论文第 4.2–4.5 节，重点看 block table、copy-on-write，以及显存打满时 **swapping** 与 **recomputation** 两种抢占恢复策略。读的时候只盯一个问题：**分页解决了“放哪里”，调度器又如何决定“谁先留在 GPU 上”？**
