---
title: KV Cache 与 PagedAttention
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [inference, optimization, llm, infra]
sources: []
---

# KV Cache 与 PagedAttention

**一句话定义**：**KV Cache** 通过缓存历史 token 的 Key/Value 向量避免自回归解码时的重复计算，而 **PagedAttention** 则借鉴操作系统的虚拟内存分页思想，将 KV Cache 切分为非连续的固定大小物理块，根治大模型推理中的显存碎片与预留浪费问题。

## 核心机制与直觉

在自回归推理中，生成第 $t$ 个 token 时，Causal Self-Attention 需要用当前的 $q_t$ 去和前面所有 $1 \dots t$ 个 token 的 $K, V$ 做点积。因为历史 token 的 $K, V$ 不会再变化，把它们缓存在显存里就能将每步解码的计算量从 $O(t^2)$ 降到 $O(t)$——这就是 **KV Cache**。

代价是**显存换算力**，而且 KV Cache 极其吃显存：

$$\text{KV Cache 显存} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L \times \text{batch\_size} \times \text{bytes}$$

更麻烦的是，传统推理引擎（如早期 FasterTransformer）要求每条请求的 KV Cache 在显存里**连续存放**。由于事先不知道模型会输出多长，系统只能按 `max_seq_len` 预先划出一整块连续显存，导致两大浪费：
1. **内部碎片**：预留 4096 长度，实际只生成了 200 token，剩下 95% 显存白白锁死；
2. **外部碎片**：不同长度请求频繁进出，显存被切得支离破碎，明明总剩余显存够用却塞不进新请求。

**PagedAttention**（由[[vllm|vLLM]]提出）把操作系统的“逻辑页 → 物理页”映射搬进了 GPU 显存：

```text
  逻辑视角 (单条请求连续的 Token 序列)         物理显存 (KV Cache Block Pool)
  +-----------+-----------+-----------+       +-----+-----+-----+-----+-----+
  | Block 0   | Block 1   | Block 2   | ----> | B_7 | B_2 | ... | B_0 | B_4 |
  | tok 0..15 | tok 16..31| tok 32..  |       +-----+-----+-----+-----+-----+
  +-----------+-----------+-----------+          ▲           ▲
        │            │                           │           │
        └─ Block Table: [0 -> #4, 1 -> #0, 2 -> #7] ─────────┘
```

- **按需分配**：每条请求只分配当前已生成 token 所需的 Block（通常每块 16 个 token），最后一块最多浪费不到一个 Block 的空间，显存利用率从 ~20%–40% 飙升至 >95%；
- **零拷贝共享（Copy-on-Write）**：多条请求共享相同系统提示词或 Beam Search 公共前缀时，Block Table 直接指向同一组物理块，仅在分叉写入时复制，为[[prefix-caching|前缀缓存]]打下基础。

## 关键判别点与边界

- **Prefill 是算力受限，Decode 是显存带宽受限**：Decode 阶段每生成一个 token，都要把模型权重和整个 KV Cache 从 HBM 搬进 SRAM 算一遍，算术强度极低。PagedAttention 通过提高显存利用率来放大并发 Batch Size，直接撬动整体吞吐量。
- **Block Size 的工程权衡**：Block 太小，Block Table 寻址开销和 Kernel 非连续访存开销上升；Block 太大，末尾块的内部碎片增加且前缀共享粒度变粗。生产环境通常取 16 或 32 token。
- **不是降低单条 KV 体积的算法**：PagedAttention 解决的是**显存管理浪费**，并不减少单 token 本身的 KV 字节数。若要从根源压缩 KV 体积，需配合 GQA/MQA、DeepSeek 的 MLA、FP8 KV 量化或[[sparse-attention|稀疏注意力]]。
- **与 FlashAttention 的关系**：[[flash-attention|FlashAttention]] 优化的是单次 Attention 算子的 SRAM 分块读写，PagedAttention 优化的是跨请求、跨步长的 KV Cache 显存布局；现代推理框架通常将两者融合（Paged FlashAttention Kernel）。

## 相关概念与实体

- [[vllm|vLLM]]：提出并开源 PagedAttention 的标志性大模型推理引擎。
- [[llm-inference-serving|LLM 推理服务]]：KV Cache 显存管理是推理服务吞吐量与并发上限的核心瓶颈。
- [[continuous-batching|连续批处理]]：与 PagedAttention 深度耦合，动态插拔请求全靠非连续块池支撑。
- [[prefix-caching|前缀缓存]]：建立在 PagedAttention 物理块共享机制之上的跨请求复用优化。
- [[chunked-prefill|分块预填充]]：与分页 KV 管理配合，平衡长 Prefill 对 Decode 延迟的冲击。
- [[flash-attention|FlashAttention]]：算子层面的 IO 感知注意力优化，与 PagedAttention 互补融合。

## 关联伴读笔记

- [[2026-07-14-kv-cache-paged-attention]]
- [[2026-07-23-speculative-decoding-latency]]
- [[2026-07-28-continuous-batching-throughput]]
- [[2026-08-09-prefix-caching-shared-context]]
- [[2026-08-10-chunked-prefill-scheduling]]
