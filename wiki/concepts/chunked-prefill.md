---
title: Chunked Prefill 与队头阻塞调度
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [inference, optimization, llm, infra]
sources: []
---

# Chunked Prefill 与队头阻塞调度

**一句话定义**：Chunked Prefill（分块预填充）是把超长 Prompt 的 Prefill 阶段切成固定 token 预算的小块，分多次迭代与 Decode 请求混批执行，从而消除长输入引发的队头阻塞（Head-of-Line Blocking）、稳定生成延迟（TPOT）的推理调度技术。

## 核心机制与直觉

LLM 推理的两个阶段硬件特征截然相反：
- **Prefill（计算密集 / Compute-bound）**：一次并行处理成千上万个输入 token，迅速打满 GPU 算力（Tensor Core）。
- **Decode（访存密集 / Memory-bandwidth-bound）**：每步只为每个并发请求生成 1 个 token，需要把全部模型权重从 HBM 搬进片上缓存，算力利用率（MFU）极低。

在传统的 Prefill-prioritized 调度下，只要队列里来了一个 16K token 的长请求，整个 GPU 会被它独占几百毫秒，正在流式输出的 Decode 用户会集体“卡顿”（Generation Stall），TPOT（Time Per Output Token）尾延迟飙升。

Chunked Prefill 的解法是给每次前向传播设一个固定的 **Token 预算（Token Budget，如 512 或 2048 tokens）**：

```text
Step 1: [Decode_1, Decode_2, ..., Decode_k] + [LongReq Prefill Chunk 1 (0..511)]
Step 2: [Decode_1, Decode_2, ..., Decode_k] + [LongReq Prefill Chunk 2 (512..1023)]
Step 3: [Decode_1, Decode_2, ..., Decode_k] + [LongReq Prefill Chunk 3 (1024..1535)]
```

这样一来，每一步迭代里：
1. **Decode 不被长时间打断**：长 Prefill 被摊平到多个小步里，流式输出保持丝滑。
2. **算力与显存带宽互补（Piggybacking）**：Decode 反正要把模型权重从 HBM 读一遍，顺手带上几百个 Prefill token 几乎不增加额外的权重读取时间，免费吃掉了空闲的 Tensor Core 算力，把吞吐和延迟的帕累托前沿整体外推。

| 调度策略 | TTFT（首字延迟） | TPOT / ITL（字间延迟） | GPU 算力利用率 |
| :--- | :--- | :--- | :--- |
| **Prefill 优先（无分块）** | 较低 | 长输入到来时剧烈抖动 | 阶段间波动大 |
| **Decode 优先（无分块）** | 新请求可能饥饿 | 稳定 | Decode 阶段算力浪费 |
| **Chunked Prefill（混批）** | 轻微增加（可控） | 高度平稳、无长尾毛刺 | 高（权重读取一次复用） |

## 关键判别点与边界

- **Token Budget（Chunk Size）的甜蜜点**：块太小，单步算力打不满，且长请求每个后续 Chunk 都要反复读取前面已算好的 KV Cache，造成额外的 KV 访存开销；块太大，又会退化回队头阻塞，拖慢 TPOT。通常根据模型规模与 SLO 在 512–4096 之间调优。
- **与 PD 分离（Prefill-Decode Disaggregation）的取舍**：Chunked Prefill 是在**单集群/同卡**内通过时间片混批缓解干扰，部署简单、性价比高；而在超大规模高并发且对 TTFT/TPOT 都有严苛 SLA 的场景，工业界会进一步做 PD 分离，让 Prefill 节点和 Decode 节点物理隔离，但代价是跨机传输 KV Cache 的网络带宽开销。
- **不要与 Prefix Caching 混淆**：Prefix Caching 省掉的是**重复前缀**的计算，而 Chunked Prefill 解决的是**全新长前缀**必须计算时的调度阻塞问题，两者在 vLLM、SGLang 等引擎中默认叠加开启。

## 相关概念与实体

- [[continuous-batching|Continuous Batching]]：迭代级调度框架，Chunked Prefill 是其向“Token 级预算调度”的自然演进。
- [[prefix-caching|Prefix Caching]]：先用前缀缓存跳过可复用部分，再把剩余未命中部分交给 Chunked Prefill 分块执行。
- [[kv-cache-paged-attention|KV Cache 与 PagedAttention]]：支撑分块逐步写入 KV Cache 并在后续 Chunk 中高效读取前序块。
- [[llm-inference-serving|LLM Inference Serving]]：推理服务系统的整体吞吐与延迟（TTFT / TPOT）优化语境。
- [[vllm|vLLM]]：支持 `enable_chunked_prefill` 与可配置 `max_num_batched_tokens` 的主流推理引擎。

## 关联伴读笔记

- [[2026-07-28-continuous-batching-throughput]]
- [[2026-08-09-prefix-caching-shared-context]]
- [[2026-08-10-chunked-prefill-scheduling]]
