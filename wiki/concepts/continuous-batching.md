---
title: 连续批处理（Continuous Batching）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [inference, optimization, llm, infra]
sources: []
---

# 连续批处理（Continuous Batching）

**一句话定义**：连续批处理（又称 Iteration-level Scheduling / 迭代级调度）是在大模型推理中**每生成一个 token 就重新动态组批**的调度机制——只要某条请求吐出结束符立刻释放槽位并补进新请求，彻底消除传统静态批处理中“短请求干等长请求”的算力空转。

## 核心机制与直觉

在传统的**静态批处理（Static / Request-level Batching）**里，一个 Batch 一旦打包送进 GPU，必须等里面**最长**的那条请求完全生成结束，整个 Batch 才能释放并接下一批请求。由于用户输出长度极度不均（有的 20 个字，有的 2000 个字），大量 GPU 槽位都在做无意义的 Padding 空转。

连续批处理（最早由 Orca 论文系统提出，并在[[vllm|vLLM]]等引擎中成为标配）把调度粒度从**请求级（Request-level）**细化到了**迭代级（Iteration-level）**：每完成一步前向推理（即每多吐 1 个 token），调度器立刻检查是否有请求结束、是否有新请求在队列等待，实时完成插拔。

```text
  静态批处理 (Static Batching) — 短请求干等，大量 Padding 浪费
  Req 1: [P][D][D][EOS]  ---- 空等 ----  ---- 空等 ----  | 才能接 Req 4
  Req 2: [P][D][D][D][D][D][D][D][D][EOS]                |
  Req 3: [P][D][D][D][EOS] ---- 空等 ----  ---- 空等 ---- |

  连续批处理 (Continuous Batching) — 迭代级插拔，GPU 始终满载
  Slot A: [R1: P][D][D][EOS] | [R4: P][D][D][D][D][EOS]
  Slot B: [R2: P][D][D][D][D][D][D][D][D][EOS]
  Slot C: [R3: P][D][D][D][EOS] | [R5: P][D][D][EOS] | [R6: P]...
```

之所以能做到“不同长度、不同进度的请求混在一个 Batch 里一起算”，关键在于把算子拆开处理：
- **线性层（QKV 投影、FFN、LM Head）**：本质是逐 token 独立的矩阵乘法，直接把所有活跃请求当前步的 token 拼成一个大张量一起做 GEMM，完全不需要 Padding；
- **Attention 层**：各请求历史长度不同，借助[[kv-cache-paged-attention|PagedAttention]]分别读取各自的非连续 KV 块，互不干扰。

| 对比维度 | 静态批处理 | 连续批处理 |
|---|---|---|
| 调度粒度 | 整个请求完成（Request-level） | 单步 Token 生成（Iteration-level） |
| 队头阻塞 | 严重（短请求陪跑长请求） | 消除（先完先走，新请求即插即用） |
| 有效吞吐量 | 低（长尾长度分布下大量空转） | 高（实测常见 **2x–10x+** 吞吐提升） |
| 排队延迟（Queueing Delay） | 高（新请求必须等整批结束） | 低（任意槽位空出即可接入） |

## 关键判别点与边界

- **纯连续批处理仍有 Prefill 阻塞问题**：当一个带有超长 Prompt（如 16K token）的新请求插队进来做 Prefill 时，如果整段一次性算完，同 Batch 里正在 Decode 的其他请求会被卡住几百毫秒，导致 TPOT 尖刺。现代调度器必须搭配[[chunked-prefill|分块预填充]]（Chunked Prefill）或 PD 分离（Prefill-Decode Disaggregation）来解耦两类负载。
- **抢占与换出（Preemption）是必须的兜底机制**：因为输出长度不可预知，高并发下所有活跃请求的 KV Cache 可能突然撑爆显存。调度器必须具备抢占能力——暂停低优先级请求，将其 KV Cache 换出到 CPU 内存（Swap）或直接丢弃后续重算（Recompute），等显存释放后再恢复。
- **依赖分页显存管理**：没有[[kv-cache-paged-attention|PagedAttention]]，动态插拔请求很快就会把显存切碎；两者是现代高吞吐推理引擎的“黄金搭档”。
- **吞吐与单请求延迟的经典权衡**：Batch 塞得越满，系统总吞吐（tokens/s）越高，但单次前向耗时也会随 Batch 增大而小幅上升；生产配置常通过 `max_num_seqs` 和 `max_num_batched_tokens` 在 SLA 延迟红线与成本效率间划定边界。

## 相关概念与实体

- [[llm-inference-serving|LLM 推理服务]]：连续批处理是现代推理服务突破吞吐瓶颈的基础调度架构。
- [[kv-cache-paged-attention|KV Cache 与 PagedAttention]]：为连续批处理提供无碎片、按需分配的动态显存底座。
- [[chunked-prefill|分块预填充]]：解决连续批处理中长 Prefill 抢占算力、拖慢 Decode 延迟的关键补丁。
- [[prefix-caching|前缀缓存]]：在连续批处理高频接入新请求时，复用公共提示词 KV 以进一步压缩首字延迟。
- [[vllm|vLLM]]：将连续批处理与 PagedAttention 结合并推向工业界事实标准的开源引擎。

## 关联伴读笔记

- [[2026-07-14-kv-cache-paged-attention]]
- [[2026-07-28-continuous-batching-throughput]]
- [[2026-08-10-chunked-prefill-scheduling]]
