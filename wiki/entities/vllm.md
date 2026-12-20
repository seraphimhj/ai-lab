---
title: vLLM
created: 2026-12-20
updated: 2026-12-20
type: entity
tags: [open-source, inference, llm, infra]
sources: []
---

# vLLM

**一句话定义**：vLLM 是起源于 UC Berkeley Sky Computing Lab 的高吞吐开源 LLM 推理与服务引擎，它把操作系统的虚拟内存分页思想搬进显存管理，解决了传统推理框架因 KV Cache 静态预分配导致的显存碎片化与并发瓶颈。

## 核心机制与直觉

在 LLM 自回归生成中，真正卡住吞吐的往往不是算力，而是每个请求的 **KV Cache 显存占用**。传统引擎按 `max_seq_len` 预先划出连续显存，哪怕用户只问了 20 个 token，也要占着 4096 token 的坑位，显存浪费常超过 60%。

vLLM 的核心设计围绕四项协同优化展开：

```text
Incoming Requests ──► Continuous Batching Scheduler (Iteration-level)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
     Chunked Prefill                   Prefix Caching
 (长 Prompt 切片混排，消除首字延迟尖刺)   (公共前缀 KV Block 哈希复用)
              └───────────────┬───────────────┘
                              ▼
                   PagedAttention Engine
         Logical KV Blocks ──► Block Table ──► Non-contiguous Physical VRAM
```

| 核心模块 | 解决的痛点 | 工程直觉 |
| :--- | :--- | :--- |
| **PagedAttention** | KV Cache 内部/外部碎片与无法共享 | 将 KV Cache 切分为固定大小的 Block（如 16 tokens/block），通过 Block Table 做逻辑到物理映射，按需分配、支持 Copy-on-Write 共享 |
| **Continuous Batching** | Static Batching 中的“长尾木桶效应” | 在每次 decode iteration 粒度动态插入新请求、踢出已完成请求，GPU 利用率不再被 batch 里最长的那条序列拖垮 |
| **Prefix Caching** | System Prompt / 多轮对话重复计算 Prefill | 对 KV Block 内容做前缀哈希，命中相同前缀时直接复用物理块，大幅降低 TTFT（首 token 延迟） |
| **Chunked Prefill** | 长上下文 Prefill 独占计算导致 Decode 抖动 | 把长 Prompt 拆成固定 token 预算的 chunk，与正在 decode 的请求拼进同一 batch，平滑 TPOT（每 token 生成延迟） |

## 关键判别点与边界

- **吞吐优先，而非单请求极限低延迟**：vLLM 的最大收益体现在高并发、变长输入输出、多请求共享前缀的在线服务场景。如果只有 `batch_size = 1` 的本地单人交互，PagedAttention 的吞吐优势发挥不出来，轻量级引擎（如 llama.cpp）反而更省事。
- **V1 架构演进与调度开销**：随着模型变小、单步 decode 速度变快，Python 侧的调度器本身可能成为 CPU 瓶颈；vLLM V1 通过独立引擎进程、零开销前缀缓存与更激进的 Chunked Prefill 缓解了控制面抖动。
- **与量化、投机解码的组合取舍**：vLLM 支持 FP8 / AWQ / GPTQ 等量化与投机解码（Speculative Decoding），但在高并发 compute-bound 场景下，投机解码的草稿验证会争抢算力，反而不如低并发 memory-bandwidth-bound 场景收益明显。
- **常见误区**：以为开启 Prefix Caching 就能命中任意位置的重复文本。实际上因果注意力掩码决定了**只有从序列第 0 个 token 开始完全一致的前缀**才能复用 KV Block，中间哪怕改了一个时间戳，后续块都会缓存失效。

## 相关概念与实体

- [[kv-cache-paged-attention|KV Cache 与 PagedAttention]] — vLLM 赖以成名的底层显存虚拟化与分页注意力机制
- [[continuous-batching|Continuous Batching]] — vLLM 调度器实现高并发吞吐的核心迭代级批处理策略
- [[prefix-caching|Prefix Caching]] — 面向 System Prompt 与多轮对话的 KV 块复用优化
- [[chunked-prefill|Chunked Prefill]] — 平衡 Prefill 吞吐与 Decode 尾延迟的关键混排技术
- [[llm-inference-serving|LLM 推理服务]] — vLLM 所处的推理引擎与在线服务系统全景
- [[flash-attention|FlashAttention]] — vLLM 底层依赖的高效 IO-Aware 注意力算子之一

## 关联伴读笔记

- [[2026-07-14-kv-cache-paged-attention]]
- [[2026-07-28-continuous-batching-throughput]]
- [[2026-08-09-prefix-caching-shared-context]]
- [[2026-08-10-chunked-prefill-scheduling]]
