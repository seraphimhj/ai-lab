---
title: Prefix Caching 与共享上下文复用
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [inference, optimization, llm, infra]
sources: []
---

# Prefix Caching 与共享上下文复用

**一句话定义**：Prefix Caching（前缀缓存，亦称 Automatic Prefix Caching / RadixAttention）是在 LLM 推理中把多个请求共享的提示词前缀所对应的 KV Cache 缓存并复用，从而跳过重复的 Prefill 计算、显著降低 TTFT（首字延迟）与显存占用的关键系统优化。

## 核心机制与直觉

在多轮对话、System Prompt、Few-shot 示例、Agent 工具定义或长文档问答场景里，不同请求的前几千个 token 往往完全一致。由于自回归 Transformer 采用因果注意力（Causal Attention），位置 $t$ 的 Key/Value 只依赖 $1 \dots t$ 的前缀，与后面的 token 无关——这为“按前缀复用 KV Cache”提供了数学上的无损保证。

```text
Req A: [System Prompt][Tool Defs][Doc #1][User Q1]
Req B: [System Prompt][Tool Defs][Doc #1][User Q2]
        └──────── 共享前缀（命中缓存，0 Prefill 计算）───────┘  └─ 仅算增量 ─┘
```

工程落地依赖两层结构协同：
- **块级哈希索引（Block-level Hashing）**：结合 PagedAttention 将 KV Cache 切成固定大小的物理块（如 16 或 32 tokens/block），用前缀内容哈希（通常是链式哈希 $H_i = \text{hash}(H_{i-1}, \text{tokens}_i)$）做唯一标识；vLLM 采用哈希表，SGLang 用 Radix Tree（基数树）管理多分支共享前缀。
- **写时复制与 LRU 驱逐**：命中块以只读引用计数共享给多个并发请求；当显存紧张时，仅驱逐引用计数为 0 的冷块（LRU / 树叶节点优先淘汰），不中断在途请求。

| 维度 | 无 Prefix Caching | 启用 Prefix Caching |
| :--- | :--- | :--- |
| **共享前缀计算量** | 每次请求重复算 $O(L_{\text{prefix}}^2)$ | 首次计算，后续近似 $O(0)$ |
| **TTFT（首字延迟）** | 随前缀长度线性/二次飙升 | 仅取决于未命中后缀长度 |
| **显存占用** | $N$ 个并发请求存 $N$ 份相同 KV | $N$ 个请求共享 1 份物理块 |

## 关键判别点与边界

- **严格前缀匹配（Strict Prefix Equality）**：只要前缀第 1 个 token 变了（比如在 System Prompt 开头塞了动态时间戳、随机 Request ID 或打乱了工具列表顺序），整条链式哈希就会全部失效，缓存命中率瞬间归零。
- **“静态在前、动态在后”的 Prompt 编排纪律**：要把不变的 System Prompt、工具 Schema、共享文档放最前面，把用户个性化信息与本轮问题放最后，这是 Agent 和长上下文应用压低成本的第一原则。
- **块对齐与尾块浪费**：命中粒度是块（Block Size）而非单 token，未填满一整个块的末尾前缀无法复用；且当共享前缀极短或请求完全异构时，哈希查找与缓存管理的开销可能抵消收益。
- **跨节点路由依赖**：多机部署下，如果负载均衡器把同一会话的请求随机打到不同 GPU 节点，本地显存缓存会失效，因此往往需要搭配 Prefix-aware Routing（前缀感知路由）或分布式 KV Cache 卸载（CPU/NVMe/远端存储）。

## 相关概念与实体

- [[kv-cache-paged-attention|KV Cache 与 PagedAttention]]：提供分页式物理块管理，是 Prefix Caching 实现零拷贝块共享的底层基础。
- [[chunked-prefill|Chunked Prefill]]：与 Prefix Caching 互补——前者复用已算前缀，后者切分未命中的长前缀以防阻塞 Decode。
- [[continuous-batching|Continuous Batching]]：连续批处理调度层，决定命中缓存的请求如何与在途 Decode 请求拼批执行。
- [[vllm|vLLM]]：主流推理引擎，内置 Automatic Prefix Caching（APC）支持块级前缀哈希复用。
- [[context-engineering|Context Engineering]]：在应用层通过稳定上下文布局来最大化 Prefix Cache 命中率。

## 关联伴读笔记

- [[2026-07-14-kv-cache-paged-attention]]
- [[2026-08-09-prefix-caching-shared-context]]
- [[2026-08-10-chunked-prefill-scheduling]]
