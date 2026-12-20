---
title: 投机解码（Speculative Decoding）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [inference, optimization, llm, infra]
sources: []
---

# 投机解码（Speculative Decoding）

**一句话定义**：投机解码是一种**无损加速**大模型自回归生成的推理技术——先用轻量“草稿模型”一口气猜出未来 $K$ 个 token，再让大目标模型在**单次前向传播**里并行验证，用 GPU 闲置的算力换取显著更低的逐字生成延迟。

## 核心机制与直觉

为什么大模型 Decode 慢？因为每生成 1 个 token，GPU 都必须把几十 GB 的权重从显存（HBM）完整读一遍，而只做 1 个 token 的矩阵乘法，**计算单元 90% 以上的时间都在等显存带宽**（Memory-bandwidth Bound）。

投机解码抓住了这个核心不对称性：**大模型一次前向算 1 个 token 和并行验证 5 个 token，耗时几乎差不多**（因为权重只读一次）。于是整个过程拆成“小快灵起草 + 大模型批改”两步：

```text
  Step 1 (Draft, 串行 K 次, 极快):
    小模型 q 连续猜 K=4 个词: [t1, t2, t3, t4]

  Step 2 (Verify, 并行 1 次, 耗时 ≈ 算 1 个词):
    大模型 p 一次前向同时给出 5 个位置的概率分布 p(·|prefix), p(·|t1)...p(·|t1..t4)

  Step 3 (Rejection Sampling, 严格无损):
    逐个检查: t1 ✓  t2 ✓  t3 ✗ (按残差分布重采 t3')  t4 丢弃
    ==> 单次大模型前向，实际产出 3 个完全服从大模型分布的 token！
```

数学上，为了保证输出分布与大模型 $p(x)$ **严格一致**（连随机采样时的概率分布都不变），验证阶段采用修正拒绝采样（Modified Rejection Sampling）：
- 若 $q(x) \le p(x)$：直接接受草稿 token $x$；
- 若 $q(x) > p(x)$：以概率 $\frac{p(x)}{q(x)}$ 接受；
- 一旦在某位拒绝，立即从归一化残差分布 $\operatorname{norm}\big(\max(0,\, p(x) - q(x))\big)$ 中重采一个修正 token，并丢弃后续草稿。

即便草稿全被拒，保底也能产出 1 个 token；平均每轮期望产出长度约为 $\frac{1 - \alpha^{K+1}}{1 - \alpha}$（$\alpha$ 为平均接受率），典型场景可获得 **1.5x–3x 的无损延迟加速**。

常见草稿来源演进：

| 方案路线 | 草稿来源 | 优点 | 典型局限 |
|---|---|---|---|
| 独立小模型（Draft Model） | 同词表同系列小参数模型 | 实现直观、无需改大模型 | 需额外维护小模型显存与对齐词表 |
| 自投机 / 多头预测（Medusa / EAGLE） | 在大模型顶层挂轻量预测头或复用隐藏状态 | 无需独立模型、特征对齐度高 | 需针对目标模型轻量微调预测头 |
| N-gram / Prompt Lookup | 直接从输入上下文或检索库匹配续写 | 零额外参数与算力开销 | 仅在摘要、代码编辑、RAG 复述等高重复场景有效 |

## 关键判别点与边界

- **只吃“带宽瓶颈”的红利，大 Batch 下收益会递减甚至倒挂**：投机解码本质是把空闲算力填满。在低并发、低 Batch Size 时提速极明显；一旦在线服务处于高并发、大 Batch（GPU 已逼近 Compute-bound），验证 $K$ 个草稿会挤占算力预算，反而可能拖慢系统总吞吐。
- **接受率 $\alpha$ 是生死线**：草稿模型与目标模型分布越贴近（如代码补全、结构化输出、低 temperature 采样），$\alpha$ 越高，加速越猛；高温度创意写作或领域失配时，$\alpha$ 暴跌，草稿成本反而变成纯拖累。
- **草稿步数 $K$ 需动态调节**：$K$ 太小没吃满并行验证红利，$K$ 太大则尾部草稿被丢弃的概率高且串行起草耗时长；现代引擎会根据历史接受率自适应调整 $K$。
- **与 KV Cache 的协同**：被拒绝的草稿 token 所产生的[[kv-cache-paged-attention|KV Cache]]必须及时回滚丢弃，否则会污染后续生成；在树状投机（Tree Attention，如 Medusa/EAGLE）中还需构造特殊 Attention Mask。

## 相关概念与实体

- [[llm-inference-serving|LLM 推理服务]]：投机解码是降低推理服务 TPOT（每 token 生成延迟）的核心手段。
- [[kv-cache-paged-attention|KV Cache 与 PagedAttention]]：投机解码的根因在于 Decode 阶段读权重与 KV Cache 受限，且需要支持草稿 KV 回滚。
- [[continuous-batching|连续批处理]]：与投机解码存在资源权衡——高并发批处理偏重吞吐，投机解码偏重低并发延迟。
- [[importance-sampling|重要性采样]]：投机解码的拒绝采样与分布对齐机制在概率思想上与其同源。
- [[model-quantization|模型量化]]：另一种降低显存带宽搬运量的正交优化手段，可与投机解码叠加使用。

## 关联伴读笔记

- [[2026-07-14-kv-cache-paged-attention]]
- [[2026-07-23-speculative-decoding-latency]]
- [[2026-07-28-continuous-batching-throughput]]
