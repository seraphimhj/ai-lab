---
title: 残差量化与 Semantic ID（生成式检索）
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [retrieval, embedding, cv, data]
sources: []
---

# 残差量化与 Semantic ID（生成式检索）

**一句话定义**：残差量化（Residual Quantization, RQ）用同一个码本沿着残差递归量化 D 次，把一个连续向量写成一串由粗到细的离散码 `(k_1, ..., k_D)`。RQ-VAE 用它把图像压成更短的 token 序列；TIGER 用它给每个 item 生成有语义层级的 **Semantic ID**，再让模型自回归地把下一个 item 的 ID "生成"出来，即**生成式检索（Generative Retrieval）**。

## 核心机制与直觉

普通 VQ（向量量化）一个位置只查一次码本：码本小，就画质差；码本大，又容易 collapse，序列也压不短。RQ 的办法是"逐层雕刻"：

```text
r_0 = z
for d in 1..D:
    k_d = argmin_k || r_{d-1} - e_k ||     # 在同一个码本里找最近的码
    r_d = r_{d-1} - e_{k_d}                # 把没表达完的残差交给下一层
z ≈ e_{k_1} + e_{k_2} + ... + e_{k_D}
```

第一层定大方向，后面几层在前一层没覆盖的地方补细节。码本大小仍是 K，但组合起来相当于一个 K^D 的"虚拟码本"。RQ-VAE 论文里，这让 256×256 图像的 token 网格从 16×16 压到 8×8×4（空间位置减为 64 个），采样明显变快，重建质量还更好。

**RQ 和 PQ（积量化）不是一回事**：

| 维度 | PQ（Product Quantization） | RQ（Residual Quantization） |
| :--- | :--- | :--- |
| 切法 | 把向量按维度切 M 段，每段独立查码 | 不切向量，递归量化残差 |
| 码本 | M 个独立码本 | D 层共享 1 个码本（RQ-VAE 的做法） |
| 码间关系 | 并行、互不依赖 | 串行，后一个码依赖前一层残差 |
| 典型用途 | ANN 索引压缩（见 [[ann-vector-search]]） | 离散 token 化、分层 ID |

## 从图像 token 到 Semantic ID

TIGER 把同样的 RQ-VAE 用到推荐的 item 上：先用文本编码器把商品内容编成向量，再用 RQ-VAE 量化成 3 个分层码，最后加 1 个码处理碰撞（两个 item 撞到同一前缀时用顺序号区分）。

```text
item 内容 → 内容向量 → RQ-VAE → (c_0, c_1, c_2) + 碰撞码 c_3
用户历史 = [item_1 的 4 码, item_2 的 4 码, ...] → seq2seq 自回归生成下一个 item 的 4 码
```

这带来三个变化：

- **检索从"查找"变成"生成"**：不再在 N 个向量里算最近邻，而是逐码解码。Transformer 的参数本身充当了 item 库的隐式索引。
- **ID 有语义**：前缀相同的 item 属于同一类，冷启动的新 item 也能凭内容算出 Semantic ID。论文里，随机 ID 几乎完全学不会。
- **嵌入表变小**：存储从"每个 item 一个向量"变成"一个共享码本"。

## 关键判别点与边界

- **码本利用率决定上限**：RQ 依赖码本里每个码都被用上。共享码本、随机采样与软标签等训练技巧，都是为了防止 collapse 和量化误差层层累积。RQ-VAE 的消融显示，随机采样和软标签要配套使用，单独用软标签反而变差。
- **碰撞必须闭合**：分层 ID 前缀可能重复，需要额外的碰撞码或查找表，否则一个 ID 会对应一组 item。
- **生成式检索的代价**：解码可能生成不存在的 ID，需要约束解码或查表兜底。item 库一更新，ID 体系可能要重新量化。它在超大规模、频繁更新的库上能不能取代双塔 + ANN，仍要看具体场景。

## 相关概念与实体

- [[ann-vector-search|ANN 向量检索]]：生成式检索要替代的"算相似度 + 近邻搜索"范式。PQ 是 ANN 索引的标准压缩手段。
- [[dense-passage-retrieval|双塔 / 稠密检索]]：TIGER 对比的召回基线，每个 item 一个向量。
- [[transformer-architecture|Transformer]]：RQ-Transformer 和 TIGER 的 seq2seq 解码都建立在它之上。
- [[muvera-fde|MUVERA]]：另一条思路，把多向量相似度压成单向量内积，回到 ANN 基础设施。
- [[text-embedding|文本嵌入]]：TIGER 用文本编码器产出 item 内容向量，作为量化的输入。

## 关联笔记

- [[20260526T154848--paper-rqvae__paper]]：RQ-VAE 论文精读（残差量化、共享码本、RQ vs PQ）
- [[20260526T155343--paper-tiger__paper]]：TIGER 论文精读（Semantic ID、生成式检索、冷启动）
- [[20260528T003300--paper-muvera__paper]]：MUVERA 论文精读（对照 PLAID 里的残差量化压缩）
