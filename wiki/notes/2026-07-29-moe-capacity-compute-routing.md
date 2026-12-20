# MoE：把参数量和每-token 计算量解耦，一次路由要还的两笔账

> 脉络：预训练与推理系统主线。承接 [[2026-07-16-chinchilla-scaling-laws|07-16]] 的 [[chinchilla|Chinchilla]]（参数量与数据量如何分算力），追问当总参数量不再等于每-token 激活参数量时，旧账本该怎么改写。参考：Switch Transformer (Fedus et al., 2021) 与 [[mixtral|Mixtral of Experts]] (Jiang et al., 2024)。

在 Dense [[transformer-architecture|Transformer]] 里，想让模型多装点知识就得加参数，但参数一涨，每个 token 的前向 FLOPs 和显存开销会同步跟着涨——容量和算力被死死焊在一起。部署一个 100B 模型，哪怕只回答一句“今天星期几”，每个 token 也得把 100B 参数全算一遍。

**一句话结论**：[[mixture-of-experts|MoE（Mixture of Experts）]]通过**稀疏激活**把“总知识容量”和“每-token 计算量”拆开，每个 token 只走少数几个专家；但这不是免费午餐，省下的算力要拿**训练时的负载均衡账**和**推理时的显存与跨卡通信账**去还。

```text
Dense Transformer
  每个 token -> 同一组 FFN 参数
  参数增大   -> 每-token FLOPs 同步增大

Sparse MoE Transformer
  每个 token -> router -> top-k experts -> 加权合并
                      |
                      +-> 收益：总容量与激活计算部分解耦
                      |
                      +-> 账 1：流量不均 / 专家坍缩 / 容量溢出
                      |
                      +-> 账 2：全体权重驻留 / all-to-all 通信

最终问题
  scaling law 里的 N，究竟应算总参数、激活参数，还是二者都算？
```

---

## 1. MoE 真正解耦的是什么

把一层 Transformer 粗拆成两块：attention 负责 token 之间交换信息，FFN 负责对每个 token 做非线性变换。MoE 通常不是把整层复制多份，而是只把 **FFN 子层**替换成一组并行的 expert（专家）。

Dense 里，每个 token 走同一个 FFN：`h -> FFN(h) -> output`。MoE 里，每个 token 先经 router 打分，再只进 top-k 个专家并加权合并：

```text
                   +-> Expert 1 --+
h -> Router -> top-k               +-> weighted sum -> output
                   +-> Expert 6 --+
```

公式写法很简单：

```text
y = sum over i in TopK(x) of g_i(x) * E_i(x)
```

其中 `E_i` 是第 `i` 个专家（通常是一套独立的 FFN 参数），`g_i(x)` 是 router 给该专家分配的门控权重，`TopK(x)` 只保留得分最高的 `k` 个专家。

可以这样理解：**总参数量决定仓库里摆了多少货架，top-k 决定每个 token 实际逛几排货架。** 所谓 *sparsely activated*（稀疏激活），重点不是权重矩阵本身稀疏，而是一次前向只激活参数全集的一小部分。

**一个常见误区**：MoE 解耦的只是“专家总容量”和“专家部分的每-token 计算”，并没有把整网成本都按比例缩小。假设一个模型有 64 个等大专家、每次激活 2 个，专家容量与专家激活计算之比确实是 `64 / 2 = 32`，但这绝不意味着端到端能加速 32 倍——attention、[[text-embedding|embedding]]、LM head 仍是共享的 dense 计算，router、token 重排和跨卡通信还会引入新开销。

---

## 2. Router 到底在干什么

拿到 token 的隐状态 `h`，router 先做一次很轻量的线性投影，再过 softmax：

```text
router_logits = W_r * h
p = softmax(router_logits)
```

`p_i` 表示当前 token 对第 `i` 个专家的偏好，接着选 top-1 或 top-2：
- **Switch Transformer** 砍到 top-1：每个 token 只进一个专家，尽量压低路由和通信复杂度。
- **Mixtral 8x7B** 用 top-2：每个 token 走两个专家再加权合并，多花一点计算换更丰富的组合能力。

注意，这些专家不是人工贴标签训出来的“数学专家”“代码专家”。router 和 experts 是联合优化的，分工自发涌现——事后分析可能会看到某些专家偏好特定句法、标点或领域，但不保证有干净稳定的语义边界。

在硬件上，一个 batch 的执行也不是逐 token 调 Python 分支，而是真实的数据搬运流水线：

```text
1. router 给所有 token 分桶
2. 按目标专家重排 token
3. 各设备上的专家批量计算
4. 把结果送回 token 原位置
5. top-k 结果加权合并
```

第 2 步和第 4 步，就是后面通信账的直接源头。

---

## 3. 第一笔账：训练侧的负载均衡

### 3.1 专家坍缩（Expert Collapse）

训练初期，如果专家 A 碰巧比别的专家表现略好，router 就会多派一点 token 给它；A 拿到更多梯度、收敛更快，router 就会更偏爱它。正反馈一旦形成：

```text
略好 -> 更多 token -> 更多训练 -> 更好 -> 更多 token
```

最后少数热门专家被挤爆，其余专家长期吃不到梯度、沦为死参数。总参数量看着很唬人，有效容量却退化成几个专家——这就是 **expert collapse**。

### 3.2 Auxiliary Load-Balancing Loss

Switch Transformer 加了一项辅助损失来拉平流量：

```text
f_i = 实际被分到专家 i 的 token 比例
P_i = router 给专家 i 的平均概率
L_aux = alpha * N * sum_i(f_i * P_i)
```

`N` 是专家总数，`alpha` 是权重。当实际流量 `f_i` 和概率质量 `P_i` 同时堆在少数专家上时，乘积和会变大；最小化它就能把流量推向均匀。

这项损失不是逼所有专家学一样的东西，它只管**工作量别极端失衡**。不过 `alpha` 调得过猛也会有副作用：如果数据分布本身就不均匀，强行一碗水端平反而会破坏专家的自然分工。

### 3.3 Capacity Factor 与 Token Dropping

为了方便静态编译和显存对齐，工程上通常给每个专家设一个容量上限。以 top-1 为例：

```text
expert_capacity ~= capacity_factor * tokens_in_batch / num_experts
```

比如一个 batch 有 1000 个 token、8 个专家、`capacity_factor = 1.25`，每个专家容量向上取整约 157，总预留槽位 1256。
- `capacity_factor` 设大：溢出少，但空槽和无效计算多；
- `capacity_factor` 设小：显存和算力紧凑，但热门专家容易爆槽，溢出的 token 要么被丢弃（**token dropping**）、直接跳过该层走残差，要么改派，损害训练质量。

有人会问：“既然均匀这么重要，干脆轮询（round-robin）把 token 平均分给各专家不就行了？”不行。轮询确实完美均衡，却丢掉了**内容条件化计算**——MoE 的核心价值是让不同 token 走不同参数。真正难的是同时满足两件事：**让 router 有选择性，又不让选择性演化成拥堵。**

---

## 4. 第二笔账：Serving 侧的显存与通信

### 4.1 不激活，不等于不用驻留

每个 token 只算 top-k 个专家，不代表其余专家可以从显存里消失。低延迟 [[llm-inference-serving|serving]] 时，你无法预知下一个 token 会路由到谁，所有专家权重都必须常驻在 GPU 或可高速访问的设备里。

这就造就了 MoE 典型的反差组合：**每-token FLOPs 很低，总权重显存依然很高。** 以 Mixtral 8x7B 为例，总参数约 46.7B，每 token 激活约 12.9B。它不是“一个只占 12.9B 显存的小模型”，而是“需要扛住 46.7B 权重驻留、每个 token 只走其中一条路径的大容量模型”。[[model-quantization|量化]]能省显存字节数，但改变不了“全集必须待命”的事实。

### 4.2 Expert Parallelism 与 All-to-All 通信

单卡塞不下全部专家时，通常会做 **expert parallelism（专家并行）**，把不同专家切到不同卡上。但 router 是按 token 内容动态选专家的，结果每张卡上的 token 都可能要去其他任意卡：

```text
GPU 0 tokens -> experts on GPU 1,2,3
GPU 1 tokens -> experts on GPU 0,2,3
GPU 2 tokens -> experts on GPU 0,1,3
GPU 3 tokens -> experts on GPU 0,1,2
```

这就是 **all-to-all（全互连交换）**。如果卡间带宽不够（比如只有 PCIe 或跨机以太网），或者小批量消息太碎，通信耗时就会直接吃掉稀疏计算省下来的 FLOPs。

这也解释了一个 serving 反直觉：
- **大 batch / 高并发**：每个专家能分到足够多 token，GEMM 矩阵乘吃得饱，通信延迟也能摊薄；
- **小 batch / 低并发**：每个专家只分到零星几个 token，kernel 启动和通信开销摊不掉，理论 FLOPs 优势未必能兑现成低延迟。

这和 [[2026-07-28-continuous-batching-throughput|07-28]] 的 [[continuous-batching|continuous batching]] 刚好接上：对 MoE 来说，continuous batching 不仅能填满 GPU，还能扩大每轮可供分桶的 token 池，让各个专家的 batch 更饱满——当然，并发拉高也会同步推高显存和通信压力，仍需联合权衡。

### 顺手看一个同构：MoE 和 RAG 是同一个形状

```text
MoE：先路由到少数专家，再执行参数计算
RAG：先检索少数文档，再执行上下文计算
```

两者都是靠“先挑小子集”来撑大总容量，失败模式也完全一样：**路由错了，后面算得再准都白搭；路由太集中，热门节点拥堵；候选全集哪怕这次没用上，也照样要花存储和索引成本。** 区别在于 [[retrieval-augmented-generation|RAG]] 路由外部知识，MoE 路由内部参数。所以评测 router 也不能只盯端到端 loss，还得单独看选择质量、负载分布和失败切片。

---

## 5. MoE 如何改写 Chinchilla 的账本

Dense [[scaling-laws|scaling law]]（见 07-16）的直觉很干净：算力预算 `C` 近似正比于 `N * D`，核心是在参数量 `N` 和训练 token 数 `D` 之间分钱。

到了 MoE，`N` 至少裂成了两个量：
- `N_total`：总参数量，决定知识容量和权重显存/检查点大小；
- `N_active`：每-token 激活参数量，决定单步前向计算量。

账本随之拆开：

```text
训练 FLOPs        主要跟 N_active * D 走
权重显存 / 检查点  主要跟 N_total 走
通信与路由开销     跟专家布局、top-k、batch、网络走
模型质量           同时受 N_total、N_active、D、路由质量影响
```

这给 scaling 增加了一个新自由度：固定相近的训练 FLOPs，可以通过增加专家数拉大 `N_total`，而不必等比例增加 `N_active`。但千万别把 Chinchilla 粗暴改写成“把 `N` 换成 `N_active`”——那样既丢掉了 `N_total` 对 loss 的贡献，也忽略了路由和通信约束。MoE 的算力分配至少是四变量问题：`D`、`N_active`、`N_total` 以及硬件可承受的路由/通信开销 `H`。

所以“MoE 训练更便宜”只说对了一半。更准确的说法是：**在相近的每-token 激活计算下，MoE 能提供更大的总参数容量；至于实际训练和推理是否更划算，取决于负载均衡、token dropping、通信环境和硬件利用率。** 如果一份报告只报 FLOPs，不报总参数、激活参数、专家布局、互连带宽和实测吞吐，它的“更高效”结论经不起推敲。

---

## 6. 落地部署的六问清单

假设线上有两个候选模型：
- **A（Dense）**：总参数 30B，每 token 激活 30B
- **B（MoE）**：总参数 100B，每 token 激活 25B

绝不能凭 `25B < 30B` 就拍板选 B 更快，至少要逐项核对六件事：

1. **显存驻留**：100B 全部权重按什么精度放？单机能不能装下？
2. **设备与互连**：专家要不要跨卡/跨机？互连是 NVLink、PCIe 还是普通网络？
3. **Batch 饱满度**：当前线上并发配合 top-k，每轮每个专家能分到多少 token？矩阵乘吃得饱吗？
4. **负载偏斜**：真实流量下，热门专家会不会拖垮尾延迟？
5. **业务目标**：要的是单请求极致低延迟，还是高并发总吞吐？
6. **质量对齐**：两个模型是否在同任务、同质量水平下对比？

Dense 模型把容量、计算、显存捆在一起；MoE 把它们拆开让你分别调旋钮，但没有让任何一个凭空消失。

---

## 留个思考

如果 router 决定了每个 token 能访问哪部分参数，那么模型的“知识”究竟主要存在专家权重里，还是存在 router 划分输入空间的方式里？当路由出错导致答非所问时，应该把它诊断为检索失败、容量不足，还是训练目标错配？

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| Mixture of Experts (MoE) | 专家混合模型 | 用路由器为每个 token 稀疏选择少数 FFN 专家 |
| sparse activation | 稀疏激活 | 每次前向只使用总参数的一小部分 |
| router / gating network | 路由器 / 门控网络 | 根据 token 隐状态给专家打分并选 top-k |
| top-k routing | 前 k 路由 | 每个 token 只进入得分最高的 k 个专家 |
| expert collapse | 专家坍缩 | 流量集中到少数专家，其他专家失去训练机会 |
| auxiliary load-balancing loss | 辅助负载均衡损失 | 抑制专家流量极端偏斜的训练目标 |
| capacity factor | 容量因子 | 每个专家预留 token 槽位相对平均流量的倍率 |
| token dropping | token 丢弃 | 专家容量溢出后，部分 token 无法正常经过该专家 |
| expert parallelism | 专家并行 | 将不同专家切分部署到不同设备 |
| all-to-all | 全互连交换 | 各设备按路由结果互相发送 token 激活 |
| N_total / N_active | 总参数 / 激活参数 | 分别近似对应容量存储与单-token 参数计算规模 |

## 延伸阅读

1. **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity**：重点看 Section 2 的 top-1 routing、expert capacity 与 auxiliary loss。<https://arxiv.org/abs/2101.03961>
2. **Mixtral of Experts**：重点看 Section 2 架构描述与“总参数 46.7B、每 token 使用 12.9B”的容量/激活区分。<https://arxiv.org/abs/2401.04088>
3. 与 07-16 笔记并读：`2026-07-16-chinchilla-scaling-laws.md`。带着一个问题看：dense scaling law 的参数轴拆成 `N_total` 与 `N_active` 之后，数据最优配比还会保持原来的形状吗？
