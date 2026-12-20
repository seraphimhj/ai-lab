# 投机解码：用小模型猜，大模型一次并行验

> 脉络：推理系统主线——接 [[2026-07-14-kv-cache-paged-attention|07-14]] 的 [[kv-cache-paged-attention|KV cache]]「显存账」与 PagedAttention，今天算自回归生成的「延迟账」。来源：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*（arXiv:2211.17192）；Cai et al., *Medusa*（arXiv:2401.10774）。

哪怕上了 KV cache、换了顶配 GPU，大模型的逐字吐出速度依然慢得让人焦躁。监控一看，GPU 的显存带宽跑满了，算力利用率却趴在地板上。原因很直接：KV cache 只省掉了旧 token 的重算，没打破自回归的串行依赖——每吐一个新 token，都得把几十 GB 的权重从显存搬一遍。

**[[speculative-decoding|投机解码]]（speculative decoding）的思路不是让大模型少干活，而是让一个便宜的 draft 模型先串行猜出 $k$ 个候选，再让大模型在一次前向里并行核验。** 它本质上是用更多总计算量（FLOPs）换更少的串行轮次，而收益上限完全卡在「候选被接受的概率 $\alpha$」上。

```text
普通解码：
  大模型 -> token 1 -> 大模型 -> token 2 -> 大模型 -> token 3
             wait                    wait

投机解码：
  小模型串行猜 k 个候选
          |
          v
  大模型一次并行验证 k 个位置
          |
          +-- 接受最长正确前缀
          +-- 在首个拒绝处纠正
          +-- 进入下一轮

延迟收益 = 每轮平均产出的 token 数 / (一次验证成本 + draft 成本 + 调度成本)
```

---

## 一、生成为什么慢：欠下的是串行依赖债

Leviathan et al. 论文开篇一句话点破痛点：

> “Decoding K tokens takes K serial runs of the model.”

训练和 prompt prefill 时，整段 token 都在手里，GPU 可以并行吃掉几千个位置。到了 decode 阶段，第 $t+1$ 个 token 依赖第 $t$ 个 token 的采样结果，$t$ 没落地，$t+1$ 就没法算。

这正好是 07-14「显存账」的另一面：

```text
KV cache 解决：过去的 K/V 不要重算
它没有解决：未来 token 必须一个接一个确认
```

单 token decode 通常是 **memory-bound** 的：每次只算一个位置，却要把整台大模型的权重搬过计算单元，GPU 的 Tensor Core 大部分时间在空转。真正贵的不是这个 token 的乘加运算，而是为每个 token 单独发动一次整台大机器。

---

## 二、把串行债改写成批量验证

设目标大模型为 $p$，便宜的 draft 模型为 $q$。每轮分三步：

1. $q$ 自回归猜出 $k$ 个候选 token：$x_1, x_2, \dots, x_k$。
2. 把这 $k$ 个候选一起塞给 $p$；由于候选序列已经写定，$p$ 可以像跑一次短 prefill 一样，并行算出每个位置的目标概率分布。
3. 从左到右核验，接受最长正确前缀；遇到第一个被拒位置就当场纠正，进入下一轮。

这里的关键区别在于「生成」和「评分」：生成第 $i$ 个 token 时，前面的词还没定，只能等；验证时，$k$ 个候选全写在纸上了，大模型可以一次性给这 $k$ 个位置打分。

因此，“验证比生成便宜”并不是每个 token 的 FLOPs 神奇地变少了，而是把 $k$ 个位置合进一次大模型调用，**摊薄了权重读取、kernel launch 和同步开销**。总 FLOPs 甚至可能变多，但用户的等待时间（wall-clock latency）降了下来：

```text
算力效率：完成任务总共花了多少 FLOPs / 电量
延迟效率：用户等了多少毫秒

投机解码通常是牺牲前者，换取后者。
```

---

## 三、精确采样：怎么保证加速不偷换输出分布

如果温度为 0（greedy decoding），核验很简单：候选等于大模型该位置的 argmax 就收，不等就改。

但一旦开启随机采样，就不能把“不是大模型第一名”的候选一律毙掉，否则输出分布会变歪。设 draft 对候选 $x$ 给出的概率是 $q(x)$，目标模型给出的是 $p(x)$，精确投机采样（rejection sampling）按以下概率接受 $x$：

```text
accept(x) = min(1, p(x) / q(x))
```

直觉很清楚：

- 如果 $q(x) \le p(x)$（小模型没比大模型更偏爱 $x$），直接 100% 接受；
- 如果 $q(x) > p(x)$（小模型过度推销了 $x$），只按 $p(x)/q(x)$ 的比例接受；
- 一旦被拒，不能直接从 $p$ 重采，而是从归一化后的残差分布 $\max(0, p - q)$ 里采样。

这一增一减刚好把偏差抵消干净，最终吐出的 token **严格服从目标分布 $p$**（原论文强调 *"without any changes to the outputs"*）。经典投机解码是**无损推理调度算法**，不是[[model-quantization|量化]]那类有损压缩。如果工程实现改用“足够合理就收”的启发式规则，速度可能更快，但已经放弃了分布等价，评测时必须和无损方案分开算账。

---

## 四、接受率 $\alpha$ 是加速比的总闸门

设每个 draft token 被接受的平均概率为 $\alpha$，并先做一个简化假设：各位置接受近似独立；每轮猜 $k$ 个，且全部通过后大模型顺手多吐 1 个 bonus token。那么每轮平均推进的 token 数就是一串等比数列：

```text
E[tokens per round]
  = 1 + alpha + alpha^2 + ... + alpha^k
  = (1 - alpha^(k+1)) / (1 - alpha)
```

道理很简单：每轮保底拿 1 个有效 token（就算第 1 个被拒，大模型也会当场吐出纠正后的第 1 个）；拿第 2 个需要第 1 个过关（概率 $\alpha$）；拿第 3 个需要前两个都过关（概率 $\alpha^2$）；以此类推。

举个具体数：设 $k=4$，draft 每步成本是大模型单步的 0.1 倍，且暂时把一次批量验证近似看成一次大模型调用：

| 平均接受率 $\alpha$ | 每轮平均推进 token | 理想化加速比 |
|---:|---:|---:|
| 0.5 | 1.9375 | 1.38x |
| 0.8 | 3.3616 | 2.40x |
| 0.9 | 4.0951 | 2.93x |

注意表头写的是“理想化”。真实分母里还有批量验证随 $k$ 增长的开销、draft 的 KV cache、候选搬运和调度成本，所以绝不能看到“一次验 5 个位置”就喊 5 倍加速。

这也解释了为什么 $k$ 不能无脑调大：第 $i$ 个候选能派上用场的前提是前面 $i-1$ 个全过关，存活率按 $\alpha^{i-1}$ 指数衰减。$\alpha=0.5$ 时，第 4 个候选真正用上的概率只剩 $0.5^3 = 12.5\%$，草稿拉太长只会白烧算力和显存，大部分都在前面被截断了。

---

## 五、Medusa：去掉独立小模型，让大模型自己长“预判头”

养一个独立 draft 模型在工程上很烦：要额外加载权重、维护第二份 KV cache、编排两个模型调度，而且 $q$ 和 $p$ 越不像，$\alpha$ 越惨。

Medusa 的做法是在原模型最后的 hidden state 上直接挂几个轻量的 decoding heads：Head 1 猜 $t+1$，Head 2 猜 $t+2$，Head 3 猜 $t+3$……然后把各头给出的多条候选拼成一棵共享前缀的候选树，用 **tree attention** 一次喂给主干模型并行验：

```text
同一 hidden state
  +-- head 1 -> 猜位置 t+1
  +-- head 2 -> 猜位置 t+2
  +-- head 3 -> 猜位置 t+3
                |
                v
         candidate tree
                |
                v
       backbone parallel verify
```

它省掉了独立 draft 模型，代价是更远位置的 head 看不到前面位置实际采出来的 token，条件信息更弱，只能靠保留多分支候选树来补命中率。Medusa 论文也明确区分了 **rejection sampling**（守住原分布）和 **typical acceptance**（用“足够合理”的阈值换更长接受长度和更高速度，放弃严格分布等价）。

---

## 六、什么时候会反而更慢？工程上线盯什么指标

投机解码不是装上就快的免费午餐，下面五种情况很容易把收益吃干抹净：

1. **draft 和目标模型对不上胃口**：高温开放采样、跨语言切换、代码里的稀有标识符都会把 $\alpha$ 拉垮。
2. **draft 本身太贵**：小模型再小也是串行跑 $k$ 步，如果成本比压不下来，省下的大模型轮次全贴给草稿了。
3. **$k$ 选太大**：远端候选边际存活率极低，白占算力和显存。
4. **高并发已经把 GPU 算力填满**：投机验证增加了单请求的总计算量；低并发下能救单请求延迟，但高并发满载时会拉低系统总吞吐，请求在队列里等得更久，端到端延迟反而恶化。
5. **验证路径实现粗糙**：attention mask、候选树和 KV cache 剪枝如果引入大量显存拷贝，理论并行度兑现不了。

因此线上压测不能只看一个笼统的 `tokens/s`，至少要拆开盯这七项：

```text
acceptance rate by position          # 各位置的接受率衰减曲线
accepted tokens per verification     # 每轮实际推进多少 token
cost(draft) / cost(target decode)    # 草稿相对成本
verification latency as k changes    # 验证耗时随 k 的增长
inter-token latency (ITL)            # 单请求吐字间隔
throughput under target concurrency  # 目标并发下的总吞吐
output-distribution / quality check  # 分布或任务质量是否回退
```

顺便把 07-14 的 PagedAttention 接上：PagedAttention 解决的是**空间账**（同一时刻能塞进多少并发请求），投机解码解决的是**时间账**（单个请求要跑多少轮串行大模型）。两者抢的是同一批 GPU 算力和显存带宽，必须在真实线上并发分布下联合压测。

### 顺手拆一个类比和一个反驳

- **和 CPU speculative execution 的区别**：骨架一样——先押高概率路径干未来的活，猜对省等待，猜错回滚。但 CPU 分支预测猜的是一条确定路径；随机 LLM 解码必须靠 rejection sampling + 残差采样，守住**整个概率分布**，而不只是“看着差不多”。
- **最强反驳：“总 FLOPs 变多了，这只是把成本藏起来，不算真提效。”** 这话不能一棍子打死，要看目标函数：如果业务要单请求低延迟、且单 token decode 严重 memory-bound，拿原本闲置的算力换更少的权重搬运轮次，是划算的 Pareto 交换；如果集群已经高并发满载、你追求的是每瓦总吞吐，那这个反驳完全成立。

---

## 延伸思考

当系统为了更快而把 rejection sampling 换成 typical acceptance（接受“足够合理”而非严格同分布的候选），它就从无损调度跨进了近似推理。这部分多出来的“质量债”，应该用解码器局部的 KL/概率差异来度量，还是必须回到用户任务的端到端成功率来验收？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| autoregressive decoding | 自回归解码 | 下一个 token 依赖此前已生成前缀 |
| draft model | 草稿模型 | 低成本提出未来候选的小模型 $q$ |
| target model | 目标模型 | 最终定义输出分布的大模型 $p$ |
| verification | 验证 | 目标模型一次前向并行评估多个候选位置 |
| rejection sampling | 接受-拒绝采样 | 通过概率校正保持目标分布严格不变 |
| acceptance rate | 接受率 | draft token 通过目标模型核验的平均概率 $\alpha$ |
| bonus token | 奖励 token | 草稿全通过后，目标模型顺手多产出的 1 个 token |
| tree attention | 树形注意力 | 共享候选前缀、并行验证多分支的注意力结构 |
| memory-bound | 内存带宽受限 | 耗时主要卡在权重/数据搬运而非乘加峰值 |

## 延伸阅读

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*（arXiv:2211.17192）：对照读 Algorithm 1 与 Theorem 3.8，把 `accept(x) = min(1, p/q)` 和期望 token 数推导逐行过一遍。
- Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*（arXiv:2401.10774）：重点看第 2 节，对比 rejection sampling 与 typical acceptance 究竟在哪一步放弃了分布等价。
