# GRPO 的长度偏置：一句奖励，为什么会在 token 级更新里悄悄改写目标？

> 脉络：承接 [[2026-08-18-gae-advantage-bias-variance|08-18]]（[[gae-advantage-estimation|GAE]]）与 [[2026-08-19-grpo-group-relative-baseline|08-19]]（[[grpo|GRPO]] 组内基线）。不再问“优势从哪来”，专追下一步——同一个序列优势如何分摊到每个 token，以及聚合时的分母到底在优化什么。

写 GRPO 训练代码时，最后一步要把所有 token 的 surrogate loss 聚合成一个标量。顺手写成“每条回答内部先求平均，再对组求平均”，还是“把整个 batch 的所有 token 放一起求平均”，乍看不过是一行 `mean()` 的代码风格差异。可真跑起来，回答长度往往开始莫名其妙地漂移，长推理链的训练也容易变脆。

**一句话结论**：GRPO 只给整条回答打一个序列级奖励，却必须通过 token 级梯度更新策略；此时“先按回答平均再对组平均（`J_sequence`）”与“全组所有 token 一起平均（`J_token`）”根本不是等价的实现细节，而是两个不同的优化目标——前者让每条回答等权，客观上给了短回答里的每个 token 更大的梯度话语权。

```text
题目 x -> 采样 G 条回答 y_1 ... y_G -> 各自得到序列奖励 r_i -> 组内标准化得 A_i
                                                                      |
                                                       同一个 A_i 广播给回答 i 的每个 token
                                                                      |
                                                                      v
                                                        token 级 PPO / GRPO surrogate
                                                                      |
                             +----------------------------------------+----------------------------------------+
                             |                                                                                 |
                             v                                                                                 v
                   先按序列平均（J_sequence）                                                      按全 batch token 平均（J_token）
             每条回答权重相同 -> 短回答单 token 更重                                             每个 token 权重相同 -> 长回答总权重更大
```

---

## 一、从序列奖励到 token 梯度：绕不开的广播步骤

08-19 的组内基线 `A_i = (r_i - mean(r_1 ... r_G)) / std(r_1 ... r_G)` 只回答了“回答 `i` 相对同组好多少”，没有回答“一条 20-token 的回答和一条 200-token 的回答，该怎么分摊这个 `A_i`”。

一条回答写作 `y_i = (y_{i,1}, ..., y_{i,T_i})`。验证器只在整条回答结束时给出一个标量奖励 `r_i`，算出 `A_i` 后，GRPO 把它广播给这条回答里的每一个 token：

```text
L_i = average over t in 1...T_i of
      min( ratio_{i,t} * A_i,  clip(ratio_{i,t}, 1 - eps, 1 + eps) * A_i )
```

其中 `ratio_{i,t} = pi_theta(y_{i,t} | x, y_{i,<t}) / pi_old(y_{i,t} | x, y_{i,<t})` 是 **policy ratio（策略比率）**，`min + clip` 构成 **clipped surrogate（裁剪代理目标）**。

`A_i > 0` 时，整条回答里每个已采样 token 一起涨概率；`A_i < 0` 时一起降概率。这是典型的 **outcome supervision（结果监督）**，不是 **process supervision（过程监督）**——回答赢了沿途每个动作都沾光，输了全都背锅，究竟是哪个分叉点、计算步骤还是格式决定了成败，目标本身分辨不出来。

---

## 二、两种分母，就是两种训练目标

设回答 `i` 长度为 `T_i`，第 `t` 个 token 的代理项记作 `s_{i,t}`。

**目标 A（按序列平均，`per-sequence normalization`）**：

```text
J_sequence = (1 / G) * sum_i [ (1 / T_i) * sum_t s_{i,t} ]
```

含义是**每条回答拥有同等投票权**。20-token 的回答和 200-token 的回答对总目标贡献相等，摊到单个 token 上，前者每个 token 拿 `1/20`，后者只拿 `1/200`。

**目标 B（按 token 平均，`per-token normalization`）**：

```text
J_token = [ sum_i sum_t s_{i,t} ] / [ sum_i T_i ]
```

含义是**每个 token 拥有同等投票权**。200-token 的回答因为包含 10 倍动作，对总梯度的贡献原则上也是 20-token 回答的 10 倍。

这里的归一化绝不是为了让 loss 数值好看。**分母在定义“谁是一个样本”**：除以回答数，回答是样本；除以 token 数，token 是样本。这与 08-03 [[data-mixture-doremi|DoReMi]] 数据配比、08-11 [[hard-negatives-mining|难负例]]采样、08-12 [[importance-sampling|importance sampling]] 是同一个形状——你以为只是改了工程聚合方式，实际上改写了外层期望所对的分布，哪怕样本量趋于无穷，两者对长度分布赋予的概率质量也不同。

---

## 三、两条回答的数值账

同一道题采出两条都拿正优势的回答（假设各 token 策略比率和代理项相同）：

- 回答 `S`：长度 `10`，`A = +1`
- 回答 `L`：长度 `100`，`A = +1`

在 **`J_sequence`** 下：

- 回答 `S` 总权重 = `1/2`，单 token 权重 = `1 / (2 * 10) = 0.05`
- 回答 `L` 总权重 = `1/2`，单 token 权重 = `1 / (2 * 100) = 0.005`

短回答每个 token 的更新力度是长回答的 **10 倍**。

在 **`J_token`** 下：

- 总 token = `110`，任一 token 权重 = `1 / 110`
- 回答 `S` 总权重 = `10 / 110`，回答 `L` 总权重 = `100 / 110`

两者没有抽象意义上的“绝对对错”：按完整答案评价任务时，回答等权很自然；把每个 token 看成一次动作时，token 等权更贴近动作级经验平均。关键是**显式知道自己选了什么**，别把框架默认写法当成数学定理。

---

## 四、长度偏置不等于“模型一定变短”

别把“短回答单 token 权重更大”直接等价成“模型一定会越训越短”。实际长度演化至少由四股力共同拉扯：

1. **奖励函数**：正确性、格式分、显式长度惩罚分别偏向哪边；
2. **归一化方式**：回答等权还是 token 等权；
3. **EOS 动作**：结束回答本身也是一个被更新的 token 选择；
4. **任务本身的数据相关性**：在当前数据集上，答对的回答原本是更长还是更短。

如果高分答案本来就偏短，按序列归一化会进一步放大短答案（包括 EOS 附近动作）的更新；但如果复杂推理题里高分答案普遍更长，序列等权未必压得过奖励本身的长度相关性。

更隐蔽的隐患是 **credit dilution（信用稀释）**：同一个序列优势广播给整条回答后，长序列里大量“无功无过”的连接词和套话也会一起吃梯度，把真正的信号稀释在噪声里。这和 07-22 / 07-25 讨论的 [[text-embedding|embedding]] mean pooling 恰好镜像同构：

- **Embedding mean pooling**：多压一（很多 token 压成一个句向量，关键实体被平均掉）；
- **GRPO 序列广播**：一摊多（一个奖励摊给很多 token，关键决策点失去可辨识度）。

---

## 五、工程诊断与三类修法

只看平均 reward 分不出模型是真会推理了，还是学会迎合奖励器偏爱的长度。至少分桶盯住五个信号：

- response length 的分布与训练期漂移；
- reward 与 length 的相关性；
- 各长度桶的 accuracy / format pass rate；
- 每条序列的 gradient norm vs length；
- EOS token 附近的 log-probability 变化。

对应有三类干预手段：

1. **改归一化单位**：显式选 per-sequence 或 per-token，或用长度指数 `T_i^alpha` 做连续折中（注意 `alpha` 本质上也是在声明价值判断）；
2. **拆分奖励**：把正确性、格式、冗余、长度拆开上报与加权，别让一个标量把相互冲突的目标糊在一起；
3. **改进[[credit-assignment|信用分配]]**：引入过程奖励、步骤验证器，或只在可定位的关键动作上施加重权优势（代价是过程标签和验证器会带来新的偏置）。

---

## 六、收口：把 GRPO 拆成四个独立旋钮

接上最近几篇的演进（08-17 [[ppo-clipping|PPO]] clip 管“走多远” -> 08-18 GAE 管“跨时间优势怎么估” -> 08-19 GRPO 管“无 Critic 时相对谁算好” -> 今天管“优势按什么单位进梯度”），GRPO 可以彻底拆成四个独立设计选择：

- **采样**：同题生成哪些回答？
- **奖励**：整条回答怎么打分？
- **基线**：分数相对谁中心化？
- **聚合**：优势按回答还是按 token 计权？

---

## 延伸思考

如果奖励只在答案结束时出现，而真正决定成败的是中间某一个分叉 token，**在不训练 Critic、也不引入人工步骤标注的前提下，我们能否仅从同组多条轨迹的分支差异中，反推出那个关键分叉该拿多少信用？**

## 术语速查

| English | 中文 | 本文含义 |
|---|---|---|
| sequence-level reward | 序列级奖励 | 对整条完整回答给出的单一标量分数 |
| policy ratio | 策略比率 | 新旧策略对已采样 token 的概率之比 |
| clipped surrogate | 裁剪代理目标 | 限制单次策略更新幅度的 PPO / GRPO 目标 |
| outcome supervision | 结果监督 | 只依据最终答案结果提供监督信号 |
| process supervision | 过程监督 | 对中间推理步骤提供监督信号 |
| per-sequence normalization | 按序列归一化 | 每条完整回答等权计入总目标 |
| per-token normalization | 按 token 归一化 | 每个动作 token 等权计入总目标 |
| credit dilution | 信用稀释 | 序列奖励广播后被大量无关 token 分摊稀释 |

## 延伸阅读

- Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (2025)：精读 **token-level policy gradient loss** 部分，核对它为什么把样本级损失改成 token 级损失，以及这一改动如何配合 overlong reward shaping 处理长回答训练的不稳定性。
