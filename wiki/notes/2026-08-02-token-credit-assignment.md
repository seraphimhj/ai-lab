# 一条梯度看懂 SFT、DPO、PPO 与 GRPO：奖励到底该算到哪个 token 头上？

> 脉络：统一数学框架 + 大模型后训练 + 端到端闭环。补上后训练方法家谱背后的共同骨架：很多算法看着 loss 完全不同，落到参数更新上其实都在做同一件事——带权调整每个 token 的 log-probability。

刚接触大模型后训练时，[[instruction-tuning|SFT]]、[[dpo|DPO]]、[[ppo-clipping|PPO]]、[[grpo|GRPO]] 一堆名词和公式容易把人看晕，好像每换一个算法就换了一套世界观。但真把它们的梯度拆开看，底层动作高度统一。

**一句话结论**：SFT、DPO、PPO、GRPO 都在提高某些已采样 token 的概率、压低另一些 token 的概率；它们真正拉开差距的地方，在于**每个 token 的学习权重 `w_t` 从哪来**，以及**一条序列的总奖励怎么分摊到具体 token 头上**。

```text
prompt x
   |
   v
模型逐 token 生成 y_1 ... y_T
   |
   v
得到监督信号
   |
   +-- 标准答案 ----------------> SFT
   +-- chosen / rejected --------> DPO
   +-- reward / verifier --------> PPO, GRPO
   |
   v
把信号变成权重 w_t
   |
   v
更新每一步 log pi(y_t | x, y_<t)

共同骨架：loss gradient = - sum_t w_t * gradient log pi_t
                                   |
                                   v
真正的难题：w_t 应该给谁、给多少？
```

---

## 1. 统一骨架：整段序列学习最终都落到 token log-probability

自回归语言模型不是一口气吐出整段话，而是连续做 `T` 次词表分类：

```text
pi(y | x) = product_t pi(y_t | x, y_<t)
log pi(y | x) = sum_t log pi(y_t | x, y_<t)
```

取对数把概率连乘变成 token 级求和。于是无论外部监督来自标准答案、偏好对还是[[rlhf|奖励模型]]，策略更新的主干都能抽象成同一条式子（先忽略 KL、value loss、entropy、clipping 等控制项）：

```text
gradient loss = - sum_t w_t * gradient log pi(y_t | x, y_<t)
```

- `w_t > 0`：抬高该 token 在当前上下文的概率；
- `w_t < 0`：压低它的概率；
- `|w_t|`：学习力度；
- `w_t = 0`：该位置不参与更新。

记住一个关键直觉：**序列得分 1，只说明最终验收通过了，不代表整条序列里的每一个 token 都同样有功。**

---

## 2. 四种方法分别怎么造 `w_t`

### 2.1 SFT：目标区间内人人同功

SFT 的负对数似然是：

```text
L_SFT = - sum_t log pi(y*_t | x, y*_<t)
```

对照统一式，就是所有目标 token 统一给 `w_t = 1`。它不需要探索、不需要 reward 估计、每个位置都有稠密监督，所以极稳、方差极低。

但缺点和优点同源：哪怕标准答案里掺了多余套话、偶然措辞甚至局部瑕疵，SFT 也照单全收、一律按 `+1` 模仿。平时写代码时把 system/user prompt 的 loss mask 掉（设为 `w_t = 0`），其实就已经在做最朴素的 [[credit-assignment|credit assignment]]。

### 2.2 DPO：用成对偏好 margin 当权重，但归因仍停在序列级

对 chosen 回答 `y+` 和 rejected 回答 `y-`，DPO 的核心 margin 与损失为：

```text
m = beta * [
      log pi_theta(y+|x) - log pi_ref(y+|x)
    - log pi_theta(y-|x) + log pi_ref(y-|x)
]

L_DPO = -log sigmoid(m)
```

- `reference policy (pi_ref)`：通常是 SFT 模型，防止策略漂太远；
- `beta`：控制偏离参考策略的尺度；
- `margin (m)`：相对参考模型，chosen 比 rejected 多抬高了多少。

拆到 token 级，DPO 做的就是：把 chosen 的 token 整体往上推、rejected 的 token 整体往下压，力度由 `sigmoid(m)` 决定——模型已经明显偏爱 chosen 时权重变小，还偏爱 rejected 时纠偏力度加大。

虽然各 token 自身的 `gradient log pi_t` 不同，但**偏好标签本身没告诉 DPO 到底好在哪几个 token、坏在哪几个 token**。假设两条回答前 180 个 token 都一样合理，只在最后一个符号分出胜负，纯序列级 DPO 仍会把整条轨迹一起推拉，大量共享的合理推理也被卷进更新。

### 2.3 REINFORCE / PPO：比基线更好才上调，外加步幅护栏

基础 policy gradient 写成：

```text
gradient J = E[ sum_t A_t * gradient log pi(y_t | s_t) ]
```

其中状态 `s_t` 是 prompt 加已生成前缀，动作是当前 token，`advantage A_t` 衡量动作比基线预期好多少。只给最终序列奖励 `R` 时，最朴素的 REINFORCE 近似为 `A_t = R - baseline`——baseline 不改变期望梯度，但能大幅降方差，把更新逻辑从“得正分就涨”变成“比同类预期更好才涨”。

PPO 在这根主干上加了两道控制：用 `importance ratio` 衡量新旧策略变化，用 `clipping` 防止单批数据把策略推飞：

```text
ratio_t = pi_new(y_t|s_t) / pi_old(y_t|s_t)

objective_t = min(
  ratio_t * A_t,
  clip(ratio_t, 1 - eps, 1 + eps) * A_t
)
```

`A_t` 定方向，`ratio / clipping` 限步幅，RLHF 里通常再挂一项 [[kl-divergence-regularization|KL 惩罚]]锚定参考模型。PPO 的复杂主要在 on-policy 采样、critic/value 估计和约束控制，底层仍是带权调 log-probability。

### 2.4 GRPO：去掉 value model，换成同组经验基线

GRPO 对同一道 prompt 采样一组 `G` 个回答，拿到奖励 `r_1 ... r_G` 后在组内标准化：

```text
A_i = (r_i - mean(r_1...r_G)) / (std(r_1...r_G) + epsilon)
```

高于同组平均的抬高、低于平均的压低，题目难易度被组均值抵消，省掉了单独训一个 value model 的显存和工程成本。所以别把“GRPO 没有 critic”误读成“GRPO 不需要 baseline”——它只是把学出来的 value baseline 换成了**同 prompt 多次采样算出来的经验组基线**。

边界很直接：如果组内所有回答奖励全一样，`std` 趋近 0，这组样本就几乎没有学习信号。**采样多样性、reward 区分度和组大小**直接决定梯度存不存在。如果奖励依然只在结局给出，回答内部的 token 还是共享同一个组相对优势，没有凭空获得局部步骤的因果归因。

---

## 3. 真正的硬骨头：Temporal Credit Assignment

看一个典型解题轨迹：

```text
1. 选对公式
2. 代入数值
3. 中间算术写错
4. 后面忠实沿用错误
5. 最终答案错误，reward = 0
```

把 `reward = 0`（或负 [[gae-advantage-estimation|advantage]]）广播给整条轨迹，第一步选对的公式也会跟着挨打；反过来，推理全错却瞎蒙对了答案，整条胡扯轨迹都会被表扬。这就是 **temporal credit assignment（时间信用分配）**：一个延迟出现的结局，到底该归因给前面的哪些决策？

```text
最终奖励
   |
   +-- 粗粒度：整条序列共享 -------- 简单、便宜、方差较大
   +-- token / value 估计 ---------- 更细，但依赖 critic 准确性
   +-- process reward -------------- 标步骤对错，但标注昂贵
   +-- verifier 定位首错点 --------- 可执行，但限于可验证任务
   +-- 对比式局部改写 -------------- 控制变量强，但数据构造复杂
```

这和 07-25「拒绝过早聚合」是完全同构的问题：检索把整句压成一个向量会丢实体信号，评测把全集压成一个均值会丢失败子集，后训练把整条轨迹压成一个 scalar reward 会丢关键步骤。

**既然归因这么粗，为什么 sequence-level RL 还能训出好效果？**
因为在大样本期望下，真正有助于成功的模式更常出现在高奖励轨迹里，偶然相关会逐渐抵消。但这件事成立有三个前提：
1. 探索能采出足够多样的轨迹；
2. reward 与真实目标对齐，而不是容易被钻空子的 proxy；
3. 数据量足够把噪声平均掉。

只要 reward 稀疏、轨迹很长、采样趋同或者 judge 带系统偏置，粗归因就会把错误方向稳定放大。例如 verifier 只查最终答案，模型学会跳过推理直接猜答案，reward 涨了不代表推理能力涨了——**verifier 进入训练后，它能看见什么，就定义了模型有动力学什么。**

---

## 4. 一张表 + 四问解剖任何新后训练 Loss

| 方法 | 信号来源 | 典型权重形状 | baseline / 锚 | 主要盲点 |
|---|---|---|---|---|
| SFT | 目标序列 | 目标 token 全为 `+1` | 数据分布本身 | 好坏 token 一起模仿 |
| DPO | chosen/rejected pair | chosen 上调、rejected 下调，力度看 margin | reference policy | 偏好通常只到序列级 |
| PPO | 在线采样 reward | advantage 定方向，clip 限步幅 | value baseline + old/ref policy | critic 误差、训练复杂、归因仍可能粗 |
| GRPO | 同 prompt 组内 reward | 组相对 advantage | group mean/std + ref policy | 依赖组内多样性；无分差就无信号 |

以后再碰到新的后训练算法，不用背名字，直接问四个问题：
1. 它在抬高/压低哪个 `log-probability`？
2. 权重 `w` 来自标准答案、偏好对、reward model 还是 verifier？
3. 谁充当 baseline 或 reference？它是在降方差还是限制漂移？
4. 信号粒度到了 sequence、step 还是 token？

---

## 5. 放回端到端闭环：别只比 Loss，检查五个接口

```text
数据 / prompt 分布
      |
      v
采样策略：温度、组大小、旧策略
      |
      v
信号：答案、偏好、reward、verifier
      |
      v
归因：sequence / step / token 权重
      |
      v
更新约束：reference、KL、clip
      |
      v
离线评测与线上行为
      |
      +-------------------- feedback --------------------+
```

同一个目标函数，换采样和评测就能变成完全不同的系统：
- **数据窄**：权重再准也只优化窄分布；
- **采样塌缩**：GRPO 组内没分差，梯度消失；
- **奖励偏置**：judge 爱看长回答，advantage 就忠实奖励注水；
- **归因过粗**：局部错步被平均淹没；
- **约束失衡**：KL/clip 太死学不动，太松就 reward hacking；
- **评测同源**：拿同一个 reward model 验收，proxy hacking 会被当成涨点。

所以“选 PPO 还是 GRPO”“用 DPO 还是 RL”往往问早了。更该先问：**你的反馈信号能不能区分好坏、能区分到什么粒度、一旦权重给错会被采样闭环放大多少轮？** 目标函数只是变换器，它凭空造不出 reward 里没有的信息。

---

## 留个思考

- 对于“最终答案对了，就奖励整条推理”这种粗归因：在哪些任务上你愿意接受它，在哪些任务上你一定要求过程验证？
- 如果引入过程奖励模型（PRM）逐步纠错，它自身也可能把某一种“标准解题风格”错当成唯一正确推理。**我们是在真正解决 credit assignment，还是把结果 judge 的偏置复制到了每一步？**

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| log-probability | 对数概率 | 把序列概率乘积转为 token 分数之和 |
| credit assignment | 信用分配 / 归因 | 决定哪些 token 或步骤应为最终结果受奖惩 |
| advantage | 优势 | 某动作结果相对基线预期好多少 |
| baseline | 基线 | 降低 policy-gradient 方差的参照 |
| reference policy | 参考策略 | 限制新策略偏离原模型的锚 |
| policy ratio | 策略概率比 | 新旧策略对同一采样动作的概率比值 |
| clipping | 截断 | 限制 PPO 单次策略更新幅度 |
| process reward | 过程奖励 | 对中间推理步骤而非只对最终结果评分 |
| reward hacking | 奖励投机 | 提高代理奖励但不提高真实质量 |

## 延伸阅读

1. Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), Chapter 13：重点看 policy-gradient theorem 与 REINFORCE with baseline，搞清 baseline 为什么不改变期望梯度。<http://incompleteideas.net/book/the-book-2nd.html>
2. Schulman et al., *Proximal Policy Optimization Algorithms*：重点看 clipped surrogate objective，分清 advantage 定方向、clip 限步幅。<https://arxiv.org/abs/1707.06347>
3. Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*：重点看 DPO objective 如何从隐式 reward 与 reference policy 推出。<https://arxiv.org/abs/2305.18290>
4. Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*：重点看 GRPO 如何用 group-relative score 替代单独的 critic/value model。<https://arxiv.org/abs/2402.03300>
