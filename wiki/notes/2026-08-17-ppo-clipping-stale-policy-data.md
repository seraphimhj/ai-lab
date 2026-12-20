# PPO 的 clip 到底剪掉了什么？——旧策略数据、重要性比率与一笔有意为之的偏差

> 脉络：承接 [[2026-08-16-dagger-to-rl-on-policy|08-16]]（on-policy RL 的分布一致性）与 [[2026-08-12-importance-sampling-hidden-objective|08-12]]（[[importance-sampling|importance sampling]]）。把 [[ppo-clipping|PPO]] 最核心的 `clip` 从“防梯度爆炸技巧”还原成“旧策略数据的局部使用合同”，并厘清它与 [[2026-08-13-kl-regularization-trust-region|08-13]] [[kl-divergence-regularization|KL 信任域]]的分工。

刚接触 PPO 时，很多人会把 `clip(r_t, 1 - eps, 1 + eps)` 当成跟 gradient clipping 一样的“防梯度爆炸技巧”，或者以为它把新旧策略的概率比硬夹在了 `[0.8, 1.2]` 之间。其实训练代码里，概率比照样可以跑到 `1.8` 或 `0.3`；`clip` 既没有直接截断梯度，也没有禁止策略概率大幅变化。

**一句话结论**：用旧策略 `pi_old` 采到的数据去更新新策略 `pi_theta` 时，importance ratio 负责纠偏，但新旧策略走太远会让方差爆炸；PPO 的 `clip` 主动放弃一部分无偏性，只在有利方向上撤掉超界后的额外激励——它剪掉的不是概率本身，而是**旧数据对过远新策略的发言权**。

```text
pi_old 采样一批轨迹（数据分布固定在 pi_old）
        |
        | 复用同一批数据更新 pi_theta 多轮（目标期望属于 pi_theta）
        v
   +--> 直接用：分布错位，梯度估错
   |
   +--> 乘 ratio = pi_theta / pi_old：理论无偏纠偏
                 |
                 +--> ratio 极端：少数样本支配，方差爆炸
                              |
                              v
                    PPO clipped surrogate
                    只撤掉“有利方向上走过头”的额外收益
                    （换取稳定复用，付出可控偏差，且不等价于 KL 约束）
```

---

## 一、为什么 on-policy 数据刚采完就开始过期？

08-16 把策略梯度写成：

```text
g(theta) = E_{a ~ pi_theta(.|s)} [ grad log pi_theta(a|s) * A(s,a) ]
```

关键在期望下标：动作必须来自正在优化的 `pi_theta`。但工程上不可能每更新一次参数就重新 rollout，标准流程是：

1. 冻结当前策略 `pi_old`；
2. 用 `pi_old` 采一批回答 / 轨迹；
3. 在同一批数据上做多个 minibatch、多个 epoch 的参数更新；
4. 丢掉旧数据，用新策略重新采样。

第一步更新前，`pi_theta = pi_old`，数据完全匹配；更新一次后，`pi_theta` 变了，数据还停在 `pi_old`；再跑几轮 epoch，两者越拉越远。这和 [[exposure-bias-dagger|Teacher Forcing]] 的 exposure bias 是同一种病灶，只是发生在不同层：

- **Teacher Forcing**：训练条件历史来自专家，部署历史来自模型；
- **PPO 数据复用**：训练样本来自旧策略 `pi_old`，目标期望属于新策略 `pi_theta`。

数据没有神秘地“坏掉”，失效的是它对新分布的代表性。

---

## 二、Importance Ratio：精确纠偏，但方差会炸

样本来自 `pi_old`，却要算 `pi_theta` 下的期望，08-12 的 **importance sampling（重要性采样）** 给出精确换元：

```text
E_{a ~ pi_theta}[ f(a) ] = E_{a ~ pi_old}[ (pi_theta(a|s) / pi_old(a|s)) * f(a) ]
```

定义 **probability ratio（概率比）**：

```text
r_t(theta) = pi_theta(a_t|s_t) / pi_old(a_t|s_t)
           = exp(log pi_theta(a_t|s_t) - log pi_old(a_t|s_t))
```

它不是奖励，它只回答一件事：**实际发生的这个动作，在新策略下比在采样它的旧策略下更可能还是更不可能？**（`1.0` 表示没变，`1.2` 表示概率涨了 20%，`0.7` 表示降了 30%。）

由此得到最朴素的 **surrogate objective（替代目标）**：

```text
L_IS(theta) = E_t[ r_t(theta) * A_t ]
```

若 `A_t > 0`（好动作），目标鼓励 `r_t` 变大；若 `A_t < 0`（坏动作），目标鼓励 `r_t` 变小。理论上 `r_t` 把旧分布精确换算成了新分布，问题在于：一旦某个动作在 `pi_old` 下概率极小、在 `pi_theta` 下变大，`r_t` 就会飙到极大，少数稀有样本瞬间统治整个 batch。无偏性名义上还在，方差却已经大到训练崩盘。

这就是统计工程里绕不开的交换：**如果无偏估计的方差让更新方向被几个极端样本绑架，主动引入可控的局部偏差反而更稳妥。** 当然，反驳也同样成立——允许加偏差，算法就可能“稳稳当当地朝错方向走”。PPO 的解法不是证明偏差无害，而是把偏差锁死在一个明确局部：只有当新策略走出旧数据可信支持的范围时，才不再奖励它继续走远。

---

## 三、`min + clip` 四格拆解：它只截断“继续变好”的额外收益

PPO 的 **clipped surrogate（截断替代目标）** 写作：

```text
L_CLIP(theta) = E_t[ min( r_t(theta) * A_t,  clip(r_t(theta), 1 - eps, 1 + eps) * A_t ) ]
```

要看清它，必须按 [[gae-advantage-estimation|advantage]] 正负拆成四格（设 `eps = 0.2`）：

- **情况 A（`A > 0, r = 1.1`）**：好动作概率适度上升。原项 `1.1A`，clip 项 `1.1A`，取 `min = 1.1A`——正常给奖励。
- **情况 B（`A > 0, r = 1.8`）**：好动作概率升得太多。原项 `1.8A`，clip 项 `1.2A`，取 `min = 1.2A`——超过 `1.2` 后不再给额外收益（梯度归零），但并非把概率硬拉回去。
- **情况 C（`A < 0, r = 0.9`）**：坏动作概率适度下降。因 `A < 0`，`0.9A` 比 `1.0A` 更大（更少负），正常奖励下降。
- **情况 D（`A < 0, r = 0.3`）**：坏动作概率降得太多。因 `A < 0`，`0.8A` 比 `0.3A` 更负，取 `min = 0.8A`——低于 `0.8` 后不再给额外收益。

合并成一张四格表，非对称性一目了然：

| | `r_t` 变小 | `r_t` 变大 |
|---|---|---|
| `A > 0`（好动作） | 变坏，**不剪**，继续惩罚 | 变好，超过 `1 + eps` 后**不再奖励** |
| `A < 0`（坏动作） | 变好，低于 `1 - eps` 后**不再奖励** | 变坏，**不剪**，继续惩罚 |

`min` 构造的是一个 **pessimistic surrogate（悲观替代目标）**：在原始估计和截断估计之间永远取更保守的那个。**它只撤掉“沿 advantage 方向走过头”的边际奖励，绝不撤掉“朝错误方向走”的惩罚。**

---

## 四、一笔 token 级的数值账

假设某 token 在旧策略下概率 `pi_old = 0.10`，优势 `A = +2`，`eps = 0.2`。更新几步后 `pi_theta` 涨到 `0.13`，此时 `ratio = 1.3`：

- 未截断收益：`1.3 * 2 = 2.6`
- 截断收益：`1.2 * 2 = 2.4`
- PPO 取 `min = 2.4`

从 `0.10` 涨到 `0.12` 有学习收益，再涨到 `0.13` 这条旧样本就不再买单了。

有人会反问：“如果这个好动作本来就该把概率从 `0.10` 提到 `0.90`，在 `1.2` 截断岂不是明知正确还拦着不让学？”

答案是：PPO 没断言 `0.90` 是错的，它只断言**“这一批在 `0.10` 世界里采到的数据，不够格一次证明 `0.90` 对”**。等下一轮重新 rollout，如果该动作依然稳定拿到正 advantage，新的 `pi_old` 会刷新，策略自然可以再迈一步。clip 限制的是单批证据能推多远，而不是策略最终能去哪——当然，如果每轮的 reward/advantage 本身就有系统性偏差，小步反复确认照样会稳稳地走向错误，clip 校准步长，不校准指南针。

---

## 五、两种围栏别混为一谈：对 `pi_old` 的 clip vs 对 `pi_ref` 的 KL

[[rlhf|RLHF]] 代码里常同时挂着两个“别走太远”，它们管的是完全不同的两个时间尺度：

- **PPO ratio clip（相对短期快照 `pi_old`）**：`pi_old` 每轮 rollout 后刷新，防的是**旧数据被过度复用导致梯度估计失真**。
- **KL penalty（相对长期锚 `pi_ref`）**：`pi_ref`（通常是 [[instruction-tuning|SFT]] 模型）长期冻结，防的是**策略为追逐 reward model 发生 reward hacking 或语言退化**。

```text
长期：pi_ref ----------------------------------------- 冻结
          |<------------ 行为漂移预算（KL） ----------->|

短期：        pi_old_1  ->  pi_old_2  ->  pi_old_3 ...
                 |             |             |
                 + clip        + clip        + clip
                 每批数据只支持一次局部移动
```

两者互不可替：

1. **clip 小、KL 大**：每轮走小步，积少成多照样离 `pi_ref` 十万八千里——所以 clip 替不了 KL；
2. **clip 大、KL 小**：虽然整体还没离 `pi_ref` 太远，但在这一批旧数据上已经把步子迈歪了——所以 KL 也替不了 clip。

这和数据库快照完全同形：一批 rollout 就是采样时刻的策略快照，ratio 是把旧统计换算到新版本，clip 是在版本差太大时拒绝继续相信增量换算、强迫你重新抓快照。每轮重采样不是浪费，而是在刷新“事实层”。

---

## 六、工程诊断：什么时候一批 rollout 已经被榨干？

只盯 loss 下降没用，看清旧数据还能不能用，要联动看六个指标：`clip fraction`、`approx KL`、`ratio 分位数`、`entropy`、`explained variance`、以及 `reward vs KL` 曲线。

- **clip fraction 太高**：大量 token 已经落进无额外收益区，继续跑 epoch 只是在反复压榨过期数据。正确动作是**早停本轮更新、重新 rollout**，而不是把 `eps` 放宽。
- **clip fraction 太低**：可能是步长太小、学习率偏低或 advantage 信号太弱，数据没充分用起来；但也可能策略本身就在局部最优附近，别机械调大学习率。
- **平均 ratio 接近 1 不等于安全**：少数 `0.1` 和 `1.9` 平均完照样是 `1.0`。和 08-13 的平均 KL 一样，聚合会抹掉极端样本，必须看 ratio 分位数、按任务/长度切片，以及正负 advantage 各自的截断率。

---

## 七、收口：PPO 是“受限离策略学习”

回到 08-16 留下的问题：“PPO 复用旧数据，不也违背 on-policy 吗？”

是的。PPO 从第二步更新起就不是严格 on-policy：严格 on-policy 每步重采、成本太高；完全 off-policy 长期 replay、分布偏差难控；PPO 选了中间路线——**一批 on-policy rollout + 少量受限的离策略复用**（用 ratio 纠偏，用 clip 限制复用半径，再靠重采样刷新分布）。它的“proximal（近端）”不是指参数欧氏距离小，而是指新策略在已采样动作上的概率比别偏离太远。

把前几篇的链条合拢起来：

```text
08-12 Importance Sampling：不同分布如何换元，税是方差
08-13 KL Trust Region    ：奖励只能在 pi_ref 附近被有限信任
08-14 Exposure Bias      ：条件历史错位沿 rollout 复合
08-15 DAgger             ：让数据追上策略访问的状态
08-16 On-policy RL       ：让目标期望直接落在策略自己的分布
今天  PPO Clip           ：工程上无法每步重采，显式定价“旧数据还能用多久”
```

---

## 延伸思考

clip 用“已采样动作的新旧概率比”判断旧数据何时失效；但如果策略的变化集中在 rollout 根本没采到的动作上，ratio 完全看不见。**一个只在已采样动作上定义的局部信任域，真的能约束整个策略分布吗？**

## 术语速查

| English | 中文 | 本文含义 |
|---|---|---|
| on-policy | 同策略采样 | 数据由当前待优化策略产生；严格形式要求更新后立即重采 |
| probability ratio | 概率比 | `pi_theta(a|s) / pi_old(a|s)`，衡量动作在新旧策略下的相对概率 |
| importance sampling | 重要性采样 | 用概率比把旧分布下的期望换算到新分布 |
| surrogate objective | 替代目标 | 用旧数据可估计、近似原策略目标的训练目标 |
| clipped surrogate | 截断替代目标 | 撤掉有利方向上超出局部范围的额外激励 |
| clip fraction | 截断比例 | batch 中进入无额外收益区的样本 / token 比例 |
| behavioral policy (`pi_old`) | 行为策略 | 生成当前 rollout 的短期策略快照 |
| reference policy (`pi_ref`) | 参考策略 | RLHF 中长期冻结的 SFT 行为锚 |
| bias-variance trade-off | 偏差-方差权衡 | clip 以可控偏差换取对极端重要性权重的方差抑制 |

## 延伸阅读

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017)：精读第 3 节 clipped surrogate objective，亲手算一遍 advantage 正负下的 `min` 四格；同时对比论文里的 clipped objective 与 adaptive KL penalty，看两者分别约束的是 sampled action ratio 还是全分布 KL。
- 回看 `2026-08-12-importance-sampling-hidden-objective.md`：本文的 ratio 是那篇“换测度”框架在策略梯度里的直接实例。
- 回看 `2026-08-13-kl-regularization-trust-region.md`：对照 `pi_old` 的短期数据可信域与 `pi_ref` 的长期行为可信域。
