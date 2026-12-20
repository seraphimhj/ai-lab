# RLHF 之后：DPO / KTO / GRPO 一张家谱

> 脉络：后训练专题，承接「MLE → [[dpo|DPO]]」的统一数学框架；不把 DPO、[[kto|KTO]]、[[grpo|GRPO]] 当成三个按年份互相替代的新算法，而是用“reward 从哪来、KL 锚在哪、数据何时产生”三根轴画清亲缘关系。
> 参考：DPO (Rafailov et al., 2023)、KTO (Ethayarajh et al., 2024)、DeepSeekMath / GRPO (Shao et al., 2024)。

聊大模型后训练时，最常见的误区是把 DPO、KTO、GRPO 当成一条“新算法淘汰旧算法”的时间线，问“现在是不是都该换 GRPO 了？”。其实这三者解决的根本不是同一个维度的问题：DPO 和 KTO 改的是**怎么把离线人类反馈翻译成损失函数**，GRPO 改的是**在线 RL 里怎么省掉 critic 做优势估计**。

**核心结论**：三者都没有真正抛弃经典 [[rlhf|RLHF]] 的共同祖先——**在追逐奖励的同时，用参考策略 `pi_ref` 约束新策略不要漂得太远**。选型前先别看算法名字，先看你手里有什么数据接口、以及任务需不需要在线探索。

```text
                 带 KL 正则的奖励最大化
                          │
           ┌──────────────┴──────────────┐
           ▼                             ▼
      离线偏好拟合                   在线策略优化
           │                             │
      ┌────┴────┐                      GRPO
      ▼         ▼               （PPO 家族，去 critic）
   paired    unpaired
    DPO        KTO
```

---

## 一、共同祖先不是 PPO，而是“奖励减漂移”

经典 RLHF 常被讲成“[[instruction-tuning|SFT]] → Reward Model → [[ppo-clipping|PPO]]”三步曲，让人误以为 PPO 就是本质。其实更稳的底层目标是：

```text
maximize  E_{y ~ pi(.|x)} [ r(x, y) ] - beta * KL( pi(.|x) || pi_ref(.|x) )
```

第一项要求生成更高奖励的回答，第二项要求策略别离参考模型 `pi_ref`（通常是 SFT 模型）太远，`beta` 控制自由与保守的平衡。

这里的 KL 不是数学装饰，而是**防钻空子的安全边界**。Reward model 只在有限反馈上训过，分布外区域很容易给出离谱高分；策略优化器不是被动接受分布，它会主动去戳评分器的漏洞。哪怕 reward model 在已有数据上非常准，一旦策略漂出已观测邻域，依然需要 KL 把它拉住。

---

## 二、DPO：把 Reward Model 和 PPO 折叠成一次二分类

**DPO（Direct Preference Optimization）**吃的是成对偏好数据：同一个 prompt `x` 下，人更喜欢 `y_w`（chosen），不喜欢 `y_l`（rejected）。它不单独训 reward model，也不跑 PPO，而是直接优化：

```text
Delta = [ log pi(y_w|x) - log pi_ref(y_w|x) ]
      - [ log pi(y_l|x) - log pi_ref(y_l|x) ]

L_DPO = -log sigmoid(beta * Delta)
```

读这个式子有个关键细节：**不是单纯拉高 chosen、压低 rejected，而是先各自减掉 `pi_ref` 的对数概率，再比相对增幅**。如果 `y_w` 在参考模型里本来概率就极高，新策略必须给出超过这份先验的额外提升，才算真正学到了偏好。

推导之所以干净，是因为带 [[kl-divergence-regularization|KL 正则]]的最优策略与奖励满足闭式关系：

```text
r(x, y) = beta * log[ pi(y|x) / pi_ref(y|x) ] + C(x)
```

把这个**隐式奖励（implicit reward）**代回 Bradley-Terry 成对偏好模型，只与 prompt 有关的未知配分项 `C(x)` 在两项相减时自动抵消，于是整个两阶段 RLHF 直接折叠成一个 logistic 交叉熵损失。

这也点明了 DPO 与 MLE 的同源关系：两者最终都是对观测标签做交叉熵，只是标签从“下一个 token”变成了“一对完整回答里谁赢”，logit 变成了相对参考策略的序列级对数概率差。

**DPO 的硬边界**：它没有消除数据覆盖问题。它是离线拟合，一旦策略更新后产生了离线数据里没见过的行为分布，DPO 不会主动在线探索去纠偏。

---

## 三、KTO：没有成对数据，也能定义“相对得失”

真实业务里，拿到同一 prompt 下严格配对的 `(y_w, y_l)` 往往很贵；更常见的是单条回答的“点赞 / 点踩”（desirable / undesirable）二元标签。**KTO（Kahneman-Tversky Optimization）**针对的就是这种非配对接口。

它依然看当前策略相对参考策略的对数概率比 `log pi(y|x) - log pi_ref(y|x)`，但因为没有同一题的另一条回答可相减，提示相关的常数 `C(x)` 消不掉了。KTO 的做法是引入一个**分布/批次级的参考点**（近似策略整体偏离 `pi_ref` 的 KL 水平）：
- 可取回答高于参考点 → 记为“收益”；
- 不可取回答被策略过度抬高 → 记为“损失”。

借鉴前景理论（prospect theory）的损失厌恶，KTO 允许给“坏回答被强化”设比“好回答没学到”更高的惩罚权重。

> **避坑**：KTO 不是“把 DPO 的 rejected 删掉”。失去同题配对后，比较基准从“同题对手”退化为“批次级参考点”——反馈采集便宜了，代价是[[credit-assignment|信用分配]]变粗。

---

## 四、GRPO：不是另一种偏好损失，而是去 Critic 的在线 RL

**GRPO（Group Relative Policy Optimization）**走的是另一条路：它保留了“在线采样 → 打分 → 策略更新”的完整 RL 闭环。

对同一个 prompt `x`，GRPO 用当前策略在线采样 `G` 个候选输出，由规则验证器（如数学判题、代码单测）或 reward model 给出标量奖励 `r_1 ... r_G`，然后直接做组内标准化，算出每个样本的相对优势（[[gae-advantage-estimation|advantage]]）：

```text
A_i = ( r_i - mean(r_1 ... r_G) ) / ( std(r_1 ... r_G) + epsilon )
```

随后用类似 PPO 的概率比裁剪目标更新策略，并在目标中加上到 `pi_ref` 的显式 KL 惩罚。

传统 PPO 需要额外维护一个跟策略模型差不多大的 **critic / value model** 去估计状态基线 `V(x)`，既吃显存又引入价值估计误差。GRPO 直接用**同一题采样组的均值**替代 learned critic，省掉整套价值网络——这和信息检索里的 query-level normalization 是同一个思路：不强求不同题目的奖励标尺绝对对齐，只要同一题的多个候选能分出相对高低就行。

**GRPO 的前提条件**：省掉 critic 的代价，是把压力转嫁给了**采样质量与奖励区分度**。如果同一题采出来的 `G` 个回答全错：
- 若奖励有细粒度梯度，组内最高分仍可提供“错得少一点”的方向；
- 若奖励只有 0/1 且全为 0，组内方差为 0，这条样本几乎没有学习信号。

GRPO 跑得动，依赖三个条件同时成立：**组内有差异、奖励能排序、策略当前采样能摸到好解**。

---

## 五、三轴对照与工程选型

把三种方法看成采购不同形态的数据产品，取舍一目了然：
- **DPO** 买“成对比较结果”：标注员只判 A 胜 B，不承诺绝对分。
- **KTO** 买“单件验收章”：每条只标合格/不合格，便宜但信号粗。
- **GRPO** 买“现场计件结算”：策略自己在线生成候选，由规则或打分器当场验货；信息最新鲜、能探索，但采样与防作弊成本都高。

| 方法 | Reward 从哪来 | KL 锚在哪 | 数据何时产生 |
|---|---|---|---|
| **DPO** | 成对人工/模型偏好 | `pi` 与 `pi_ref` 的对数比中（隐式） | 离线 |
| **KTO** | 单条好/坏二元标签 | 对数比 + 分布参考点 | 离线 |
| **GRPO** | 规则验证器或 reward model | 目标中的显式 KL 惩罚 | 在线采样 |

选型时按下面四个问题依次落子，比看论文年份管用得多：
1. 你手里的数据是**成对比较**、**单条好坏标签**，还是**可自动验证的标量奖励**？
2. 算力能不能扛住**在线生成**，且能兜住策略漂移带来的分布变化？
3. 任务需要模型**自主探索新解法**（如数学/代码推理），还是离线数据已经覆盖目标风格？
4. 奖励分数能否跨题目比较，还是只在**同题候选内**可靠？

---

## 延伸思考

当 reward model、规则验证器或 [[llm-as-judge|LLM judge]] 本身也在随训练迭代更新时，冻结的 `pi_ref` 还是足够稳定的锚吗？如果奖励、策略和评测者三者都在同时漂移，只在策略与 `pi_ref` 之间加一道 KL，够不够锁住整个系统？

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| reward model | 奖励模型 | 把回答映射成标量偏好分数的模型 |
| reference policy (`pi_ref`) | 参考策略 | 冻结的基准模型，约束新策略不漂太远 |
| KL regularization | KL 正则 | 对偏离参考策略施加代价 |
| implicit reward | 隐式奖励 | 用 `beta * log(pi / pi_ref)` 参数化的奖励 |
| paired preference | 成对偏好 | 同一提示下 chosen 胜过 rejected 的比较对 |
| advantage | 优势 | 某个动作/回答相对基线好多少 |
| critic / value model | 评论家 / 价值模型 | PPO 中估计期望回报以充当基线的网络 |
| group-relative baseline | 组相对基线 | GRPO 中用同题多采样平均奖励替代 critic |

## 下一步线索

精读 DeepSeekMath 中 GRPO 的算法段，与 PPO 的 clipped surrogate objective 逐项对照，标出**拿掉 critic 之后，梯度方差、采样算力和 KL 估计分别转嫁到了哪里**。
