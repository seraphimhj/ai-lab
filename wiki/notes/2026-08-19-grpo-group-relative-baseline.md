# 从 GAE 到 GRPO：不用 Critic，不等于没有基线

> 脉络：承接 [[2026-08-18-gae-advantage-bias-variance|08-18]] 的 [[gae-advantage-estimation|GAE]]。追问一个具体问题——[[grpo|GRPO]] 拿掉 value model 之后，优势信号究竟从哪来，又把成本和误差搬到了哪里？

DeepSeekMath 和 DeepSeek-R1 带火 GRPO 后，最常听到的总结是“GRPO 扔掉了 Critic，省了一半显存”。这话本身没错，但很容易让人误以为 GRPO 连 baseline 也一起省了。事实恰恰相反：没有 baseline 的策略梯度方差大到根本训不动，GRPO 只是换了一种方式回答“这道题本来能拿多少分”。

**一句话结论**：GRPO 不是“无 critic 的 [[ppo-clipping|PPO]] 换皮”，而是把“用 value model 跨时间估优势”改写成“对同一 prompt 并行采样一组回答、用组内相对奖励当 baseline”；它省掉了 critic 的训练与显存成本，却把可靠性押在了采样组质量和奖励排序上。

```text
REINFORCE：回报直接乘梯度，方差极大
    |
    +-- 减 baseline（不能依赖当前 action）
            |
            +-- Actor-Critic / GAE：用 value model 跨时间估计优势
            |
            +-- GRPO：同一 prompt 采样一组回答，用组内相对奖励估计优势
                      |-- 收益：省掉 critic
                      +-- 代价：引入组内采样方差与奖励排序偏差
```

---

## 一、Baseline 不是及格线，而是方差控制器

最朴素的策略梯度是 `grad log pi(action | state) * R`。直接拿绝对分数 `R` 更新有个麻烦：绝对分数同时混着两件事——“这个动作好不好”以及“这道题本来就难还是简单”。

于是我们减去一个 baseline `b`，得到 `advantage = R - b`。只要 `b` 不偷看“当前实际采了哪个 action”，减去它就不会改变策略梯度的期望，却能大幅压缩方差。这就是统计学里的 **control variate（控制变量）**——不改目标方向，只剥掉无关的共同波动。

GAE、critic、GRPO 的共同祖先都不是 PPO，而是策略梯度里的 baseline。一定要分清一件事：**baseline 不是及格线，而是降方差装置**（*The baseline is not a passing score; it is a variance-reduction device*）。一个客观上不错的回答，只要比同组其他回答差，也会拿到负优势；反过来，哪怕整组回答全都很烂，GRPO 依然会把其中“相对没那么烂”的那个挑出来强化——后面的隐患就埋在这里。

---

## 二、GAE 和 GRPO，替换的是“预期基准”的估计器

08-18 的 GAE 面向长轨迹，用 value model 预测 `V(s_t)`，把多步 TD residual 按 `lambda` 衰减组合起来：

```text
delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
A_t     = delta_t + gamma * lambda * delta_{t+1} + ...
```

GAE 的比较轴是：**当前动作的实际后果 vs critic 对当前状态的预期**。

GRPO 面向可整段打分的回答。对同一个 prompt `x`，从旧策略采样 `G` 条回答 `y_1, ..., y_G`，由验证器或[[rlhf|奖励模型]]打出标量分数 `r_1, ..., r_G`，再用组内统计量构造优势：

```text
A_i = (r_i - mean(r_1 ... r_G)) / (std(r_1 ... r_G) + epsilon)
```

GRPO 的比较轴变成了：**这条回答的得分 vs 同一道题上同一策略其他回答的平均表现**。

它和[[infonce-contrastive-learning|对比学习]]里的 InfoNCE 长得很像——都在局部集合内做相对竞争，弱化绝对尺度；但两者不能画等号：InfoNCE 比较表示相似度、优化分类式目标，GRPO 比较策略样本的奖励、优化策略梯度。

---

## 三、一组回答如何落到 token 级更新？

每条回答只拿到一个序列级优势 `A_i`，但梯度更新发生在每个 token 上。简化后就是把同一个 `A_i` 广播给整条回答的所有 token：

```text
回答 y_i 得到单一 A_i -> token_1, token_2, ..., token_T 共享同一个 A_i
```

再套上 PPO 风格的概率比和裁剪目标，加上对 `pi_ref` 的 KL 约束：

```text
ratio_t     = pi_new(token_t | prefix) / pi_old(token_t | prefix)
objective_t = min(ratio_t * A_i, clipped(ratio_t) * A_i)
```

这里能看清一个经常被忽略的事实：**GRPO 拿掉了 critic，并没有顺手解决 token-level [[credit-assignment|credit assignment]]。** 整段回答得 1 分，沿途所有 token 一起沾光；究竟是哪一步推导立了功、哪一步纯属废话，序列级广播根本分不出来。

---

## 四、不用 Critic，省的是模型；多出来的是采样账和偏差账

GRPO 的好处很实在：不用训练、存储和服务一个与 policy 同规模的 value model；避免了 critic 拟合不准把系统性偏差写进优势；同题比较还顺带消掉了题目难度差异（难题整体低分、易题整体高分不再直接主导梯度尺度）。

但代价也同样实打实，有四笔账：

1. **组小，baseline 噪声大**：组均值只是期望奖励的 Monte Carlo 估计。`G` 很小时，一两个极端样本就能把均值和标准差拽歪。critic 能在不同状态之间泛化共享信息，GRPO 几乎只靠当前这一小组样本。
2. **组内无差异，梯度直接归零**：如果 `r_1 = r_2 = ... = r_G`（例如可验证奖励稀疏时全组全 0 或全 1），中心化后优势全为 0，模型拿不到任何“该往哪个未采到的方向探索”的信号。
3. **相对最好，不等于绝对正确**：如果奖励模型偏爱格式、凑字数或某种可钻漏洞的套路，GRPO 会稳稳强化组内最会迎合这个偏好的回答。相对化能消掉题目共同难度，消不掉会改写组内排序的系统性偏置。
4. **同组样本并非真正独立**：同一策略、同一 prompt、相近 decoding 参数采出的回答高度相关。名义上有 `G` 条，**effective sample size（有效样本量）** 可能远小于 `G`，单纯加大 `G` 未必换来线性信息增益。

所以“组均值这么噪，不如还是训 critic”的说法并不成立。真正的取舍和昨天 GAE 的 bias-variance 账完全一样，只是旋钮换了位置：

```text
critic：用跨样本泛化换低方差，承担函数逼近偏差
GRPO  ：用同题多采样换少建模，承担采样方差与组内退化风险
```

---

## 五、什么时候用 GRPO，什么时候该谨慎？

**适合 GRPO**：

- 单个 prompt 采多条候选成本可接受；
- 整段输出有可靠的标量奖励（尤其是数学、代码等可验证任务）；
- prompt 难度跨度大，组内相对化能有效消掉题目级共同项；
- value model 的显存与训练成本是主要瓶颈。

**需要谨慎**：

- 交互轨迹很长，真正需要逐状态、逐动作的 credit assignment；
- 奖励极稀疏，整组经常全 0 或全 1；
- 主观 reward model 的排序偏置很强；
- 单题多次 rollout 推理成本扛不住，或组内多样性极差导致有效样本量过低。

---

## 六、把最近四天收成一条链

```text
部署分布要由当前策略产生 -> on-policy / near-on-policy rollout (08-16)
        |
        v
旧数据不能走太远 -> ratio + clip (08-17)
        |
        v
更新前先估动作比预期好多少：
  |-- 长轨迹 + value model       -> GAE  (08-18)
  +-- 同题多回答 + group baseline -> GRPO (今天)
```

以后看到任何新的 policy-gradient 变体，不用背缩写，直接问三件事就能还原它的骨架：**1. `R` 从哪来（环境 / 验证器 / reward model）？2. baseline 从哪来（critic / 组均值 / 其他控制变量）？3. 序列奖励怎么分摊到动作 / token（逐步回报 / GAE / 整段广播）？**

---

## 延伸思考

如果同一道题采出的一组回答全错，组内相对优势仍会奖励“错得最少”的那个；**训练系统需要什么机制，才能区分“真正的局部相对改进”和“朝错误盆地越走越深”？**

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| baseline | 基线 | 与回报相减、用于降低梯度方差的参照 |
| control variate | 控制变量 | 不改期望、降低估计方差的统计技巧 |
| critic / value model | 价值模型 | 预测某状态下未来期望回报的模型 |
| GAE | 广义优势估计 | 组合多步 TD residual 的优势估计器 |
| group-relative advantage | 组相对优势 | 回答奖励相对同题采样组的标准化位置 |
| effective sample size | 有效样本量 | 扣除样本相关性后真正提供的独立信息量 |
| credit assignment | 信用分配 | 判断哪些动作 / token 导致了最终结果 |

## 延伸阅读

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024)：精读 GRPO 算法部分，重点核对两个接口——组相对优势如何标准化、KL 约束如何进入目标；同时检验论文究竟是解决了 critic 成本，还是也解决了 token 级信用分配。
