# DAgger 之后为什么是 RL：把训练分布直接做成部署分布，而不是去追它

> 脉络：承接 [[2026-08-14-teacher-forcing-exposure-bias|08-14]]（Teacher Forcing 的 [[exposure-bias-dagger|exposure bias]]）与 [[2026-08-15-scheduled-sampling-dagger-distribution-shift|08-15]]（Scheduled Sampling / DAgger），并收口 [[2026-08-02-token-credit-assignment|08-02]]（[[credit-assignment|信用分配]]）、[[2026-08-12-importance-sampling-hidden-objective|08-12]]（[[importance-sampling|importance sampling]]）与 [[2026-08-13-kl-regularization-trust-region|08-13]]（[[kl-divergence-regularization|KL 信任域]]）三条线索，回答“模仿学习的终点为什么不是更聪明的模仿，而是换锚到 RL”。

顺着 08-14 和 08-15 的思路走下来，DAgger 看似已经把分布错位治好了：模型走到哪，专家就在哪标正确动作。可一旦放到真实大模型后训练或复杂决策任务里，DAgger 立刻撞上两堵硬墙——专家不可能随叫随到，而且你永远不可能靠模仿超越专家。

**一句话结论**：DAgger 只是让数据分布去追策略访问的状态，监督信号依然钉死在“模仿专家”；RL 直接换掉锚——不再模仿外部分布，而是在策略自己采样的分布上最大化回报，第一次从目标函数结构上直接满足“训练分布 = 部署分布”，代价是背上三本新账：**稀疏回报的信用分配、必须外挂的 KL 信任域、以及 on-policy 的采样与方差税**。

```text
08-14 Teacher Forcing：训练看专家历史，上线看模型历史 -> exposure bias
  |
  v
08-15 DAgger：让“数据分布”去追“策略访问的状态”
              但监督仍是模仿专家 -> 天花板 = 专家，且需专家随叫随到
  |
  v
今天 RL 换锚：在策略自己的分布上直接最大化回报
              on-policy 让“训练分布 == 部署分布”直接成立
              |
              +--- 代价账 1：稀疏回报 -> 信用分配（接 08-02）
              +--- 代价账 2：目标只指方向不指禁区 -> KL 信任域（接 08-13）
              +--- 代价账 3：每轮重采样 -> 旧数据复用诱惑与 IS 方差（接 08-12）
```

---

## 一、DAgger 治好了什么，没治好什么？

DAgger 修好的是**数据来自哪里**这一环：行为克隆（BC）只在专家走过的路上训练，DAgger 改成在当前策略会走到的路上训练，完成了数据侧的 on-policy 化。

但它没动监督信号那一行——依然要求“模仿专家在这个状态的动作”。这带来两个硬前提：

1. **专家随叫随到**：每轮 rollout 的新状态都要有人标出正确下一步。在模拟器里还能查强教师或真值，在真实环境里每次失败都要人类重标，成本随 horizon 线性飙升。
2. **专家水平就是天花板**：损失函数一直在把策略往专家方向拉，策略可以逼近专家，却不可能系统性地超越专家，因为它从未因“比专家做得更好”而拿到过正向信号。

---

## 二、换锚：不再追外部分布，直接优化策略自己的分布

BC 和 DAgger 的目标函数都长这样：

```text
max  E_{(x,y) ~ D} [ log pi_theta(y|x) ]
```

期望落在外部给定的数据分布 `D` 上（BC 是专家轨迹，DAgger 是专家重标后的策略状态），模型永远在**追一个外部分布**。

[[rlhf|RLHF]] / [[ppo-clipping|PPO]] 把目标换成了：

```text
max  E_{y ~ pi_theta} [ r(x,y) ]  -  beta * KL(pi_theta || pi_ref)
     ^^^^^^^^^^^^^^^^                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
     期望落在策略自采分布上            KL 锚住参考分布（08-13 的信任域）
```

这一行里发生了两件决定性的转向：

1. **期望分布从 `D` 换成 `pi_theta`**：策略梯度估计的是 `E_{y ~ pi_theta}[ grad log pi_theta(y|x) * A(x,y) ]`。训练时用谁采样，就优化谁的期望，上线时也是这个分布采样。**“训练分布 = 部署分布”不再靠数据重标去追，而是由目标函数的结构直接保证。**
2. **监督信号从“专家动作”换成“环境回报”**：模型不再问“专家会怎么走”，而是问“我这么走能拿多少分”。天花板从专家水平解锁成回报本身——这正是 AlphaGo 先用人类棋谱做 BC 起步、再上 RL 自我对弈越过所有人类棋手的数学形态。

当然，也有人把 DAgger 和 RL 看成连续光谱：DAgger 里的专家动作可以视作一种状态相关的奖励，RL 里的 KL 正则也在起类似参考分布的拉力。但两者有一条跨不过去的分界：DAgger 的标签依赖外部专家，而 RL 的回报来自环境——**环境不会因为某个状态是模型自己搞出来的就拒绝打分**，这正是 RL 能原生处理策略诱导分布的根源。

---

## 三、换锚之后背上的两本硬账

### 代价账 1：稀疏回报与信用分配（接 08-02）

期望落在 `pi_theta` 上，最贵的地方在回报稀疏：一次[[tool-use|工具调用]]循环跑了几百个 token，最后只返回一个成败信号，梯度 `grad log pi_theta(y|x) * A` 却要把这一个数摊给每个 token。不同算法的差别全在这笔 **credit assignment（信用分配）** 账上：

- **REINFORCE**：整条轨迹的回报原样乘到每个 token 上，方差巨大；
- **PPO**：用 critic 估基线算 [[gae-advantage-estimation|advantage]] `A = 回报 - 基线` 降方差，再加 clip 限幅；
- **[[grpo|GRPO]]**：同一 prompt 采 `k` 个回答，用组内相对奖励当 `A`，省掉 critic（详见 `2026-08-02-token-credit-assignment.md`）。

方差是 on-policy 的天然税：`pi_theta` 每更新一步就变，旧样本立刻过期；同轨迹 token 高度相关，分摊回报进一步放大噪声。很多人抱怨 PPO 不稳定，大头其实不是 clip 写错了，而是“在策略自己的分布上求期望”本身就贵。

### 代价账 2：KL 信任域为什么在 RL 里不是装饰（接 08-13）

08-13 把 KL 读成了分布空间的信任域，今天补上另一半：**为什么 [[instruction-tuning|SFT]]/BC 不需要 KL 惩罚，RL 却必须随身携带？**

- **BC 的目标是分布本身**：`max E log pi_theta` 每一步都在往数据分布靠，目标自带“会说人话的区域”和漂移终点；
- **RL 的目标是回报**：`max E r` 只告诉你“哪里分更高”，不告诉你“哪里不能去”。没有 KL 锚，策略会一路滑向奖励模型的漏洞区（reward hacking，见 [[2026-08-01-llm-as-judge-systematic-bias|08-01]] 对 [[llm-as-judge|LLM-as-judge]] / reward model 被迎合的讨论）。

所以 KL 在 RL 里同时干两件事：画**信任域**（别走出奖励模型可信邻域），以及保**支持度**（把策略留在 `pi_ref` 还会说人话的覆盖区内）。这也解释了为什么 SFT 里几乎不提 KL，[[dpo|DPO]] 把 KL 隐式嵌进 loss，而 PPO 必须显式挂着 KL——三者离“纯回报优化”越近，就越需要外部锚。

---

## 四、统一收口：三行式子，一根轴

把这条主线的三个方法并排放在一起：

```text
BC     : max  E_{(x,y) ~ D}     [ log pi_theta(y|x) ]                      目标 = 贴近数据分布（前向 KL）
DAgger : max  E_{(x,y) ~ D_pi}  [ log pi_theta(y|x) ]                      目标不变，数据换成策略诱导分布
RLHF   : max  E_{y ~ pi_theta}  [ r(x,y) ] - beta * KL(pi_theta || pi_ref) 数据自采，目标换成受约束回报
```

它们都在同一根轴上：**监督信号来自外部分布（专家/数据），还是来自环境回报（策略自己的轨迹）？** DAgger 和 RL 都做了数据 on-policy 化，真正分道扬镳的是“谁定义什么是对的”。

再往下看梯度层，就能把前几篇的线索彻底合拢：

```text
grad J = E_{y ~ pi_theta} [ grad log pi_theta(y|x) * A(x,y) ]
```

如果图省事，拿旧策略 `pi_old` 采的数据直接估这个期望，就成了**梯度层的 covariate shift**。08-12 的 importance sampling 给出修正：乘权重 `pi_theta / pi_old`，但分布一拉开权重就指数爆炸、方差失控；PPO 的 clip 就是在“纠偏”和“控方差”之间的工程折中。

```text
08-14 exposure bias     = 推理层的条件分布错位
08-15 DAgger            = 采样层让数据去追策略分布
08-12 importance weight = 分布不匹配时的修正器，税是方差
今天  on-policy RL      = 不靠事后修正，直接让期望落在正确分布上
```

“为什么 PPO 需要 on-policy（或带 clip 的近似）”不是实现洁癖，而是统计一致性要求：**期望在哪个分布下，数据就该从哪个分布来。**

> **一个值得玩味的退化特例**：如果把奖励函数恰好设成 `r(x,y) = beta * log(p_data(y|x) / pi_ref(y|x))`，RLHF 目标会精确退化成 `-beta * KL(pi_theta || p_data)`——即**反向 KL**。BC 是前向 KL（数据 -> 模型，mode-covering，逼模型覆盖数据的每个模式）；这个特例是反向 KL（模型 -> 数据，mode-seeking，让模型聚焦最高质量模式）。同一套分布匹配骨架，只翻一个方向，优化行为就截然不同。

> **压力测试**：“PPO 复用旧策略数据再用 clip 限幅，不就是 RL 版的 Scheduled Sampling 吗？”
> 不是。Scheduled Sampling 是无原则地把模型输出和原标签混在一起，偏离是隐式且不可控的；PPO 的 clip 限幅和 `beta` 信任域则在目标函数里对“允许偏离多远”做了显式定价。

---

## 五、工程落点：什么时候停在 DAgger，什么时候必须上 RL

- **留在 DAgger**：专家便宜（可查询、可重标）、状态可在沙箱/模拟器里复现、失败代价极高（付款、删库等 08-15 提到的强护栏场景）。此时交 RL 的方差税不划算。
- **必须上 RL**：回报可算但专家不可得（动作空间太大、人工标不过来），或任务目标明确要求**超越专家**（博弈、代码/数学推理、复杂控制）。但前提永远是回报函数本身足够可信，否则只是高效地迎合一个歪掉的指南针。

---

## 延伸思考

如果“训练分布 = 部署分布”是统计一致性的要求，而 RL 用“期望落在 `pi_theta` 上”直接满足了它——那么当部署环境本身持续漂移（用户分布变化、工具接口升级）时，**训练与部署的“同一性”究竟锚在哪个时间点上才算数？** 分布一致永远只是一个瞬时快照，而线上是流动的过程。

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| Behavior Cloning (BC) | 行为克隆 | 在外部数据分布上最大化 log-likelihood 的模仿学习 |
| On-policy | 同策略采样 | 训练数据由当前待优化策略自己采样产生 |
| Credit Assignment | 信用分配 | 把稀疏序列回报分摊到各 token 的学习权重 |
| Advantage | 优势函数 | 回报减去基线，用于降方差的信用权重 |
| Trust Region | 信任域 | KL 正则界定的、允许策略漂移的分布邻域 |
| Reward Hacking | 奖励投机 | 策略钻回报函数漏洞而非优化真实目标 |
| Forward / Reverse KL | 前向 / 反向 KL | mode-covering 与 mode-seeking 两种分布匹配方向 |
| Importance Weight | 重要性权重 | 分布错位时的期望修正因子，代价是方差 |

## 延伸阅读

- `2026-08-02-token-credit-assignment.md`：PPO / GRPO 信用分配细节（本文代价账 1 的展开版）。
- `2026-08-13-kl-regularization-trust-region.md`：KL 信任域完整论证（本文代价账 2 的展开版）。
- Schulman et al., *Proximal Policy Optimization Algorithms* (arXiv:1707.06347)：看 clip 如何在偏差与方差之间定价。
- 后续切面：为什么 RLHF 的 reward model 和策略常需交替迭代（online DPO / iterative RLHF）——把“指南针会被迎合”和“on-policy 期望”拼成完整闭环。
