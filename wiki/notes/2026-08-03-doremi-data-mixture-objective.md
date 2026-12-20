# 数据配比不是预处理，而是隐形的目标函数：用 DoReMi 看懂预训练「给谁更多梯度」

> 脉络：大模型预训练 + 统一数学框架 + 端到端闭环。承接 [[2026-08-02-token-credit-assignment|08-02]]（一条回答里每个 token 分多少权重 `w_t`），把镜头拉高一层：在 token 进模型之前，数据采样配比 `alpha_d` 已经决定了各个领域能拿到多少梯度。参考：[[data-mixture-doremi|DoReMi]] (Xie et al., NeurIPS 2023, arXiv:2305.10429)。

很多团队训大模型时，会把“代码占 20% 还是 5%、网页占 70% 还是 50%”当成训练前的数据清洗杂活，交给数据团队拍脑袋定个经验比例，以为真正的目标函数是模型里的 Cross-Entropy。但从优化视角看，这是一个大误解。

**一句话结论**：预训练的数据配比 `alpha` 就是领域级的损失权重——它是没写在模型结构图里的 objective。DoReMi 的核心不是“哪里 loss 高就多喂哪里”，而是用**相对参考模型的超额损失（excess loss）**找出“还没学够”的领域，再用小模型把配方搜出来迁移给大模型。

```text
原始语料：web / books / code / papers / wiki / ...
                         |
                         v
                采样比例 alpha_d
                         |
                         v
L(theta) = sum_d alpha_d * E_{x~D_d}[token NLL]
              |
              +-- alpha_d 决定领域 d 获得多少训练步
              +-- 也决定它向参数写入多少梯度
                         |
          人工配比的问题：规模 != 价值 != 未学会程度
                         |
                         v
DoReMi
  1. 用默认配比训练小型 reference model
  2. 训练 proxy model，追逐各领域的 excess loss
  3. 汇总得到领域权重，重采样数据
  4. 用固定新配比训练最终大模型
                         |
                         v
闭环问题：proxy 上的“该补什么”，能否迁移到大模型与下游？
```

---

## 1. 采样比例为什么就是目标函数

把标准语言模型预训练的 NLL 按 `K` 个语料领域展开，设领域 `d` 的采样概率为 `alpha_d`：

```text
L(theta, alpha)
  = sum_d alpha_d * E_{x ~ D_d}[-log p_theta(x)]
  = sum_d alpha_d * L_d(theta)
```

对参数求梯度：

```text
grad L = sum_d alpha_d * grad L_d
```

这和多任务学习的显式加权 loss 在期望上完全等价——一个是在样本进来后把 loss 乘上 `alpha_d`，一个是按概率 `alpha_d` 把样本采进 batch。08-02 的 `w_t` 决定单个 token 的参数更新权，今天的 `alpha_d` 决定整个领域的参数更新权。

顺手厘清一个常见直觉：**某个领域的数据量翻倍，总训练 token 数不变时，模型对它的重视程度未必翻倍。** 只有按原始 token 规模直接采样才会如此；去重、温度采样、上限截断和人工配比都会把“仓库里有多少数据”和“优化器实际看了多少次”拆成两本账。

---

## 2. 为什么不能直接给“高 loss 领域”加权

最直觉的动态配比想法是：哪个领域 loss 高就多采哪个。但这很容易翻车，因为观测到的 loss 混杂了三件事：

```text
observed loss
  = 可学习但尚未学会的部分
  + 领域本身的不可约难度
  + 噪声、乱码、脏数据
```

代码、数学和专有名词密集的文本天然比模板化网页难预测，乱码的 loss 更是高得离谱。如果只追绝对 loss，优化器会把宝贵的算力全烧在永远猜不准的噪声或高熵文本上。

DoReMi 的解法很巧妙：不看绝对 loss，看 **proxy model 相对 reference model 的超额损失（excess loss）**：

```text
excess_d(x) = loss_proxy(x) - loss_reference(x)
```

reference model 和 proxy model 规模相当，先用默认配比训好，充当一把“领域固有难度标尺”：
- 两个模型在某领域 loss 都很高：大概率本来就难，没必要盲目砸钱；
- reference 已经做得不错、proxy 却落后一大截：说明 proxy 在这块没学够；
- proxy 追平甚至反超 reference：继续抢预算的紧迫性下降。

DoReMi 背后用的正是 **Group DRO（group distributionally robust optimization，组分布鲁棒优化）**——不是追平均表现，而是动态盯住相对基线落后最严重的领域。

---

## 3. DoReMi 四步流与三领域直觉

1. **训 reference model**：用默认配比 `alpha_ref` 训一个小模型，给各领域定下可达损失的基线。
2. **训 proxy model 做 minimax 博弈**：训另一个同规模小模型 proxy，同时维护动态领域权重 `q_d`。哪个领域近期 excess loss 大，就提高它的 `q_d`：
   ```text
   min_theta max_q sum_d q_d * E_{x~D_d}[loss_proxy(x) - loss_ref(x)]
   ```
   `q` 像一位专门挑短板的考官，proxy 像不断补短板的学生。只要某科短板补上了，它的 excess loss 下降，考官就会立刻把注意力挪到下一个短板。
3. **汇总成固定 mixture**：把训练过程中动态变化的 `q` 平均/汇总，得到一套固定领域配比，用来重采样预训练数据。
4. **用新配方训大模型**：最终大模型不做昂贵的在线 Group DRO，而是直接拿小模型搜出来的固定配方训。论文里，用 280M proxy 搜出的权重去训 8B 模型，在 The Pile 上比默认配比平均 few-shot 下游准确率高 6.5 个百分点，且只用约 2.6 倍更少的训练步数就追平基线。

### 三领域思想实验（解释性示例）

假设默认采样是 `web 70% / code 15% / books 15%`，训练中途测得：

```text
领域    proxy loss    reference loss    excess loss
web       2.4              2.5             -0.1
code      3.8              3.1              0.7
books     3.0              2.9              0.1
```

别被 `code` 绝对 loss 最高带偏，真正触发调权的是 `excess loss = 0.7`——proxy 在代码上相对基线落后最多，所以 `q_code` 上调；`web` 数据量最大，但 proxy 已经追平 reference，可以降权腾出预算。

有意思的是，某个领域被降权后，它自己的 perplexity 反而可能变好。因为默认配比里往往塞满了重复、低边际价值的样本；少看一点冗余数据，把算力腾给其他领域后，共享表示变强，反过来还能反哺这个领域。**数据量 ≠ 信息量，采样次数 ≠ 新增梯度信息，领域之间也不是彼此孤立的。**

---

## 4. 放回端到端闭环与 MoE 同构

数据配比的偏差不会停在预训练阶段，它会沿着整个闭环放大：

```text
领域划分 -> 采样比例 alpha -> 梯度暴露量与共享表示 -> 能力与失败切片
   ^                                                        |
   +----------- 下一轮数据 mixture <-- 选模 / 蒸馏 / 合成数据 <-- benchmark / RM
```

如果 [[benchmark-evaluation|benchmark]] 偏重代码，团队调高代码权重，模型写代码更强后又更容易通过代码筛选器生成合成数据，原始偏好一轮轮自我强化。反过来，某个线上高价值但没被单独划成独立 group 的稀缺能力，在粗粒度分组里一开始就被平均淹没了（和检索单向量、评测单均值过早聚合是同一个毛病）。

这和 07-29 的 **[[mixture-of-experts|MoE]]** 也是同一个结构：
- MoE 的 router 决定：这个 token 把**计算预算**分给哪个专家；
- 数据 mixture 决定：这一步把**梯度预算**分给哪个领域。

两者面临完全相同的坍缩风险：只按当前强信号路由，强者恒强、弱者永远吃不到更新。所以 MoE 要加负载均衡，数据配比要防领域权重坍缩。

---

## 5. 最强反驳与三条硬边界

对 DoReMi 最扎实的质疑是：**280M 小模型觉得“最缺”的数据，8B 甚至 70B 大模型也一定最缺吗？**

不一定。模型规模一变，各领域的 scaling rate、跨领域迁移能力、对噪声和长尾模式的拟合速度都可能跟着变。DoReMi 实际押注的是一种**跨规模排序稳定性（scaling transfer）**——小模型测出的边际价值排序在大模型上大体不反转。论文给出了经验支持，但这不是数学定理。

除此之外还有三条边界：
1. **领域划分边界**：group 划得太粗，稀缺能力被组内平均抹掉；划得太细，excess loss 估计噪声飙升。
2. **reference 边界**：reference mixture 本身带着人的先验，excess loss 只衡量“相对这把尺落后多少”，不代表绝对业务价值。
3. **目标边界**：不看下游任务能防止对特定 benchmark 过拟合，但也意味着它不知道线上哪类错误代价最高。

---

## 留个思考

- 把数据配比当成目标函数后，回到你自己的项目里：除了“各数据源有多少条”，你最想检查的是什么（例如各数据源实际贡献的有效梯度、某个高风险失败切片有没有被独立分组，还是离线评测怎么反向塑造了采样器）？
- 如果预训练早期需要广覆盖、后期需要补特定短板，那么“一套固定 mixture 训到底”会不会像“一个固定学习率训到底”一样粗糙？如果改成动态 mixture，怎么避免采样器和模型互相追逐引发振荡？

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| data mixture | 数据混合配比 | 各语料领域进入训练流的采样概率 |
| domain weight | 领域权重 | 领域 loss / 梯度在总目标中的系数 |
| reference model | 参考模型 | 给各领域建立可达损失基线的小模型 |
| proxy model | 代理模型 | 低成本搜索数据配方的小模型 |
| excess loss | 超额损失 | `loss_proxy - loss_reference`，近似“尚未学够”的程度 |
| Group DRO | 组分布鲁棒优化 | 动态盯住相对落后领域的 minimax 优化方法 |
| minimax | 极小极大 | 模型补短板、领域权重寻找最大短板的博弈 |
| scaling transfer | 跨规模迁移 | 小模型学到的配比能否有效迁移到大模型 |

## 延伸阅读

- Sang Michael Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining* (NeurIPS 2023, arXiv:2305.10429)：重点看 Section 2 的 domain reweighting objective，以及 proxy-to-full-model 的迁移实验。
- 顺着思考题往下追：从固定 mixture 走向 **curriculum learning** 与 **online data selection**，核心看点是如何抑制采样器与模型参数之间的耦合振荡。
