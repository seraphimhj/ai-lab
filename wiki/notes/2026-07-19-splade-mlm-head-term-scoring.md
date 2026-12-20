# SPLADE 的 MLM head 到底怎么给一个词打分

> 脉络：承接 [[2026-07-15-splade-learned-sparse-retrieval]] 的追问；不再停留在“[[splade|SPLADE]] 把语义投回 30K 维词表”，而是逐层拆开一个词项的检索权重到底怎么从 MLM logit 算出来、梯度往哪流、线上怎么调试。
> 参考：Formal et al., *SPLADE v2* (arXiv:2109.10086)；DistilSPLADE。

很多人第一次看 SPLADE 时，容易把 MLM head 理解成“给输入的每个 token 打一个重要性分数”。这个理解是错的——如果只给输入 token 打分，那原文里根本没出现的词（query/document expansion）怎么可能拿到权重？

**核心结论**：SPLADE 让输入序列的**每一个位置**都对整张 30,522 维词表吐出一整排未归一化 logit，再依次经过 `ReLU → log(1 + x) → 跨位置 max`，把“某个上下文位置强烈点亮了词项 `i`”变成整段文本在词项 `i` 上的非负检索权重。它不是完形填空概率，而是用 MLM 词表投影做初始化、由排序损失和 FLOPS 正则共同塑形出来的**多标签路由分数**。

```text
输入 token 序列（长度 L）
  → BERT：每个位置 j 得到上下文化隐藏状态 h_j
  → MLM head：每个位置 j 对全词表输出 30,522 个 logits（张量形状 L × |V|）
       ├── ReLU：负 logit 精确置 0（决定能不能进倒排索引）
       ├── log(1 + x)：压缩极端大正值（防单一高分垄断点积）
       └── max over j：每个词项 i 跨位置只留最强证据 → 得到 |V| 维向量 w
  → ranking loss（点亮共享有用词） + FLOPS 正则（把无用维度压到 0 以下）
  → 稀疏点积 → 倒排索引检索
```

---

## 一、先纠偏：基本打分对象是“(位置 j, 词表词项 i)”

SPLADE v2 的核心公式是：

```text
w_i = max_j log(1 + ReLU(s_ij))
```

四个符号千万别看串：
- `j`：**输入位置**（比如句子里第 3 个 WordPiece）；
- `i`：**词表词项**（比如词表里的 `heart`、`myocardial` 或 `banana`）；
- `s_ij`：位置 `j` 对词表词项 `i` 的原始 MLM logit；
- `w_i`：整段文本最终在词表词项 `i` 上的检索权重。

长度为 `L` 的输入经过 MLM head 后，得到的是一个 `L × |V|` 的打分矩阵：

```text
                词表维度 i
              heart  myocardial  attack  banana  ...
位置 j=1        ...      ...       ...     ...
位置 j=2        ...      ...       ...     ...
位置 j=3        ...      ...       ...     ...
```

把它想成一场 `L` 位证人出席的听证会：每个上下文化位置都可以为全词表 30K 个候选词作证，最后每个词项只采纳最有力的那位证人。因为 `h_j` 已经融合了整句上下文，即便原文只写了 `heart attack`，某个位置的上下文向量在方向上也会靠近词表向量 `myocardial`，从而给它打出正 logit——这就是 expansion，而不是查静态同义词表。

---

## 二、logit 是怎么从 BERT 隐状态算出来的

对输入位置 `j`，[[bert|BERT]] 先输出上下文化隐藏状态 `h_j`，MLM head 做一层非线性变换后直接与词表矩阵做点积：

```text
z_j  = LayerNorm(GELU(W * h_j + b))
s_ij = e_i^T * z_j + b_i
```

其中 `e_i` 是词表中第 `i` 个 WordPiece 的输出向量，通常通过 **weight tying（权重绑定）**与输入 token [[text-embedding|embedding]] 共享参数（读入一个词和预测一个词共用同一套词汇坐标）；`b_i` 是词项偏置；`s_ij` 是可正可负的未归一化 logit。

> **注意**：别把“复用 MLM head”理解成“前向时把每个位置依次替换成 `[MASK]` 再预测”。SPLADE 前向时直接拿正常序列的各位置隐状态 `h_j` 过 MLM head，借用的是预训练学到的词表投影层和语言先验，根本不需要构造 `[MASK]`。

---

## 三、三道闸门：`ReLU`、`log1p`、`max` 各自干什么

1. **`ReLU`：`r_ij = max(0, s_ij)`（稀疏门 + 非负约束）**
   - 把负 logit 精确砍成 `0`，可以直接不写进倒排表；
   - 保证权重非负，避免点积里出现“两个负数相乘反而加分”的怪事。
   - **注意**：ReLU 本身不保证稀疏——如果 30K 个 logit 里有几千个为正，向量依然很稠密。真正把大多数维度推到 `0` 以下的，是训练时的稀疏正则。
2. **`log(1 + x)`：`u_ij = log(1 + r_ij)`（幅值压缩）**
   - 单调递增，不改排序，但边际增益迅速递减：

```text
原始正 logit：  0.6    1.1    3.0    5.0
log(1 + x)：   0.470  0.742  1.386  1.792
```

   - 防止少数超大 logit 垄断整段点积。注意 `log(1 + x)` 对任何正数依然为正，**它只压缩幅度，不制造零**。
3. **跨位置 `max`：`w_i = max_j u_ij`（取最强证据）**
   - 原版 SPLADE 用 sum pooling（多处弱证据或重复词会累加抬高权重）；v2 改成 max pooling，只保留整段里最强烈支持该词项的那次激活。

**这三步里哪一步创造了 expansion？都不是。** 扩展在 `s_ij` 的词表投影阶段就已经发生；三道闸门只负责筛掉负值、压平极端值、跨位置聚合。

---

## 四、手算一遍：`heart attack treatment`

下面用一组示意数字走完前向流程（仅展示算子，非真实 checkpoint 输出）：

```text
1) 原始 logits s_ij：
input position     heart   myocardial   treatment   banana
heart               4.2       1.1          0.2       -1.3
attack              2.7       3.0          0.6       -0.8
treatment           0.5       0.9          5.0       -0.4

2) 过 ReLU 后再做 log(1 + x) 得到 u_ij（banana 整列归零）：
input position     heart   myocardial   treatment   banana
heart              1.649      0.742         0.182      0
attack             1.308      1.386         0.470      0
treatment          0.405      0.642         1.792      0

3) 逐列取 max 得到最终稀疏向量：
w_heart      = 1.649  ← 位置 heart 胜出
w_myocardial = 1.386  ← 位置 attack 胜出（原文未出现，完成扩展）
w_treatment  = 1.792  ← 位置 treatment 胜出
w_banana     = 0      ← 不进入倒排索引

最终表示：{treatment: 1.792, heart: 1.649, myocardial: 1.386}
```

---

## 五、为什么这些权重绝不是 MLM 概率？

标准 MLM 会对同一位置的 30K 词表做 **softmax**，强迫所有词争夺总和为 `1` 的概率蛋糕——`heart` 涨了，其他词总和就必须跌。

SPLADE **没有 softmax**，每个词项维度独立激活，不需要总和为 1。一篇讲心肌梗死的文档完全可以同时把 `heart`、`attack`、`myocardial`、`infarction`、`treatment` 全部点亮。从任务结构上看，标准 MLM 是单标签完形填空（词间零和竞争），SPLADE 更像**多标签分类**（独立决定要打开哪些检索路由开关）。

因此 `w_i` 既不是“词 `i` 出现在文档中的概率”，也不是“文档陈述了词 `i` 的置信度”，而是经过检索训练塑形的 **term importance weight**。

---

## 六、训练动力：FLOPS 正则与 Max Pooling 的梯度流向

### 1. 两股力的拉锯

```text
L_total = L_rank + lambda_q * L_FLOPS(query) + lambda_d * L_FLOPS(document)

mean_i  = batch 内各样本在词项 i 上的平均权重 w_i
L_FLOPS = sum_i (mean_i)^2
```

- **Ranking loss**：鼓励点亮能让相关 query/doc 产生重叠的词项。
- **FLOPS 正则**：对全 batch 高频激活的词施加平方惩罚，把无用或过于泛滥的 `s_ij` 往 `0` 以下推；一旦穿过 `0`，ReLU 就把它精确归零，从倒排表里彻底抹掉。

### 2. 梯度通过谁回传？

因为最后做了跨位置 `max`，对每个词项 `i`，梯度主要只沿获胜位置回传：

```text
j* = argmax_j log(1 + ReLU(s_ij))
```

在上面手算的例子里，`myocardial` 是由 `attack` 位置的 3.0 胜出的；若排序损失希望拉高 `myocardial`，更新就会集中推动 `attack` 位置的上下文表示朝 `myocardial` 的词表向量靠拢。相比 sum pooling，max pooling 的反向信用分配更集中。

但千万别把 `argmax` 位置直接当成因果解释：`h_j` 本身已经混入了全句上下文，“`attack` 位置触发了 `myocardial`”只说明聚合层在这里取到最大值，不代表模型只靠 `attack` 这一个字做的决定。

---

## 七、工程调试：怎么审计一个 SPLADE 权重

调试 SPLADE 检索异常时，只打印 top weighted terms 很容易产生虚假的“可解释感”——词看着像人话，不等于原文真这么说了。建议给关键权重拉出完整六项排查：

1. 原始文本及 WordPiece 切分；
2. 最终 top weighted terms 及其原始 logit `s_ij`（离 0 多远）；
3. 每个 term 的 `argmax` 触发位置；
4. query 与 document 共享激活词及各自点积贡献 `w_qi * w_di`；
5. 该词项在语料中的 document frequency / posting-list 长度（判断是否泛滥）；
6. 结合业务确认它属于**合理召回路由**，而不是错误扩展。

SPLADE 的可解释性边界很清楚：**召回路由可审计，但不等于文档事实可证明。**

---

## 延伸思考

SPLADE 用 FLOPS 正则把“少扫 posting lists”写进了训练目标，但线上真实延迟还取决于硬件、索引压缩格式、缓存命中和动态剪枝策略。当训练代理目标和真实执行成本脱节时，模型会不会出现类似 reward hacking 的现象——学出一种“FLOPS 指标很低，但线上检索一点不快”的稀疏分布？

---

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| MLM head | 掩码语言模型预测头 | 把位置隐藏状态投影到完整词表的模块 |
| logit | 未归一化分数 | softmax 前的词表分数；SPLADE 直接对其做稀疏激活 |
| weight tying | 权重绑定 | 输入 embedding 与输出词表投影共享参数 |
| ReLU | 线性整流 | 将负 logit 精确置零，提供稀疏门 |
| log1p | `log(1 + x)` 变换 | 压缩正激活的动态范围 |
| max pooling | 最大池化 | 每个词项跨输入位置只保留最强证据 |
| expansion | 词项扩展 | 激活原文未出现但有助匹配的词表项 |
| term weight | 词项权重 | 文本在某词表维度上的最终非负检索分数 |
| FLOPS regularizer | FLOPS 正则 | 惩罚 batch 平均激活平方，近似约束倒排计算成本 |
| posting list | 倒排表 | 某词项对应的文档及权重列表 |

## 下一步线索

实操验证比再读一遍公式管用：拿一个现成 SPLADE checkpoint，对同一批文本导出 `(term, final weight, argmax position, raw logit)`，对比不同 FLOPS 正则强度下非零词数、热门词 posting 长度与检索指标的 Pareto frontier，再对照 *An Efficiency Study for SPLADE Models*（SIGIR 2022）的实测效率结论。
