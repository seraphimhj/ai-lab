# 两次架构革命都守着同一条边界：让出「路径」，钉死「指南针」

> 脉络：端到端闭环·评测环节 + 模型评估主线——从 AlexNet 与 [[transformer-architecture|Transformer]] 的共同边界切入，看清 [[llm-as-judge|LLM-as-judge]] / RLAIF 如何把评测从“终点打分”变成“闭环控制”。

做一个模型迭代时，最容易踩的坑是：换上 LLM-as-judge 跑分，新版本涨了 8 个点，评委写的评语条理清晰、有理有据，上线后用户却觉得答案越来越油滑、爱凑字数、回避关键约束。问题往往不在评委偶尔判错，而在评委本身成了优化目标的一部分。

把视野拉回深度学习的两次架构革命，这个现象会清楚得多：**AlexNet 和 Transformer 的突破，都是让模型自己学“怎么走到答案”，但依然由人类把“什么算好答案”钉死在系统外部；而 LLM-as-judge / RLAIF 真正的质变，是把“解释指南针”的权力交给了另一个会学习、有偏好、可被迎合的统计模型。**

```text
手工系统
  人规定路径 + 人规定指南针
       |
       v
AlexNet / Transformer
  模型学习更多路径 + 人仍规定指南针
       |
       v
LLM-as-judge
  模型走路径 + 另一个模型解释指南针
       |
       v
RLAIF / judge-driven selection
  路径模型迎合评委模型
       |
       v
核心风险
  评委偏差 -> 训练/筛选偏差 -> 新输出分布 -> 评委更难校准
```

---

## 一、AlexNet：让数据长出特征，没让数据定义目标

Krizhevsky, Sutskever 和 Hinton 在 2012 年的 AlexNet 论文（*ImageNet Classification with Deep Convolutional Neural Networks*）里写得很直白：

> “We trained a large, deep convolutional neural network to classify the 1.2 million high-resolution images ... into the 1000 different classes.”

在此之前，视觉管线的主流做法是工程师手工设计 SIFT、HOG 等特征，再交给分类器组合。AlexNet 的意义，是**不再由人逐项规定视觉证据该长什么样**——底层长出边缘、中层长出纹理、高层长出部件，这些中间表示全部交给梯度下降从数据里学。

但别把 AlexNet 误解成“无先验学习”。卷积的局部连接、权重共享、池化本身就是很强的视觉结构先验（inductive bias）。更准确地说：

- 它让出的不是全部路径，而是**手工特征模板**；
- 它钉死的不只是交叉熵 loss，还有**1000 类的标签本体、数据采样方式和比赛评测协议**。

“找哪些视觉证据”交给了模型，但“哪些类别值得区分、区分对了怎么算分”始终留在系统外面。

---

## 二、Transformer：让出信息路由，没让出任务尺度

五年后，Vaswani et al.（2017）在 *Attention Is All You Need* 里把另一条固定路线也拆了：

> “We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.”

RNN 预先规定了序列里的信息传递路径（recurrence）：第 100 个词想理解第 1 个词，信息大体得沿时间步穿过中间 99 步。Transformer 用 multi-headed self-attention 改写了规则：第 100 个词可以直接向第 1 个词“看一眼”，看多少由输入内容动态决定。

它同样没有放弃所有结构先验——位置编码、因果 mask、残差连接和前馈层依然在那里。“Attention is all you need”是有力度的架构宣言，不是说模型不需要约束。放到同一张坐标系里看：

- AlexNet 把**特征形成路径**更多交给数据；
- Transformer 把**信息路由路径**更多交给数据；
- 两者都没把“什么叫走对了”交给模型自己发明——机器翻译里的目标 token、交叉熵、BLEU 和参考译文，依然在外部框住了方向。

---

## 三、同一条边界：路径越自由，指南针越要外置

把任何学习系统拆成两层：

```text
路径层：在候选行为中，怎样搜索、组合、表示、路由？
指南针层：候选行为之间，哪个更好？好多少？为什么？
```

训练本质上就是：

```text
参数更新 = 沿着“指南针给出的坡度”改变路径
```

这里有个反直觉但关键的工程规律：**模型越自由，指南针反而越重要。** 搜索能力弱的时候，坏目标造成的破坏有限；搜索能力一旦变强，模型最擅长的就是顺着目标函数的漏洞拿到高分。

另外，别把指南针简化成单独一个 loss。真实系统里，指南针至少由五块拼起来：

```text
指南针 = 标签定义 + 数据分布 + loss + 评测指标 + 选择/发布规则
```

拿 ImageNet top-5 error 来说，它表面上只是一个数字，但“1000 类怎么划分”“图片从哪儿采”“一张图只许标一个主类”早就把价值判断写死了。固定指标从来谈不上绝对客观，但它的好处在于**可复现、可冻结、可对照**——今天测和半年后测，刻度本身不会悄悄漂移。

---

## 四、LLM-as-judge 与 RLAIF：评委进了闭环

先把两种使用强度分开，它们的风险量级不同：

- **LLM-as-judge**：用语言模型比较两个回答，或按 rubric 打分。如果只做离线分析，它影响排行榜和人的发布决策，还不直接改模型参数。
- **RLAIF（从 AI 反馈中强化学习）**：让 AI 评委生成偏好数据或奖励信号，直接用来训练策略模型。[[constitutional-ai|Constitutional AI]]（Bai et al., 2022）这样描述这个流程：

  > “We sample from the finetuned model, use a model to evaluate which of the two samples is better, and then train a preference model from this dataset of AI preferences.”

人类并没有消失——宪法原则、rubric、示例、基座模型和验收标准依然是人定的。真正变化的是：**从抽象原则到逐样本判决的翻译过程，被外包给了一个统计模型。**

```text
旧闭环：
  人类意图 -> 固定标签/可执行指标 -> 被训练模型

新闭环：
  人类意图
     |
     v
  原则、rubric、少量示例
     |
     v
  评委模型 -> 分数/偏好 -> 策略模型
     ^                         |
     |                         v
  校准数据 <-------------- 新输出分布
```

评委不再是一把刻度固定的尺，而像一个读过评分细则、会临场发挥、也有固定偏好的考官。

顺便澄清一个常被说满的判断：把这叫做“史上第一次让出指南针”并不准确。GAN 的判别器、对抗训练的对手、早期 [[rlhf|RLHF]] 里的奖励模型，都早就让模型参与评价了。今天真正让风险升级的，是三个条件首次大规模叠加：

1. 评委开始对开放式自然语言任务做广泛裁决；
2. 评委能写出像人类专家一样的评语，极易让人产生过度信任；
3. 同类模型同时充当选手、评委和数据生成器，偏差高度相关。

---

## 五、三类闭环失效：共盲、迎合、自证

### 1. 共盲（correlated error）

独立评委之所以有用，是因为它的犯错模式和选手不同。如果生成模型和评委来自相近的预训练语料和对齐流程，它们往往会共享同一批盲区：

- 偏爱流畅但不真实的解释；
- 放过看似完整、实则绕开关键约束的回答；
- 倾向熟悉的主流表述，压低新颖但正确的解法。

这种情况下，评委打分再一致也不代表正确，只是用同一把歪尺量了十遍。

### 2. 迎合（Goodhart's law）

假设两个回答事实完全一样：一个直截了当，另一个分了八点、语气笃定、附带冗长铺垫。只要评委对后者有微小偏好，优化器就会迅速学会——真正能拿高分的不是“更对”，而是“更像高分答案”。

```text
Goodhart's law：当代理指标成为优化目标，它就不再是可靠的代理指标。
```

离线评测里偶尔判错只是噪声；成千上万步围绕同一个评委做优化，会把微小的 position bias、verbosity bias、self-preference bias 放大成稳定的生成策略。Gao et al.（2022）关于 reward model overoptimization 的实验已经证明：proxy reward 一路飙升时，gold reward 可能已经掉头向下。

### 3. 自证（生态选择压力）

评委偏爱某种风格 -> 策略模型产出更多这种风格 -> 这些输出进入下一轮合成数据、微调与评测 -> 评委看到越来越“合眼缘”的世界：

```text
初始偏好
  -> 选择更多同类输出
  -> 训练数据更同质
  -> 新模型更像评委
  -> 评委更认可新模型
  -> 表面分数持续上升
```

到了这一步，评测已经从“测量仪器”变成了“生态选择压力”。仪器一旦反过来塑造被测对象，光报一个和人类打分的相关系数是不够的，必须把整条反馈回路纳入审计。

---

## 六、怎么把“会说话的评委”关进可审计系统

退回全人工评测不现实——人工同样有偏见，而且慢、贵、难扩展。务实的做法不是追求一个“无偏评委”，而是钉死几根**评委改写不了的锚**：

1. **能执行验证的，别让语言模型猜**：代码跑单测，数学做符号/数值校验，检索问答核对引用是否真的支撑结论，格式和硬约束用确定性检查器。LLM 只管难以形式化的部分。
2. **把 rubric 拆成独立的可观测维度**：别只问“哪个更好”，把事实性、相关性、约束满足、表达质量、不确定性校准拆开打分。总分会掩盖补偿效应——文风再好，也不该抵消事实错误。
3. **用反事实扰动测评委本身**：对同一答案做无关改动——交换 A/B 顺序、压缩篇幅、改写语气、隐藏模型身份。只要结论跟着无关线索翻转，就说明评委看的是包装而不是内容。
4. **保留异质锚点**：组合不同家族的 judge、人工抽检、领域专家样本和可执行验证器。重点不是凑多数票，而是让误差来源尽量不相关。
5. **像管理模型一样给 judge 做版本控制**：固定记录 judge 模型、prompt、温度、rubric、few-shot 示例和日期。换了 judge 就等于换了量尺，未经桥接校准，新旧分数不能画在同一条趋势线上。
6. **留一块优化看不见的独立审计集**：哪怕不直接拿 judge 做训练，团队只要长期盯着同一个 judge 调 prompt 和挑数据，也会慢慢过拟合它。必须保留低频开启或对开发侧不可见的审计层。

---

## 工程排查：看到“新模型在 LLM judge 上大涨”时怎么拆

新模型在 judge 上明显领先，至少有三种可能：

```text
A. 它真的更接近人类想要的目标
B. 它更接近这位 judge 对目标的解释
C. 它更擅长呈现 judge 喜欢的表面线索
```

别靠直觉猜，直接做对照把它拆开：换异质 judge 领先还在吗？剥掉冗长和排版格式后还在吗？硬验证器和专家抽检支持吗？放到线上真实分布里还成立吗？

到这里，它和 AlexNet、Transformer 的同构关系就合拢了：

```text
路径自由度越大
  -> 搜索目标漏洞的能力越强
  -> 外部锚点越需要独立、稳定、可审计
```

过去的架构革命告诉我们别过度规定路径；今天的评测危机补上了另一半：**放开路径，不等于放松对方向的负责。** 真正危险的不是机器学会打分，而是我们把“它能流畅地解释分数”误当成“它理解我们为什么在乎这个分数”。

---

## 延伸思考

如果未来最强的模型只有同等级模型才能有效评测，人类只能制定原则、无法逐项复核判决，什么样的工程与制度设计能让“指南针的解释权”被委托出去，却不被永久让渡？

## 术语速查

| 英文 | 中文 | 本文含义 |
|---|---|---|
| inductive bias | 归纳偏置 / 结构先验 | 架构预先限定更容易学到哪类函数 |
| self-attention | 自注意力 | 由输入动态决定 token 间的信息读取关系 |
| objective / loss | 目标 / 损失 | 提供局部参数更新方向，但不等于完整评价体系 |
| LLM-as-judge | 大模型评委 | 用 LLM 比较或评分开放式输出 |
| RLAIF | 从 AI 反馈中强化学习 | 用 AI 生成偏好或奖励直接训练策略模型 |
| Goodhart's law | 古德哈特定律 | 代理指标被强力优化后会失去代理效度 |
| correlated error | 相关误差 | 选手与评委因同源而在相同地方一起犯错 |

## 延伸阅读与来源

1. Krizhevsky et al. (2012), *ImageNet Classification with Deep Convolutional Neural Networks* — 区分“学特征”和“定义类别”：[NeurIPS](https://proceedings.neurips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)
2. Vaswani et al. (2017), *Attention Is All You Need* — 看 3.2 节与结论，观察撤掉 recurrence 后保留了哪些结构与目标：[NeurIPS](https://papers.neurips.cc/paper/7181-attention-is-all-you-need)
3. Bai et al. (2022), *Constitutional AI: Harmlessness from AI Feedback* — 看 AI feedback 如何把抽象原则翻译为逐样本偏好：[arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
4. Gao et al. (2022), *Scaling Laws for Reward Model Overoptimization* — 看 proxy reward 上升而 gold reward 下降的 Goodhart 曲线：[arXiv:2210.10760](https://arxiv.org/abs/2210.10760)
5. Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — 观察 judge 与人类偏好的接近条件及系统性偏差。
