---
title: 卷积神经网络（CNN）与归纳偏置
created: 2026-12-20
updated: 2026-12-20
type: concept
tags: [architecture, deeplearning, cv]
sources: []
---

# 卷积神经网络（CNN）与归纳偏置

**一句话定义**：卷积神经网络（Convolutional Neural Network, CNN）用在图像上滑动的小卷积核逐层提取特征。它把三条关于图像的先验直接写进结构：**局部性**、**平移等变**和**层次性**。这让它在数据有限时很省样本，也给它在数据足够大时设了上限。

## 核心直觉

一张图里，判断"这是不是猫耳朵"只需要看一小块邻域，同一种边缘出现在左上角和右下角含义相同。CNN 把这两个观察做成结构：

- **局部性（Locality）**：卷积核只看一个小窗口（如 3×3、5×5）。
- **平移等变（Translation equivariance）**：同一个卷积核扫过整张图，物体平移，特征图跟着平移。权重共享也让参数量远小于全连接。
- **层次性（Hierarchy）**：浅层学边缘和颜色斑块，中层学纹理和部件，深层学物体；池化或步长逐步扩大感受野。

## 三个里程碑

| 论文 | 年份 | 解决了什么 |
| :--- | :--- | :--- |
| AlexNet | 2012 | 深层 CNN + GPU + ReLU/Dropout + 大数据，在 ImageNet 上终结手工特征工程 |
| ResNet | 2015 | 残差连接让网络学"增量"而不是重造，解决"再深就训不动"的退化问题，网络堆到 100+ 层 |
| ViT | 2020 | 不用卷积，把图切成 patch 交给 Transformer。数据足够大时，CNN 的先验从优势变成束缚 |

## 关键判别点与边界

- **归纳偏置是数据不足时的补丁**：ViT 只在 ImageNet（约 130 万张）上从零训练时输给 ResNet，在 JFT-300M 这样的大数据上预训练后反超。先验省下的是样本，限制的是表达。
- **卷积和注意力不是非此即彼**：ViT 浅层的一些注意力头自己学出了类似小感受野卷积的局部模式，切 patch 在实现上就是一次 stride=patch 的卷积。Swin 等工作又把局部窗口加了回来，说明在中小数据上局部性仍然划算。
- **"让数据决定"是一条连续的线**：AlexNet 把特征从手工设计交给梯度，ResNet 把"每层学什么"交给残差，ViT 把局部性先验也交出去。网络深度、卷积核大小、位置编码这些结构选择，至今仍由人设计。

## 相关概念与实体

- [[transformer-architecture|Transformer 架构]]：ViT 用它替代卷积主干，二者对比的核心就是归纳偏置的强弱。
- [[scaling-laws|缩放定律]]：ViT 的结论本质上是"先验 vs 数据规模"的权衡曲线。
- [[clip|CLIP]]：图像编码器同时有 ResNet 和 ViT 两种版本，是 CNN 到 ViT 过渡的直接见证。
- [[flash-attention|FlashAttention]]：注意力替代卷积后，长序列的注意力计算成本成为新的工程瓶颈。

## 关联笔记

- [[20260516T231626--paper-alexnet__paper]]：AlexNet 论文精读（把特征工程交给深网络）
- [[20260517T110700--paper-resnet__paper]]：ResNet 论文精读（残差学习与退化问题）
- [[20260519T193001--paper-vit__paper]]：ViT 论文精读（数据足够，先验可舍）
- [[20260516T224938--paper-attention-is-all-you-need__paper]]：Transformer 论文精读（用注意力替代 RNN/CNN 的拓扑）
