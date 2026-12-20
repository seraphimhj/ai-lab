---
title: Google DeepMind
created: 2026-05-10
updated: 2026-12-20
type: entity
tags: [company, lab, llm, deeplearning]
sources: []
---

# Google DeepMind

Google DeepMind 是 Alphabet 旗下的 AI 研究实验室，由 Google Brain（2011）和 DeepMind（2010）于 2023 年合并而成。DeepMind 是全球最具影响力的 AI 研究机构之一，在基础模型、强化学习和科学计算领域均有突出贡献。

## 核心模型与成果

### 基础模型

- [[palm]]（2022）：540B 参数，Pathways 系统首次大规模验证
- Gemini（2023-2024）：原生多模态模型，Ultra/Pro/Nano 三级
- [[gemma]]（2024）：基于 Gemini 技术的开源轻量模型

### Scaling 研究

- **Chinchilla**（2022）：提出计算最优的训练数据量法则——模型参数和训练 Token 应等比增长
- **Scaling Laws**（Kaplan et al., 2020）：神经网络性能的幂律缩放规律

### 强化学习里程碑

- AlphaGo（2016）：击败围棋世界冠军
- AlphaZero（2017）：通过自我对弈掌握多种棋类
- AlphaFold（2020-2024）：蛋白质结构预测的革命性突破

## 技术贡献

- **Transformer**：核心团队成员参与提出了 [[transformer-architecture]] 架构
- **JAX**：高性能数值计算框架
- **TPU**：与 Google 硬件团队合作设计 AI 专用芯片
- **Flax / Pax**：基于 JAX 的深度学习框架

## Gemini 系列

Gemini 是合并后 Google DeepMind 的旗舰产品：

- **Gemini Ultra**：最大规模，接近 GPT-4 水平
- **Gemini Pro**：面向企业应用
- **Gemini Nano**：端侧部署的轻量版本
- 原生支持文本、图像、音频、视频多模态

## 研究文化

Google DeepMind 以基础研究见长，发表了大量高影响力论文。其研究覆盖从理论到应用的完整链条，同时注重 AI 安全和对齐研究。

## 与竞争对手对比

- 相比 [[openai]]，DeepMind 更注重基础研究和科学应用
- 相比 [[anthropic]]，DeepMind 规模更大、研究方向更广
- 与 [[meta-ai]] 在开源策略上形成互补

## 相关概念与实体

- [[chinchilla]] — DeepMind 提出的计算最优预训练模型，确立参数与数据等比缩放范式
- [[muvera-fde]] — Google Research / DeepMind 提出的固定维编码代理索引，将多向量检索编译回 MIPS
- [[scaling-laws]] — 贯穿 Chinchilla 等研究的神经网络计算最优缩放理论框架
