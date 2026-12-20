---
title: τ-bench
created: 2026-12-20
updated: 2026-12-20
type: entity
tags: [benchmark, agent, agentic, llm]
sources: []
---

# τ-bench

**一句话定义**：τ-bench（Tool-Agent-User Benchmark）是由 Sierra Research 推出的面向真实业务场景的 Agent 评测基准，通过模拟动态多轮用户交互、领域 API 工具调用与严格业务政策约束，并提出 **`pass^k`** 指标，专门暴露大模型 Agent 在生产环境中的**稳定性与一致性短板**。

## 核心机制与直觉

传统 Agent 基准（如单轮 Function Calling 测试）往往只看模型能不能拼出合法的 JSON 参数，测不出生产上线后的致命问题：真实用户不会一次把需求说全、会临时改主意，而企业客服/运营还必须严守退款规则、身份核验等硬性 Policy。

τ-bench 构建了一个**三方闭环仿真环境**，目前核心覆盖零售（τ-retail）和航空（τ-airline）两大高约束业务域：

```text
  LLM User Simulator (扮演信息不全、会反悔的真实客户)
          │  多轮自然语言对话
          ▼
   Agent Under Test (受限于 Domain Policy 文档)
          │  调用真实状态变更 API (查订单/改签/退款)
          ▼
  Deterministic Database & Tool Env ──► 最终数据库状态比对 (Exact State Match)
```

评测设计上有两项决定性创新：
1. **终态数据库确定性判分**：不靠主观 LLM 打分，直接比对多轮对话结束后模拟数据库的最终状态（以及必要回复要点）是否与标准答案哈希一致，彻底杜绝“嘴上答应了退款、工具调用却少传参数”的假成功。
2. **引入 `pass^k` 可靠性指标**：不同于代码基准常用的 `pass@k`（试 $k$ 次只要成功 1 次就算过），`pass^k` 衡量**连续独立运行 $k$ 次全部成功的概率**。若单次成功率 $p = 0.6$，则 `pass^8` 会暴跌至 $0.6^8 \approx 1.7\%$——精准刻画生产级 Agent “偶尔对没用，必须次次对”的严苛要求。

| 维度 | 传统工具基准 / `pass@k` | τ-bench / `pass^k` |
| :--- | :--- | :--- |
| **交互形态** | 单轮或固定脚本 | LLM 模拟用户的动态多轮对话 |
| **约束复杂度** | 仅校验 API Schema | 叠加长篇领域 Policy 与隐含前置条件 |
| **成功判定** | 字符串/格式匹配或单次命中 | 数据库终态精确匹配 + 连续 $k$ 次全通 |

## 关键判别点与边界

- **揭示长链路误差复利**：即便前沿模型在 τ-bench 上单次 `pass^1` 能达到 50%–70%，`pass^8` 依然常常跌破 30%。根源在于多轮工具调用中的微小疏漏（漏查一条政策、算错差价、未向用户二次确认）会在步骤间不可逆地累积。
- **用户模拟器的自身方差**：τ-bench 依赖强 LLM（如 GPT-4）扮演用户，模拟器偶尔会出现偏离人设、提前泄露天机或无理纠缠的情况，因此单次评测分数存在噪声，需要多 trial 取均值。
- **不覆盖开放式代码/物理世界探索**：τ-bench 聚焦于**规则密集、状态可精确验证**的企业服务流（CRUD + Policy），与开放式软件工程基准（如 SWE-bench）互补而非替代。
- **工程启示**：在 τ-bench 上提分，单靠拉长 Prompt 塞规则很快会触顶，往往需要把硬性 Policy 下沉为工具层校验、状态机护栏或显式验证步骤。

## 相关概念与实体

- [[agent-reliability-pass-k|Agent 可靠性与 pass^k]] — τ-bench 提出的核心可靠性度量指标及其数学直觉
- [[react-agent|ReAct Agent]] — τ-bench 中常见基线框架，也是多步误差复利的典型观察对象
- [[tool-use|Tool Use]] — τ-bench 重点考察的结构化 API 调用与参数组合能力
- [[benchmark-evaluation|基准评测]] — τ-bench 所属的模型与 Agent 系统能力评估体系
- [[exposure-bias-dagger|Exposure Bias 与 DAgger]] — 解释 Agent 在多轮交互分布偏移下为何频繁出错的底层理论视角

## 关联伴读笔记

- [[2026-08-04-tau-bench-pass-k-agent-reliability]]
- [[2026-07-20-react-agent-error-compounding]]
