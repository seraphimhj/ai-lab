# Grok Build 源码架构深度审查

> **日期**：2026-07-26  
> **源码**：https://github.com/xai-org/grok-build.git (Apache 2.0)  
> **审查范围**：全量 Rust 源码（~50+ crates），聚焦 [[agent-loop-taor|agent loop]]、工具协议、上下文管理、并发与子代理、权限安全、可扩展性与工程取舍

---

## 一、项目概况

[[grok-build|Grok Build]] (`grok`) 是 SpaceXAI 开源的终端 AI 编程 Agent，定期从内部 monorepo 同步。它以全屏 TUI 运行，覆盖代码库理解、文件编辑、Shell 执行、联网搜索与长任务管理，同时支持三种接入形态：交互式 TUI、headless 模式（脚本/CI）以及 ACP（Agent Client Protocol）编辑器嵌入。

通读全量 Rust 代码，最值得借鉴的架构选择有五点：单线程 per-session 的事件驱动 Actor 循环、多工具集并存的 namespace 抽象、带内容指纹校验的两阶段 compaction、基于文件路径锁的冲突感知并行工具执行，以及“规则 + 启发式/LLM 分类器 + 人工确认”分层权限配可降级 OS 沙箱。

**核心技术栈**：Rust, Tokio async runtime, Ratatui (TUI), ACP (Agent Client Protocol), [[mcp-model-context-protocol|MCP]] (Model Context Protocol), nono (kernel sandbox), Rhai (workflow scripting)

---

## 二、整体架构概览

### 2.1 仓库布局 (`README.md` L97-L106)

```text
crates/codegen/
├── xai-grok-pager-bin           # 二进制入口 (composition root)
├── xai-grok-pager               # TUI: 滚动、输入、弹窗、渲染
├── xai-grok-shell               # Agent 运行时 + leader/stdio/headless 入口
├── xai-grok-shell-base          # Shell 基础工具（grok_home, env 等）
├── xai-grok-agent               # Agent 构建器、定义解析、system prompt 组装
├── xai-grok-tools               # 工具实现 (terminal, file edit, search, ...)
├── xai-grok-tools-api           # 工具 API 类型
├── xai-grok-workspace           # 宿主机文件系统、VCS、执行、checkpoint
├── xai-grok-workspace-types     # Workspace 类型定义
├── xai-grok-workspace-client    # Workspace 客户端
├── xai-grok-sandbox             # OS 级沙箱 (nono: Landlock/Seatbelt)
├── xai-grok-config              # 配置加载/解析
├── xai-grok-mcp                 # MCP 集成
├── xai-grok-memory              # 跨会话记忆
├── xai-grok-subagent-resolution # 子代理解析
├── xai-grok-hooks               # 钩子系统
├── xai-grok-markdown            # Markdown 渲染
├── xai-grok-auth                # 认证
├── xai-grok-models              # 模型管理
├── xai-workflow                 # 工作流引擎 (Rhai 脚本)
├── xai-chat-state               # 对话状态管理
└── xai-agent-lifecycle          # Agent 生命周期
```

### 2.2 架构分层

```text
┌─────────────────────────────────────────────────────┐
│                    UI Layer (TUI/ACP)                │
│     xai-grok-pager, xai-ratatui-*                   │
├─────────────────────────────────────────────────────┤
│                  Agent Runtime (Shell)               │
│     xai-grok-shell (SessionActor, Leader, MvpAgent)  │
├─────────────────────────────────────────────────────┤
│              Agent Builder + Prompt Layer            │
│     xai-grok-agent (Agent, AgentBuilder, Prompt)     │
├─────────────────────────────────────────────────────┤
│              Tools + Workspace Layer                 │
│  xai-grok-tools, xai-grok-workspace, xai-grok-sandbox│
├─────────────────────────────────────────────────────┤
│     Protocol Layer (ACP/MCP/Leader IPC)              │
│  xai-grok-mcp, xai-acp-lib, leader/*               │
├─────────────────────────────────────────────────────┤
│     Infrastructure (auth, config, memory, hooks)    │
│  xai-grok-auth, xai-grok-config, xai-grok-memory    │
└─────────────────────────────────────────────────────┘
```

---

## 三、Agent Loop：事件驱动的会话调度器

### 3.1 核心循环架构

Agent 主循环位于 `run_session()`（`session/acp_session_impl/run_loop.rs:120-2241`），采用单线程 Tokio `LocalSet` + `tokio::select!` 事件驱动模型：

```rust
// run_loop.rs:259 — 核心事件循环
loop {
    tokio::select! {
        biased;
        // 1. 空闲 flush 计时器 (记忆持久化)
        // 2. Dream 检查计时器 (记忆整合)
        // 3. 模型切换 (LazinessDetector 重置)
        // 4. ChatStateActor 事件 (对话重置、图片预算)
        // 5. SessionEvent 接收 (通知、replay flush)
        // 6. Completion 接收 (turn 完成信号)
        // 7. Command 接收 (用户输入/控制命令)
    }
}
```

三个核心设计要点：
- **单线程 per-session**：每个 `SessionActor` 独占一个 `current_thread` Tokio runtime，省去跨线程同步开销（`session/acp_session_impl/spawn.rs:39-42`）。
- **biased select**：优先级严格固定，计时器 > 内部事件 > 外部命令。
- **状态变更天然串行**：从根本上消除了多线程 Agent 里常见的锁竞争。

### 3.2 SessionActor 状态模型

`SessionActor` 是会话运行时的状态中枢，聚合了以下组件：

| 组件 | 用途 |
|------|------|
| `agent: RefCell<Agent>` | 当前 Agent 定义 + 渲染后的 system prompt |
| `chat_state_handle` | 对话历史和 token 计数 |
| `tool_context: ToolContext` | 工具执行上下文 (`cwd`, 环境变量) |
| `mcp_state` | MCP 服务器连接状态 |
| `permission_manager` | 权限决策管理器 |
| `workflow_manager` | 工作流管理器 |
| `memory` | 跨会话记忆后端 |
| `models_manager` | 模型切换/选择 |

### 3.3 Turn 生命周期

```text
用户输入 → handle_prompt()
  ├── prompt_build.rs     # 构建 user message（模板、rules、AGENTS.md）
  ├── turn.rs             # 采样循环 (sampling loop)
  │    ├── 工具定义注入 → model API 调用
  │    ├── 响应解析 → tool_calls 提取
  │    ├── 并行/串行工具分发 (tool_dispatch.rs)
  │    ├── 工具结果注入 → 重新采样
  │    └── 无工具调用 → 文本响应 (turn 结束)
  ├── turn_end.rs         # Turn 完成清理
  │    ├── 计划清理 (Plan 中的 in_progress → completed)
  │    ├── goal 策略更新
  │    └── 遗留 interjection 刷新
  └── completion 信号发送 → run_loop 继续
```

`turn.rs` 中的单次 turn 支持三项关键能力：
- **多轮[[tool-use|工具调用]]**：模型可连续发出多批 `tool_calls`，每批结果回灌后继续推理。
- **Structured Output**：通过 `StructuredOutput` 伪工具强制 schema 约束输出（`turn.rs:7,10`），最多重试 3 次。
- **冲突感知并行执行**：同批内无文件冲突的工具并发跑，涉及同一文件路径的工具通过路径锁串行化（`tool_dispatch.rs:41-59`）。

### 3.4 Leader-Follower IPC 架构

`leader/mod.rs:1-33` 实现单机单 Leader 多 Client 架构：

```text
Leader Process (MvpAgent)
    │ IPC (Unix socket ~/.grok/leader.sock)
    ├── TUI Client (stdio)
    ├── IDE Extension (stdio)
    └── Headless CLI (websocket)
```

- Leader 持有共享 Agent 状态，所有 Client 通过 Unix socket 接入。
- 内置版本检测与自动升级：新版本客户端可直接驱逐旧版本 Leader。
- Zombie Leader 检测：30 秒不可达即判定僵死并驱逐。

---

## 四、工具协议设计

### 4.1 工具类型系统

核心类型定义在 `xai-grok-tools/src/types/`：

```rust
// definition.rs — 模型 API 的 Tool 定义
pub struct ToolDefinition {
    pub kind: ToolType,          // Function
    pub function: FunctionTool,  // { name, description, parameters }
}

// tool.rs — 工具分类枚举
pub enum ToolNamespace {
    GrokBuild, GrokBuildConcise, GrokBuildHashline,
    Codex, OpenCode, MCP,
}

pub enum ToolKind {  // 31 种工具分类
    Read, Edit, Delete, ListDir, Write, Move, Search,
    Lsp, Execute, Plan, WebSearch, WebFetch,
    BackgroundTaskAction, WaitTasksAction, KillTaskAction,
    List, Skill, MemorySearch, MemoryGet, Task,
    EnterPlan, ExitPlan, AskUser, ImageGen, VideoGen,
    ImageToVideo, ReferenceToVideo, DeployApp,
    SearchTool, UseTool, Monitor, GoalUpdate, Workflow, Other,
}
```

### 4.2 多工具集并存策略

Grok Build 同时维护多套工具集（namespace），兼容不同模型习惯和外部生态：

| 工具集 | 来源 | 说明 |
|--------|------|------|
| `GrokBuild` | 自研 | 原生工具实现 (`bash`, `read_file`, `search_replace`, `grep`, ...) |
| `GrokBuildConcise` | 自研 | 精简版工具描述，压缩 prompt token 占用 |
| `GrokBuildHashline` | 自研 | 基于 hash-line 的文件编辑方式 |
| `Codex` | `openai/codex` | 从 Codex CLI 移植 (`read_file`, `list_dir`, `apply_patch`, `grep`) |
| `OpenCode` | `sst/opencode` | 从 OpenCode 移植 (`read`, `write`, `edit`, `bash`, `grep`, `glob`, `skill`, `todo`) |
| `MCP` | MCP 协议 | 外部 MCP 服务器暴露的工具 |

统一接入机制：
- 所有工具经由 `ToolBridge` 注册管理（`xai-grok-agent/src/agent.rs:36`）。
- `AgentBuilder` 通过 `with_tools()` / `with_disallowed_tools()` 精确控制工具可见性（`builder.rs:321-327`）。
- 兼容层通过 `CompatConfig` 自动扫描 `.claude/`、`.cursor/` 目录发现外部规则与工具（`builder.rs:108-110`）。
- 移植自 Codex、OpenCode 的第三方实现均在 `THIRD_PARTY_NOTICES.md` 中声明。

### 4.3 工具提醒（Reminders）

工具执行后会自动收集并注入 `system-reminder` 到下一轮对话（`types/tool.rs:125-139`）：

```rust
pub trait Reminder {
    fn requires_expr(&self) -> Expr<ToolRequirement>;
    async fn collect_reminders(&self, resources: SharedResources, tool_output: &ToolOutput)
        -> Vec<String>;
}
```

- **Per-tool reminders**：例如 `read_file` 的空文件提示、offset 越界提示。
- **Cross-cutting reminders**：例如技能发现提醒（`SkillDiscoveryReminder`）。

### 4.4 Backend-hosted Tools

`web_search`、`x_search` 等工具支持作为**服务端原生工具**（`agent.rs:43-49` 的 `hosted_tools`）交给 agentic sampler 在服务端直接执行，由 `backend_search_enabled` 与 `supports_backend_search` 双开关控制。好处是降低本地往返延迟，同时避免大段原始搜索结果撑爆本地 context window。

---

## 五、上下文管理

### 5.1 Compaction 策略

`xai-grok-agent/src/compaction.rs` 定义了会话级的 `CompactionPolicy`：

```rust
pub struct CompactionPolicy {
    pub auto_compact_threshold_percent: u32,  // 默认 85%
    pub compact_model: Option<String>,        // 可选专用 compaction 模型
    pub memory_flush_enabled: bool,           // compaction 前是否刷新记忆
    pub wall_clock_budget_secs: u64,          // 超时保护 (默认 300s)
    pub two_pass_enabled: bool,               // 两阶段 compaction
}
```

### 5.2 两阶段 Compaction（Two-Pass）

`session/compaction.rs` 把压缩拆成两步，避免在上下文打满时卡住主交互：

1. **Pass 1 (Prefire)**：token 用量提前接近阈值时（`default_lead = 10%`），后台异步把历史前缀压成摘要 `NOTE₁`。
2. **Pass 2 (Tail)**：真正触发 compaction 时，将 `NOTE₁` 与最新尾部拼接，再生成最终摘要。

为防止用户在预压缩之后执行 edit / rewind / branch 导致缓存陈旧，`compaction.rs:48-65` 做了前缀指纹校验：

```rust
fn fingerprint_prefix(items: &[ConversationItem]) -> u64 {
    // 对 item 类型 + 文本内容做 hash
    // 如果 prefix 被编辑/rewind/branch，指纹变化，NOTE₁ 失效
}
```

### 5.3 ChatStateActor

对话状态由独立 Actor `ChatStateActor` 托管：
- 维护 `ConversationItem` 列表（`System`, `User`, `Assistant`, `ToolResult`, `Reasoning`）。
- 跟踪 `prompt_index` 与实时 token 计数。
- 对外广播 `ConversationReset`、`ImageBudget`、`PromptIndexChanged`、`TokensUpdated` 事件。
- 管理图片 token 预算与淘汰（eviction）。

### 5.4 跨会话记忆

`xai-grok-memory` 负责跨会话状态持久化：
- **Idle flush**：会话空闲时自动将对话摘要落盘。
- **Dream consolidation**：后台定时整合碎片记忆。
- **Session end hook**：会话结束时触发最终落盘。
- 暴露 `memory_search` / `memory_get` 供 Agent 按需回查历史知识。

---

## 六、并发与子代理

### 6.1 SubagentCoordinator

子代理协调器位于 `xai-grok-tools/src/implementations/grok_build/task/coordinator.rs`：

```rust
pub struct SubagentCoordinator<Runner: ChildRunner> {
    // 管理 pending/active/completed 子代理
    // 处理 spawn / await / cancel / inspect 操作
    // 支持 foreground budget 和 buffer_completions
}
```

运行时对接在 `agent/mvp_agent/subagent_coordinator.rs:148-184`：
- `ShellChildRunner` 实现 `ChildRunner` trait，在 shell 进程内直接拉起子代理。
- 每个子代理是一个独立的 `SessionActor`，上下文相互隔离。
- 持有非 `Send` 的 `LocalRef<MvpAgent>`，通过 `spawn_local` 调度在同一个 `LocalSet` 内。

### 6.2 子代理生成流程

```text
父会话 task 工具调用
  → ChannelBackend 发送 Spawn 事件
  → SubagentCoordinator 接收
  → ShellChildRunner::run()
    → try_build_subagent_spawn_context()  # 构建生成上下文
    → 继承父会话的:
        - MCP 连接池 (parent_mcp_pool)
        - Client hooks (client_hooks)
        - 工具定义 (parent_tool_definitions)
    → run_shell_child()  # 创建新 SessionActor
    → 返回 SubagentResult
```

### 6.3 文件冲突感知的并行工具执行

`tool_dispatch.rs:41-59` 通过 `lock_path_for_args()` 检测同批工具的目标路径：
- 写同一文件路径的调用共享 `Mutex`，强制串行；
- 涉及不同文件的调用完全并发；
- 只读目录操作（`target_directory` / `list_dir`）不加文件锁。

---

## 七、权限安全与沙箱

### 7.1 分层权限系统

`xai-grok-workspace/src/permission/` 将权限判定拆成六块：

| 层级 | 文件 | 功能 |
|------|------|------|
| 规则解析 | `rules.rs` | 解析 `--allow Bash(git *)` 等规则语法 |
| 策略编译 | `policy.rs` | `CompiledPolicy` 匹配引擎 |
| 自动模式 | `auto_mode.rs` | 启发式 + LLM 分类器自动决策 |
| 权限管理 | `manager.rs` | `PermissionManager` 集中决策 |
| Shell 访问 | `shell_access.rs` | 受保护编辑权限 |
| 执行风险 | `exec_risk.rs` | 命令风险评估 |

**规则语法示例**（`rules.rs`）：
```text
--allow '*'                       # 允许所有
--allow 'Bash(git *)'             # 允许 git 命令
--allow 'Bash(touch *)'           # 允许 touch 命令
--allow 'MCP(server:tool)'        # 允许 MCP 工具
--allow 'WebFetch(*.example.com)' # 允许特定域名
```

**Auto Mode 分类器**（`auto_mode.rs`）：先走低延迟的启发式快速路径匹配已知安全操作；拿不准时再发轻量 LLM 分类请求；最终由 `access_requires_user_interaction()` 决定是否弹窗请人工确认。

### 7.2 OS 级沙箱机制

`xai-grok-sandbox/src/lib.rs` 基于 `nono` crate 实现内核级隔离：

**Profile 类型**（`profiles.rs`）：`Off`（关闭）、`Workspace`（限制到工作区）、`Devbox`（bwrap 开发容器）、`Custom(name)`（自定义）。

**四层隔离手段**：
1. **进程级文件系统隔离**：通过 `nono` 调用 Linux Landlock / macOS Seatbelt；`apply()` 一旦生效不可逆（`lib.rs:162`），不支持时记录日志优雅降级。
2. **子进程网络过滤**：通过 seccomp 限制子进程网络访问（`child_net.rs`）。
3. **Linux bwrap 模式**：用 bubblewrap 重新拉起进程，`deny_write` 路径以只读挂载，`deny_read` 路径以不可读占位符覆盖。
4. **Hook write-deny**：直接拦截钩子写入，作为硬边界保护。

**网络策略**（`network_policy.rs`）：主进程网络保持开放（调用 LLM API 必需），子进程网络按需阻断，并支持 `WebsitePolicy { allow, deny }` 站点级策略。

### 7.3 YOLO 模式与 Always-Approve Pin

- **YOLO 模式**：自动放行所有权限请求。
- **Always-Approve Pin**：管理员可通过 `requirements.toml` 强制锁死并禁用 YOLO（`spawn.rs:9-32`）；一旦启用，CLI 传入的通配 `--allow` 规则会被直接丢弃，只保留 scoped 规则。

---

## 八、可扩展性与插件架构

### 8.1 ACP（Agent Client Protocol）

`xai-acp-lib` 实现标准化的 Agent-Client 通信协议，涵盖工具调用与结果回传、会话状态推送、权限审批交互，以及客户端能力协商（文件系统、终端、MCP 等）。

### 8.2 MCP（Model Context Protocol）

`xai-grok-mcp` 负责 MCP 服务器全生命周期（启动、健康检查、liveness watcher、自动重启）、工具发现与注册，以及会话级 `max_output_bytes` 输出截断。初始化支持 `McpInitStrategy::Progressive`（不阻塞首轮）与 `Blocking`（全部就绪再开跑）两种模式。

### 8.3 Workflow 引擎

`xai-workflow/src/engine.rs` 内嵌 Rhai 脚本引擎来编排长流程：
- **确定性可重放**：禁用 `timestamp()` 与 `sleep()`，保证中断恢复后结果一致。
- **Journal 日志**：记录每次 host call 的输入输出，支持断点续传。
- **并发与预算护栏**：`MAX_PARALLEL` 限制并发 agent 数，`max_ops`（默认 1 亿步）防止死循环，`PauseKind` 统一处理暂停与取消。

### 8.4 插件系统

`xai-grok-agent/src/plugins/` 配合 `xai-grok-plugin-marketplace` 提供完整插件链：扫描 `~/.grok/plugins/` 与 marketplace、支持从 Git 仓库安装、解析 manifest（工具/hooks/技能），并在 `trust.rs` 做信任校验。

### 8.5 Hook 系统

`xai-grok-hooks` 提供事件驱动扩展点，覆盖 `SessionStart`、`SessionEnd`、`PromptSubmitted`、`PreToolUse`、`PostToolUse` 等生命周期事件。由 `HookRegistry` 托管并通过 `dispatch_non_blocking` 异步分发，执行结果经 `XaiSessionUpdate` 上报。

### 8.6 外部会话兼容

`xai-grok-workspace/src/foreign_sessions/` 支持导入外部工具历史：可读取 `.claude/projects/` 下的 Claude 会话与 Codex CLI 的会话数据库，并做能力适配转换。

### 8.7 Skill 系统

`xai-grok-tools/src/implementations/skills/` 自动扫描 `.grok/skills/`、`.claude/skills/`、`.cursor/skills/` 下的 `SKILL.md`，管理 `announced` / `pending` 状态，并把可用技能注入 system prompt 的 `<available_skills>` 块。

---

## 九、工程取舍与设计决策

### 9.1 为什么选 Rust

零成本 trait 与 async 抽象；无 GC 停顿，适合常驻终端进程；编译期直接用 `!Send` 强制约束单线程 `LocalSet`（如 `ShellChildRunner`）；macOS/Linux 一等支持，Windows best-effort。

### 9.2 单线程 per-Session 的得与失

**收益**：彻底去掉锁竞争，用零开销 `RefCell` 替代 `Mutex`/`RwLock`，调用栈干净、易调试。  
**代价**：单会话重 I/O 并发受限，所有工具实现必须严格 async（禁止阻塞 event loop），子代理也需要独立运行时承载。

### 9.3 多工具集并存的权衡

**收益**：无缝兼容 [[claude-code|Claude Code]]、Codex CLI、OpenCode 生态（`.claude/`、`.cursor/`）；能按场景切换工具描述（`concise` 省 token，`hashline` 稳大文件编辑）；避免被单一工具协议绑定。  
**代价**：维护面成倍扩大；参数语义映射繁琐（例如 `file_path` vs `target_file`）；模型也需要适配不同工具集的细微差异。

### 9.4 只读的根 `Cargo.toml`

根 `Cargo.toml` 由内部 monorepo 工具自动生成并标记只读（`README.md:109-112`），直接体现了外部开源仓库与内部大仓同步的工程约束。

### 9.5 可降级沙箱策略

沙箱采取务实的分层降级（`lib.rs:222-231`）：平台不支持 `nono` 或缺少 `bwrap` 时记录日志并继续运行，仅在降级会击穿硬安全边界（如 hook write-deny）时 fail-closed。

### 9.6 模块化 Prompt 渲染

`xai-grok-agent/src/prompt/context.rs` 把 system prompt 拆成可独立开关的槽位，由 `AgentDefinition` / `AgentBuilder` 按需组装：
- `<user_info>`：OS、Shell、工作目录、日期
- `<rules>`：项目规则与用户规则
- `<git_status>`：Git 状态
- `<project_context>`：项目文件树
- `<available_skills>`：发现的技能
- `<available_tools>`：工具列表
- `<system-reminder>`：动态注入的提醒

### 9.7 第三方代码归属声明

`crates/codegen/xai-grok-tools/THIRD_PARTY_NOTICES.md` 明确记录了自 `openai/codex` 与 `sst/opencode` 移植的工具实现，合规履行 Apache 2.0 §4(b) 的变更声明要求。

---

## 十、可复用的 Coding Agent 设计原则

### 原则 1：事件驱动的单线程 Actor 模型
> **源码参考**：`run_loop.rs:120-259`, `spawn.rs:39-42`

Agent 会话的状态演进天然是顺序的（一轮结束再进下一轮）。为每个会话分配独立单线程 runtime，用 biased `tokio::select!` 固定优先级（计时器 > 内部事件 > 外部命令），比多线程加锁简单且可靠得多。

### 原则 2：多工具集 Namespace 隔离
> **源码参考**：`types/tool.rs:33-46`, `builder.rs:321-327`

一套工具描述很难同时满足交互式、headless 和 IDE 嵌入场景。按来源/形态拆 `ToolNamespace`，配合 per-agent 白/黑名单，并单独提供精简描述版本压缩 token，是最实用的解法。

### 原则 3：带指纹校验的两阶段 Compaction
> **源码参考**：`compaction.rs:31-33, 38-65`

提前 10%（prefire lead）后台异步压前缀，真正触发时只补压尾部，能把用户感知的压缩卡顿降到最低。关键要配两道护栏：前缀内容 hash 指纹（rewind/branch 时自动作废缓存）和 `wall_clock_budget_secs` 超时保护（防止 reasoning 模型压缩跑飞）。

### 原则 4：从快到慢的三层短路权限
> **源码参考**：`permission/auto_mode.rs`, `permission/rules.rs`, `permission/policy.rs`

按“glob 显式规则 → 启发式 + LLM 分类器 → 人工确认（支持会话/命令级总是批准）”逐级短路，把绝大多数安全操作挡在人工弹窗之前。

### 原则 5：基于目标路径的乐观并发工具调度
> **源码参考**：`tool_dispatch.rs:41-59`

从 `file_path` / `path` / `target_file` 提取目标路径：同文件串行、异文件并发、纯读目录不加锁。不用上重型事务，就能把一批 tool_calls 的并行度吃满。

### 原则 6：Leader-Follower 多端复用状态
> **源码参考**：`leader/mod.rs:1-33`

Leader 进程托管全部会话状态，TUI / IDE 插件 / Headless Client 各自只管渲染并通过 Unix socket 接入；配好版本检测与自动驱逐，升级时不会残留僵尸进程。

### 原则 7：Agent 定义数据化
> **源码参考**：`xai-grok-agent/src/config.rs` (`AgentDefinition`), `builder.rs`

把工具白/黑名单、system prompt、permission mode、skills 和模式预设（plan/auto 等）全部外置成配置（如 `agents/code-reviewer.md`），并与 prompt 渲染解耦，同时支持文件加载和代码构建。

### 原则 8：按场景选择 MCP 初始化策略
> **源码参考**：`sampler_turn.rs:112-127`

交互式终端优先 `Progressive`（先拿内置工具开聊，MCP 就绪后再热加入，压低首屏等待）；headless / CI 走 `Blocking`（确保工具齐备再执行），并配健康检查与自动重启。

### 原则 9：区分 fail-open 与 fail-closed 的一次性沙箱
> **源码参考**：`sandbox/lib.rs:222-231`, `sandbox/lib.rs:177-189`

进程启动时一次性施加不可逆 OS 沙箱，杜绝运行时动态开关漏洞；同时明确区分“尽力而为的隔离”（缺内核支持时记录日志降级）和“不可妥协的红线”（如 hook write-deny 强制 fail-closed）。

### 原则 10：子代理继承基础设施、隔离会话状态
> **源码参考**：`subagent_coordinator.rs:63-71`, `spawn.rs`

子代理继承父会话的 MCP 连接池、client hooks 和工具定义，省去重复建连并保证策略一致；但必须运行在独立 `SessionActor` 中，隔离对话历史和工具状态，避免脏上下文回灌父会话。

---

## 十一、关键源码路径索引

| 关注点 | 路径 |
|--------|------|
| Agent Loop | `crates/codegen/xai-grok-shell/src/session/acp_session_impl/run_loop.rs` |
| Turn 采样 | `crates/codegen/xai-grok-shell/src/session/acp_session_impl/turn.rs` |
| 工具定义 | `crates/codegen/xai-grok-tools/src/types/definition.rs` |
| 工具分类 | `crates/codegen/xai-grok-tools/src/types/tool.rs` |
| Agent 构建 | `crates/codegen/xai-grok-agent/src/builder.rs` |
| Prompt 上下文 | `crates/codegen/xai-grok-agent/src/prompt/context.rs` |
| Compaction | `crates/codegen/xai-grok-shell/src/session/compaction.rs` |
| 权限系统 | `crates/codegen/xai-grok-workspace/src/permission/mod.rs` |
| 沙箱 | `crates/codegen/xai-grok-sandbox/src/lib.rs` |
| 子代理协调 | `crates/codegen/xai-grok-shell/src/agent/mvp_agent/subagent_coordinator.rs` |
| Leader IPC | `crates/codegen/xai-grok-shell/src/leader/mod.rs` |
| Workflow 引擎 | `crates/codegen/xai-workflow/src/engine.rs` |
| MCP 集成 | `crates/codegen/xai-grok-shell/src/session/mcp_dispatcher.rs` |
| 工具实现 | `crates/codegen/xai-grok-tools/src/implementations/` |
| Session Actor | `crates/codegen/xai-grok-shell/src/session/acp_session.rs` |
