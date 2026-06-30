# HealthMemory Agent

<div align="center">

**你的私人健康记忆智能体**

*自由记录 · 自动解析 · 趋势分析 · 个性化建议*

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Agent](https://img.shields.io/badge/Agent-ReAct_%7C_PlanSolve-green)
![LLM](https://img.shields.io/badge/LLM-DeepSeek_V4-orange)
![DB](https://img.shields.io/badge/DB-MySQL-4479A1)
![Interface](https://img.shields.io/badge/Interface-CLI_%7C_Web_%7C_%E9%A3%9E%E4%B9%A6-purple)

</div>

---

## 目录

- [产品定位](#产品定位)
- [设计理念](#设计理念)
- [系统架构](#系统架构)
- [核心特性](#核心特性)
- [快速开始](#快速开始)
- [使用指南](#使用指南)
- [项目结构](#项目结构)
- [Agent 设计详解](#agent-设计详解)
- [工具系统](#工具系统)
- [数据库设计](#数据库设计)
- [配置说明](#配置说明)
- [多端接入](#多端接入)
- [日志系统](#日志系统)
- [路线图](#路线图)

---

## 产品定位

**HealthMemory Agent** 是一款终端优先、多端可用的个人健康管理智能体。核心理念是：**你只管说，我来记，你要问我帮分析**。

用户以自然语言输入体重、血压、血糖、饮食、疾病史、用药、运动、生活习惯，甚至可以粘贴文字版体检报告或上传 PDF/图片。系统自动将非结构化输入解析为结构化健康数据，写入 MySQL。当用户提问时，Agent 优先查询个人健康数据库，结合网络搜索和大模型分析，给出基于个人数据的个性化建议。

> **重要声明**：本项目提供健康管理参考，不做正式医疗诊断，不替代医生。

---

## 设计理念

### 产品层：四类健康记忆

与传统 CRUD 健康 App 不同，我们不要求用户填表单。产品层面将健康数据抽象为**四类健康记忆**，对应人类对自身健康的自然记忆方式：

| 健康记忆 | 对应数据表 | 用户自然语言示例 |
|---|---|---|
| **基础指标记忆** | `basic_indicator_records` | "我今天早上体重95.2kg，血压138/88" |
| **体检报告记忆** | `health_reports` + `health_indicator_details` | 粘贴完整体检报告文字，支持 PDF/图片 OCR |
| **饮食行为记忆** | `meal_records` | "晚上吃了一拳头米饭、一大块红烧肉和一杯奶茶" |
| **健康画像记忆** | `health_events` + `medication_records` + `exercise_records` + `lifestyle_habits` | "我以前有胃炎""每天吃二甲双胍""每周跑步三次" |

四类记忆共同构成用户的完整健康画像，支撑跨维度分析（如"结合我的饮食和运动习惯，为什么体重一直在涨"）。

### 工程层：双 Agent 协作模式

| 模式 | 适用场景 | 核心流程 |
|---|---|---|
| **ReActAgent** | 日常记录、简单查询 | Think → Act → Observe → Finish |
| **PlanSolveAgent** | 趋势分析、多维评估、减肥计划 | Plan（生成步骤）→ Solve（ReAct 逐步执行）→ Summarize |

Router 自动判断问题复杂度并分发到对应 Agent，用户无需感知切换。

---

## 系统架构

```text
┌─────────────────────────────────────────────────────────────┐
│                        用户入口                              │
│         终端 CLI           Web 界面         飞书机器人        │
└──────────────┬────────────────┬────────────────┬────────────┘
               │                │                │
               ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│                       Router 路由层                          │
│              简单任务 → ReActAgent                            │
│              复杂任务 → PlanSolveAgent                        │
└──────────────┬────────────────┬─────────────────────────────┘
               │                │
               ▼                ▼
┌──────────────────────────┐  ┌──────────────────────────────┐
│      ReActAgent          │  │      PlanSolveAgent          │
│  Thought → Action → Obs  │  │  1. Plan → 生成步骤列表       │
│  最多 30 轮工具调用       │  │  2. 每个步骤 → ReActAgent     │
│  包含上下文压缩机制       │  │  3. Summarize → 汇总输出     │
└──────────┬───────────────┘  └──────────────┬───────────────┘
           │                                 │
           ▼                                 │
┌─────────────────────────────────────────────┐
│              工具系统 (30+ Tools)             │
│  解析工具 │ 计算工具 │ 数据库CRUD │ 网络搜索  │
│  OCR识别 │ 飞书文档 │ 终端命令   │ 追问用户  │
└──────────────────────┬──────────────────────┘
                       │
           ┌───────────┴───────────┐
           ▼                       ▼
    ┌─────────────┐        ┌──────────────┐
    │   MySQL DB   │        │  Tavily API   │
    │ 10+ 张业务表  │        │  健康知识搜索  │
    └─────────────┘        └──────────────┘

外部服务：DeepSeek API（LLM）│ 飞书开放平台 │ PyMuPDF + EasyOCR
```

---

## 核心特性

- **自然语言输入**：无需填表，说话就能记录健康数据。LLM 驱动的解析器自动提取结构化指标
- **双 Agent 智能路由**：Router 自动判断问题复杂度，简单记录走 ReAct，复杂分析走 PlanSolve
- **30+ 内置工具**：覆盖数据解析、健康计算、数据库读写、网络搜索、OCR、飞书文档创建
- **上下文智能管理**：基于 TF-IDF 或 LLM 打分的"新近性 + 相关性"双维度上下文选取，在 12K token 窗口内高效利用历史对话
- **运行时上下文压缩**：Agent 循环内自动压缩中间操作历史，避免 token 超限
- **多用户支持**：通过 `ContextVar` 实现工具层的用户隔离，Web 端支持注册/登录
- **安全性**：数据合理性校验（指标范围校验）、登录频率限制、密码 Argon2 哈希
- **多端接入**：同一套 Agent 内核驱动终端 CLI、Web UI、飞书机器人三种交互方式
- **结构化日志**：每次会话自动生成带编号、带标签的日志文件，支持终端短预览 + 文件完整存储
- **计划可中断**：支持 Web / 飞书端中途取消正在执行的 Agent 任务

---

## 快速开始

### 环境要求

- Python 3.11+
- MySQL 8.0+（本地或远程）
- DeepSeek API Key
- Tavily API Key（可选，用于网络搜索）

### 1. 克隆并安装依赖

```powershell
cd C:\Users\Jay\Documents\trae\myAgent\health
pip install -r requirements.txt
```

### 2. 配置

编辑 `health_agent/config.py`，填入你的 API Key 和数据库连接信息：

```python
# DeepSeek API（必填）
DEEPSEEK_API_KEY = "sk-your-key"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-v4-flash"

# MySQL 数据库（必填）
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "your-password"
MYSQL_DATABASE = "health_memory"

# Tavily 网络搜索（可选）
TAVILY_API_KEY = "tvly-your-key"
```

### 3. 初始化数据库与 Mock 数据

```powershell
python scripts/seed_mock_data.py
```

这会创建 `health_memory` 数据库、建表，并生成一个名为"张伟"的虚拟用户的健康数据（每张表至少 10 条数据），方便你立即体验。

### 4. 启动

**终端模式**（最直接）：

```powershell
python -m health_agent.main
```

**Web 模式**：

```powershell
python -m health_agent.web.app
# 浏览器打开 http://localhost:8000
```

**飞书机器人模式**：

```powershell
python -m health_agent.bots.feishu
```

---

## 使用指南

### 终端交互示例

**日常记录**（自动走 ReActAgent）：

```text
你: 我今天早上体重95.2kg，血压138/88
你: 晚上吃了一拳头米饭、一大块红烧肉和一杯奶茶
你: 我以前有胃炎
```

**趋势分析**（自动走 PlanSolveAgent，生成多步计划）：

```text
你: 帮我分析最近三个月有没有变健康
你: 帮我看看最近两周饮食有没有问题
你: 我想尝试16:8减肥，适合我吗？
你: 我尿酸为什么一直高？
```

**上传体检报告**：

```text
你: 我上传了体检报告：C:\Users\Jay\Desktop\report.pdf
# Agent 自动调用 OCR → 展示识别结果 → 等你确认 → 保存入库
```

**查询历史指标**：

```text
你: 我这半年的尿酸变化趋势怎么样？
你: 查一下我在吃的药
你: 对比一下今年和去年的体检报告
```

**创建飞书文档**：

```text
你: 帮我把最近的健康总结写成飞书文档
# Agent 调用 create_feishu_doc 创建飞书 Docx 并写入内容
```

### Web 界面

Web 端提供完整的聊天界面，支持：

- 用户注册 / 登录（Argon2 密码哈希）
- 文件上传（PDF / 图片，自动 OCR）
- 实时流式展示 Agent 思考过程
- 中途取消执行
- 多会话管理

---

## 项目结构

```text
health/
├── health_agent/          # 主包
│   ├── __init__.py
│   ├── config.py          # 全局配置
│   ├── main.py            # 终端主入口
│   │
│   ├── agents/            # Agent 层
│   │   ├── router.py      # 任务路由器
│   │   ├── react.py       # ReAct Agent（单步任务）
│   │   └── plan.py        # PlanSolve Agent（多步任务）
│   │
│   ├── tools/             # 工具层
│   │   ├── definitions.py # 30+ 工具函数 + Schema 注册
│   │   ├── ocr.py         # OCR 引擎（PyMuPDF + EasyOCR）
│   │   └── feishu.py      # 飞书文档创建工具
│   │
│   ├── core/              # 基础设施层
│   │   ├── client.py      # DeepSeek API 客户端
│   │   ├── database.py    # MySQL 连接与 CRUD
│   │   ├── context.py     # 智能上下文选取与压缩
│   │   ├── logger.py      # 会话日志系统
│   │   └── cancel.py      # 任务取消机制
│   │
│   ├── web/               # Web 应用
│   │   ├── app.py         # FastAPI Web 服务
│   │   └── auth.py        # 用户认证
│   │
│   └── bots/              # 机器人集成
│       └── feishu.py      # 飞书 WebSocket 机器人
│
├── scripts/               # 工具脚本
│   └── seed_mock_data.py  # Mock 数据生成
│
├── static/                # Web 前端资源
│   ├── index.html
│   ├── app.js
│   └── styles.css
│
├── schema.sql             # 数据库 DDL 建表脚本
├── requirements.txt       # Python 依赖
├── logs/                  # 会话日志
├── README.md
└── DESIGN.md
```

---

## Agent 设计详解

### ReActAgent：思考-行动-观察循环

ReActAgent 是本项目的核心执行单元。它遵循 **Thought → Action → Observation** 循环：

```text
系统提示词（规则 + 工具列表）
    ↓
用户输入
    ↓
┌─────────────────────────────┐
│  Thought：分析当前需要做什么   │
│  Action：调用1-N个工具        │
│  Observation：观察工具结果     │
│  ...最多 30 轮...             │
│  Finish：返回最终答案          │
└─────────────────────────────┘
```

关键设计决策：

- **强制 Tool Calling**：系统提示词禁止模型直接输出 content 文本，所有回复必须通过 tool_calls 传递，确保行为可控
- **批量工具调用**：同一轮内互相独立的工具合并输出，减少往返延迟
- **内置追问机制**：信息不足时调用 `AskFollowUp` 工具而非直接在 content 字段提问
- **运行时压缩**：循环中间轮次自动调用 LLM 压缩为 [操作历史] 摘要，避免 12K token 窗口溢出
- **OCR 安全流程**：OCR 识别结果必须先展示给用户确认，绝不自动入库

### PlanSolveAgent：先规划后执行

面对"最近三个月有没有变健康"这类需要多维度查询和分析的问题，直接让 ReActAgent 处理容易遗漏或偏离。PlanSolveAgent 引入**两阶段策略**：

```text
阶段1: Plan（规划）
    用户问题 → LLM 生成 3-6 个有序步骤

    示例:
    问题: "帮我分析最近三个月有没有变健康"
    → Step 1: 查询最近三个月基础指标记录
    → Step 2: 分析体重、BMI、血压、血糖变化趋势
    → Step 3: 查询同期的饮食记录
    → Step 4: 查询运动记录
    → Step 5: 综合评估并给出改善建议

    每个步骤生成时已注入历史上下文，避免重复查询

阶段2: Solve（执行）
    for 每个步骤:
        ReActAgent.run_step() → 步骤结果

阶段3: Summarize（汇总）
    所有步骤结果 → LLM → 综合回答
```

### Router：智能任务分发

Router 根据用户输入的关键词判断任务类型：

| 关键词 | 分发目标 |
|---|---|
| 分析、趋势、三个月、最近、为什么、适不适合 | PlanSolveAgent |
| 体重、血压、血糖、吃了、运动、用药 | ReActAgent |
| 无法判断 → 文本 > 20 字且含健康词 | PlanSolveAgent |
| 无法判断 → 其他情况 | ReActAgent（默认） |

---

## 工具系统

Agent 的所有能力通过 30+ 个工具函数暴露，分为六大类：

### 1. 解析工具（LLM 驱动）

| 工具 | 功能 |
|---|---|
| `parse_user_health_input` | 从自然语言中提取体重、血压、血糖等指标 |
| `parse_meal_description` | 解析饮食描述，输出食物明细、热量估算、风险标签 |
| `parse_text_health_report` | 解析文字版体检报告，逐项提取指标数值 |

### 2. 健康计算工具

| 工具 | 功能 |
|---|---|
| `calculate_bmi` | BMI 计算（kg/m²） |
| `classify_blood_pressure` | 血压分级（正常/正常高值/偏高/明显偏高） |
| `classify_blood_glucose` | 血糖分级（空腹/餐后） |
| `judge_indicator_abnormal` | 基于参考范围判断指标是否异常 |
| `estimate_exercise_calories` | 运动热量消耗估算（MET 模型） |
| `estimate_meal_nutrition` | 饮食总热量和风险标签估算 |
| `calculate_trend` | 指标变化趋势计算（上升/下降/稳定） |
| `summarize_records` | 记录风险标签统计 |
| `compare_reports` | 两份体检报告指标对比 |

### 3. 数据库写入工具

| 工具 | 写入目标 |
|---|---|
| `save_basic_indicator` | `basic_indicator_records` |
| `save_meal_record` | `meal_records` |
| `save_health_report` | `health_reports` |
| `save_health_indicator_details` | `health_indicator_details` |
| `save_health_event` | `health_events` |
| `save_medication_record` | `medication_records` |
| `save_exercise_record` | `exercise_records` |
| `update_lifestyle_habit` | `lifestyle_habits` |

### 4. 数据库查询工具

| 工具 | 查询目标 |
|---|---|
| `query_basic_indicators` | 基础指标历史 |
| `query_health_reports` | 体检报告 |
| `query_indicator_history` | 单个或多个指标历史趋势（支持批量查询） |
| `query_meal_records` | 饮食记录 |
| `query_health_events` | 健康事件（病史） |
| `query_medication_records` | 用药记录 |
| `query_exercise_records` | 运动记录 |
| `query_lifestyle_habit` | 生活习惯 |

### 5. 外部集成工具

| 工具 | 功能 |
|---|---|
| `web_search` | Tavily 网络健康知识搜索 |
| `create_feishu_doc` | 创建飞书 Docx 文档 |
| `ocr_extract_text` | PDF/图片 OCR 文字提取 |
| `run_terminal` | 本地终端命令执行（扩展能力） |

### 设计原则

- **计算结果随查询返回**：查询工具返回数据时已内置 `bmi`、`blood_pressure_level`、`is_abnormal` 等计算结果，避免 Agent 重复调用计算工具
- **多指标合并查询**：`query_indicator_history` 支持一次查询多个指标，减少工具调用次数
- **写入前校验**：所有数值指标在写入前进行合理性范围校验，防止错误数据入库
- **工具 Schema 集中注册**：所有工具在 `TOOL_SCHEMAS` 列表统一维护，Agent 自动获取最新工具列表

---

## 数据库设计

底层 10 张 MySQL 表支撑四类健康记忆。核心表关系如下：

```text
users ──────────────────────────────────────────────
  │ user_id                                          │
  │                                                  │
  ├── basic_indicator_records    基础指标记忆          │
  ├── health_reports             体检报告记忆          │
  │     └── health_indicator_details                  │
  ├── meal_records               饮食行为记忆          │
  ├── health_events              健康画像记忆          │
  ├── medication_records                               │
  ├── exercise_records                                 │
  ├── lifestyle_habits                                 │
  ├── chat_sessions              Web 会话              │
  └── chat_messages              Web 消息              │

认证与绑定：
  ├── web_auth_sessions          Web 登录会话
  ├── feishu_account_sessions    飞书登录会话
  └── feishu_account_bindings    飞书-用户绑定
```

完整 Schema 见 [`schema.sql`](schema.sql)。

每张表的数据写入时，系统自动计算派生字段：
- `basic_indicator_records.bmi` ← `height` + `weight`
- `basic_indicator_records.blood_pressure_level` ← `systolic_bp` + `diastolic_bp`
- `basic_indicator_records.blood_glucose_level` ← `fasting_glucose` + 类型
- `health_indicator_details.is_abnormal` ← `indicator_value` vs `reference_range`

---

## 配置说明

所有配置集中在 `config.py`：

```python
# ── DeepSeek 大模型 API ──
DEEPSEEK_API_KEY = "sk-xxx"          # API 密钥
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-v4-flash" # 或 deepseek-v4-pro

# ── 解析器（三个解析工具共用的轻量模型）──
PARSER_API_KEY = "sk-xxx"            # 可复用 DEEPSEEK_API_KEY
PARSER_BASE_URL = "https://api.deepseek.com/v1"
PARSER_MODEL = "deepseek-v4-flash"

# ── MySQL 数据库 ──
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "your-password"
MYSQL_DATABASE = "health_memory"

# ── 上下文管理 ──
MAX_CONTEXT_TOKENS = 12000                         # 上下文窗口上限
CONTEXT_SCORING_MODE = "tfidf"                     # tfidf（纯算法）/ llm（模型打分）
CONTEXT_ABSTRACT_MODE = "llm"                      # snippet（拼接首句）/ llm（模型浓缩）

# ── 飞书（通过环境变量配置更安全）──
FEISHU_APP_ID = "cli-xxx"           # 也可设环境变量 FEISHU_APP_ID
FEISHU_APP_SECRET = "xxx"           # 也可设环境变量 FEISHU_APP_SECRET
```

**多用户配置**：通过环境变量指定当前用户：

```powershell
$env:HEALTH_USER_ID = "2"
$env:HEALTH_USERNAME = "张三"
python main.py
```

---

## 多端接入

同一套 Agent 内核驱动三种交互方式，共用所有工具和上下文逻辑：

| 接入方式 | 入口文件 | 特点 |
|---|---|---|
| **终端 CLI** | `main.py` | 开箱即用，最完整的功能体验 |
| **Web 界面** | `web_app.py` | FastAPI + 静态前端，支持注册登录、文件上传、实时日志流 |
| **飞书机器人** | `feishu_ws_bot.py` | WebSocket 长连接，无需公网 IP 或域名 |

飞书机器人的追问机制通过消息卡片实现：Agent 调用 `AskFollowUp` 时，用户在飞书客户端直接回复，对话无缝衔接。

---

## 日志系统

每次运行自动在 `logs/` 目录生成带时间戳的会话日志：

```text
logs/session_20260630_162943.log
```

日志格式：`序号 [标签] 内容`，终端短预览 + 文件完整展开。

```text
0001 [SESSION_START] log_file=logs/session_20260630_162943.log
0002 [USER] 我今天早上体重95.2kg，血压138/88
0003 [ROUTER] ReActAgent | 简单记录/查询/轻问答任务
0004 [MODEL_INPUT] system:你是 HealthMemory Agent... | user:我今天早上体重...
0005 [MODEL_OUTPUT] content=好的，我先解析... | tool_calls=['parse_user_health_input']
0006 [TOOL_CALL] parse_user_health_input args={"input":"我今天早上体重95.2kg..."}
0007 [TOOL_RESULT] parse_user_health_input result={"raw_text":"我今...
0008 [TOOL_CALL] save_basic_indicator args={"weight":95.2,"systolic":138...}
0009 [TOOL_RESULT] save_basic_indicator result={"success":true...
0010 [FINISH] 已记录你的体重和血压...
```

日志标签完整列表：`SESSION_START`, `USER`, `AGENT`, `ROUTER`, `PLAN`, `PLAN_START`, `STEP_START`, `STEP_RESULT`, `MODEL_INPUT`, `MODEL_OUTPUT`, `MODEL_FALLBACK`, `TOOL_CALL`, `TOOL_RESULT`, `THOUGHT`, `ASK`, `FOLLOW_UP_ANSWER`, `FINISH`, `COMPRESS`, `SESSION_END`

---

## 路线图

- [x] ReActAgent 单步任务
- [x] PlanSolveAgent 多步计划
- [x] Router 智能分发
- [x] LLM 驱动的解析器（健康输入 / 饮食 / 体检报告）
- [x] OCR 集成（PyMuPDF + EasyOCR）
- [x] 上下文智能选取（TF-IDF + LLM 双模）
- [x] 运行时上下文压缩
- [x] Web 界面（FastAPI + 注册登录）
- [x] 飞书机器人
- [x] 飞书文档创建
- [x] 多用户支持
- [x] 健康数据合理性校验


---

<div align="center">

<sub>Built with Python · DeepSeek · MySQL · Tavily</sub>

</div>
