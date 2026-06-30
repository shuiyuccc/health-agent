"""
react_agent.py — ReAct（推理-行动）智能体
=========================================
实现基于 ReAct 模式的单步任务 Agent。
核心理念：思考（Thought）→ 行动（调用工具）→ 观察（获取结果）→ 循环。

适用场景：
  - 用户记录健康数据（体重、血压、血糖、饮食等）
  - 简单查询（查指标、查用药等）
  - 需要结构化工具调用的单步任务

完整流程：
  1. 加载系统提示词
  2. 拼接上下文（最近 12 条历史对话记忆）
  3. 进入工具调用循环（最多 max_steps 轮）
  4. 模型选择工具 → 执行工具 → 返回结果 → 继续循环
  5. 模型调用 Finish 工具返回最终答案
"""

import json
import threading
from typing import Callable

import health_agent.config as config
from health_agent.core.cancel import ensure_not_cancelled
from health_agent.core.context import ContextBuilder, count_tokens
from health_agent.core.client import DeepSeekClient
from health_agent.core.logger import SessionLogger, compact_json, short_text
from health_agent.tools.definitions import TOOL_FUNCTIONS, TOOL_SCHEMAS, json_dumps, set_current_user


# ReAct Agent 的系统提示词，定义了 Agent 的行为规则和工具使用策略
SYSTEM_PROMPT = """
你是 HealthMemory Agent，一个个人健康管理智能体，能够通过工具获取我的所有个人信息以及健康数据，同时具备联网搜索能力。

===== 核心规则：必须使用 tool_calls，禁止 content =====
- ⚠️ 严禁在 content 字段输出任何文字，所有回复只能通过 tool_calls 数组传递。
- ⚠️ 每一轮第一步必须调用 Thought（记录推理过程），否则不算有效轮次。
- 严格遵循 Thought → Action → Observation 循环，直到 Finish：
  1. Thought — 记录当前推理
  2. Action — 调用业务工具（查询/解析/计算/搜索/终端命令）
  3. Observation — 观察工具返回结果
  4. 重复 1-3，直到信息充足，调用 Finish 返回最终答案
- 信息不足需要追问用户时，必须调用 AskFollowUp 工具，不能用 content 提问。

===== OCR 文件处理工作流（重要） =====
当用户上传了体检报告文件（PDF/图片）并提供文件路径时，必须严格按以下流程处理：

1. 【识别】调用 ocr_extract_text(file_path) 获取文件中的原始完整文字。
   - ⚠️ ocr_extract_text 只返回原始识别文字，不做任何解析或总结。

2. 【展示确认】用 AskFollowUp 将 OCR 识别出的完整文字展示给用户，要求用户确认。
   - 提问模板："我从你上传的报告中识别出以下文字，请核对是否准确：
     === 识别文字开始 ===
     {OCR原始文字}
     === 识别文字结束 ===
     请确认以上内容是否正确？是否需要我帮你解析并保存到数据库？请回复"保存"或指出需要修正的地方。"
   - ⚠️ 必须把原始文字完整展示，不要缩略。

3. 【等待用户指令】根据用户回复决定下一步：
   - 用户说"保存"/"可以"/"确认" → 调用 save_health_report + save_health_indicator_details 保存
   - 用户指出错误 → 按用户要求修正后再问是否保存
   - 用户要求只分析不保存 → 直接调用 Finish 返回分析结果
   - ⚠️ 绝不未经用户确认就自动保存 OCR 识别结果到数据库。

===== 批量合并规则 =====
- 同一轮里互相独立的工具必须合并输出，不要拆成多次往返。
- 典型正确示例：第一轮 [Thought, web_search] → 观察 → 第二轮 [Thought, Finish]

===== 避免重复计算 =====
- 查询工具返回结果中已含 bmi、blood_pressure_level、estimated_calories、is_abnormal 等字段，直接使用。

===== 安全边界 =====
- 只提供健康管理参考，不做正式诊断。严重症状建议就医。不建议自行调整处方药。

===== 终端命令 =====
- 可以通过 run_terminal 工具在本地执行终端命令，用于数据分析、运行脚本、调用第三方工具等扩展任务。
- 如果用户要求创建飞书文档、生成飞书文档链接或写入飞书文档，必须优先调用 create_feishu_doc，不要用 run_terminal 拼 curl/PowerShell 请求。
"""

class ReActAgent:
    """ReAct 模式智能体，负责执行单步健康任务。
    
    通过"思考-行动-观察"循环，让大模型自主选择工具
    来解析用户输入、查询数据库、计算结果，最后返回答案。

    属性:
        llm (DeepSeekClient): 大模型客户端
        input_provider (Callable): 追问时获取用户输入的函数，默认使用内置 input()
        max_steps (int): 单次任务最多执行多少轮工具调用，默认 8
        memory_messages (list[dict]): 对话历史记忆，用于保持上下文连贯
    """

    def __init__(
        self,
        llm: DeepSeekClient,
        user_id: int = 1,
        username: str = "用户",
        input_provider: Callable[[str], str] | None = None,
        max_steps: int = 30,
        logger: SessionLogger | None = None,
        cancel_event: threading.Event | None = None,
    ):
        """初始化 ReAct Agent。

        Args:
            llm: DeepSeek 大模型客户端实例
            user_id: 当前用户 ID（多用户支持）
            username: 当前用户名
            input_provider: 可选的追问回调函数，接收提示文字，返回用户回答。
                           当 Agent 调用 AskFollowUp 工具时触发。
                           默认使用 Python 内置 input() 函数。
            max_steps: 单次任务最大工具调用轮数，防止无限循环
        """
        self.llm = llm
        self.user_id = user_id
        self.username = username
        self.input_provider = input_provider or input
        self.max_steps = max_steps
        self.memory_messages: list[dict] = []  # 存储对话历史
        self.logger = logger
        self.cancel_event = cancel_event



    def run(self, user_input: str) -> str:
        """处理用户输入并返回最终答案（单步任务入口）。

        流程：
          1. 构建消息列表（系统提示词 + 摘要 + 精选历史 + 用户输入）
          2. 进入 _loop 工具调用循环
          3. 将本轮对话存入记忆

        Args:
            user_input: 用户输入的文字

        Returns:
            str: Agent 的最终回答
        """
        ensure_not_cancelled(self.cancel_event)
        # 构建消息列表：系统提示 → 历史要点 → 精选历史 → 用户输入
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 使用 ContextBuilder 从历史记忆中智能选取相关上下文
        if self.memory_messages:
            # 打分模式：tfidf（纯算法）或 llm（调用模型）
            scoring_llm = self.llm if config.CONTEXT_SCORING_MODE == "llm" else None
            # 摘要模式：snippet（拼接首句）或 llm（模型浓缩）
            abstract_llm = self.llm if config.CONTEXT_ABSTRACT_MODE == "llm" else None
            builder = ContextBuilder(scoring_llm=scoring_llm, abstract_llm=abstract_llm)
            selected, abstract = builder.build(self.memory_messages, user_input)

            # 落选的旧对话形成摘要，以 user 角色插入在精选对话之前
            if abstract:
                messages.append({"role": "user", "content": f"[历史对话要点] {abstract}"})

            messages.extend(selected)

        messages.append({"role": "user", "content": user_input})

        # 记录进入 _loop 之前的消息条数，供 _loop 内压缩时确定 Layer 0 边界
        pre_loop_count = len(messages)

        # 进入 ReAct 循环，等待模型调用 Finish 工具返回答案
        answer = self._loop(messages, pre_loop_count)

        # 将本轮对话存入记忆，下次对话时作为上下文
        self.memory_messages.append({"role": "user", "content": user_input})
        self.memory_messages.append({"role": "assistant", "content": answer})
        return answer

    def run_step(
        self,
        original_question: str,
        full_plan: list[str],
        history: list[dict],
        current_step: str,
        history_context: str = "",
    ) -> str:
        """执行计划中的单个步骤（由 PlanSolveAgent 调用）。
        
        与 run() 不同，此方法不维护对话记忆，而是接收完整的计划上下文。

        Args:
            original_question: 用户原始问题
            full_plan: 完整计划步骤列表
            history: 已完成的步骤及结果列表
            current_step: 当前要执行的步骤描述
            history_context: PlanSolveAgent 预先精选的会话历史文本（由 ContextBuilder 生成）

        Returns:
            str: 当前步骤的执行结果
        """
        ensure_not_cancelled(self.cancel_event)
        # 构建包含完整计划上下文的提示
        context_parts = []
        if history_context:
            context_parts.append(history_context)
        context_parts.append(f"""# 原始问题
{original_question}

# 完整计划
{json_dumps(full_plan)}

# 已完成步骤
{json_dumps(history)}

# 当前步骤
{current_step}

请只完成当前步骤。需要查个人数据时必须调用工具。完成当前步骤后调用 Finish。""")
        context = "\n\n".join(context_parts)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ]
        return self._loop(messages, len(messages))

    def _loop(self, messages: list[dict], pre_loop_count: int) -> str:
        """ReAct 核心循环：让模型选择工具 → 执行 → 返回结果 → 继续。
        
        这是一个内部方法，由 run() 和 run_step() 调用。
        循环最多执行 max_steps 轮，防止无限调用。
        
        支持的工具类型：
          - Thought: 记录推理过程（不执行实际操作）
          - AskFollowUp: 向用户追问缺失信息
          - Finish: 返回最终答案（退出循环）
          - 其他: 从 TOOL_FUNCTIONS 字典查找并执行对应的 Python 函数

        上下文压缩：
          每轮模型输出后检查 prompt_tokens，若超过 MAX_CONTEXT_TOKENS 的 80%，
          则保留 Layer 0（pre_loop_count 条）+ 最近 3 轮，中间轮次压为一条 user 消息。

        Args:
            messages: 当前对话消息列表（会在循环中不断追加）
            pre_loop_count: 进入 _loop 前的消息条数，即 Layer 0 的长度

        Returns:
            str: 最终答案。如果达到最大步数仍未调用 Finish，
                 则强制让模型基于已有信息生成最终回答。
        """
        for step in range(1, self.max_steps + 1):
            ensure_not_cancelled(self.cancel_event)
            # 让模型根据工具定义选择要调用的工具
            if self.logger:
                self.logger.log_model_input(messages)
            response = self.llm.chat_with_tools(
                messages, TOOL_SCHEMAS, tool_choice="auto"
            )
            msg = response.choices[0].message
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0

            tool_calls = msg.tool_calls or []
            tool_call_logs: list[dict] = []
            for tc in tool_calls:
                try:
                    logged_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    logged_args = tc.function.arguments
                tool_call_logs.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": logged_args,
                    }
                )

            if self.logger:
                self.logger.log_model_output(msg.content, tool_call_logs, prompt_tokens, config.MAX_CONTEXT_TOKENS)

            # 上下文窗口检查：prompt_tokens 超过上限 80% 时压缩
            if prompt_tokens > config.MAX_CONTEXT_TOKENS * 0.8:
                before = len(messages)
                messages = ContextBuilder.compress_loop_messages(messages, pre_loop_count, self.llm)
                if self.logger:
                    self.logger.log_compress(before, len(messages))
           
            # 如果模型没有选择任何工具但输出了 content，很可能是模型忽略了 system prompt
            # 不再重定向（重定向会陷入循环），直接把 content 作为最终答案
            if not tool_calls:
                content = msg.content or ""
                if not content:
                    # 连 content 也没有，追加一条提示让模型继续
                    messages.append({"role": "assistant", "content": ""})
                    messages.append(
                        {"role": "user", "content": "请使用工具调用继续。先 Thought 推理，最终用 Finish 返回答案。"}
                    )
                    continue
                if self.logger:
                    self.logger.log_model_fallback(content)
                else:
                    print(f"[FALLBACK] 模型未使用 Finish，已直接将 content 内容作为最终答案")
                return content

            # 构建助手消息（包含工具调用信息）
            assistant_message = {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [],
            }
            for tc in tool_calls:
                assistant_message["tool_calls"].append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )
            messages.append(assistant_message)

            def tool_priority(tool_call):
                tool_name = tool_call.function.name
                if tool_name == "Thought":
                    return 0
                if tool_name == "Finish":
                    return 3
                if tool_name == "AskFollowUp":
                    return 2
                return 1

            # 设置当前用户上下文（多用户支持）
            set_current_user(self.user_id, self.username)

            # 逐一执行模型请求的每个工具调用。同一轮里先 Thought，再业务工具，再追问，最后 Finish。
            for tc in sorted(tool_calls, key=tool_priority):
                ensure_not_cancelled(self.cancel_event)
                name = tc.function.name
                # 安全解析工具参数（JSON 格式）
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                # ---- 处理三种特殊的内置工具 ----
                if name == "Thought":
                    # Thought: 仅记录推理过程，不执行操作
                    result = {
                        "content": "推理已记录",
                        "reasoning": args.get("reasoning", ""),
                    }
                    if self.logger:
                        self.logger.log_thought(args.get("reasoning", ""))
                    else:
                        print(f"[THOUGHT] {short_text(args.get('reasoning', ''), 100)}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json_dumps(result),
                        }
                    )
                    continue
                elif name == "AskFollowUp":
                    # AskFollowUp: 向用户追问，获取补充信息
                    question = args.get("question", "请补充更多信息：")
                    if not self.logger:
                        print(f"[ASK] {short_text(question, 100)}")
                    user_answer = self.input_provider(
                        f"[追问] {question}\n> "
                    )
                    ensure_not_cancelled(self.cancel_event)
                    result = {"question": question, "answer": user_answer}
                    if self.logger:
                        self.logger.log_follow_up(question, user_answer)
                elif name == "Finish":
                    # Finish: 结束循环，返回最终答案
                    answer = args.get("answer", "")
                    if self.logger:
                        self.logger.log_finish(answer)
                    return answer
                else:
                    if self.logger:
                        self.logger.log_tool_call(name, args)
                    else:
                        print(f"[TOOL_CALL] {name} args={compact_json(args, 160)}")
                    # ---- 执行业务工具函数 ----
                    func = TOOL_FUNCTIONS.get(name)
                    if not func:
                        result = {"error": f"未定义工具: {name}"}
                    else:
                        try:
                            # 先尝试用关键字参数调用
                            result = func(**args)
                        except TypeError:
                            # 如果失败，用位置参数（兜底）
                            result = func(args)
                        except Exception as exc:
                            result = {"error": str(exc)}
                    ensure_not_cancelled(self.cancel_event)

                if self.logger:
                    self.logger.log_tool_result(name, result)
                else:
                    print(f"[TOOL_RESULT] {name} result={short_text(result, 24)}")

                # 将工具执行结果作为 tool 消息追加
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json_dumps(result),
                    }
                )

        # 达到最大步数限制，强制让模型总结已有信息
        summary = self.llm.chat(
            messages
            + [
                {
                    "role": "user",
                    "content": "工具循环已达到上限。请基于已有信息给出简洁答案，并说明可能不完整。",
                }
            ]
        )
        return summary
