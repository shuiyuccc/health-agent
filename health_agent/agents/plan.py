"""
plan_agent.py — Plan-Solve 多步骤计划 Agent
============================================
实现"先规划，再执行"的复杂任务处理模式。

工作流程：
  1. Plan 阶段：让大模型将用户的复杂问题拆分为 3-6 个可执行步骤
  2. Solve 阶段：按顺序执行每个步骤，每步调用 ReActAgent
  3. 总结阶段：将所有步骤结果汇总，生成最终答案

适用场景：
  - 趋势分析（"最近三个月有没有变健康？"）
  - 多维度评估（"结合我的饮食和运动，分析体重上升的原因"）
  - 减肥计划制定等需要多步推理的复杂任务
"""

import json
import re
import threading

import health_agent.config as config
from health_agent.core.cancel import ensure_not_cancelled
from health_agent.core.context import ContextBuilder
from health_agent.core.client import DeepSeekClient
from health_agent.core.logger import SessionLogger
from health_agent.agents.react import ReActAgent
from health_agent.tools.definitions import json_dumps


# Plan Agent 专用的工具定义：generate_plan
# 大模型必须调用此工具来返回规划好的步骤列表
PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_plan",
        "description": "生成解决复杂健康问题的分步计划",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按顺序排列的执行步骤列表",
                }
            },
            "required": ["steps"],
        },
    },
}


class PlanSolveAgent:
    """Plan-Solve 模式智能体，处理需要多步骤推理的复杂健康分析任务。
    
    属性:
        llm (DeepSeekClient): 大模型客户端，用于规划和最终总结
        react_agent (ReActAgent): 每个步骤的具体执行者
    """

    def __init__(
        self,
        llm: DeepSeekClient,
        react_agent: ReActAgent,
        logger: SessionLogger | None = None,
        cancel_event: threading.Event | None = None,
    ):
        """初始化 Plan-Solve Agent。

        Args:
            llm: DeepSeek 大模型客户端实例
            react_agent: 已初始化的 ReActAgent，负责执行每个步骤
        """
        self.llm = llm
        self.react_agent = react_agent
        self.logger = logger
        self.cancel_event = cancel_event

    def plan(self, question: str, history_context: str = "") -> list[str]:
        """规划阶段：将用户问题拆解为多个可执行步骤。
        
        调用大模型（带 generate_plan 工具），让模型分析问题并
        生成 3-6 个按顺序排列的步骤。每个步骤都是可执行动作。

        计划原则：
          - 优先查询个人数据库中的健康数据
          - 不生成"请用户重新描述"等无意义步骤
          - 每个步骤必须具体可执行

        Args:
            question: 用户的原始问题
            history_context: 精选的会话历史文本（可选，用于制定更精准的计划）

        Returns:
            list[str]: 步骤列表，如 ["查询基础指标", "分析体重趋势", "给出建议"]
                      如果解析失败则返回空列表
        """
        ensure_not_cancelled(self.cancel_event)
        system_content = """
你是 HealthMemory Agent 的任务规划器。用户的个人健康数据已经存储在 MySQL 中。
请必须调用 generate_plan 工具，把复杂问题拆成3到6个可执行步骤。

计划原则：
- 不要让用户自己准备体检报告或基础资料，除非当前任务必须追问缺失信息。
- 禁止生成"请用户重新描述问题""确认咨询目标"这类步骤；用户问题本身就是目标。
- 优先规划查询个人数据库：基础指标、体检报告、指标明细、饮食、疾病史、用药、运动、生活习惯。
- 需要外部知识时，规划网络搜索。
- 每个步骤都要是可执行动作，例如"查询最近三个月基础指标记录"，不要写泛泛建议。
"""
        user_content = f"请为这个问题生成计划，并调用 generate_plan：{question}"
        if history_context:
            user_content = f"用户历史信息：\n{history_context}\n\n{user_content}"

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        # 调用大模型，让模型使用 generate_plan 工具返回步骤
        if self.logger:
            self.logger.log_model_input(messages)
        response = self.llm.chat_with_tools(
            messages,
            [PLAN_TOOL],
            tool_choice="auto",
        )
        tool_calls = response.choices[0].message.tool_calls or []

        # 优先从工具调用中获取步骤
        if tool_calls:
            args = json.loads(tool_calls[0].function.arguments or "{}")
            if self.logger:
                self.logger.log_model_output(
                    response.choices[0].message.content,
                    [
                        {
                            "id": tool_calls[0].id,
                            "name": tool_calls[0].function.name,
                            "arguments": args,
                        }
                    ],
                )
            return args.get("steps", [])

        # 兜底：尝试从模型文本回复中提取 JSON 格式的步骤列表
        content = response.choices[0].message.content or ""
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0)).get("steps", [])
            except Exception:
                pass
        return []

    def run(self, question: str) -> str:
        """Plan-Solve 完整执行入口。
        
        流程：
          1. 调用 plan() 生成步骤列表
          2. 逐一执行每个步骤（通过 ReActAgent.run_step()）
          3. 收集所有步骤结果
          4. 调用大模型汇总步骤结果，生成最终回答

        Args:
            question: 用户的原始问题

        Returns:
            str: 基于所有步骤结果的综合回答
        """
        ensure_not_cancelled(self.cancel_event)
        # ---- 阶段 1：规划 ----
        # 先从会话历史精选相关上下文（所有步骤共用，也传给 plan）
        history_context = ""
        memory = self.react_agent.memory_messages
        if memory:
            scoring_llm = self.llm if config.CONTEXT_SCORING_MODE == "llm" else None
            abstract_llm = self.llm if config.CONTEXT_ABSTRACT_MODE == "llm" else None
            builder = ContextBuilder(scoring_llm=scoring_llm, abstract_llm=abstract_llm)
            selected, abstract = builder.build(memory, question)
            lines: list[str] = []
            if abstract:
                lines.append(f"[历史对话要点] {abstract}")
            if selected:
                lines.append("[相关历史对话]")
                lines.extend(
                    f"{m['role']}: {m.get('content', '')}"
                    for m in selected
                )
            if lines:
                history_context = "\n".join(lines) + "\n"

        if self.logger:
            self.logger.line("PLAN_START", "开始生成计划")
        else:
            print("--- 正在生成 Plan ---")
        plan = self.plan(question, history_context)
        ensure_not_cancelled(self.cancel_event)
        if not plan:
            return "无法生成有效计划，请换一种方式描述问题。"

        # 打印步骤列表
        if self.logger:
            self.logger.log_plan(plan)
        else:
            for idx, step in enumerate(plan, 1):
                print(f"[Plan] {idx}. {step}")

        history = []  # 存储每个步骤的结果
        for idx, step in enumerate(plan, 1):
            ensure_not_cancelled(self.cancel_event)
            if self.logger:
                self.logger.log_step_start(idx, len(plan), step)
            else:
                print(f"\n--- 执行步骤 {idx}/{len(plan)}: {step} ---")
            # 每个步骤由 ReActAgent 独立执行，附带精选会话历史
            result = self.react_agent.run_step(
                question, plan, history, step, history_context=history_context
            )
            history.append({"step": step, "result": result})
            ensure_not_cancelled(self.cancel_event)
            if self.logger:
                self.logger.log_step_result(idx, result)
            else:
                print(f"[Step Result] {result}\n")

        # ---- 阶段 3：总结 ----
        # 将所有步骤结果汇总，让大模型生成连贯的最终答案
        ensure_not_cancelled(self.cancel_event)
        final = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": "你是健康管理总结助手。基于步骤结果输出最终答案，必须引用查到的个人数据。",
                },
                {
                    "role": "user",
                    "content": f"原始问题：{question}\n计划：{json_dumps(plan)}\n步骤结果：{json_dumps(history)}",
                },
            ]
        )
        return final
