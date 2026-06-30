"""
llm_client.py — 大语言模型客户端
===============================
封装对 DeepSeek 大模型的调用，基于 OpenAI 兼容接口。
提供两种调用方式：
  1. 普通文本对话（chat）
  2. 带工具调用的对话（chat_with_tools）
"""

from openai import OpenAI

import health_agent.config as config


class DeepSeekClient:
    """DeepSeek 大模型客户端。
    
    通过 OpenAI 兼容 API 调用 DeepSeek 模型，
    支持普通对话和 Function Calling（工具调用）两种模式。
    """

    def __init__(self):
        """初始化客户端。
        
        使用 config 中的 API Key、Base URL 和模型名创建 OpenAI 客户端实例。
        """
        self.client = OpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )
        self.model = config.DEEPSEEK_MODEL

    def chat(self, messages, temperature: float = 0.2):
        """发送普通对话请求，返回模型的文本回复。
        
        适用于不需要工具调用的简单问答场景。

        Args:
            messages: 对话消息列表，格式为 [{"role": "...", "content": "..."}]
            temperature: 生成温度（0-1），越低越确定，越高越随机。默认 0.2

        Returns:
            str: 模型回复的文本内容，无内容时返回空字符串
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def chat_with_tools(
        self, messages, tools, tool_choice="auto", temperature: float = 0.2
    ):
        """发送带工具调用（Function Calling）的对话请求。
        
        Agent 的核心调用方法。模型会根据 tools 定义选择是否调用函数，
        以及调用哪个函数和什么参数。

        Args:
            messages: 对话消息列表
            tools: 工具定义列表（OpenAI Function Calling 格式的 JSON Schema）
            tool_choice: 工具选择策略，"auto" 让模型自行决定
            temperature: 生成温度，默认 0.2

        Returns:
            openai.types.chat.ChatCompletion: 完整的响应对象，
            从中可获取 tool_calls（工具调用请求）或 content（文本回复）
        """
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
        )
