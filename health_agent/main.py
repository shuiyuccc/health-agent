"""
main.py — HealthMemory Agent 主入口
====================================
整个应用的控制台交互入口。启动后进入命令行对话循环，
根据用户输入自动选择 PlanSolveAgent 或 ReActAgent 处理请求。

使用方式：
    python main.py
    
    输入示例：
      - "我今天早上体重95.2kg，血压138/88"  → ReActAgent（记录数据）
      - "帮我分析最近三个月有没有变健康"    → PlanSolveAgent（趋势分析）
      - "exit" / "quit" / "q"               → 退出程序
"""

from health_agent.core.client import DeepSeekClient
from health_agent.core.logger import SessionLogger
from health_agent.agents.plan import PlanSolveAgent
from health_agent.agents.react import ReActAgent
from health_agent.agents.router import should_use_plan
import os
import sys


def main():
    """主函数：初始化组件并启动交互式命令循环。

    初始化顺序：
      1. 配置标准输入输出编码为 UTF-8（确保中文正常显示）
      2. 创建 DeepSeek 大模型客户端
      3. 创建 ReActAgent（简单任务处理）
      4. 创建 PlanSolveAgent（复杂任务处理，依赖 ReActAgent 执行各步骤）
      5. 进入 while 循环，等待用户输入

    路由逻辑：
      - should_use_plan() 返回 True → PlanSolveAgent.run()
      - should_use_plan() 返回 False → ReActAgent.run()
    """
    # 设置控制台编码为 UTF-8，确保中文输入输出正常
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass  # 某些环境下 reconfigure 不可用，忽略异常

    # 初始化核心组件
    # 确保 log 目录始终在 health/logs/ 下，不受运行时的当前工作目录影响
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    logger = SessionLogger(log_dir)
    llm = DeepSeekClient()                          # 大模型客户端
    # 多用户支持：可通过环境变量 HEALTH_USER_ID / HEALTH_USERNAME 指定
    user_id = int(os.environ.get("HEALTH_USER_ID", "1"))
    username = os.environ.get("HEALTH_USERNAME", "用户")
    react = ReActAgent(llm, user_id=user_id, username=username, logger=logger)           # 简单任务 Agent
    planner = PlanSolveAgent(llm, react, logger=logger)  # 复杂任务 Agent（依赖 ReAct）

    print("HealthMemory Agent 已启动。输入 exit 退出。")
    print(f"本次会话 log 文件: {logger.path}")
    print("示例：我今天早上体重95.2kg，血压138/88")
    print("示例：帮我分析最近三个月有没有变健康")

    # 主循环：持续等待用户输入
    while True:
        user_input = input("\n你: ").strip()
        
        # 退出命令
        if user_input.lower() in {"exit", "quit", "q"}:
            logger.finish()
            print("已退出。")
            break
        
        # 忽略空输入
        if not user_input:
            continue

        # 根据路由判断选择 Agent
        logger.log_user_message(user_input)
        if should_use_plan(user_input):
            logger.log_router("PlanSolveAgent", "复杂分析/计划类任务")
            answer = planner.run(user_input)
        else:
            logger.log_router("ReActAgent", "简单记录/查询/轻问答任务")
            answer = react.run(user_input)

        # 输出 Agent 的最终回答
        print(f"\nAgent: {answer}")
        logger.log_agent_message(answer, terminal=False)


if __name__ == "__main__":
    main()
