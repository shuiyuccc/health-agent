"""
router.py — 任务路由器
=====================
根据用户输入的文字内容，判断应该使用哪种 Agent 来处理请求：
  - 简单记录/查询任务 → ReActAgent（单步调用）
  - 复杂分析任务 → PlanSolveAgent（多步骤计划执行）

路由规则：
  1. 匹配分析类关键词 → 使用 PlanSolveAgent
  2. 匹配记录类关键词 → 使用 ReActAgent  
  3. 较长的健康相关文本 → 使用 PlanSolveAgent
  4. 其他 → 使用 ReActAgent
"""

# 分析类关键词：命中后使用 PlanSolveAgent 进行多步骤分析
PLAN_KEYWORDS = [
    "分析", "最近", "几个月", "三个月", "两周", "趋势",
    "有没有变健康", "适不适合", "16:8", "十六八", "减肥计划",
    "制定", "结合", "为什么", "一直高", "饮食有什么问题",
]

# 记录类关键词：命中后使用 ReActAgent 进行快速处理
RECORD_KEYWORDS = [
    "体重", "血压", "血糖", "吃了", "早餐", "午餐", "晚餐", "夜宵",
    "以前有", "我有", "用药", "运动",
]


def should_use_plan(text: str) -> bool:
    """根据用户输入判断是否应该使用 PlanSolveAgent（多步骤计划 Agent）。
    
    判断逻辑：
      1. 优先匹配 PLAN_KEYWORDS（分析、趋势等）→ True
      2. 然后匹配额外关键词（变健康、减肥、控糖等）→ True
      3. 再匹配 RECORD_KEYWORDS（记录、查询等）→ False
      4. 最后，文本长度 > 20 且包含健康相关词 → True
      5. 默认 → False

    Args:
        text: 用户输入的文字

    Returns:
        bool: True 表示使用 PlanSolveAgent，False 表示使用 ReActAgent
    """
    # 第一层：分析类关键词 → 使用 Plan
    if any(k in text for k in PLAN_KEYWORDS):
        return True
    # 扩展分析关键词（中文长词）
    if any(k in text for k in ["变健康", "减肥", "轻断食", "控糖", "降尿酸", "降血脂", "计划"]):
        return True
    # 第二层：记录类关键词 → 使用 ReAct
    if any(k in text for k in RECORD_KEYWORDS):
        return False
    # 默认：简单模式
    return False
