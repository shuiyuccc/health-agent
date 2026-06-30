"""
tools.py — 工具函数集合（Agent 的工具箱）
==========================================
定义了 Agent 可以调用的所有业务工具函数，分为以下几类：

1. 通用工具
   - json_dumps: JSON 序列化
   - _parse_date_range: 日期范围解析

2. 健康计算工具
   - calculate_bmi / calculate_bmi_value: BMI 计算
   - classify_blood_pressure / classify_blood_pressure_value: 血压分级
   - classify_blood_glucose / classify_blood_glucose_value: 血糖分级
   - judge_indicator_abnormal / judge_indicator_abnormal_value: 指标异常判断
   - estimate_exercise_calories / estimate_exercise_calories_value: 运动热量估算
   - estimate_meal_nutrition / estimate_meal_nutrition_value: 饮食估算
   - calculate_trend: 趋势计算
   - summarize_records: 记录汇总统计
   - compare_reports: 体检报告对比

3. 解析工具
   - parse_user_health_input: 解析用户健康输入
   - parse_meal_description: 解析饮食描述
   - parse_text_health_report: 解析文字体检报告

4. 写入工具
   - save_basic_indicator: 保存基础指标
   - save_meal_record: 保存饮食记录
   - save_health_report: 保存体检报告
   - save_health_indicator_details: 保存指标详情
   - save_health_event: 保存健康事件
   - save_medication_record: 保存用药记录
   - save_exercise_record: 保存运动记录
   - update_lifestyle_habit: 更新生活习惯

5. 查询工具
   - query_basic_indicators: 查询基础指标
   - query_health_reports: 查询体检报告
   - query_indicator_history: 查询指标历史
   - query_meal_records: 查询饮食记录
   - query_health_events: 查询健康事件
   - query_medication_records: 查询用药记录
   - query_exercise_records: 查询运动记录
   - query_lifestyle_habit: 查询生活习惯

6. 外部搜索
   - web_search: Tavily 网络搜索

7. 工具注册表
   - TOOL_FUNCTIONS: 工具函数字典
   - schema: 工具 Schema 生成辅助函数
   - TOOL_SCHEMAS: 所有工具的 OpenAI Function Calling Schema 列表
"""

import json
import os
import re
import subprocess
import tempfile
import traceback
from contextvars import ContextVar
from datetime import date, datetime
from pathlib import Path
from typing import Any

from tavily import TavilyClient

import health_agent.config as config
from health_agent.tools.feishu import create_feishu_doc_tool
from health_agent.core.database import execute, query, query_one

ROOT = Path(__file__).resolve().parent.parent.parent

# ============================================================================
#  用户上下文（多用户支持）
# ============================================================================
# 工具函数通过模块级上下文获取当前用户，而非从 config 读取硬编码值。
# 每次 Agent 执行工具前，由 ReActAgent 调用 set_current_user() 设置。

_current_user_id: ContextVar[int] = ContextVar("health_user_id", default=1)
_current_username: ContextVar[str] = ContextVar("health_username", default="用户")


def set_current_user(user_id: int, username: str = "用户") -> None:
    """设置当前工具调用的用户上下文。"""
    _current_user_id.set(user_id)
    _current_username.set(username or "用户")


def get_current_user_id() -> int:
    return _current_user_id.get()


def get_current_username() -> str:
    return _current_username.get()


# ============================================================================
#  Tavily 客户端单例
# ============================================================================

_tavily_client: TavilyClient | None = None


def _get_tavily_client() -> TavilyClient:
    """获取 Tavily 客户端单例，避免每次搜索都创建新连接。"""
    global _tavily_client
    if _tavily_client is None:
        _tavily_client = TavilyClient(config.TAVILY_API_KEY)
    return _tavily_client


# ============================================================================
#  健康数据合理性校验
# ============================================================================

# 各指标合理范围 [最小值, 最大值]
_VALIDATION_RANGES: dict[str, tuple[float, float]] = {
    "height":              (50.0, 250.0),    # 身高 cm
    "weight":              (20.0, 350.0),    # 体重 kg
    "systolic_bp":         (60, 260),        # 收缩压 mmHg
    "diastolic_bp":        (30, 150),        # 舒张压 mmHg
    "fasting_glucose":     (1.0, 30.0),      # 空腹血糖 mmol/L
    "postprandial_glucose": (1.0, 35.0),     # 餐后血糖 mmol/L
    "heart_rate":          (30, 250),        # 心率 bpm
    "bmi":                 (10.0, 60.0),     # BMI
    "waistline":           (40.0, 200.0),    # 腰围 cm
    "body_fat_rate":       (3.0, 60.0),      # 体脂率 %
}


def validate_indicator(name: str, value: Any) -> str | None:
    """校验单个健康指标数值是否在合理范围内。

    Args:
        name: 指标名称（如 "weight"、"systolic_bp"）
        value: 指标数值

    Returns:
        str | None: 校验失败时返回错误提示，通过时返回 None
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return f"{name} 值 '{value}' 不是有效数字"
    r = _VALIDATION_RANGES.get(name)
    if r and (v < r[0] or v > r[1]):
        return f"{name} 值 {v} 超出合理范围 [{r[0]}, {r[1]}]，请确认输入是否正确"
    return None


# ============================================================================
#  趋势判断阈值（按指标类型配置）
# ============================================================================
# 不同指标的变化阈值不同：
#   - 体重日波动可达 0.5kg，阈值设为 0.5
#   - BMI 变化 0.3 即有参考意义
#   - 血糖变化 0.3 mmol/L 有临床意义
#   - 心率和血压变化参考幅度较大

_TREND_THRESHOLDS: dict[str, float] = {
    "weight":                      0.5,   # kg
    "bmi":                         0.3,   # kg/m2
    "fasting_blood_glucose":       0.3,   # mmol/L
    "postprandial_blood_glucose":  0.5,   # mmol/L
    "systolic_blood_pressure":     5,     # mmHg
    "diastolic_blood_pressure":    3,     # mmHg
    "heart_rate":                  5,     # bpm
    "waistline":                   1,     # cm
    "body_fat_rate":               0.5,   # %
}


# ============================================================================
#  通用工具
# ============================================================================

def json_dumps(data: Any) -> str:
    """将 Python 对象序列化为 JSON 字符串。
    
    配置说明：
      - ensure_ascii=False: 允许输出中文等非 ASCII 字符
      - default=str: 对于无法序列化的对象（如 datetime），转为字符串兜底
    
    Args:
        data: 任意 Python 对象（主要是 dict/list）
    
    Returns:
        JSON 字符串
    """
    return json.dumps(data, ensure_ascii=False, default=str)


def _parse_date_range(date_range: str | None):
    """解析用户文字中的日期范围，返回起止日期字符串。

    基于 datetime.now() 动态计算日期范围。
    支持的用户表达：
      - "三个月" / "3个月" → 近三个月的日期范围
      - "两周" / "14天" → 近两星期的日期范围
      - "一个月" / "1个月" → 近一个月的日期范围
      - "近期" / "recent" → 近30天的日期范围

    Args:
        date_range: 用户描述的日期范围文字，如 "最近三个月"

    Returns:
        tuple[str | None, str | None]: (开始日期, 结束日期)，无法识别时返回 (None, None)
    """
    from datetime import timedelta

    if not date_range:
        return None, None
    now = date.today()
    dr = str(date_range)
    if dr.lower() in {"recent", "latest"} or "近期" in dr or dr == "最近":
        start = now - timedelta(days=30)
        return start.isoformat(), now.isoformat()
    if "三个月" in dr or "3个月" in dr:
        start = now - timedelta(days=90)
        return start.isoformat(), now.isoformat()
    if "两周" in dr or "14" in dr:
        start = now - timedelta(days=14)
        return start.isoformat(), now.isoformat()
    if "一个月" in dr or "1个月" in dr:
        start = now - timedelta(days=30)
        return start.isoformat(), now.isoformat()
    return None, None


def _in_clause(column: str, values: list) -> tuple[str, list]:
    """构建参数化的 SQL IN 子句。

    Args:
        column: 列名
        values: 值列表

    Returns:
        (SQL片段, 参数列表)
        示例：_in_clause("id", [1,2,3]) → ("id IN (%s,%s,%s)", [1,2,3])
    """
    if not values:
        raise ValueError("IN 子句不能为空列表")
    placeholders = ",".join(["%s"] * len(values))
    return f"{column} IN ({placeholders})", list(values)


def _default_meal_time(meal_type: str | None):
    return {
        "早餐": "08:00:00",
        "午餐": "12:00:00",
        "晚餐": "18:30:00",
        "夜宵": "22:30:00",
        "加餐": "15:30:00",
    }.get(meal_type or "")


def _normalize_indicator_name(name: str):
    if not isinstance(name, str):
        return str(name)
    aliases = {
        "血糖": "空腹血糖",
        "空腹葡萄糖": "空腹血糖",
        "血脂": "甘油三酯",
        "甘油三脂": "甘油三酯",
        "高密度脂蛋白": "HDL-C",
        "高密度脂蛋白胆固醇": "HDL-C",
        "低密度脂蛋白": "LDL-C",
        "低密度脂蛋白胆固醇": "LDL-C",
        "谷丙转氨酶": "ALT",
        "丙氨酸氨基转移酶": "ALT",
        "谷草转氨酶": "AST",
        "天门冬氨酸氨基转移酶": "AST",
        "总胆固醇": "总胆固醇",
        "尿酸": "尿酸",
        "肌酐": "肌酐",
        "BMI": "BMI",
    }
    return aliases.get(name, name)


# ============================================================================
#  健康计算工具
# ============================================================================

def calculate_bmi_value(height: float | None, weight: float | None):
    """计算 BMI 数值（不生成评分）。
    
    BMI = 体重(kg) / (身高(m))²
    身高从厘米自动转换为米。
    
    Args:
        height: 身高，单位厘米（cm）
        weight: 体重，单位公斤（kg）
    
    Returns:
        float | None: BMI 值，保留两位小数；任一参数缺失时返回 None
    """
    if not height or not weight:
        return None
    h = float(height) / 100   # 厘米转米
    return round(float(weight) / (h * h), 2)


def calculate_bmi(height: float, weight: float):
    """计算 BMI 并返回结构化结果（带提示文字）。
    
    这是 Agent 调用的入口版本，调用内部函数 calculate_bmi_value 计算。
    
    Args:
        height: 身高（cm）
        weight: 体重（kg）
    
    Returns:
        dict: {"bmi": float | None}
    """
    return {"bmi": calculate_bmi_value(height, weight)}


def classify_blood_pressure_value(systolic: int | None, diastolic: int | None):
    """根据收缩压和舒张压判断血压等级。
    
    分级标准（参考中国高血压防治指南）：
      - 收缩压 ≥ 180 或 舒张压 ≥ 110 → 明显偏高
      - 收缩压 ≥ 140 或 舒张压 ≥ 90  → 偏高
      - 收缩压 ≥ 130 或 舒张压 ≥ 85  → 正常高值/需关注
      - 其他 → 正常
    
    Args:
        systolic: 收缩压（高压），单位 mmHg
        diastolic: 舒张压（低压），单位 mmHg
    
    Returns:
        str | None: 血压等级文字描述，任一参数缺失时返回 None
    """
    if systolic is None or diastolic is None:
        return None
    if systolic >= 180 or diastolic >= 110:
        return "明显偏高，建议尽快就医评估"
    if systolic >= 140 or diastolic >= 90:
        return "偏高"
    if systolic >= 130 or diastolic >= 85:
        return "正常高值/需关注"
    return "正常"


def classify_blood_pressure(systolic: int, diastolic: int):
    """血压分级的结构化调用入口。
    
    Args:
        systolic: 收缩压
        diastolic: 舒张压
    
    Returns:
        dict: {"blood_pressure_level": str | None}
    """
    return {"blood_pressure_level": classify_blood_pressure_value(systolic, diastolic)}


def classify_blood_glucose_value(value: float | None, glucose_type: str = "fasting"):
    """根据血糖数值和类型判断血糖等级。
    
    分级标准：
      空腹血糖（fasting）:
        - ≥ 7.0  → 明显偏高
        - ≥ 6.1  → 偏高
        - 其他    → 参考正常
      餐后血糖（postprandial）:
        - ≥ 11.1 → 明显偏高
        - ≥ 7.8  → 偏高
        - 其他    → 参考正常
    
    Args:
        value: 血糖数值，单位 mmol/L
        glucose_type: 血糖类型，"fasting"（空腹）或 "postprandial"（餐后）
    
    Returns:
        str | None: 血糖等级文字描述，value 为 None 时返回 None
    """
    if value is None:
        return None
    value = float(value)
    if glucose_type == "postprandial":
        if value >= 11.1:
            return "餐后血糖明显偏高"
        if value >= 7.8:
            return "餐后血糖偏高"
        return "餐后血糖参考正常"
    if value >= 7.0:
        return "空腹血糖明显偏高"
    if value >= 6.1:
        return "空腹血糖偏高"
    return "空腹血糖参考正常"


def classify_blood_glucose(value: float, glucose_type: str = "fasting"):
    """血糖分级的结构化调用入口。
    
    Args:
        value: 血糖数值
        glucose_type: "fasting" 或 "postprandial"
    
    Returns:
        dict: {"blood_glucose_level": str | None}
    """
    return {"blood_glucose_level": classify_blood_glucose_value(value, glucose_type)}


def judge_indicator_abnormal_value(value: float, reference_range: str):
    """根据体检指标数值和参考范围，判断是否异常及异常方向。
    
    从参考范围字符串中提取数值上下限，然后比较：
      - 低于下限 → 偏低
      - 高于上限 → 偏高
      - 在范围内  → 正常
    
    示例：reference_range = "208-428"，提取出 208 和 428 两个值。
    
    Args:
        value: 指标数值
        reference_range: 参考范围字符串，如 "0-40"、"208-428"
    
    Returns:
        dict: {"is_abnormal": 0或1, "abnormal_direction": "偏高"/"偏低"/"正常"/"未知"}
    """
    # 用正则提取浮点数
    nums = re.findall(r"\d+(?:\.\d+)?", reference_range or "")
    if len(nums) < 2:
        return {"is_abnormal": 0, "abnormal_direction": "未知"}
    low, high = float(nums[0]), float(nums[1])
    value = float(value)
    if value < low:
        return {"is_abnormal": 1, "abnormal_direction": "偏低"}
    if value > high:
        return {"is_abnormal": 1, "abnormal_direction": "偏高"}
    return {"is_abnormal": 0, "abnormal_direction": "正常"}


def judge_indicator_abnormal(value: float, reference_range: str):
    """指标异常判断的结构化调用入口。
    
    Args:
        value: 指标数值
        reference_range: 参考范围
    
    Returns:
        dict: 同 judge_indicator_abnormal_value
    """
    return judge_indicator_abnormal_value(value, reference_range)


def estimate_exercise_calories_value(
    exercise_type: str, duration: int, weight: float, intensity: str = "中"
):
    """估算运动消耗的卡路里。
    
    基于 MET（代谢当量）简化模型计算：
      卡路里 ≈ 运动因子 × 体重(kg) × 时长(分钟) / 60
    
    运动因子对照：
      - 散步: 3.0,  快走: 4.3,  跑步: 8.0
      - 游泳: 6.0,  力量训练: 5.0
    强度修正：
      - 低强度 × 0.85,  高强度 × 1.2
    
    Args:
        exercise_type: 运动类型（散步/快走/跑步/游泳/力量训练）
        duration: 运动时长，单位分钟
        weight: 体重，单位 kg
        intensity: 强度，"低"/"中"/"高"
    
    Returns:
        int: 估算的消耗热量（千卡），取整
    """
    # 不同运动类型的代谢因子（MET 简化值）
    factors = {
        "散步": 3.0, "快走": 4.3, "跑步": 8.0,
        "游泳": 6.0, "力量训练": 5.0,
    }
    factor = factors.get(exercise_type, 4.0)  # 未知类型默认 4.0
    
    # 强度修正
    if intensity == "低":
        factor *= 0.85
    elif intensity == "高":
        factor *= 1.2
    
    return int(factor * float(weight) * int(duration) / 60)


def estimate_exercise_calories(
    exercise_type: str, duration: int, weight: float, intensity: str = "中"
):
    """运动热量估算的结构化调用入口。
    
    Args:
        exercise_type: 运动类型
        duration: 时长（分钟）
        weight: 体重（kg）
        intensity: 强度
    
    Returns:
        dict: {"estimated_calories": int}
    """
    return {
        "estimated_calories": estimate_exercise_calories_value(
            exercise_type, duration, weight, intensity
        )
    }


def estimate_meal_nutrition_value(
    food_items_detail: list[dict],
    meal_type: str | None = None,
    meal_time: str | None = None,
):
    """根据食物明细估算一餐的总热量和饮食风险标签。
    
    基于每 100g 食物的粗略热量估算：
      - 普通食物: ~150 千卡/100g
      - 高糖食物（奶茶、可乐等）: ~55 千卡/100g（主要算糖）
      - 高油食物（红烧肉、炸鸡等）: ~260 千卡/100g
    
    同时打标签：
      - "高油"：含红烧肉、炸鸡、肥牛、烧烤、火锅、汉堡、薯条
      - "高糖"：含奶茶、可乐、甜饮料
      - "高盐"：含泡面、火腿、麻辣、烧烤、火锅
      - "有蔬菜"：含青菜、沙拉、蔬菜
      - "蔬菜不足"：无蔬菜
      - "夜宵"：餐型为夜宵，或用餐时间在晚上 22 点后、凌晨 5 点前
    
    Args:
        food_items_detail: 食物明细列表，每项含 food_name、estimated_weight
        meal_type: 餐型（早餐/午餐/晚餐/夜宵/加餐）
        meal_time: 用餐时间，格式 "HH:MM:SS"
    
    Returns:
        dict: {
            "estimated_total_calories": int,     # 估算总热量
            "nutrition_summary": str,            # 饮食风险概述
            "diet_risk_tags": list[str]          # 风险标签列表
        }
    """
    calories = 0
    tags = set()
    text = " ".join([str(item.get("food_name", "")) for item in food_items_detail])

    for item in food_items_detail:
        name = item.get("food_name", "")
        # 从预估算重量中提取数字，如 "200g" → 200，默认 100
        weight_text = str(item.get("estimated_weight", "100g"))
        amount = (
            float(re.findall(r"\d+", weight_text)[0])
            if re.findall(r"\d+", weight_text)
            else 100
        )
        
        # 每 100g 的热量估算基数（默认 150）
        per100 = 150
        
        # 高糖食物识别
        if any(k in name for k in ["奶茶", "可乐", "甜", "饮料"]):
            per100 = 55
            tags.add("高糖")
        # 高油食物识别
        if any(k in name for k in ["红烧肉", "炸鸡", "肥牛", "烧烤", "火锅", "汉堡", "薯条"]):
            per100 = 260
            tags.add("高油")
        # 高盐食物识别
        if any(k in name for k in ["泡面", "火腿", "麻辣", "烧烤", "火锅"]):
            tags.add("高盐")
        # 蔬菜识别
        if any(k in name for k in ["青菜", "沙拉", "蔬菜"]):
            tags.add("有蔬菜")
        
        calories += int(amount * per100 / 100)

    # 无蔬菜 → 打标签
    if "有蔬菜" not in tags:
        tags.add("蔬菜不足")
    # 夜宵判断
    if meal_type == "夜宵":
        tags.add("夜宵")
    # 从用餐时间判断夜宵
    if meal_time:
        try:
            hour = int(str(meal_time).split(":")[0])
            if hour >= 22 or hour < 5:
                tags.add("夜宵")
        except Exception:
            pass

    summary = "、".join(sorted(tags)) if tags else "结构相对均衡"
    return {
        "estimated_total_calories": calories,
        "nutrition_summary": summary,
        "diet_risk_tags": sorted(tags),
    }


def estimate_meal_nutrition(
    food_items_detail: list[dict],
    meal_type: str | None = None,
    meal_time: str | None = None,
):
    """饮食估算的结构化调用入口。
    
    Args:
        food_items_detail: 食物明细列表
        meal_type: 餐型
        meal_time: 用餐时间
    
    Returns:
        dict: 同 estimate_meal_nutrition_value
    """
    return estimate_meal_nutrition_value(food_items_detail, meal_type, meal_time)


def calculate_trend(records: list[dict], value_field: str = "weight"):
    """计算一组健康记录中某数值字段的变化趋势。

    按时间排序后比较首尾值，根据 value_field 使用对应的阈值判断
    上升/下降/稳定（不同指标的变化阈值不同）。

    Args:
        records: 记录列表，每条记录是包含时间字段和数值字段的字典
        value_field: 要分析趋势的数值字段名，如 "weight"/"bmi"

    Returns:
        dict: {
            "start": float,    # 起始值
            "end": float,      # 结束值
            "delta": float,    # 变化量
            "trend": str,      # "上升"/"下降"/"基本稳定"/"数据不足"
            "count": int,      # 有效数据条数
            "threshold": float # 本次判断使用的阈值
        }
    """
    records = sorted(
        records,
        key=lambda r: str(
            r.get("record_time")
            or r.get("exam_date")
            or r.get("meal_date")
            or r.get("exercise_time")
            or r.get("created_at")
            or ""
        ),
    )
    values = [float(r[value_field]) for r in records if r.get(value_field) is not None]
    if len(values) < 2:
        return {"trend": "数据不足", "count": len(values)}

    delta = round(values[-1] - values[0], 2)
    threshold = _TREND_THRESHOLDS.get(value_field, 0.3)
    trend = "上升" if delta > threshold else "下降" if delta < -threshold else "基本稳定"
    return {
        "start": values[0],
        "end": values[-1],
        "delta": delta,
        "trend": trend,
        "count": len(values),
        "threshold": threshold,
    }


def summarize_records(records: list[dict]):
    """统计一批记录中各风险标签的出现次数。
    
    将记录序列化为文本后在全文范围内搜索标签关键词。
    
    Args:
        records: 记录列表（饮食记录等）
    
    Returns:
        dict: {"count": 记录总数, "risk_tag_counts": {标签: 出现次数}}
    """
    text = json_dumps(records)
    tags = {}
    for tag in ["高油", "高糖", "高盐", "夜宵", "蔬菜不足"]:
        tags[tag] = text.count(tag)
    return {"count": len(records), "risk_tag_counts": tags}


def compare_reports(report_a_id: int, report_b_id: int):
    """对比两份体检报告中同名指标的数值变化。
    
    查询两份报告的指标明细，匹配同名的指标并计算变化量。
    
    Args:
        report_a_id: 旧的（基准）报告 ID
        report_b_id: 新的（对比）报告 ID
    
    Returns:
        list[dict]: 每个对比结果格式为 {
            "indicator_name": str,
            "old": float,   # 旧值
            "new": float,   # 新值
            "delta": float, # 变化量
            "unit": str     # 单位
        }
    """
    a = query(
        "SELECT * FROM health_indicator_details WHERE report_id=%s",
        (report_a_id,),
    )
    b = query(
        "SELECT * FROM health_indicator_details WHERE report_id=%s",
        (report_b_id,),
    )
    amap = {r["indicator_name"]: r for r in a}
    result = []
    for row in b:
        old = amap.get(row["indicator_name"])
        if old:
            result.append({
                "indicator_name": row["indicator_name"],
                "old": old["indicator_value"],
                "new": row["indicator_value"],
                "delta": float(row["indicator_value"]) - float(old["indicator_value"]),
                "unit": row["indicator_unit"],
            })
    return result


# ============================================================================
#  解析工具
# ============================================================================

# ---- 解析器 LLM 客户端（轻量级，三个解析工具共用）----
import health_agent.config as _config
from openai import OpenAI as _OpenAI

_parser_client: _OpenAI | None = None


def _get_parser_client() -> _OpenAI:
    """懒加载解析器 LLM 客户端，复用 config 中 PARSER_* 配置。"""
    global _parser_client
    if _parser_client is None:
        _parser_client = _OpenAI(
            api_key=_config.PARSER_API_KEY,
            base_url=_config.PARSER_BASE_URL,
        )
    return _parser_client


def _parser_chat(system_prompt: str, user_content: str) -> str:
    """调用解析器 LLM，返回模型文本输出。"""
    client = _get_parser_client()
    resp = client.chat.completions.create(
        model=_config.PARSER_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def _parse_json_response(response: str, context: str) -> dict:
    """尝试从 LLM 返回中提取 JSON，失败时返回空字典并记录原始回复。"""
    response = response.strip()
    # 尝试截取 JSON 代码块
    m = re.search(r"\{[\s\S]*\}", response)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    # 直接解析
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {"_raw_response": response, "_error": f"{context}: JSON解析失败"}


# ============================================================================
#  解析工具（LLM 驱动）
# ============================================================================

_HEALTH_INPUT_PROMPT = (
    "你是一个健康数据提取助手。从用户的自由文本中提取基础健康指标数值，"
    "以 JSON 格式返回。你的输出将直接传给 save_basic_indicator 保存到数据库，"
    "因此必须严格按照下方字段名和类型输出。未提及的字段不要包含。\n\n"
    "输出 JSON 格式（以下字段选填，有几个写几个）：\n"
    "{\n"
    '  "raw_text": "用户原始文本（必填）",\n'
    '  "data_source": "text",\n'
    '  "height": 175.0,                          // 身高(cm)，浮点数\n'
    '  "weight": 92.5,                            // 体重(kg)，浮点数\n'
    '  "systolic_blood_pressure": 138,            // 收缩压/高压，整数\n'
    '  "diastolic_blood_pressure": 88,            // 舒张压/低压，整数\n'
    '  "fasting_blood_glucose": 6.2,              // 空腹血糖 mmol/L，浮点数\n'
    '  "postprandial_blood_glucose": 8.5,         // 餐后血糖 mmol/L，浮点数\n'
    '  "heart_rate": 78,                          // 心率 次/分，整数\n'
    '  "waistline": 95.0,                         // 腰围(cm)，浮点数\n'
    '  "body_fat_rate": 30.5                      // 体脂率(%)，浮点数\n'
    "}\n\n"
    "规则：\n"
    "- 仅提取明确提到的数值，不要猜测\n"
    "- 血压格式通常为 xxx/yy 或 收缩压xxx,舒张压yy\n"
    "- 如果用户说了\"身高175\"或\"175cm\"，height=175\n"
    "- 体重可能带单位如 92kg、65公斤，只提取数值\n"
    "- 如果有血糖但没有说明餐前/餐后，默认不提取\n"
    "- 数值类型严格按上面标注：身高/体重/血糖/腰围/体脂率用浮点数，血压/心率用整数\n"
    "- 只返回 JSON，不要多余文字"
)

_MEAL_PROMPT = (
    "你是一个饮食记录解析助手。从用户的饮食描述中提取结构化信息，"
    "以 JSON 格式返回。你的输出将直接传给 save_meal_record 保存到数据库，"
    "因此必须严格按照下方字段名和类型输出。\n\n"
    "输出 JSON 格式：\n"
    "{\n"
    '  "raw_description": "用户原始饮食描述（必填）",\n'
    '  "meal_date": "YYYY-MM-DD",               // 用餐日期，默认今天\n'
    '  "meal_time": "HH:MM:SS",                 // 用餐时间，确切的才填，别猜\n'
    '  "meal_type": "早餐/午餐/晚餐/夜宵/加餐", // 餐型，根据关键词判断\n'
    '  "food_items_detail": [                    // 食物明细列表\n'
    "    {\n"
    '      "food_name": "黄焖鸡",\n'
    '      "estimated_weight": "300g",           // 估算份量，必须带单位 g 或 ml\n'
    '      "estimate_basis": "用户描述黄焖鸡米饭，按常见外卖份量约300g估算"\n'
    "    }\n"
    "  ],\n"
    '  "estimated_total_calories": 750,          // 估算总热量(大卡)，整数\n'
    '  "nutrition_summary": "高油高盐，蔬菜不足", // 营养概述\n'
    '  "diet_risk_tags": ["高油", "高盐"]        // 风险标签数组\n'
    "}\n\n"
    "规则：\n"
    "- 食物按中文语义拆分（用顿号、逗号、和、还有等分隔），去掉\"吃了\"\"我\"之类无关词\n"
    "- 米饭一碗约 150g，一拳头约 120g；一杯饮料约 500ml\n"
    "- 热量估算参考：米饭150g≈174大卡，肉类100g≈200大卡，炒菜300g≈250大卡\n"
    "- diet_risk_tags 可选值：高油、高糖、高盐、蔬菜不足、夜宵、加工食品、含糖饮料、酒精\n"
    "- need_user_confirm 由调用方自动计算，你不用填\n"
    "- 只返回 JSON，不要多余文字"
)

_REPORT_PROMPT = (
    "你是一个体检报告解析助手。从体检报告文字中精确提取每个指标的数值，"
    "以 JSON 格式返回。你的输出将直接传给 save_health_report + save_health_indicator_details 保存到数据库，"
    "因此必须严格按照下方字段名和类型输出。\n\n"
    "输出 JSON 格式：\n"
    "{\n"
    '  "exam_date": "YYYY-MM-DD",                // 体检日期（必填！从文字中提取，绝对不要用今天日期）\n'
    '  "report_type": "年度体检/季度体检/入职体检/自测",\n'
    '  "parsed_text": "原始文本（必填）",\n'
    '  "structured_summary": "一句话总结（必填）",\n'
    '  "abnormal_items": "异常项汇总，分号分隔，无异常填空字符串",\n'
    '  "doctor_conclusion": "医生建议或结论",\n'
    '  "indicators": [                            // 指标列表，每一项必须提取具体数值\n'
    "    {\n"
    '      "indicator_name": "尿酸",              // 指标名\n'
    '      "indicator_value": 450.0,              // 具体数值（必须！数字类型）\n'
    '      "indicator_unit": "μmol/L",            // 单位\n'
    '      "reference_range": "208-428",          // 参考范围\n'
    '      "is_abnormal": true,                   // 是否异常，布尔\n'
    '      "abnormal_direction": "偏高"           // \"偏高\"/\"偏低\"/\"正常\"\n'
    "    }\n"
    "  ]\n"
    "}\n\n"
    "绝对规则（违反将导致保存失败）：\n"
    "1. exam_date 必须从文字中提取！如果文字里说了\u201c2024年12月体检\u201d\u2192\u201c2024-12-01\u201d；"
    "说了\u201c上个月\u201d\u2192 计算具体日期。绝对不要用 today\n"
    "2. 每个指标必须包含 indicator_value（具体数值），不能只有参考范围！\n"
    "3. 如果文字中完全没有体检日期信息，请把 exam_date 设为空字符串 \"\"，这样会让后续保存流程追问用户\n"
    "4. 指标值必须是数字类型，不要写成字符串\n"
    "5. 只返回 JSON，不要多余文字\n\n"
    "常见指标参考范围（供异常判断）：\n"
    "- 尿酸：208-428 μmol/L\n"
    "- 甘油三酯：0-1.7 mmol/L\n"
    "- ALT：0-40 U/L\n"
    "- AST：0-40 U/L\n"
    "- 空腹血糖：3.9-6.1 mmol/L\n"
    "- 总胆固醇：0-5.2 mmol/L\n"
    "- HDL-C：1.0-1.55 mmol/L\n"
    "- LDL-C：0-3.4 mmol/L\n"
    "- 肌酐：57-97 μmol/L\n"
    "- BMI：18.5-24 kg/m2\n"
    "- 血红蛋白(HGB)：120-160 g/L\n"
    "- 白细胞计数(WBC)：3.5-9.5 10^9/L\n"
    "- 血小板计数(PLT)：125-350 10^9/L\n"
    "- 嗜碱性粒细胞百分比：0.0-1.0 %\n"
    "- 大血小板比率：20-58 %"
)


def parse_user_health_input(input: str):
    """从用户自由文字中提取基础健康指标数值（LLM 驱动）。

    调用解析模型识别：身高(cm)、体重(kg)、血压、空腹血糖、餐后血糖、心率。

    Args:
        input: 用户的自由文本输入

    Returns:
        dict: 提取到的健康数据，格式同旧版（兼容下游调用方）
    """
    raw = _parser_chat(_HEALTH_INPUT_PROMPT, input)
    parsed = _parse_json_response(raw, "parse_user_health_input")
    data: dict[str, Any] = {
        "raw_text": input,
        "data_source": "text",
        "validation_warnings": [],
    }
    # 将 LLM 返回的字段映射到输出，并做合理性校验
    field_map = {
        "height": "height",
        "weight": "weight",
        "systolic_blood_pressure": "systolic_blood_pressure",
        "diastolic_blood_pressure": "diastolic_blood_pressure",
        "fasting_blood_glucose": "fasting_blood_glucose",
        "postprandial_blood_glucose": "postprandial_blood_glucose",
        "heart_rate": "heart_rate",
    }
    for json_key, out_key in field_map.items():
        val = parsed.get(json_key)
        if val is not None:
            data[out_key] = val
            warn = validate_indicator(out_key, val)
            if warn:
                data["validation_warnings"].append(warn)
    return data


def parse_meal_description(text: str):
    """从用户饮食描述中提取餐型、用餐时间和食物明细（LLM 驱动）。

    调用解析模型识别：餐型、时间、食物列表及份量，再复用原有营养计算。

    Args:
        text: 用户饮食描述，如 "中午吃了黄焖鸡和米饭，还喝了可乐"

    Returns:
        dict: 与旧版完全兼容的饮食解析结果
    """
    raw = _parser_chat(_MEAL_PROMPT, text)
    parsed = _parse_json_response(raw, "parse_meal_description")
    foods = parsed.get("food_items_detail") or []
    # 兜底：解析失败至少保留原始文本
    if not foods:
        foods = [{"food_name": text, "estimated_weight": "100g", "estimate_basis": "解析失败，默认份量"}]
    meal_type = parsed.get("meal_type")
    meal_time = parsed.get("meal_time")
    if not meal_time and meal_type:
        meal_time = _default_meal_time(meal_type)
    nutrition = estimate_meal_nutrition_value(foods, meal_type, meal_time)
    return {
        "meal_date": str(date.today()),
        "meal_time": meal_time,
        "meal_type": meal_type,
        "raw_description": text,
        "food_items_detail": foods,
        **nutrition,
        "need_user_confirm": 1 if meal_time is None else 0,
    }


def parse_text_health_report(text: str):
    """解析文字版体检报告，提取关键指标（LLM 驱动）。

    调用解析模型识别：尿酸、甘油三酯、ALT、空腹血糖、BMI 等，
    并自动判断每个指标是否异常。

    Args:
        text: 体检报告的文字内容

    Returns:
        dict: 与旧版完全兼容的体检报告解析结果
    """
    raw = _parser_chat(_REPORT_PROMPT, text)
    parsed = _parse_json_response(raw, "parse_text_health_report")
    indicators = parsed.get("indicators") or []
    return {
        "parsed_text": text,
        "structured_summary": parsed.get("structured_summary") or "已从文字体检报告中提取关键指标。",
        "abnormal_items": parsed.get("abnormal_items") or "",
        "doctor_conclusion": parsed.get("doctor_conclusion") or "请结合医生意见复查异常项目。",
        "indicators": indicators,
    }


def parse_pdf_report(file: str):
    """解析 PDF 体检报告。

    流水线：
      1. 先用 PyMuPDF 直接提取文字（数字生成的 PDF）
      2. 若文字不足则用 PaddleOCR 逐页识别（扫描件）
      3. 从提取的文字中解析关键指标

    Args:
        file: PDF 文件路径

    Returns:
        dict: {
            "success": bool,
            "parsed_text": str,           # OCR 识别出的原始文字
            "method": str,                # 使用的识别方法
            "indicators": list[dict],     # 识别到的指标列表
            "structured_summary": str,
            "abnormal_items": str,
            "doctor_conclusion": str,
            "error": str | None,
        }
    """
    from health_agent.tools.ocr import process_file

    result = process_file(file)
    if not result["success"]:
        return {
            "success": False,
            "parsed_text": "",
            "method": "",
            "indicators": [],
            "structured_summary": "",
            "abnormal_items": "",
            "doctor_conclusion": "",
            "error": result["error"],
        }

    # 复用现有的文字报告解析逻辑提取指标
    parsed = parse_text_health_report(result["text"])
    return {
        "success": True,
        "parsed_text": result["text"],
        "method": result["method"],
        **parsed,
        "error": None,
    }


def parse_image_ocr(image: str):
    """识别图片中的体检报告文字。

    流水线：
      1. 用 PaddleOCR 识别图片中的文字
      2. 从识别文字中解析关键指标

    Args:
        image: 图片文件路径

    Returns:
        dict: 同 parse_pdf_report
    """
    from health_agent.tools.ocr import process_file

    result = process_file(image)
    if not result["success"]:
        return {
            "success": False,
            "parsed_text": "",
            "method": "",
            "indicators": [],
            "structured_summary": "",
            "abnormal_items": "",
            "doctor_conclusion": "",
            "error": result["error"],
        }

    parsed = parse_text_health_report(result["text"])
    return {
        "success": True,
        "parsed_text": result["text"],
        "method": result["method"],
        **parsed,
        "error": None,
    }


# ============================================================================
#  纯 OCR 文字提取（不做 LLM 解析，仅返回原始识别文本）
# ============================================================================

def ocr_extract_text(file_path: str) -> dict:
    """对文件进行 OCR 文字识别，仅返回原始识别文字，不做任何指标解析或总结。

    支持 PDF（数字版直提，扫描版 OCR）、JPG/PNG/BMP 图片。
    当用户上传了体检报告文件时，应先调用此工具获取文字内容，
    然后再根据需求调用 parse_text_health_report 做进一步解析。

    Args:
        file_path: 文件在服务器上的路径

    Returns:
        dict: {
            "success": bool,
            "text": str,         # OCR 识别出的完整原始文字
            "method": str,       # 识别方法（pymupdf / easyocr）
            "file_type": str,    # 文件类型（image / pdf）
            "error": str | None,
        }
    """
    from health_agent.tools.ocr import process_file

    result = process_file(file_path)
    if not result["success"]:
        return {
            "success": False,
            "text": "",
            "method": "",
            "file_type": "",
            "error": result["error"],
        }
    return {
        "success": True,
        "text": result["text"],
        "method": result["method"],
        "file_type": result["file_type"],
        "error": None,
    }


# ============================================================================
#  写入工具（保存数据到数据库）
# ============================================================================

def save_basic_indicator(data: dict):
    """保存用户的基础健康指标到数据库。
    
    支持的基础指标：身高、体重、BMI、血压、血糖、心率、腰围、体脂率。
    BMI 和血压/血糖等级会自动计算。
    
    特殊处理：
      - 如果 data 包含 indicator_type 字段（如 "weight"），会映射到对应字段
      - 身高未提供时，从数据库历史中获取最新身高（默认 175）
    
    Args:
        data: 指标数据字典
    
    Returns:
        dict: {"record_id": int, "saved": True, "bmi": float, "blood_pressure_level": str, "blood_glucose_level": str}
    """
    # 万用字段映射：如果传了 indicator_type，根据类型填充对应字段
    if data.get("indicator_type") == "weight" and data.get("value") is not None:
        data["weight"] = data.get("value")
    if data.get("indicator_type") == "height" and data.get("value") is not None:
        data["height"] = data.get("value")
    if data.get("indicator_type") == "fasting_blood_glucose" and data.get("value") is not None:
        data["fasting_blood_glucose"] = data.get("value")
    if data.get("indicator_type") == "postprandial_blood_glucose" and data.get("value") is not None:
        data["postprandial_blood_glucose"] = data.get("value")
    if data.get("indicator_type") == "blood_pressure":
        data["systolic_blood_pressure"] = data.get("systolic") or data.get("systolic_blood_pressure")
        data["diastolic_blood_pressure"] = data.get("diastolic") or data.get("diastolic_blood_pressure")

    # 获取最新身高（用户可能只报了体重，使用数据库中最近的身高记录）
    latest = query_one(
        "SELECT height FROM basic_indicator_records WHERE user_id=%s AND height IS NOT NULL ORDER BY record_time DESC LIMIT 1",
        (get_current_user_id(),),
    )
    height = data.get("height") or (latest or {}).get("height") or 175

    weight = data.get("weight")
    bmi = calculate_bmi_value(height, weight) if weight else None

    sys = data.get("systolic_blood_pressure")
    dia = data.get("diastolic_blood_pressure")
    fbg = data.get("fasting_blood_glucose")
    pbg = data.get("postprandial_blood_glucose")
    glucose_level = (
        classify_blood_glucose_value(fbg, "fasting") if fbg
        else classify_blood_glucose_value(pbg, "postprandial")
    )

    rid = execute(
        """
        INSERT INTO basic_indicator_records(
          user_id, username, record_time, height, weight, bmi, systolic_blood_pressure,
          diastolic_blood_pressure, blood_pressure_level, fasting_blood_glucose,
          postprandial_blood_glucose, blood_glucose_level, heart_rate, waistline,
          body_fat_rate, data_source, raw_text
        ) VALUES(%s,%s,NOW(),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        (
            get_current_user_id(), get_current_username(), height, weight, bmi, sys, dia,
            classify_blood_pressure_value(sys, dia), fbg, pbg, glucose_level,
            data.get("heart_rate"), data.get("waistline"), data.get("body_fat_rate"),
            data.get("data_source", "text"), data.get("raw_text", json_dumps(data)),
        ),
    )
    return {
        "record_id": rid,
        "saved": True,
        "bmi": bmi,
        "blood_pressure_level": classify_blood_pressure_value(sys, dia),
        "blood_glucose_level": glucose_level,
    }


def save_meal_record(data: dict):
    """保存一条饮食记录到数据库。
    
    Args:
        data: 饮食记录数据，包含 meal_date、meal_time、meal_type 等
    
    Returns:
        dict: {"meal_id": int, "saved": True}
    """
    rid = execute(
        """
        INSERT INTO meal_records(
          user_id, username, meal_date, meal_time, meal_type, raw_description,
          food_items_detail, estimated_total_calories, nutrition_summary,
          diet_risk_tags, need_user_confirm
        ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        (
            get_current_user_id(), get_current_username(),
            data.get("meal_date", str(date.today())),
            data.get("meal_time"),
            data.get("meal_type") or "未说明",
            data.get("raw_description"),
            json_dumps(data.get("food_items_detail", [])),
            data.get("estimated_total_calories"),
            data.get("nutrition_summary"),
            json_dumps(data.get("diet_risk_tags", [])),
            data.get("need_user_confirm", 0),
        ),
    )
    return {"meal_id": rid, "saved": True}


def save_health_report(data: dict):
    """保存或更新体检报告主表记录（UPSERT）。

    同 exam_date + 同一用户只保留一份报告：
      - 未存在 → INSERT 新记录
      - 已存在 → UPDATE 已有记录

    Args:
        data: 体检报告数据，必须包含 exam_date 和 parsed_text。
              可选：report_type、structured_summary、abnormal_items、doctor_conclusion、file_type、file_url

    Returns:
        dict: {"report_id": int, "action": "insert"/"update", "saved": True}
    """
    uid = get_current_user_id()
    exam_date = data.get("exam_date")
    if not exam_date:
        return {"saved": False, "error": "exam_date 是必填字段，请提供体检日期。"
                "如果用户没有说明体检日期，请先追问用户再保存。"}

    existing = query_one(
        "SELECT report_id FROM health_reports WHERE user_id=%s AND exam_date=%s LIMIT 1",
        (uid, exam_date),
    )
    if existing:
        rid = existing["report_id"]
        execute(
            """
            UPDATE health_reports
            SET report_type=%s, file_type=%s, file_url=%s, parsed_text=%s,
                structured_summary=%s, abnormal_items=%s, doctor_conclusion=%s
            WHERE report_id=%s
            """,
            (
                data.get("report_type", "文字体检报告"),
                data.get("file_type", "text"),
                data.get("file_url"),
                data.get("parsed_text", ""),
                data.get("structured_summary", ""),
                data.get("abnormal_items", ""),
                data.get("doctor_conclusion", ""),
                rid,
            ),
        )
        return {"report_id": rid, "action": "update", "saved": True}
    else:
        rid = execute(
            """
            INSERT INTO health_reports(user_id,username,exam_date,report_type,file_type,file_url,parsed_text,structured_summary,abnormal_items,doctor_conclusion)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                uid, get_current_username(),
                exam_date,
                data.get("report_type", "文字体检报告"),
                data.get("file_type", "text"),
                data.get("file_url"),
                data.get("parsed_text", ""),
                data.get("structured_summary", ""),
                data.get("abnormal_items", ""),
                data.get("doctor_conclusion", ""),
            ),
        )
        return {"report_id": rid, "action": "insert", "saved": True}


def save_health_indicator_details(data: dict):
    """批量保存/更新体检报告的指标明细（UPSERT by report_id + indicator_name）。

    对每个指标：
      - 同一报告下不存在该指标名 → INSERT
      - 已存在 → UPDATE 数值、单位、范围、异常判断

    Args:
        data: 必须包含 report_id、exam_date 和 indicators 列表。
              indicators 每项含：indicator_name、indicator_value、indicator_unit、
              reference_range、is_abnormal、abnormal_direction

    Returns:
        dict: {"saved": True, "count": 总处理条数, "inserted": 新插入条数, "updated": 更新条数}
    """
    report_id = data.get("report_id")
    exam_date = data.get("exam_date") or str(date.today())
    uid = get_current_user_id()
    inserted = 0
    updated = 0
    for i in data.get("indicators", []):
        name = i.get("indicator_name")
        if not name:
            continue
        existing = query_one(
            "SELECT indicator_id FROM health_indicator_details WHERE report_id=%s AND indicator_name=%s AND user_id=%s LIMIT 1",
            (report_id, name, uid),
        )
        if existing:
            execute(
                """
                UPDATE health_indicator_details
                SET indicator_value=%s, indicator_unit=%s, reference_range=%s,
                    is_abnormal=%s, abnormal_direction=%s, exam_date=%s
                WHERE indicator_id=%s
                """,
                (
                    i.get("indicator_value"),
                    i.get("indicator_unit"),
                    i.get("reference_range"),
                    i.get("is_abnormal"),
                    i.get("abnormal_direction"),
                    exam_date,
                    existing["indicator_id"],
                ),
            )
            updated += 1
        else:
            execute(
                """
                INSERT INTO health_indicator_details(report_id,user_id,indicator_name,indicator_value,indicator_unit,reference_range,is_abnormal,abnormal_direction,exam_date)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    report_id, uid,
                    name, i.get("indicator_value"),
                    i.get("indicator_unit"), i.get("reference_range"),
                    i.get("is_abnormal"), i.get("abnormal_direction"),
                    exam_date,
                ),
            )
            inserted += 1
    return {"saved": True, "count": inserted + updated, "inserted": inserted, "updated": updated}


def save_health_event(data: dict):
    """保存一条或多条健康事件（病史、过敏史、家族史、风险提示等）。

    支持两种模式：
      - 单条：data 直接包含 event_type、event_name 等字段
      - 批量：data.events 为事件字典列表，一次写入多条

    Args:
        data: 事件数据字典，或包含 events 列表的字典

    Returns:
        dict: {"saved": True, "count": 保存条数, "event_ids": [id列表]}
    """
    events = data.get("events") or [data]
    ids = []
    for ev in events:
        rid = execute(
            """
            INSERT INTO health_events(user_id,event_type,event_name,event_date,status,severity,description,source)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                get_current_user_id(),
                ev.get("event_type", "健康事件"),
                ev.get("event_name"),
                ev.get("event_date"),
                ev.get("status"),
                ev.get("severity"),
                ev.get("description"),
                "text",
            ),
        )
        ids.append(rid)
    return {"saved": True, "count": len(ids), "event_ids": ids}


def save_medication_record(data: dict):
    """保存用药或补剂记录。
    
    Args:
        data: 用药数据，包含 medicine_name、type、dosage、frequency 等
    
    Returns:
        dict: {"medication_id": int, "saved": True}
    """
    rid = execute(
        """
        INSERT INTO medication_records(user_id,medicine_name,medicine_type,dosage,frequency,start_date,end_date,reason,notes)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        (
            get_current_user_id(),
            data.get("medicine_name"), data.get("medicine_type"),
            data.get("dosage"), data.get("frequency"),
            data.get("start_date"), data.get("end_date"),
            data.get("reason"), data.get("notes"),
        ),
    )
    return {"medication_id": rid, "saved": True}


def save_exercise_record(data: dict):
    """保存运动记录，并自动估算消耗热量。
    
    Args:
        data: 运动数据，包含 exercise_type、duration_minutes、intensity 等
    
    Returns:
        dict: {"exercise_id": int, "saved": True, "estimated_calories": int}
    """
    calories = data.get("estimated_calories") or estimate_exercise_calories_value(
        data.get("exercise_type", "快走"),
        int(data.get("duration_minutes") or 20),
        95,  # 默认体重 95kg
        data.get("intensity", "中"),
    )
    rid = execute(
        """
        INSERT INTO exercise_records(user_id,exercise_time,exercise_type,duration_minutes,intensity,estimated_calories,raw_description)
        VALUES(%s,NOW(),%s,%s,%s,%s,%s)
        """,
        (
            get_current_user_id(),
            data.get("exercise_type"),
            data.get("duration_minutes"),
            data.get("intensity"),
            calories,
            data.get("raw_description"),
        ),
    )
    return {"exercise_id": rid, "saved": True, "estimated_calories": calories}


def update_lifestyle_habit(data: dict):
    """更新用户的生活习惯信息（只更新提供的字段）。
    
    采用动态 SQL 构建：只更新 data 中包含的字段，其他保持不变。
    
    支持更新的字段：
      smoking, drinking, sleep_quality, staying_up_late,
      exercise_habit, diet_preference, work_pressure, sedentary, water_drinking
    
    Args:
        data: 要更新的字段和值的字典
    
    Returns:
        dict: {"updated": True/False, "message": 提示信息}
    """
    sets = []
    params = []
    for key in [
        "smoking", "drinking", "sleep_quality", "staying_up_late",
        "exercise_habit", "diet_preference", "work_pressure",
        "sedentary", "water_drinking",
    ]:
        if key in data:
            sets.append(f"{key}=%s")
            params.append(data[key])
    if not sets:
        return {"updated": False, "message": "没有可更新字段"}
    params.append(get_current_user_id())
    execute(
        f"UPDATE lifestyle_habits SET {', '.join(sets)}, updated_at=NOW() WHERE user_id=%s ORDER BY habit_id DESC LIMIT 1",
        tuple(params),
    )
    return {"updated": True}


# ============================================================================
#  删除工具（均支持列表参数，一次删除多条）
# ============================================================================

def delete_basic_indicator(record_ids: list[int]):
    """批量删除基础指标记录。

    Args:
        record_ids: 要删除的指标记录 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "record_ids": 成功删除的 ID 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("record_id", record_ids)
    rows = execute(
        f"DELETE FROM basic_indicator_records WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "record_ids": record_ids}


def delete_meal_record(meal_ids: list[int]):
    """批量删除饮食记录。

    Args:
        meal_ids: 要删除的饮食记录 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "meal_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("meal_id", meal_ids)
    rows = execute(
        f"DELETE FROM meal_records WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "meal_ids": meal_ids}


def delete_health_report(report_ids: list[int]):
    """批量删除体检报告及其下的所有指标明细（级联删除）。

    每份报告会先删除其关联的 health_indicator_details，再删主表记录。

    Args:
        report_ids: 要删除的体检报告 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除报告数, "indicator_count": 级联删除的指标总条数, "report_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("report_id", report_ids)
    indicator_count = execute(
        f"DELETE FROM health_indicator_details WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    rows = execute(
        f"DELETE FROM health_reports WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "indicator_count": indicator_count, "report_ids": report_ids}


def delete_health_indicator_detail(indicator_ids: list[int]):
    """批量删除体检报告指标明细记录。

    Args:
        indicator_ids: 要删除的指标明细 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "indicator_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("indicator_id", indicator_ids)
    rows = execute(
        f"DELETE FROM health_indicator_details WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "indicator_ids": indicator_ids}


def delete_health_event(event_ids: list[int]):
    """批量删除健康事件记录（病史、过敏史、家族史等）。

    Args:
        event_ids: 要删除的事件记录 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "event_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("event_id", event_ids)
    rows = execute(
        f"DELETE FROM health_events WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "event_ids": event_ids}


def delete_medication_record(medication_ids: list[int]):
    """批量删除用药或补剂记录。

    Args:
        medication_ids: 要删除的用药记录 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "medication_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("medication_id", medication_ids)
    rows = execute(
        f"DELETE FROM medication_records WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "medication_ids": medication_ids}


def delete_exercise_record(exercise_ids: list[int]):
    """批量删除运动记录。

    Args:
        exercise_ids: 要删除的运动记录 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "exercise_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("exercise_id", exercise_ids)
    rows = execute(
        f"DELETE FROM exercise_records WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "exercise_ids": exercise_ids}


def delete_lifestyle_habit(habit_ids: list[int]):
    """批量删除生活习惯记录。

    Args:
        habit_ids: 要删除的生活习惯记录 ID 列表

    Returns:
        dict: {"deleted": True, "count": 删除条数, "habit_ids": 列表}
    """
    uid = get_current_user_id()
    clause, params = _in_clause("habit_id", habit_ids)
    rows = execute(
        f"DELETE FROM lifestyle_habits WHERE {clause} AND user_id=%s",
        (*params, uid),
    )
    return {"deleted": rows > 0, "count": rows, "habit_ids": habit_ids}


# ============================================================================
#  查询工具
# ============================================================================

def query_basic_indicators(date_range: str | None = None, limit: int = 20):
    """查询用户的基础指标记录（体重、血压、血糖等）。
    
    支持按日期范围筛选，使用 _parse_date_range 解析用户表达的日期。
    
    Args:
        date_range: 日期范围描述，如 "最近三个月"，为 None 时返回所有
        limit: 返回记录条数上限
    
    Returns:
        list[dict]: 基础指标记录列表
    """
    start, end = _parse_date_range(date_range)
    if start:
        return query(
            "SELECT * FROM basic_indicator_records WHERE user_id=%s AND record_time BETWEEN %s AND %s ORDER BY record_time",
            (get_current_user_id(), start, end),
        )
    return query(
        "SELECT * FROM basic_indicator_records WHERE user_id=%s ORDER BY record_time DESC LIMIT %s",
        (get_current_user_id(), int(limit)),
    )


def query_health_reports(date_range: str | None = None, limit: int = 10):
    """查询体检报告。
    
    Args:
        date_range: 日期范围描述
        limit: 返回条数上限
    
    Returns:
        list[dict]: 体检报告列表
    """
    start, end = _parse_date_range(date_range)
    if start:
        return query(
            "SELECT * FROM health_reports WHERE user_id=%s AND exam_date BETWEEN %s AND %s ORDER BY exam_date",
            (get_current_user_id(), start, end),
        )
    return query(
        "SELECT * FROM health_reports WHERE user_id=%s ORDER BY exam_date DESC LIMIT %s",
        (get_current_user_id(), int(limit)),
    )


def query_indicator_history(
    indicator_name: str | None = None,
    indicator_names: list[str] | None = None,
    report_ids: list[int] | None = None,
    date_range: str | None = None,
):
    """查询一个或多个体检指标的历史记录（跨多次体检的同一指标趋势）。

    使用 LIKE 模糊匹配，支持部分指标名查询。
    查询结果已经包含 is_abnormal 和 abnormal_direction，分析阶段不要再次调用异常判断工具。

    Args:
        indicator_name: 单个指标名称（兼容旧参数），如 "尿酸"
        indicator_names: 多个指标名称列表，如 ["空腹血糖", "甘油三酯", "尿酸", "ALT"]
        report_ids: 限定体检报告 ID 列表，如 [12, 13]，不传则查所有报告
        date_range: 日期范围描述

    Returns:
        单指标时返回 list[dict]；多指标时返回 {指标名: list[dict]}
    """
    start, end = _parse_date_range(date_range)
    names = indicator_names or ([indicator_name] if indicator_name else [])
    names = [name for name in names if name and isinstance(name, str)]
    if not names and not report_ids:
        return {}

    if report_ids:
        clause, rparams = _in_clause("h.report_id", report_ids)
        # 按报告 ID 查询
        if names:
            normalized_names = [_normalize_indicator_name(name) for name in names]
            conditions = " OR ".join(["h.indicator_name LIKE %s" for _ in normalized_names])
            params: list[Any] = [get_current_user_id(), *rparams]
            params.extend([f"%{name}%" for name in normalized_names])
            sql = f"SELECT h.* FROM health_indicator_details h WHERE h.user_id=%s AND {clause} AND ({conditions})"
        else:
            params = [get_current_user_id(), *rparams]
            sql = f"SELECT h.* FROM health_indicator_details h WHERE h.user_id=%s AND {clause}"
        if start:
            sql += " AND h.exam_date BETWEEN %s AND %s"
            params.extend([start, end])
        sql += " ORDER BY h.indicator_name, h.exam_date"
        rows = query(sql, tuple(params))
        if indicator_names:
            grouped = {name: [] for name in names}
            for row in rows:
                matched = False
                for original_name, normalized_name in zip(names, normalized_names):
                    if normalized_name in row.get("indicator_name", ""):
                        grouped[original_name].append(row)
                        matched = True
                if not matched:
                    grouped.setdefault(row.get("indicator_name", "未知指标"), []).append(row)
            missing = [name for name in names if not grouped.get(name)]
            if missing:
                grouped["_missing_indicators"] = missing
                grouped["_note"] = "这些指标在指定体检报告中未找到匹配记录。"
            return grouped
        return rows

    # 无 report_ids，走原有逻辑
    normalized_names = [_normalize_indicator_name(name) for name in names]
    conditions = " OR ".join(["indicator_name LIKE %s" for _ in normalized_names])
    params: list[Any] = [get_current_user_id()]
    params.extend([f"%{name}%" for name in normalized_names])
    sql = f"SELECT * FROM health_indicator_details WHERE user_id=%s AND ({conditions})"
    if start:
        sql += " AND exam_date BETWEEN %s AND %s"
        params.extend([start, end])
    sql += " ORDER BY indicator_name, exam_date"
    rows = query(sql, tuple(params))

    if indicator_names:
        grouped = {name: [] for name in names}
        for row in rows:
            matched = False
            for original_name, normalized_name in zip(names, normalized_names):
                if normalized_name in row.get("indicator_name", ""):
                    grouped[original_name].append(row)
                    matched = True
            if not matched:
                grouped.setdefault(row.get("indicator_name", "未知指标"), []).append(row)
        missing = [name for name in names if not grouped.get(name)]
        if missing:
            grouped["_missing_indicators"] = missing
            grouped["_note"] = "这些指标在当前 mock 体检指标明细表中没有匹配记录，可能是数据库未录入或指标名称不同。"
        return grouped
    return rows


def query_meal_records(date_range: str | None = None, limit: int = 20):
    """查询用户的饮食记录。
    
    Args:
        date_range: 日期范围描述
        limit: 返回条数上限
    
    Returns:
        list[dict]: 饮食记录列表
    """
    start, end = _parse_date_range(date_range)
    if start:
        return query(
            "SELECT * FROM meal_records WHERE user_id=%s AND meal_date BETWEEN %s AND %s ORDER BY meal_date, meal_time",
            (get_current_user_id(), start, end),
        )
    return query(
        "SELECT * FROM meal_records WHERE user_id=%s ORDER BY meal_date DESC, meal_time DESC LIMIT %s",
        (get_current_user_id(), int(limit)),
    )


def query_health_events(event_types: list[str] | None = None):
    """查询健康事件（病史、过敏史、家族史等），支持按多种类型筛选。
    
    Args:
        event_types: 事件类型列表（模糊匹配），如 ["既往病史", "过敏史"]，为 None 时返回所有
    
    Returns:
        list[dict]: 健康事件列表
    """
    if event_types:
        clause, params = _in_clause("event_type", event_types)
        like_clause = " OR ".join([f"event_type LIKE %s" for _ in event_types])
        return query(
            f"SELECT * FROM health_events WHERE user_id=%s AND ({like_clause}) ORDER BY created_at DESC",
            (get_current_user_id(), *[f"%{t}%" for t in event_types]),
        )
    return query(
        "SELECT * FROM health_events WHERE user_id=%s ORDER BY created_at DESC",
        (get_current_user_id(),),
    )


def query_medication_records(medication_ids: list[int] | None = None):
    """查询用药和补剂记录，支持按 ID 列表精准查询。

    Args:
        medication_ids: 用药记录 ID 列表，为 None 时返回所有

    Returns:
        list[dict]: 用药记录列表
    """
    if medication_ids:
        clause, params = _in_clause("medication_id", medication_ids)
        return query(
            f"SELECT * FROM medication_records WHERE user_id=%s AND {clause} ORDER BY created_at DESC",
            (get_current_user_id(), *params),
        )
    return query(
        "SELECT * FROM medication_records WHERE user_id=%s ORDER BY created_at DESC",
        (get_current_user_id(),),
    )


def query_exercise_records(date_range: str | None = None, limit: int = 20):
    """查询运动记录。
    
    Args:
        date_range: 日期范围描述
        limit: 返回条数上限
    
    Returns:
        list[dict]: 运动记录列表
    """
    start, end = _parse_date_range(date_range)
    if start:
        return query(
            "SELECT * FROM exercise_records WHERE user_id=%s AND exercise_time BETWEEN %s AND %s ORDER BY exercise_time",
            (get_current_user_id(), start, end),
        )
    return query(
        "SELECT * FROM exercise_records WHERE user_id=%s ORDER BY exercise_time DESC LIMIT %s",
        (get_current_user_id(), int(limit)),
    )


def query_lifestyle_habit():
    """查询最新的生活习惯信息。
    
    Returns:
        dict | None: 最新一条生活习惯记录
    """
    return query_one(
        "SELECT * FROM lifestyle_habits WHERE user_id=%s ORDER BY updated_at DESC LIMIT 1",
        (get_current_user_id(),),
    )


# ============================================================================
#  外部搜索工具
# ============================================================================

def web_search(query: str):
    """使用 Tavily API 进行网络搜索，获取健康知识。

    使用模块级单例客户端，避免每次搜索创建新连接。

    Args:
        query: 搜索关键词，如 "高血压饮食建议"

    Returns:
        dict: Tavily 搜索结果（包含 answer、results 等字段）
    """
    client = _get_tavily_client()
    try:
        response = client.search(query=query, search_depth="advanced")
    except Exception as exc:
        return {
            "query": query,
            "summary": "",
            "results": [],
            "result_count": 0,
            "error": f"Tavily 搜索失败：{exc}",
        }
    results = response.get("results", []) if isinstance(response, dict) else []
    compact_results = [
        {
            "title": item.get("title"),
            "url": item.get("url"),
            "content": (item.get("content") or "")[:1200],
        }
        for item in results[:5]
    ]
    answer = response.get("answer") if isinstance(response, dict) else None
    summary = answer or "\n".join(
        [f"{item.get('title')}: {(item.get('content') or '')[:300]}" for item in compact_results]
    )
    return {
        "query": query,
        "summary": summary,
        "results": compact_results,
        "result_count": len(results),
    }


def run_terminal(command: str, shell: str = "powershell", timeout_seconds: int = 30):
    """在本地终端执行命令并返回结果。

    Windows 默认使用 PowerShell 临时脚本执行，避免 cmd.exe 与 PowerShell
    语法混用导致的失败；也支持 shell="cmd" 兼容旧命令。
    """
    started = datetime.now()
    shell = (shell or "powershell").strip().lower()
    if not command.strip():
        return {
            "stdout": "",
            "stderr": "命令为空",
            "returncode": -1,
            "timed_out": False,
            "shell": shell,
            "duration_ms": 0,
            "error_type": "empty_command",
        }
    if shell not in {"powershell", "pwsh", "cmd"}:
        return {
            "stdout": "",
            "stderr": "shell 只支持 powershell、pwsh 或 cmd",
            "returncode": -1,
            "timed_out": False,
            "shell": shell,
            "duration_ms": 0,
            "error_type": "invalid_shell",
        }

    timeout_seconds = max(1, min(int(timeout_seconds or 30), 300))
    try:
        suffix = ".bat" if shell == "cmd" else ".ps1"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix="agent_run_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                if shell == "cmd":
                    f.write("@echo off\r\n")
                    f.write("chcp 65001 > nul\r\n")
                    f.write(command)
                    f.write("\r\n")
                else:
                    f.write("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::UTF8\n")
                    f.write("$OutputEncoding = [System.Text.UTF8Encoding]::UTF8\n")
                    f.write("$ErrorActionPreference = 'Continue'\n")
                    f.write(command)
                    f.write("\n")

            if shell == "cmd":
                args = ["cmd.exe", "/c", tmp_path]
            else:
                exe = "pwsh.exe" if shell == "pwsh" else "powershell.exe"
                args = [exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", tmp_path]
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                encoding="utf-8",
                errors="replace",
                cwd=str(ROOT),
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        stdout = proc.stdout[:5000] if proc.stdout else ""
        stderr = proc.stderr[:2000] if proc.stderr else ""
        if len(proc.stdout or "") > 5000:
            stdout += "\n...（stdout 已截断至 5000 字符）"
        if len(proc.stderr or "") > 2000:
            stderr += "\n...（stderr 已截断至 2000 字符）"

        error_type = None
        if proc.returncode != 0:
            combined = f"{stdout}\n{stderr}".lower()
            if "not recognized" in combined or "不是内部或外部命令" in combined or "parsererror" in combined:
                error_type = "shell_syntax_error"
            else:
                error_type = "nonzero_exit"
        return {
            "stdout": stdout,
            "stderr": stderr,
            "returncode": proc.returncode,
            "timed_out": False,
            "shell": shell,
            "duration_ms": int((datetime.now() - started).total_seconds() * 1000),
            "error_type": error_type,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "stdout": exc.stdout[:2000] if exc.stdout else "",
            "stderr": f"命令超时（{timeout_seconds}秒）\n{exc.stderr[:1000] if exc.stderr else ''}",
            "returncode": -1,
            "timed_out": True,
            "shell": shell,
            "duration_ms": int((datetime.now() - started).total_seconds() * 1000),
            "error_type": "timeout",
        }
    except Exception as exc:
        return {
            "stdout": "",
            "stderr": f"命令执行异常: {exc}\n{traceback.format_exc()[:1000]}",
            "returncode": -1,
            "timed_out": False,
            "shell": shell,
            "duration_ms": int((datetime.now() - started).total_seconds() * 1000),
            "error_type": "exception",
        }


def create_feishu_doc(title: str, content_markdown: str = ""):
    """创建飞书 Docx 文档，并可选写入简单 Markdown 正文。"""
    return create_feishu_doc_tool(title=title, content_markdown=content_markdown)


# ============================================================================
#  工具注册表
# ============================================================================

# 工具函数字典：将函数名字符串映射到实际的 Python 函数对象
# Agent 在循环中通过工具名查找并调用对应的函数
TOOL_FUNCTIONS = {
    name: obj
    for name, obj in globals().items()
    if callable(obj)
    and name
    in {
        # 解析类
        "parse_user_health_input", "parse_meal_description",
        "parse_text_health_report", "parse_pdf_report", "parse_image_ocr",
        # 纯 OCR 提取
        "ocr_extract_text",
        # 写入类
        "save_basic_indicator", "save_health_report",
        "save_health_indicator_details", "save_meal_record",
        "save_health_event", "save_medication_record",
        "save_exercise_record", "update_lifestyle_habit",
        # 删除类
        "delete_basic_indicator", "delete_meal_record",
        "delete_health_report", "delete_health_indicator_detail",
        "delete_health_event", "delete_medication_record",
        "delete_exercise_record", "delete_lifestyle_habit",
        # 查询类
        "query_basic_indicators", "query_health_reports",
        "query_indicator_history", "query_meal_records",
        "query_health_events", "query_medication_records",
        "query_exercise_records", "query_lifestyle_habit",
        # 计算分析类
        "calculate_trend", "summarize_records", "compare_reports",
        "web_search",
        "run_terminal", "create_feishu_doc",
        "calculate_bmi", "classify_blood_pressure",
        "classify_blood_glucose", "judge_indicator_abnormal",
        "estimate_meal_nutrition", "estimate_exercise_calories",
    }
}


def schema(name, description, properties=None, required=None):
    """生成一个 OpenAI Function Calling 工具定义（JSON Schema 格式）。
    
    辅助函数，用于简化工具 Schema 的声明。
    
    Args:
        name: 工具函数名
        description: 工具的中文描述
        properties: 参数定义字典，如 {"value": {"type": "number"}}
        required: 必填参数名列表
    
    Returns:
        dict: OpenAI 兼容的工具 Schema 定义
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


# 所有工具的 OpenAI Function Calling Schema 列表
# 每个工具的 description 包含：做什么、何时用、何时不用、返回什么、注意事项
TOOL_SCHEMAS = [
    # ---- 内置特殊工具 ----
    schema("Thought",
           "记录当前推理过程，每次回复第一步必须调用。将你的思考放入 reasoning 参数。"
           "仅记录思路，不执行任何操作。",
           {"reasoning": {"type": "string"}}, ["reasoning"]),
    schema("AskFollowUp",
           "当用户信息不足、需要追问关键信息时使用。必须用 AskFollowUp 替代 content 提问。"
           "典型场景：缺少城市名无法查天气、缺少健康数据需要补充、饮食描述不完整（无餐型/分量）。"
           "每次只问最重要的一个问题，用户回答后继续任务。",
           {"question": {"type": "string"}}, ["question"]),
    schema("Finish",
           "返回最终答案给用户，调用后对话结束。必须把完整回答放入 answer 参数。"
           "未调用 Finish 前不算完成。",
           {"answer": {"type": "string"}}, ["answer"]),

    # ---- 解析工具 ----
    schema("parse_user_health_input",
           "从用户的自然语言中提取基础健康指标（身高、体重、血压、血糖、心率、腰围、体脂率）。"
           "返回的 dict 可直接传给 save_basic_indicator 保存，无需再做格式转换。"
           "典型流程：parse_user_health_input → 取返回的 data → save_basic_indicator(data)。",
           {"input": {"type": "string"}}, ["input"]),
    schema("parse_meal_description",
           "解析用户一餐的饮食描述，提取餐型、用餐时间、食物明细、热量、风险标签。"
           "返回的 dict 可直接传给 save_meal_record 保存，无需再做格式转换。"
           "典型流程：parse_meal_description → 取返回的 data → save_meal_record(data)。",
           {"text": {"type": "string"}}, ["text"]),
    schema("parse_text_health_report",
           "解析文字版体检报告，提取所有指标数值、异常判断和结论。"
           "返回的 dict 中包含 report 字段和 indicators 列表。"
           "典型流程：parse_text_health_report → 取返回的 report 信息 → save_health_report(report) → 拿 report_id → save_health_indicator_details({report_id, indicators})。"
           "用户必须提供体检日期！如果用户没有说体检日期，一定要先追问（用 AskFollowUp）再解析。"
           "务必确保每个指标都有 indicator_value（具体数值），不能只有参考范围。",
           {"text": {"type": "string"}}, ["text"]),
    schema("parse_pdf_report",
           "解析 PDF 体检报告（自动选择 PyMuPDF 文字提取或 PaddleOCR 识别）。"
           "参数 file 为 PDF 文件路径。返回 success、parsed_text、method、indicators、"
           "structured_summary、abnormal_items、doctor_conclusion。",
           {"file": {"type": "string", "description": "PDF 文件路径"}}, ["file"]),
    schema("parse_image_ocr",
           "识别图片体检报告中的文字（PaddleOCR 中文识别）。"
           "参数 image 为图片文件路径（支持 jpg/png/bmp）。返回 success、parsed_text、"
           "method、indicators、structured_summary、abnormal_items、doctor_conclusion。",
           {"image": {"type": "string", "description": "图片文件路径"}}, ["image"]),
    schema("ocr_extract_text",
           "对用户上传的文件（PDF/图片）进行 OCR 文字识别，仅返回原始完整文字，不解析指标。"
           "当用户上传了体检报告文件时，必须先调用此工具获取文字内容。"
           "参数 file_path 为文件在服务器上的路径。返回 success、text、method、file_type、error。",
           {"file_path": {"type": "string", "description": "服务器上的文件路径"}}, ["file_path"]),

    # ---- 写入工具 ----
    schema("save_basic_indicator",
           "保存用户的基础健康指标到数据库。支持身高、体重、血压、血糖、心率、腰围、体脂率。"
           "BMI 和血压/血糖等级会自动计算。写入时自动获取数据库中最新的身高（如用户只报了体重）。"
           "返回 record_id、bmi、blood_pressure_level、blood_glucose_level。",
           {"data": {"type": "object"}}, ["data"]),
    schema("save_health_report",
           "保存或更新体检报告主表。同一个 exam_date + 同一用户只保留一份报告。\n"
           "若同一天已有报告则 UPDATE，否则 INSERT。data 必须包含 exam_date（格式 YYYY-MM-DD），\n"
           "以及 report_type、parsed_text 等。返回 report_id（新插入时为新 ID，更新时为已存在的 ID）。",
           {"data": {"type": "object"}}, ["data"]),
    schema("save_health_indicator_details",
           "批量保存或更新体检报告下的指标明细。同 report_id + indicator_name 的指标会自动 UPDATE，新指标则 INSERT。"
           "data 必须包含 report_id、exam_date 和 indicators 列表，每项含 indicator_name、indicator_value、"
           "indicator_unit、reference_range、is_abnormal、abnormal_direction。返回 saved、count、action（统计 insert/update）。",
           {"data": {"type": "object"}}, ["data"]),
    schema("save_meal_record",
           "保存一条饮食记录到数据库。data 应包含 parse_meal_description 返回的所有字段。"
           "返回 meal_id。",
           {"data": {"type": "object"}}, ["data"]),
    schema("save_health_event",
           "保存一条或多条健康事件（既往病史、过敏史、家族病史、风险提示等）。"
           "单条模式下 data 直接含 event_type/event_name/event_date/status/severity/description；"
           "批量模式下 data 含 events 数组，每项结构同上。返回 saved、count、event_ids。",
           {"data": {"type": "object"}}, ["data"]),
    schema("save_medication_record",
           "保存用药或补剂记录。data 含 medicine_name、medicine_type（补剂/非处方药/处方药）、"
           "dosage、frequency、start_date、end_date、reason、notes。返回 medication_id。",
           {"data": {"type": "object"}}, ["data"]),
    schema("save_exercise_record",
           "保存运动记录并自动估算消耗热量。data 含 exercise_type、duration_minutes、intensity。"
           "返回 exercise_id 和 estimated_calories。",
           {"data": {"type": "object"}}, ["data"]),
    schema("update_lifestyle_habit",
           "更新用户的生活习惯（吸烟、饮酒、睡眠、熬夜、运动习惯、饮食偏好、工作压力、久坐、饮水）。"
           "只更新 data 中提供的字段，其他字段不变。返回 updated=true。",
           {"data": {"type": "object"}}, ["data"]),

    # ---- 删除工具 ----
    schema("delete_basic_indicator",
           "批量删除基础指标记录。需传入 record_ids 列表（从 query_basic_indicators 结果中获取）。"
           "返回 deleted、count 和 record_ids。仅删除当前用户自己的记录。",
           {"record_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的指标记录 ID 列表"}}, ["record_ids"]),
    schema("delete_meal_record",
           "批量删除饮食记录。需传入 meal_ids 列表（从 query_meal_records 结果中获取）。"
           "返回 deleted、count 和 meal_ids。",
           {"meal_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的饮食记录 ID 列表"}}, ["meal_ids"]),
    schema("delete_health_report",
           "批量删除体检报告及其下所有指标明细（级联删除）。需传入 report_ids 列表。"
           "返回 deleted、count、indicator_count（被连带删除的指标总条数）和 report_ids。"
           "注意：每份报告下的健康指标明细会一起被删除。",
           {"report_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的体检报告 ID 列表"}}, ["report_ids"]),
    schema("delete_health_indicator_detail",
           "批量删除体检报告指标明细记录。需传入 indicator_ids 列表。"
           "仅删除单条指标明细，不影响主报告。要删除整份报告请用 delete_health_report。",
           {"indicator_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的指标明细 ID 列表"}}, ["indicator_ids"]),
    schema("delete_health_event",
           "批量删除健康事件记录（病史、过敏史、家族史等）。需传入 event_ids 列表。",
           {"event_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的事件记录 ID 列表"}}, ["event_ids"]),
    schema("delete_medication_record",
           "批量删除用药或补剂记录。需传入 medication_ids 列表。",
           {"medication_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的用药记录 ID 列表"}}, ["medication_ids"]),
    schema("delete_exercise_record",
           "批量删除运动记录。需传入 exercise_ids 列表。",
           {"exercise_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的运动记录 ID 列表"}}, ["exercise_ids"]),
    schema("delete_lifestyle_habit",
           "批量删除生活习惯记录。需传入 habit_ids 列表。返回 deleted、count 和 habit_ids。",
           {"habit_ids": {"type": "array", "items": {"type": "integer"}, "description": "要删除的生活习惯记录 ID 列表"}}, ["habit_ids"]),

    # ---- 计算分析工具 ----
    schema("calculate_bmi",
           "根据身高(cm)和体重(kg)计算 BMI 值。仅在写入新数据时使用。"
           "分析时 query_basic_indicators 的结果已含 bmi 字段，直接使用，不要重复调用。",
           {"height": {"type": "number"}, "weight": {"type": "number"}},
           ["height", "weight"]),
    schema("classify_blood_pressure",
           "根据收缩压和舒张压判断血压等级（正常/正常高值/偏高/明显偏高）。仅在写入新数据时使用。"
           "分析时 query_basic_indicators 的结果已含 blood_pressure_level，直接使用。",
           {"systolic": {"type": "integer"}, "diastolic": {"type": "integer"}},
           ["systolic", "diastolic"]),
    schema("classify_blood_glucose",
           "根据血糖值(mmol/L)和类型(fasting/postprandial)判断血糖等级。仅在写入新数据时使用。"
           "分析时 query_basic_indicators 的结果已含 blood_glucose_level，直接使用。",
           {"value": {"type": "number"}, "glucose_type": {"type": "string"}},
           ["value"]),
    schema("judge_indicator_abnormal",
           "根据体检指标数值和参考范围判断是否异常。仅在写入新数据或解析报告时使用。"
           "分析时 query_indicator_history 的结果已含 is_abnormal 和 abnormal_direction，直接使用。",
           {"value": {"type": "number"}, "reference_range": {"type": "string"}},
           ["value", "reference_range"]),
    schema("estimate_meal_nutrition",
           "根据食物明细估算一餐的总热量、营养概述和饮食风险标签（高油/高糖/高盐/蔬菜不足/夜宵）。"
           "parse_meal_description 内部已自动调用，通常无需单独调用。"
           "返回 estimated_total_calories、nutrition_summary、diet_risk_tags。",
           {"food_items_detail": {"type": "array", "items": {"type": "object"}},
            "meal_type": {"type": "string"}, "meal_time": {"type": "string"}},
           ["food_items_detail"]),
    schema("estimate_exercise_calories",
           "根据运动类型、时长(分钟)、体重(kg)和强度(低/中/高)估算消耗热量。"
           "save_exercise_record 内部已自动调用，通常无需单独调用。返回 estimated_calories。",
           {"exercise_type": {"type": "string"}, "duration": {"type": "integer"},
            "weight": {"type": "number"}, "intensity": {"type": "string"}},
           ["exercise_type", "duration", "weight"]),
    schema("calculate_trend",
           "计算一组记录中某数值字段的变化趋势（上升/下降/基本稳定/数据不足）。"
           "传入查询结果列表和数值字段名。返回 start、end、delta、trend、count。",
           {"records": {"type": "array", "items": {"type": "object"}},
            "value_field": {"type": "string"}},
           ["records"]),
    schema("summarize_records",
           "统计一组记录中各饮食风险标签（高油/高糖/高盐/夜宵/蔬菜不足）的出现次数。"
           "传入查询结果列表。返回 count 和 risk_tag_counts。",
           {"records": {"type": "array", "items": {"type": "object"}}},
           ["records"]),
    schema("compare_reports",
           "对比两份体检报告中同名指标的数值变化。传入旧报告 ID(report_a_id) 和新报告 ID(report_b_id)。"
           "返回指标对比列表，每项含 indicator_name、old、new、delta、unit。",
           {"report_a_id": {"type": "integer"}, "report_b_id": {"type": "integer"}},
           ["report_a_id", "report_b_id"]),

    # ---- 查询工具 ----
    schema("query_basic_indicators",
           "查询用户的基础指标记录（体重、血压、血糖、心率、腰围、体脂率）。"
           "结果已含 bmi、blood_pressure_level、blood_glucose_level，分析时直接使用，无需再调用计算工具。"
           "支持 date_range（如'最近三个月'）和 limit 参数。",
           {"date_range": {"type": "string"}, "limit": {"type": "integer"}}),
    schema("query_health_reports",
           "查询用户的体检报告列表。返回 exam_date、report_type、abnormal_items、doctor_conclusion 等。"
           "支持 date_range 和 limit 参数。拿到报告 ID 后可用 query_indicator_history 查具体指标。",
           {"date_range": {"type": "string"}, "limit": {"type": "integer"}}),
    schema("query_indicator_history",
           "查询体检指标的历史值（跨多次体检的同一指标趋势）。"
           "可按指标名查（indicator_name/indicator_names + date_range），也可按报告 ID 查（report_ids）。"
           "结果已含 is_abnormal、abnormal_direction，直接使用。未匹配的指标放入 _missing_indicators 字段。"
           "report_ids 和 indicator_names 可组合使用，限定在指定报告中查指标。",
           {
               "indicator_name": {"type": "string"},
               "indicator_names": {"type": "array", "items": {"type": "string"}},
               "report_ids": {"type": "array", "items": {"type": "integer"}, "description": "限定的体检报告 ID 列表，如 [12, 13]"},
               "date_range": {"type": "string"},
           }),
    schema("query_meal_records",
           "查询用户的饮食记录。结果已含 estimated_total_calories、nutrition_summary、diet_risk_tags。"
           "支持 date_range 和 limit 参数。",
           {"date_range": {"type": "string"}, "limit": {"type": "integer"}}),
    schema("query_health_events",
           "查询健康事件（既往病史、过敏史、家族病史、风险提示等）。可选 event_types 列表按多种类型筛选（模糊匹配）。",
           {"event_types": {"type": "array", "items": {"type": "string"}, "description": "事件类型列表，如 [\"既往病史\", \"过敏史\"]"}}),
    schema("query_medication_records",
           "查询用户的用药和补剂记录。可选 medication_ids 列表精准查询指定记录。"
           "返回 medicine_name、type、dosage、frequency、start_date、reason 等。",
           {"medication_ids": {"type": "array", "items": {"type": "integer"}, "description": "用药记录 ID 列表，不传则返回全部"}}),
    schema("query_exercise_records",
           "查询用户的运动记录。结果已含 estimated_calories，直接使用。支持 date_range 和 limit。",
           {"date_range": {"type": "string"}, "limit": {"type": "integer"}}),
    schema("query_lifestyle_habit",
           "查询用户最新的长期生活习惯（吸烟、饮酒、睡眠、运动、饮食偏好、工作压力等）。"),

    # ---- 外部搜索工具 ----
    schema("web_search",
           "使用 Tavily 搜索外部健康知识（非用户个人数据库中的信息）。"
           "返回 summary、results（前5条，含 title/url/content）、result_count。"
           "如果 result_count=0 或有 error，请换关键词重搜，或说明搜索失败。",
           {"query": {"type": "string"}}, ["query"]),

    # ---- 飞书工具 ----
    schema("create_feishu_doc",
           "创建飞书 Docx 文档，并可选写入简单 Markdown 正文。"
           "当用户要求创建飞书文档、生成飞书文档链接、把内容写入飞书文档时，优先使用本工具，不要用 run_terminal 拼 curl 或 PowerShell。"
           "返回 success、document_id、url、content_status；如果失败会返回 stage、error、retryable。"
           "如果提示缺少凭证，需要让用户配置 FEISHU_APP_ID / FEISHU_APP_SECRET 或 config.py，不要重复盲目重试。",
           {
               "title": {"type": "string", "description": "文档标题"},
               "content_markdown": {"type": "string", "description": "可选正文，使用普通 Markdown 文本"},
           },
           ["title"]),

    # ---- 终端命令工具 ----
    schema("run_terminal",
           "在 Windows 终端执行任意命令，默认使用 PowerShell，30 秒超时。"
           "支持 shell=powershell/pwsh/cmd；复杂逻辑优先创建 .ps1 或 .py 脚本。"
           "不要使用 Linux 的反斜杠续行；飞书文档创建必须优先用 create_feishu_doc，不要用本工具拼 curl。"
           "返回 stdout（5000 字符）、stderr、returncode、timed_out、shell、duration_ms、error_type。",
           {
               "command": {"type": "string"},
               "shell": {"type": "string", "enum": ["powershell", "pwsh", "cmd"]},
               "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
           }, ["command"]),
]
