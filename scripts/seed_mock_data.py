"""
seed_mock_data.py — 模拟数据生成脚本
======================================
用于初始化数据库结构并填充模拟健康数据，方便开发和演示。

运行方式：
    python seed_mock_data.py

生成的数据以用户"张伟"（男，1992年出生）为中心，包含：
  - 基础指标: 2026-03 ~ 2026-06 期间 10 次体重、血压、血糖记录
  - 生活习惯: 10 条吸烟、饮酒、睡眠、运动等习惯记录
  - 体检报告: 2025-06 ~ 2026-06 期间 10 份体检报告
  - 指标明细: 每份报告 10 个指标（尿酸、血脂、肝功能等）
  - 饮食记录: 10 条不同日期和餐型的饮食记录
  - 健康事件: 10 条病史、风险提示、过敏史等
  - 用药记录: 10 条药物和补剂记录
  - 运动记录: 10 条不同日期和类型的运动记录
"""

import json
import os
import sys
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import health_agent.config as config
from health_agent.core.database import execute, executemany, query_one, run_sql_script
from health_agent.tools.definitions import (
    calculate_bmi_value,
    classify_blood_glucose_value,
    classify_blood_pressure_value,
    estimate_exercise_calories_value,
    estimate_meal_nutrition_value,
    judge_indicator_abnormal_value,
)


def seed():
    """主函数：建表并填充所有模拟数据。

    执行顺序：
      1. 执行 schema.sql 创建数据库和所有表
      2. 插入用户基础信息
      3. 插入基础指标记录（10条，时间跨3个月，模拟体重上升趋势）
      4. 插入生活习惯记录（模拟逐渐变差的生活习惯）
      5. 插入体检报告及指标明细（10份报告，模拟指标逐年恶化）
      6. 插入饮食记录（10条，多含高油高盐食物）
      7. 插入健康事件（病史、家族史、过敏史等）
      8. 插入用药记录（补剂和非处方药）
      9. 插入运动记录（10条不同运动类型）
      10. 打印各表行数统计
    """

    # ---- 步骤 1: 建表 ----
    run_sql_script(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "schema.sql"))

    # ---- 步骤 2: 创建用户 ----
    execute(
        "INSERT INTO users(user_id, username, gender, birth_year) VALUES(%s,%s,%s,%s)",
        (config.DEFAULT_USER_ID, "张伟", "男", 1992),
    )

    # ---- 步骤 3: 基础指标记录（模拟近三个月的变化趋势）----
    # 数据趋势：体重从 92kg 逐渐升到 95.4kg，血压和血糖总体升高
    base = date(2026, 3, 1)
    indicator_rows = []
    weights = [92.0, 92.8, 93.1, 94.0, 94.5, 95.2, 95.0, 95.6, 96.0, 95.4]
    bps = [(132, 86), (136, 88), (138, 90), (142, 92), (135, 87), (145, 94), (139, 89), (141, 91), (146, 95), (138, 88)]
    glucose = [5.8, 6.0, 6.2, 6.4, 5.9, 6.5, 6.1, 6.3, 6.6, 6.2]
    # 生成 10 条基础指标记录，逐条计算 BMI、血压等级、血糖等级
    for i in range(10):
        # 每条记录间隔约 10 天，模拟早 8 点的测量时间
        record_time = datetime.combine(
            base + timedelta(days=i * 10), datetime.min.time()
        ).replace(hour=8, minute=10)
        sys, dia = bps[i]
        weight = weights[i]
        bmi = calculate_bmi_value(175, weight)  # 假设身高 175cm
        indicator_rows.append(
            (
                1, "张伟", record_time, 175, weight, bmi, sys, dia,
                classify_blood_pressure_value(sys, dia),
                glucose[i], None,
                classify_blood_glucose_value(glucose[i], "fasting"),
                78 + i % 5, 102 + i % 4, 31.5 + i * 0.2,  # 心率、腰围、体脂率逐渐变化
                "mock",
                f"第{i+1}次mock基础指标：体重{weight}kg，血压{sys}/{dia}，空腹血糖{glucose[i]}",
            )
        )
    executemany(
        """
        INSERT INTO basic_indicator_records(
          user_id, username, record_time, height, weight, bmi, systolic_blood_pressure,
          diastolic_blood_pressure, blood_pressure_level, fasting_blood_glucose,
          postprandial_blood_glucose, blood_glucose_level, heart_rate, waistline,
          body_fat_rate, data_source, raw_text
        ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        indicator_rows,
    )

    # ---- 步骤 4: 生活习惯（模拟用户逐渐变差的生活习惯变化）----
    execute(
        """
        INSERT INTO lifestyle_habits(
          user_id, smoking, drinking, sleep_quality, staying_up_late, exercise_habit,
          diet_preference, work_pressure, sedentary, water_drinking
        ) VALUES
        (1,'否','偶尔，每周1-2次','一般，偶尔失眠','经常','运动不足，每周少于2次',
        '爱外卖、重油重盐、爱奶茶、偶尔夜宵','高','经常久坐，每天8小时以上','偏少')
        """
    )
    # 生成后续 9 条生活习惯变化记录（睡眠质量变差、熬夜更频繁）
    for i in range(9):
        execute(
            """
            INSERT INTO lifestyle_habits(
              user_id, smoking, drinking, sleep_quality, staying_up_late, exercise_habit,
              diet_preference, work_pressure, sedentary, water_drinking, updated_at
            ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                1, "否", "偶尔" if i % 2 else "较少", "一般" if i < 5 else "差",
                "经常" if i > 4 else "偶尔", "运动不足", "重口味、爱甜饮",
                "中高", "经常", "偏少", datetime(2026, 3, 1) + timedelta(days=i * 10),
            ),
        )

    # ---- 步骤 5: 体检报告和指标明细 ----
    # 模拟 10 份横跨一年的体检报告（2025-06 到 2026-06）
    report_dates = [
        date(2025, 6, 1), date(2025, 7, 1), date(2025, 8, 1),
        date(2025, 9, 1), date(2025, 10, 1), date(2025, 11, 1),
        date(2025, 12, 1), date(2026, 1, 1), date(2026, 3, 1),
        date(2026, 6, 1),
    ]
    report_ids = []  # 存储 (report_id, exam_date, idx) 元组
    for idx, exam_date in enumerate(report_dates):
        report_id = execute(
            """
            INSERT INTO health_reports(
              user_id, username, exam_date, report_type, file_type, parsed_text,
              structured_summary, abnormal_items, doctor_conclusion
            ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                1, "张伟", exam_date, "年度/季度体检", "text",
                f"文字版体检报告：BMI偏高，脂肪肝，尿酸{450+idx*12}，甘油三酯{2.0+idx*0.15:.2f}，ALT {48+idx*3}",
                "肥胖相关风险较明显，血脂、尿酸、肝功能需关注。",
                "脂肪肝；尿酸偏高；甘油三酯偏高；ALT偏高",
                "建议控制体重、减少高油高糖饮食、增加运动，必要时复查。",
            ),
        )
        report_ids.append((report_id, exam_date, idx))

    # 每份报告的指标明细定义：(指标名, 基准值, 单位, 参考范围)
    # 模拟指标逐年恶化的趋势（尿酸、甘油三酯、ALT 每年升高）
    indicator_defs = [
        ("尿酸", 450, "μmol/L", "208-428"),
        ("甘油三酯", 2.0, "mmol/L", "0-1.7"),
        ("ALT", 48, "U/L", "0-40"),
        ("空腹血糖", 5.9, "mmol/L", "3.9-6.1"),
        ("总胆固醇", 5.3, "mmol/L", "0-5.2"),
        ("HDL-C", 0.92, "mmol/L", "1.0-1.55"),     # 有益的胆固醇，偏低
        ("LDL-C", 3.6, "mmol/L", "0-3.4"),          # 有害的胆固醇，偏高
        ("AST", 36, "U/L", "0-40"),
        ("肌酐", 83, "μmol/L", "57-97"),
        ("BMI", 30.1, "kg/m2", "18.5-24"),
    ]
    detail_rows = []
    for report_id, exam_date, idx in report_ids:
        for name, base_value, unit, ref in indicator_defs:
            # 模拟指标逐年升高：尿酸每年 +12，甘油三酯 +0.15，ALT +3，其他 +0.08
            value = base_value + idx * (
                12 if name == "尿酸"
                else 0.15 if name == "甘油三酯"
                else 3 if name == "ALT"
                else 0.08
            )
            abnormal = judge_indicator_abnormal_value(value, ref)
            detail_rows.append((report_id, 1, name, value, unit, ref, abnormal["is_abnormal"], abnormal["abnormal_direction"], exam_date))
    executemany(
        """
        INSERT INTO health_indicator_details(
          report_id, user_id, indicator_name, indicator_value, indicator_unit,
          reference_range, is_abnormal, abnormal_direction, exam_date
        ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        detail_rows,
    )

    # ---- 步骤 6: 饮食记录（模拟不健康的饮食习惯）----
    # 格式: (日期, 时间, 餐型, 原始描述, [(食物名, 分量), ...])
    meals = [
        ("2026-05-20", "08:20", "早餐", "两个肉包、一杯甜豆浆", [("肉包", "200g"), ("甜豆浆", "350ml")]),
        ("2026-05-21", "12:30", "午餐", "黄焖鸡米饭，加了一瓶可乐", [("黄焖鸡", "300g"), ("米饭", "200g"), ("可乐", "500ml")]),
        ("2026-05-22", "22:40", "夜宵", "火锅，肥牛、丸子、宽粉，还喝了啤酒", [("火锅肥牛", "200g"), ("丸子", "150g"), ("宽粉", "150g"), ("啤酒", "500ml")]),
        ("2026-05-24", "19:50", "晚餐", "炸鸡汉堡套餐和奶茶", [("炸鸡汉堡", "250g"), ("薯条", "120g"), ("奶茶", "500ml")]),
        ("2026-05-26", "12:10", "午餐", "红烧肉盖饭，青菜比较少", [("红烧肉", "180g"), ("米饭", "220g"), ("青菜", "50g")]),
        ("2026-05-28", "21:30", "晚餐", "烧烤，羊肉串、烤翅、烤面筋", [("羊肉串", "180g"), ("烤翅", "120g"), ("烤面筋", "100g")]),
        ("2026-05-30", "08:40", "早餐", "油条两根，豆腐脑一碗", [("油条", "160g"), ("豆腐脑", "300g")]),
        ("2026-06-01", "13:00", "午餐", "麻辣香锅和米饭", [("麻辣香锅", "350g"), ("米饭", "180g")]),
        ("2026-06-03", "18:40", "晚餐", "鸡胸肉沙拉，一小碗米饭", [("鸡胸肉沙拉", "300g"), ("米饭", "100g")]),
        ("2026-06-05", "23:15", "夜宵", "泡面加火腿肠", [("泡面", "120g"), ("火腿肠", "80g")]),
    ]
    # 逐条插入饮食记录（自动计算营养和热量）
    for d, t, meal_type, raw, items in meals:
        detail = [{"food_name": n, "estimated_weight": w, "estimate_basis": "mock数据，按常见份量估算"} for n, w in items]
        nutrition = estimate_meal_nutrition_value(detail, meal_type, t)
        execute(
            """
            INSERT INTO meal_records(
              user_id, username, meal_date, meal_time, meal_type, raw_description,
              food_items_detail, estimated_total_calories, nutrition_summary,
              diet_risk_tags, need_user_confirm
            ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (1, "张伟", d, t, meal_type, raw, json.dumps(detail, ensure_ascii=False),
             nutrition["estimated_total_calories"], nutrition["nutrition_summary"],
             json.dumps(nutrition["diet_risk_tags"], ensure_ascii=False), 0),
        )

    # ---- 步骤 7: 健康事件（病史/过敏史/家族史/风险提示）----
    # 格式: (事件类型, 事件名, 日期, 状态, 严重程度, 描述)
    events = [
        ("既往病史", "脂肪肝", "2025-06-01", "长期存在", "中等", "体检提示脂肪肝"),
        ("既往病史", "慢性胃炎", "2024-04-12", "偶尔复发", "轻中度", "饥饿或熬夜后胃不适"),
        ("风险提示", "高尿酸风险", "2025-09-01", "持续观察", "中等", "尿酸多次偏高，无明确痛风发作"),
        ("家族病史", "高血压", None, "长期存在", "中等", "父亲有高血压"),
        ("过敏史", "青霉素过敏", None, "长期存在", "严重", "小时候出现皮疹"),
        ("既往病史", "肥胖", "2025-06-01", "长期存在", "中等", "BMI长期大于30"),
        ("健康事件", "熬夜后头晕", "2026-04-10", "已缓解", "轻微", "连续熬夜后出现"),
        ("健康事件", "膝盖不适", "2026-05-02", "偶尔", "轻微", "跑步后膝盖酸"),
        ("家族病史", "2型糖尿病", None, "风险关注", "中等", "母亲血糖偏高"),
        ("既往病史", "过敏性鼻炎", "2020-03-01", "季节性", "轻微", "春季明显"),
    ]
    executemany(
        """
        INSERT INTO health_events(user_id,event_type,event_name,event_date,status,severity,description,source)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        [(1, *row, "mock") for row in events],
    )

    # ---- 步骤 8: 用药和补剂记录 ----
    # 格式: (药品名, 类型, 剂量, 频率, 开始日期, 结束日期, 原因, 备注)
    meds = [
        ("鱼油", "补剂", "1粒", "每天一次", "2026-01-01", None, "辅助血脂管理", "自行购买"),
        ("维生素D", "补剂", "1000IU", "每天一次", "2026-02-01", None, "补充营养", "自行购买"),
        ("益生菌", "补剂", "1袋", "偶尔", "2026-03-01", None, "胃肠调理", "自行购买"),
        ("奥美拉唑", "非处方药", "20mg", "胃不舒服时", "2025-10-01", None, "胃炎不适", "按需使用"),
        ("氯雷他定", "非处方药", "10mg", "过敏时", "2024-03-01", None, "鼻炎", "按需使用"),
        ("复合维生素", "补剂", "1片", "每周3次", "2026-04-01", None, "补充营养", "自行购买"),
        ("蛋白粉", "补剂", "25g", "运动后", "2026-05-01", None, "补充蛋白", "使用频率低"),
        ("布洛芬", "非处方药", "200mg", "疼痛时", "2025-01-01", None, "头痛或膝盖不适", "按需使用"),
        ("蒙脱石散", "非处方药", "1袋", "腹泻时", "2025-08-01", None, "胃肠不适", "按需使用"),
        ("无长期处方降压药", "记录", "无", "无", "2026-06-01", None, "血压偏高但未规范用药", "mock记录"),
    ]
    executemany(
        """
        INSERT INTO medication_records(user_id,medicine_name,medicine_type,dosage,frequency,start_date,end_date,reason,notes)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        [(1, *row) for row in meds],
    )

    # ---- 步骤 9: 运动记录 ----
    # 格式: (时间, 类型, 时长分钟, 强度)
    exercises = [
        ("2026-05-20 20:00:00", "快走", 25, "低"),
        ("2026-05-22 19:30:00", "快走", 20, "低"),
        ("2026-05-24 18:30:00", "力量训练", 35, "中"),
        ("2026-05-26 21:00:00", "散步", 15, "低"),
        ("2026-05-28 20:00:00", "快走", 30, "低"),
        ("2026-05-30 10:00:00", "游泳", 40, "中"),
        ("2026-06-01 20:30:00", "散步", 20, "低"),
        ("2026-06-03 19:00:00", "力量训练", 30, "中"),
        ("2026-06-05 21:20:00", "快走", 25, "低"),
        ("2026-06-07 18:00:00", "跑步", 12, "中"),
    ]
    # 逐条插入运动记录（自动计算消耗热量）
    for dt, typ, duration, intensity in exercises:
        calories = estimate_exercise_calories_value(typ, duration, 95, intensity)
        execute(
            """
            INSERT INTO exercise_records(user_id,exercise_time,exercise_type,duration_minutes,intensity,estimated_calories,raw_description)
            VALUES(%s,%s,%s,%s,%s,%s,%s)
            """,
            (1, dt, typ, duration, intensity, calories, f"mock运动：{typ}{duration}分钟，强度{intensity}"),
        )

    # ---- 步骤 10: 打印各表数据行数统计 ----
    for table in [
        "basic_indicator_records", "health_reports", "health_indicator_details", "meal_records",
        "health_events", "medication_records", "exercise_records", "lifestyle_habits",
    ]:
        row = query_one(f"SELECT COUNT(*) AS c FROM {table}")
        print(f"{table}: {row['c']} rows")


if __name__ == "__main__":
    seed()
    print("Mock 数据已写入 health_memory。")
