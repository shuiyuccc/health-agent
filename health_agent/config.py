"""
config.py — 全局配置文件
======================
包含所有外部服务的连接参数和项目全局设置。
使用前请根据实际环境修改 API Key 和数据库连接信息。
"""

# ---- DeepSeek 大模型 API 配置 ----
# DeepSeek 提供的 OpenAI 兼容接口
DEEPSEEK_API_KEY = "***"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
# DEEPSEEK_MODEL = "deepseek-v4-pro"
DEEPSEEK_MODEL = "deepseek-v4-flash"

# ---- 解析器大模型配置 ----
# 用于 parse_user_health_input / parse_meal_description / parse_text_health_report
# 三个解析工具共用同一个模型配置
PARSER_API_KEY = "***"
PARSER_BASE_URL = "https://api.deepseek.com/v1"
PARSER_MODEL = "deepseek-v4-flash"

# ---- Tavily 网络搜索 API 配置 ----
# 用于 Agent 进行外部健康知识搜索
TAVILY_API_KEY = "***"

# ---- MySQL 数据库连接配置 ----
MYSQL_HOST = "127.0.0.1"       # 数据库主机地址
MYSQL_PORT = 3306               # 数据库端口
MYSQL_USER = "root"             # 数据库用户名
MYSQL_PASSWORD = "***"    # 数据库密码
MYSQL_DATABASE = "health_memory" # 默认使用的数据库名

# ---- 应用默认值 ----
DEFAULT_USER_ID = 1  # 当前默认用户 ID（单用户场景）

# ---- 飞书应用配置 ----
# 优先通过环境变量配置，避免在工具代码中硬编码敏感凭证。
FEISHU_APP_ID = "***"
FEISHU_APP_SECRET = "***"

# ---- 上下文窗口配置 ----
# DeepSeek V4 支持 1M token 上下文
MAX_CONTEXT_TOKENS = 12000

# ---- 上下文选取策略 ----
# 选取历史对话组时，相关性打分模式：
#   "tfidf" — 纯算法 TF-IDF 余弦相似度（快，不调 LLM）
#   "llm"   — 调用一次 LLM 批量打分（慢，准确率更高）
CONTEXT_SCORING_MODE = "tfidf"

# 落选旧对话生成摘要的模式：
#   "snippet" — 直接拼接各对话首句（快，不调 LLM）
#   "llm"     — 调用一次 LLM 浓缩为 2-3 句话精华摘要
CONTEXT_ABSTRACT_MODE = "llm"
