"""
feishu_ws_bot.py — 飞书 WebSocket 长连接机器人
==============================================
通过飞书 SDK 的 WebSocket 长连接接收用户消息，调用 HealthMemory Agent
进行智能回复。无需公网 URL、无需域名、无需 ngrok。

架构：
  飞书用户 → 飞书服务器 → WebSocket 长连 → 本地 feishu_ws_bot.py
                                                    │
                                    ┌───────────────┴───────────────┐
                                    │  react_agent.run() /          │
                                    │  plan_agent.run()             │
                                    │  (复用全部上下文管理逻辑)      │
                                    └───────────────┬───────────────┘
                                                    │
  飞书用户 ← 飞书 REST API 回复 ←──────────────────┘

使用方式：
  1. pip install lark-oapi
  2. 飞书后台配置：事件订阅 → 使用长连接接收事件 → 保存
  3. python feishu_ws_bot.py
"""

import json
import os
import queue
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

import health_agent.config as config
import health_agent.core.database as database
import health_agent.web.auth as auth
from health_agent.core.cancel import AgentCancelled
from health_agent.core.client import DeepSeekClient
from health_agent.core.logger import SessionLogger
from health_agent.agents.plan import PlanSolveAgent
from health_agent.agents.react import ReActAgent
from health_agent.agents.router import should_use_plan

# 需要推送到飞书端的事件 → (关键词, 图标)
# THOUGHT 完整显示，STEP_RESULT 截断 100 字符
# TOOL_CALL / TOOL_RESULT / MODEL_OUTPUT / COMPRESS 不推送（只在终端显示）
_FEISHU_PUSH = {
    "THOUGHT":      ("[思考]",   "�"),
    "PLAN":         ("[计划]",   "📋"),
    "STEP_START":   ("[步骤]",   "▶"),
    "STEP_RESULT":  ("[结果]",   "✅"),
}
_FULL_TAGS = {"THOUGHT"}
_STEP_RESULT_MAX = 100

# ---------------------------------------------------------------------------
#  飞书应用凭证
# ---------------------------------------------------------------------------

APP_ID = "***"
APP_SECRET = "***"

# ---------------------------------------------------------------------------
#  全局状态
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent.parent

# token 缓存
_token: str | None = None
_token_expire: float = 0.0

# Agent 实例（懒初始化，确保数据库就绪后再创建）
llm: DeepSeekClient | None = None
react: ReActAgent | None = None
planner: PlanSolveAgent | None = None

# 消息处理队列 + 工作线程
_msg_queue: queue.Queue[dict[str, Any]] = queue.Queue()
_agent_lock = threading.Lock()

# 追问等待机制：open_id → (Event, answer_holder)
_follow_up_waits: dict[str, tuple[threading.Event, list[str]]] = {}
_follow_up_lock = threading.Lock()
_active_feishu_runs: dict[str, dict[str, Any]] = {}
_active_feishu_lock = threading.Lock()
_FEISHU_IDENTITY_TABLE = "feishu_account_bindings"
_FEISHU_SESSION_TABLE = "feishu_account_sessions"
_FEISHU_LOGIN_LIMITER = auth.LoginRateLimiter()

# ---------------------------------------------------------------------------
#  飞书 API 工具函数
# ---------------------------------------------------------------------------


def _get_token() -> str:
    """获取 tenant_access_token，自动缓存和刷新。"""
    global _token, _token_expire
    if _token and time.time() < _token_expire:
        return _token
    if not APP_ID or not APP_SECRET:
        raise RuntimeError("缺少飞书应用凭证，请配置 FEISHU_APP_ID / FEISHU_APP_SECRET。")
    resp = requests.post(
        "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        json={"app_id": APP_ID, "app_secret": APP_SECRET},
        headers={"Content-Type": "application/json; charset=utf-8"},
        timeout=10,
    )
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取飞书 token 失败: {data}")
    _token = data["tenant_access_token"]
    _token_expire = time.time() + data.get("expire", 7200) - 300
    return _token  # type: ignore[return-value]


def _api_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {_get_token()}",
        "Content-Type": "application/json; charset=utf-8",
    }


def reply_text(message_id: str, text: str) -> dict:
    """以文本消息回复飞书用户。"""
    payload = {"content": json.dumps({"text": text}), "msg_type": "text"}
    resp = requests.post(
        f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/reply",
        json=payload,
        headers=_api_headers(),
        timeout=15,
    )
    result = resp.json()
    if result.get("code") != 0:
        print(f"[飞书] 回复失败 code={result.get('code')} msg={result.get('msg')}")
    return result


def reply_card(message_id: str, card_json: dict) -> dict:
    """以交互式卡片消息回复飞书用户。"""
    payload = {"content": json.dumps(card_json), "msg_type": "interactive"}
    resp = requests.post(
        f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/reply",
        json=payload,
        headers=_api_headers(),
        timeout=15,
    )
    result = resp.json()
    if result.get("code") != 0:
        print(f"[飞书] 卡片回复失败 code={result.get('code')} msg={result.get('msg')}")
    return result


def _clean_progress_text(text: Any, limit: int = 260) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    text = text.replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _looks_like_failure(text: str) -> bool:
    lower = text.lower()
    markers = ["error", "failed", "exception", "traceback", "returncode", "失败", "异常", "错误", "权限不足", "缺少"]
    return any(marker in lower for marker in markers)


class FeishuProgressReporter:
    """Batch Agent log events into a calmer Feishu progress experience."""

    def __init__(self, message_id: str, heartbeat_seconds: int = 12):
        self.message_id = message_id
        self.heartbeat_seconds = heartbeat_seconds
        self.started_at = time.time()
        self.last_push_at = 0.0
        self.last_event_at = self.started_at
        self.latest_thought = ""
        self.steps: list[str] = []
        self.current_step = ""
        self.milestones: list[str] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self):
        self._push("已开始处理，我会分步骤执行；如果任务较久，会持续同步进度。")
        self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1)

    def on_event(self, raw: dict[str, Any]):
        tag = raw.get("tag", "")
        if tag not in {"THOUGHT", "PLAN", "STEP_START", "STEP_RESULT"}:
            return
        with self._lock:
            self.last_event_at = time.time()
        if tag == "THOUGHT":
            self.latest_thought = _clean_progress_text(raw.get("payload") or raw.get("summary"), 160)
            return
        if tag == "PLAN":
            payload = raw.get("payload") or {}
            steps = payload.get("steps") if isinstance(payload, dict) else None
            if isinstance(steps, list) and steps:
                self.steps = [str(step) for step in steps]
                lines = [f"{i + 1}. {_clean_progress_text(step, 120)}" for i, step in enumerate(self.steps[:8])]
                if len(self.steps) > 8:
                    lines.append(f"...共 {len(self.steps)} 步")
                self._push("已生成执行计划：\n" + "\n".join(lines))
            return
        if tag == "STEP_START":
            payload = raw.get("payload") or {}
            if isinstance(payload, dict):
                index = payload.get("index")
                total = payload.get("total")
                step = payload.get("step")
                self.current_step = _clean_progress_text(step, 140)
                self._push_throttled(f"正在执行 {index}/{total}：{self.current_step}", force=False)
            return
        if tag == "STEP_RESULT":
            payload = raw.get("payload") or {}
            result = payload.get("result") if isinstance(payload, dict) else raw.get("summary")
            index = payload.get("index") if isinstance(payload, dict) else ""
            summary = _clean_progress_text(result, 240)
            if not summary:
                return
            label = f"第 {index} 步完成" if index else "阶段完成"
            line = f"{label}：{summary}"
            self.milestones.append(line)
            self.milestones = self.milestones[-5:]
            self._push_throttled(line, force=_looks_like_failure(summary))

    def before_final_answer(self):
        if time.time() - self.last_push_at > 5:
            self._push("处理完成，正在整理最终答案。")

    def _heartbeat_loop(self):
        while not self._stop.wait(self.heartbeat_seconds):
            elapsed = int(time.time() - self.started_at)
            if time.time() - self.last_push_at < self.heartbeat_seconds:
                continue
            detail = self.current_step or self.latest_thought or "等待模型或工具返回"
            self._push(f"仍在处理中：{_clean_progress_text(detail, 120)}。已耗时 {elapsed} 秒。")

    def _push_throttled(self, text: str, force: bool = False):
        if force or time.time() - self.last_push_at >= 8:
            self._push(text)

    def _push(self, text: str):
        if not text:
            return
        with self._lock:
            self.last_push_at = time.time()
        try:
            reply_text(self.message_id, text)
        except Exception as exc:
            print(f"[飞书] 进度推送失败: {exc}")


# ---------------------------------------------------------------------------
#  答案 → 飞书卡片转换（通过大模型）
# ---------------------------------------------------------------------------

_CARD_PROMPT = """你是一个飞书卡片转换器。将以下文本内容转换为飞书交互卡片 JSON 格式。

飞书卡片 JSON 结构如下：
{
    "config": {"wide_screen_mode": true},
    "header": {
        "title": {"tag": "plain_text", "content": "标题（最多20字）"},
        "template": "blue"
    },
    "elements": [
        {"tag": "markdown", "content": "正文（支持 **粗体**、*斜体*、- 列表、[链接](url)）"},
        {"tag": "hr"},
        {"tag": "markdown", "content": "更多内容..."},
        {"tag": "note", "elements": [{"tag": "plain_text", "content": "脚注/免责声明"}]}
    ]
}

规则：
1. 从原文提取简洁标题（≤20字），放入 header.title.content
2. 将原文合理分段，每段用一个 `markdown` 元素
3. 表格内容保留为 markdown 表格格式，放入 `markdown` 元素
4. 列表项保留为 markdown 列表，放入 `markdown` 元素
5. 适当使用 `hr` 分隔大段落
6. 如有免责声明/健康提示，放入 `note` → `elements` 内 **只用 `plain_text`**
7. ⚠️ `note` 内 **禁止** 使用 `markdown` 标签，只能用 `plain_text`
8. 只输出 JSON，不要任何其他文字，不要 markdown 代码块包裹"""


def _answer_to_card(answer: str) -> dict | None:
    """调用 LLM 将答案文本转换为飞书卡片 JSON。

    Returns:
        dict: 飞书卡片 JSON 对象，失败时返回 None
    """
    if not answer:
        return None
    # 答案过长则截断后再转卡片
    text = answer[:8000] if len(answer) > 8000 else answer
    try:
        resp = llm.chat([  # type: ignore[union-attr]
            {"role": "system", "content": _CARD_PROMPT},
            {"role": "user", "content": text},
        ])
        # 提取 JSON
        resp = resp.strip()
        # 去掉可能的代码块包裹
        if resp.startswith("```"):
            resp = resp.split("\n", 1)[-1]
            if resp.endswith("```"):
                resp = resp[:-3]
            resp = resp.strip()
        card = json.loads(resp)
        # 基本校验 + 兜底清洗：note 内只能用 plain_text
        if isinstance(card, dict) and "elements" in card:
            return _sanitize_card(card)
    except Exception as exc:
        print(f"[飞书] 卡片转换失败: {exc}")
    return None


def _sanitize_card(card: dict) -> dict:
    """清洗卡片 JSON：确保 note 内只有 plain_text，去掉非法 markdown。"""
    elements = card.get("elements", [])
    for el in elements:
        if el.get("tag") == "note":
            notes = el.get("elements", [])
            for n in notes:
                if n.get("tag") != "plain_text":
                    n["tag"] = "plain_text"
                    # 提取纯文本
                    n["content"] = n.get("content", "")
    return card


def get_user_name(open_id: str) -> str:
    """获取飞书用户姓名（用于 session 标题）。"""
    try:
        resp = requests.get(
            f"https://open.feishu.cn/open-apis/contact/v3/users/{open_id}",
            headers=_api_headers(),
            timeout=5,
        )
        data = resp.json()
        if data.get("code") == 0:
            return data.get("data", {}).get("user", {}).get("name", open_id)
    except Exception:
        pass
    return open_id


def _init_feishu_session_bindings_table():
    """Persist active accounts and each account's most recent Feishu session."""
    if not database.query("SHOW COLUMNS FROM chat_sessions LIKE 'channel'"):
        database.execute(
            "ALTER TABLE chat_sessions ADD COLUMN channel VARCHAR(20) NOT NULL DEFAULT 'web' AFTER title"
        )
    database.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_FEISHU_IDENTITY_TABLE} (
          open_id VARCHAR(128) PRIMARY KEY,
          active_user_id INT NOT NULL,
          updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
          INDEX idx_feishu_account_bindings_user (active_user_id),
          FOREIGN KEY (active_user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
        """
    )
    database.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_FEISHU_SESSION_TABLE} (
          open_id VARCHAR(128) NOT NULL,
          user_id INT NOT NULL,
          session_id VARCHAR(36) NOT NULL,
          updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
          PRIMARY KEY (open_id, user_id),
          INDEX idx_feishu_account_sessions_session (session_id),
          FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
          FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
        )
        """
    )
    # Import the previous open_id -> session binding once, preserving old Feishu history.
    if database.query_one("SHOW TABLES LIKE 'feishu_user_sessions'"):
        database.execute(
            f"""
            INSERT IGNORE INTO {_FEISHU_SESSION_TABLE} (open_id, user_id, session_id)
            SELECT legacy.open_id, sessions.user_id, legacy.session_id
            FROM feishu_user_sessions legacy
            JOIN chat_sessions sessions ON sessions.session_id=legacy.session_id
            """
        )
        database.execute(
            f"""
            INSERT IGNORE INTO {_FEISHU_IDENTITY_TABLE} (open_id, active_user_id)
            SELECT legacy.open_id, sessions.user_id
            FROM feishu_user_sessions legacy
            JOIN chat_sessions sessions ON sessions.session_id=legacy.session_id
            """
        )


# ---------------------------------------------------------------------------
#  Account and session management
# ---------------------------------------------------------------------------


def _bind_feishu_account(open_id: str, user_id: int) -> None:
    database.execute(
        f"""
        INSERT INTO {_FEISHU_IDENTITY_TABLE} (open_id, active_user_id)
        VALUES (%s, %s)
        ON DUPLICATE KEY UPDATE active_user_id=VALUES(active_user_id)
        """,
        (open_id, user_id),
    )


def _active_feishu_user(open_id: str) -> dict[str, Any] | None:
    return database.query_one(
        f"""
        SELECT users.user_id, users.username
        FROM {_FEISHU_IDENTITY_TABLE} binding
        JOIN users ON users.user_id=binding.active_user_id
        WHERE binding.open_id=%s
        """,
        (open_id,),
    )


def _bind_feishu_session(open_id: str, user_id: int, session_id: str) -> None:
    database.execute(
        f"""
        INSERT INTO {_FEISHU_SESSION_TABLE} (open_id, user_id, session_id)
        VALUES (%s, %s, %s)
        ON DUPLICATE KEY UPDATE session_id=VALUES(session_id)
        """,
        (open_id, user_id, session_id),
    )


def _session_exists(session_id: str, user_id: int) -> bool:
    return bool(
        database.query_one(
            "SELECT session_id FROM chat_sessions WHERE session_id=%s AND user_id=%s",
            (session_id, user_id),
        )
    )


def _snapshot_feishu_identity(open_id: str) -> dict[str, Any] | None:
    user = _active_feishu_user(open_id)
    if not user:
        return None
    row = database.query_one(
        f"SELECT session_id FROM {_FEISHU_SESSION_TABLE} WHERE open_id=%s AND user_id=%s",
        (open_id, user["user_id"]),
    )
    session_id = row.get("session_id") if row else None
    if session_id and not _session_exists(session_id, user["user_id"]):
        session_id = None
    return user | {"session_id": session_id}


def _new_feishu_session(open_id: str, user: dict[str, Any]) -> str:
    """为飞书用户创建一个新的会话，并切换为当前会话。"""
    sid = str(uuid.uuid4())
    database.execute(
        "INSERT INTO chat_sessions (session_id, user_id, title, channel) VALUES (%s, %s, %s, 'feishu')",
        (sid, user["user_id"], f"飞书-{user['username'][:20]}"),
    )
    _bind_feishu_session(open_id, user["user_id"], sid)
    return sid


def _ensure_session(open_id: str, user: dict[str, Any], session_id: str | None = None) -> str:
    """确保飞书用户有对应的 session，首次对话自动创建。"""
    if session_id and _session_exists(session_id, user["user_id"]):
        return session_id
    return _new_feishu_session(open_id, user)


def _stop_feishu_run(open_id: str) -> bool:
    stopped = False
    with _active_feishu_lock:
        run = _active_feishu_runs.get(open_id)
        if run:
            run["cancel_event"].set()
            stopped = True
    with _follow_up_lock:
        wait = _follow_up_waits.pop(open_id, None)
        if wait:
            evt, holder = wait
            holder.append("用户已停止本次执行")
            evt.set()
            stopped = True
    return stopped


def _has_pending_follow_up(open_id: str) -> bool:
    with _follow_up_lock:
        return open_id in _follow_up_waits


def _interrupt_for_new_message(open_id: str) -> bool:
    """Allow a fresh user message to preempt a running loop, but not a follow-up answer."""
    if _has_pending_follow_up(open_id):
        return False
    return _stop_feishu_run(open_id)


def _restore_memory(session_id: str) -> list[dict[str, str]]:
    """从数据库恢复一个 session 的全部对话历史。"""
    rows = database.query(
        """
        SELECT role, content
        FROM chat_messages
        WHERE session_id=%s AND role IN ('user', 'assistant')
        ORDER BY message_id ASC
        """,
        (session_id,),
    )
    return [{"role": row["role"], "content": row["content"]} for row in rows]


# ---------------------------------------------------------------------------
#  Agent 初始化
# ---------------------------------------------------------------------------

_agent_ready = threading.Event()


def _ensure_agent():
    """懒初始化 Agent 实例（只执行一次）。"""
    global llm, react, planner
    if react is not None:
        return
    print("[飞书] 初始化 Agent Pipeline...")
    llm = DeepSeekClient()
    user_id = int(os.environ.get("HEALTH_USER_ID", "1"))
    username = os.environ.get("HEALTH_USERNAME", "用户")
    react = ReActAgent(llm, user_id=user_id, username=username)
    planner = PlanSolveAgent(llm, react)
    _agent_ready.set()
    print("[飞书] Agent Pipeline 就绪")


# ---------------------------------------------------------------------------
#  消息处理核心
# ---------------------------------------------------------------------------


def _truncate_for_feishu(text: str, max_len: int = 14000) -> str:
    """飞书文本消息最大 15000 字符，预留余量截断。"""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "\n\n[回答过长，已截断]"


def _process_message(event_info: dict):
    """在后台线程中处理一条用户消息并回复。

    Args:
        event_info: 从 WebSocket 事件中提取的消息信息
            - open_id: 发送者 open_id
            - message_id: 消息 ID（用于回复）
            - content: 消息文本内容
            - chat_type: p2p 或 group
    """
    open_id = event_info.get("open_id", "")
    message_id = event_info.get("message_id", "")
    content = event_info.get("content", "").strip()
    user = event_info.get("user")

    if not content or not message_id or not user:
        return

    print(f"\n[飞书] 收到消息 from={open_id[:12]}... user_id={user['user_id']}")

    # 等待 Agent 就绪
    _agent_ready.wait()

    # 创建/获取 session
    session_id = _ensure_session(open_id, user, event_info.get("session_id"))

    # 运行 Agent
    progress: FeishuProgressReporter | None = None
    cancel_event = threading.Event()
    try:
        with _agent_lock:
            # 加载历史记忆
            memory = _restore_memory(session_id)
            react.memory_messages = memory  # type: ignore[union-attr]
            react.user_id = user["user_id"]  # type: ignore[union-attr]
            react.username = user["username"]  # type: ignore[union-attr]

            # 写入用户消息到数据库
            run_id = str(uuid.uuid4())
            with _active_feishu_lock:
                _active_feishu_runs[open_id] = {
                    "session_id": session_id,
                    "run_id": run_id,
                    "cancel_event": cancel_event,
                    "started_at": datetime.now(),
                }
            database.execute(
                "INSERT INTO chat_messages (session_id, run_id, role, content) VALUES (%s, %s, 'user', %s)",
                (session_id, run_id, content),
            )
            database.execute(
                "UPDATE chat_sessions SET updated_at=CURRENT_TIMESTAMP WHERE session_id=%s",
                (session_id,),
            )

            progress = FeishuProgressReporter(message_id)
            progress.start()

            # 实时推送：由 ProgressReporter 聚合事件，避免复杂任务刷屏。
            # 工具调用 / 工具结果 / 模型输出 / 压缩 只在日志中保留。
            def _on_event(raw: dict[str, Any]):
                progress.on_event(raw)

            log_dir = str(ROOT / "logs")
            logger = SessionLogger(log_dir, event_callback=_on_event, log_name=f"feishu_{session_id[:8]}")
            react.logger = logger  # type: ignore[union-attr]
            planner.logger = logger  # type: ignore[union-attr]
            react.cancel_event = cancel_event  # type: ignore[union-attr]
            planner.cancel_event = cancel_event  # type: ignore[union-attr]

            # 注入追问处理器：将问题发到飞书，等待用户回复
            def _feishu_input_provider(prompt: str) -> str:
                # 发送追问到飞书
                reply_text(message_id, f"[追问] {prompt}")
                # 注册等待
                evt = threading.Event()
                holder: list[str] = []
                with _follow_up_lock:
                    _follow_up_waits[open_id] = (evt, holder)
                print(f"[飞书] 等待用户追问回复...")
                # 等待用户回复（最多 5 分钟）
                if evt.wait(timeout=300):
                    answer = holder[0] if holder else ""
                    if cancel_event.is_set():
                        raise AgentCancelled("用户已停止本次执行")
                    print(f"[飞书] 追问回复: {answer[:60]}...")
                    return answer
                else:
                    with _follow_up_lock:
                        _follow_up_waits.pop(open_id, None)
                    print("[飞书] 追问超时")
                    return "用户未回复"

            react.input_provider = _feishu_input_provider  # type: ignore[union-attr]

            # 路由 + 执行
            if should_use_plan(content):
                print(f"[飞书] 路由 → PlanSolveAgent (session={session_id[:16]}...)")
                answer = planner.run(content)  # type: ignore[union-attr]
            else:
                print(f"[飞书] 路由 → ReActAgent (session={session_id[:16]}...)")
                answer = react.run(content)  # type: ignore[union-attr]

            # 最终答案以飞书卡片形式发送
            answer = _truncate_for_feishu(answer)
            progress.before_final_answer()
            progress.stop()
            card = _answer_to_card(answer)
            if card:
                reply_card(message_id, card)
            else:
                reply_text(message_id, answer)

            # 写入助手回复到数据库
            database.execute(
                "INSERT INTO chat_messages (session_id, run_id, role, content) VALUES (%s, %s, 'assistant', %s)",
                (session_id, run_id, answer),
            )

            print(f"[飞书] 回复完成 {'卡片' if card else '文本'} len={len(answer)}")

    except AgentCancelled:
        if progress:
            progress.stop()
        answer = "已停止本次执行。"
        try:
            reply_text(message_id, answer)
            database.execute(
                "INSERT INTO chat_messages (session_id, run_id, role, content) VALUES (%s, %s, 'assistant', %s)",
                (session_id, run_id, answer),
            )
        except Exception:
            pass
    except Exception as exc:
        if progress:
            progress.stop()
        print(f"[飞书] 处理消息异常: {exc}")
        try:
            reply_text(message_id, f"抱歉，处理你的消息时出错了：{exc}")
        except Exception:
            pass
    finally:
        with _active_feishu_lock:
            current = _active_feishu_runs.get(open_id)
            if current and current.get("cancel_event") is cancel_event:
                _active_feishu_runs.pop(open_id, None)


# ---------------------------------------------------------------------------
#  工作线程：从队列取消息，异步处理
# ---------------------------------------------------------------------------


def _worker_loop():
    """后台工作线程，从队列取消息并处理。"""
    print("[飞书] 工作线程已启动")
    while True:
        event_info = _msg_queue.get()
        if event_info is None:
            break
        try:
            _process_message(event_info)
        except Exception as exc:
            print(f"[飞书] 工作线程异常: {exc}")
        finally:
            _msg_queue.task_done()


# ---------------------------------------------------------------------------
#  WebSocket 事件回调（必须在 3 秒内返回 → 只做入队）
# ---------------------------------------------------------------------------


def _handle_control_command(open_id: str, message_id: str, text: str) -> bool:
    stripped = text.strip()
    parts = stripped.split(maxsplit=2)
    command = parts[0].lower() if parts else ""
    if command == "/login":
        if len(parts) < 3:
            reply_text(message_id, "用法：/login 用户名 密码")
            return True
        username, password = parts[1], parts[2]
        open_key = f"feishu:{open_id}"
        user_key = f"username:{username.casefold()}"
        if not _FEISHU_LOGIN_LIMITER.allowed(open_key, user_key):
            reply_text(message_id, "登录尝试过于频繁，请稍后再试。")
            return True
        user = auth.authenticate_user(username, password)
        if not user:
            _FEISHU_LOGIN_LIMITER.record_failure(open_key, user_key)
            reply_text(message_id, "用户名或密码错误。请确认该账号已在网页端注册。")
            return True
        _FEISHU_LOGIN_LIMITER.clear(open_key, user_key)
        interrupted = _stop_feishu_run(open_id)
        _bind_feishu_account(open_id, user["user_id"])
        identity = _snapshot_feishu_identity(open_id) or user | {"session_id": None}
        sid = _ensure_session(open_id, user, identity.get("session_id"))
        prefix = "已中断当前任务，并" if interrupted else ""
        reply_text(message_id, f"{prefix}已登录为 {user['username']}，后续消息将使用该账号。当前会话：{sid[:8]}...")
        return True
    if command == "/whoami":
        user = _active_feishu_user(open_id)
        reply_text(message_id, f"当前登录账号：{user['username']}" if user else "当前未登录，请使用 /login 用户名 密码。")
        return True
    if command == "/logout":
        interrupted = _stop_feishu_run(open_id)
        database.execute(f"DELETE FROM {_FEISHU_IDENTITY_TABLE} WHERE open_id=%s", (open_id,))
        reply_text(message_id, "已退出登录。" if not interrupted else "已中断当前任务并退出登录。")
        return True
    if command == "/help":
        reply_text(
            message_id,
            "可用命令：\n/login 用户名 密码 — 登录或切换账号\n/whoami — 查看当前账号\n/logout — 退出登录\n/new 或 /6 — 新建会话\n/stop — 停止当前任务",
        )
        return True
    if command in {"/new", "/6"}:
        user = _active_feishu_user(open_id)
        if not user:
            reply_text(message_id, "请先使用 /login 用户名 密码 登录。")
            return True
        interrupted = _stop_feishu_run(open_id)
        sid = _new_feishu_session(open_id, user)
        prefix = "已中断当前任务，并" if interrupted else ""
        reply_text(message_id, f"{prefix}已开启新的会话。后续消息会进入新 session：{sid[:8]}...")
        return True
    if command == "/stop":
        stopped = _stop_feishu_run(open_id)
        if stopped:
            reply_text(message_id, "已收到停止指令，正在中断当前执行。")
        else:
            reply_text(message_id, "当前没有正在执行的任务。")
        return True
    return False


def _on_message_v2(data) -> None:
    """接收消息 v2.0 回调。

    必须在 3 秒内返回（飞书 SDK 要求），所以只提取关键信息。
    - 如果有活跃的追问等待 → 直接投递答案，不入队
    - 否则放入消息队列，由后台工作线程异步处理
    """
    try:
        event = data.event
        message = event.message
        sender = event.sender

        # 提取文本内容
        content_raw = message.content or "{}"
        try:
            content_obj = json.loads(content_raw)
            text = content_obj.get("text", "")
        except (json.JSONDecodeError, TypeError):
            text = str(content_raw)

        open_id = sender.sender_id.open_id if sender and sender.sender_id else ""
        message_id = message.message_id or ""

        if _handle_control_command(open_id, message_id, text):
            return

        identity = _snapshot_feishu_identity(open_id)
        if not identity:
            reply_text(message_id, "请先使用 /login 用户名 密码 登录；账号需先在网页端注册。")
            return

        interrupted = _interrupt_for_new_message(open_id)

        # 检查是否有活跃的追问等待
        with _follow_up_lock:
            if open_id in _follow_up_waits:
                evt, holder = _follow_up_waits.pop(open_id)
                holder.append(text)
                evt.set()
                return

        event_info = {
            "open_id": open_id,
            "message_id": message_id,
            "content": text,
            "session_id": identity.get("session_id"),
            "user": {"user_id": identity["user_id"], "username": identity["username"]},
            "interrupted_previous_run": interrupted,
        }
        _msg_queue.put(event_info)
    except Exception as exc:
        print(f"[飞书] 解析消息事件异常: {exc}")


def _on_message_v1(data) -> None:
    """接收消息 v1.0 回调（兼容旧版事件格式）。"""
    try:
        body = data.body if isinstance(data.body, dict) else json.loads(data.body)
        ev = body.get("event", body)
        msg = ev.get("message", {})
        sender = ev.get("sender", {})
        content_raw = msg.get("content", "{}")
        try:
            content_obj = json.loads(content_raw) if isinstance(content_raw, str) else content_raw
            text = content_obj.get("text", "")
        except (json.JSONDecodeError, TypeError):
            text = str(content_raw)

        open_id = sender.get("open_id", "")
        message_id = msg.get("message_id", "")

        if _handle_control_command(open_id, message_id, text):
            return

        identity = _snapshot_feishu_identity(open_id)
        if not identity:
            reply_text(message_id, "请先使用 /login 用户名 密码 登录；账号需先在网页端注册。")
            return

        interrupted = _interrupt_for_new_message(open_id)

        # 检查是否有活跃的追问等待
        with _follow_up_lock:
            if open_id in _follow_up_waits:
                evt, holder = _follow_up_waits.pop(open_id)
                holder.append(text)
                evt.set()
                return

        event_info = {
            "open_id": open_id,
            "message_id": message_id,
            "content": text,
            "session_id": identity.get("session_id"),
            "user": {"user_id": identity["user_id"], "username": identity["username"]},
            "interrupted_previous_run": interrupted,
        }
        _msg_queue.put(event_info)
    except Exception as exc:
        print(f"[飞书] 解析 v1 消息事件异常: {exc}")


# ---------------------------------------------------------------------------
#  主入口
# ---------------------------------------------------------------------------


def main():
    """启动飞书 WebSocket 长连接机器人。"""
    # 设置控制台编码
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 60)
    print("飞书 WebSocket 长连接机器人")
    print(f"App ID: {APP_ID}")
    print(f"数据库: {config.MYSQL_DATABASE}@{config.MYSQL_HOST}")
    print("=" * 60)

    auth.init_auth_schema()
    _init_feishu_session_bindings_table()

    # 初始化 Agent（必须在工作线程之前，避免死锁）
    _ensure_agent()

    # 启动后台工作线程
    worker = threading.Thread(target=_worker_loop, daemon=True)
    worker.start()

    # 初始化数据库连接（验证可用）
    try:
        database.query_one("SELECT 1")
        print("[飞书] 数据库连接正常")
    except Exception as exc:
        print(f"[飞书] 数据库连接失败: {exc}")
        print("[飞书] 请确保 MySQL 服务已启动")
        sys.exit(1)

    # 导入 lark-oapi SDK
    try:
        import lark_oapi as lark
        from lark_oapi import EventDispatcherHandler, CustomizedEvent, LogLevel
    except ImportError:
        print("[飞书] 请先安装 lark-oapi: pip install lark-oapi")
        sys.exit(1)

    # 注册事件处理器
    event_handler = (
        EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(_on_message_v2)
        .register_p1_customized_event("im.message.receive_v1", _on_message_v1)
        .build()
    )

    # 启动 WebSocket 长连接
    print("[飞书] 正在建立 WebSocket 长连接...")
    client = lark.ws.Client(
        APP_ID,
        APP_SECRET,
        event_handler=event_handler,
        log_level=LogLevel.INFO,
    )
    client.start()


if __name__ == "__main__":
    main()
