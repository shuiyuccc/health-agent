import json
import queue
import threading
import traceback
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import shutil

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import health_agent.config as config
import health_agent.core.database as database
import health_agent.web.auth as auth
from health_agent.core.cancel import AgentCancelled
from health_agent.core.client import DeepSeekClient
from health_agent.core.logger import SessionLogger
from health_agent.agents.plan import PlanSolveAgent
from health_agent.agents.react import ReActAgent
from health_agent.agents.router import should_use_plan

ROOT = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = ROOT / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_chat_tables()
    auth.init_auth_schema()
    yield


app = FastAPI(title="HealthMemory Agent Web", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

NOISY_LOG_TAGS = {"SESSION_START", "SESSION_END", "USER", "AGENT"}
FOLLOW_UPS: dict[str, dict[str, Any]] = {}
FOLLOW_UPS_LOCK = threading.Lock()
ACTIVE_RUNS: dict[str, dict[str, Any]] = {}
ACTIVE_RUNS_LOCK = threading.Lock()


class MessageIn(BaseModel):
    content: str
    file_paths: list[str] = []  # 附件在服务器上的路径列表


class FollowUpIn(BaseModel):
    answer: str


class CredentialsIn(BaseModel):
    username: str
    password: str


def cancel_session_run(session_id: str) -> bool:
    stopped = False
    with ACTIVE_RUNS_LOCK:
        run = ACTIVE_RUNS.get(session_id)
        if run:
            run["cancel_event"].set()
            stopped = True
    with FOLLOW_UPS_LOCK:
        for waiter in FOLLOW_UPS.values():
            if waiter.get("session_id") == session_id:
                waiter["answer"] = "用户已停止本次执行"
                waiter["event"].set()
                stopped = True
    return stopped


def json_default(value: Any):
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


def dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=json_default)


def load_json(value: Any):
    if value in (None, ""):
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


def init_chat_tables():
    with database.get_server_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{config.MYSQL_DATABASE}` DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
          session_id VARCHAR(36) PRIMARY KEY,
          user_id INT NOT NULL,
          title VARCHAR(120) NOT NULL,
          created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
          updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        )
        """
    )
    if not database.query("SHOW COLUMNS FROM chat_sessions LIKE 'channel'"):
        database.execute(
            "ALTER TABLE chat_sessions ADD COLUMN channel VARCHAR(20) NOT NULL DEFAULT 'web' AFTER title"
        )
    database.execute(
        "UPDATE chat_sessions SET channel='feishu' WHERE channel='web' AND (session_id LIKE 'feishu\\_%%' OR title LIKE '飞书-%%')"
    )
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
          message_id BIGINT PRIMARY KEY AUTO_INCREMENT,
          session_id VARCHAR(36) NOT NULL,
          run_id VARCHAR(36),
          role VARCHAR(20) NOT NULL,
          content LONGTEXT NOT NULL,
          file_paths JSON,
          created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
          INDEX idx_chat_messages_session (session_id, message_id),
          FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
        )
        """
    )
    if not database.query("SHOW COLUMNS FROM chat_messages LIKE 'file_paths'"):
        database.execute(
            "ALTER TABLE chat_messages ADD COLUMN file_paths JSON AFTER content"
        )
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_events (
          event_id BIGINT PRIMARY KEY AUTO_INCREMENT,
          session_id VARCHAR(36) NOT NULL,
          run_id VARCHAR(36) NOT NULL,
          line_no INT NOT NULL,
          tag VARCHAR(50) NOT NULL,
          summary TEXT,
          payload JSON,
          created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
          INDEX idx_agent_events_session (session_id, event_id),
          INDEX idx_agent_events_run (run_id, event_id),
          FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
        )
        """
    )



@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/auth/register")
def register(body: CredentialsIn, request: Request):
    try:
        user = auth.register_user(body.username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = auth.create_web_session(user["user_id"])
    response = JSONResponse(user)
    auth.set_auth_cookie(response, token, request)
    return response


@app.post("/api/auth/login")
def login(body: CredentialsIn, request: Request):
    username = (body.username or "").strip()
    client_key = auth.request_client_key(request)
    user_key = f"username:{username.casefold()}"
    if not auth.WEB_LOGIN_LIMITER.allowed(client_key, user_key):
        raise HTTPException(status_code=429, detail="登录尝试过于频繁，请稍后再试")
    user = auth.authenticate_user(username, body.password)
    if not user:
        auth.WEB_LOGIN_LIMITER.record_failure(client_key, user_key)
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    auth.WEB_LOGIN_LIMITER.clear(client_key, user_key)
    token = auth.create_web_session(user["user_id"])
    response = JSONResponse(user)
    auth.set_auth_cookie(response, token, request)
    return response


@app.post("/api/auth/logout")
def logout(request: Request):
    auth.revoke_web_session(request.cookies.get(auth.AUTH_COOKIE_NAME))
    response = JSONResponse({"ok": True})
    auth.clear_auth_cookie(response)
    return response


@app.get("/api/auth/me")
def auth_me(user: dict[str, Any] = Depends(auth.require_user)):
    return user


def session_exists(session_id: str, user_id: int) -> bool:
    return bool(
        database.query_one(
            "SELECT session_id FROM chat_sessions WHERE session_id=%s AND user_id=%s",
            (session_id, user_id),
        )
    )


def serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: json_default(value) if isinstance(value, (datetime, date, time)) else value for key, value in row.items()}


@app.get("/api/sessions")
def list_sessions(user: dict[str, Any] = Depends(auth.require_user)):
    rows = database.query(
        """
        SELECT
          s.session_id,
          s.title,
          s.channel,
          s.created_at,
          s.updated_at,
          (
            SELECT COUNT(*)
            FROM chat_messages m
            WHERE m.session_id = s.session_id
          ) AS message_count
        FROM chat_sessions s
        WHERE s.user_id=%s
        ORDER BY s.updated_at DESC, s.created_at DESC
        """,
        (user["user_id"],),
    )
    return [serialize_row(row) for row in rows]


@app.post("/api/sessions")
def create_session(user: dict[str, Any] = Depends(auth.require_user)):
    session_id = str(uuid.uuid4())
    database.execute(
        "INSERT INTO chat_sessions (session_id, user_id, title, channel) VALUES (%s, %s, %s, 'web')",
        (session_id, user["user_id"], "新的对话"),
    )
    return {"session_id": session_id, "title": "新的对话", "channel": "web"}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, user: dict[str, Any] = Depends(auth.require_user)):
    """删除一个会话及其所有消息和事件记录（级联删除）。"""
    if not session_exists(session_id, user["user_id"]):
        raise HTTPException(status_code=404, detail="Session not found")
    database.execute(
        "DELETE FROM chat_sessions WHERE session_id=%s AND user_id=%s",
        (session_id, user["user_id"]),
    )
    return {"deleted": True}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, user: dict[str, Any] = Depends(auth.require_user)):
    if not session_exists(session_id, user["user_id"]):
        raise HTTPException(status_code=404, detail="Session not found")
    messages = database.query(
        """
        SELECT message_id, session_id, run_id, role, content, file_paths, created_at
        FROM chat_messages
        WHERE session_id=%s
        ORDER BY message_id ASC
        """,
        (session_id,),
    )
    events = database.query(
        """
        SELECT event_id, session_id, run_id, line_no, tag, summary, payload, created_at
        FROM agent_events
        WHERE session_id=%s AND tag NOT IN ('SESSION_START', 'SESSION_END', 'USER', 'AGENT')
        ORDER BY event_id ASC
        """,
        (session_id,),
    )
    serialized_messages = []
    for msg in messages:
        item = serialize_row(msg)
        item["file_paths"] = load_json(item.get("file_paths"))
        serialized_messages.append(item)
    serialized_events = []
    for event in events:
        item = serialize_row(event)
        item["payload"] = load_json(item.get("payload"))
        item["type"] = normalize_event_type(item["tag"])
        if item["type"] == "follow_up_request" and isinstance(item["payload"], dict):
            item["follow_up_id"] = item["payload"].get("follow_up_id")
            item["question"] = item["payload"].get("question")
        serialized_events.append(item)
    return {
        "messages": serialized_messages,
        "events": serialized_events,
    }


@app.post("/api/sessions/{session_id}/stop")
def stop_session(session_id: str, user: dict[str, Any] = Depends(auth.require_user)):
    if not session_exists(session_id, user["user_id"]):
        raise HTTPException(status_code=404, detail="Session not found")
    stopped = cancel_session_run(session_id)
    return {"ok": True, "stopped": stopped}


def restore_memory(session_id: str) -> list[dict[str, str]]:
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


def title_from_text(text: str) -> str:
    compact = " ".join(text.strip().split())
    if not compact:
        return "新的对话"
    return compact[:32]


def normalize_event_type(tag: str) -> str:
    mapping = {
        "USER": "message_user",
        "ROUTER": "router",
        "PLAN": "plan",
        "STEP_START": "step_start",
        "STEP_RESULT": "step_result",
        "THOUGHT": "thought",
        "ASK": "ask",
        "FOLLOW_UP_ANSWER": "follow_up_answer",
        "FOLLOW_UP_REQUEST": "follow_up_request",
        "TOOL_CALL": "tool_call",
        "TOOL_RESULT": "tool_result",
        "FINISH": "finish",
        "AGENT": "finish",
    }
    return mapping.get(tag, tag.lower())


def event_for_client(raw: dict[str, Any], session_id: str, run_id: str) -> dict[str, Any]:
    return {
        "type": normalize_event_type(raw["tag"]),
        "session_id": session_id,
        "run_id": run_id,
        "line_no": raw["line_no"],
        "tag": raw["tag"],
        "summary": raw.get("summary") or "",
        "payload": raw.get("payload"),
        "created_at": raw.get("created_at"),
    }


def save_event(session_id: str, run_id: str, event: dict[str, Any]):
    database.execute(
        """
        INSERT INTO agent_events (session_id, run_id, line_no, tag, summary, payload)
        VALUES (%s, %s, %s, %s, %s, CAST(%s AS JSON))
        """,
        (
            session_id,
            run_id,
            event["line_no"],
            event["tag"],
            event.get("summary") or "",
            dumps(event.get("payload")),
        ),
    )


def stream_line(event: dict[str, Any]) -> str:
    return dumps(event) + "\n"


@app.post("/api/sessions/{session_id}/messages")
def post_message(session_id: str, body: MessageIn, user: dict[str, Any] = Depends(auth.require_user)):
    content = body.content.strip()

    # 拼接附件信息到用户消息中
    if body.file_paths:
        file_infos: list[str] = []
        for fp in body.file_paths:
            p = Path(fp)
            if p.exists():
                ft = "pdf" if p.suffix.lower() == ".pdf" else "image"
                file_infos.append(f"- 附件[{ft}]: {fp}")
        if file_infos:
            notice = "\n\n".join(file_infos)
            if content:
                content = f"{content}\n\n用户上传了以下文件：\n{notice}"
            else:
                content = f"用户上传了以下文件，请识别其中的体检报告内容：\n{notice}"

    if not content:
        raise HTTPException(status_code=400, detail="Message content is empty")
    if not session_exists(session_id, user["user_id"]):
        raise HTTPException(status_code=404, detail="Session not found")

    cancel_session_run(session_id)
    run_id = str(uuid.uuid4())
    cancel_event = threading.Event()
    with ACTIVE_RUNS_LOCK:
        ACTIVE_RUNS[session_id] = {
            "run_id": run_id,
            "cancel_event": cancel_event,
            "started_at": datetime.now(),
        }

    def generate():
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def emit(event: dict[str, Any]):
            events.put(event)

        def run_agent():
            answer = ""
            try:
                first_message = not database.query_one(
                    "SELECT message_id FROM chat_messages WHERE session_id=%s LIMIT 1",
                    (session_id,),
                )
                database.execute(
                    "INSERT INTO chat_messages (session_id, run_id, role, content, file_paths) VALUES (%s, %s, 'user', %s, %s)",
                    (session_id, run_id, content, json.dumps(body.file_paths) if body.file_paths else None),
                )
                if first_message:
                    database.execute(
                        "UPDATE chat_sessions SET title=%s WHERE session_id=%s",
                        (title_from_text(content), session_id),
                    )
                database.execute(
                    "UPDATE chat_sessions SET updated_at=CURRENT_TIMESTAMP WHERE session_id=%s",
                    (session_id,),
                )
                emit(
                    {
                        "type": "message_user",
                        "session_id": session_id,
                        "run_id": run_id,
                        "summary": content,
                        "content": content,
                        "file_paths": body.file_paths,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )

                def log_event(raw: dict[str, Any]):
                    if raw.get("tag") in NOISY_LOG_TAGS:
                        return
                    try:
                        save_event(session_id, run_id, raw)
                    finally:
                        emit(event_for_client(raw, session_id, run_id))

                log_dir = str(ROOT / "logs")
                logger = SessionLogger(log_dir, event_callback=log_event, log_name=f"chat_{session_id}")
                llm = DeepSeekClient()

                def wait_for_follow_up(prompt: str) -> str:
                    question = prompt
                    if prompt.startswith("[追问]"):
                        question = prompt.replace("[追问]", "", 1).strip()
                    question = question.removesuffix("> ").strip()
                    follow_up_id = str(uuid.uuid4())
                    waiter = {
                        "event": threading.Event(),
                        "answer": "",
                        "session_id": session_id,
                        "run_id": run_id,
                        "question": question,
                        "user_id": user["user_id"],
                    }
                    with FOLLOW_UPS_LOCK:
                        FOLLOW_UPS[follow_up_id] = waiter
                    follow_up_event = {
                        "line_no": 0,
                        "tag": "FOLLOW_UP_REQUEST",
                        "summary": question,
                        "payload": {
                            "follow_up_id": follow_up_id,
                            "question": question,
                        },
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    save_event(session_id, run_id, follow_up_event)
                    emit(
                        event_for_client(follow_up_event, session_id, run_id)
                        | {
                            "follow_up_id": follow_up_id,
                            "question": question,
                        }
                    )
                    if not waiter["event"].wait(timeout=1800):
                        with FOLLOW_UPS_LOCK:
                            FOLLOW_UPS.pop(follow_up_id, None)
                        return "用户暂未补充信息，请基于已有信息继续，并在最终回答中说明还需要补充什么。"
                    with FOLLOW_UPS_LOCK:
                        FOLLOW_UPS.pop(follow_up_id, None)
                    return waiter["answer"]

                react = ReActAgent(
                    llm,
                    user_id=user["user_id"],
                    username=user["username"],
                    input_provider=wait_for_follow_up,
                    logger=logger,
                    cancel_event=cancel_event,
                )
                memory = restore_memory(session_id)
                if memory and memory[-1]["role"] == "user" and memory[-1]["content"] == content:
                    memory = memory[:-1]
                # react.memory_messages = memory[-12:]
                react.memory_messages = memory
                planner = PlanSolveAgent(llm, react, logger=logger, cancel_event=cancel_event)

                logger.log_user_message(content)
                if should_use_plan(content):
                    logger.log_router("PlanSolveAgent", "复杂分析/规划类任务")
                    answer = planner.run(content)
                else:
                    logger.log_router("ReActAgent", "简单记录/查询/轻问答任务")
                    answer = react.run(content)
                logger.log_agent_message(answer, terminal=False)
                database.execute(
                    "INSERT INTO chat_messages (session_id, run_id, role, content) VALUES (%s, %s, 'assistant', %s)",
                    (session_id, run_id, answer),
                )
                database.execute(
                    "UPDATE chat_sessions SET updated_at=CURRENT_TIMESTAMP WHERE session_id=%s",
                    (session_id,),
                )
                emit(
                    {
                        "type": "assistant_message",
                        "session_id": session_id,
                        "run_id": run_id,
                        "content": answer,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
            except AgentCancelled as exc:
                answer = "已停止本次执行。"
                try:
                    logger.log_agent_message(answer, terminal=False)  # type: ignore[name-defined]
                except Exception:
                    pass
                database.execute(
                    "INSERT INTO chat_messages (session_id, run_id, role, content) VALUES (%s, %s, 'assistant', %s)",
                    (session_id, run_id, answer),
                )
                emit(
                    {
                        "type": "assistant_message",
                        "session_id": session_id,
                        "run_id": run_id,
                        "content": answer,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
            except Exception as exc:
                error = {
                    "type": "error",
                    "session_id": session_id,
                    "run_id": run_id,
                    "summary": str(exc),
                    "payload": traceback.format_exc(),
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
                emit(error)
            finally:
                with ACTIVE_RUNS_LOCK:
                    current = ACTIVE_RUNS.get(session_id)
                    if current and current.get("run_id") == run_id:
                        ACTIVE_RUNS.pop(session_id, None)
                events.put(None)

        thread = threading.Thread(target=run_agent, daemon=True)
        thread.start()

        while True:
            try:
                event = events.get(timeout=0.5)
            except queue.Empty:
                # 定期检查是否已被取消，避免客户端断开后仍阻塞等待
                if cancel_event.is_set():
                    break
                if not thread.is_alive():
                    # 工作线程已死但队列没收到 None（异常退出）
                    break
                continue
            if event is None:
                break
            yield stream_line(event)

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/api/followups/{follow_up_id}")
def answer_follow_up(follow_up_id: str, body: FollowUpIn, user: dict[str, Any] = Depends(auth.require_user)):
    with FOLLOW_UPS_LOCK:
        waiter = FOLLOW_UPS.get(follow_up_id)
    if not waiter or waiter.get("user_id") != user["user_id"]:
        raise HTTPException(status_code=404, detail="Follow-up request not found or expired")
    waiter["answer"] = body.answer.strip()
    waiter["event"].set()
    return {"ok": True}


# ============================================================================
#  文件上传 & OCR 报告解析 API
# ============================================================================

UPLOAD_DIR = ROOT / "uploads"


def _save_upload(user_id: int, file: UploadFile) -> str:
    """将上传文件保存到 uploads/{user_id}/{timestamp}/ 目录，返回保存路径。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_dir = UPLOAD_DIR / str(user_id) / timestamp
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "untitled").name
    dest_path = dest_dir / safe_name
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return str(dest_path)


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(auth.require_user),
):
    """上传文件附件，保存到服务器并返回路径。

    仅保存文件，不做 OCR 识别。OCR 由 Agent 在对话中调用 ocr_extract_text 工具完成。
    支持 JPG/PNG/BMP/PDF，最大 20MB。

    Returns:
        {"file_path": str, "file_name": str, "file_type": "image"|"pdf"}
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="未选择文件")

    try:
        file_path = _save_upload(user["user_id"], file)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")

    ext = Path(file_path).suffix.lower()
    file_type = "pdf" if ext == ".pdf" else "image"

    return {
        "file_path": file_path,
        "file_name": file.filename,
        "file_type": file_type,
    }


@app.get("/files/{filepath:path}")
def serve_file(filepath: str):
    """提供上传文件的访问，用于前端渲染图片/PDF 附件。

    文件路径以 uploads/ 开头，直接映射到项目根目录下的对应文件。
    """
    safe_path = (ROOT / filepath).resolve()
    if not str(safe_path).startswith(str(ROOT)):
        raise HTTPException(status_code=403, detail="禁止访问")
    if not safe_path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(safe_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("health_agent.web.app:app", host="0.0.0.0", port=8000, reload=True)
