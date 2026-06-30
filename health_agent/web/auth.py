"""Unified account authentication for the web app and Feishu bot."""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHash, VerifyMismatchError
from fastapi import Cookie, HTTPException, Request, Response
from pymysql.err import IntegrityError

import health_agent.core.database as database


AUTH_COOKIE_NAME = "health_session"
SESSION_LIFETIME_HOURS = 24
USERNAME_RE = re.compile(r"^[A-Za-z0-9_\-\u3400-\u4dbf\u4e00-\u9fff]{2,20}$")
PASSWORD_MIN_LENGTH = 4
PASSWORD_MAX_LENGTH = 128
PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)


class LoginRateLimiter:
    """Small process-local throttle used independently by web and Feishu."""

    def __init__(self, max_failures: int = 5, window_seconds: int = 600):
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, values: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while values and values[0] < cutoff:
            values.popleft()

    def allowed(self, *keys: str) -> bool:
        now = time.monotonic()
        with self._lock:
            for key in keys:
                values = self._failures[key]
                self._prune(values, now)
                if len(values) >= self.max_failures:
                    return False
        return True

    def record_failure(self, *keys: str) -> None:
        now = time.monotonic()
        with self._lock:
            for key in keys:
                values = self._failures[key]
                self._prune(values, now)
                values.append(now)

    def clear(self, *keys: str) -> None:
        with self._lock:
            for key in keys:
                self._failures.pop(key, None)


WEB_LOGIN_LIMITER = LoginRateLimiter()


def validate_username(username: str) -> str:
    normalized = (username or "").strip()
    if not USERNAME_RE.fullmatch(normalized):
        raise ValueError("用户名须为 2–20 位中文、字母、数字、下划线或连字符")
    return normalized


def validate_password(password: str) -> str:
    if not isinstance(password, str) or not PASSWORD_MIN_LENGTH <= len(password) <= PASSWORD_MAX_LENGTH:
        raise ValueError("密码须为 4–128 位字符")
    return password


def hash_password(password: str) -> str:
    return PASSWORD_HASHER.hash(validate_password(password))


def verify_password(password_hash: str | None, password: str) -> bool:
    if not password_hash:
        return False
    try:
        return PASSWORD_HASHER.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHash, TypeError):
        return False


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    row = database.query_one(
        "SELECT user_id, username, password_hash FROM users WHERE username=%s LIMIT 1",
        ((username or "").strip(),),
    )
    if not row or not verify_password(row.get("password_hash"), password):
        return None
    if PASSWORD_HASHER.check_needs_rehash(row["password_hash"]):
        database.execute(
            "UPDATE users SET password_hash=%s WHERE user_id=%s",
            (hash_password(password), row["user_id"]),
        )
    return {"user_id": row["user_id"], "username": row["username"]}


def register_user(username: str, password: str) -> dict[str, Any]:
    username = validate_username(username)
    password_hash = hash_password(password)
    try:
        user_id = database.execute(
            "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
            (username, password_hash),
        )
    except IntegrityError as exc:
        raise ValueError("该用户名已被使用") from exc
    return {"user_id": user_id, "username": username}


def _column_exists(table: str, column: str) -> bool:
    return bool(database.query_one(f"SHOW COLUMNS FROM `{table}` LIKE %s", (column,)))


def _index_exists(table: str, index_name: str) -> bool:
    return bool(database.query_one(f"SHOW INDEX FROM `{table}` WHERE Key_name=%s", (index_name,)))


def init_auth_schema() -> None:
    """Idempotently migrate the existing single-user schema."""
    if not _column_exists("users", "password_hash"):
        database.execute("ALTER TABLE users ADD COLUMN password_hash VARCHAR(255) NULL AFTER username")

    legacy = database.query_one("SELECT user_id, username, password_hash FROM users WHERE user_id=1")
    if legacy:
        conflict = database.query_one("SELECT user_id FROM users WHERE username=%s AND user_id<>1", ("jiu",))
        if conflict:
            raise RuntimeError("无法迁移旧用户：用户名 jiu 已被其他用户占用")
        updates: list[str] = []
        params: list[Any] = []
        if legacy["username"] != "jiu":
            updates.append("username=%s")
            params.append("jiu")
        if not legacy.get("password_hash"):
            updates.append("password_hash=%s")
            params.append(hash_password("1234"))
        if updates:
            params.append(1)
            database.execute(f"UPDATE users SET {', '.join(updates)} WHERE user_id=%s", tuple(params))

    if not _index_exists("users", "uq_users_username"):
        database.execute("ALTER TABLE users ADD UNIQUE INDEX uq_users_username (username)")

    database.execute(
        """
        CREATE TABLE IF NOT EXISTS web_auth_sessions (
          token_hash CHAR(64) PRIMARY KEY,
          user_id INT NOT NULL,
          created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
          expires_at DATETIME NOT NULL,
          INDEX idx_web_auth_sessions_user (user_id),
          INDEX idx_web_auth_sessions_expiry (expires_at),
          FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
        """
    )
    database.execute("DELETE FROM web_auth_sessions WHERE expires_at <= NOW()")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_web_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now() + timedelta(hours=SESSION_LIFETIME_HOURS)
    database.execute(
        "INSERT INTO web_auth_sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
        (_token_hash(token), user_id, expires_at),
    )
    return token


def set_auth_cookie(response: Response, token: str, request: Request) -> None:
    response.set_cookie(
        AUTH_COOKIE_NAME,
        token,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    response.delete_cookie(AUTH_COOKIE_NAME, path="/", httponly=True, samesite="lax")


def revoke_web_session(token: str | None) -> None:
    if token:
        database.execute("DELETE FROM web_auth_sessions WHERE token_hash=%s", (_token_hash(token),))


def current_user_from_token(token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    return database.query_one(
        """
        SELECT u.user_id, u.username
        FROM web_auth_sessions s
        JOIN users u ON u.user_id=s.user_id
        WHERE s.token_hash=%s AND s.expires_at > NOW()
        """,
        (_token_hash(token),),
    )


def require_user(health_session: str | None = Cookie(default=None)) -> dict[str, Any]:
    user = current_user_from_token(health_session)
    if not user:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def request_client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",", 1)[0].strip()
    host = forwarded or (request.client.host if request.client else "unknown")
    return f"ip:{host}"
