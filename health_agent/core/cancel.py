from __future__ import annotations

import threading


class AgentCancelled(RuntimeError):
    """Raised when a running Agent task is cancelled by the user."""


def ensure_not_cancelled(cancel_event: threading.Event | None):
    if cancel_event and cancel_event.is_set():
        raise AgentCancelled("用户已停止本次执行")
