"""
Feishu document helpers used by Agent tools.

The Agent should call these Python helpers instead of improvising curl or
PowerShell commands through run_terminal.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

import health_agent.config as config


FEISHU_API_BASE = "https://open.feishu.cn/open-apis"
FEISHU_DOC_BASE_URL = os.getenv("FEISHU_DOC_BASE_URL", "https://bytedance.feishu.cn/docx")

_token_cache: str | None = None
_token_expires_at = 0.0


class FeishuToolError(RuntimeError):
    def __init__(self, stage: str, message: str, raw: Any | None = None):
        super().__init__(message)
        self.stage = stage
        self.raw = raw


def _credentials() -> tuple[str, str]:
    app_id = os.getenv("FEISHU_APP_ID") or getattr(config, "FEISHU_APP_ID", "")
    app_secret = os.getenv("FEISHU_APP_SECRET") or getattr(config, "FEISHU_APP_SECRET", "")
    if not app_id or not app_secret:
        raise FeishuToolError(
            "config",
            "缺少飞书应用凭证，请配置环境变量 FEISHU_APP_ID / FEISHU_APP_SECRET，或在 config.py 中配置。",
        )
    return app_id, app_secret


def _explain_feishu_error(stage: str, data: dict[str, Any]) -> str:
    code = data.get("code")
    msg = data.get("msg") or data.get("message") or "unknown error"
    hints = {
        99991661: "缺少或无效的 access token。请确认工具重新获取 token，并检查应用凭证。",
        99991663: "access token 可能已过期，请重新获取 token。",
        99991664: "应用权限不足或 token 类型不匹配，请检查飞书开放平台权限。",
        1770002: "文档权限不足，请检查是否开通 docx 文档相关权限。",
        230001: "请求参数格式不符合飞书 API 要求。",
    }
    hint = hints.get(code, "请查看飞书开放平台错误码，并确认应用权限已经发布生效。")
    return f"{stage}失败：code={code}, msg={msg}。{hint}"


def get_tenant_access_token(force_refresh: bool = False) -> str:
    global _token_cache, _token_expires_at
    if not force_refresh and _token_cache and time.time() < _token_expires_at:
        return _token_cache

    app_id, app_secret = _credentials()
    resp = requests.post(
        f"{FEISHU_API_BASE}/auth/v3/tenant_access_token/internal",
        json={"app_id": app_id, "app_secret": app_secret},
        headers={"Content-Type": "application/json; charset=utf-8"},
        timeout=15,
    )
    data = resp.json()
    if data.get("code") != 0:
        raise FeishuToolError("token", _explain_feishu_error("获取 tenant_access_token", data), data)

    _token_cache = data["tenant_access_token"]
    _token_expires_at = time.time() + int(data.get("expire", 7200)) - 300
    return _token_cache


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }


def _markdown_to_text_blocks(markdown: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for line in markdown.splitlines():
        text = line.strip()
        if not text:
            continue
        blocks.append(
            {
                "block_type": 2,
                "text": {
                    "elements": [
                        {
                            "text_run": {
                                "content": text,
                                "text_element_style": {},
                            }
                        }
                    ],
                    "style": {},
                },
            }
        )
    return blocks[:100]


def _write_doc_content(document_id: str, token: str, content_markdown: str) -> dict[str, Any]:
    blocks = _markdown_to_text_blocks(content_markdown)
    if not blocks:
        return {"saved": False, "reason": "正文为空，已跳过写入。"}

    resp = requests.post(
        f"{FEISHU_API_BASE}/docx/v1/documents/{document_id}/blocks/{document_id}/children",
        json={"children": blocks},
        headers=_headers(token),
        timeout=20,
    )
    data = resp.json()
    if data.get("code") != 0:
        return {
            "saved": False,
            "error": _explain_feishu_error("写入文档正文", data),
            "raw": data,
        }
    return {"saved": True, "block_count": len(blocks), "raw": data.get("data", {})}


def create_feishu_doc(title: str, content_markdown: str = "") -> dict[str, Any]:
    """Create a Feishu Docx document and optionally write simple text content."""
    title = (title or "").strip() or "HealthMemory 文档"
    token = get_tenant_access_token(force_refresh=True)

    resp = requests.post(
        f"{FEISHU_API_BASE}/docx/v1/documents",
        json={"title": title},
        headers=_headers(token),
        timeout=20,
    )
    data = resp.json()
    if data.get("code") != 0:
        raise FeishuToolError("create_doc", _explain_feishu_error("创建飞书文档", data), data)

    doc = data.get("data", {}).get("document", {}) or {}
    document_id = doc.get("document_id") or doc.get("token") or data.get("data", {}).get("document_id")
    url = doc.get("url") or doc.get("share_url")
    if document_id and not url:
        url = f"{FEISHU_DOC_BASE_URL}/{document_id}"
    if not document_id:
        raise FeishuToolError("create_doc", "飞书返回成功，但没有 document_id，无法生成文档链接。", data)

    content_status = {"saved": False, "reason": "未提供正文，已创建空文档。"}
    if content_markdown.strip():
        content_status = _write_doc_content(document_id, token, content_markdown)

    return {
        "success": True,
        "title": title,
        "document_id": document_id,
        "url": url,
        "content_status": content_status,
        "note": "文档创建使用专用飞书工具完成；如果正文写入失败，文档链接仍然可用。",
    }


def create_feishu_doc_tool(title: str, content_markdown: str = "") -> dict[str, Any]:
    try:
        return create_feishu_doc(title, content_markdown)
    except FeishuToolError as exc:
        return {
            "success": False,
            "stage": exc.stage,
            "error": str(exc),
            "raw": exc.raw,
            "retryable": exc.stage in {"token", "create_doc"},
        }
    except requests.RequestException as exc:
        return {
            "success": False,
            "stage": "network",
            "error": f"调用飞书 API 网络失败：{exc}",
            "retryable": True,
        }
    except Exception as exc:
        return {
            "success": False,
            "stage": "unknown",
            "error": f"创建飞书文档异常：{exc}",
            "retryable": False,
        }
