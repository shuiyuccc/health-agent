import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


def compact_json(data: Any, max_chars: int = 180) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":"))
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def pretty_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str, indent=2)


def short_text(data: Any, max_chars: int = 20) -> str:
    if isinstance(data, str):
        text = data
    else:
        text = json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":"))
    text = text.replace("\n", " ").replace("\r", " ")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def summarize_messages(messages: list[dict]) -> str:
    parts = []
    for msg in messages[-4:]:
        role = msg.get("role")
        content = msg.get("content")
        if content:
            parts.append(f"{role}:{short_text(content, 28)}")
        elif msg.get("tool_calls"):
            parts.append(f"{role}:tool_calls={len(msg.get('tool_calls') or [])}")
        else:
            parts.append(f"{role}:空")
    return " | ".join(parts)


class SessionLogger:
    def __init__(
        self,
        log_dir: str | os.PathLike = "logs",
        event_callback: Callable[[dict[str, Any]], None] | None = None,
        log_name: str | None = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if log_name:
            self.path = self.log_dir / f"{log_name}.log"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = self.log_dir / f"session_{timestamp}.log"
        self.line_no = 0
        self.event_callback = event_callback
        self.line("SESSION_START", f"log_file={self.path}", terminal=False)

    def line(self, tag: str, message: str, terminal: bool = True, file_payload: Any | None = None):
        self.line_no += 1
        text = f"{self.line_no:04d} [{tag}] {message}"
        with self.path.open("a", encoding="utf-8") as f:
            if file_payload is None:
                f.write(text + "\n")
            else:
                f.write(f"{self.line_no:04d} [{tag}]\n")
                if isinstance(file_payload, str):
                    f.write(file_payload + "\n")
                else:
                    f.write(pretty_json(file_payload) + "\n")
        if self.event_callback:
            self.event_callback(
                {
                    "line_no": self.line_no,
                    "tag": tag,
                    "summary": message,
                    "payload": file_payload,
                    "log_text": text,
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
        if terminal:
            print(text)

    def log_user_message(self, text: str):
        self.line("USER", short_text(text, 80), file_payload={"content": text})

    def log_agent_message(self, text: str, terminal: bool = True):
        self.line("AGENT", short_text(text, 120), terminal=terminal, file_payload={"content": text})

    def log_router(self, mode: str, reason: str):
        self.line("ROUTER", f"{mode} | {reason}", file_payload={"mode": mode, "reason": reason})

    def log_model_input(self, messages: list[dict]):
        self.line("MODEL_INPUT", summarize_messages(messages), file_payload={"messages": messages})

    def log_model_output(self, content: str | None, tool_calls: list[dict], prompt_tokens: int = 0, max_tokens: int = 0):
        names = [tc.get("name", "") for tc in tool_calls]
        token_info = ""
        if max_tokens > 0:
            pct = prompt_tokens / max_tokens * 100
            token_info = f"[{prompt_tokens}, {pct:.1f}%] "
        if names:
            self.line(
                "MODEL_OUTPUT",
                f"{token_info}content={short_text(content or '', 40)} | tool_calls={names}",
                file_payload={"content": content or "", "tool_calls": tool_calls, "prompt_tokens": prompt_tokens, "max_context_tokens": max_tokens},
            )
        else:
            self.line(
                "MODEL_OUTPUT",
                f"{token_info}content={short_text(content or '', 120)} | tool_calls=[]",
                file_payload={"content": content or "", "tool_calls": [], "prompt_tokens": prompt_tokens, "max_context_tokens": max_tokens},
            )

    def log_model_fallback(self, content: str):
        self.line(
            "MODEL_FALLBACK",
            short_text(content, 100),
            file_payload={
                "reason": "模型直接返回 content（无 tool_calls），已将 content 作为最终答案。",
                "content": content,
            },
        )

    def log_plan(self, steps: list[str]):
        joined = " / ".join([f"{i+1}.{step}" for i, step in enumerate(steps)])
        self.line("PLAN", short_text(joined, 180), file_payload={"steps": steps})

    def log_step_start(self, index: int, total: int, step: str):
        self.line("STEP_START", f"{index}/{total} {short_text(step, 80)}", file_payload={"index": index, "total": total, "step": step})

    def log_step_result(self, index: int, result: str):
        self.line("STEP_RESULT", f"{index} {short_text(result, 80)}", file_payload={"index": index, "result": result})

    def log_tool_call(self, name: str, arguments: dict):
        self.line(
            "TOOL_CALL",
            f"{name} args={compact_json(arguments, 160)}",
            file_payload={"name": name, "arguments": arguments},
        )

    def log_tool_result(self, name: str, result: Any):
        if result == [] or result == {} or result is None:
            preview = "空结果，请检查工具参数或数据库是否有匹配数据"
        else:
            preview = short_text(result, 24)
        self.line(
            "TOOL_RESULT",
            f"{name} result={preview}",
            file_payload={"name": name, "result": result},
        )

    def log_thought(self, reasoning: str):
        self.line("THOUGHT", short_text(reasoning, 100), file_payload=reasoning)

    def log_follow_up(self, question: str, answer: str):
        self.line("ASK", short_text(question, 100), file_payload={"question": question})
        self.line("FOLLOW_UP_ANSWER", short_text(answer, 100), file_payload={"answer": answer})

    def log_finish(self, answer: str):
        self.line("FINISH", short_text(answer, 120), file_payload={"answer": answer})

    def log_compress(self, before_count: int, after_count: int):
        self.line("COMPRESS", f"历史对话 {before_count} 条 → {after_count} 条")

    def finish(self):
        self.line("SESSION_END", f"log_file={self.path}", terminal=False)
