"""Message builders shared by the tests."""

from __future__ import annotations

import json
from typing import Any

from app.models import ChatMessage


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def call(name: str, args: dict | str, cid: str = "c1") -> dict:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}]}


def result(text: str, cid: str = "c1") -> dict:
    return {"role": "tool", "tool_call_id": cid, "content": text}


def msgs(*raw: dict) -> list[ChatMessage]:
    return [ChatMessage.model_validate(m) for m in raw]


def body(messages: list[dict], model: str = "mock-large", **extra: Any) -> dict:
    return {"model": model, "messages": messages, **extra}
