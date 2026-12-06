"""Token estimation.

tokenguard prefers the ``usage`` the upstream reports. When there is none (mock
provider, or a streaming upstream that does not send usage) and for *pre-flight*
budget checks it uses this estimator: ~4 characters per token plus a small
per-message overhead, which is the usual rule of thumb for English text and
JSON with BPE tokenizers. It is deterministic, dependency-free and errs high on
code and JSON, which is the safe direction for a budget guard.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable

from app.models import ChatMessage

CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD = 4  # role + separators


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def message_chars(msg: ChatMessage) -> int:
    """Characters that reach the model for one message (content + tool-call arguments)."""
    n = len(msg.text())
    for tc in msg.tool_calls or []:
        n += len(tc.function.name) + len(tc.function.arguments)
    return n


def estimate_message_tokens(msg: ChatMessage) -> int:
    return MESSAGE_OVERHEAD + math.ceil(message_chars(msg) / CHARS_PER_TOKEN)


def estimate_messages_tokens(messages: Iterable[ChatMessage]) -> int:
    return sum(estimate_message_tokens(m) for m in messages) + 3  # reply priming


def total_chars(messages: Iterable[ChatMessage]) -> int:
    return sum(message_chars(m) for m in messages)


def estimate_tools_tokens(tools: list[dict] | None) -> int:
    """Tool schemas are sent with every request and count as prompt tokens."""
    if not tools:
        return 0
    return estimate_text_tokens(json.dumps(tools, separators=(",", ":")))
