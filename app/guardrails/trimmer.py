"""Context and tool-output trimmer.

Two passes, both applied to a copy of the request's messages:

1. **Tool outputs** - any ``tool`` message longer than ``max_chars`` is cut down.
   JSON outputs are compacted structurally (long arrays keep their first and
   last items, long strings are shortened). Text/log outputs keep the first
   ``head_lines`` and last ``tail_lines`` lines plus every error/exception line
   from the middle, with a marker saying how much was removed.
2. **History** - if the whole conversation is still above ``history_max_tokens``,
   the oldest non-system messages are dropped (keeping the last ``keep_last``),
   never separating an assistant ``tool_calls`` message from its tool results,
   and a one-line system note records what was omitted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.models import ActionType, ChatMessage, GuardrailAction
from app.tokens import estimate_message_tokens, estimate_messages_tokens, total_chars

_KEEP_LINE = re.compile(r"(error|exception|traceback|fatal|failed|failure|panic|critical|assert)", re.IGNORECASE)
MARKER = "[tokenguard: trimmed {lines} lines / {chars} chars]"


@dataclass
class TrimReport:
    chars_before: int = 0
    chars_after: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    actions: list[GuardrailAction] = field(default_factory=list)

    @property
    def chars_trimmed(self) -> int:
        return self.chars_before - self.chars_after

    @property
    def tokens_trimmed(self) -> int:
        return self.tokens_before - self.tokens_after


def _trim_text(text: str, max_chars: int, head: int, tail: int, max_error_lines: int) -> str:
    lines = text.splitlines()
    if len(lines) > head + tail + 1:
        middle = lines[head : len(lines) - tail]
        kept_errors = [ln for ln in middle if _KEEP_LINE.search(ln)][:max_error_lines]
        removed = len(middle) - len(kept_errors)
        removed_chars = sum(len(ln) + 1 for ln in middle) - sum(len(ln) + 1 for ln in kept_errors)
        out = [*lines[:head], MARKER.format(lines=removed, chars=removed_chars)]
        if kept_errors:
            out += ["[tokenguard: error lines kept from the trimmed section]", *kept_errors]
        out += lines[len(lines) - tail :]
        result = "\n".join(out)
        if len(result) <= max_chars:
            return result
        text = result  # still too long (very long lines): fall through to char trimming
    # few, very long lines: keep head and tail characters
    keep = max(max_chars - 80, 100)
    head_chars, tail_chars = keep * 2 // 3, keep // 3
    cut = len(text) - head_chars - tail_chars
    if cut <= 0:
        return text
    return f"{text[:head_chars]}\n{MARKER.format(lines=0, chars=cut)}\n{text[-tail_chars:]}"


def _compact_json(value: Any, max_items: int, max_str: int) -> Any:
    if isinstance(value, list):
        if len(value) > max_items:
            k = max(1, max_items // 2)
            note = f"[tokenguard: {len(value) - 2 * k} of {len(value)} items trimmed]"
            value = [*value[:k], note, *value[-k:]]
        return [_compact_json(v, max_items, max_str) for v in value]
    if isinstance(value, dict):
        return {k: _compact_json(v, max_items, max_str) for k, v in value.items()}
    if isinstance(value, str) and len(value) > max_str:
        return value[: max_str // 2] + f"...[{len(value) - max_str} chars]..." + value[-max_str // 2 :]
    return value


def _trim_json(text: str, max_chars: int) -> str | None:
    """Structurally compact JSON until it fits; ``None`` if ``text`` is not JSON."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{":
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    for max_items, max_str in ((20, 400), (10, 200), (6, 120), (4, 60), (2, 40)):
        out = json.dumps(_compact_json(data, max_items, max_str), separators=(",", ":"), ensure_ascii=False)
        if len(out) <= max_chars:
            return out
    return out  # best effort; caller falls back to text trimming if still too long


class Trimmer:
    def __init__(
        self,
        max_chars: int = 4000,
        head_lines: int = 20,
        tail_lines: int = 20,
        max_error_lines: int = 20,
        history_max_tokens: int = 16000,
        keep_last: int = 8,
    ):
        self.max_chars = max_chars
        self.head_lines = head_lines
        self.tail_lines = tail_lines
        self.max_error_lines = max_error_lines
        self.history_max_tokens = history_max_tokens
        self.keep_last = keep_last
        # Agents resend their whole history every step, so the same big outputs come back
        # again and again. Trimming is a pure function of the text: cache it (bounded).
        self._trim_cached = lru_cache(maxsize=256)(self._trim_uncached)

    def trim_tool_output(self, text: str) -> str:
        """Return a shortened version of one tool output (unchanged if already short)."""
        if len(text) <= self.max_chars:
            return text
        return self._trim_cached(text)

    def _trim_uncached(self, text: str) -> str:
        out = _trim_json(text, self.max_chars)
        if out is None or len(out) > self.max_chars:
            out = _trim_text(out or text, self.max_chars, self.head_lines, self.tail_lines, self.max_error_lines)
        return out if len(out) < len(text) else text

    def apply(self, messages: list[ChatMessage]) -> tuple[list[ChatMessage], TrimReport]:
        report = TrimReport(chars_before=total_chars(messages), tokens_before=estimate_messages_tokens(messages))
        out: list[ChatMessage] = []
        for i, msg in enumerate(messages):
            if msg.role in ("tool", "function") and isinstance(msg.content, str) and len(msg.content) > self.max_chars:
                new = self.trim_tool_output(msg.content)
                if new != msg.content:
                    report.actions.append(
                        GuardrailAction(
                            type=ActionType.trim_tool_output,
                            detail={"index": i, "tool_call_id": msg.tool_call_id, "chars_before": len(msg.content),
                                    "chars_after": len(new)},
                        )
                    )
                    msg = msg.model_copy(update={"content": new})
            out.append(msg)

        out = self._trim_history(out, report)
        report.chars_after = total_chars(out)
        report.tokens_after = estimate_messages_tokens(out)
        return out, report

    def _trim_history(self, messages: list[ChatMessage], report: TrimReport) -> list[ChatMessage]:
        if estimate_messages_tokens(messages) <= self.history_max_tokens:
            return messages
        system = [m for m in messages if m.role in ("system", "developer")]
        rest = [m for m in messages if m.role not in ("system", "developer")]

        # group so an assistant tool_calls message stays with its tool results
        groups: list[list[ChatMessage]] = []
        for m in rest:
            if m.role in ("tool", "function") and groups and (
                groups[-1][0].tool_calls or groups[-1][0].role in ("tool", "function")
            ):
                groups[-1].append(m)
            else:
                groups.append([m])

        budget = self.history_max_tokens - estimate_messages_tokens(system) - 40
        kept: list[list[ChatMessage]] = []
        used = 0
        kept_msgs = 0
        for g in reversed(groups):
            g_tokens = sum(estimate_message_tokens(m) for m in g)
            if kept_msgs >= self.keep_last and used + g_tokens > budget:
                break
            kept.append(g)
            used += g_tokens
            kept_msgs += len(g)
        kept.reverse()
        dropped = groups[: len(groups) - len(kept)]
        if not dropped:
            return messages
        dropped_msgs = [m for g in dropped for m in g]
        dropped_tokens = sum(estimate_message_tokens(m) for m in dropped_msgs)
        note = ChatMessage(
            role="system",
            content=f"[tokenguard: {len(dropped_msgs)} earlier messages (~{dropped_tokens} tokens) were omitted to fit the context budget]",
        )
        report.actions.append(
            GuardrailAction(
                type=ActionType.trim_history,
                detail={"messages_dropped": len(dropped_msgs), "tokens_dropped": dropped_tokens},
            )
        )
        return [*system, note, *[m for g in kept for m in g]]
