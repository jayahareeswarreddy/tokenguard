"""Deterministic loop and thrash detection.

Agents send their whole history with every request, so the detector reads the
sequence of tool calls (assistant ``tool_calls``) and tool results in the
request itself. No model, no randomness: the same history always gives the same
verdict.

Each tool call becomes a signature ``sha256(name + canonical JSON arguments)``.
Canonical arguments are the parsed JSON re-dumped with sorted keys and no
whitespace, so ``{"b":1, "a":2}`` and ``{"a":2,"b":1}`` hash the same.
Each tool result that looks like an error becomes an error signature: the error
line with numbers, quoted strings, hex ids and paths masked, so
``Timeout after 3012ms on /tmp/a1`` and ``Timeout after 2987ms on /tmp/b7`` match.

Within a sliding window of the most recent signatures it trips on:

* ``repeated_tool_call`` - the same call ``max_repeats`` times in a row;
* ``oscillation`` - a cycle of period 2..``window//min_cycles`` (A B A B A B,
  A B C A B C ...) repeated ``min_cycles`` times at the end of the history;
* ``error_thrash`` - the same error signature ``max_error_repeats`` times,
  even if the calls that produced it differ (the agent keeps tweaking arguments
  and hitting the same wall).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from app.models import ChatMessage

_ERROR_LINE = re.compile(r"(error|exception|traceback|fatal|failed|failure|panic|denied|timed? ?out)", re.IGNORECASE)
_MASKS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE), "<uuid>"),
    (re.compile(r"0x[0-9a-f]+", re.IGNORECASE), "<hex>"),
    (re.compile(r"(\"[^\"]*\"|'[^']*')"), "<str>"),
    (re.compile(r"(?:[A-Za-z]:)?(?:[\\/][\w.\-]+){2,}"), "<path>"),
    (re.compile(r"\b[0-9a-f]{12,}\b", re.IGNORECASE), "<id>"),
    (re.compile(r"\d+(\.\d+)?"), "<n>"),
    (re.compile(r"\s+"), " "),
]


def canonical_arguments(arguments: str) -> str:
    """Canonical form of a tool call's JSON arguments (falls back to whitespace-normalized text)."""
    try:
        return json.dumps(json.loads(arguments or "{}"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return " ".join((arguments or "").split())


def tool_call_signature(name: str, arguments: str) -> str:
    raw = f"{name}\x00{canonical_arguments(arguments)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1024)  # tool results are resent every step; the signature is a pure function
def error_signature(text: str) -> str | None:
    """Signature of the error in a tool result, or ``None`` if it does not look like an error."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    matches = [ln for ln in lines if _ERROR_LINE.search(ln)]
    if not matches:
        return None
    line = matches[-1]  # last error line: for tracebacks that's the exception itself
    norm = line.lower()
    for pattern, repl in _MASKS:
        norm = pattern.sub(repl, norm)
    norm = norm.strip()[:200]
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CallEvent:
    signature: str
    name: str
    arguments: str


@dataclass
class LoopVerdict:
    tripped: bool
    code: str | None = None
    message: str = ""
    details: dict = field(default_factory=dict)
    calls_seen: int = 0  # tool calls in the whole request
    errors_seen: int = 0  # tool-result errors in the whole request


def extract_events(messages: list[ChatMessage]) -> tuple[list[CallEvent], list[str]]:
    """Tool-call events and tool-result error signatures, oldest first."""
    calls: list[CallEvent] = []
    errors: list[str] = []
    for msg in messages:
        if msg.role == "assistant":
            for tc in msg.tool_calls or []:
                calls.append(
                    CallEvent(tool_call_signature(tc.function.name, tc.function.arguments), tc.function.name, tc.function.arguments)
                )
        elif msg.role in ("tool", "function"):
            sig = error_signature(msg.text())
            if sig:
                errors.append(sig)
    return calls, errors


class LoopDetector:
    """Stateless detector; the caller keeps per-run baselines (see ``RunState.loop_baseline``)."""

    def __init__(self, window: int = 8, max_repeats: int = 3, min_cycles: int = 3, max_error_repeats: int = 3):
        self.window = window
        self.max_repeats = max_repeats
        self.min_cycles = min_cycles
        self.max_error_repeats = max_error_repeats

    def inspect(self, messages: list[ChatMessage], call_baseline: int = 0, error_baseline: int = 0) -> LoopVerdict:
        calls, errors = extract_events(messages)
        recent = calls[call_baseline:][-self.window :]
        recent_errors = errors[error_baseline:][-self.window :]

        verdict = self._repeated(recent) or self._oscillation(recent) or self._error_thrash(recent_errors)
        if verdict:
            verdict.details.update(total_tool_calls=len(calls), window=self.window)
        else:
            verdict = LoopVerdict(tripped=False)
        verdict.calls_seen, verdict.errors_seen = len(calls), len(errors)
        return verdict

    def _repeated(self, recent: list[CallEvent]) -> LoopVerdict | None:
        if len(recent) < self.max_repeats:
            return None
        tail = recent[-self.max_repeats :]
        if len({e.signature for e in tail}) == 1:
            ev = tail[-1]
            return LoopVerdict(
                True,
                "repeated_tool_call",
                f"Tool '{ev.name}' was called {self.max_repeats} times in a row with identical arguments.",
                {"tool": ev.name, "arguments": canonical_arguments(ev.arguments), "signature": ev.signature,
                 "repeats": self.max_repeats},
            )
        return None

    def _oscillation(self, recent: list[CallEvent]) -> LoopVerdict | None:
        sigs = [e.signature for e in recent]
        for period in range(2, self.window // self.min_cycles + 1):
            span = period * self.min_cycles
            if len(sigs) < span:
                break
            tail = sigs[-span:]
            cycle = tail[:period]
            if len(set(cycle)) > 1 and all(tail[i] == cycle[i % period] for i in range(span)):
                names = [e.name for e in recent[-span:][:period]]
                return LoopVerdict(
                    True,
                    "oscillation",
                    f"Agent is cycling through the same {period} tool calls ({' -> '.join(names)}) "
                    f"{self.min_cycles} times.",
                    {"period": period, "cycle": names, "cycles": self.min_cycles},
                )
        return None

    def _error_thrash(self, recent_errors: list[str]) -> LoopVerdict | None:
        counts: dict[str, int] = {}
        for sig in recent_errors:
            counts[sig] = counts.get(sig, 0) + 1
            if counts[sig] >= self.max_error_repeats:
                return LoopVerdict(
                    True,
                    "error_thrash",
                    f"The same tool error came back {counts[sig]} times in the last {len(recent_errors)} tool results.",
                    {"error_signature": sig, "repeats": counts[sig]},
                )
        return None
