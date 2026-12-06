"""Upstream providers.

``OpenAICompatibleProvider`` forwards to any ``/v1/chat/completions`` endpoint
(OpenAI, Azure-style gateways, vLLM, Ollama, LM Studio ...). ``MockProvider``
answers locally and deterministically so the gateway, tests and benchmarks run
offline with no API key. Pass a ``responder`` to script its replies.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

import httpx

from app.models import ChatMessage
from app.tokens import estimate_messages_tokens, estimate_text_tokens, estimate_tools_tokens


class UpstreamError(Exception):
    """The upstream answered with an error status or could not be reached."""

    def __init__(self, status: int, body: Any):
        super().__init__(f"upstream error {status}")
        self.status = status
        self.body = body


class Provider(Protocol):
    name: str

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Non-streaming completion; returns the OpenAI response body."""
        ...

    def stream(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Streaming completion; yields parsed ``chat.completion.chunk`` objects."""
        ...

    async def aclose(self) -> None: ...


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        timeout_s: float = 60.0,
        name: str = "openai",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.name = name
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s, transport=transport
        )

    @staticmethod
    def _error_body(resp: httpx.Response) -> Any:
        try:
            return resp.json()
        except ValueError:
            return resp.text[:2000]

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise UpstreamError(502, {"message": f"{type(exc).__name__}: {exc}"}) from exc
        if resp.status_code >= 400:
            raise UpstreamError(resp.status_code, self._error_body(resp))
        return resp.json()

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    raise UpstreamError(resp.status_code, self._error_body(resp))
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if data:
                        yield json.loads(data)
        except httpx.HTTPError as exc:
            raise UpstreamError(502, {"message": f"{type(exc).__name__}: {exc}"}) from exc

    async def aclose(self) -> None:
        await self._client.aclose()


Responder = Callable[[dict[str, Any]], dict[str, Any]]


def default_responder(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic stand-in for a model.

    With tools and a user message last, it calls the first tool once; otherwise it
    answers in text.
    """
    messages = payload.get("messages", [])
    last = messages[-1] if messages else {}
    tools = payload.get("tools") or []
    if tools and last.get("role") == "user":
        fn = tools[0].get("function", {}).get("name", "tool")
        query = str(last.get("content") or "")[:64]
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_" + uuid.uuid5(uuid.NAMESPACE_URL, fn + query).hex[:12], "type": "function",
                 "function": {"name": fn, "arguments": json.dumps({"query": query})}}
            ],
        }
    user_text = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), "")
    return {"role": "assistant", "content": f"Mock answer to: {user_text[:120]}"}


class MockProvider:
    """Offline provider. Usage is estimated with ``app.tokens``."""

    def __init__(
        self,
        responder: Responder | None = None,
        latency_s: float = 0.0,
        report_usage: bool = True,
        name: str = "mock",
    ):
        self.name = name
        self.responder = responder or default_responder
        self.latency_s = latency_s
        self.report_usage = report_usage
        self.calls: list[dict[str, Any]] = []

    def _answer(self, payload: dict[str, Any]) -> tuple[dict[str, Any], str, dict[str, int]]:
        self.calls.append(payload)
        msg = dict(self.responder(payload))
        msg.setdefault("role", "assistant")
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        limit = payload.get("max_tokens") or payload.get("max_completion_tokens")
        if limit and isinstance(msg.get("content"), str) and estimate_text_tokens(msg["content"]) > limit:
            msg["content"] = msg["content"][: limit * 4]
            finish = "length"
        prompt = estimate_messages_tokens(ChatMessage.model_validate(m) for m in payload.get("messages", []))
        prompt += estimate_tools_tokens(payload.get("tools"))
        completion = estimate_text_tokens(msg.get("content") or "") + sum(
            estimate_text_tokens(tc["function"]["name"] + tc["function"]["arguments"]) for tc in msg.get("tool_calls") or []
        )
        usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
        return msg, finish, usage

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        msg, finish, usage = self._answer(payload)
        body: dict[str, Any] = {
            "id": "chatcmpl-mock-" + uuid.uuid4().hex[:12],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload["model"],
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        }
        if self.report_usage:
            body["usage"] = usage
        return body

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        msg, finish, usage = self._answer(payload)
        cid, created, model = "chatcmpl-mock-" + uuid.uuid4().hex[:12], int(time.time()), payload["model"]

        def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

        yield chunk({"role": "assistant", "content": ""})
        content = msg.get("content") or ""
        for i in range(0, len(content), 16):
            yield chunk({"content": content[i : i + 16]})
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            args = tc["function"]["arguments"]
            half = len(args) // 2
            yield chunk({"tool_calls": [{"index": idx, "id": tc.get("id", ""), "type": "function",
                                         "function": {"name": tc["function"]["name"], "arguments": args[:half]}}]})
            yield chunk({"tool_calls": [{"index": idx, "function": {"arguments": args[half:]}}]})
        yield chunk({}, finish)
        if self.report_usage and (payload.get("stream_options") or {}).get("include_usage"):
            yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [], "usage": usage}

    async def aclose(self) -> None:
        return None
