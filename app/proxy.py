"""The gateway pipeline.

    request ──► circuit breaker ──► loop detector ──► trimmer ──► router
            ──► budget fallback ──► budget check ──► max_tokens clamp ──► reserve step
            ──► upstream (stream or not) ──► usage accounting ──► trace

``Gateway.prepare`` runs every guardrail and either returns a ``Prepared``
request ready to forward or a ``Blocked`` result. ``Gateway.complete`` and
``Gateway.stream`` forward it and do the accounting.

Consistency: each read-modify-write of a run (the check that reserves a step,
the accounting after a response, a reset) runs inside
``repo.run_transaction(run_id)``, which locks the run in the database. Two
requests for the same run - in one process or in several workers - cannot both
take its last step.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.guardrails import (
    LoopDetector,
    Trimmer,
    TrimReport,
    check_budget,
    completion_token_cap,
    effective_limits,
    usage_ratio,
)
from app.log import get_logger, now_ms
from app.models import (
    ActionType,
    ChatCompletionRequest,
    ChatMessage,
    GuardrailAction,
    GuardrailOptions,
    GuardrailViolation,
    ModelPricing,
    PricingConfig,
    RoutePolicy,
    RunLimits,
    RunState,
    RunStatus,
    TraceRecord,
    TraceStatus,
    ViolationMode,
)
from app.providers import Provider, UpstreamError
from app.router import budget_fallback, route
from app.storage import TraceRepository
from app.tokens import (
    estimate_messages_tokens,
    estimate_text_tokens,
    estimate_tools_tokens,
    total_chars,
)

log = get_logger("proxy")

# Without an explicit max_tokens, only clamp when the budget left is below this,
# so we never send an absurd max_tokens (e.g. 480000) that the upstream would reject.
CLAMP_WHEN_UNSET_BELOW = 4096


class GatewayError(Exception):
    """A request the gateway cannot serve (bad model, missing provider)."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def body(self) -> dict[str, Any]:
        return {"error": {"type": "tokenguard_invalid_request", "code": self.code, "message": self.message, "param": None}}


@dataclass
class Prepared:
    run_id: str
    step: int
    model_requested: str
    model_routed: str
    route_reason: str
    provider: Provider
    pricing: ModelPricing
    payload: dict[str, Any]
    messages: list[ChatMessage]
    client_wants_usage: bool
    t0: float
    trim: TrimReport
    actions: list[GuardrailAction] = field(default_factory=list)


@dataclass
class Blocked:
    violation: GuardrailViolation
    mode: ViolationMode
    run_id: str
    model: str
    stream: bool


class _StreamAccumulator:
    """Rebuilds the assistant message and usage from streamed chunks."""

    def __init__(self) -> None:
        self.content: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, int] | None = None

    def add(self, chunk: dict[str, Any]) -> None:
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self.content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = self.tool_calls.setdefault(
                    tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]

    def message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content) or None}
        if self.tool_calls:
            msg["tool_calls"] = [self.tool_calls[i] for i in sorted(self.tool_calls)]
        return msg


def _completion_tokens_estimate(msg: dict[str, Any]) -> int:
    n = estimate_text_tokens(msg.get("content") or "") if isinstance(msg.get("content"), str) else 0
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        n += estimate_text_tokens((fn.get("name") or "") + (fn.get("arguments") or ""))
    return n


class Gateway:
    def __init__(
        self,
        settings: Settings,
        pricing: PricingConfig,
        repo: TraceRepository,
        providers: dict[str, Provider],
    ):
        self.settings = settings
        self.pricing = pricing
        self.repo = repo
        self.providers = providers
        self.detector = LoopDetector(
            window=settings.loop_window,
            max_repeats=settings.loop_max_repeats,
            min_cycles=settings.loop_min_cycles,
            max_error_repeats=settings.loop_max_error_repeats,
        )
        self.trimmer = Trimmer(
            max_chars=settings.tool_output_max_chars,
            head_lines=settings.trim_head_lines,
            tail_lines=settings.trim_tail_lines,
            max_error_lines=settings.trim_max_error_lines,
            history_max_tokens=settings.history_max_tokens,
            keep_last=settings.history_keep_last,
        )

    # ------------------------------------------------------------------ #
    # preparation: every guardrail runs here
    # ------------------------------------------------------------------ #

    def _provider_for(self, model: str) -> Provider:
        name = self.settings.force_provider or self.pricing.models[model].provider
        provider = self.providers.get(name)
        if provider is None:
            raise GatewayError(502, "provider_not_configured", f"No provider named '{name}' is configured for model '{model}'.")
        return provider

    def prepare(self, req: ChatCompletionRequest) -> Prepared | Blocked:
        t0 = now_ms()
        s = self.settings
        opts = req.guardrail_options()
        run_id = opts.run_id or f"run_{uuid.uuid4().hex[:12]}"
        if req.model not in self.pricing.models:
            raise GatewayError(
                400, "model_not_configured",
                f"Model '{req.model}' is not in the pricing catalogue; add it to {s.pricing_path} so its cost can be tracked.",
            )
        mode: ViolationMode = opts.on_violation or s.on_violation
        # trimming does not depend on run state: do it before taking the run lock
        trimmed = self.trimmer.apply(list(req.messages)) if s.guardrails_enabled else None

        with self.repo.run_transaction(run_id) as run:
            return self._prepare_locked(req, run, opts, mode, t0, trimmed)

    def _prepare_locked(
        self,
        req: ChatCompletionRequest,
        run: RunState,
        opts: GuardrailOptions,
        mode: ViolationMode,
        t0: float,
        trimmed: tuple[list[ChatMessage], TrimReport] | None,
    ) -> Prepared | Blocked:
        """Every step that reads or changes the run; runs inside ``repo.run_transaction``."""
        s = self.settings
        run_id = run.run_id
        tools_tokens = estimate_tools_tokens(req.tools)
        messages = list(req.messages)
        actions: list[GuardrailAction] = []
        model = req.model
        route_reason = "passthrough"
        max_tokens_cap: int | None = None

        if s.guardrails_enabled and trimmed is not None:
            run.limits = effective_limits(run.limits, opts, s.default_max_steps, s.default_max_tokens, s.default_max_cost_usd)

            violation = self._check_loops(run, messages)
            if violation:
                return self._block(req, run, violation, mode, t0, ActionType.loop_block, TraceStatus.blocked_loop)

            messages, trim = trimmed
            actions += trim.actions
            est = estimate_messages_tokens(messages) + tools_tokens

            policy = opts.route_policy or s.default_route_policy
            decision = route(policy, req.model, self.pricing, messages, est, req.tools, opts.task_hint)
            model, route_reason = decision.model, decision.reason
            if policy != RoutePolicy.passthrough:
                actions.append(GuardrailAction(type=ActionType.route, detail={
                    "policy": policy.value, "from": req.model, "to": model, "score": decision.score}))

            ratio = usage_ratio(run)
            if ratio >= s.fallback_threshold:
                fb = budget_fallback(self.pricing, model)
                if fb:
                    actions.append(GuardrailAction(type=ActionType.budget_fallback, detail={
                        "from": model, "to": fb, "budget_used": round(ratio, 4), "threshold": s.fallback_threshold}))
                    route_reason += f"; budget_fallback at {ratio:.0%}"
                    model = fb

            pricing = self.pricing.models[model]
            violation = check_budget(run, pricing, est)
            if violation:
                return self._block(req, run, violation, mode, t0, ActionType.budget_block, TraceStatus.blocked_budget,
                                   model=model, extra_actions=actions)

            cap = completion_token_cap(run, pricing, est)
            requested_max = req.max_tokens or (req.model_extra or {}).get("max_completion_tokens")
            if cap is not None and ((requested_max and requested_max > cap) or (not requested_max and cap < CLAMP_WHEN_UNSET_BELOW)):
                max_tokens_cap = cap
                actions.append(GuardrailAction(type=ActionType.clamp_max_tokens, detail={"requested": requested_max, "clamped_to": cap}))
        else:
            run.limits = RunLimits()
            trim = TrimReport(chars_before=total_chars(messages), chars_after=total_chars(messages))
            trim.tokens_before = trim.tokens_after = estimate_messages_tokens(messages)

        provider = self._provider_for(model)
        run.steps += 1
        run.updated_at = time.time()
        self.repo.save_run(run)

        payload = req.upstream_payload(model, messages)
        if max_tokens_cap is not None:
            payload["max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"] = max_tokens_cap
        client_wants_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        if req.stream:
            payload["stream_options"] = {**(payload.get("stream_options") or {}), "include_usage": True}

        return Prepared(
            run_id=run_id, step=run.steps, model_requested=req.model, model_routed=model, route_reason=route_reason,
            provider=provider, pricing=self.pricing.models[model], payload=payload, messages=messages,
            client_wants_usage=client_wants_usage, t0=t0, trim=trim, actions=actions,
        )

    def _check_loops(self, run: RunState, messages: list[ChatMessage]) -> GuardrailViolation | None:
        if run.status == RunStatus.tripped:
            return GuardrailViolation(
                type="loop_detected", code="circuit_open", run_id=run.run_id,
                message=(f"Circuit breaker for run '{run.run_id}' is open ({run.tripped_reason}). "
                         f"POST /v1/runs/{run.run_id}/reset to allow it again."),
                details={"tripped_reason": run.tripped_reason},
            )
        verdict = self.detector.inspect(messages, run.loop_baseline, run.error_baseline)
        run.tool_calls_seen = max(run.tool_calls_seen, verdict.calls_seen)
        run.errors_seen = max(run.errors_seen, verdict.errors_seen)
        if not verdict.tripped:
            return None
        run.status = RunStatus.tripped
        run.tripped_reason = verdict.code
        log.warning("loop detected", extra={"event": "loop_detected", "run_id": run.run_id, "code": verdict.code,
                                            "details": verdict.details})
        return GuardrailViolation(type="loop_detected", code=verdict.code or "loop", run_id=run.run_id,
                                  message=verdict.message, details=verdict.details)

    def _block(
        self,
        req: ChatCompletionRequest,
        run: RunState,
        violation: GuardrailViolation,
        mode: ViolationMode,
        t0: float,
        action: ActionType,
        status: TraceStatus,
        model: str | None = None,
        extra_actions: list[GuardrailAction] | None = None,
    ) -> Blocked:
        run.updated_at = time.time()
        self.repo.save_run(run)
        chars = total_chars(req.messages)
        tokens = estimate_messages_tokens(req.messages)
        elapsed = now_ms() - t0
        self.repo.add_trace(TraceRecord(
            run_id=run.run_id, step=run.steps + 1, status=status, stream=req.stream, model_requested=req.model,
            model_routed=model or req.model, route_reason="blocked", latency_ms=elapsed, overhead_ms=elapsed,
            chars_before=chars, chars_after=chars, tokens_before=tokens, tokens_after=tokens,
            actions=[*(extra_actions or []), GuardrailAction(type=action, detail=violation.model_dump(exclude={"message"}))],
            error=violation.error_body()["error"],
            request_messages=[m.model_dump(exclude_none=True) for m in req.messages] if self.settings.store_payloads else None,
        ))
        log.warning("request blocked", extra={"event": "guardrail_block", "run_id": run.run_id, "type": violation.type,
                                              "code": violation.code, "mode": mode})
        return Blocked(violation=violation, mode=mode, run_id=run.run_id, model=model or req.model, stream=req.stream)

    # ------------------------------------------------------------------ #
    # forwarding + accounting
    # ------------------------------------------------------------------ #

    def _account(
        self,
        prep: Prepared,
        msg: dict[str, Any] | None,
        usage: dict[str, int] | None,
        finish_reason: str | None,
        upstream_ms: float,
        status: TraceStatus = TraceStatus.ok,
        error: dict[str, Any] | None = None,
    ) -> tuple[TraceRecord, RunState]:
        if usage:
            tin, tout, source = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), "upstream"
        elif msg is not None:
            tin = estimate_messages_tokens(prep.messages) + estimate_tools_tokens(prep.payload.get("tools"))
            tout, source = _completion_tokens_estimate(msg), "estimated"
        else:
            tin, tout, source = 0, 0, "none"
        cost = prep.pricing.cost(tin, tout)

        with self.repo.run_transaction(prep.run_id) as run:
            run.tokens_in += tin
            run.tokens_out += tout
            run.cost_usd += cost
            run.updated_at = time.time()
            self.repo.save_run(run)

        total = now_ms() - prep.t0
        trace = TraceRecord(
            run_id=prep.run_id, step=prep.step, status=status, stream=bool(prep.payload.get("stream")),
            model_requested=prep.model_requested, model_routed=prep.model_routed, route_reason=prep.route_reason,
            provider=prep.provider.name, tokens_in=tin, tokens_out=tout, usage_source=source, cost_usd=cost,
            latency_ms=round(total, 3), upstream_latency_ms=round(upstream_ms, 3),
            overhead_ms=round(max(total - upstream_ms, 0.0), 3),
            chars_before=prep.trim.chars_before, chars_after=prep.trim.chars_after,
            tokens_before=prep.trim.tokens_before, tokens_after=prep.trim.tokens_after,
            finish_reason=finish_reason, actions=prep.actions, error=error,
            request_messages=[m.model_dump(exclude_none=True) for m in prep.messages] if self.settings.store_payloads else None,
            response_message=msg if self.settings.store_payloads else None,
        )
        trace.id = self.repo.add_trace(trace)
        log.info("request", extra={
            "event": "chat_completion", "run_id": prep.run_id, "step": prep.step, "model": prep.model_routed,
            "status": status.value, "tokens_in": tin, "tokens_out": tout, "cost_usd": round(cost, 6),
            "latency_ms": trace.latency_ms, "overhead_ms": trace.overhead_ms,
            "actions": [a.type.value for a in prep.actions]})
        return trace, run

    def _extension(self, prep: Prepared, trace: TraceRecord, run: RunState) -> dict[str, Any]:
        return {
            "run_id": prep.run_id, "step": prep.step, "model_requested": prep.model_requested,
            "model_routed": prep.model_routed, "cost_usd": round(trace.cost_usd, 8), "usage_source": trace.usage_source,
            "actions": [a.model_dump(mode="json") for a in prep.actions],
            "run": {"steps": run.steps, "tokens_in": run.tokens_in, "tokens_out": run.tokens_out,
                    "cost_usd": round(run.cost_usd, 8), "limits": run.limits.model_dump()},
        }

    async def complete(self, prep: Prepared) -> dict[str, Any]:
        t_up = now_ms()
        try:
            body = await prep.provider.complete(prep.payload)
        except UpstreamError as exc:
            self._account(prep, None, None, None, now_ms() - t_up, TraceStatus.upstream_error,
                          {"status": exc.status, "body": exc.body})
            raise
        upstream_ms = now_ms() - t_up
        choice = (body.get("choices") or [{}])[0]
        trace, run = self._account(prep, choice.get("message") or {}, body.get("usage"), choice.get("finish_reason"), upstream_ms)
        body["tokenguard"] = self._extension(prep, trace, run)
        return body

    async def stream(self, prep: Prepared) -> AsyncIterator[bytes]:
        """Relay upstream SSE chunks; account usage when the stream ends (or the client leaves)."""
        acc = _StreamAccumulator()
        t_up = now_ms()
        status, error = TraceStatus.ok, None
        try:
            async for chunk in prep.provider.stream(prep.payload):
                acc.add(chunk)
                if chunk.get("usage") and not chunk.get("choices") and not prep.client_wants_usage:
                    continue  # usage-only chunk we asked for ourselves
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        except UpstreamError as exc:
            status, error = TraceStatus.upstream_error, {"status": exc.status, "body": exc.body}
            yield f"data: {json.dumps({'error': {'type': 'upstream_error', 'status': exc.status, 'body': exc.body}})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            # synchronous on purpose: runs even when the client disconnects mid-stream
            self._account(prep, acc.message(), acc.usage, acc.finish_reason, now_ms() - t_up, status, error)

    # ------------------------------------------------------------------ #
    # run management
    # ------------------------------------------------------------------ #

    def reset_run(self, run_id: str) -> RunState | None:
        """Close the circuit breaker. Loop history seen so far is ignored from now on."""
        if self.repo.get_run(run_id) is None:
            return None
        with self.repo.run_transaction(run_id) as run:
            run.status = RunStatus.active
            run.tripped_reason = None
            run.loop_baseline, run.error_baseline = run.tool_calls_seen, run.errors_seen
            run.updated_at = time.time()
            self.repo.save_run(run)
        log.info("run reset", extra={"event": "run_reset", "run_id": run_id})
        return run


def intervention_body(blocked: Blocked) -> dict[str, Any]:
    """A normal-looking completion that tells the agent to stop (``on_violation='intervene'``)."""
    v = blocked.violation
    return {
        "id": "chatcmpl-tokenguard-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": blocked.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": (
                f"[tokenguard] Stopped: {v.message} Do not retry the same action; "
                "summarize what you have so far and report back to the user.")},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "tokenguard": {"run_id": blocked.run_id, "intervention": v.model_dump()},
    }


def intervention_stream(blocked: Blocked) -> list[bytes]:
    body = intervention_body(blocked)
    base = {k: body[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    content = body["choices"][0]["message"]["content"]
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "tokenguard": body["tokenguard"]},
    ]
    return [f"data: {json.dumps(c)}\n\n".encode() for c in chunks] + [b"data: [DONE]\n\n"]
