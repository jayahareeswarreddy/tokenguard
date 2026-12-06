"""Core data models for tokenguard.

Everything that crosses a boundary (HTTP, storage, config) is a Pydantic v2 model.
The OpenAI request models use ``extra="allow"`` so unknown OpenAI parameters
(``temperature``, ``response_format``, ``seed`` ...) pass through to the upstream
provider untouched.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# OpenAI-compatible request / response shapes
# --------------------------------------------------------------------------- #


class FunctionCall(BaseModel):
    """The ``function`` part of a tool call. ``arguments`` is a JSON string."""

    model_config = ConfigDict(extra="allow")

    name: str
    arguments: str = "{}"


class ToolCall(BaseModel):
    """One entry of an assistant message's ``tool_calls`` list."""

    model_config = ConfigDict(extra="allow")

    id: str = ""
    type: str = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    """An OpenAI chat message. ``content`` may be a string or a list of parts."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    def text(self) -> str:
        """Return the textual content, joining multi-part content."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "\n".join(
            str(part.get("text", "")) for part in self.content if isinstance(part, dict)
        )


class RoutePolicy(str, Enum):
    """How the router picks a model."""

    passthrough = "passthrough"
    cheap_first = "cheap_first"
    balanced = "balanced"
    quality_first = "quality_first"


ViolationMode = Literal["error", "intervene"]


class GuardrailOptions(BaseModel):
    """Per-request guardrail metadata.

    Sent as a ``tokenguard`` object in the request body (``extra_body`` with the
    OpenAI SDK). ``max_tokens`` here is the *run-level* token budget, not the
    OpenAI per-completion ``max_tokens``.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    max_steps: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0)
    route_policy: RoutePolicy | None = None
    task_hint: str | None = Field(
        default=None, description="Free-text hint for the router, e.g. 'simple', 'code', 'reasoning'."
    )
    on_violation: ViolationMode | None = None


# Top-level shorthand fields accepted besides the ``tokenguard`` object. They are
# stripped before forwarding. ``max_tokens`` is deliberately NOT one of them: at
# the top level it keeps its OpenAI meaning.
SHORTHAND_FIELDS = ("run_id", "max_steps", "max_cost_usd", "route_policy", "task_hint", "on_violation")


class ChatCompletionRequest(BaseModel):
    """OpenAI ``/v1/chat/completions`` request plus tokenguard metadata."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tokenguard: GuardrailOptions | None = None

    # shorthand aliases (see SHORTHAND_FIELDS)
    run_id: str | None = None
    max_steps: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0)
    route_policy: RoutePolicy | None = None
    task_hint: str | None = None
    on_violation: ViolationMode | None = None

    def guardrail_options(self) -> GuardrailOptions:
        """Merge the ``tokenguard`` object with top-level shorthand fields (object wins)."""
        merged: dict[str, Any] = {k: getattr(self, k) for k in SHORTHAND_FIELDS if getattr(self, k) is not None}
        if self.tokenguard is not None:
            merged.update(self.tokenguard.model_dump(exclude_none=True))
        return GuardrailOptions(**merged)

    def upstream_payload(self, model: str, messages: list[ChatMessage]) -> dict[str, Any]:
        """Build the body sent upstream: OpenAI fields only, tokenguard fields removed."""
        body = self.model_dump(exclude_none=True, exclude={"tokenguard", "messages", *SHORTHAND_FIELDS})
        body["model"] = model
        body["messages"] = [m.model_dump(exclude_none=True) for m in messages]
        return body


class Usage(BaseModel):
    """Token usage for one completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# --------------------------------------------------------------------------- #
# Pricing / model catalogue
# --------------------------------------------------------------------------- #

Tier = Literal["cheap", "balanced", "quality"]


class ModelPricing(BaseModel):
    """Price and routing metadata for one model. Prices are USD per 1M tokens."""

    provider: str
    tier: Tier
    input_per_1m: float = Field(ge=0)
    output_per_1m: float = Field(ge=0)
    context_window: int = Field(default=128_000, gt=0)

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimated USD cost of a completion."""
        return (prompt_tokens * self.input_per_1m + completion_tokens * self.output_per_1m) / 1_000_000


class PricingConfig(BaseModel):
    """Contents of ``config/models.json``."""

    default_model: str
    fallback_model: str
    models: dict[str, ModelPricing]

    def get(self, model: str) -> ModelPricing | None:
        return self.models.get(model)


# --------------------------------------------------------------------------- #
# Run state, guardrail actions and traces
# --------------------------------------------------------------------------- #


class RunStatus(str, Enum):
    active = "active"
    tripped = "tripped"  # loop circuit breaker open


class RunLimits(BaseModel):
    """Effective limits for a run. ``None`` means unlimited."""

    max_steps: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None


class RunState(BaseModel):
    """Cumulative accounting for one ``run_id``."""

    run_id: str
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    limits: RunLimits = Field(default_factory=RunLimits)
    status: RunStatus = RunStatus.active
    tripped_reason: str | None = None
    # number of tool-call signatures to ignore (set on reset so old history does not re-trip)
    loop_baseline: int = 0
    error_baseline: int = 0
    # most tool calls / tool errors any request of this run carried (reset moves the baseline here)
    tool_calls_seen: int = 0
    errors_seen: int = 0

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out


class ActionType(str, Enum):
    trim_tool_output = "trim_tool_output"
    trim_history = "trim_history"
    route = "route"
    budget_fallback = "budget_fallback"
    clamp_max_tokens = "clamp_max_tokens"
    budget_block = "budget_block"
    loop_block = "loop_block"
    circuit_open = "circuit_open"


class GuardrailAction(BaseModel):
    """One thing a guardrail did to a request."""

    type: ActionType
    detail: dict[str, Any] = Field(default_factory=dict)


class TraceStatus(str, Enum):
    ok = "ok"
    blocked_budget = "blocked_budget"
    blocked_loop = "blocked_loop"
    upstream_error = "upstream_error"


class TraceRecord(BaseModel):
    """One request/step through the gateway."""

    id: int | None = None
    run_id: str
    step: int
    ts: float = Field(default_factory=time.time)
    status: TraceStatus = TraceStatus.ok
    stream: bool = False
    model_requested: str
    model_routed: str
    route_reason: str = ""
    provider: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    usage_source: Literal["upstream", "estimated", "none"] = "none"
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    upstream_latency_ms: float = 0.0
    overhead_ms: float = 0.0
    chars_before: int = 0
    chars_after: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    finish_reason: str | None = None
    actions: list[GuardrailAction] = Field(default_factory=list)
    error: dict[str, Any] | None = None
    request_messages: list[dict[str, Any]] | None = None
    response_message: dict[str, Any] | None = None


class RunReport(BaseModel):
    """Response body of ``GET /v1/runs/{run_id}``."""

    run: RunState
    traces: list[TraceRecord]


class GuardrailViolation(BaseModel):
    """Structured reason a request was stopped."""

    type: Literal["budget_exceeded", "loop_detected"]
    code: str  # e.g. max_steps, max_cost_usd, repeated_tool_call, oscillation, error_thrash, circuit_open
    message: str
    run_id: str
    limit: float | int | None = None
    current: float | int | None = None
    projected: float | int | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    def http_status(self) -> int:
        return 429 if self.type == "budget_exceeded" else 409

    def error_body(self) -> dict[str, Any]:
        """OpenAI-style ``{"error": {...}}`` body."""
        return {"error": {"type": f"tokenguard_{self.type}", **self.model_dump(exclude={"type"}), "param": None}}
