"""Model routing and budget fallback.

Routing is deterministic: a heuristic complexity score (prompt size, reasoning
or code keywords, code blocks, number of tools, optional ``task_hint``) picks a
tier, and the cheapest model of that tier that fits the prompt in its context
window is used. Routing never leaves the requested model's provider.

Policies
--------
``passthrough``   use the requested model (default).
``cheap_first``   cheap tier unless the prompt is clearly hard (score >= 0.6), then balanced.
``balanced``      cheap < 0.3 <= balanced < 0.65 <= quality.
``quality_first`` quality tier unless the prompt is trivial (score < 0.1).

Budget fallback: once a run has used ``fallback_threshold`` of its token or cost
budget, the routed model is replaced by a cheaper one (the catalogue's
``fallback_model`` if it shares the provider, else the cheapest model of that
provider).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.models import ChatMessage, ModelPricing, PricingConfig, RoutePolicy, Tier

TIER_ORDER: list[Tier] = ["cheap", "balanced", "quality"]
_HARD_WORDS = re.compile(
    r"\b(prove|derive|analy[sz]e|architecture|design|refactor|debug|optimi[sz]e|step[- ]by[- ]step|"
    r"trade-?offs?|reason|plan|algorithm|complexity|migrate|security|root cause)\b",
    re.IGNORECASE,
)
_SIMPLE_HINTS = {"simple", "trivial", "chat", "classify", "extract", "summarize", "lookup"}
_HARD_HINTS = {"complex", "reasoning", "code", "plan", "math", "analysis", "hard"}


@dataclass
class RouteDecision:
    model: str
    reason: str
    score: float | None = None


def complexity_score(messages: list[ChatMessage], est_tokens: int, tools: list | None, task_hint: str | None) -> float:
    """0.0 (trivial) .. 1.0 (hard). Looks at the last user message and overall size."""
    last_user = next((m.text() for m in reversed(messages) if m.role == "user"), "")
    score = min(est_tokens / 8000, 1.0) * 0.35
    hard_hits = len({w.lower() for w in _HARD_WORDS.findall(last_user)})
    score += min(hard_hits, 3) * 0.12
    if "```" in last_user:
        score += 0.15
    if len(last_user) > 1500:
        score += 0.1
    if tools and len(tools) >= 5:
        score += 0.1
    hint = (task_hint or "").strip().lower()
    if hint in _HARD_HINTS:
        score += 0.4
    elif hint in _SIMPLE_HINTS:
        score *= 0.4
    return round(max(0.0, min(score, 1.0)), 3)


def _blended(p: ModelPricing) -> float:
    return p.input_per_1m + p.output_per_1m


def _pick_in_tier(cfg: PricingConfig, provider: str, tier: Tier, est_tokens: int) -> str | None:
    """Cheapest model of ``tier`` (or the next tier up) on ``provider`` whose context fits."""
    for t in TIER_ORDER[TIER_ORDER.index(tier) :]:
        fits = [
            (name, p)
            for name, p in cfg.models.items()
            if p.provider == provider and p.tier == t and p.context_window >= est_tokens * 1.1
        ]
        if fits:
            return min(fits, key=lambda np: (_blended(np[1]), np[0]))[0]
    return None


def route(
    policy: RoutePolicy,
    requested: str,
    cfg: PricingConfig,
    messages: list[ChatMessage],
    est_tokens: int,
    tools: list | None = None,
    task_hint: str | None = None,
) -> RouteDecision:
    if policy == RoutePolicy.passthrough:
        return RouteDecision(requested, "passthrough")
    provider = cfg.models[requested].provider
    score = complexity_score(messages, est_tokens, tools, task_hint)
    if policy == RoutePolicy.cheap_first:
        tier: Tier = "cheap" if score < 0.6 else "balanced"
    elif policy == RoutePolicy.balanced:
        tier = "cheap" if score < 0.3 else "balanced" if score < 0.65 else "quality"
    else:  # quality_first
        tier = "quality" if score >= 0.1 else "balanced"
    chosen = _pick_in_tier(cfg, provider, tier, est_tokens) or requested
    return RouteDecision(chosen, f"{policy.value}: score={score} -> tier={tier}", score)


def budget_fallback(cfg: PricingConfig, current: str) -> str | None:
    """A cheaper model on the same provider as ``current``, or ``None`` if there is none."""
    cur = cfg.models[current]
    fb = cfg.models.get(cfg.fallback_model)
    if fb is not None and fb.provider == cur.provider and _blended(fb) < _blended(cur):
        return cfg.fallback_model
    same = [(n, p) for n, p in cfg.models.items() if p.provider == cur.provider and _blended(p) < _blended(cur)]
    if not same:
        return None
    return min(same, key=lambda np: (_blended(np[1]), np[0]))[0]
