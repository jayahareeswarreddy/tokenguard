"""Hard budget enforcement: steps, tokens and USD cost per ``run_id``.

Checks are *pre-flight*: before a request is forwarded, the guard projects the
run's usage with the estimated prompt tokens of this request and blocks it if a
limit would be crossed. A response that pushes a run over its limit is allowed
(the money is already spent) and the next request is blocked.
"""

from __future__ import annotations

import math

from app.models import GuardrailOptions, GuardrailViolation, ModelPricing, RunLimits, RunState


def effective_limits(
    stored: RunLimits,
    options: GuardrailOptions,
    default_max_steps: int | None,
    default_max_tokens: int | None,
    default_max_cost_usd: float | None,
) -> RunLimits:
    """Request limits override the run's stored limits, which override the defaults."""

    def pick(req, stored_val, default):
        if req is not None:
            return req
        return stored_val if stored_val is not None else default

    return RunLimits(
        max_steps=pick(options.max_steps, stored.max_steps, default_max_steps),
        max_tokens=pick(options.max_tokens, stored.max_tokens, default_max_tokens),
        max_cost_usd=pick(options.max_cost_usd, stored.max_cost_usd, default_max_cost_usd),
    )


def usage_ratio(run: RunState) -> float:
    """Highest fraction of the token or cost budget already used (0 when unlimited)."""
    ratios = [0.0]
    if run.limits.max_tokens:
        ratios.append(run.total_tokens / run.limits.max_tokens)
    if run.limits.max_cost_usd:
        ratios.append(run.cost_usd / run.limits.max_cost_usd)
    return max(ratios)


def check_budget(run: RunState, pricing: ModelPricing, est_prompt_tokens: int) -> GuardrailViolation | None:
    """Return a violation if this request may not be sent, else ``None``."""
    lim = run.limits
    if lim.max_steps is not None and run.steps >= lim.max_steps:
        return GuardrailViolation(
            type="budget_exceeded",
            code="max_steps",
            run_id=run.run_id,
            limit=lim.max_steps,
            current=run.steps,
            projected=run.steps + 1,
            message=f"Run '{run.run_id}' has used {run.steps} of {lim.max_steps} allowed steps.",
        )
    if lim.max_tokens is not None:
        projected = run.total_tokens + est_prompt_tokens
        if run.total_tokens >= lim.max_tokens or projected > lim.max_tokens:
            return GuardrailViolation(
                type="budget_exceeded",
                code="max_tokens",
                run_id=run.run_id,
                limit=lim.max_tokens,
                current=run.total_tokens,
                projected=projected,
                message=(
                    f"Run '{run.run_id}' token budget exhausted: {run.total_tokens} used, "
                    f"this request needs ~{est_prompt_tokens} more, limit {lim.max_tokens}."
                ),
            )
    if lim.max_cost_usd is not None:
        projected_cost = run.cost_usd + pricing.cost(est_prompt_tokens, 0)
        if run.cost_usd >= lim.max_cost_usd or projected_cost > lim.max_cost_usd:
            return GuardrailViolation(
                type="budget_exceeded",
                code="max_cost_usd",
                run_id=run.run_id,
                limit=lim.max_cost_usd,
                current=round(run.cost_usd, 6),
                projected=round(projected_cost, 6),
                message=(
                    f"Run '{run.run_id}' cost budget exhausted: ${run.cost_usd:.4f} spent, "
                    f"this request would bring it to ~${projected_cost:.4f}, limit ${lim.max_cost_usd:.4f}."
                ),
            )
    return None


def completion_token_cap(run: RunState, pricing: ModelPricing, est_prompt_tokens: int) -> int | None:
    """Largest ``max_tokens`` this request can have without crossing the token or cost limit."""
    caps: list[int] = []
    if run.limits.max_tokens is not None:
        caps.append(run.limits.max_tokens - run.total_tokens - est_prompt_tokens)
    if run.limits.max_cost_usd is not None and pricing.output_per_1m > 0:
        left = run.limits.max_cost_usd - run.cost_usd - pricing.cost(est_prompt_tokens, 0)
        caps.append(math.floor(left * 1_000_000 / pricing.output_per_1m + 1e-9))  # epsilon: float division error
    if not caps:
        return None
    return max(1, min(caps))
