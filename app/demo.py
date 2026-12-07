"""Live demos for the dashboard.

Runs one of the benchmark scenarios (a scripted agent and its tools) through
the gateway twice - guardrails OFF and ON - and stores both runs in the same
repository the dashboard reads, so a visitor can compare them step by step.
Everything is offline: the scripted model is a ``MockProvider``.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from app.config import Settings
from app.models import ChatCompletionRequest, PricingConfig
from app.providers import MockProvider
from app.proxy import Blocked, Gateway
from app.storage import TraceRepository
from benchmarks.scenarios import Scenario, all_scenarios


def scenarios() -> dict[str, Scenario]:
    return {s.name: s for s in all_scenarios()}


async def run_agent(sc: Scenario, gateway: Gateway, run_id: str) -> str:
    """Drive the scenario's agent loop through ``gateway``; return how it ended."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a helpful agent."},
                                      {"role": "user", "content": sc.task}]
    for _ in range(sc.agent_step_cap):
        req = ChatCompletionRequest.model_validate({
            "model": sc.model, "messages": messages, "tools": sc.tools,
            "tokenguard": {"run_id": run_id, **sc.options}})
        prep = gateway.prepare(req)
        if isinstance(prep, Blocked):
            return f"stopped:{prep.violation.code}"
        body = await gateway.complete(prep)
        msg = body["choices"][0]["message"]
        messages.append(msg)
        if not msg.get("tool_calls"):
            return "completed"
        for i, tc in enumerate(msg["tool_calls"]):
            args = json.loads(tc["function"]["arguments"] or "{}")
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": sc.tool(tc["function"]["name"], args, len(messages) + i)})
    return "agent_cap"


async def run_demo(name: str, settings: Settings, pricing: PricingConfig, repo: TraceRepository) -> dict[str, Any]:
    """Run scenario ``name`` with guardrails off and on. Returns both run ids and outcomes."""
    sc = scenarios()[name]
    tag = uuid.uuid4().hex[:6]
    out: dict[str, Any] = {"scenario": name, "description": sc.description}
    for mode, enabled in (("off", False), ("on", True)):
        demo_settings = settings.model_copy(update={"guardrails_enabled": enabled, "force_provider": None})
        gateway = Gateway(demo_settings, pricing, repo, {"mock": MockProvider(responder=sc.responder)})
        run_id = f"demo-{name}-{mode}-{tag}"
        out[mode] = {"run_id": run_id, "outcome": await run_agent(sc, gateway, run_id)}
    return out
