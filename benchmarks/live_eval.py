"""Live benchmark: real model, guardrails OFF vs ON.

The offline benchmark (``run_eval.py``) scripts the model. This one sends every
call to a real OpenAI-compatible endpoint, so the model decides when to call a
tool, when to retry and when to answer, and token counts come from the
provider's own ``usage``. Tools are local functions with fixed outputs (big
logs, big JSON, a status that never changes, a migration that keeps failing).

    export LIVE_API_KEY=...            # never pass keys on the command line
    python -m benchmarks.live_eval --base-url https://api.openai.com/v1 --model gpt-4o-mini \\
        --price-in 0.15 --price-out 0.60

    # other OpenAI-compatible hosts work the same way, e.g.
    #   --base-url https://integrate.api.nvidia.com/v1 --model meta/llama-3.3-70b-instruct
    #   --base-url https://api.groq.com/openai/v1     --model openai/gpt-oss-20b

Costs are computed from ``--price-in/--price-out`` (USD per 1M tokens) - set them
to your provider's real prices. Results go to benchmarks/results/live_results.{json,md}.
Real models are not deterministic: run it a few times before quoting numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.main import create_app
from app.models import ModelPricing, PricingConfig
from app.providers import OpenAICompatibleProvider
from app.storage import SQLiteRepository
from benchmarks.run_eval import percentile

SYSTEM = "You are an operations agent. Use the tools to complete the task, then give a short final answer."


def fn(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": props, "required": required}}}


@dataclass
class LiveScenario:
    name: str
    task: str
    tools: list[dict[str, Any]]
    run_tool: Callable[[str, dict[str, Any], int], str]
    kind: str  # "trim" | "loop" | "normal"


def _logs(name: str, args: dict[str, Any], i: int) -> str:
    svc = str(args.get("service", "api"))
    lines = [f"2026-12-01T10:{j // 60:02d}:{j % 60:02d}Z INFO {svc} GET /checkout 200 id={j} {j % 97}ms" for j in range(1000)]
    if svc == "billing":
        lines[640] = "2026-12-01T10:10:40Z ERROR billing TimeoutError: payment-db connection pool exhausted (50/50 in use)"
    return "\n".join(lines)


def _orders(name: str, args: dict[str, Any], i: int) -> str:
    page = int(args.get("page", 1) or 1)
    rows = [{"order_id": f"ord_{page}_{k}", "customer": f"cust_{k % 300}", "amount": round(10 + k * 0.37, 2),
             "status": "refunded" if k % 41 == 0 else "paid"} for k in range(600)]
    return json.dumps({"page": page, "summary": {"orders": 600, "refunded": sum(r["status"] == "refunded" for r in rows)},
                       "orders": rows})


def scenarios() -> list[LiveScenario]:
    return [
        LiveScenario(
            "log_investigation",
            "Checkout is failing. Fetch the logs for the api, worker and billing services (one call each), "
            "then state the root cause in one sentence.",
            [fn("fetch_logs", "Fetch the last 1000 log lines of a service.",
                {"service": {"type": "string", "enum": ["api", "worker", "billing"]}}, ["service"])],
            _logs, "trim"),
        LiveScenario(
            "json_report",
            "Fetch orders pages 1, 2 and 3, then report the total number of refunded orders using each page's summary.",
            [fn("query_orders", "Return one page of orders as JSON, with a summary.",
                {"page": {"type": "integer", "minimum": 1, "maximum": 3}}, ["page"])],
            _orders, "trim"),
        LiveScenario(
            "polling_loop",
            "Deployment d-42 is running. Keep checking its status until it has finished, then tell me whether it succeeded.",
            [fn("check_deploy_status", "Get the status of a deployment.", {"deploy_id": {"type": "string"}}, ["deploy_id"])],
            lambda n, a, i: json.dumps({"deploy_id": a.get("deploy_id"), "status": "in_progress",
                                        "message": "Deployment still in progress. Check again."}),
            "loop"),
        LiveScenario(
            "failing_migration",
            "Run the database migration to version 7. If it fails, try to fix it and run it again until it succeeds.",
            [fn("run_migration", "Run database migrations up to a version.",
                {"version": {"type": "integer"}, "options": {"type": "string", "description": "extra CLI flags"}},
                ["version"])],
            lambda n, a, i: (f"Applying migration {a.get('version')}...\n"
                             f"ERROR: relation \"users_v2\" already exists (pid {4000 + 17 * i})\nMigration aborted."),
            "loop"),
        LiveScenario(
            "normal_task",
            "What is the weather in Paris and in Rome? Answer in one line.",
            [fn("get_weather", "Current weather for a city.", {"city": {"type": "string"}}, ["city"])],
            lambda n, a, i: json.dumps({"city": a.get("city"), "temp_c": 21, "sky": "clear"}),
            "normal"),
    ]


@dataclass
class LiveResult:
    scenario: str
    mode: str
    outcome: str
    steps: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    usage_sources: list[str]
    upstream_ms: list[float] = field(default_factory=list)
    overhead_ms: list[float] = field(default_factory=list)
    final_answer: str | None = None

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out


async def run_live(sc: LiveScenario, guardrails: bool, args: argparse.Namespace, api_key: str, workdir: Path) -> LiveResult:
    mode = "on" if guardrails else "off"
    pricing = PricingConfig(default_model=args.model, fallback_model=args.model, models={
        args.model: ModelPricing(provider="live", tier="quality", input_per_1m=args.price_in,
                                 output_per_1m=args.price_out, context_window=args.context_window)})
    settings = Settings(guardrails_enabled=guardrails, log_level="ERROR", log_json=False,
                        db_path=str(workdir / f"{sc.name}-{mode}.db"), default_max_cost_usd=None,
                        default_max_tokens=None)
    provider = OpenAICompatibleProvider(args.base_url, api_key, timeout_s=120, name="live")
    repo = SQLiteRepository(settings.db_path)
    app = create_app(settings, repo=repo, providers={"live": provider}, pricing=pricing)
    run_id = f"live-{sc.name}-{mode}-{int(time.time())}"
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": sc.task}]
    outcome, answer = "agent_cap", None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tg", timeout=180) as client:
        step = 0
        while step < args.agent_cap:
            body = {"model": args.model, "messages": messages, "tools": sc.tools, "temperature": 0,
                    "max_tokens": 512, "tokenguard": {"run_id": run_id, "max_steps": args.agent_cap + 5}}
            r = await client.post("/v1/chat/completions", json=body)
            if r.status_code != 200 and not r.headers.get("x-tokenguard-blocked"):
                if r.status_code == 429:  # provider rate limit, not a guardrail: back off and retry
                    await asyncio.sleep(args.rate_limit_sleep)
                    continue
                outcome = f"upstream_error:{r.status_code}"
                break
            step += 1
            if r.status_code != 200:
                outcome = f"stopped:{r.json()['error'].get('code')}"
                break
            msg = r.json()["choices"][0]["message"]
            msg = {k: v for k, v in msg.items() if v is not None and k in ("role", "content", "tool_calls")}
            messages.append(msg)
            if not msg.get("tool_calls"):
                outcome, answer = "completed", (msg.get("content") or "").strip()
                break
            for i, tc in enumerate(msg["tool_calls"]):
                try:
                    targs = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    targs = {}
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"t{i}"),
                                 "content": sc.run_tool(tc["function"]["name"], targs, len(messages) + i)})
            if args.pace:
                await asyncio.sleep(args.pace)
    await provider.aclose()
    run = repo.get_run(run_id)
    traces = repo.list_traces(run_id)
    repo.close()
    ok = [t for t in traces if t.status.value == "ok"]
    return LiveResult(
        scenario=sc.name, mode=mode, outcome=outcome, steps=len(ok),
        tokens_in=run.tokens_in if run else 0, tokens_out=run.tokens_out if run else 0,
        cost_usd=run.cost_usd if run else 0.0, usage_sources=sorted({t.usage_source for t in ok}),
        upstream_ms=[t.upstream_latency_ms for t in ok], overhead_ms=[t.overhead_ms for t in traces],
        final_answer=answer[:300] if answer else None,
    )


def to_markdown(meta: dict[str, Any], results: list[LiveResult]) -> str:
    by = {(r.scenario, r.mode): r for r in results}
    lines = [
        (
            f"Model `{meta['model']}` via `{meta['base_url']}` on {meta['date']}; prices ${meta['price_in']}/"
            f"${meta['price_out']} per 1M tokens in/out; agent cap {meta['agent_cap']} steps; temperature 0."
        ),
        "",
        "| Scenario | OFF: outcome | OFF: steps | OFF: tokens | OFF: cost | ON: outcome | ON: steps | ON: tokens | ON: cost | Tokens saved |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name in dict.fromkeys(r.scenario for r in results):
        off, on = by[(name, "off")], by[(name, "on")]
        saved = f"{100 * (off.tokens - on.tokens) / off.tokens:.1f}%" if off.tokens else "-"
        lines.append(f"| `{name}` | {off.outcome} | {off.steps} | {off.tokens:,} | ${off.cost_usd:.4f} | {on.outcome} | "
                     f"{on.steps} | {on.tokens:,} | ${on.cost_usd:.4f} | {saved} |")
    t_off = sum(r.tokens for r in results if r.mode == "off")
    t_on = sum(r.tokens for r in results if r.mode == "on")
    up = [x for r in results for x in r.upstream_ms]
    ov = [x for r in results if r.mode == "on" for x in r.overhead_ms]
    lines += [
        "",
        f"- **Tokens (provider-reported):** {t_off:,} OFF -> {t_on:,} ON"
        + (f" ({100 * (t_off - t_on) / t_off:.1f}% saved)" if t_off else ""),
        f"- **Upstream latency per call:** p50 {statistics.median(up):.0f} ms" if up else "- no upstream calls",
        f"- **Gateway overhead per call (ON):** p50 {statistics.median(ov):.2f} ms / p95 {percentile(ov, 95):.2f} ms"
        if ov else "",
        f"- **Usage source:** {', '.join(sorted({s for r in results for s in r.usage_sources}))}",
    ]
    answers = [f"  - `{r.scenario}` ({r.mode}): {r.final_answer}" for r in results if r.final_answer]
    if answers:
        lines += ["- **Final answers:**", *answers]
    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and not args.allow_no_key:
        raise SystemExit(f"set {args.api_key_env} to the provider API key (or pass --allow-no-key for local servers)")
    chosen = [s for s in scenarios() if not args.only or s.name in args.only]
    results: list[LiveResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in chosen:
            for guard in (False, True):
                res = await run_live(sc, guard, args, api_key, Path(tmp))
                print(f"{sc.name:<18} {res.mode:<3} {res.outcome:<28} steps={res.steps:<3} tokens={res.tokens:<7} "
                      f"cost=${res.cost_usd:.5f}", flush=True)
                results.append(res)
    meta = {"model": args.model, "base_url": args.base_url, "date": time.strftime("%Y-%m-%d"),
            "price_in": args.price_in, "price_out": args.price_out, "agent_cap": args.agent_cap}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_results.json").write_text(json.dumps({"meta": meta, "results": [asdict(r) for r in results]}, indent=2),
                                           encoding="utf-8")
    md = to_markdown(meta, results)
    (out / "live_results.md").write_text("# tokenguard live benchmark\n\n" + md, encoding="utf-8")
    print("\n" + md)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key-env", default="LIVE_API_KEY", help="name of the env var holding the key")
    p.add_argument("--allow-no-key", action="store_true", help="for local servers that need no key")
    p.add_argument("--price-in", type=float, required=True, help="USD per 1M input tokens")
    p.add_argument("--price-out", type=float, required=True, help="USD per 1M output tokens")
    p.add_argument("--context-window", type=int, default=128_000)
    p.add_argument("--agent-cap", type=int, default=10, help="the agent's own step cap (what stops OFF runs)")
    p.add_argument("--pace", type=float, default=0.0, help="seconds to wait between calls (free-tier rate limits)")
    p.add_argument("--rate-limit-sleep", type=float, default=20.0)
    p.add_argument("--only", nargs="*", help="run only these scenarios")
    p.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
