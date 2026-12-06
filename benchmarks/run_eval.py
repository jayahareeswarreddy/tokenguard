"""Benchmark: the same agent scenarios with guardrails OFF vs ON.

Runs fully offline: the gateway is driven in-process (httpx ASGI transport) with
the scripted mock provider and a real SQLite trace store in a temp directory.
Costs use the prices in config/models.json for ``mock-large`` (priced like a
frontier model) and its fallbacks.

    python -m benchmarks.run_eval                 # print table, write results
    python -m benchmarks.run_eval --out benchmarks/results

"Overhead" is gateway time per request excluding the upstream call: request
parsing, guardrails, routing, accounting and the SQLite writes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.main import create_app
from app.providers import MockProvider
from app.storage import SQLiteRepository
from benchmarks.scenarios import Scenario, all_scenarios


@dataclass
class Result:
    scenario: str
    mode: str
    outcome: str  # completed | stopped:<code> | agent_cap
    steps: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    tokens_trimmed: int
    loop_stopped: bool
    overheads_ms: list[float]

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(pct / 100 * (len(s) - 1))))
    return s[k]


async def run_scenario(sc: Scenario, guardrails: bool, workdir: Path) -> Result:
    mode = "on" if guardrails else "off"
    settings = Settings(guardrails_enabled=guardrails, log_level="ERROR", log_json=False,
                        db_path=str(workdir / f"{sc.name}-{mode}.db"))
    repo = SQLiteRepository(settings.db_path)
    app = create_app(settings, repo=repo, providers={"mock": MockProvider(responder=sc.responder)})
    run_id = f"{sc.name}-{mode}"
    messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a helpful agent."},
                                      {"role": "user", "content": sc.task}]
    outcome = "agent_cap"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tg") as client:
        for _ in range(sc.agent_step_cap):
            body = {"model": sc.model, "messages": messages, "tools": sc.tools,
                    "tokenguard": {"run_id": run_id, **sc.options}}
            r = await client.post("/v1/chat/completions", json=body)
            if r.status_code != 200:
                outcome = f"stopped:{r.json()['error'].get('code')}"
                break
            msg = r.json()["choices"][0]["message"]
            messages.append(msg)
            if not msg.get("tool_calls"):
                outcome = "completed"
                break
            for i, tc in enumerate(msg["tool_calls"]):
                args = json.loads(tc["function"]["arguments"] or "{}")
                content = sc.tool(tc["function"]["name"], args, len(messages) + i)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": content})

    run = repo.get_run(run_id)
    traces = repo.list_traces(run_id)
    repo.close()
    return Result(
        scenario=sc.name, mode=mode, outcome=outcome, steps=run.steps if run else 0,
        tokens_in=run.tokens_in if run else 0, tokens_out=run.tokens_out if run else 0,
        cost_usd=run.cost_usd if run else 0.0,
        tokens_trimmed=sum(max(t.tokens_before - t.tokens_after, 0) for t in traces if t.status.value == "ok"),
        loop_stopped=any(t.status.value == "blocked_loop" for t in traces),
        overheads_ms=[t.overhead_ms for t in traces],
    )


def summarize(results: list[Result], scenarios: list[Scenario]) -> dict[str, Any]:
    by = {(r.scenario, r.mode): r for r in results}
    rows = []
    for sc in scenarios:
        off, on = by[(sc.name, "off")], by[(sc.name, "on")]
        saved = off.tokens - on.tokens
        rows.append({
            "scenario": sc.name,
            "description": sc.description,
            "off": {"outcome": off.outcome, "steps": off.steps, "tokens": off.tokens, "cost_usd": round(off.cost_usd, 4)},
            "on": {"outcome": on.outcome, "steps": on.steps, "tokens": on.tokens, "cost_usd": round(on.cost_usd, 4),
                   "tokens_trimmed": on.tokens_trimmed, "loop_stopped": on.loop_stopped},
            "tokens_saved": saved,
            "tokens_saved_pct": round(100 * saved / off.tokens, 1) if off.tokens else 0.0,
            "cost_saved_usd": round(off.cost_usd - on.cost_usd, 4),
            "task_completed_on": on.outcome == "completed" if sc.expect_completion else None,
        })
    ov = {m: [x for r in results if r.mode == m for x in r.overheads_ms] for m in ("off", "on")}
    total_off = sum(r.tokens for r in results if r.mode == "off")
    total_on = sum(r.tokens for r in results if r.mode == "on")
    cost_off = sum(r.cost_usd for r in results if r.mode == "off")
    cost_on = sum(r.cost_usd for r in results if r.mode == "on")
    n = len(scenarios)
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "scenarios": rows,
        "totals": {
            "tokens_off": total_off, "tokens_on": total_on,
            "tokens_saved_pct": round(100 * (total_off - total_on) / total_off, 1) if total_off else 0.0,
            "cost_off_usd": round(cost_off, 4), "cost_on_usd": round(cost_on, 4),
            "cost_per_task_off_usd": round(cost_off / n, 4), "cost_per_task_on_usd": round(cost_on / n, 4),
            "loops_stopped": sum(1 for r in results if r.mode == "on" and r.loop_stopped),
            "loop_scenarios": sum(1 for s in scenarios if s.name in {"infinite_tool_loop", "oscillating_loop", "error_thrash"}),
            "completions_preserved": sum(1 for row in rows if row["task_completed_on"]),
            "completion_scenarios": sum(1 for s in scenarios if s.expect_completion),
            "requests_off": len(ov["off"]), "requests_on": len(ov["on"]),
            "overhead_ms_off": {"p50": round(statistics.median(ov["off"]), 3), "p95": round(percentile(ov["off"], 95), 3)},
            "overhead_ms_on": {"p50": round(statistics.median(ov["on"]), 3), "p95": round(percentile(ov["on"], 95), 3)},
        },
    }


def to_markdown(summary: dict[str, Any]) -> str:
    t = summary["totals"]
    lines = [
        "| Scenario | OFF: outcome | OFF: steps | OFF: tokens | OFF: cost | ON: outcome | ON: steps | ON: tokens | ON: cost | Tokens saved |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary["scenarios"]:
        off, on = r["off"], r["on"]
        lines.append(
            f"| `{r['scenario']}` | {off['outcome']} | {off['steps']} | {off['tokens']:,} | ${off['cost_usd']:.4f} | "
            f"{on['outcome']} | {on['steps']} | {on['tokens']:,} | ${on['cost_usd']:.4f} | {r['tokens_saved_pct']}% |"
        )
    lines += [
        "",
        f"- **Tokens:** {t['tokens_off']:,} OFF -> {t['tokens_on']:,} ON (**{t['tokens_saved_pct']}% saved**)",
        f"- **Cost per task:** ${t['cost_per_task_off_usd']:.4f} OFF -> ${t['cost_per_task_on_usd']:.4f} ON",
        f"- **Loops stopped:** {t['loops_stopped']} of {t['loop_scenarios']} loop scenarios",
        f"- **Tasks still completed with guardrails ON:** {t['completions_preserved']} of {t['completion_scenarios']}",
        (
            f"- **Gateway overhead per request (excl. upstream):** OFF p50 {t['overhead_ms_off']['p50']} ms / "
            f"p95 {t['overhead_ms_off']['p95']} ms; ON p50 {t['overhead_ms_on']['p50']} ms / "
            f"p95 {t['overhead_ms_on']['p95']} ms ({t['requests_off']} and {t['requests_on']} requests)"
        ),
    ]
    return "\n".join(lines) + "\n"


async def main_async(out_dir: Path) -> dict[str, Any]:
    scenarios = all_scenarios()
    results: list[Result] = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in scenarios:
            for guard in (False, True):
                results.append(await run_scenario(sc, guard, Path(tmp)))
    summary = summarize(results, scenarios)
    summary["raw"] = [asdict(r) | {"overheads_ms": None} for r in results]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = f"# tokenguard benchmark\n\nGenerated {summary['generated_at']} (Python {summary['python']}).\n\n" + to_markdown(summary)
    (out_dir / "results.md").write_text(md, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    args = parser.parse_args()
    summary = asyncio.run(main_async(Path(args.out)))
    print(to_markdown(summary))
    print(f"wrote {Path(args.out) / 'results.json'} and results.md")


if __name__ == "__main__":
    main()
