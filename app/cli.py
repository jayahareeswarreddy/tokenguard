"""Command line: inspect runs and replay them step by step from the trace database.

    python -m app.cli runs                       # recent runs
    python -m app.cli replay <run_id>            # step-by-step table + guardrail actions
    python -m app.cli replay <run_id> --payloads # also print the messages sent and received
    python -m app.cli replay <run_id> --json     # machine-readable
    python -m app.cli serve                      # start the gateway (uvicorn)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

from app.config import Settings
from app.models import RunReport, TraceRecord
from app.storage import TraceRepository, make_repository


def _ts(t: float) -> str:
    return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    out = [line, "  ".join("-" * w for w in widths)]
    out += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join(out)


def _describe_action(a) -> str:
    d = a.detail
    t = a.type.value
    if t == "trim_tool_output":
        return f"trimmed tool output {d['chars_before']}->{d['chars_after']} chars"
    if t == "trim_history":
        return f"dropped {d['messages_dropped']} old messages (~{d['tokens_dropped']} tokens)"
    if t == "route":
        return f"routed {d['from']} -> {d['to']} ({d['policy']}, score {d['score']})"
    if t == "budget_fallback":
        return f"budget fallback {d['from']} -> {d['to']} at {d['budget_used']:.0%} used"
    if t == "clamp_max_tokens":
        return f"max_tokens clamped to {d['clamped_to']}"
    if t in ("budget_block", "loop_block"):
        return f"BLOCKED: {d.get('code')} {json.dumps(d.get('details') or {k: d.get(k) for k in ('limit', 'current', 'projected')})}"
    return f"{t} {json.dumps(d)}"


def cmd_runs(repo: TraceRepository, limit: int) -> int:
    runs = repo.list_runs(limit)
    if not runs:
        print("no runs recorded yet")
        return 0
    rows = [[r.run_id, r.status.value, str(r.steps), str(r.total_tokens), f"${r.cost_usd:.6f}", _ts(r.updated_at)] for r in runs]
    print(_table(["run_id", "status", "steps", "tokens", "cost", "updated (UTC)"], rows))
    return 0


def _print_payloads(t: TraceRecord) -> None:
    for m in t.request_messages or []:
        content = m.get("content")
        text = content if isinstance(content, str) else json.dumps(content)
        if m.get("tool_calls"):
            text = (text or "") + " tool_calls=" + json.dumps([tc["function"] for tc in m["tool_calls"]])
        text = (text or "").replace("\n", " ")
        print(f"      > {m['role']:<9} {text[:160]}{'...' if len(text) > 160 else ''}")
    if t.response_message:
        print(f"      < {json.dumps(t.response_message)[:200]}")


def cmd_replay(repo: TraceRepository, run_id: str, payloads: bool, as_json: bool) -> int:
    run = repo.get_run(run_id)
    if run is None:
        print(f"run '{run_id}' not found", file=sys.stderr)
        return 1
    traces = repo.list_traces(run_id)
    if as_json:
        print(RunReport(run=run, traces=traces).model_dump_json(indent=2))
        return 0
    lim = run.limits
    print(f"run {run.run_id}  status={run.status.value}" + (f" ({run.tripped_reason})" if run.tripped_reason else ""))
    print(f"  steps {run.steps}/{lim.max_steps or '-'}   tokens {run.total_tokens}/{lim.max_tokens or '-'}   "
          f"cost ${run.cost_usd:.6f}/{'$' + format(lim.max_cost_usd, '.4f') if lim.max_cost_usd else '-'}")
    print()
    for t in traces:
        model = t.model_routed if t.model_routed == t.model_requested else f"{t.model_requested}->{t.model_routed}"
        trimmed = f"  trimmed {t.tokens_before - t.tokens_after} tok" if t.tokens_before > t.tokens_after else ""
        print(f"step {t.step:>3}  {_ts(t.ts)}  {t.status.value:<14} {model:<24} in {t.tokens_in:>6}  out {t.tokens_out:>5}  "
              f"${t.cost_usd:.6f}  {t.latency_ms:7.1f} ms (overhead {t.overhead_ms:.2f}){trimmed}")
        for a in t.actions:
            print(f"      * {_describe_action(a)}")
        if payloads:
            _print_payloads(t)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tokenguard", description="Inspect and replay tokenguard runs.")
    parser.add_argument("--db", help="SQLite trace database (default: TOKENGUARD_DB_PATH or tokenguard.db)")
    parser.add_argument("--database-url", help="postgresql://... (default: TOKENGUARD_DATABASE_URL)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_runs = sub.add_parser("runs", help="list recent runs")
    p_runs.add_argument("--limit", type=int, default=20)
    p_rep = sub.add_parser("replay", help="show a run step by step")
    p_rep.add_argument("run_id")
    p_rep.add_argument("--payloads", action="store_true", help="print request/response messages per step")
    p_rep.add_argument("--json", action="store_true", help="print the full run report as JSON")
    p_srv = sub.add_parser("serve", help="run the gateway")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("app.main:create_app", factory=True, host=args.host, port=args.port)
        return 0

    settings = Settings.from_env()
    repo = make_repository(args.db or settings.db_path, args.database_url or (None if args.db else settings.database_url))
    try:
        if args.cmd == "runs":
            return cmd_runs(repo, args.limit)
        return cmd_replay(repo, args.run_id, args.payloads, args.json)
    finally:
        repo.close()


if __name__ == "__main__":
    raise SystemExit(main())
