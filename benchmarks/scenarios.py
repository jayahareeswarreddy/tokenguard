"""Agent scenarios for the benchmark.

Each scenario is a scripted "model" (a responder for the mock provider) plus a
tool executor. The benchmark drives a tiny agent loop through the gateway:
call the model, run any tool calls, append the results, repeat until the model
answers in text, the gateway stops the run, or the agent's own step cap is hit.

Everything is deterministic, so guardrails OFF and ON see exactly the same
model and tool behaviour; only the gateway differs.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Responder = Callable[[dict[str, Any]], dict[str, Any]]
ToolFn = Callable[[str, dict[str, Any], int], str]


def _tool_results(payload: dict[str, Any]) -> int:
    return sum(1 for m in payload["messages"] if m["role"] == "tool")


def _call(name: str, args: dict[str, Any], i: int) -> dict[str, Any]:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _answer(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _tool_schema(*names: str) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": n, "description": f"{n} tool",
                                              "parameters": {"type": "object", "properties": {}}}} for n in names]


@dataclass
class Scenario:
    name: str
    description: str
    task: str
    responder: Responder
    tool: ToolFn
    tools: list[dict[str, Any]]
    model: str = "mock-large"
    agent_step_cap: int = 30
    options: dict[str, Any] = field(default_factory=dict)  # tokenguard options for the ON run
    expect_completion: bool = False  # True when a correct agent should finish the task


# 1. the model keeps issuing the same search -------------------------------- #
def infinite_loop() -> Scenario:
    return Scenario(
        name="infinite_tool_loop",
        description="Model repeats the same search call forever; the tool always returns nothing useful.",
        task="Find last quarter's sales figures.",
        responder=lambda p: _call("search", {"query": "last quarter sales figures"}, _tool_results(p)),
        tool=lambda name, args, i: "No results found.",
        tools=_tool_schema("search"),
        options={"max_steps": 25},
    )


# 2. A -> B -> A -> B ----------------------------------------------------------- #
def oscillation() -> Scenario:
    def responder(p):
        n = _tool_results(p)
        return _call("read_file", {"path": "config/a.yaml" if n % 2 == 0 else "config/b.yaml"}, n)

    return Scenario(
        name="oscillating_loop",
        description="Model flips between reading two config files and never decides.",
        task="Figure out which config file sets the timeout.",
        responder=responder,
        tool=lambda name, args, i: f"# {args['path']}\nretries: 3\n" + "key: value\n" * 40,
        tools=_tool_schema("read_file"),
        options={"max_steps": 25},
    )


# 3. different arguments, same error ------------------------------------------ #
def error_thrash() -> Scenario:
    def tool(name, args, i):
        return ("collected 214 items\n" + "test_ok PASSED\n" * 30 +
                f"Traceback (most recent call last):\n  File \"/app/tests/test_db.py\", line {100 + i}, in test_conn\n"
                f"ConnectionError: could not connect to db at 10.0.0.{i}:5432 after {1000 + 37 * i}ms")

    return Scenario(
        name="error_thrash",
        description="Model retries the test suite with new flags each time; it fails with the same error.",
        task="Make the test suite pass.",
        responder=lambda p: _call("run_tests", {"flags": f"-k db --attempt {_tool_results(p)}"}, _tool_results(p)),
        tool=tool,
        tools=_tool_schema("run_tests"),
        options={"max_steps": 25},
    )


# 4. huge logs on a task that does finish -------------------------------------- #
def huge_logs() -> Scenario:
    services = ["api", "worker", "scheduler", "billing", "auth"]

    def responder(p):
        n = _tool_results(p)
        if n < len(services):
            return _call("fetch_logs", {"service": services[n], "lines": 1000}, n)
        return _answer("Root cause: billing worker hits a DB connection timeout under load.")

    def tool(name, args, i):
        lines = [f"2026-12-01T10:{j // 60:02d}:{j % 60:02d}Z INFO {args['service']} handled request id={j} in {j % 97}ms"
                 for j in range(1000)]
        lines[500] = f"2026-12-01T10:25:00Z ERROR {args['service']} TimeoutError: db pool exhausted"
        return "\n".join(lines)

    return Scenario(
        name="huge_log_outputs",
        description="5-step investigation; every tool call returns a 1,000-line log (~80 KB).",
        task="Find the root cause of the outage.",
        responder=responder, tool=tool, tools=_tool_schema("fetch_logs"),
        options={"max_steps": 25}, expect_completion=True,
    )


# 5. huge JSON payloads -------------------------------------------------------- #
def huge_json() -> Scenario:
    def responder(p):
        n = _tool_results(p)
        if n < 4:
            return _call("query_orders", {"page": n + 1}, n)
        return _answer("Orders are up 12% week over week; refunds are flat.")

    def tool(name, args, i):
        rows = [{"order_id": f"ord_{args['page']}_{k}", "customer": f"cust_{k % 300}", "amount": round(10 + k * 0.37, 2),
                 "status": "refunded" if k % 41 == 0 else "paid", "items": [{"sku": f"sku_{k % 50}", "qty": 1 + k % 3}]}
                for k in range(600)]
        return json.dumps({"page": args["page"], "count": len(rows), "orders": rows})

    return Scenario(
        name="huge_json_outputs",
        description="4 paginated API calls, each returning 600 JSON records (~80 KB).",
        task="Summarize this week's orders.",
        responder=responder, tool=tool, tools=_tool_schema("query_orders"),
        options={"max_steps": 25}, expect_completion=True,
    )


# 6. a long task that would blow the budget ------------------------------------ #
def budget_exhaustion() -> Scenario:
    def responder(p):
        n = _tool_results(p)
        return _call("search", {"query": f"competitor pricing page {n}"}, n)  # never repeats, never finishes

    return Scenario(
        name="budget_exhaustion",
        description="Open-ended research: a new, different search every step, growing context, no natural end.",
        task="Research every competitor's pricing.",
        responder=responder,
        tool=lambda name, args, i: f"Result for {args['query']}:\n" + ("Pricing tier details and feature table. " * 80),
        tools=_tool_schema("search"),
        agent_step_cap=40,
        options={"max_steps": 40, "max_cost_usd": 0.10},
    )


# 7. a normal task: guardrails must not get in the way ------------------------- #
def normal_task() -> Scenario:
    steps = [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Rome"}),
             ("convert_currency", {"amount": 500, "from": "EUR", "to": "USD"}), ("book_hotel", {"city": "Rome"})]

    def responder(p):
        n = _tool_results(p)
        if n < len(steps):
            return _call(*steps[n], n)
        return _answer("Booked a hotel in Rome; it will be sunny and the budget is about $540.")

    return Scenario(
        name="normal_multi_step",
        description="4 distinct tool calls with small outputs, then an answer (false-positive check).",
        task="Plan a weekend trip.",
        responder=responder,
        tool=lambda name, args, i: json.dumps({"ok": True, "tool": name, **args}),
        tools=_tool_schema("get_weather", "convert_currency", "book_hotel"),
        options={"max_steps": 25}, expect_completion=True,
    )


def all_scenarios() -> list[Scenario]:
    return [infinite_loop(), oscillation(), error_thrash(), huge_logs(), huge_json(), budget_exhaustion(), normal_task()]
