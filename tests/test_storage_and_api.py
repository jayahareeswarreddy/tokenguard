import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import cli
from app.config import Settings, load_pricing
from app.main import create_app
from app.models import GuardrailAction, RunLimits, RunState, TraceRecord, TraceStatus
from app.providers import OpenAICompatibleProvider
from app.storage import InMemoryRepository, SQLiteRepository, TraceRepository
from tests.helpers import body, call, result, user


@pytest.mark.parametrize("kind", ["sqlite", "memory"])
def test_repository_roundtrip(kind, tmp_path):
    repo = SQLiteRepository(tmp_path / "x.db") if kind == "sqlite" else InMemoryRepository()
    assert isinstance(repo, TraceRepository)
    run = RunState(run_id="r", steps=2, tokens_in=10, cost_usd=0.5, limits=RunLimits(max_steps=4))
    repo.save_run(run)
    run.steps = 3
    repo.save_run(run)
    got = repo.get_run("r")
    assert got.steps == 3 and got.limits.max_steps == 4
    tid = repo.add_trace(TraceRecord(run_id="r", step=1, model_requested="a", model_routed="b",
                                     actions=[GuardrailAction(type="route", detail={"x": 1})],
                                     request_messages=[{"role": "user", "content": "hi"}]))
    traces = repo.list_traces("r")
    assert tid and traces[0].id == tid and traces[0].actions[0].detail == {"x": 1}
    assert traces[0].request_messages[0]["content"] == "hi"
    assert [r.run_id for r in repo.list_runs()] == ["r"]
    assert repo.get_run("missing") is None


def test_get_run_returns_every_step(make_client, tmp_path):
    repo = SQLiteRepository(tmp_path / "api.db")
    client, _, _ = make_client(repo=repo)
    for q in ("one", "two"):
        assert client.post("/v1/chat/completions", json=body([user(q)], run_id="trace")).status_code == 200
    data = client.get("/v1/runs/trace").json()
    assert data["run"]["steps"] == 2
    assert [t["step"] for t in data["traces"]] == [1, 2]
    t = data["traces"][0]
    for key in ("ts", "model_routed", "tokens_in", "tokens_out", "cost_usd", "latency_ms", "overhead_ms",
                "chars_before", "chars_after", "actions"):
        assert key in t
    assert t["tokens_in"] > 0 and t["cost_usd"] > 0 and t["latency_ms"] >= t["overhead_ms"]
    assert client.get("/v1/runs/nope").status_code == 404
    assert any(r["run_id"] == "trace" for r in client.get("/v1/runs").json())


def test_cli_replay(make_client, tmp_path, capsys):
    db = tmp_path / "cli.db"
    client, _, _ = make_client(repo=SQLiteRepository(db))
    loop = [user("go")] + [m for i in range(3) for m in (call("search", {"q": 1}, f"c{i}"), result("none", f"c{i}"))]
    client.post("/v1/chat/completions", json=body([user("go")], run_id="cli"))
    client.post("/v1/chat/completions", json=body(loop, run_id="cli"))
    assert cli.main(["--db", str(db), "replay", "cli", "--payloads"]) == 0
    out = capsys.readouterr().out
    assert "step   1" in out and "blocked_loop" in out and "BLOCKED: repeated_tool_call" in out
    assert cli.main(["--db", str(db), "replay", "cli", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run"]["status"] == "tripped"
    assert cli.main(["--db", str(db), "runs"]) == 0
    assert "cli" in capsys.readouterr().out
    assert cli.main(["--db", str(db), "replay", "missing"]) == 1


def test_unknown_model_is_rejected(make_client):
    client, _, _ = make_client()
    r = client.post("/v1/chat/completions", json=body([user("hi")], model="who-knows"))
    assert r.status_code == 400 and r.json()["error"]["code"] == "model_not_configured"


def test_guardrails_disabled_passes_everything(make_client):
    client, provider, repo = make_client(guardrails_enabled=False)
    loop = [user("go")] + [m for i in range(5) for m in (call("s", {"q": 1}, f"c{i}"), result("x" * 50_000, f"c{i}"))]
    r = client.post("/v1/chat/completions", json=body(loop, run_id="off", max_steps=1))
    assert r.status_code == 200
    assert len(provider.calls[-1]["messages"][-1]["content"]) == 50_000
    assert repo.list_traces("off")[0].actions == []


def test_run_id_header(make_client):
    client, _, repo = make_client()
    r = client.post("/v1/chat/completions", json=body([user("hi")]), headers={"X-TokenGuard-Run-Id": "hdr"})
    assert r.headers["X-TokenGuard-Run-Id"] == "hdr" and repo.get_run("hdr").steps == 1


def test_openai_provider_forwarding_and_errors(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append((request.url.path, request.headers.get("authorization"), payload))
        if payload["messages"][-1]["content"] == "fail":
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": payload["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}})

    provider = OpenAICompatibleProvider("https://up.example/v1", "sk-test", transport=httpx.MockTransport(handler))
    settings = Settings(log_json=False, log_level="WARNING")
    app = create_app(settings, repo=InMemoryRepository(), providers={"openai": provider},
                     pricing=load_pricing(settings.pricing_path))
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=body([user("hi")], model="gpt-4o", temperature=0.2,
                                                         tokenguard={"run_id": "up", "max_steps": 5}))
        assert r.status_code == 200
        path, auth, payload = seen[-1]
        assert path == "/v1/chat/completions" and auth == "Bearer sk-test"
        assert payload["temperature"] == 0.2 and "tokenguard" not in payload
        tg = r.json()["tokenguard"]
        assert tg["usage_source"] == "upstream"
        assert tg["cost_usd"] == pytest.approx((1000 * 2.5 + 100 * 10) / 1e6)

        r = client.post("/v1/chat/completions", json=body([user("fail")], model="gpt-4o", run_id="up"))
        assert r.status_code == 503 and r.json()["error"]["upstream"]["error"]["message"] == "overloaded"
        statuses = [t["status"] for t in client.get("/v1/runs/up").json()["traces"]]
        assert statuses == [TraceStatus.ok.value, TraceStatus.upstream_error.value]
