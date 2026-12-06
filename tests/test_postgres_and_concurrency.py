"""Storage backends under concurrency, and the Postgres backend.

Postgres tests run when ``TOKENGUARD_TEST_DATABASE_URL`` points at a database
(CI starts one; locally: ``docker run -e POSTGRES_PASSWORD=tg -p 55432:5432 postgres:16``).
"""

from __future__ import annotations

import asyncio
import os
import threading
import uuid

import pytest

from app.config import Settings, load_pricing
from app.models import ChatCompletionRequest, GuardrailAction, RunLimits, RunState, TraceRecord
from app.providers import MockProvider
from app.proxy import Blocked, Gateway, Prepared
from app.storage import PostgresRepository, SQLiteRepository, TraceRepository, make_repository

PG_URL = os.environ.get("TOKENGUARD_TEST_DATABASE_URL")
needs_pg = pytest.mark.skipif(not PG_URL, reason="set TOKENGUARD_TEST_DATABASE_URL to run Postgres tests")


@pytest.fixture(params=["sqlite", "postgres"])
def repo_factory(request, tmp_path):
    """Factory for *separate* repository instances (separate connections) on one database."""
    if request.param == "postgres" and not PG_URL:
        pytest.skip("set TOKENGUARD_TEST_DATABASE_URL to run Postgres tests")
    made: list[TraceRepository] = []

    def factory() -> TraceRepository:
        repo = PostgresRepository(PG_URL) if request.param == "postgres" else SQLiteRepository(tmp_path / "shared.db")
        made.append(repo)
        return repo

    yield factory
    for r in made:
        r.close()


def test_roundtrip(repo_factory):
    repo = repo_factory()
    rid = f"rt-{uuid.uuid4().hex[:8]}"
    repo.save_run(RunState(run_id=rid, steps=2, cost_usd=0.5, limits=RunLimits(max_steps=4, max_cost_usd=1.0)))
    got = repo.get_run(rid)
    assert got.steps == 2 and got.limits == RunLimits(max_steps=4, max_cost_usd=1.0)
    tid = repo.add_trace(TraceRecord(run_id=rid, step=1, model_requested="a", model_routed="b",
                                     actions=[GuardrailAction(type="route", detail={"x": 1})],
                                     error={"code": "x"}, request_messages=[{"role": "user", "content": "hi"}]))
    t = repo.list_traces(rid)[0]
    assert t.id == tid and t.actions[0].detail == {"x": 1} and t.error == {"code": "x"}
    assert t.request_messages[0]["content"] == "hi"
    assert rid in [r.run_id for r in repo.list_runs(500)]


def test_transaction_rolls_back_on_error(repo_factory):
    repo = repo_factory()
    rid = f"rb-{uuid.uuid4().hex[:8]}"
    with pytest.raises(RuntimeError), repo.run_transaction(rid) as run:
        run.steps = 99
        repo.save_run(run)
        raise RuntimeError("boom")
    assert repo.get_run(rid) is None  # neither the update nor a placeholder row survives
    with repo.run_transaction(rid) as run:
        assert run.steps == 0
        run.steps = 1
        repo.save_run(run)
    assert repo.get_run(rid).steps == 1


def test_workers_never_exceed_step_limit_and_never_lose_usage(repo_factory):
    """4 'workers' (own gateway + own DB connection each) hammer one run concurrently."""
    settings = Settings(log_json=False, log_level="ERROR")
    pricing = load_pricing(settings.pricing_path)
    gateways = [Gateway(settings, pricing, repo_factory(), {"mock": MockProvider()}) for _ in range(4)]
    rid = f"race-{uuid.uuid4().hex[:8]}"
    allowed, blocked = [], []
    lock = threading.Lock()

    def worker(gw: Gateway) -> None:
        for i in range(12):
            req = ChatCompletionRequest.model_validate({
                "model": "mock-small", "messages": [{"role": "user", "content": f"question {i}"}],
                "tokenguard": {"run_id": rid, "max_steps": 20}})
            res = gw.prepare(req)
            if isinstance(res, Prepared):
                asyncio.run(gw.complete(res))  # accounting is a read-modify-write too
            with lock:
                (allowed if isinstance(res, Prepared) else blocked).append(res)

    threads = [threading.Thread(target=worker, args=(gw,)) for gw in gateways]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(allowed) == 20 and len(blocked) == 28
    assert all(isinstance(b, Blocked) and b.violation.code == "max_steps" for b in blocked)
    run = gateways[0].repo.get_run(rid)
    traces = [t for t in gateways[0].repo.list_traces(rid) if t.status.value == "ok"]
    assert run.steps == 20 and sorted(t.step for t in traces) == list(range(1, 21))
    assert run.tokens_in == sum(t.tokens_in for t in traces)  # no lost accounting updates
    assert run.tokens_out == sum(t.tokens_out for t in traces)


@needs_pg
def test_make_repository_selects_backend(tmp_path):
    pg = make_repository(str(tmp_path / "x.db"), PG_URL)
    assert isinstance(pg, PostgresRepository)
    pg.close()
    assert isinstance(make_repository(str(tmp_path / "x.db"), None), SQLiteRepository)


@needs_pg
def test_gateway_end_to_end_on_postgres(make_client):
    repo = PostgresRepository(PG_URL)
    client, _, _ = make_client(repo=repo)
    rid = f"pg-{uuid.uuid4().hex[:8]}"
    for q in ("one", "two"):
        assert client.post("/v1/chat/completions", json={"model": "mock-large", "run_id": rid,
                                                        "messages": [{"role": "user", "content": q}]}).status_code == 200
    data = client.get(f"/v1/runs/{rid}").json()
    assert data["run"]["steps"] == 2 and [t["step"] for t in data["traces"]] == [1, 2]
    repo.close()
