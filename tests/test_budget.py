from app.guardrails.budget import check_budget, completion_token_cap, effective_limits, usage_ratio
from app.models import GuardrailOptions, ModelPricing, RunLimits, RunState
from tests.helpers import body, user

PRICE = ModelPricing(provider="mock", tier="quality", input_per_1m=2.5, output_per_1m=10.0)


def run(**kw) -> RunState:
    limits = kw.pop("limits", RunLimits())
    return RunState(run_id="r", limits=limits, **kw)


def test_effective_limits_precedence():
    stored = RunLimits(max_steps=10, max_tokens=None, max_cost_usd=1.0)
    lim = effective_limits(stored, GuardrailOptions(max_steps=3), 50, 1000, 5.0)
    assert lim == RunLimits(max_steps=3, max_tokens=1000, max_cost_usd=1.0)


def test_steps_limit_blocks_at_limit():
    assert check_budget(run(steps=2, limits=RunLimits(max_steps=3)), PRICE, 10) is None
    v = check_budget(run(steps=3, limits=RunLimits(max_steps=3)), PRICE, 10)
    assert v and v.code == "max_steps" and v.limit == 3 and v.current == 3 and v.http_status() == 429


def test_token_limit_is_projected_with_prompt():
    r = run(tokens_in=900, tokens_out=50, limits=RunLimits(max_tokens=1000))
    assert check_budget(r, PRICE, 40) is None
    v = check_budget(r, PRICE, 60)
    assert v and v.code == "max_tokens" and v.projected == 1010


def test_cost_limit():
    r = run(cost_usd=0.009, limits=RunLimits(max_cost_usd=0.01))
    assert check_budget(r, PRICE, 100) is None  # +$0.00025
    v = check_budget(r, PRICE, 1000)  # +$0.0025
    assert v and v.code == "max_cost_usd"
    assert "cost budget exhausted" in v.message


def test_unlimited_never_blocks():
    assert check_budget(run(steps=10_000, tokens_in=10**9, cost_usd=10**6), PRICE, 10**6) is None


def test_completion_cap_uses_tightest_limit():
    r = run(tokens_in=900, limits=RunLimits(max_tokens=1000, max_cost_usd=1.0))
    assert completion_token_cap(r, PRICE, 50) == 50
    r = run(cost_usd=0.0099, limits=RunLimits(max_cost_usd=0.01))
    # $0.0001 left - prompt cost (0) => 10 output tokens at $10/1M
    assert completion_token_cap(r, PRICE, 0) == 10


def test_usage_ratio():
    r = run(tokens_in=500, cost_usd=0.8, limits=RunLimits(max_tokens=1000, max_cost_usd=1.0))
    assert usage_ratio(r) == 0.8


def test_api_cost_limit_returns_structured_error(make_client):
    client, provider, _ = make_client()
    long = "x" * 4000  # ~1000 tokens => $0.0025 per call on mock-large
    opts = {"run_id": "cost", "max_cost_usd": 0.004}
    assert client.post("/v1/chat/completions", json=body([user(long)], tokenguard=opts)).status_code == 200
    r = client.post("/v1/chat/completions", json=body([user(long)], tokenguard=opts))
    assert r.status_code == 429
    err = r.json()["error"]
    assert err["type"] == "tokenguard_budget_exceeded"
    assert err["code"] == "max_cost_usd"
    assert err["limit"] == 0.004 and err["current"] > 0 and err["projected"] > 0.004
    assert r.headers["X-TokenGuard-Blocked"] == "max_cost_usd"
    assert r.headers["x-should-retry"] == "false"  # OpenAI SDKs must not auto-retry a block
    assert len(provider.calls) == 1  # blocked request never reached the upstream


def test_api_token_limit_and_steps(make_client):
    client, _, repo = make_client()
    opts = {"run_id": "tok", "max_tokens": 60, "max_steps": 5}
    r = client.post("/v1/chat/completions", json=body([user("a" * 120)], tokenguard=opts))
    assert r.status_code == 200
    r = client.post("/v1/chat/completions", json=body([user("a" * 120)], tokenguard=opts))
    assert r.status_code == 429 and r.json()["error"]["code"] == "max_tokens"
    statuses = [t.status.value for t in repo.list_traces("tok")]
    assert statuses == ["ok", "blocked_budget"]


def test_api_clamps_max_tokens_near_budget(make_client):
    client, provider, _ = make_client()
    opts = {"run_id": "clamp", "max_tokens": 200}
    r = client.post("/v1/chat/completions", json=body([user("hello")], max_tokens=1000, tokenguard=opts))
    assert r.status_code == 200
    sent = provider.calls[-1]["max_tokens"]
    assert sent < 200
    actions = [a["type"] for a in r.json()["tokenguard"]["actions"]]
    assert "clamp_max_tokens" in actions


def test_top_level_max_tokens_keeps_openai_meaning(make_client):
    client, provider, _ = make_client()
    r = client.post("/v1/chat/completions", json=body([user("hi")], max_tokens=7, run_id="mt"))
    assert r.status_code == 200
    assert provider.calls[-1]["max_tokens"] == 7
    assert r.json()["tokenguard"]["run"]["limits"]["max_tokens"] == 500_000  # default run budget untouched
    for key in ("tokenguard", "run_id"):
        assert key not in provider.calls[-1]
