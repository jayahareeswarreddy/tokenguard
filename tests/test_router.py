from app.models import RoutePolicy
from app.router import budget_fallback, complexity_score, route
from tests.helpers import body, msgs, user

HARD = "Analyze the architecture, find the root cause and refactor step by step:\n```python\nx = 1\n```"


def test_complexity_score_orders_prompts():
    easy = complexity_score(msgs(user("hi")), 10, None, None)
    hard = complexity_score(msgs(user(HARD)), 200, None, None)
    assert easy < 0.1
    assert hard > 0.5
    assert complexity_score(msgs(user("hi")), 10, None, "reasoning") >= 0.4
    assert complexity_score(msgs(user(HARD)), 200, None, "simple") < hard


def test_passthrough_keeps_model(pricing):
    assert route(RoutePolicy.passthrough, "mock-large", pricing, msgs(user("hi")), 10).model == "mock-large"


def test_cheap_first(pricing):
    assert route(RoutePolicy.cheap_first, "mock-large", pricing, msgs(user("hi")), 10).model == "mock-small"
    d = route(RoutePolicy.cheap_first, "mock-large", pricing, msgs(user(HARD)), 200, task_hint="complex")
    assert d.model == "mock-medium"


def test_balanced_and_quality_first(pricing):
    assert route(RoutePolicy.balanced, "mock-small", pricing, msgs(user("hi")), 10).model == "mock-small"
    assert route(RoutePolicy.balanced, "mock-small", pricing, msgs(user(HARD)), 200, task_hint="code").model == "mock-large"
    assert route(RoutePolicy.quality_first, "mock-small", pricing, msgs(user(HARD)), 200).model == "mock-large"


def test_routing_stays_on_provider(pricing):
    d = route(RoutePolicy.cheap_first, "gpt-4o", pricing, msgs(user("hi")), 10)
    assert pricing.models[d.model].provider == "openai" and d.model == "gpt-4.1-nano"


def test_budget_fallback_picks_cheaper_same_provider(pricing):
    assert budget_fallback(pricing, "mock-large") == "mock-small"
    assert budget_fallback(pricing, "mock-small") is None
    assert pricing.models[budget_fallback(pricing, "gpt-4o")].provider == "openai"


def test_api_route_policy(make_client):
    client, provider, repo = make_client()
    r = client.post("/v1/chat/completions", json=body([user("hi")], route_policy="cheap_first", run_id="rt"))
    assert r.status_code == 200
    assert provider.calls[-1]["model"] == "mock-small"
    assert r.headers["X-TokenGuard-Model"] == "mock-small"
    t = repo.list_traces("rt")[0]
    assert t.model_requested == "mock-large" and t.model_routed == "mock-small"


def test_api_budget_fallback_after_threshold(make_client):
    client, provider, repo = make_client(fallback_threshold=0.75)
    opts = {"run_id": "fb", "max_cost_usd": 0.01}
    prompt = "p" * 4000  # ~1000 tokens: $0.0025 per step on mock-large
    models = []
    for _ in range(4):
        r = client.post("/v1/chat/completions", json=body([user(prompt)], tokenguard=opts))
        assert r.status_code == 200
        models.append(provider.calls[-1]["model"])
    assert models[:3] == ["mock-large"] * 3
    assert models[3] == "mock-small"  # after >= 75% of $0.01 was spent
    fb = [a for a in repo.list_traces("fb")[3].actions if a.type.value == "budget_fallback"]
    assert fb and fb[0].detail["from"] == "mock-large" and fb[0].detail["budget_used"] >= 0.75
