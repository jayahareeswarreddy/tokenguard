from app.guardrails.loop_detector import LoopDetector, canonical_arguments, error_signature, tool_call_signature
from tests.helpers import body, call, msgs, result, user

det = LoopDetector(window=8, max_repeats=3, min_cycles=3, max_error_repeats=3)


def history(*calls_and_results):
    out = [user("task")]
    for i, (name, args, res) in enumerate(calls_and_results):
        out += [call(name, args, f"c{i}"), result(res, f"c{i}")]
    return out


def test_canonical_arguments_ignore_key_order_and_whitespace():
    assert canonical_arguments('{"b": 1, "a": [1, 2]}') == canonical_arguments('{"a":[1,2],"b":1}')
    assert tool_call_signature("f", '{"b":1,"a":2}') == tool_call_signature("f", '{ "a": 2, "b": 1 }')
    assert tool_call_signature("f", '{"a":1}') != tool_call_signature("g", '{"a":1}')
    assert canonical_arguments("not json  at   all") == "not json at all"


def test_repeated_identical_calls_trip():
    h = history(*[("search", {"q": "x"}, f"result {i}") for i in range(3)])
    v = det.inspect(msgs(*h))
    assert v.tripped and v.code == "repeated_tool_call" and v.details["tool"] == "search"


def test_two_repeats_do_not_trip():
    h = history(*[("search", {"q": "x"}, "r") for _ in range(2)])
    assert not det.inspect(msgs(*h)).tripped


def test_distinct_calls_do_not_trip():
    h = history(*[("read_file", {"path": f"f{i}.py"}, "ok") for i in range(10)])
    assert not det.inspect(msgs(*h)).tripped


def test_oscillation_trips():
    seq = [("open", {"p": "a"}, "ok"), ("close", {"p": "a"}, "ok")] * 3
    v = det.inspect(msgs(*history(*seq)))
    assert v.tripped and v.code == "oscillation" and v.details["period"] == 2


def test_error_signature_masks_volatile_parts():
    a = error_signature("running...\nTimeoutError: request 4411 timed out after 3012ms on /srv/app/a1.py")
    b = error_signature("running...\nTimeoutError: request 9 timed out after 87ms on /srv/app/b22.py")
    assert a and a == b
    assert error_signature("all 12 tests passed") is None


def test_error_thrash_with_different_arguments():
    seq = [("run_tests", {"filter": f"t{i}"}, f"FAILED\nImportError: cannot import name 'x' (line {i})") for i in range(3)]
    v = det.inspect(msgs(*history(*seq)))
    assert v.tripped and v.code == "error_thrash"


def test_baseline_ignores_old_history():
    h = history(*[("search", {"q": "x"}, "r") for _ in range(3)])
    assert det.inspect(msgs(*h)).tripped
    assert not det.inspect(msgs(*h), call_baseline=3).tripped


def test_window_only_looks_at_recent_calls():
    old = [("search", {"q": "x"}, "r")] * 2
    new = [("read", {"p": str(i)}, "ok") for i in range(8)]
    assert not det.inspect(msgs(*history(*old, *new))).tripped


def test_api_loop_trips_circuit_breaker_and_reset(make_client):
    client, provider, repo = make_client()
    h = history(*[("search", {"q": "same"}, "nothing found") for _ in range(3)])
    r = client.post("/v1/chat/completions", json=body(h, run_id="loop"))
    assert r.status_code == 409
    err = r.json()["error"]
    assert err["type"] == "tokenguard_loop_detected" and err["code"] == "repeated_tool_call"
    assert provider.calls == []

    # circuit stays open even for an innocent-looking request
    r = client.post("/v1/chat/completions", json=body([user("new question")], run_id="loop"))
    assert r.status_code == 409 and r.json()["error"]["code"] == "circuit_open"

    assert client.post("/v1/runs/loop/reset").json()["status"] == "active"
    # same history again is now below the baseline; one more new call is fine
    r = client.post("/v1/chat/completions", json=body(h + [user("try something else")], run_id="loop"))
    assert r.status_code == 200
    assert repo.get_run("loop").loop_baseline == 3


def test_api_intervene_mode_returns_stop_message(make_client):
    client, _, _ = make_client()
    h = history(*[("search", {"q": "same"}, "nothing") for _ in range(3)])
    r = client.post("/v1/chat/completions", json=body(h, tokenguard={"run_id": "iv", "on_violation": "intervene"}))
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["choices"][0]["message"]["content"].startswith("[tokenguard] Stopped")
    assert data["tokenguard"]["intervention"]["code"] == "repeated_tool_call"
