import json

from tests.helpers import body, call, result, user


def events(text: str) -> list:
    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            data = line[6:]
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


def test_stream_relays_content_and_accounts_usage(make_client):
    client, provider, repo = make_client()
    r = client.post("/v1/chat/completions", json=body([user("stream me please")], stream=True, run_id="s1"))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = events(r.text)
    assert evs[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in evs[:-1] if e["choices"])
    assert text == "Mock answer to: stream me please"
    # client did not ask for usage -> the usage chunk the gateway requested is not relayed
    assert not any(isinstance(e, dict) and "usage" in e for e in evs)
    assert provider.calls[-1]["stream_options"] == {"include_usage": True}
    t = repo.list_traces("s1")[0]
    assert t.stream and t.usage_source == "upstream" and t.tokens_out > 0 and t.cost_usd > 0
    assert t.response_message["content"] == text


def test_stream_usage_relayed_when_requested(make_client):
    client, _, _ = make_client()
    r = client.post("/v1/chat/completions",
                    json=body([user("hi")], stream=True, stream_options={"include_usage": True}, run_id="s2"))
    assert any(isinstance(e, dict) and e.get("usage") for e in events(r.text))


def test_stream_tool_calls_and_estimated_usage(make_client):
    responder = lambda p: {"role": "assistant", "content": None, "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": '{"city": "Paris"}'}}]}
    client, _, repo = make_client(responder=responder, report_usage=False)
    r = client.post("/v1/chat/completions", json=body([user("weather?")], stream=True, run_id="s3"))
    assert r.status_code == 200
    t = repo.list_traces("s3")[0]
    assert t.usage_source == "estimated" and t.tokens_in > 0 and t.tokens_out > 0
    tc = t.response_message["tool_calls"][0]
    assert tc["function"] == {"name": "lookup", "arguments": '{"city": "Paris"}'} and tc["id"] == "t1"
    assert t.finish_reason == "tool_calls"


def test_blocked_stream_intervene_and_error(make_client):
    client, provider, _ = make_client()
    loop = [user("go")] + [m for i in range(3) for m in (call("s", {"q": 1}, f"c{i}"), result("none", f"c{i}"))]
    r = client.post("/v1/chat/completions", json=body(loop, stream=True, tokenguard={"run_id": "s4", "on_violation": "intervene"}))
    evs = events(r.text)
    assert r.status_code == 200 and evs[-1] == "[DONE]"
    assert evs[0]["choices"][0]["delta"]["content"].startswith("[tokenguard] Stopped")
    r = client.post("/v1/chat/completions", json=body(loop, stream=True, run_id="s5"))
    assert r.status_code == 409
    assert provider.calls == []
