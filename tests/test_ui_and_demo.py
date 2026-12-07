def test_root_redirects_to_dashboard(make_client):
    client, _, _ = make_client()
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/ui"
    page = client.get("/ui")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "<title>tokenguard" in page.text and "/v1/runs" in page.text


def test_demo_scenarios_listed(make_client):
    client, _, _ = make_client()
    names = [s["name"] for s in client.get("/v1/demo/scenarios").json()]
    assert {"infinite_tool_loop", "huge_log_outputs", "normal_multi_step"} <= set(names)
    assert client.post("/v1/demo/does-not-exist").status_code == 404


def test_loop_demo_runs_off_and_on(make_client):
    client, provider, repo = make_client()
    res = client.post("/v1/demo/infinite_tool_loop").json()
    assert res["off"]["outcome"] == "agent_cap"
    assert res["on"]["outcome"] == "stopped:repeated_tool_call"
    off, on = repo.get_run(res["off"]["run_id"]), repo.get_run(res["on"]["run_id"])
    assert off.steps == 30 and on.steps == 3 and on.status.value == "tripped"
    assert provider.calls == []  # demos use their own scripted model, not the app's provider


def test_normal_demo_is_unchanged_by_guardrails(make_client):
    client, _, repo = make_client()
    res = client.post("/v1/demo/normal_multi_step").json()
    assert res["off"]["outcome"] == res["on"]["outcome"] == "completed"
    off, on = repo.get_run(res["off"]["run_id"]), repo.get_run(res["on"]["run_id"])
    assert off.steps == on.steps and off.tokens_in == on.tokens_in
