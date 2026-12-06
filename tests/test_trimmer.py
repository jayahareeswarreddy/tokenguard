import json

from app.guardrails.trimmer import Trimmer
from app.models import ActionType
from tests.helpers import body, call, msgs, result, user

tr = Trimmer(max_chars=2000, head_lines=5, tail_lines=5, max_error_lines=10, history_max_tokens=3000, keep_last=4)


def big_log(n: int = 2000) -> str:
    lines = [f"INFO step {i} processed record id={i} ok" for i in range(n)]
    lines[700] = "ERROR database connection refused on attempt 700"
    lines[1200] = "Traceback (most recent call last):"
    return "\n".join(lines)


def test_short_output_untouched():
    assert tr.trim_tool_output("hello\nworld") == "hello\nworld"


def test_log_keeps_head_tail_and_error_lines():
    log = big_log()
    out = tr.trim_tool_output(log)
    assert len(out) <= 2000 < len(log)
    lines = out.splitlines()
    assert lines[0] == "INFO step 0 processed record id=0 ok"
    assert lines[-1] == "INFO step 1999 processed record id=1999 ok"
    assert "ERROR database connection refused on attempt 700" in out
    assert "Traceback (most recent call last):" in out
    assert "[tokenguard: trimmed" in out


def test_json_array_is_compacted_structurally():
    data = {"items": [{"id": i, "name": f"item-{i}", "tags": ["a", "b"]} for i in range(3000)], "total": 3000}
    raw = json.dumps(data, indent=2)
    out = tr.trim_tool_output(raw)
    assert len(out) <= 2000
    parsed = json.loads(out)  # still valid JSON
    assert parsed["total"] == 3000
    assert parsed["items"][0]["id"] == 0 and parsed["items"][-1]["id"] == 2999
    assert any(isinstance(x, str) and "items trimmed" in x for x in parsed["items"])


def test_single_huge_line_uses_char_trimming():
    out = tr.trim_tool_output("z" * 50_000)
    assert len(out) < 2100 and "[tokenguard: trimmed" in out


def test_apply_reports_sizes_and_actions():
    messages = msgs(user("go"), call("logs", {}), result(big_log()))
    _, rep = tr.apply(messages)
    assert rep.chars_before > rep.chars_after and rep.tokens_trimmed > 0
    assert [a.type for a in rep.actions] == [ActionType.trim_tool_output]
    assert rep.actions[0].detail["chars_before"] == len(big_log())
    assert messages[2].content == big_log()  # input not mutated


def test_history_trim_keeps_system_and_tool_pairs():
    raw = [{"role": "system", "content": "you are an agent"}]
    for i in range(30):
        raw += [user(f"question {i} " + "q" * 400), call("search", {"i": i}, f"c{i}"), result("r" * 400, f"c{i}")]
    out, rep = tr.apply(msgs(*raw))
    assert out[0].role == "system" and out[0].content == "you are an agent"
    assert out[1].role == "system" and "earlier messages" in out[1].content
    assert rep.tokens_after <= 3000
    assert any(a.type == ActionType.trim_history for a in rep.actions)
    # every tool result still follows its assistant call
    for i, m in enumerate(out):
        if m.role == "tool":
            prev = out[i - 1]
            assert prev.tool_calls and prev.tool_calls[0].id == m.tool_call_id
    assert out[-1].tool_call_id == "c29"


def test_api_trims_and_records_before_after(make_client):
    client, provider, repo = make_client(tool_output_max_chars=2000)
    h = [user("check logs"), call("read_logs", {}), result(big_log())]
    r = client.post("/v1/chat/completions", json=body(h, run_id="trim"))
    assert r.status_code == 200
    sent = provider.calls[-1]["messages"][-1]["content"]
    assert len(sent) <= 2000
    t = repo.list_traces("trim")[0]
    assert t.chars_before > t.chars_after and t.tokens_before > t.tokens_after
    assert t.actions[0].type == ActionType.trim_tool_output
