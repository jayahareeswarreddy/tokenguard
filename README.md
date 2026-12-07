# tokenguard

[![CI](https://github.com/jayahareeswarreddy/tokenguard/actions/workflows/ci.yml/badge.svg)](https://github.com/jayahareeswarreddy/tokenguard/actions/workflows/ci.yml)

**An OpenAI-compatible gateway that puts hard limits on what an LLM agent can spend, and stops it when it loops.**

Point any OpenAI client at tokenguard instead of the provider. Each agent task gets a `run_id`. For every call in that run, tokenguard does six things:

- **Enforces budgets.** It blocks a call that would exceed the run's step, token or dollar limit, and returns a structured error naming the limit.
- **Detects loops.** It hashes tool calls and tool errors, and trips a circuit breaker on repeated calls, A/B oscillation or the same error coming back.
- **Trims context.** It shortens 100 KB logs and JSON dumps before they are re-sent at every step, and drops old history when the conversation gets too long.
- **Routes models.** It picks a cheap or strong model from prompt complexity, and switches to a cheaper model once a run has used 75% of its budget.
- **Traces every step.** It stores each step (tokens, cost, latency, the guardrail actions taken, sizes before and after trimming) in SQLite or PostgreSQL, viewable through the API, a replay CLI or a web dashboard.
- **Proves the effect.** A benchmark runs the same agent scenarios with guardrails off and on.

```
                     ┌──────────────────────────── tokenguard ─────────────────────────────┐
 agent / OpenAI SDK  │ circuit   loop      trimmer   router +   budget    max_tokens  step  │   upstream
 ──────────────────► │ breaker ► detector ► (tool  ► fallback ► check  ►  clamp     ► reserve├──► OpenAI-compatible
  POST /v1/chat/     │                      output,                                         │   API, or offline
  completions        │                      history)                                        │   mock provider
 ◄────────────────── │ ◄── usage accounting (upstream usage or estimate) ◄── stream / JSON ◄─┤
  + tokenguard info  │            │                                                         │
                     └────────────┼─────────────────────────────────────────────────────────┘
                                  ▼
                       TraceRepository (SQLite · PostgreSQL · in-memory)
                       GET /v1/runs/{run_id} · python -m app.cli replay <run_id> · /ui
```

## Dashboard

Open **http://localhost:8000/ui** (or just `/`) after starting the gateway.

![Runs dashboard](docs/dashboard.png)

- **Runs list:** status (loop stopped, budget used, step limit), steps, tokens and cost for every run, grouped by month and filterable.
- **Simulate buttons:** run a scripted agent scenario (infinite loop, oscillation, error thrash, huge logs, huge JSON, budget exhaustion, normal task) twice, with guardrails OFF and ON, and show the two runs side by side. Everything is offline, using the mock model.
- **Run detail:** steps, token and cost meters against the limits, a circuit-breaker banner with a **Reset** button, and a step-by-step timeline. Each step shows the model, tokens, cost, latency, tokens trimmed and what each guardrail did. Click a step to see the messages that were sent and the reply.

![Run detail](docs/run-detail.png)

It is a single static page (`app/static/index.html`, plain HTML/CSS/JS, no build step) that reads the same `/v1/runs` API the CLI uses. Demos are served by `POST /v1/demo/{scenario}`.

## Why

Agent frameworks call the model in a loop: think, call a tool, read the output, repeat. Three failures show up in production again and again:

| Problem | What it costs | What tokenguard does |
|---|---|---|
| **Runaway runs.** No per-task ceiling; a stuck agent keeps going overnight. | Unbounded spend, found on the invoice | Per-run `max_steps`, `max_tokens`, `max_cost_usd`, checked *before* each call |
| **Loops and thrashing.** The same `search("x")` 40 times, A→B→A→B, or retrying into the same exception. | Every repeat is a paid call that resends the whole history | Deterministic signature hashing plus a circuit breaker |
| **Context bloat.** One tool returns a 200 KB log, and it is resent at every later step. | Prompt size grows step after step; quality drops in the noise | Tool-output trimming that keeps head, tail and error lines, plus history trimming |

## Benchmark

`python -m benchmarks.run_eval` drives seven scripted agent scenarios through the gateway twice, with guardrails OFF (plain proxy with accounting) and ON. The model and tool behaviour are identical in both modes; only the gateway differs. Everything runs offline against the mock provider. Costs use the `mock-large` price ($2.50 / $10.00 per 1M tokens in and out) from `config/models.json`.

| Scenario | OFF: outcome | OFF: steps | OFF: tokens | OFF: cost | ON: outcome | ON: steps | ON: tokens | ON: cost | Tokens saved |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `infinite_tool_loop` | agent_cap | 30 | 12,975 | $0.0351 | stopped:repeated_tool_call | 3 | 285 | $0.0010 | 97.8% |
| `oscillating_loop` | agent_cap | 30 | 60,420 | $0.1531 | stopped:oscillation | 6 | 2,436 | $0.0065 | 96.0% |
| `error_thrash` | agent_cap | 30 | 78,570 | $0.1987 | stopped:error_thrash | 3 | 729 | $0.0020 | 99.1% |
| `huge_log_outputs` | completed | 6 | 238,423 | $0.5966 | completed | 6 | 10,751 | $0.0274 | 95.5% |
| `huge_json_outputs` | completed | 5 | 189,337 | $0.4736 | completed | 5 | 6,217 | $0.0158 | 96.7% |
| `budget_exhaustion` | agent_cap | 40 | 649,845 | $1.6281 | stopped:max_cost_usd | 21 | 174,789 | $0.0986 | 73.1% |
| `normal_multi_step` | completed | 5 | 991 | $0.0029 | completed | 5 | 991 | $0.0029 | 0.0% |

- **Tokens:** 1,230,561 OFF → 196,198 ON (**84.1% saved**)
- **Cost per task:** $0.4412 OFF → $0.0220 ON
- **Loops stopped:** 3 of 3 loop scenarios
- **Tasks still completed with guardrails ON:** 3 of 3 (the log, JSON and normal tasks finish in the same number of steps)
- **Gateway overhead per request, excluding the upstream call:** OFF p50 0.5 ms / p95 1.4 ms; ON p50 1.2 ms / p95 13 ms

How to read these numbers:

- **OFF never stops a loop on its own.** "agent_cap" means the agent's own 30- or 40-step safety cap ended the run. Without that cap the OFF numbers would keep growing.
- **The token savings in the loop scenarios come from stopping early.** In the log and JSON scenarios they come from trimming alone: same steps, same final answer.
- **`budget_exhaustion` (limit $0.10):** the run switches to `mock-small` at step 10, when 75% of the budget is spent. It works 11 more steps on the cheap model, then is stopped at the limit ($0.0986 spent).
- **`normal_multi_step` is the false-positive check.** The guardrails changed nothing on a healthy run.
- **Overhead is the time spent inside the gateway** (guardrails, routing, accounting, SQLite writes), measured in process on a Windows 11 laptop with Python 3.13. The ON p95 is set by requests carrying ~400 KB of history; it varies between runs (8–13 ms here). Trimming and error signatures are cached, because agents resend the same outputs every step.

Full results: [`benchmarks/results/results.md`](benchmarks/results/results.md) and [`results.json`](benchmarks/results/results.json).

### Live benchmark (real model)

The offline benchmark scripts the model. `benchmarks/live_eval.py` sends every call to a real OpenAI-compatible endpoint instead, so the model itself decides when to call a tool, retry or answer, and token counts come from the provider's own `usage`. Its five scenarios:

- **`log_investigation`:** three tool calls, each returning a 1,000-line log.
- **`json_report`:** three paginated JSON dumps.
- **`polling_loop`:** a deploy status that never changes.
- **`failing_migration`:** the same error with a different pid every time.
- **`normal_task`:** a short false-positive check.

Each runs with guardrails OFF and ON.

```bash
export LIVE_API_KEY=...        # read from the environment, never from the command line
python -m benchmarks.live_eval --base-url https://api.openai.com/v1 --model gpt-4o-mini --price-in 0.15 --price-out 0.60
# any OpenAI-compatible host works: NVIDIA NIM, Groq, vLLM, Ollama (--allow-no-key) ...
```

It writes `benchmarks/results/live_results.{md,json}`, with the model, date, prices and each run's final answer, so you can check that trimming did not change the answer. Real models are not deterministic: run it a few times before quoting numbers.

## Quickstart

**Docker (one command, offline by default):**

```bash
docker compose up --build          # dashboard: http://localhost:8000/ui; set TOKENGUARD_PORT=8017 if 8000 is taken
```

In compose, every model is answered by the mock provider (`TOKENGUARD_FORCE_PROVIDER=mock`). To proxy a real API instead:

```bash
TOKENGUARD_FORCE_PROVIDER= TOKENGUARD_UPSTREAM_API_KEY=sk-... docker compose up --build
```

With PostgreSQL instead of SQLite (for several gateway workers):

```bash
TOKENGUARD_DATABASE_URL=postgresql://tokenguard:tokenguard@postgres:5432/tokenguard   docker compose --profile postgres up --build
```

**Local:**

```bash
pip install -r requirements-dev.txt
python -m pytest                           # 61 tests; 5 Postgres tests need TOKENGUARD_TEST_DATABASE_URL
TOKENGUARD_FORCE_PROVIDER=mock python -m app.cli serve --port 8000
python -m benchmarks.run_eval              # regenerates benchmarks/results/
```

## Usage

### curl

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "gpt-4o",
  "messages": [{"role": "user", "content": "Summarize our Q3 incidents"}],
  "tokenguard": {"run_id": "incident-42", "max_steps": 20, "max_cost_usd": 0.50, "route_policy": "balanced"}
}'
```

The response is a normal chat completion with one extra `tokenguard` key. This output is from the Docker container with the mock provider; the short, simple prompt was routed to the cheap tier:

```json
"tokenguard": {
  "run_id": "incident-42", "step": 1, "model_requested": "gpt-4o", "model_routed": "gpt-4.1-nano",
  "cost_usd": 5.8e-06, "usage_source": "upstream",
  "actions": [{"type": "route", "detail": {"policy": "balanced", "from": "gpt-4o", "to": "gpt-4.1-nano", "score": 0.001}}],
  "run": {"steps": 1, "tokens_in": 14, "tokens_out": 11, "cost_usd": 5.8e-06,
          "limits": {"max_steps": 20, "max_tokens": 500000, "max_cost_usd": 0.5}}
}
```

Every response also carries the `X-TokenGuard-Run-Id`, `X-TokenGuard-Step` and `X-TokenGuard-Model` headers.

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-...")  # key is unused with the mock provider
guard = {"tokenguard": {"run_id": "agent-run-7", "max_steps": 30, "max_cost_usd": 1.00}}

resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "hi"}],
    extra_body=guard,
)

for chunk in client.chat.completions.create(model="gpt-4o", messages=[...], stream=True, extra_body=guard):
    print(chunk.choices[0].delta.content or "", end="") if chunk.choices else None
```

Streaming is relayed chunk by chunk. tokenguard asks the upstream for `stream_options.include_usage` so it can count tokens exactly. It strips that usage chunk again if your client did not ask for it. If the upstream sends no usage, the gateway estimates it from the text it relayed. The trace records which one was used (`usage_source`).

### Guardrail metadata

Send it as a `tokenguard` object in the body (`extra_body` in the SDK). `run_id`, `max_steps`, `max_cost_usd`, `route_policy`, `task_hint` and `on_violation` are also accepted as top-level fields. `run_id` can also come from an `X-TokenGuard-Run-Id` header.

| Field | Meaning |
|---|---|
| `run_id` | Groups calls into one agent run. If missing, a new run is created for each call. |
| `max_steps` | Maximum number of calls in the run. |
| `max_tokens` | **Run-level** token budget (input + output). A top-level `max_tokens` keeps its OpenAI meaning and is forwarded unchanged. |
| `max_cost_usd` | Run-level cost budget, priced from `config/models.json`. |
| `route_policy` | `passthrough` (default), `cheap_first`, `balanced` or `quality_first`. |
| `task_hint` | Router hint: `simple`, `extract` or `classify` lowers complexity; `code`, `reasoning`, `complex` or `plan` raises it. |
| `on_violation` | `error` (default): HTTP error. `intervene`: a normal 200 completion telling the agent to stop and report back, for frameworks that crash on errors. |

Limits given in a request override the run's stored limits, which override the server defaults.

### When a guardrail stops a request

Budget limits return **429**; loops return **409**. The body is shaped like an OpenAI error, so the SDKs raise `APIStatusError` with the details. Example bodies (values illustrative):

```json
{"error": {
  "type": "tokenguard_budget_exceeded", "code": "max_cost_usd",
  "message": "Run 'agent-run-7' cost budget exhausted: $0.0991 spent, this request would bring it to ~$0.1034, limit $0.1000.",
  "run_id": "agent-run-7", "limit": 0.1, "current": 0.0991, "projected": 0.1034, "details": {}, "param": null}}
```

```json
{"error": {
  "type": "tokenguard_loop_detected", "code": "repeated_tool_call",
  "message": "Tool 'search' was called 3 times in a row with identical arguments.",
  "run_id": "agent-run-7",
  "details": {"tool": "search", "arguments": "{\"q\":\"x\"}", "signature": "01901532826a47d5", "repeats": 3}}}
```

- **Error codes:** `max_steps`, `max_tokens`, `max_cost_usd`, `repeated_tool_call`, `oscillation`, `error_thrash` and `circuit_open`.
- **Blocks are final.** Block responses carry `x-should-retry: false`, so the OpenAI SDKs do not auto-retry them.
- **Circuit breaker:** after a loop, the run stays blocked until you call `POST /v1/runs/{run_id}/reset`. The reset moves the detector's baseline past the loop history, so the agent can continue with a different approach.

## How each guardrail works

**Budget** ([app/guardrails/budget.py](app/guardrails/budget.py))

- Usage is projected with the estimated prompt of the request about to be sent. If the run's usage plus that prompt would cross a limit, the request is blocked and never reaches the upstream.
- When little budget is left, `max_tokens` is clamped so the completion cannot overshoot.
- A response that does push the run over its limit is counted (that money is already spent), and the next request is blocked.

**Loop detector** ([app/guardrails/loop_detector.py](app/guardrails/loop_detector.py))

- Agents resend their whole history, so the detector reads the tool calls and tool results in the request itself. It needs no model and has no randomness.
- **Tool calls** hash to `sha256(name + canonical JSON arguments)`, with keys sorted and whitespace removed.
- **Tool errors** hash the last error line after masking numbers, quoted strings, hex values, UUIDs and paths. So `timed out after 3012ms on /srv/a1.py` matches `timed out after 87ms on /srv/b2.py`.
- Within a sliding window (default 8), it trips on three patterns: the same call 3 times in a row; a cycle repeated 3 times (A B A B A B); or the same error 3 times, even when the arguments differ.

**Trimmer** ([app/guardrails/trimmer.py](app/guardrails/trimmer.py))

- **Tool outputs over 4,000 characters** are shortened:
  - JSON is compacted structurally: long arrays keep their first and last items plus an `"N of M items trimmed"` marker, and the result is still valid JSON.
  - Text keeps the first 20 and last 20 lines plus up to 20 error, exception, traceback or failure lines from the middle.
- **History over 16,000 tokens** drops its oldest non-system messages. An assistant `tool_calls` message is never separated from its tool results, and a one-line system note says what was dropped.
- Every trim is recorded with sizes before and after.

**Router** ([app/router.py](app/router.py))

- **Complexity score.** It is computed from prompt size, reasoning and code keywords, code blocks, the number of tools and `task_hint`.
- **Tier choice.** The policy maps the score to a tier (`cheap`, `balanced` or `quality`), and the cheapest model of that tier whose context window fits is chosen.
- **Same provider.** Routing never switches providers.
- **Budget fallback.** At `TOKENGUARD_FALLBACK_THRESHOLD` (default 0.75) of the token or cost budget, the run moves to the catalogue's `fallback_model`, or to the cheapest model on the same provider.

## Inspecting and replaying runs

The easiest way is the dashboard at http://localhost:8000/ui. From the command line:

```bash
curl localhost:8000/v1/runs/agent-run-7        # run totals + every step as JSON
curl localhost:8000/v1/runs                    # recent runs
python -m app.cli runs
python -m app.cli replay agent-run-7 --payloads
docker compose exec tokenguard python -m app.cli replay agent-run-7
```

```
run sdk-demo  status=tripped (repeated_tool_call)
  steps 2/50   tokens 32/500000   cost $0.000177/$0.0500

step   1  2026-12-06 14:05:34  ok             gpt-4o    in      8  out     5  $0.000070      1.4 ms (overhead 1.26)
step   2  2026-12-06 14:05:34  ok             gpt-4o    in     11  out     8  $0.000107     30.5 ms (overhead 29.70)
step   3  2026-12-06 14:05:34  blocked_loop   gpt-4o    in      0  out     0  $0.000000      1.4 ms (overhead 1.41)
      * BLOCKED: repeated_tool_call {"tool": "search", "arguments": "{\"q\":\"x\"}", "repeats": 3, ...}
```

Each trace stores:

- the timestamp, `run_id`, step and status;
- the requested and routed model, with the reason for the route;
- tokens in and out, and where the usage came from (`usage_source`);
- the cost, total latency, upstream latency and gateway overhead;
- characters and tokens before and after trimming;
- the guardrail actions taken, any error, and the request and response messages (turn the messages off with `TOKENGUARD_STORE_PAYLOADS=false`).

## Project layout

```
app/
  main.py               FastAPI app factory and routes (/v1/chat/completions, /v1/runs, /v1/demo, /ui, /healthz)
  demo.py               runs a benchmark scenario with guardrails off and on for the dashboard
  static/index.html     the dashboard (single file, no build step)
  proxy.py              Gateway pipeline: guardrails → upstream → accounting → trace; SSE relay
  providers.py          OpenAICompatibleProvider (httpx) and the deterministic MockProvider
  router.py             complexity score, routing policies, budget fallback
  guardrails/
    budget.py           limits, pre-flight check, max_tokens clamp
    loop_detector.py    signatures, repeat/oscillation/error-thrash detection
    trimmer.py          tool-output and history trimming
  storage.py            TraceRepository protocol + run locking; SQLite, PostgreSQL and in-memory backends
  models.py             Pydantic v2 models (requests, pricing, run state, traces, violations)
  config.py             Settings from TOKENGUARD_* env vars; pricing loader (JSON or YAML)
  tokens.py             token estimator
  log.py                JSON structured logging
  cli.py                runs / replay / serve
config/models.json      model catalogue: provider, tier, price per 1M tokens, context window
benchmarks/             run_eval.py + scenarios.py (offline), live_eval.py (real model), results/
.github/workflows/      CI: ruff, pytest on Python 3.11/3.12 against a Postgres service, benchmark, Docker smoke test
tests/                  unit + integration tests (budget, loops, trimming, routing, storage, streaming, upstream, dashboard + demos)
```

### Core data models ([app/models.py](app/models.py))

| Model | Purpose |
|---|---|
| `ChatCompletionRequest` | An OpenAI request with `extra="allow"`, so unknown OpenAI params pass through. `guardrail_options()` merges the metadata; `upstream_payload()` strips it before forwarding. |
| `GuardrailOptions` | `run_id`, `max_steps`, `max_tokens`, `max_cost_usd`, `route_policy`, `task_hint`, `on_violation` |
| `ModelPricing`, `PricingConfig` | The catalogue in `config/models.json`; `cost(prompt, completion)` |
| `RunState`, `RunLimits` | Per-run totals, limits, circuit-breaker status, loop baselines |
| `GuardrailAction` | One action (`trim_tool_output`, `route`, `budget_fallback`, `loop_block` …) with details |
| `TraceRecord` | One step, as stored and as returned by `GET /v1/runs/{id}` |
| `GuardrailViolation` | Why a request was stopped; renders the 429/409 body |

## Configuration

Every setting is an environment variable `TOKENGUARD_<NAME>`; see [app/config.py](app/config.py) and [.env.example](.env.example).

| Variable | Default | |
|---|---|---|
| `TOKENGUARD_FORCE_PROVIDER` | (none) | `mock` serves every model offline |
| `TOKENGUARD_UPSTREAM_BASE_URL` / `_API_KEY` | `https://api.openai.com/v1` / (none) | Any OpenAI-compatible server (vLLM, Ollama, LM Studio, gateways) |
| `TOKENGUARD_DEFAULT_MAX_STEPS` / `_TOKENS` / `_COST_USD` | 50 / 500000 / 5.0 | Defaults for runs that send no limits (`none` = unlimited) |
| `TOKENGUARD_FALLBACK_THRESHOLD` | 0.75 | Budget share at which the run switches to a cheaper model |
| `TOKENGUARD_LOOP_WINDOW` / `_MAX_REPEATS` / `_MIN_CYCLES` / `_MAX_ERROR_REPEATS` | 8 / 3 / 3 / 3 | Loop detector |
| `TOKENGUARD_TOOL_OUTPUT_MAX_CHARS` | 4000 | Trim tool outputs above this |
| `TOKENGUARD_HISTORY_MAX_TOKENS` / `_KEEP_LAST` | 16000 / 8 | History trimming |
| `TOKENGUARD_ON_VIOLATION` | `error` | or `intervene` |
| `TOKENGUARD_GUARDRAILS_ENABLED` | true | false = plain proxy with accounting and traces |
| `TOKENGUARD_DB_PATH` | `tokenguard.db` (`/data/tokenguard.db` in Docker) | SQLite file |
| `TOKENGUARD_DATABASE_URL` | (none) | `postgresql://…` switches storage to PostgreSQL |

**Pricing.** The prices in `config/models.json` are illustrative; check your provider's price list before relying on the cost numbers. YAML catalogues work too. A model missing from the catalogue is rejected with 400, because a cost guard cannot track an unpriced model.

## Design notes and limits

- **Token estimates.** The upstream's reported `usage` is used whenever it exists. Pre-flight checks, and providers that report nothing, fall back to a ~4-characters-per-token estimate. That is deterministic and errs high on JSON and code, which is the safe direction for a budget, but it is not exact for every tokenizer.
- **Consistency across workers.** Every read-modify-write of a run (the check that reserves a step, the usage accounting, a reset) runs inside `repo.run_transaction(run_id)`:
  - SQLite takes the database write lock (`BEGIN IMMEDIATE`);
  - PostgreSQL locks the run's row (`SELECT … FOR UPDATE`, after inserting a placeholder row that a rollback removes).

  [The concurrency test](tests/test_postgres_and_concurrency.py) runs 4 gateway workers, each with its own database connection, sending 48 requests at a run with `max_steps=20`. With locking, exactly 20 get through and the token totals match the trace sum. With the locking removed, the same test let 33 (SQLite) and 44 (Postgres) through.
- **Database calls are synchronous** (sqlite3, psycopg) and short. One connection per worker is the simple choice; a connection pool would be the next step for high request rates.
- **Steps.** A failed upstream call still counts as a step, so a retry storm is bounded too. Blocked requests do not count.
- **History trimming** moves system messages to the front. Interleaved system messages, which some frameworks use, lose their position.
- **Loop scope.** Loop detection reads the history the agent sends. An agent that deletes its own history can hide a loop from it; the step and cost limits still apply.

## Tests

```bash
python -m pytest
```

61 tests. All run offline; the 5 Postgres-specific ones need a database (`TOKENGUARD_TEST_DATABASE_URL=postgresql://…`, as CI provides). They cover:

- budget limits, projection and clamping;
- loop detection: repeat, oscillation, error thrash, baselines, circuit breaker and reset, intervene mode;
- tool-output and history trimming, including JSON validity and tool-call pairing;
- routing policies and budget fallback;
- SQLite, PostgreSQL and in-memory repositories; transaction rollback; 4 concurrent workers never exceeding a step limit or losing usage updates;
- the `/v1/runs` endpoints, CLI replay, the dashboard page and the off/on demo endpoint;
- streaming: relay, usage stripping, tool-call reassembly and estimated usage;
- forwarding to an OpenAI-compatible upstream: auth header, parameter passthrough, error passthrough.

## License

MIT
