# tokenguard benchmark

Generated 2026-12-06 19:36:16 (Python 3.13.2).

| Scenario | OFF: outcome | OFF: steps | OFF: tokens | OFF: cost | ON: outcome | ON: steps | ON: tokens | ON: cost | Tokens saved |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `infinite_tool_loop` | agent_cap | 30 | 12,975 | $0.0351 | stopped:repeated_tool_call | 3 | 285 | $0.0010 | 97.8% |
| `oscillating_loop` | agent_cap | 30 | 60,420 | $0.1531 | stopped:oscillation | 6 | 2,436 | $0.0065 | 96.0% |
| `error_thrash` | agent_cap | 30 | 78,570 | $0.1987 | stopped:error_thrash | 3 | 729 | $0.0020 | 99.1% |
| `huge_log_outputs` | completed | 6 | 238,423 | $0.5966 | completed | 6 | 10,751 | $0.0274 | 95.5% |
| `huge_json_outputs` | completed | 5 | 189,337 | $0.4736 | completed | 5 | 6,217 | $0.0158 | 96.7% |
| `budget_exhaustion` | agent_cap | 40 | 649,845 | $1.6281 | stopped:max_cost_usd | 21 | 174,789 | $0.0986 | 73.1% |
| `normal_multi_step` | completed | 5 | 991 | $0.0029 | completed | 5 | 991 | $0.0029 | 0.0% |

- **Tokens:** 1,230,561 OFF -> 196,198 ON (**84.1% saved**)
- **Cost per task:** $0.4412 OFF -> $0.0220 ON
- **Loops stopped:** 3 of 3 loop scenarios
- **Tasks still completed with guardrails ON:** 3 of 3
- **Gateway overhead per request (excl. upstream):** OFF p50 0.524 ms / p95 1.364 ms; ON p50 1.195 ms / p95 13.043 ms (146 and 53 requests)
