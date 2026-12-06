"""Trace and run storage.

``TraceRepository`` is the abstraction the gateway talks to. Two implementations
ship: ``SQLiteRepository`` (default, durable) and ``InMemoryRepository`` (tests,
benchmarks). A PostgreSQL or Redis backend only has to implement the same five
methods.

Concurrency note: the gateway serializes the check-and-reserve step of each run
with an in-process lock, so one gateway process is the unit of consistency.
Running several workers against one database needs a backend with atomic
increments (``UPDATE ... RETURNING`` in Postgres, ``INCRBY`` in Redis).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Protocol, runtime_checkable

from app.models import GuardrailAction, RunLimits, RunState, RunStatus, TraceRecord


@runtime_checkable
class TraceRepository(Protocol):
    def get_run(self, run_id: str) -> RunState | None: ...

    def save_run(self, run: RunState) -> None: ...

    def add_trace(self, trace: TraceRecord) -> int: ...

    def list_traces(self, run_id: str) -> list[TraceRecord]: ...

    def list_runs(self, limit: int = 50) -> list[RunState]: ...


class InMemoryRepository:
    """Dict-backed repository. Not durable; useful for tests and benchmarks."""

    def __init__(self) -> None:
        self._runs: dict[str, RunState] = {}
        self._traces: dict[str, list[TraceRecord]] = {}
        self._next_id = 1

    def get_run(self, run_id: str) -> RunState | None:
        run = self._runs.get(run_id)
        return run.model_copy(deep=True) if run else None

    def save_run(self, run: RunState) -> None:
        self._runs[run.run_id] = run.model_copy(deep=True)

    def add_trace(self, trace: TraceRecord) -> int:
        trace = trace.model_copy(update={"id": self._next_id})
        self._next_id += 1
        self._traces.setdefault(trace.run_id, []).append(trace)
        return trace.id  # type: ignore[return-value]

    def list_traces(self, run_id: str) -> list[TraceRecord]:
        return list(self._traces.get(run_id, []))

    def list_runs(self, limit: int = 50) -> list[RunState]:
        return sorted(self._runs.values(), key=lambda r: r.updated_at, reverse=True)[:limit]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT PRIMARY KEY,
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL,
    steps          INTEGER NOT NULL DEFAULT 0,
    tokens_in      INTEGER NOT NULL DEFAULT 0,
    tokens_out     INTEGER NOT NULL DEFAULT 0,
    cost_usd       REAL NOT NULL DEFAULT 0,
    limits         TEXT NOT NULL,
    status         TEXT NOT NULL,
    tripped_reason TEXT,
    loop_baseline  INTEGER NOT NULL DEFAULT 0,
    error_baseline INTEGER NOT NULL DEFAULT 0,
    tool_calls_seen INTEGER NOT NULL DEFAULT 0,
    errors_seen    INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS traces (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL,
    step                INTEGER NOT NULL,
    ts                  REAL NOT NULL,
    status              TEXT NOT NULL,
    stream              INTEGER NOT NULL,
    model_requested     TEXT NOT NULL,
    model_routed        TEXT NOT NULL,
    route_reason        TEXT,
    provider            TEXT,
    tokens_in           INTEGER NOT NULL,
    tokens_out          INTEGER NOT NULL,
    usage_source        TEXT NOT NULL,
    cost_usd            REAL NOT NULL,
    latency_ms          REAL NOT NULL,
    upstream_latency_ms REAL NOT NULL,
    overhead_ms         REAL NOT NULL,
    chars_before        INTEGER NOT NULL,
    chars_after         INTEGER NOT NULL,
    tokens_before       INTEGER NOT NULL,
    tokens_after        INTEGER NOT NULL,
    finish_reason       TEXT,
    actions             TEXT NOT NULL,
    error               TEXT,
    request_messages    TEXT,
    response_message    TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_run ON traces(run_id, id);
"""

_TRACE_COLS = [
    "run_id", "step", "ts", "status", "stream", "model_requested", "model_routed", "route_reason", "provider",
    "tokens_in", "tokens_out", "usage_source", "cost_usd", "latency_ms", "upstream_latency_ms", "overhead_ms",
    "chars_before", "chars_after", "tokens_before", "tokens_after", "finish_reason", "actions", "error",
    "request_messages", "response_message",
]
_JSON_TRACE_COLS = {"actions", "error", "request_messages", "response_message"}


class SQLiteRepository:
    """SQLite-backed repository (WAL mode, one connection guarded by a lock)."""

    def __init__(self, path: str | Path = "tokenguard.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # runs ------------------------------------------------------------------ #

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> RunState:
        return RunState(
            run_id=row["run_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            steps=row["steps"],
            tokens_in=row["tokens_in"],
            tokens_out=row["tokens_out"],
            cost_usd=row["cost_usd"],
            limits=RunLimits.model_validate_json(row["limits"]),
            status=RunStatus(row["status"]),
            tripped_reason=row["tripped_reason"],
            loop_baseline=row["loop_baseline"],
            error_baseline=row["error_baseline"],
            tool_calls_seen=row["tool_calls_seen"],
            errors_seen=row["errors_seen"],
        )

    def get_run(self, run_id: str) -> RunState | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row else None

    def save_run(self, run: RunState) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO runs (run_id, created_at, updated_at, steps, tokens_in, tokens_out, cost_usd,
                                     limits, status, tripped_reason, loop_baseline, error_baseline,
                                     tool_calls_seen, errors_seen)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(run_id) DO UPDATE SET
                     updated_at=excluded.updated_at, steps=excluded.steps, tokens_in=excluded.tokens_in,
                     tokens_out=excluded.tokens_out, cost_usd=excluded.cost_usd, limits=excluded.limits,
                     status=excluded.status, tripped_reason=excluded.tripped_reason,
                     loop_baseline=excluded.loop_baseline, error_baseline=excluded.error_baseline,
                     tool_calls_seen=excluded.tool_calls_seen, errors_seen=excluded.errors_seen""",
                (
                    run.run_id, run.created_at, run.updated_at, run.steps, run.tokens_in, run.tokens_out,
                    run.cost_usd, run.limits.model_dump_json(), run.status.value, run.tripped_reason,
                    run.loop_baseline, run.error_baseline, run.tool_calls_seen, run.errors_seen,
                ),
            )

    def list_runs(self, limit: int = 50) -> list[RunState]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._row_to_run(r) for r in rows]

    # traces ---------------------------------------------------------------- #

    def add_trace(self, trace: TraceRecord) -> int:
        data = trace.model_dump(mode="json")
        values = []
        for col in _TRACE_COLS:
            v = data[col]
            if col in _JSON_TRACE_COLS:
                v = None if v is None else json.dumps(v)
            elif col == "stream":
                v = int(v)
            values.append(v)
        sql = f"INSERT INTO traces ({', '.join(_TRACE_COLS)}) VALUES ({', '.join('?' * len(_TRACE_COLS))})"
        with self._lock:
            cur = self._conn.execute(sql, values)
            return int(cur.lastrowid)

    def list_traces(self, run_id: str) -> list[TraceRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM traces WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            for col in _JSON_TRACE_COLS:
                d[col] = json.loads(d[col]) if d[col] is not None else None
            d["actions"] = [GuardrailAction.model_validate(a) for a in d["actions"] or []]
            d["stream"] = bool(d["stream"])
            out.append(TraceRecord.model_validate(d))
        return out
