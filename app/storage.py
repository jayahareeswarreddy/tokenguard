"""Trace and run storage.

``TraceRepository`` is the abstraction the gateway talks to. Three implementations
ship:

* ``SQLiteRepository`` - default, durable, zero setup;
* ``PostgresRepository`` - for several gateway workers sharing one database;
* ``InMemoryRepository`` - tests and benchmarks.

Consistency: every read-modify-write of a run (the budget check that reserves a
step, the usage accounting after a response) runs inside
``run_transaction(run_id)``. SQLite takes the database write lock
(``BEGIN IMMEDIATE``), Postgres locks the run's row (``SELECT ... FOR UPDATE``)
and the in-memory store takes a thread lock. Two workers can therefore never both
take a run's last step.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.models import GuardrailAction, RunLimits, RunState, RunStatus, TraceRecord


@runtime_checkable
class TraceRepository(Protocol):
    def run_transaction(self, run_id: str) -> AbstractContextManager[RunState]:
        """Lock the run, yield its state (a fresh ``RunState`` if new); commit on exit."""
        ...

    def get_run(self, run_id: str) -> RunState | None: ...

    def save_run(self, run: RunState) -> None: ...

    def add_trace(self, trace: TraceRecord) -> int: ...

    def list_traces(self, run_id: str) -> list[TraceRecord]: ...

    def list_runs(self, limit: int = 50) -> list[RunState]: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------- #
# shared row mapping
# --------------------------------------------------------------------------- #

RUN_COLS = [
    "run_id", "created_at", "updated_at", "steps", "tokens_in", "tokens_out", "cost_usd", "limits", "status",
    "tripped_reason", "loop_baseline", "error_baseline", "tool_calls_seen", "errors_seen",
]
TRACE_COLS = [
    "run_id", "step", "ts", "status", "stream", "model_requested", "model_routed", "route_reason", "provider",
    "tokens_in", "tokens_out", "usage_source", "cost_usd", "latency_ms", "upstream_latency_ms", "overhead_ms",
    "chars_before", "chars_after", "tokens_before", "tokens_after", "finish_reason", "actions", "error",
    "request_messages", "response_message",
]
JSON_TRACE_COLS = {"actions", "error", "request_messages", "response_message"}


def _run_values(run: RunState) -> list[Any]:
    d = run.model_dump(mode="json")
    d["limits"] = json.dumps(d["limits"])
    return [d[c] for c in RUN_COLS]


def _run_from_row(d: dict[str, Any]) -> RunState:
    d = dict(d)
    limits = d["limits"]
    d["limits"] = RunLimits.model_validate_json(limits) if isinstance(limits, str) else RunLimits.model_validate(limits)
    d["status"] = RunStatus(d["status"])
    return RunState.model_validate(d)


def _trace_values(trace: TraceRecord) -> list[Any]:
    d = trace.model_dump(mode="json")
    out = []
    for col in TRACE_COLS:
        v = d[col]
        if col in JSON_TRACE_COLS:
            v = None if v is None else json.dumps(v)
        elif col == "stream":
            v = int(v)
        out.append(v)
    return out


def _trace_from_row(d: dict[str, Any]) -> TraceRecord:
    d = dict(d)
    for col in JSON_TRACE_COLS:
        if isinstance(d[col], str):
            d[col] = json.loads(d[col])
    d["actions"] = [GuardrailAction.model_validate(a) for a in d["actions"] or []]
    d["stream"] = bool(d["stream"])
    return TraceRecord.model_validate(d)


# --------------------------------------------------------------------------- #
# in-memory
# --------------------------------------------------------------------------- #


class InMemoryRepository:
    """Dict-backed repository. Not durable; useful for tests and benchmarks."""

    def __init__(self) -> None:
        self._runs: dict[str, RunState] = {}
        self._traces: dict[str, list[TraceRecord]] = {}
        self._next_id = 1
        self._lock = threading.RLock()

    @contextmanager
    def run_transaction(self, run_id: str) -> Iterator[RunState]:
        with self._lock:
            yield self.get_run(run_id) or RunState(run_id=run_id)

    def get_run(self, run_id: str) -> RunState | None:
        with self._lock:
            run = self._runs.get(run_id)
            return run.model_copy(deep=True) if run else None

    def save_run(self, run: RunState) -> None:
        with self._lock:
            self._runs[run.run_id] = run.model_copy(deep=True)

    def add_trace(self, trace: TraceRecord) -> int:
        with self._lock:
            trace = trace.model_copy(update={"id": self._next_id})
            self._next_id += 1
            self._traces.setdefault(trace.run_id, []).append(trace)
            return trace.id  # type: ignore[return-value]

    def list_traces(self, run_id: str) -> list[TraceRecord]:
        with self._lock:
            return list(self._traces.get(run_id, []))

    def list_runs(self, limit: int = 50) -> list[RunState]:
        with self._lock:
            return sorted(self._runs.values(), key=lambda r: r.updated_at, reverse=True)[:limit]

    def close(self) -> None:
        return None


# --------------------------------------------------------------------------- #
# SQLite
# --------------------------------------------------------------------------- #

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    steps           INTEGER NOT NULL DEFAULT 0,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    cost_usd        REAL NOT NULL DEFAULT 0,
    limits          TEXT NOT NULL,
    status          TEXT NOT NULL,
    tripped_reason  TEXT,
    loop_baseline   INTEGER NOT NULL DEFAULT 0,
    error_baseline  INTEGER NOT NULL DEFAULT 0,
    tool_calls_seen INTEGER NOT NULL DEFAULT 0,
    errors_seen     INTEGER NOT NULL DEFAULT 0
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

_UPSERT_SET = ", ".join(f"{c}=excluded.{c}" for c in RUN_COLS if c not in ("run_id", "created_at"))


class SQLiteRepository:
    """SQLite-backed repository (WAL mode). Safe for several processes on one file."""

    def __init__(self, path: str | Path = "tokenguard.db", busy_timeout_s: float = 10.0) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=busy_timeout_s)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()  # re-entrant: calls inside run_transaction reuse the connection
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SQLITE_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def run_transaction(self, run_id: str) -> Iterator[RunState]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")  # database write lock, held across processes
            try:
                yield self.get_run(run_id) or RunState(run_id=run_id)
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def get_run(self, run_id: str) -> RunState | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _run_from_row(dict(row)) if row else None

    def save_run(self, run: RunState) -> None:
        sql = (f"INSERT INTO runs ({', '.join(RUN_COLS)}) VALUES ({', '.join('?' * len(RUN_COLS))}) "
               f"ON CONFLICT(run_id) DO UPDATE SET {_UPSERT_SET}")
        with self._lock:
            self._conn.execute(sql, _run_values(run))

    def list_runs(self, limit: int = 50) -> list[RunState]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [_run_from_row(dict(r)) for r in rows]

    def add_trace(self, trace: TraceRecord) -> int:
        sql = f"INSERT INTO traces ({', '.join(TRACE_COLS)}) VALUES ({', '.join('?' * len(TRACE_COLS))})"
        with self._lock:
            return int(self._conn.execute(sql, _trace_values(trace)).lastrowid)

    def list_traces(self, run_id: str) -> list[TraceRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM traces WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
        return [_trace_from_row(dict(r)) for r in rows]


# --------------------------------------------------------------------------- #
# PostgreSQL
# --------------------------------------------------------------------------- #

_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    steps           INTEGER NOT NULL DEFAULT 0,
    tokens_in       BIGINT NOT NULL DEFAULT 0,
    tokens_out      BIGINT NOT NULL DEFAULT 0,
    cost_usd        DOUBLE PRECISION NOT NULL DEFAULT 0,
    limits          JSONB NOT NULL DEFAULT '{}'::jsonb,
    status          TEXT NOT NULL DEFAULT 'active',
    tripped_reason  TEXT,
    loop_baseline   INTEGER NOT NULL DEFAULT 0,
    error_baseline  INTEGER NOT NULL DEFAULT 0,
    tool_calls_seen INTEGER NOT NULL DEFAULT 0,
    errors_seen     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_runs_updated ON runs(updated_at DESC);
CREATE TABLE IF NOT EXISTS traces (
    id                  BIGSERIAL PRIMARY KEY,
    run_id              TEXT NOT NULL,
    step                INTEGER NOT NULL,
    ts                  DOUBLE PRECISION NOT NULL,
    status              TEXT NOT NULL,
    stream              INTEGER NOT NULL,
    model_requested     TEXT NOT NULL,
    model_routed        TEXT NOT NULL,
    route_reason        TEXT,
    provider            TEXT,
    tokens_in           INTEGER NOT NULL,
    tokens_out          INTEGER NOT NULL,
    usage_source        TEXT NOT NULL,
    cost_usd            DOUBLE PRECISION NOT NULL,
    latency_ms          DOUBLE PRECISION NOT NULL,
    upstream_latency_ms DOUBLE PRECISION NOT NULL,
    overhead_ms         DOUBLE PRECISION NOT NULL,
    chars_before        INTEGER NOT NULL,
    chars_after         INTEGER NOT NULL,
    tokens_before       INTEGER NOT NULL,
    tokens_after        INTEGER NOT NULL,
    finish_reason       TEXT,
    actions             JSONB NOT NULL,
    error               JSONB,
    request_messages    JSONB,
    response_message    JSONB
);
CREATE INDEX IF NOT EXISTS idx_traces_run ON traces(run_id, id);
"""


def _pg_placeholders(cols: list[str], jsonb: set[str]) -> str:
    return ", ".join("%s::jsonb" if c in jsonb else "%s" for c in cols)


class PostgresRepository:
    """PostgreSQL repository (psycopg 3). Several gateway workers can share one database.

    One connection per repository, guarded by a re-entrant lock; calls are short
    and synchronous like the SQLite backend.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("PostgresRepository needs psycopg: pip install 'psycopg[binary]'") from exc
        self._conn = psycopg.connect(dsn, autocommit=True, row_factory=dict_row)
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("SELECT pg_advisory_lock(727172)")  # serialize concurrent schema creation
            try:
                self._conn.execute(_PG_SCHEMA)
            finally:
                self._conn.execute("SELECT pg_advisory_unlock(727172)")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def run_transaction(self, run_id: str) -> Iterator[RunState]:
        with self._lock, self._conn.transaction():
            now = time.time()
            # make sure a row exists, then lock it; a rollback removes the placeholder again
            self._conn.execute(
                "INSERT INTO runs (run_id, created_at, updated_at) VALUES (%s, %s, %s) ON CONFLICT (run_id) DO NOTHING",
                (run_id, now, now),
            )
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = %s FOR UPDATE", (run_id,)).fetchone()
            yield _run_from_row(row)

    def get_run(self, run_id: str) -> RunState | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = %s", (run_id,)).fetchone()
        return _run_from_row(row) if row else None

    def save_run(self, run: RunState) -> None:
        sql = (f"INSERT INTO runs ({', '.join(RUN_COLS)}) VALUES ({_pg_placeholders(RUN_COLS, {'limits'})}) "
               f"ON CONFLICT (run_id) DO UPDATE SET {_UPSERT_SET}")
        with self._lock:
            self._conn.execute(sql, _run_values(run))

    def list_runs(self, limit: int = 50) -> list[RunState]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY updated_at DESC LIMIT %s", (limit,)).fetchall()
        return [_run_from_row(r) for r in rows]

    def add_trace(self, trace: TraceRecord) -> int:
        sql = (f"INSERT INTO traces ({', '.join(TRACE_COLS)}) VALUES ({_pg_placeholders(TRACE_COLS, JSON_TRACE_COLS)}) "
               "RETURNING id")
        with self._lock:
            return int(self._conn.execute(sql, _trace_values(trace)).fetchone()["id"])

    def list_traces(self, run_id: str) -> list[TraceRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM traces WHERE run_id = %s ORDER BY id", (run_id,)).fetchall()
        return [_trace_from_row(r) for r in rows]


def make_repository(db_path: str, database_url: str | None = None) -> TraceRepository:
    """``database_url`` starting with ``postgres`` selects Postgres; otherwise SQLite at ``db_path``."""
    if database_url and database_url.startswith(("postgres://", "postgresql://")):
        return PostgresRepository(database_url)
    return SQLiteRepository(db_path)
