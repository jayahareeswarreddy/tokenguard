from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_pricing
from app.main import create_app
from app.providers import MockProvider
from app.storage import InMemoryRepository


@pytest.fixture
def pricing():
    return load_pricing(Settings().pricing_path)


@pytest.fixture
def make_client(tmp_path):
    """Build a TestClient around a fresh gateway.

    ``make_client(responder=fn, repo=..., **settings)`` - settings are ``Settings`` fields.
    Returns ``(client, provider, repo)``.
    """
    clients: list[TestClient] = []

    def factory(responder: Callable | None = None, repo=None, report_usage: bool = True, **overrides: Any):
        settings = Settings(log_json=False, log_level="WARNING", db_path=str(tmp_path / "t.db"), **overrides)
        provider = MockProvider(responder=responder, report_usage=report_usage)
        repo = repo or InMemoryRepository()
        client = TestClient(create_app(settings, repo=repo, providers={"mock": provider}))
        clients.append(client)
        return client, provider, repo

    yield factory
    for c in clients:
        c.close()
