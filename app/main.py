"""FastAPI application: OpenAI-compatible endpoints plus run inspection."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse

from app import __version__, demo
from app.config import Settings, load_pricing
from app.log import configure_logging, get_logger
from app.models import ChatCompletionRequest, PricingConfig, RunReport, RunState
from app.providers import MockProvider, OpenAICompatibleProvider, Provider, UpstreamError
from app.proxy import Blocked, Gateway, GatewayError, intervention_body, intervention_stream
from app.storage import TraceRepository, make_repository

log = get_logger("api")
UI_FILE = Path(__file__).parent / "static" / "index.html"


def default_providers(settings: Settings) -> dict[str, Provider]:
    """``mock`` is always available; ``openai`` points at ``TOKENGUARD_UPSTREAM_BASE_URL``."""
    return {
        "mock": MockProvider(),
        "openai": OpenAICompatibleProvider(settings.upstream_base_url, settings.upstream_api_key, settings.upstream_timeout_s),
    }


def create_app(
    settings: Settings | None = None,
    repo: TraceRepository | None = None,
    providers: dict[str, Provider] | None = None,
    pricing: PricingConfig | None = None,
) -> FastAPI:
    """Build the app. Every dependency can be injected (tests and benchmarks do)."""
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level, settings.log_json)
    pricing = pricing or load_pricing(settings.pricing_path)
    repo = repo or make_repository(settings.db_path, settings.database_url)
    providers = providers if providers is not None else default_providers(settings)
    gateway = Gateway(settings, pricing, repo, providers)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        log.info("tokenguard started", extra={"event": "startup", "guardrails": settings.guardrails_enabled,
                                              "force_provider": settings.force_provider,
                                              "storage": type(repo).__name__})
        yield
        for p in providers.values():
            await p.aclose()

    app = FastAPI(title="tokenguard", version=__version__, lifespan=lifespan,
                  description="OpenAI-compatible cost, token and loop guardrail gateway.")
    app.state.gateway = gateway

    def _headers(run_id: str, step: int | None = None, model: str | None = None) -> dict[str, str]:
        h = {"X-TokenGuard-Run-Id": run_id}
        if step is not None:
            h["X-TokenGuard-Step"] = str(step)
        if model:
            h["X-TokenGuard-Model"] = model
        return h

    def _blocked_response(b: Blocked):
        # OpenAI SDKs auto-retry 409/429; a guardrail block is final, so tell them not to.
        headers = _headers(b.run_id) | {"X-TokenGuard-Blocked": b.violation.code, "x-should-retry": "false"}
        if b.mode == "intervene":
            if b.stream:
                async def gen():
                    for part in intervention_stream(b):
                        yield part
                return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)
            return JSONResponse(intervention_body(b), headers=headers)
        return JSONResponse(b.violation.error_body(), status_code=b.violation.http_status(), headers=headers)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        # header form of run_id, for clients that cannot change the body
        header_run = request.headers.get("x-tokenguard-run-id")
        if header_run and not req.guardrail_options().run_id:
            req.run_id = header_run
        try:
            prep = gateway.prepare(req)
        except GatewayError as exc:
            return JSONResponse(exc.body(), status_code=exc.status)
        if isinstance(prep, Blocked):
            return _blocked_response(prep)

        headers = _headers(prep.run_id, prep.step, prep.model_routed)
        if req.stream:
            return StreamingResponse(gateway.stream(prep), media_type="text/event-stream", headers=headers)
        try:
            body = await gateway.complete(prep)
        except UpstreamError as exc:
            status = exc.status if 400 <= exc.status < 600 else 502
            return JSONResponse({"error": {"type": "upstream_error", "status": exc.status, "upstream": exc.body}},
                                status_code=status, headers=headers)
        return JSONResponse(body, headers=headers)

    @app.get("/v1/runs", response_model=list[RunState])
    async def list_runs(limit: int = 50) -> Any:
        return repo.list_runs(limit)

    @app.get("/v1/runs/{run_id}", response_model=RunReport)
    async def get_run(run_id: str) -> Any:
        run = repo.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"run '{run_id}' not found")
        return RunReport(run=run, traces=repo.list_traces(run_id))

    @app.post("/v1/runs/{run_id}/reset", response_model=RunState)
    async def reset_run(run_id: str) -> Any:
        run = gateway.reset_run(run_id)
        if run is None:
            raise HTTPException(404, f"run '{run_id}' not found")
        return run

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": p.provider, "tier": p.tier,
             "input_per_1m": p.input_per_1m, "output_per_1m": p.output_per_1m}
            for name, p in pricing.models.items()]}

    @app.get("/v1/demo/scenarios")
    async def demo_scenarios() -> list[dict[str, str]]:
        return [{"name": s.name, "description": s.description} for s in demo.scenarios().values()]

    @app.post("/v1/demo/{name}")
    async def run_demo(name: str) -> dict[str, Any]:
        """Run a scripted agent scenario twice (guardrails off, then on) and return both run ids."""
        if name not in demo.scenarios():
            raise HTTPException(404, f"unknown scenario '{name}'")
        return await demo.run_demo(name, settings, pricing, repo)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/ui")

    @app.get("/ui", include_in_schema=False)
    async def ui() -> FileResponse:
        return FileResponse(UI_FILE, media_type="text/html")

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "guardrails_enabled": settings.guardrails_enabled}

    return app
