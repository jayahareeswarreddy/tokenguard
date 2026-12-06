"""Runtime settings (environment variables) and the model pricing catalogue."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from app.models import PricingConfig, RoutePolicy, ViolationMode

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRICING_PATH = ROOT / "config" / "models.json"


class Settings(BaseModel):
    """Gateway settings. Every field can be set with ``TOKENGUARD_<FIELD>`` (upper case)."""

    # storage / config
    db_path: str = "tokenguard.db"
    database_url: str | None = Field(
        default=None, description="postgresql://user:pass@host/db to use Postgres instead of SQLite at db_path."
    )
    pricing_path: str = str(DEFAULT_PRICING_PATH)
    store_payloads: bool = True

    # upstream
    upstream_base_url: str = "https://api.openai.com/v1"
    upstream_api_key: str | None = None
    upstream_timeout_s: float = 60.0
    force_provider: str | None = Field(
        default=None, description="Serve every model with this provider (e.g. 'mock' for offline runs)."
    )

    # guardrails
    guardrails_enabled: bool = True
    on_violation: ViolationMode = "error"
    default_max_steps: int | None = 50
    default_max_tokens: int | None = 500_000
    default_max_cost_usd: float | None = 5.0
    fallback_threshold: float = Field(default=0.75, gt=0, le=1)
    default_route_policy: RoutePolicy = RoutePolicy.passthrough

    # loop detector
    loop_window: int = Field(default=8, ge=2)
    loop_max_repeats: int = Field(default=3, ge=2)
    loop_min_cycles: int = Field(default=3, ge=2)
    loop_max_error_repeats: int = Field(default=3, ge=2)

    # trimmer
    tool_output_max_chars: int = Field(default=4_000, ge=200)
    trim_head_lines: int = 20
    trim_tail_lines: int = 20
    trim_max_error_lines: int = 20
    history_max_tokens: int = Field(default=16_000, ge=500)
    history_keep_last: int = Field(default=8, ge=1)

    # logging
    log_level: str = "INFO"
    log_json: bool = True

    @classmethod
    def from_env(cls, **overrides: Any) -> Settings:
        """Build settings from ``TOKENGUARD_*`` environment variables, then ``overrides``."""
        values: dict[str, Any] = {}
        for name in cls.model_fields:
            raw = os.environ.get(f"TOKENGUARD_{name.upper()}")
            if raw is None:
                continue
            values[name] = None if raw.strip().lower() in {"", "none", "null"} else raw
        values.update(overrides)
        return cls.model_validate(values)


def load_pricing(path: str | Path) -> PricingConfig:
    """Load the model catalogue from JSON or YAML and validate it."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix in {".yaml", ".yml"} else json.loads(text)
    cfg = PricingConfig.model_validate(data)
    for name in (cfg.default_model, cfg.fallback_model):
        if name not in cfg.models:
            raise ValueError(f"{p}: '{name}' is not defined under 'models'")
    return cfg
