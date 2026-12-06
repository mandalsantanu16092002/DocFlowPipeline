"""Environment-driven settings. One place decides mock / cached / live and which provider."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

VALID_MODES = ("mock", "cached", "live")
VALID_PROVIDERS = ("openai", "anthropic")

_DEFAULT_MODELS = {
    "openai": ("openai:gpt-4o-mini", "openai:gpt-4o"),
    "anthropic": ("anthropic:claude-haiku-5-5", "anthropic:claude-sonnet-5-5"),
}
# Mock "models" simulate a weaker (A) and stronger (B) LLM; error rate drops with prompt v2.
DEFAULT_MOCK_ERROR_RATES = {
    ("mock:A", "v1"): 0.20, ("mock:A", "v2"): 0.12,
    ("mock:B", "v1"): 0.10, ("mock:B", "v2"): 0.05,
}


class ConfigError(RuntimeError):
    pass


@dataclass
class Settings:
    mode: str = "mock"
    provider: str = "anthropic"
    model_a: str = ""
    model_b: str = ""
    cache_dir: Path = Path("data/llm_cache")
    mock_error_rates: dict = field(default_factory=lambda: dict(DEFAULT_MOCK_ERROR_RATES))

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ConfigError(f"LLM_MODE must be one of {VALID_MODES}, got {self.mode!r}")
        if self.provider not in VALID_PROVIDERS:
            raise ConfigError(f"LLM_PROVIDER must be one of {VALID_PROVIDERS}, got {self.provider!r}")
        da, db = _DEFAULT_MODELS[self.provider]
        self.model_a = self.model_a or da
        self.model_b = self.model_b or db
        self.cache_dir = Path(self.cache_dir)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            mode=os.getenv("LLM_MODE", "mock").lower(),
            provider=os.getenv("LLM_PROVIDER", "anthropic").lower(),
            model_a=os.getenv("LLM_MODEL_A", ""),
            model_b=os.getenv("LLM_MODEL_B", ""),
            cache_dir=Path(os.getenv("LLM_CACHE_DIR", "data/llm_cache")),
        )

    def model_id(self, slot: str) -> str:
        """slot 'A' or 'B' -> concrete model id for the current mode."""
        if slot not in ("A", "B"):
            raise ValueError("slot must be 'A' or 'B'")
        if self.mode == "mock":
            return f"mock:{slot}"
        return self.model_a if slot == "A" else self.model_b

    def require_live_key(self) -> None:
        var = "OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY"
        if not os.getenv(var):
            raise ConfigError(f"{var} is not set; needed for live calls with provider={self.provider}")
