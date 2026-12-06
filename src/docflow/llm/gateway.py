"""The single thin LLM wrapper every agent goes through.

mock   : deterministic simulated LLM (no network, no cost). Error rate depends on the
         (model, prompt_version), so model A-vs-B and prompt v1-vs-v2 comparisons run for free.
cached : replay recorded outputs; a miss is an error (never silently spends money).
live   : call the real provider (OpenAI or Anthropic via env) and write through to the cache.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

from pydantic import BaseModel

from docflow.llm.cache import DiskCache, make_key
from docflow.llm.config import ConfigError, Settings

T = TypeVar("T", bound=BaseModel)


class CacheMiss(RuntimeError):
    pass


@dataclass
class MockContext:
    """Handed to an agent's mock function so it can simulate realistic, reproducible mistakes."""
    rng: random.Random
    error_rate: float
    model: str
    prompt_version: str


@dataclass
class CallRecord:
    agent: str
    model: str
    prompt_version: str
    mode: str
    cache_hit: bool
    latency_s: float


class LLMGateway:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.cache = DiskCache(self.settings.cache_dir)
        self.calls: list[CallRecord] = []

    def run(
        self,
        *,
        agent: str,
        model: str,
        prompt_version: str,
        input_text: str,
        output_type: type[T],
        mock_fn: Callable[[MockContext], T],
        live_fn: Callable[[], T] | None = None,
    ) -> T:
        mode = self.settings.mode
        t0 = time.perf_counter()
        hit = False
        key = make_key(agent=agent, model=model, pv=prompt_version, inp=input_text,
                       schema=output_type.__name__)

        if mode == "mock":
            out = mock_fn(self._mock_ctx(agent, model, prompt_version, input_text))
        else:
            cached = self.cache.get(key)
            if cached is not None:
                out, hit = output_type.model_validate(cached), True
            elif mode == "cached":
                raise CacheMiss(
                    f"No cached output for agent={agent} model={model} pv={prompt_version}. "
                    "Record it once with LLM_MODE=live, or use LLM_MODE=mock."
                )
            else:  # live
                if live_fn is None:
                    raise ConfigError(f"agent {agent!r} supplied no live_fn")
                self.settings.require_live_key()
                out = live_fn()
                self.cache.put(key, out.model_dump(mode="json"))

        out = output_type.model_validate(out.model_dump())  # always re-validate at the boundary
        self.calls.append(CallRecord(agent, model, prompt_version, mode, hit, time.perf_counter() - t0))
        return out

    def _mock_ctx(self, agent: str, model: str, pv: str, text: str) -> MockContext:
        seed = int(hashlib.sha256(f"{agent}|{model}|{pv}|{text}".encode()).hexdigest()[:16], 16)
        rate = self.settings.mock_error_rates.get((model, pv), 0.15)
        return MockContext(rng=random.Random(seed), error_rate=rate, model=model, prompt_version=pv)
