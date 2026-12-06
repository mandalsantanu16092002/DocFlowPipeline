import pytest
from pydantic import BaseModel

from docflow.llm.config import ConfigError, Settings
from docflow.llm.gateway import CacheMiss, LLMGateway


class Out(BaseModel):
    value: int


def gw(tmp_path, mode="mock"):
    return LLMGateway(Settings(mode=mode, cache_dir=tmp_path / "c"))


def run(g, text="doc", model="mock:A", pv="v1", live=None, mock=None):
    return g.run(agent="t", model=model, prompt_version=pv, input_text=text, output_type=Out,
                 mock_fn=mock or (lambda ctx: Out(value=ctx.rng.randint(0, 10**6))), live_fn=live)


def test_mock_is_deterministic_and_input_dependent(tmp_path):
    g = gw(tmp_path)
    assert run(g).value == run(g).value
    assert run(g, text="other").value != run(g).value


def test_mock_error_rate_by_model_and_prompt(tmp_path):
    g = gw(tmp_path)
    rates = {}
    run(g, model="mock:A", pv="v1", mock=lambda c: rates.setdefault("A1", c.error_rate) and Out(value=1))
    run(g, model="mock:B", pv="v2", mock=lambda c: rates.setdefault("B2", c.error_rate) and Out(value=1))
    assert rates["A1"] > rates["B2"]


def test_cached_miss_raises_and_never_calls_live(tmp_path):
    g = gw(tmp_path, "cached")
    with pytest.raises(CacheMiss):
        run(g, live=lambda: pytest.fail("must not be called"))


def test_live_writes_through_then_cached_replays(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    live = gw(tmp_path, "live")
    assert run(live, model="anthropic:m", live=lambda: Out(value=7)).value == 7
    replay = gw(tmp_path, "cached")
    out = run(replay, model="anthropic:m", live=lambda: pytest.fail("no call expected"))
    assert out.value == 7 and replay.calls[-1].cache_hit


def test_live_without_key_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        run(gw(tmp_path, "live"), live=lambda: Out(value=1))


def test_bad_mode_and_model_slots():
    with pytest.raises(ConfigError):
        Settings(mode="turbo")
    s = Settings(mode="mock")
    assert s.model_id("A") == "mock:A"
    assert Settings(mode="live", provider="openai").model_id("B") == "openai:gpt-4o"
