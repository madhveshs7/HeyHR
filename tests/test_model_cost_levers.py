"""Unit tests for the 3 Part-1 cost-saving model levers:
1. Cheaper safety screener: GUARDRAIL_MODEL defaults to groq/llama-3.1-8b-instant ($0.05/$0.08).
2. Cheaper failover model: Gemini failover uses gemini/gemini-2.5-flash-lite ($0.10/$0.40) ahead of 3.1-flash-lite.
3. Answer model preserved: SMALL_MODEL remains groq/openai/gpt-oss-20b ($0.075/$0.30).
"""
from __future__ import annotations

from hrassist import config, llm, meter


def test_default_model_roles_match_part1_cost_levers(monkeypatch):
    monkeypatch.delenv("GUARDRAIL_MODEL", raising=False)
    monkeypatch.delenv("SMALL_MODEL", raising=False)
    monkeypatch.delenv("LARGE_MODEL", raising=False)

    assert config.resolve_model("guardrail") == "groq/llama-3.1-8b-instant"
    assert config.resolve_model("small") == "groq/openai/gpt-oss-20b"
    assert config.resolve_model("large") == "groq/openai/gpt-oss-120b"


def test_price_table_and_failover_chain_use_cheaper_models():
    pt = config.price_table()
    models = pt["models"]
    assert "groq/llama-3.1-8b-instant" in models
    assert "gemini/gemini-2.5-flash-lite" in models
    assert "groq/openai/gpt-oss-20b" in models

    # llama-3.1-8b-instant ($0.05 in / $0.08 out) vs gpt-oss-20b ($0.075 in / $0.30 out)
    assert meter.llm_cost("groq/llama-3.1-8b-instant", 1_000_000, 0, pt=pt) == 4.25
    assert meter.llm_cost("groq/llama-3.1-8b-instant", 0, 1_000_000, pt=pt) == 6.80
    assert meter.llm_cost("groq/llama-3.1-8b-instant", 1_000_000, 1_000_000, pt=pt) < meter.llm_cost(
        "groq/openai/gpt-oss-20b", 1_000_000, 1_000_000, pt=pt
    )

    # gemini-2.5-flash-lite ($0.10 in / $0.40 out) is 2.5x cheaper input / 3.75x cheaper output than 3.1-flash-lite
    assert meter.llm_cost("gemini/gemini-2.5-flash-lite", 1_000_000, 0, pt=pt) == 8.50
    assert meter.llm_cost("gemini/gemini-2.5-flash-lite", 0, 1_000_000, pt=pt) == 34.00
    assert meter.llm_cost("gemini/gemini-2.5-flash-lite", 1_000_000, 1_000_000, pt=pt) < (
        meter.llm_cost("gemini/gemini-3.1-flash-lite", 1_000_000, 1_000_000, pt=pt) / 3.0
    )

    # Failover chains prioritize gemini-2.5-flash-lite over gemini-3.1-flash-lite
    for src in ("groq/llama-3.1-8b-instant", "groq/openai/gpt-oss-20b", "groq/openai/gpt-oss-120b", "groq/qwen/qwen3.8-27b"):
        cands = llm.failover_candidates(src)
        assert "gemini/gemini-2.5-flash-lite" in cands
        assert cands.index("gemini/gemini-2.5-flash-lite") < cands.index("gemini/gemini-3.1-flash-lite")
