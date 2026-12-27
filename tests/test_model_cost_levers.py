"""Unit tests for live model routing defaults, failover chains, and optional cost-lever pricing entries."""
from __future__ import annotations

from hrassist import config, llm, meter


def test_default_model_roles_match_verified_live_models(monkeypatch):
    monkeypatch.delenv("GUARDRAIL_MODEL", raising=False)
    monkeypatch.delenv("SMALL_MODEL", raising=False)
    monkeypatch.delenv("LARGE_MODEL", raising=False)

    assert config.resolve_model("guardrail") == "groq/openai/gpt-oss-20b"
    assert config.resolve_model("small") == "groq/openai/gpt-oss-20b"
    assert config.resolve_model("large") == "groq/openai/gpt-oss-120b"


def test_price_table_and_failover_chain_integrity():
    pt = config.price_table()
    models = pt["models"]
    assert "groq/llama-3.1-8b-instant" in models
    assert "gemini/gemini-2.5-flash-lite" in models
    assert "groq/openai/gpt-oss-20b" in models
    assert "gemini/gemini-3.1-flash-lite" in models

    # Optional pricing table entries remain accurate if enabled via env override
    assert meter.llm_cost("groq/llama-3.1-8b-instant", 1_000_000, 0, pt=pt) == 4.25
    assert meter.llm_cost("groq/llama-3.1-8b-instant", 0, 1_000_000, pt=pt) == 6.80
    assert meter.llm_cost("gemini/gemini-2.5-flash-lite", 1_000_000, 0, pt=pt) == 8.50
    assert meter.llm_cost("gemini/gemini-2.5-flash-lite", 0, 1_000_000, pt=pt) == 34.00

    # Live failover chains include verified working models
    for src in (
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-safeguard-20b",
        "groq/openai/gpt-oss-120b",
        "groq/qwen/qwen3.8-27b",
    ):
        cands = llm.failover_candidates(src)
        assert "gemini/gemini-3.1-flash-lite" in cands
