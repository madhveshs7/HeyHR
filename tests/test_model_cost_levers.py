"""Unit tests for live model routing defaults, Gemini 3 / Gemma 4 compatibility,
failover chains, and gap fixes (unlisted Indian Other cities, Hinglish encashment)."""
from __future__ import annotations

from unittest.mock import patch

from hrassist import cloud_app, config, intent, llm, meter, state


def test_default_model_roles_match_verified_live_models(monkeypatch):
    monkeypatch.delenv("GUARDRAIL_MODEL", raising=False)
    monkeypatch.delenv("SMALL_MODEL", raising=False)
    monkeypatch.delenv("LARGE_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.delenv("GUARDRAIL_TIMEOUT_SECONDS", raising=False)

    assert config.resolve_model("guardrail") == "gemini/gemma-4-26b-a4b-it"
    assert config.resolve_model("small") == "groq/openai/gpt-oss-20b"
    assert config.resolve_model("large") == "gemini/gemini-3-flash-preview"
    assert config.resolve_model("judge") == "gemini/gemini-3.1-flash-lite"
    assert config.guardrail_timeout_seconds() == 15.0


def test_price_table_and_failover_chain_integrity():
    pt = config.price_table()
    models = pt["models"]
    for m in (
        "gemini/gemma-4-26b-a4b-it",
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3-flash-preview",
        "gemini/gemini-3.1-flash-lite",
        "groq/openai/gpt-oss-120b",
    ):
        assert m in models

    assert meter.llm_cost("gemini/gemma-4-26b-a4b-it", 1_000_000, 0, pt=pt) == 5.95
    assert meter.llm_cost("gemini/gemma-4-26b-a4b-it", 0, 1_000_000, pt=pt) == 28.90
    assert meter.llm_cost("groq/openai/gpt-oss-20b", 1_000_000, 1_000_000, pt=pt) < meter.llm_cost(
        "gemini/gemini-3-flash-preview", 1_000_000, 1_000_000, pt=pt
    )

    for src in (
        "gemini/gemma-4-26b-a4b-it",
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3-flash-preview",
        "groq/openai/gpt-oss-120b",
    ):
        cands = llm.failover_candidates(src)
        assert "gemini/gemini-3.1-flash-lite" in cands


def test_gemini_http_strips_thought_parts_and_sets_minimal_thinking(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    captured_bodies: list[dict] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Internal reasoning chain...", "thought": True},
                                {"text": '{"verdict":"SAFE"}'},
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 6,
                    "thoughtsTokenCount": 14,
                },
            }

    def _fake_post(url, *, params=None, headers=None, json=None, timeout=None):
        captured_bodies.append(json)
        return _FakeResp()

    with patch("hrassist.llm.httpx.post", side_effect=_fake_post):
        txt, in_tok, out_tok = llm._complete_gemini_http(
            "gemini/gemma-4-26b-a4b-it",
            "Return JSON",
            "What is the hotel cap?",
            max_tokens=200,
            temperature=0.0,
            reasoning_effort="low",
        )
    assert txt == '{"verdict":"SAFE"}'
    assert in_tok == 50
    assert out_tok == 20  # 6 candidates + 14 thought tokens transparently metered
    assert captured_bodies[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}


def test_gap_fixes_indian_other_city_correction_and_leave_encashment():
    # Gap 1: "my mistake, it's Nashik" updates Chennai (metro) -> Nashik (other, Rs 3,000 for L3)
    s0 = state.SessionState(session_id="t-gap1", grade="L3")
    s1, _ = state.extract_slots_regex("Hotel ceiling for one night in Chennai?", s0)
    assert s1.city_name == "Chennai" and s1.city_tier == "metro"
    s2, _ = state.extract_slots_regex("my mistake, it's Nashik", s1)
    assert s2.city_name == "Nashik" and s2.city_tier == "other"

    # International city correction still clears stale domestic tier instead of guessing "other"
    s3, _ = state.extract_slots_regex("my mistake, it's London", s1)
    assert s3.city_name == "London" and s3.city_tier is None

    # Gap 2: Hinglish earned-leave encashment computes 38 - 30 = 8 days AND cites L2.1 + L3.2
    rt = cloud_app.CloudRuntime()
    vf = intent.compute_verified_figures(
        "leave",
        state.SessionState(session_id="t-gap2"),
        "Saal ke end mein 38 earned leave bachi hai, kitni encash hogi?",
        reimb_rules=rt.reimb_rules,
        leave_rules=rt.leave_rules,
        chunks=rt.chunks_by_domain["leave"],
    )
    block = vf.format_for_prompt()
    assert "eligible = 8 days" in block
    assert "Clause L3.2" in block
    assert "Clauses L2.1, L2.2" in block
