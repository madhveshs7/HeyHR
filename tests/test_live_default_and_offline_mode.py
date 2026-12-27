"""Step 1 tests: opt-norules-small as live default, fast off-topic gate off,
rules running ONLY during LLM outages labelled 'offline mode', and rate-limit retry/failover messaging.
"""
from __future__ import annotations

from unittest.mock import patch

from hrassist import cloud_app, guardrails, llm


def _safe_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
    l1 = guardrails.check_input(message or "")
    if not l1.allowed or l1.blocked:
        return l1
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=l1.sanitized_text,
        pii_entities=l1.pii_entities,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        model="mock-screen",
        source="mock",
    )


def test_default_config_is_opt_norules_small_with_fast_oos_gate_off(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    assert cloud_app.DEFAULT_LIVE_CONFIG_ID == "opt-norules-small"
    assert cloud_app.ChatIn(session_id="s1", message="hi").config_id == "opt-norules-small"

    calls: list[str] = []

    def _mock_complete(model, system, user, **kw):
        calls.append(user)
        if "weather" in user.lower():
            return ("The policy does not cover weather forecasts. Please contact HR.", 120, 14)
        return ("Rs 5,500 per night for L3 in Mumbai (Clause 3.1).", 150, 16)

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=_mock_complete),
    ):
        # Routine policy query skips Tier 0 rules and uses small LLM under default config
        r_pol = rt.chat("s-def-pol", "Hotel limit for L3 in Mumbai?", write_cache=False)
        assert r_pol["config_id"] == "opt-norules-small"
        assert r_pol["tier"] == 2
        assert not r_pol.get("offline_mode")
        assert len(calls) == 1

        # Off-topic query skips fast OOS gate and goes to small LLM cleanly
        r_oos = rt.chat("s-def-oos", "What is the weather forecast for Tokyo tomorrow?", write_cache=False)
        assert r_oos["tier"] == 2
        assert r_oos["model"] != "router:oos_refusal"
        assert "weather" in r_oos["answer"].lower()
        assert len(calls) == 2


def test_rules_run_only_during_llm_outage_labelled_offline_mode(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    # Simulate rate-limit exhaustion after retries & failover
    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=RuntimeError("RATE_LIMIT_429 raw provider header secret")),
    ):
        # 1. Clear policy limit question falls back to local policy rules, clearly labelled "offline mode"
        r_rule = rt.chat("s-out-rl", "L2, 2 nights in Pune hotel", write_cache=False)
        assert r_rule["offline_mode"] is True
        assert r_rule["mode_label"] == "offline mode"
        assert r_rule["rate_limited"] is True
        assert r_rule["model"].startswith("offline_mode:rules:")
        assert "5,000" in r_rule["answer"] and "offline mode" in r_rule["answer"].lower()
        assert "rate-limited" in r_rule["answer"].lower()
        assert "raw provider header" not in r_rule["answer"].lower()

        # 2. Uncovered / off-topic question during rate limit gives a clear offline rate-limit message (no raw error)
        r_oos = rt.chat("s-out-oos", "What is the weather forecast for Tokyo tomorrow?", write_cache=False)
        assert r_oos["offline_mode"] is True
        assert r_oos["rate_limited"] is True
        assert r_oos["model"] == "offline_mode:rate_limited"
        assert "offline mode" in r_oos["answer"].lower()
        assert "rate-limited" in r_oos["answer"].lower()
        assert "raw provider header" not in r_oos["answer"].lower()


def test_rate_limit_failover_succeeds_and_reports_backup_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-gemini-key")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    attempted: list[str] = []

    def _fake_complete_once(model, system, user, **kw):
        attempted.append(model)
        if model == "groq/openai/gpt-oss-20b":
            raise RuntimeError("429 rate_limit_exceeded requests per day (RPD)")
        return ("Rs 2,500 per night for L2 in Pune (Clause 3.1).", 140, 15)

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm._complete_once", side_effect=_fake_complete_once),
    ):
        r = rt.chat("s-failover", "Pune hotel limit for L2?", write_cache=False)
        assert r["tier"] == 2
        assert not r.get("offline_mode")
        assert r["failover_used"] is True
        assert "backup model" in (r.get("failover_notice") or "").lower()
        assert r["model"] != "groq/openai/gpt-oss-20b"
        assert len(attempted) >= 2 and attempted[0] == "groq/openai/gpt-oss-20b"
        assert "2,500" in r["answer"]


def test_outage_never_weakens_safety_or_fail_closed_guardrails(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    # 1. Real harassment disclosure overrides fail-closed even with no LLM keys
    r_har = rt.chat("s-out-safe", "my manager touched me inappropriately at the offsite")
    assert r_har.get("safety_report") is True
    assert "icc-confidential@company.com" in r_har["answer"].lower()

    # 2. Normal query when guardrails.screen() itself cannot reach LLM MUST STILL fail closed (never bypass to rules!)
    r_unavail = rt.chat("s-out-fc", "L2, 2 nights in Pune hotel")
    assert r_unavail["guardrail_unavailable"] is True
    assert r_unavail["model"] == "guardrail:unavailable"
    assert "icc-confidential@company.com" in r_unavail["answer"].lower()
    assert "5,000" not in r_unavail["answer"]
