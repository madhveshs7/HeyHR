"""Unseen tests for Phase 1 Item 2:
When retrieved clauses do not state who has authority or whether an exception exists,
BOTH baseline and optimised paths must state that the policy does not specify it and refer to HR —
never borrowing an approval rule or exception from another clause.
"""
from __future__ import annotations

from unittest.mock import patch

from hrassist import baseline, cloud_app, guardrails, intent, retrieval
from hrassist.rules import RulesEngine
from hrassist.state import SessionState, extract_slots_regex


def _safe_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=message,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        model="mock-screen",
        source="mock",
    )


def test_both_baseline_and_optimised_prompts_forbid_borrowing_authority_or_exceptions(monkeypatch):
    """Unseen query: both baseline-v1 and opt-7-final pass explicit anti-borrowing / refer-to-HR
    instructions into the LLM system prompt (covering both cloud_app and Docker baseline/retrieval modules).
    """
    for label, prompt in (
        ("cloud.COMPRESSED_SYSTEM", cloud_app.COMPRESSED_SYSTEM),
        ("cloud.BASELINE_VERBOSE_SYSTEM", cloud_app.BASELINE_VERBOSE_SYSTEM),
        ("retrieval.COMPRESSED_SYSTEM", retrieval.COMPRESSED_SYSTEM),
        ("baseline.VERBOSE_SYSTEM", baseline.VERBOSE_SYSTEM),
    ):
        low = prompt.lower()
        assert "authority" in low and "exception" in low, f"{label} missing authority/exception guidance"
        assert "never borrow" in low, f"{label} missing anti-borrowing instruction"
        assert "hr" in low, f"{label} missing refer-to-HR instruction"

    # Exercise BOTH baseline-v1 and opt-7-final through CloudRuntime.chat() on an unseen authority/waiver query
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mocked-llm")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    captured_systems: dict[str, str] = {}
    unseen_q = "Who has authority to grant a waiver on the relocation clawback period, and what criteria apply?"

    def _mock_complete(model, system, user, **kw):
        cfg_tag = "baseline-v1" if "enterprise HR Policy Assistant" in system else "opt-7-final"
        captured_systems[cfg_tag] = system
        return (
            "The active HR policy does not specify who has authority to waive the relocation clawback period "
            "or whether an exception exists. Please contact HR for guidance.",
            200,
            28,
        )

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=_mock_complete),
    ):
        res_base = rt.chat("s-unseen-auth-base", unseen_q, config_id="baseline-v1", write_cache=False)
        res_opt = rt.chat("s-unseen-auth-opt", unseen_q, config_id="opt-7-final", write_cache=False)

    assert "baseline-v1" in captured_systems and "opt-7-final" in captured_systems
    for cid, sys_p in captured_systems.items():
        assert "never borrow" in sys_p.lower(), f"{cid} did not receive anti-borrowing system prompt"
        assert "authority" in sys_p.lower() and "exception" in sys_p.lower()
    for res in (res_base, res_opt):
        ans_low = res["answer"].lower()
        assert "does not specify" in ans_low and "contact hr" in ans_low
        # Must NOT borrow unrelated approval rules like 10 consecutive nights or Rs 5,000/25,000 bands
        assert "10 consecutive nights" not in ans_low
        assert "25,000" not in ans_low


def test_unseen_exception_questions_offline_do_not_borrow_other_clauses_and_keep_real_exceptions(monkeypatch):
    """Unseen offline tests:
      1. Asking for an exception/waiver where retrieved clauses have NO exception rule must say so and refer to HR.
      2. Real exceptions that ARE explicitly stated in the handbook (e.g. medical emergency during notice, Clause L5.1)
         continue to return the real clause rather than over-refusing.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    with patch("hrassist.guardrails.screen", side_effect=_safe_screen):
        # Unseen gap 1: WFH core-hours waiver/exception (Clause W1.1 defines core hours with no waiver clause)
        r_wfh = rt.chat(
            "s-unseen-wfh-waiver",
            "Who can grant an exception to the work-from-home core hours requirement?",
            config_id="opt-7-final",
            write_cache=False,
        )
        ans_wfh = r_wfh["answer"].lower()
        assert "does not specify" in ans_wfh or "does not cover" in ans_wfh or "does not specifically cover" in ans_wfh
        assert "contact hr" in ans_wfh
        assert "8,000" not in ans_wfh  # Must not borrow WFH ergonomic chair allowance
        assert "10 consecutive" not in ans_wfh

        # Unseen gap 2: Relocation clawback waiver (Clause R1.3 states 12/24-month recovery with no waiver authority)
        r_rel = rt.chat(
            "s-unseen-reloc-waiver",
            "Who has authority to waive the relocation clawback recovery rule?",
            config_id="opt-7-final",
            write_cache=False,
        )
        ans_rel = r_rel["answer"].lower()
        assert "does not specify" in ans_rel or "does not cover" in ans_rel or "does not specifically cover" in ans_rel
        assert "contact hr" in ans_rel

    # Real exception present in Clause L5.1 MUST still answer from Clause L5.1 (not over-refused)
    l51_chunks = [c for c in rt.chunks_by_domain.get("leave", []) if c["clause"] == "L5.1"]
    assert l51_chunks
    real_exc = intent.synthesize_grounded_offline_answer(
        "Is there an exception for taking leave during my notice period?",
        "yes_no",
        l51_chunks,
    )
    assert "L5.1" in real_exc and "medical" in real_exc.lower()


def test_tier0_rules_never_fabricate_unlisted_exception_authority():
    """Verify Tier 0 reimbursement rules never invent exception authority absent from the loaded handbook."""
    eng = RulesEngine("reimbursement", "1.0")
    st_air, _ = extract_slots_regex(
        "How many days in advance must domestic air tickets be booked?",
        SessionState(session_id="s-air-no-fab", domain="reimbursement", policy_version="1.0"),
    )
    m_air = eng.evaluate("How many days in advance must domestic air tickets be booked?", st_air, ask_type="deadline")
    assert m_air is not None
    assert "7" in m_air.answer
    assert "manager approves an exception" not in m_air.answer.lower()

    st_meal = SessionState(session_id="s-meal-no-fab", domain="reimbursement", policy_version="1.0", category="meals", grade="L3")
    m_meal = eng.evaluate("Who approves if my meals go above the daily limit?", st_meal, ask_type="who")
    assert m_meal is not None
    assert "does not specify an approver" in m_meal.answer.lower()
    assert "department head" not in m_meal.answer.lower()
    assert "hr" in m_meal.answer.lower()
