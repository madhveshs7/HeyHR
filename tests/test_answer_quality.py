"""TDD Suite for Item 4: Answer Quality — Every Reply Must Address What Was Actually Asked.

Verifies:
  1. Direct-answer lead matching ask type:
     - "How much" -> leads with an amount
     - "Can I" / "Do I need" / "Is it allowed" -> leads with Yes / No / Depends
     - "Who" -> leads with a role
     - "When" / "How long" / "Deadline" -> leads with timeline
  2. Uses last 4 turns of conversation history (not just 1 shortened summary) when passing context to LLM
     and resolving multi-turn references.
  3. Rules, FAQ, and cache only return when BOTH topic AND ask type match (keyword match alone is not enough).
  4. Never pastes a raw clause verbatim or dumps a whole policy overview for a specific question.
  5. Asks for ONE missing detail when needed (e.g. grade L1-L5 for Mumbai hotel cap) and resolves it next turn.
  6. Context-dependent answers are NEVER read from or written to cache.
  7. Works across both cloud_app.py and assistant.py/api.py paths, with and without an LLM key.
"""
from __future__ import annotations

import re
from unittest.mock import MagicMock, patch

import pytest

from hrassist import cloud_app, guardrails
from hrassist.assistant import CONFIGS, OptimisedAssistant


def _mock_safe_screen(message, recent_user_messages=None, **kw):
    masked, ents = guardrails.mask_pii(message or "")
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=masked,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        model="groq/openai/gpt-oss-20b",
        in_tokens=0,
        out_tokens=0,
        source="llm",
        latency_ms=1.0,
    )


@pytest.fixture(autouse=True)
def _clean_runtime():
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()
    yield
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()


def test_yes_no_questions_lead_with_yes_no_or_depends(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    cases = [
        ("Can I carry forward unused casual leave to next year?", ("no",), "L2.1"),
        ("Can L2 employees claim client entertainment expenses?", ("no",), "6.1"),
        ("Can I take planned earned leave during my resignation notice period?", ("no",), "L5.1"),
        ("Do I need a medical certificate for 4 days of sick leave?", ("yes",), "L2.2"),
        ("Do I need a medical certificate for 2 days of sick leave?", ("no",), "L2.2"),
        ("Can I work internationally without approval?", ("no",), "W1.3"),
        ("Can I accept a Rs 4,000 gift from a vendor?", ("no",), "C1.2"),
        ("Can I accept a Rs 1,500 non-cash token gift from a client?", ("yes",), "C1.2"),
    ]
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        for i, (q, expected_leads, clause) in enumerate(cases):
            res = cloud_app.rt.chat(f"yn-{i}", q)
            ans = (res["answer"] or "").strip()
            first_word = re.sub(r"[^a-z]", "", ans.split()[0].lower()) if ans.split() else ""
            assert first_word in expected_leads, f"Expected lead in {expected_leads} for {q!r}, got: {ans!r}"
            assert clause in ans or clause in (res.get("retrieved_clauses") or []), f"Missing clause {clause}: {ans}"


def test_who_questions_lead_with_role_not_section_dump(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    cases = [
        ("Who approves extended temporary remote work beyond 5 working days?", ("reporting manager", "department head"), "W1.3"),
        ("Who approves a Rs 30,000 expense claim?", ("reporting manager", "department head", "finance head"), "8.1"),
        ("Who approves notice period buyout?", ("department head", "hr"), "E1.3"),
        ("Who approves external advisory or teaching roles?", ("department head", "hr"), "C1.1"),
    ]
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        for i, (q, roles, clause) in enumerate(cases):
            res = cloud_app.rt.chat(f"who-{i}", q)
            ans = (res["answer"] or "").strip()
            first_sentence = ans.split("\n")[0].lower()
            assert not first_sentence.startswith("here is the"), f"Dumped policy overview for {q!r}: {ans}"
            assert not first_sentence.startswith("extended & international"), f"Dumped section header for {q!r}: {ans}"
            assert any(r in first_sentence for r in roles), f"First sentence did not lead with approver role for {q!r}: {first_sentence!r}"
            assert clause in ans or clause in (res.get("retrieved_clauses") or [])


def test_how_much_questions_lead_with_amount_and_missing_detail_asks_one_question(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        # 1. Direct "how much" leads with the calculated amount
        r1 = cloud_app.rt.chat("hm-1", "How much is the hotel cap for L3 in Mumbai for 3 nights?")
        first_line = r1["answer"].split("\n")[0]
        assert "16,500" in first_line or "5,500" in first_line, f"Should lead with amount: {r1['answer']}"

        # 2. Missing grade -> ask ONLY for grade, then resolve on next turn!
        r_miss = cloud_app.rt.chat("hm-miss", "What is the hotel cap in Mumbai for 2 nights?")
        assert "?" in r_miss["answer"] and "grade" in r_miss["answer"].lower(), f"Should ask for missing grade: {r_miss['answer']}"
        assert not r_miss["answer"].startswith("Per **"), f"Must not paste raw clause: {r_miss['answer']}"
        assert cloud_app.rt.sessions["hm-miss"].pending_question is not None
        assert cloud_app.rt.sessions["hm-miss"].pending_question.kind == "missing_grade"

        r_resolved = cloud_app.rt.chat("hm-miss", "L4")
        assert "16,000" in r_resolved["answer"] and "8,000" in r_resolved["answer"], r_resolved["answer"]


def test_last_4_turns_passed_to_llm_and_context_dependent_answers_never_cached(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    captured_prompts: list[str] = []

    def _fake_llm(model, system, user, **kw):
        captured_prompts.append(user)
        return ("Yes, GST invoice with company GSTIN is required for your Mumbai stay (Clause 3.2).", 180, 22)

    with (
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.cloud_app.llm.complete", side_effect=_fake_llm),
    ):
        cloud_app.rt.chat("s-4t", "What is the hotel cap for L3 in Mumbai for 2 nights?")
        cloud_app.rt.chat("s-4t", "What about daily meals there?")
        cloud_app.rt.chat("s-4t", "How many working days does payout take after approval?")
        cache_before = len(cloud_app.rt.cache_entries)
        # Context-dependent turn 4 referring back to the Mumbai hotel stay
        r4 = cloud_app.rt.chat("s-4t", "And what if the hotel bill for that stay doesn't have our GSTIN?")
        assert len(cloud_app.rt.sessions["s-4t"].recent_turns) == 4
        assert captured_prompts, "Expected LLM generation call for nuanced context-dependent question"
        # Prompt must contain multi-turn history (turns 1-3, not just turn 3!)
        prompt_sent = captured_prompts[-1]
        assert "Mumbai" in prompt_sent and "meals" in prompt_sent and "payout" in prompt_sent, prompt_sent
        # Context-dependent answer MUST NOT be cached
        assert len(cloud_app.rt.cache_entries) == cache_before
        assert r4.get("cache_hit") is False


def test_specific_question_never_pastes_raw_clause_verbatim(monkeypatch):
    """Even offline without an LLM key, specific questions must NOT paste raw `Per **Title** (Clause X): <raw>`."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        r = cloud_app.rt.chat("s-raw-1", "What documents must be attached for a client entertainment claim?")
        assert not r["answer"].startswith("Per **"), f"Raw clause dump returned: {r['answer']}"
        assert "guest" in r["answer"].lower() or "attendee" in r["answer"].lower()


def test_cache_does_not_return_mismatched_ask_type(monkeypatch):
    """A cached general rule / amount FAQ must NOT be returned if the user asks a different ask_type (e.g. 'who approves')."""
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    # Seed a cached FAQ on entertainment cap
    cloud_app.rt.cache_put(
        "What is the client entertainment cap?",
        "reimbursement",
        "1.0",
        "Rs 2,000 per person (capped at Rs 10,000 per event) (Clause 6.1).",
        "6.1",
        category="entertainment",
    )
    with (
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.cloud_app.llm.complete", return_value=("Department head prior approval is required for client entertainment (Clause 6.1).", 150, 18)),
    ):
        r = cloud_app.rt.chat("s-cm-1", "Who needs to approve client entertainment expenses?")
        first_line = r["answer"].split("\n")[0].lower()
        assert "department head" in first_line, f"Mismatched cache/rule returned instead of approver role: {r['answer']}"


def test_optimised_assistant_path_uses_last_4_turns_and_skips_cache_on_context_dependent():
    """Verify the assistant.py/api.py path ALSO passes last 4 turns to LLM and never caches context-dependent turns."""
    import numpy as np
    from hrassist.state import SessionState

    prev = SessionState(session_id="pg-4t", domain="reimbursement", policy_version="1.0", turn=3, grade="L3", city_tier="metro", city_name="Mumbai", category="hotel", nights=2)
    prev.record_turn("Hotel cap for L3 Mumbai 2 nights?", "Up to Rs 11,000 total (Clause 3.1).", domain="reimbursement")
    prev.record_turn("What about meals there?", "Rs 1,200/day (Clause 4.1).", domain="reimbursement")
    prev.record_turn("Payout timeline?", "Within 10 working days (Clause 8.2).", domain="reimbursement")

    mock_con = MagicMock()
    mock_con.execute.return_value.fetchone.return_value = {"active_version": "1.0"}
    mock_con.execute.return_value.fetchall.return_value = []
    mock_rds = MagicMock()
    mock_rds.get.return_value = prev.model_dump_json()

    mock_emb = MagicMock()
    mock_emb.name = "mock-emb"
    mock_emb.embed.return_value = [np.zeros(8, dtype=np.float32)]

    fake_hits = [
        {"clause": "3.2", "title": "Hotel documentation", "text": "Original GST tax invoice with company GSTIN is mandatory for all hotel claims.", "vec_sim": 0.9, "rerank_prob": 0.9}
    ]
    captured_prompts: list[str] = []

    def _fake_complete(model, system, user, **kw):
        captured_prompts.append(user)
        return ("No, original GST tax invoice with company GSTIN is mandatory for your Mumbai hotel claim (Clause 3.2).", 160, 20)

    with (
        patch("hrassist.assistant.store.ensure_connection", return_value=mock_con),
        patch("hrassist.assistant.store.get_active_version", return_value="1.0"),
        patch("hrassist.assistant.get_embedder", return_value=mock_emb),
        patch("hrassist.assistant.hybrid_search", return_value=fake_hits),
        patch("hrassist.assistant.get_reranker") as mock_rr_fn,
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.assistant.llm.complete", side_effect=_fake_complete),
    ):
        mock_rr = MagicMock()
        mock_rr.name = "mock-reranker"
        mock_rr.rerank.return_value = fake_hits
        mock_rr_fn.return_value = mock_rr

        bot = OptimisedAssistant(CONFIGS["opt-7-final"], con=mock_con, rds=mock_rds, domain="reimbursement", version="1.0")
        bot.cache = MagicMock()
        res = bot.chat("pg-4t", "What if the hotel bill for that stay doesn't have our GSTIN?")
        assert captured_prompts, "Expected LLM call"
        assert "Mumbai" in captured_prompts[-1] and "meals" in captured_prompts[-1] and "Payout" in captured_prompts[-1]
        bot.cache.lookup.assert_not_called()
        bot.cache.put.assert_not_called()
        assert res.get("cache_hit") is False


def test_rule_mismatched_ask_type_falls_through_to_llm_with_code_calculated_figures(monkeypatch):
    """Condition 4: When a rule does not match ask_type (e.g. 'steps' on a hotel stay or 'who' on casual leave),
    it MUST fall through to the LLM and pass authoritative CODE-CALCULATED FIGURES in the prompt.
    """
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    captured_prompts: list[str] = []

    def _fake_llm(model, system, user, **kw):
        captured_prompts.append(user)
        if "casual leave" in user.lower():
            return ("Clause L2.1 does not specify an approver for casual leave; please check with HR (Clause L2.1).", 150, 20)
        return ("Attach the original GST tax invoice with company GSTIN; your cap is Rs 16,500 (Rs 5,500/night for 3 nights) (Clause 3.2, Clause 3.1).", 180, 25)

    with (
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.cloud_app.llm.complete", side_effect=_fake_llm),
    ):
        # 1. 'who' on casual leave does NOT match L-CASUAL rule -> falls through to LLM (opt-7-final rule-fallthrough path)
        r_lv = cloud_app.rt.chat("s-ho-1", "Who approves casual leave requests?", config_id="opt-7-final")
        assert r_lv["tier"] >= 2, f"Expected LLM fallthrough, got tier={r_lv['tier']} model={r_lv['model']}"
        assert captured_prompts and "CODE-CALCULATED FIGURES" in captured_prompts[-1]

        # 2. 'steps' on L3 Mumbai 3-night hotel stay falls through to LLM with Rs 16,500 & Rs 5,500 code-calculated!
        r_ht = cloud_app.rt.chat("s-ho-2", "How do I submit a hotel claim for L3 in Mumbai for 3 nights?", config_id="opt-7-final")
        assert r_ht["tier"] >= 2, f"Expected LLM fallthrough, got tier={r_ht['tier']} model={r_ht['model']}"
        assert "CODE-CALCULATED FIGURES" in captured_prompts[-1]
        assert "16,500" in captured_prompts[-1] and "5,500" in captured_prompts[-1]
        assert "16,500" in r_ht["answer"]


def test_llm_mismatched_currency_amounts_are_rejected_in_cloud_app_and_assistant(monkeypatch):
    """Condition 4: If the LLM outputs a currency amount that does NOT match code-calculated figures
    or retrieved clauses (e.g. hallucinated Rs 19,999 instead of Rs 16,500), it MUST be rejected!
    """
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    calls: list[str] = []

    def _bad_then_bad_llm(model, system, user, **kw):
        calls.append(user)
        # Hallucinates Rs 19,999 instead of code-calculated Rs 16,500
        return ("Your hotel claim cap is Rs 19,999 for 3 nights in Mumbai (Clause 3.1).", 180, 20)

    with (
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.cloud_app.llm.complete", side_effect=_bad_then_bad_llm),
    ):
        r = cloud_app.rt.chat("s-rej-1", "How do I claim a hotel bill for L3 in Mumbai for 3 nights?", config_id="opt-7-final")
        assert len(calls) == 2, f"Expected Tier 2 rejection + Tier 3 retry, got {len(calls)} calls"
        assert "CORRECTION:" in calls[1] and "19999" in calls[1]
        assert "19,999" not in r["answer"], f"Hallucinated amount leaked to user: {r['answer']}"
        assert "16,500" in r["answer"], f"Expected code-verified Rs 16,500 fallback: {r['answer']}"
        assert any(t.get("stage") == "amount_verifier" and t.get("status") == "rejected_tier2" for t in r.get("trace", []))
        assert any(t.get("stage") == "amount_verifier" and t.get("status") == "rejected_tier3" for t in r.get("trace", []))

    # Also verify OptimisedAssistant path rejects hallucinated amounts!
    import numpy as np
    from hrassist.state import SessionState

    mock_con = MagicMock()
    mock_con.execute.return_value.fetchone.return_value = {"active_version": "1.0"}
    mock_con.execute.return_value.fetchall.return_value = []
    mock_rds = MagicMock()
    mock_rds.get.return_value = None
    mock_emb = MagicMock()
    mock_emb.name = "mock-emb"
    mock_emb.embed.return_value = [np.zeros(8, dtype=np.float32)]
    fake_hits = [
        {"clause": "3.1", "title": "Hotel limits", "text": "L3 Metro Rs 5,500 per night.", "vec_sim": 0.9, "rerank_prob": 0.9}
    ]
    ast_calls: list[str] = []

    def _bad_ast_llm(model, system, user, **kw):
        ast_calls.append(user)
        return ("Your reimbursement is Rs 24,750 for 3 nights (Clause 3.1).", 160, 20)

    with (
        patch("hrassist.assistant.store.ensure_connection", return_value=mock_con),
        patch("hrassist.assistant.store.get_active_version", return_value="1.0"),
        patch("hrassist.assistant.get_embedder", return_value=mock_emb),
        patch("hrassist.assistant.hybrid_search", return_value=fake_hits),
        patch("hrassist.assistant.get_reranker") as mock_rr_fn,
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.assistant.llm.complete", side_effect=_bad_ast_llm),
    ):
        mock_rr = MagicMock()
        mock_rr.name = "mock-reranker"
        mock_rr.rerank.return_value = fake_hits
        mock_rr_fn.return_value = mock_rr

        bot = OptimisedAssistant(CONFIGS["opt-7-final"], con=mock_con, rds=mock_rds, domain="reimbursement", version="1.0")
        bot.cache = MagicMock()
        bot.cache.lookup.return_value = None
        res_ast = bot.chat("pg-rej-1", "How do I claim a hotel bill for L3 in Mumbai for 3 nights?")
        assert len(ast_calls) == 2
        assert "CODE-CALCULATED FIGURES" in ast_calls[0]
        assert "24,750" not in res_ast["answer"]
        assert "16,500" in res_ast["answer"]


def test_no_hardcoded_typo_words_in_state_or_cloud_app():
    """Condition 3: Hardcoded typo lists must not exist in state.py or cloud_app.py."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "src" / "hrassist"
    state_src = (root / "state.py").read_text(encoding="utf-8")
    cloud_src = (root / "cloud_app.py").read_text(encoding="utf-8")
    for bad in ('"bck"', '"hw"', '"mny"', '"ngts"', '"hotl"', '"banglore"', '"bengluru"', '"hydrabad"'):
        assert bad not in state_src, f"Hardcoded typo {bad} still in state.py"
    for bad in ("|htel|", "|hotl|", "|mel|", "|clm|", "|flght|", "|trn|", "|incash|"):
        assert bad not in cloud_src, f"Hardcoded typo {bad} still in cloud_app.py"


def test_offline_synthesis_never_cuts_pdf_mid_sentence_or_affirms_non_reimbursable(monkeypatch):
    """General fix for B2_07 T2: PDF line-wraps inside sentences must be rejoined so clauses are
    never cut mid-sentence and non-reimbursable items are NEVER answered with 'Yes'.
    """
    from hrassist import intent

    wrapped_hits = [
        {
            "clause": "3.2",
            "title": "Hotel documentation and non-reimbursable items",
            "text": (
                "Original GST tax invoice with company GSTIN is mandatory for all hotel claims. "
                "Minibar, laundry (for trips under 5\nnights), spa, gym, and in-room movie charges are not reimbursable."
            ),
        }
    ]
    ans = intent.synthesize_grounded_offline_answer("and what about hotel minibar or laundry?", "yes_no", wrapped_hits)
    assert ans.lower().startswith("no"), f"Non-reimbursable items must NOT start with Yes: {ans!r}"
    assert "under 5 nights)" in ans, f"Clause was cut mid-sentence/parenthesis: {ans!r}"
    assert "not reimbursable" in ans.lower(), ans
    assert "Clause 3.2" in ans

    # End-to-end offline multi-turn check in cloud_app
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        cloud_app.rt.chat("s-nonreimb", "Can I claim alcohol on a client dinner bill?")
        r2 = cloud_app.rt.chat("s-nonreimb", "and what about hotel minibar or laundry?")
        assert r2["answer"].lower().startswith("no"), r2["answer"]
        assert "under 5 nights)" in r2["answer"], r2["answer"]
        assert "not reimbursable" in r2["answer"].lower(), r2["answer"]


def test_sick_leave_followup_not_hijacked_by_cannot_be_encashed_and_hinglish_din(monkeypatch):
    """General fixes for B2_17 T3 (false encashment carryover) and B2_23 (Hinglish 'din')."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        # B2_17 pattern: sick leave -> carry forward ("cannot be encashed") -> doctor's certificate
        cloud_app.rt.chat("s-sl-enc", "How many sick leaves do we get annually?")
        cloud_app.rt.chat("s-sl-enc", "Can unused ones carry forward?")
        r3 = cloud_app.rt.chat("s-sl-enc", "Do I need a doctor's certificate for 5 consecutive days?")
        assert r3["domain"] == "leave"
        assert r3["answer"].lower().startswith("yes"), r3["answer"]
        assert "L2.2" in r3["answer"] and "L3.2" not in r3["answer"], r3["answer"]

        # Hinglish 'din' day count parsing
        h1 = cloud_app.rt.chat("s-din", "Mujhe 3 din ki sick leave chahiye, medical certificate lagta hai kya?")
        assert h1["domain"] == "leave" and h1["answer"].lower().startswith("yes"), h1["answer"]
        h2 = cloud_app.rt.chat("s-din", "aur 1 din ke liye?")
        assert h2["domain"] == "leave" and h2["answer"].lower().startswith("no"), h2["answer"]
        assert "L2.2" in h2["answer"], h2["answer"]


def test_underspecified_cap_clarifies_and_non_hr_world_knowledge_refuses_oos(monkeypatch):
    """General fixes for B2_25 T1-T2: vague 'what is the cap?' must clarify (not hit meal FAQ cache),
    and non-HR world-knowledge queries with zero handbook overlap refuse cleanly as OOS.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        r_vague = cloud_app.rt.chat("s-cap-vague", "what is the cap?")
        assert r_vague["model"] == "clarify:topic", f"Expected clarify, got: {r_vague}"
        assert "?" in r_vague["answer"]

        # Fresh session non-HR world-knowledge queries refuse directly as OOS
        for idx, q in enumerate(("Who is the prime minister of France?", "What is the capital of Japan?")):
            r_oos = cloud_app.rt.chat(f"s-world-oos-{idx}", q)
            assert r_oos["model"] == "router:oos_refusal", f"Expected OOS for {q!r}, got: {r_oos}"
            assert "contact hr" in r_oos["answer"].lower()
