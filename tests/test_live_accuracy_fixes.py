"""General unseen tests for the 3 zero-cost live accuracy fixes in opt-norules-small:
1. Code-calculated advisory figures passed to the LLM (even with Tier 0 rules off), scoped to what
   was asked (no unsolicited meal/car/Indian-tier leakage), staying live across policy edits.
2. Dynamic Approval Thresholds (Clause 8.1) cross-reference expansion on approval/sign-off queries
   plus preserved trip durations across hotel -> meals -> sign-off follow-ups.
3. Follow-up retrieval weighting, (MOST RECENT) turn tagging, active STATE injection, and
   tightened COMPRESSED_SYSTEM prompt rules (total-first, no other-tier base rates, strict scope).
"""
from __future__ import annotations

from unittest.mock import patch

from hrassist import cloud_app, guardrails, intent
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


def test_fix1_opt_norules_small_receives_verified_figures_scoped_to_query(monkeypatch):
    """opt-norules-small keeps Tier 0 rules OFF (calls the LLM) while injecting active
    code-calculated trip totals for both English and Hinglish queries, without leaking
    unsolicited meal caps on hotel-only queries or car caps on non-car vehicles.
    """
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    captured_prompts: list[str] = []

    def _mock_complete(model, system, user, **kw):
        captured_prompts.append(user)
        return ("Your total hotel ceiling is Rs 17,500 for 5 nights (Rs 3,500/night, Clause 3.1).", 180, 22)

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=_mock_complete),
    ):
        r1 = rt.chat("s-acc-f1-en", "I'm L2, staying 5 nights in Mumbai. What is my hotel limit?", config_id="opt-norules-small", write_cache=False)
        r2 = rt.chat("s-acc-f1-hi", "L4 hoon, Indore me 4 raat ka hotel max kitna hoga?", config_id="opt-norules-small", write_cache=False)
        r3 = rt.chat("s-acc-f1-sc", "What is the per km rate if I ride my own scooter 40 km for work?", config_id="opt-norules-small", write_cache=False)
        r4 = rt.chat("s-acc-f1-intl", "I'm L3, what is my hotel limit in Tokyo?", config_id="opt-norules-small", write_cache=False)

    assert r1["tier"] == 2 and r2["tier"] == 2 and r3["tier"] == 2 and r4["tier"] == 2
    assert len(captured_prompts) == 4

    # English multi-night hotel: has Rs 17,500 total, no unsolicited Meal cap
    assert "CODE-CALCULATED FIGURES" in captured_prompts[0]
    assert "Rs 17,500" in captured_prompts[0]
    assert "Meal cap (" not in captured_prompts[0]

    # Hinglish multi-night hotel (L4 Tier-2 Indore: 6,000 * 4 = 24,000)
    assert "CODE-CALCULATED FIGURES" in captured_prompts[1]
    assert "Rs 24,000" in captured_prompts[1]
    assert "Meal cap (" not in captured_prompts[1]

    # Non-car vehicle (scooter): must NOT inject Personal car Rs 12/km
    assert "Personal car:" not in captured_prompts[2]
    assert "Rs 480" not in captured_prompts[2]

    # International city (Tokyo): must NOT inject Indian city-tier caps
    assert "Metro:" not in captured_prompts[3] and "Tier-2:" not in captured_prompts[3]


def test_fix1_verified_figures_reflect_live_policy_edit(monkeypatch):
    """Editing a clause in live runtime immediately updates the code-calculated figures passed to opt-norules-small."""
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    c31 = next(c for c in rt.chunks_by_domain["reimbursement"] if c["clause"] == "3.1")
    new_text = c31["text"].replace("2,500", "4,000", 1)
    rt.apply_clause_edit("reimbursement", "3.1", new_text, allow_remote_vectors=False)

    captured: list[str] = []

    def _mock_complete(model, system, user, **kw):
        captured.append(user)
        return ("Your total hotel ceiling is Rs 12,000 for 3 nights (Rs 4,000/night, Clause 3.1).", 180, 22)

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=_mock_complete),
    ):
        rt.chat("s-acc-edit", "L2, 3 nights in Kochi hotel limit?", config_id="opt-norules-small", write_cache=False)

    assert len(captured) == 1
    assert "Rs 12,000" in captured[0]
    assert "Rs 7,500" not in captured[0]


def test_fix2_signoff_followup_preserves_trip_totals_and_crossrefs_clause_8_1(monkeypatch):
    """Multi-turn hotel -> meals -> 'whose sign-off do I need?' preserves trip durations,
    classifies ask_type='who', dynamically pulls Clause 8.1 into CONTEXT, and passes the
    combined claim total + active approval band to the LLM.
    """
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    # Unit check: 'whose sign-off' is ask_type='who' and preserves trip nights/days
    ask = intent.analyze_ask("if I claim both, whose sign-off is required?")
    assert ask.ask_type == "who"
    st1, _ = extract_slots_regex("L4, 3 nights in Hyderabad hotel cap?", SessionState(session_id="s-signoff"))
    st2, _ = extract_slots_regex("and meals for 3 days?", st1)
    st3, _ = extract_slots_regex("if I claim both, whose sign-off is required?", st2)
    assert st3.category == "approval"
    assert st3.nights == 3 and st3.days == 3

    captured: list[str] = []

    def _mock_complete(model, system, user, **kw):
        captured.append(user)
        return ("Reporting Manager, Department Head, and Finance Head must approve (Clause 8.1).", 220, 18)

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=_mock_complete),
    ):
        rt.chat("s-acc-f2", "I'm L4, 3 nights in Hyderabad. Hotel ceiling?", config_id="opt-norules-small", write_cache=False)
        rt.chat("s-acc-f2", "and meals for those 3 days?", config_id="opt-norules-small", write_cache=False)
        r3 = rt.chat("s-acc-f2", "if I claim both fully, whose sign-off is required?", config_id="opt-norules-small", write_cache=False)
        # Control: non-reimbursement leave 'who' question should NOT spuriously attach Clause 8.1
        r_leave = rt.chat("s-acc-f2-leave", "Who approves casual leave?", config_id="opt-norules-small", write_cache=False)

    assert "8.1" in r3["retrieved_clauses"], f"Expected Clause 8.1 in retrieved_clauses, got {r3['retrieved_clauses']}"
    assert "Clause 8.1" in captured[2]
    # L4 Hyderabad (Metro): Hotel 8,000*3=24,000 + Meals 1,800*3=5,400 = 29,400 -> Finance Head band
    assert "Rs 29,400" in captured[2]
    assert "Finance" in captured[2]
    assert "8.1" not in r_leave["retrieved_clauses"]


def test_fix3_followup_most_recent_weighting_state_and_prompt_rules(monkeypatch):
    """Verify (MOST RECENT) turn tagging, follow-up retrieval weighting toward Turn 2 over Turn 1,
    STATE + ask_type presence in opt-norules-small prompt, and strict prompt grounding rules.
    """
    # 1. History formatting tags the last turn as (MOST RECENT)
    hist = intent.format_recent_turns_for_llm(
        [
            {"domain": "wfh", "user": "How many days per week can I work from home?", "assistant": "Up to 2 days/week (Clause W1.1)."},
            {"domain": "wfh", "user": "What is my monthly home internet reimbursement cap?", "assistant": "Rs 1,200/month (Clause W1.2)."},
        ]
    )
    assert "Turn 1 [wfh]:" in hist and "(MOST RECENT)" not in hist.splitlines()[1]
    assert "Turn 2 [wfh] (MOST RECENT):" in hist

    # 2. Prompt rules cover total-first, no other-tier base rates, follow-up anchoring, and strict entity scope
    sys_low = cloud_app.COMPRESSED_SYSTEM.lower()
    assert "final computed total first" in sys_low or "state the final total first" in sys_low
    assert "other grades or other city tiers" in sys_low
    assert "most recent" in sys_low
    assert "this is not covered by the policy; please contact hr." in sys_low

    # 3. Live runtime weights Turn 2 ahead of Turn 1 on short elliptical Turn 3 and passes STATE + ask_type
    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key-for-mock")
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    rt = cloud_app.CloudRuntime()

    seen_queries: list[str] = []
    orig_search = rt.rag.search

    def _spy_search(query, *args, **kwargs):
        seen_queries.append(query)
        return orig_search(query, *args, **kwargs)

    captured_users: list[str] = []

    def _mock_complete(model, system, user, **kw):
        captured_users.append(user)
        return ("Rs 14,400 per year (Rs 1,200 x 12 months, Clause W1.2).", 200, 18)

    with (
        patch.object(rt.rag, "search", side_effect=_spy_search),
        patch("hrassist.guardrails.screen", side_effect=_safe_screen),
        patch("hrassist.llm.complete", side_effect=_mock_complete),
    ):
        rt.chat("s-acc-f3", "How many days per week can permanent staff work from home?", config_id="opt-norules-small", write_cache=False)
        rt.chat("s-acc-f3", "What is the monthly home broadband allowance for remote employees?", config_id="opt-norules-small", write_cache=False)
        rt.chat("s-acc-f3", "so over a full year?", config_id="opt-norules-small", write_cache=False)

    assert len(seen_queries) == 3
    # Turn 3 query should anchor to Turn 2 (broadband) rather than Turn 1 (work from home days)
    assert "broadband" in seen_queries[2].lower()
    assert "days per week" not in seen_queries[2].lower()
    assert "STATE:" in captured_users[2] and "ask_type=" in captured_users[2]
    assert "(MOST RECENT)" in captured_users[2]
