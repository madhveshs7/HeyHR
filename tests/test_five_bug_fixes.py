"""Offline verification suite for the 5 general-cause chat fixes:
1. Grade with no city returns that grade's own limits for each city type from code;
   offline fallback and LLM amount verifier NEVER accept another grade's figures.
2. 'i am stressed' is never read as a name; only explicit introductions extract names,
   and authenticated login name is always preferred.
3. 'what is the policy on fake bills?' and 'i lost the bill' answer from active policy
   or clearly say it isn't covered and who to contact (adapting if policy adds coverage).
4. 'who approves if it goes above the limit' follows the current topic across all domains.
5. Cancelled-flight claim questions answer from policy if covered, or honestly state the
   policy doesn't cover cancellations and who to contact (never poisoning cache).
"""
from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from hrassist import cloud_app, guardrails, intent
from hrassist.state import SessionState


def _mock_safe_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
    l1 = guardrails.check_input(message or "")
    if not l1.allowed or l1.blocked:
        return l1
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=l1.sanitized_text,
        reason=l1.reason,
        pii_entities=l1.pii_entities,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        safety_kind=None,
        model="groq/openai/gpt-oss-20b",
        in_tokens=0,
        out_tokens=0,
        source="llm",
        latency_ms=0.5,
    )


@pytest.fixture(autouse=True)
def _clean_rt(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    orig_apr = cloud_app.rt.approval_store.persist_path
    orig_hist = cloud_app.rt.history_store.persist_path
    cloud_app.rt.approval_store.persist_path = None
    cloud_app.rt.history_store.persist_path = None
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()
    cloud_app.rt.session_owners.clear()
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        yield
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()
    cloud_app.rt.session_owners.clear()
    cloud_app.rt.approval_store.persist_path = orig_apr
    cloud_app.rt.history_store.persist_path = orig_hist


# =============================================================================
# ITEM 1: Grade with no city -> own city-tier limits from code; never other grade's figures
# =============================================================================

@pytest.mark.parametrize(
    "query,grade,expected_nums,forbidden_nums",
    [
        ("what is the hotel limit for L3", "L3", ("5,500", "4,000", "3,000"), ("12,000", "9,000", "6,500", "8,000")),
        ("hotel cap for L2?", "L2", ("3,500", "2,500", "2,000"), ("12,000", "9,000", "6,500", "5,500")),
        ("hotel limit for L1", "L1", ("3,500", "2,500", "2,000"), ("12,000", "9,000", "8,000")),
        ("what is the hotel cap for L4", "L4", ("8,000", "6,000", "4,500"), ("12,000", "9,000", "3,500")),
        ("hotel limit for L5?", "L5", ("12,000", "9,000", "6,500"), ("5,500", "3,500")),
    ],
)
def test_item1_hotel_grade_without_city_returns_exact_own_city_tier_limits_from_code(
    query, grade, expected_nums, forbidden_nums
):
    res = cloud_app.rt.chat(f"s-gnc-{grade}", query)
    ans = res["answer"]
    assert res["tier"] == 0, f"Expected Tier 0 code rule for {query}, got {res}"
    assert res["model"].startswith("rules:"), res
    assert grade in ans
    assert "Metro" in ans and "Tier-2" in ans and "Other" in ans
    for num in expected_nums:
        assert num in ans, f"Missing {grade} figure {num} in: {ans}"
    for bad in forbidden_nums:
        assert bad not in ans, f"Leaked other grade figure {bad} into {grade} reply: {ans}"


def test_item1_meal_grade_without_city_returns_metro_and_non_metro_from_code():
    res = cloud_app.rt.chat("s-meal-l3", "what is the meal limit for L3")
    ans = res["answer"]
    assert res["tier"] == 0 and res["model"].startswith("rules:")
    assert "1,200" in ans and "900" in ans
    assert "2,500" not in ans and "1,800" not in ans


def test_item1_offline_fallback_and_amount_verifier_never_accept_other_grades_figures():
    clause_3_1 = next(c for c in cloud_app.rt.chunks_by_domain["reimbursement"] if c["clause"] == "3.1")
    hits = [clause_3_1]

    # 1. Even if Tier 0 rules are bypassed, offline synthesizer MUST pick L3/L2 row, NEVER L5!
    s_l3 = SessionState(session_id="fb-l3", grade="L3", category="hotel")
    fb_l3 = intent.synthesize_grounded_offline_answer("what is the hotel limit for L3", "amount", hits, state=s_l3)
    assert "5,500" in fb_l3 and "4,000" in fb_l3 and "3,000" in fb_l3
    assert "12,000" not in fb_l3 and "9,000" not in fb_l3 and "6,500" not in fb_l3

    s_l2 = SessionState(session_id="fb-l2", grade="L2", category="hotel")
    fb_l2 = intent.synthesize_grounded_offline_answer("hotel cap for L2?", "amount", hits, state=s_l2)
    assert "3,500" in fb_l2 and "2,500" in fb_l2 and "2,000" in fb_l2
    assert "12,000" not in fb_l2 and "9,000" not in fb_l2 and "6,500" not in fb_l2

    # 2. Amount verifier MUST reject an LLM answer that cites L5's figures for an L2 or L3 question!
    vf_l2 = intent.compute_verified_figures(
        "reimbursement", s_l2, "hotel cap for L2?", reimb_rules=cloud_app.rt.reimb_rules, chunks=hits, ask_type="amount"
    )
    ok_bad, bad_amts, reason = intent.verify_llm_amounts(
        "For L2, hotel limits are Metro Rs 12,000, Tier-2 Rs 9,000, Other Rs 6,500 (Clause 3.1).",
        vf_l2,
        hits,
        "hotel cap for L2?",
    )
    assert ok_bad is False, f"Verifier wrongly accepted L5 figures for L2: {reason}"
    assert 12000 in bad_amts

    # 3. Same verifier MUST accept L2's exact own figures!
    ok_good, bad_none, _ = intent.verify_llm_amounts(
        "For L2, hotel limits are Metro Rs 3,500, Tier-2 Rs 2,500, and Other Rs 2,000 (Clause 3.1).",
        vf_l2,
        hits,
        "hotel cap for L2?",
    )
    assert ok_good is True and bad_none == []


# =============================================================================
# ITEM 2: 'i am stressed' never read as a name; explicit intros only + prefer login name
# =============================================================================

def test_item2_feelings_never_read_as_name_and_login_name_preferred():
    # Unauthenticated / direct runtime: "i am stressed" must NEVER be greeted as "Stressed"
    for phrase in ("i am stressed", "I'm tired", "i am confused", "i am bhrugu"):
        sid = f"s-nm-{abs(hash(phrase)) % 10000}"
        res = cloud_app.rt.chat(sid, phrase)
        assert res["model"] != "greeting", f"Wrongly treated {phrase!r} as name greeting: {res}"
        assert "Stressed" not in res["answer"] and "Tired" not in res["answer"] and "Confused" not in res["answer"]
        st = cloud_app.rt.sessions.get(sid)
        assert not (st and st.user_name), f"Wrongly stored user_name for {phrase!r}: {st}"

    # Explicit introduction works when unauthenticated
    r_exp = cloud_app.rt.chat("s-nm-exp", "My name is Priya Sharma")
    assert r_exp["model"] == "greeting" and "Priya Sharma" in r_exp["answer"]
    assert cloud_app.rt.sessions["s-nm-exp"].user_name == "Priya Sharma"

    # Authenticated user: login name is ALWAYS preferred over chat-typed intros or feelings
    emp = TestClient(cloud_app.app)
    r_su = emp.post(
        "/auth/signup",
        json={
            "email": f"nm_{uuid.uuid4().hex[:6]}@corp.test",
            "password": "Password#123",
            "full_name": "Rohan Deshmukh",
            "role": "employee",
            "department": "Finance",
        },
    )
    assert r_su.status_code == 200
    sid_auth = f"s-nm-auth-{uuid.uuid4().hex[:6]}"

    r1 = emp.post("/chat", json={"session_id": sid_auth, "message": "i am stressed"}).json()
    assert "Stressed" not in r1["answer"]
    assert cloud_app.rt.sessions[sid_auth].user_name == "Rohan Deshmukh"

    # Even explicit intro while logged in prefers the authenticated login name
    r2 = emp.post("/chat", json={"session_id": sid_auth, "message": "My name is Someone Else"}).json()
    assert "Rohan Deshmukh" in r2["answer"]
    assert cloud_app.rt.sessions[sid_auth].user_name == "Rohan Deshmukh"

    r3 = emp.post("/chat", json={"session_id": sid_auth, "message": "What is my name?"}).json()
    assert "Rohan Deshmukh" in r3["answer"]


# =============================================================================
# ITEM 3: 'what is the policy on fake bills?' and 'i lost the bill'
# =============================================================================

def test_item3_fake_bills_and_lost_bill_answer_from_policy_or_say_not_covered_and_contact():
    # 1. Fake bills — not in default handbook -> clearly says not covered + who to contact (never Clause 1.1 boilerplate)
    r_fake = cloud_app.rt.chat("s-fake-1", "what is the policy on fake bills?")
    ans_fake = r_fake["answer"].lower()
    assert "does not" in ans_fake and ("hr" in ans_fake or "finance" in ans_fake)
    assert "governs reimbursement of business travel" not in ans_fake

    # 2. Lost bill (generic) -> answers from active receipt clauses (3.2, 4.2, 5.1) + tells who to contact
    r_lost = cloud_app.rt.chat("s-lost-1", "i lost the bill")
    ans_lost = r_lost["answer"].lower()
    assert r_lost["domain"] == "reimbursement"
    assert r_lost["model"] == "policy:receipt_rules"
    assert "3.2" in r_lost["answer"] and "4.2" in r_lost["answer"] and "5.1" in r_lost["answer"]
    assert "hr" in ans_lost or "finance" in ans_lost

    # 3. Lost hotel receipt (specific) -> grounded directly in Clause 3.2 + contact HR/Finance
    r_lost_h = cloud_app.rt.chat("s-lost-h", "I lost my hotel receipt, can I still claim it?")
    assert r_lost_h["model"] == "policy:receipt_rules"
    assert "3.2" in r_lost_h["answer"] and "gst" in r_lost_h["answer"].lower()
    assert "hr" in r_lost_h["answer"].lower() or "finance" in r_lost_h["answer"].lower()

    # 4. Dynamic policy adaptation: if handbook DOES add a fake-bills clause, coverage check lets it answer from policy!
    cloud_app.rt.chunks_by_domain["reimbursement"].append({
        "domain": "reimbursement",
        "clause": "9.9",
        "title": "Fraudulent and Fake Bills",
        "text": "Submitting fake or forged bills is strictly prohibited and results in disciplinary action up to termination.",
    })
    r_fake2 = cloud_app.rt.chat("s-fake-2", "what is the policy on fake bills?")
    assert r_fake2["model"] != "policy:not_covered"
    assert "9.9" in r_fake2["answer"] or "prohibited" in r_fake2["answer"].lower()


# =============================================================================
# ITEM 4: 'who approves if it goes above the limit' follows the current topic
# =============================================================================

@pytest.mark.parametrize(
    "topic_tag,turn1,expected_domain,expected_tokens",
    [
        ("hotel", "What is the hotel cap for L3 in Mumbai?", "reimbursement", ("3.1", "department head")),
        ("meals", "What is the daily meal allowance for L3 in Mumbai?", "reimbursement", ("4.1", "hr")),
        ("air", "What is the domestic flight policy for L3?", "reimbursement", ("2.1", "department head", "15,000")),
        ("cab", "What is the local cab limit?", "reimbursement", ("5.1", "manager", "1,500")),
        ("wfh_broadband", "What is the broadband allowance for WFH?", "wfh", ("w1.2", "1,200", "hr")),
        ("relocation", "What is the relocation cap for L4?", "relocation", ("r1.1", "hr")),
        ("gifts", "What is the corporate gift limit?", "workplace_conduct", ("c1.2", "2,500", "hr")),
        ("casual_leave", "How many days of casual leave do I get?", "leave", ("l2.1", "8 days", "hr")),
    ],
)
def test_item4_who_approves_above_limit_follows_current_topic(topic_tag, turn1, expected_domain, expected_tokens):
    sid = f"s-f4-{topic_tag}"
    r1 = cloud_app.rt.chat(sid, turn1)
    assert r1["domain"] == expected_domain, f"Turn 1 routed wrong for {topic_tag}: {r1}"

    r2 = cloud_app.rt.chat(sid, "who approves if it goes above the limit")
    assert r2["domain"] == expected_domain, f"Turn 2 drifted from {expected_domain} to {r2['domain']}: {r2}"
    ans_low = r2["answer"].lower()
    for tok in expected_tokens:
        assert tok in ans_low, f"[{topic_tag}] expected {tok!r} in T2 reply: {r2['answer']}"


# =============================================================================
# ITEM 5: Cancelled-flight claim questions
# =============================================================================

def test_item5_cancelled_flight_says_not_covered_with_contact_and_does_not_poison_cache():
    cache_before = len(cloud_app.rt.cache_entries)

    r1 = cloud_app.rt.chat("s-cf-1", "can I claim a cancelled flight?")
    ans1 = r1["answer"].lower()
    assert r1["domain"] == "reimbursement"
    assert r1["model"] == "policy:not_covered"
    assert "does not" in ans1 and "cancel" in ans1
    assert "hr" in ans1 or "finance" in ans1
    assert "60 days" not in ans1  # Never paste unrelated Clause 7.1!

    r2 = cloud_app.rt.chat("s-cf-2", "my business flight was cancelled, can I claim the cancellation fee?")
    ans2 = r2["answer"].lower()
    assert r2["cache_hit"] is False
    assert r2["model"] == "policy:not_covered"
    assert "does not" in ans2 and ("hr" in ans2 or "finance" in ans2)
    assert "60 days" not in ans2

    # Not-covered answers must NEVER pollute Tier 1 semantic cache
    assert len(cloud_app.rt.cache_entries) == cache_before
