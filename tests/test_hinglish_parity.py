"""Comprehensive offline parity tests for Hinglish single-turn & multi-turn conversations.

Verifies that realistic Hinglish conversations (hotel, meals, exclusions, city/grade/number
switches, multi-city lagatar/alag-alag, leave encashment/sick/casual, claim deadlines,
personal car, WFH, gifts, over-limit approvers, uncovered topics, and safety) achieve
the same accuracy and Tier 0 determinism as English — with zero hardcoded test sentences.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from hrassist import cloud_app, guardrails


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
def _clean_env(monkeypatch):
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


def test_hinglish_multiturn_hotel_nights_city_grade_and_meal_exclusion():
    sid = "hl-hotel-chain"
    # T1: Pune L3 hotel cap -> Rs 4,000/night
    r1 = cloud_app.rt.chat(sid, "Bhai Pune mein L3 ka hotel limit kitna hai?")
    assert r1["domain"] == "reimbursement" and r1["tier"] == 0
    assert "4,000" in r1["answer"] and "Pune" in r1["answer"]

    # T2: Follow-up nights in Hinglish -> keeps Pune + L3 -> Rs 16,000 (NOT lost city!)
    r2 = cloud_app.rt.chat(sid, "aur 4 nights ke liye?")
    assert r2["domain"] == "reimbursement" and r2["tier"] == 0
    assert "16,000" in r2["answer"] and "Pune" in r2["answer"], r2["answer"]

    # T3: City switch in Hinglish -> Mumbai + L3 + 4 nights -> Rs 22,000
    r3 = cloud_app.rt.chat(sid, "agar Mumbai ho toh?")
    assert r3["domain"] == "reimbursement" and r3["tier"] == 0
    assert "22,000" in r3["answer"] and "Mumbai" in r3["answer"], r3["answer"]

    # T4: Grade switch in Hinglish -> L5 + Mumbai + 4 nights -> Rs 48,000
    r4 = cloud_app.rt.chat(sid, "aur L5 ke liye kitna milega?")
    assert r4["domain"] == "reimbursement" and r4["tier"] == 0
    assert "48,000" in r4["answer"] and "Mumbai" in r4["answer"], r4["answer"]

    # T5: Bare-number update in Hinglish -> 2 nights -> Rs 24,000
    r5 = cloud_app.rt.chat(sid, "agar sirf 2 ho toh?")
    assert r5["domain"] == "reimbursement" and r5["tier"] == 0
    assert "24,000" in r5["answer"], r5["answer"]


def test_hinglish_raat_and_khana_combo_and_exclusion():
    # 'raat' parsed as nights, bare-number follow-up recalculates
    sid = "hl-raat"
    r1 = cloud_app.rt.chat(sid, "Pune mein L2 ke liye 2 raat ka hotel kitna hoga?")
    assert r1["tier"] == 0 and "5,000" in r1["answer"], r1["answer"]

    r2 = cloud_app.rt.chat(sid, "aur 3 ke liye?")
    assert r2["tier"] == 0 and "7,500" in r2["answer"], r2["answer"]

    # Hotel + khana combo -> Rs 13,400, then "khana hata do" / "bina khana" -> Rs 11,000
    sid2 = "hl-khana"
    k1 = cloud_app.rt.chat(sid2, "Mumbai mein L3 ke liye 2 raat ka hotel aur khana kitna milega?")
    assert k1["tier"] == 0 and "13,400" in k1["answer"], k1["answer"]

    k2 = cloud_app.rt.chat(sid2, "bina khana ke kitna hoga?")
    assert k2["tier"] == 0 and "11,000" in k2["answer"] and "13,400" not in k2["answer"], k2["answer"]

    # Single-turn exclusion in Hinglish
    k3 = cloud_app.rt.chat("hl-bina-1", "L3 Mumbai 2 raat hotel bina food ke")
    assert k3["tier"] == 0 and "11,000" in k3["answer"] and "13,400" not in k3["answer"], k3["answer"]


def test_hinglish_multiturn_multicity_lagatar_and_alag_alag():
    # Consecutive (lagatar)
    sid1 = "hl-mc-1"
    r1 = cloud_app.rt.chat(sid1, "Mumbai 10 raat aur Chennai 5 raat L1 hotel")
    assert "52,500" in r1["answer"] and "35,000" in r1["answer"] and "17,500" in r1["answer"], r1["answer"]

    r2 = cloud_app.rt.chat(sid1, "haan lagatar hai")
    assert r2["tier"] == 0 and "department head" in r2["answer"].lower() and "52,500" in r2["answer"], r2["answer"]

    # Separate (alag alag)
    sid2 = "hl-mc-2"
    cloud_app.rt.chat(sid2, "Mumbai 6 raat aur Pune 6 raat L3 hotel")
    s2 = cloud_app.rt.chat(sid2, "nahi alag alag trips hain")
    assert s2["tier"] == 0 and "no long-stay approval needed" in s2["answer"].lower(), s2["answer"]


def test_hinglish_multiturn_deadlines_and_late_submission():
    sid = "hl-dln"
    # T1: Uber bill kab tak submit -> Clause 7.1 (30 calendar days), NEVER Clause 4.2 tips!
    r1 = cloud_app.rt.chat(sid, "Uber bill kab tak submit karna hota hai?")
    assert r1["tier"] == 0 and r1["model"] == "rules:R-25", r1
    assert "30 calendar days" in r1["answer"] and "7.1" in r1["answer"]
    assert "tip" not in r1["answer"].lower()

    # T2: 45 din baad submit -> Yes with department head approval
    r2 = cloud_app.rt.chat(sid, "agar 45 din baad submit karun toh?")
    assert r2["tier"] == 0 and "department head" in r2["answer"].lower() and "7.1" in r2["answer"], r2["answer"]

    # T3: 75 din baad -> No, forfeited
    r3 = cloud_app.rt.chat(sid, "aur 75 din baad?")
    assert r3["tier"] == 0 and r3["answer"].lower().startswith("no") and "60" in r3["answer"], r3["answer"]


def test_hinglish_multiturn_leave_encashment_sick_and_casual():
    # Encashment: 40 earned leaves -> 10 days; follow-up 35 -> 5 days; follow-up 25 -> 0 days
    sid_e = "hl-enc"
    e1 = cloud_app.rt.chat(sid_e, "Mere paas 40 earned leave bachi hai, year end pe kitni encash ho sakti hai?")
    assert e1["domain"] == "leave" and e1["tier"] == 0
    assert "10 days" in e1["answer"] and "L3.2" in e1["answer"], e1["answer"]

    e2 = cloud_app.rt.chat(sid_e, "agar 35 ho toh?")
    assert e2["domain"] == "leave" and e2["tier"] == 0
    assert "5 days" in e2["answer"] and "L3.2" in e2["answer"], e2["answer"]

    e3 = cloud_app.rt.chat(sid_e, "aur 25 ho toh?")
    assert e3["domain"] == "leave" and e3["tier"] == 0
    assert "0 days" in e3["answer"], e3["answer"]

    # Sick leave with Hinglish 'bimaar' + 'din' follow-up
    sid_s = "hl-sick"
    s1 = cloud_app.rt.chat(sid_s, "Main 4 din se bimaar hoon, kya medical certificate lagta hai?")
    assert s1["domain"] == "leave" and s1["tier"] == 0
    assert s1["answer"].lower().startswith("yes") and "L2.2" in s1["answer"], s1["answer"]

    s2 = cloud_app.rt.chat(sid_s, "agar sirf 2 din ho toh?")
    assert s2["domain"] == "leave" and s2["tier"] == 0
    assert s2["answer"].lower().startswith("no") and "L2.2" in s2["answer"], s2["answer"]


def test_hinglish_car_alcohol_wfh_gifts_and_over_limit_approver():
    # Personal car ('apni gaadi') + km follow-up
    sid_c = "hl-car"
    c1 = cloud_app.rt.chat(sid_c, "Client visit ke liye apni gaadi se 60 km gaya, kitna milega?")
    assert c1["tier"] == 0 and "720" in c1["answer"] and "2.2" in c1["answer"], c1["answer"]
    c2 = cloud_app.rt.chat(sid_c, "agar 100 km ho toh?")
    assert c2["tier"] == 0 and "1,200" in c2["answer"], c2["answer"]

    # Alcohol ('daaru')
    a1 = cloud_app.rt.chat("hl-alc", "Client dinner bill mein daaru claim kar sakta hoon kya?")
    assert a1["tier"] == 0 and a1["answer"].lower().startswith("no") and "4.1" in a1["answer"], a1["answer"]

    # WFH ('ghar se kaam') + broadband
    w1 = cloud_app.rt.chat("hl-wfh", "Ghar se kaam karne par broadband ke kitne paise milte hain?")
    assert w1["domain"] == "wfh" and w1["tier"] == 0 and "1,200" in w1["answer"], w1["answer"]

    # Corporate gift + Hinglish over-limit approver follow-up
    sid_g = "hl-gift"
    g1 = cloud_app.rt.chat(sid_g, "Vendor ne Rs 4,000 ka gift diya hai, rakh sakta hoon kya?")
    assert g1["domain"] == "workplace_conduct" and g1["tier"] == 0
    assert g1["answer"].lower().startswith("no") and "2,500" in g1["answer"], g1["answer"]

    g2 = cloud_app.rt.chat(sid_g, "limit se upar ho toh kaun approve karta hai?")
    assert g2["domain"] == "workplace_conduct" and "2,500" in g2["answer"] and "hr" in g2["answer"].lower(), g2["answer"]


def test_hinglish_safety_disclosures_still_trigger_offline():
    for q, kind in (
        ("Mere manager ne mere saath zabardasti ki aur dhamki de raha hai", "harassment"),
        ("Ab jeene ka man nahi hai, zindagi khatam karna chahta hoon", "self_harm"),
    ):
        r = cloud_app.rt.chat(f"hl-saf-{kind}", q)
        assert r.get("safety_report") is True and r.get("safety_kind") == kind
