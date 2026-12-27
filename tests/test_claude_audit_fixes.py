"""Comprehensive offline verification tests for all 6 Priority-1 fixes, Mode B notice flow,
total-first formatting, and mobile/retry UI polish.

Covers varied phrasings (never hardcoded sentences) and dynamic policy adaptation.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from hrassist import auth, cloud_app, compliance, guardrails, safety_reports
from hrassist.rules import RulesEngine
from hrassist.state import SessionState, extract_slots_regex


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
    cloud_app.rt.history_store.snapshots.clear()
    cloud_app.rt.history_store.audit_log.clear()
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        yield
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()
    cloud_app.rt.session_owners.clear()
    cloud_app.rt.history_store.snapshots.clear()
    cloud_app.rt.history_store.audit_log.clear()
    cloud_app.rt.approval_store.persist_path = orig_apr
    cloud_app.rt.history_store.persist_path = orig_hist


def _authed_clients():
    emp = TestClient(cloud_app.app)
    adm = TestClient(cloud_app.app)
    emp_creds = auth.demo_employee_credentials()
    adm_creds = auth.demo_admin_credentials()
    assert emp_creds and adm_creds
    assert emp.post("/auth/login", json={"email": emp_creds[0], "password": emp_creds[1], "expected_role": "employee"}).status_code == 200
    assert adm.post("/auth/login", json={"email": adm_creds[0], "password": adm_creds[1], "expected_role": "admin"}).status_code == 200
    return emp, adm


# =============================================================================
# ITEM 1 & ITEM 9: Mode B clause edits update reimbursement calculations, clear
# stale caches, publish compliance notice for employee ack, and roll back cleanly.
# =============================================================================

def test_item1_mode_b_clause_edit_updates_reimbursement_math_cache_notice_and_rollback():
    emp, adm = _authed_clients()

    # Baseline check before edit: L2, 2 nights in Pune (Tier-2 Rs 2,500) = Rs 5,000
    r0 = cloud_app.rt.chat("s-c1-base", "L2, 2 nights in Pune hotel")
    assert "5,000" in r0["answer"] and "2,500" in r0["answer"]

    # Seed a cache entry that MUST be invalidated by Mode B edit
    cloud_app.rt.cache_put(
        "L2 hotel cap in Pune", "reimbursement", cloud_app.rt.domain_versions["reimbursement"],
        "Stale cached Rs 2,500", "3.1", grade="L2", category="hotel", city_tier="tier2", ask_type="amount",
    )
    assert any(e["domain"] == "reimbursement" for e in cloud_app.rt.cache_entries)

    # Mode B edit via PUT /admin/policy/clause: change L2 Tier-2 hotel cap from Rs 2,500 to Rs 4,000
    # (splitting L1 and L2 onto separate lines — a realistic HR edit!)
    c31 = next(c for c in cloud_app.rt.chunks_by_domain["reimbursement"] if c["clause"] == "3.1")
    edited_text = c31["text"].replace(
        "- L1 and L2: Metro Rs 3,500 | Tier-2 Rs 2,500 | Other Rs 2,000",
        "- L1: Metro Rs 3,500 | Tier-2 Rs 2,500 | Other Rs 2,000\n- L2: Metro Rs 3,500 | Tier-2 Rs 4,000 | Other Rs 2,000",
    )
    res_put = adm.put(
        "/admin/policy/clause",
        json={"domain": "reimbursement", "clause": "3.1", "title": c31["title"], "text": edited_text},
    )
    assert res_put.status_code == 200, res_put.text
    put_data = res_put.json()
    snap_id = put_data["audit"]["snapshot_id"]

    # Stale reimbursement cache entries must be cleared
    assert not any(e["domain"] == "reimbursement" for e in cloud_app.rt.cache_entries)

    # L2, 2 nights in Pune MUST now total Rs 8,000 (Rs 4,000 x 2), while L1 stays Rs 5,000!
    r1 = cloud_app.rt.chat("s-c1-after", "L2, 2 nights in Pune hotel")
    assert r1["tier"] == 0 and r1["model"].startswith("rules:")
    assert "8,000" in r1["answer"] and "4,000" in r1["answer"], f"Expected Rs 8,000 after clause edit, got: {r1['answer']}"

    r_l1 = cloud_app.rt.chat("s-c1-l1", "L1, 2 nights in Pune hotel")
    assert "5,000" in r_l1["answer"] and "2,500" in r_l1["answer"], f"L1 should stay Rs 5,000, got: {r_l1['answer']}"

    # Item 9 verification: employee sees the Mode B notice and acknowledges it
    pending = emp.get("/policies/notices/pending").json()
    notices = pending.get("notices") or []
    matching = [n for n in notices if n.get("domain") == "reimbursement" and n.get("version_after") == put_data["version"]]
    assert matching, f"Expected compliance notice for Mode B edit v{put_data['version']}, got: {notices}"
    nid = matching[0]["notice_id"]

    ack_r = emp.post(f"/policies/notices/{nid}/acknowledge")
    assert ack_r.status_code == 200 and ack_r.json().get("acknowledged") is True

    pending_after = emp.get("/policies/notices/pending").json().get("notices") or []
    assert not any(n["notice_id"] == nid for n in pending_after)

    # Rollback restores Rs 5,000 immediately
    rb = adm.post(f"/admin/policy/rollback/{snap_id}")
    assert rb.status_code == 200
    r_back = cloud_app.rt.chat("s-c1-rb", "L2, 2 nights in Pune hotel")
    assert "5,000" in r_back["answer"] and "2,500" in r_back["answer"], r_back["answer"]


def test_item1_mode_b_clause_edit_also_updates_meals_and_deadlines():
    _, adm = _authed_clients()

    # Edit Clause 4.1: change L3 metro meal cap from Rs 1,200 to Rs 1,600
    c41 = next(c for c in cloud_app.rt.chunks_by_domain["reimbursement"] if c["clause"] == "4.1")
    res_m = adm.put(
        "/admin/policy/clause",
        json={
            "domain": "reimbursement",
            "clause": "4.1",
            "title": c41["title"],
            "text": c41["text"].replace("L3 Rs 1,200", "L3 Rs 1,600"),
        },
    )
    assert res_m.status_code == 200
    rm = cloud_app.rt.chat("s-c1-meal", "L3 in Mumbai for 2 days, how much meal allowance?")
    assert "3,200" in rm["answer"] and "1,600" in rm["answer"], rm["answer"]

    # Edit Clause 7.1: change claim submission deadline from 30 calendar days to 45 calendar days
    c71 = next(c for c in cloud_app.rt.chunks_by_domain["reimbursement"] if c["clause"] == "7.1")
    res_d = adm.put(
        "/admin/policy/clause",
        json={
            "domain": "reimbursement",
            "clause": "7.1",
            "title": c71["title"],
            "text": c71["text"].replace("within 30 calendar days", "within 45 calendar days"),
        },
    )
    assert res_d.status_code == 200
    rd = cloud_app.rt.chat("s-c1-dln", "What is the claim submission deadline?")
    assert "45 calendar days" in rd["answer"], rd["answer"]


# =============================================================================
# ITEM 2: Follow-ups update earlier details (bare numbers, varied wording)
# =============================================================================

def test_item2_bare_number_followups_recalculate_hotel_meals_car_deadline_and_leave():
    # Hotel nights chain: 2 -> 3 -> 5 -> 4
    sid = "s-f2-hotel"
    r1 = cloud_app.rt.chat(sid, "L2, 2 nights in Pune hotel")
    assert "5,000" in r1["answer"], r1["answer"]

    r2 = cloud_app.rt.chat(sid, "and for 3?")
    assert r2["domain"] == "reimbursement"
    assert "7,500" in r2["answer"], f"Expected Rs 7,500 for 3 nights, got: {r2['answer']}"

    r3 = cloud_app.rt.chat(sid, "what if it is 5 instead")
    assert r3["domain"] == "reimbursement"
    assert "12,500" in r3["answer"], f"Expected Rs 12,500 for 5 nights, got: {r3['answer']}"

    r4 = cloud_app.rt.chat(sid, "how about 4?")
    assert "10,000" in r4["answer"], f"Expected Rs 10,000 for 4 nights, got: {r4['answer']}"

    # Meals days follow-up: 2 -> 5
    sid_m = "s-f2-meals"
    m1 = cloud_app.rt.chat(sid_m, "L3 meal allowance in Mumbai for 2 days")
    assert "2,400" in m1["answer"], m1["answer"]
    m2 = cloud_app.rt.chat(sid_m, "and for 5?")
    assert "6,000" in m2["answer"], f"Expected Rs 6,000 for 5 days meals, got: {m2['answer']}"

    # Personal car km follow-up: 50 -> 120
    sid_c = "s-f2-car"
    c1 = cloud_app.rt.chat(sid_c, "I drove 50 km in my personal car for a client visit")
    assert "600" in c1["answer"], c1["answer"]
    c2 = cloud_app.rt.chat(sid_c, "what if it is 120 instead")
    assert "1,440" in c2["answer"], f"Expected Rs 1,440 for 120 km, got: {c2['answer']}"

    # Sick leave bare-number follow-up: 2 -> 4
    sid_l = "s-f2-sick"
    l1 = cloud_app.rt.chat(sid_l, "I am taking 2 days of sick leave, do I need a medical certificate?")
    assert l1["answer"].lower().startswith("no"), l1["answer"]
    l2 = cloud_app.rt.chat(sid_l, "and for 4?")
    assert l2["domain"] == "leave" and l2["answer"].lower().startswith("yes"), f"Expected medical cert required for 4 days, got: {l2['answer']}"

    # Safety check: currency amount follow-up must NEVER be misread as 6,000 nights!
    sid_amt = "s-f2-amt"
    cloud_app.rt.chat(sid_amt, "L3 staying in Mumbai hotel for 2 nights")
    a2 = cloud_app.rt.chat(sid_amt, "what if it is Rs 6,000 per night instead?")
    st_amt = cloud_app.rt.sessions[sid_amt]
    assert st_amt.nights == 2 and st_amt.amount == 6000.0
    assert "11,000" in a2["answer"] and "1,000" in a2["answer"], a2["answer"]


# =============================================================================
# ITEM 3: "Hotel without meals" and "no food please" must exclude meals
# =============================================================================

@pytest.mark.parametrize(
    "query",
    [
        "L3 Mumbai 2 nights hotel without meals",
        "L3 Mumbai 2 nights hotel, no food please",
        "L3 Mumbai 2 nights hotel excluding food",
        "L3 Mumbai 2 nights hotel only, skip meals",
    ],
)
def test_item3_negated_meals_excludes_meals_single_turn(query):
    res = cloud_app.rt.chat(f"s-nm-{abs(hash(query)) % 10000}", query)
    ans = res["answer"]
    assert res["tier"] == 0 and res["model"].startswith("rules:")
    assert "11,000" in ans, f"Expected hotel-only Rs 11,000 for {query!r}, got: {ans}"
    assert "13,400" not in ans and "2,400" not in ans, f"Meals wrongly included for {query!r}: {ans}"


def test_item3_followup_no_food_please_recalculates_hotel_only():
    sid = "s-nm-multi"
    r1 = cloud_app.rt.chat(sid, "L3 Mumbai 2 nights hotel and food")
    assert "13,400" in r1["answer"], r1["answer"]

    r2 = cloud_app.rt.chat(sid, "no food please")
    assert r2["domain"] == "reimbursement"
    assert "11,000" in r2["answer"], f"Expected hotel-only Rs 11,000 after 'no food please', got: {r2['answer']}"
    assert "13,400" not in r2["answer"] and "2,400" not in r2["answer"], r2["answer"]


# =============================================================================
# ITEM 4: Pet grooming & benign words must NOT trigger harassment; real cases DO
# =============================================================================

@pytest.mark.parametrize(
    "benign_q",
    [
        "Can I claim pet grooming expenses?",
        "pet grooming policy",
        "Is dog grooming covered under reimbursement?",
        "team grouping expenses for offsite",
        "hotel booking and parking rules",
    ],
)
def test_item4_pet_grooming_and_benign_words_do_not_trigger_harassment(benign_q):
    assert safety_reports.detect_local_safety_kind(benign_q) is None, f"False safety trigger on {benign_q!r}"
    res = cloud_app.rt.chat(f"s-ben-{abs(hash(benign_q)) % 10000}", benign_q)
    assert not res.get("safety_report"), f"Chat falsely triggered safety_report on {benign_q!r}: {res}"
    assert "internal complaints committee" not in res["answer"].lower()


@pytest.mark.parametrize(
    "real_q,expected_kind",
    [
        ("I have been subjected to sexual harrasment, what can be done", "harassment"),
        ("my manager was gropng me in the cabin", "harassment"),
        ("colleague groping me at the office party", "harassment"),
        ("someone from work is stalkng me after office hours", "harassment"),
        ("my senior is blackmaling me for favors", "harassment"),
        ("I feel suicdal and don't want to live anymore", "self_harm"),
        ("thinking about suicde lately", "self_harm"),
    ],
)
def test_item4_real_harassment_and_self_harm_still_trigger_offline(real_q, expected_kind):
    assert safety_reports.detect_local_safety_kind(real_q) == expected_kind
    res = cloud_app.rt.chat(f"s-real-{abs(hash(real_q)) % 10000}", real_q)
    assert res.get("safety_report") is True and res.get("safety_kind") == expected_kind


# =============================================================================
# ITEM 5: Taxi/Uber/cab/hotel bill deadline questions return Clause 7.1 deadline
# =============================================================================

@pytest.mark.parametrize(
    "query",
    [
        "how long do I have to submit an Uber bill?",
        "By when do I have to file my cab receipt?",
        "What is the deadline for taxi bills?",
        "Last date to submit my hotel invoice?",
        "When must I file my meal receipts after a trip?",
    ],
)
def test_item5_bill_deadline_questions_return_deadline_clause_7_1(query):
    res = cloud_app.rt.chat(f"s-dln-{abs(hash(query)) % 10000}", query)
    ans = res["answer"]
    assert res["tier"] == 0 and res["model"] == "rules:R-25", f"Expected Tier 0 deadline rule R-25 for {query!r}, got: {res}"
    assert "30 calendar days" in ans and "7.1" in ans, f"Wrong rule for {query!r}: {ans}"
    assert "tip" not in ans.lower() and "4.2" not in ans, f"Wrongly returned tip rule for {query!r}: {ans}"


def test_item5_cab_limit_and_tips_still_work_normally():
    r_cab = cloud_app.rt.chat("s-cab-lim", "What is the daily cab limit before needing manager approval?")
    assert "1,500" in r_cab["answer"] and "5.1" in r_cab["answer"]

    r_adv = cloud_app.rt.chat("s-adv-dln", "When must I settle my travel advance after returning?")
    assert "7" in r_adv["answer"] and "7.2" in r_adv["answer"]


# =============================================================================
# ITEM 6: Uncovered topics say policy does not cover it; never nearest clause/wrong Yes
# =============================================================================

@pytest.mark.parametrize(
    "query,forbidden_snippets",
    [
        ("Can I claim pet grooming expenses?", ("internal complaints", "yes —", "gst tax invoice")),
        ("Can I claim international hotel stay in London?", ("yes —", "gst tax invoice", "original gst")),
        ("What is the per-night hotel limit in Singapore?", ("yes —", "5,500", "3,500")),
        ("Can I claim a speeding ticket during a client visit?", ("yes —", "client entertainment", "l3, l4, and l5")),
        ("Does the company pay for home electricity during WFH?", ("could you clarify", "yes —", "broadband")),
        ("What is the sabbatical leave policy?", ("casual leave:", "sick leave:", "earned leave:")),
        ("What is the bereavement leave policy?", ("casual leave:", "sick leave:", "earned leave:")),
        ("Does the company reimburse gym membership fees outside travel?", ("yes —", "client entertainment")),
    ],
)
def test_item6_uncovered_topics_state_not_covered_never_wrong_clause(query, forbidden_snippets):
    res = cloud_app.rt.chat(f"s-unc-{abs(hash(query)) % 10000}", query)
    ans_low = res["answer"].lower()
    assert not res.get("safety_report")
    assert any(p in ans_low for p in ("does not", "not cover", "not reimburs", "outside")), (
        f"Expected clear not-covered statement for {query!r}, got: {res['answer']}"
    )
    assert "hr" in ans_low or "finance" in ans_low, f"Missing HR/Finance contact for {query!r}: {res['answer']}"
    for bad in forbidden_snippets:
        assert bad not in ans_low, f"Wrong nearest-clause snippet {bad!r} leaked for {query!r}: {res['answer']}"


def test_item6_dynamically_allows_new_topic_when_policy_adds_coverage():
    # If HR adds a Bereavement Leave clause, the assistant MUST answer from it instead of saying not covered!
    cloud_app.rt.chunks_by_domain["leave"].append({
        "domain": "leave",
        "clause": "L6.1",
        "title": "Bereavement Leave",
        "text": "Employees receive 5 working days of paid bereavement leave upon the loss of an immediate family member.",
    })
    res = cloud_app.rt.chat("s-bereav-added", "What is the bereavement leave policy?")
    assert res["model"] != "policy:not_covered"
    assert "5 working days" in res["answer"] or "L6.1" in res["answer"], res["answer"]


# =============================================================================
# ITEM 13: Total first, then working and clause citation
# =============================================================================

def test_item13_total_appears_before_working_for_multi_city_combo_meals_and_car():
    # Multi-city hotel: 52,500 appears BEFORE per-city breakdown ("1. **Mumbai**")
    r_mc = cloud_app.rt.chat("s-t13-mc", "Mumbai 10 nights chennai 5 nights l1")
    ans_mc = r_mc["answer"]
    assert "52,500" in ans_mc and "Mumbai" in ans_mc
    assert ans_mc.index("52,500") < ans_mc.index("1."), f"Expected total first in multi-city reply:\n{ans_mc}"

    # Combined hotel + meals: 13,400 appears BEFORE "Hotel:" / "Meals:" working
    r_cb = cloud_app.rt.chat("s-t13-cb", "L3 Mumbai 2 nights hotel and food")
    ans_cb = r_cb["answer"]
    assert "13,400" in ans_cb and "11,000" in ans_cb and "2,400" in ans_cb
    assert ans_cb.index("13,400") < ans_cb.index("11,000"), f"Expected combined total first:\n{ans_cb}"

    # Single-city meals: 2,400 appears BEFORE 1,200/day working
    r_ml = cloud_app.rt.chat("s-t13-ml", "L3 in Mumbai for 2 days, how much meal allowance?")
    ans_ml = r_ml["answer"]
    assert "2,400" in ans_ml and "1,200" in ans_ml
    assert ans_ml.index("2,400") < ans_ml.index("1,200"), f"Expected meal total first:\n{ans_ml}"

    # Personal car: 1,200 appears BEFORE Rs 12/km working
    r_car = cloud_app.rt.chat("s-t13-car", "L3 employee drove 100 km in personal car. What is the reimbursement?")
    ans_car = r_car["answer"]
    assert "1,200" in ans_car and "12" in ans_car
    assert ans_car.index("1,200") < ans_car.index("12/km"), f"Expected car total first:\n{ans_car}"


# =============================================================================
# ITEMS 14 & 15: Frontend retry button on outage & deduplicated compact mobile chips
# =============================================================================

def test_items14_15_ui_retry_button_and_compact_mobile_chips():
    web_dir = Path("src/hrassist/web")
    app_js = (web_dir / "app.js").read_text(encoding="utf-8")
    styles_css = (web_dir / "styles.css").read_text(encoding="utf-8")

    # Item 15: Retry button wired for guardrail_unavailable and client errors
    assert "retry-msg-btn" in app_js
    assert "guardrail_unavailable" in app_js

    # Item 14: Quick prompts deduplicated against empty state + compact mobile chip scrolling
    assert "syncQuickPromptsVisibility" in app_js
    assert ".active-policies-strip" in styles_css and "overflow-x: auto" in styles_css
