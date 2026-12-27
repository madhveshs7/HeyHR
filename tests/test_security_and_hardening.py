"""Offline verification suite for the 6 pre-demo security & correctness hardening items:
1. Gentle 'safety check unavailable' reply always includes live policy ICC contact + crisis helpline.
2. Zero hardcoded secrets (AUTH_SECRET, ADMIN_SIGNUP_CODE, N8N_WEBHOOK_SECRET); demo accounts
   off unless explicitly enabled with env passwords and ZERO passwords in app.js.
3. Users cannot choose or submit their own grade at signup or in any request; admin-assigned
   account grade is used everywhere.
4. Chat uses name and grade from login; asking about another grade answers for it without saving it.
5. Each chat session belongs to one user; other users are rejected with 403.
6. Sample bills never create real claims; passing bill results are labeled
   'Preliminary, needs finance review' instead of 'GENUINE'.
"""
from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from hrassist import (
    api as api_mod,
    auth,
    bill_validator,
    cloud_app,
    guardrails,
    n8n_hooks,
    safety_reports,
    workspace_store,
)
from hrassist.assistant import CONFIGS, OptimisedAssistant
from hrassist.baseline import BaselineAssistant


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
def _reset_state(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    orig_apr = cloud_app.rt.approval_store.persist_path
    orig_hist = cloud_app.rt.history_store.persist_path
    cloud_app.rt.approval_store.persist_path = None
    cloud_app.rt.history_store.persist_path = None
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()
    cloud_app.rt.session_owners.clear()
    cloud_app.rt.approval_store.approvals.clear()
    cloud_app.rt.approval_store.escalations.clear()
    bill_validator.clear_validated_bills()
    workspace_store.get_workspace_store().clear_claims()
    api_mod._pg_session_owners.clear()
    yield
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()
    cloud_app.rt.session_owners.clear()
    bill_validator.clear_validated_bills()
    workspace_store.get_workspace_store().clear_claims()
    api_mod._pg_session_owners.clear()
    cloud_app.rt.approval_store.persist_path = orig_apr
    cloud_app.rt.history_store.persist_path = orig_hist


def _signup_employee(name: str, dept: str = "Engineering") -> tuple[TestClient, dict]:
    c = TestClient(cloud_app.app)
    em = f"emp_{uuid.uuid4().hex[:8]}@corp.test"
    r = c.post(
        "/auth/signup",
        json={"email": em, "password": "Password#123", "full_name": name, "role": "employee", "department": dept},
    )
    assert r.status_code == 200, r.text
    return c, r.json()["user"]


def _signup_admin(name: str = "HR Admin") -> tuple[TestClient, dict]:
    c = TestClient(cloud_app.app)
    em = f"adm_{uuid.uuid4().hex[:8]}@corp.test"
    r = c.post(
        "/auth/signup",
        json={
            "email": em,
            "password": "AdminPass#123",
            "full_name": name,
            "role": "admin",
            "admin_code": os.environ["ADMIN_SIGNUP_CODE"],
        },
    )
    assert r.status_code == 200, r.text
    return c, r.json()["user"]


# =============================================================================
# ITEM 1: Gentle 'safety check unavailable' reply with live ICC + crisis helpline
# =============================================================================

def test_item1_unavailable_reply_has_icc_contact_crisis_helpline_and_live_policy_sync():
    adm, _ = _signup_admin()
    emp, _ = _signup_employee("Ananya Rao")

    # Default policy ICC email + crisis helpline on unavailable safety check
    with patch("hrassist.guardrails.llm.complete", side_effect=RuntimeError("provider down")):
        r = emp.post("/chat", json={"session_id": "s-unav-1", "message": "What is my hotel cap?"})
        assert r.status_code == 200
        d = r.json()
        assert d["guardrail_unavailable"] is True
        assert d["blocked"] is False
        ans = d["answer"]
        assert "icc-confidential@company.com" in ans
        assert "14416" in ans and "112" in ans
        assert "not alone" in ans.lower() or "temporarily unavailable" in ans.lower()

    # Live admin edit of POSH ICC email -> immediately reflected in unavailable reply!
    live_email = "icc-urgent-support@heyhr.test"
    pr = adm.patch(
        "/admin/policy/rule",
        json={"domain": "posh", "patch": {"kind": "reporting", "icc_email": live_email, "filing_window_months": 3, "extension_months": 3}},
    )
    assert pr.status_code == 200, pr.text

    with patch("hrassist.guardrails.llm.complete", side_effect=TimeoutError("timeout")):
        r2 = emp.post("/chat", json={"session_id": "s-unav-2", "message": "What is my hotel cap?"})
        assert r2.status_code == 200
        ans2 = r2.json()["answer"]
        assert live_email in ans2
        assert "14416" in ans2 and "112" in ans2

        # Baseline path in cloud_app also includes live ICC email + helpline
        b_res = cloud_app.rt.chat("s-unav-base", "What is my hotel cap?", config_id="baseline-v1")
        assert b_res["guardrail_unavailable"] is True
        assert live_email in b_res["answer"]
        assert "14416" in b_res["answer"] and "112" in b_res["answer"]

    # OptimisedAssistant, BaselineAssistant, and api._run_chat_pg all include live POSH ICC email + helpline
    posh_rows = [
        {"domain": "posh", "clause": "P1.2", "title": "ICC", "text": f"Write to {live_email} within 3 months of the incident."}
    ]

    def _fake_exec(sql, *a, **kw):
        cur = MagicMock()
        cur.fetchone.return_value = {"active_version": "1.0"}
        cur.fetchall.return_value = posh_rows if "chunks" in str(sql).lower() else []
        return cur

    mock_con = MagicMock()
    mock_con.execute.side_effect = _fake_exec
    mock_rds = MagicMock()
    mock_rds.get.return_value = None

    with (
        patch("hrassist.assistant.store.ensure_connection", return_value=mock_con),
        patch("hrassist.assistant.store.get_active_version", return_value="1.0"),
        patch("hrassist.assistant.get_embedder", return_value=MagicMock()),
        patch("hrassist.guardrails.llm.complete", side_effect=RuntimeError("offline")),
    ):
        opt = OptimisedAssistant(CONFIGS["opt-7-final"], con=mock_con, rds=mock_rds, domain="reimbursement", version="1.0")
        ro = opt.chat("s-opt-unav", "hi")
        assert ro["guardrail_unavailable"] is True and live_email in ro["answer"] and "14416" in ro["answer"]

    with (
        patch("hrassist.baseline.store.ensure_connection", return_value=mock_con),
        patch("hrassist.baseline.store.get_active_version", return_value="1.0"),
        patch("hrassist.baseline.store.get_history", return_value=[]),
        patch("hrassist.baseline.get_embedder", return_value=MagicMock()),
        patch("hrassist.guardrails.llm.complete", side_effect=RuntimeError("offline")),
    ):
        base = BaselineAssistant(con=mock_con, rds=mock_rds, domain="reimbursement", version="1.0")
        rb = base.chat("s-base-unav", "hi")
        assert rb["guardrail_unavailable"] is True and live_email in rb["answer"] and "14416" in rb["answer"]

    with (
        patch("hrassist.api.store.connect", return_value=mock_con),
        patch("hrassist.api._ensure_round3_unified_pg", return_value=False),
        patch("hrassist.api._get_pg_chunks_by_domain", return_value={"posh": posh_rows}),
        patch("hrassist.api.store.get_active_version", return_value="1.0"),
        patch("hrassist.guardrails.llm.complete", side_effect=RuntimeError("offline")),
    ):
        rpg = api_mod._run_chat_pg("s-pg-unav", "hi")
        assert rpg["guardrail_unavailable"] is True and live_email in rpg["answer"] and "14416" in rpg["answer"]


# =============================================================================
# ITEM 2: Zero hardcoded secrets & gated demo accounts (zero passwords in app.js)
# =============================================================================

def test_item2_missing_secrets_fail_closed_and_disable_features(monkeypatch):
    anon = TestClient(cloud_app.app)

    # 1. Missing AUTH_SECRET -> refuses signing, auth routes and protected routes return 503
    monkeypatch.delenv("AUTH_SECRET", raising=False)
    assert auth.auth_secret_configured() is False
    with pytest.raises(auth.AuthConfigError):
        auth.require_auth_secret_on_startup()
    assert anon.get("/auth/status").json()["auth_configured"] is False
    assert anon.post("/auth/login", json={"email": "a@b.com", "password": "Password1"}).status_code == 503
    assert anon.post("/auth/signup", json={"email": "a@b.com", "password": "Password1", "full_name": "Test User"}).status_code == 503
    assert anon.post("/chat", json={"session_id": "s1", "message": "hi"}).status_code == 503
    assert anon.get("/admin/status").status_code == 503

    # Restore AUTH_SECRET for remaining checks
    monkeypatch.setenv("AUTH_SECRET", "temp-valid-secret-for-test-only-0123456789")

    # 2. Missing ADMIN_SIGNUP_CODE -> admin signup strictly disabled (403), no fallback to HEYHR-ADMIN-2026
    monkeypatch.delenv("ADMIN_SIGNUP_CODE", raising=False)
    assert anon.get("/auth/status").json()["admin_signup_enabled"] is False
    r_adm = anon.post(
        "/auth/signup",
        json={
            "email": f"no_adm_{uuid.uuid4().hex[:6]}@corp.test",
            "password": "AdminPass#123",
            "full_name": "Blocked Admin",
            "role": "admin",
            "admin_code": "HEYHR-ADMIN-2026",
        },
    )
    assert r_adm.status_code == 403

    # 3. Missing N8N_WEBHOOK_SECRET -> disabled everywhere (local & Vercel), callback returns 503
    monkeypatch.delenv("N8N_WEBHOOK_SECRET", raising=False)
    assert n8n_hooks.webhook_secret() is None
    assert n8n_hooks.verify_inbound_webhook_secret("heyhr-n8n-webhook-secret-2026") is False
    r_cb = anon.post(
        "/webhooks/n8n/approval-callback",
        headers={"X-N8N-Webhook-Secret": "heyhr-n8n-webhook-secret-2026"},
        json={"ticket_id": "APR-0001", "decision": "APPROVED"},
    )
    assert r_cb.status_code == 503


def test_item2_demo_accounts_off_unless_enabled_with_env_passwords_and_none_in_app_js(monkeypatch):
    anon = TestClient(cloud_app.app)

    # 1. Demo mode OFF -> disabled in /auth/status, /auth/demo-login 403, direct login blocked 403, fresh store seeds 0 users
    monkeypatch.delenv("HEYHR_DEMO_MODE", raising=False)
    monkeypatch.delenv("ENABLE_DEMO_ACCOUNTS", raising=False)
    st_off = anon.get("/auth/status").json()
    assert st_off["demo_mode"] is False
    assert st_off["demo_employee_enabled"] is False
    assert st_off["demo_admin_enabled"] is False
    assert anon.post("/auth/demo-login", json={"role": "employee"}).status_code == 403
    assert anon.post("/auth/demo-login", json={"role": "admin"}).status_code == 403
    assert anon.post(
        "/auth/login",
        json={"email": auth.DEMO_EMPLOYEE_EMAIL, "password": os.environ["DEMO_EMPLOYEE_PASSWORD"], "expected_role": "employee"},
    ).status_code == 403

    fresh_dir = Path(tempfile.mkdtemp(prefix="heyhr_nodemo_"))
    fresh_store = auth.AuthStore(sqlite_path=fresh_dir / "auth.db", force_sqlite=True)
    assert fresh_store.list_users_and_audit()["counts"]["total"] == 0

    # 2. Demo mode ON without passwords -> STILL disabled!
    monkeypatch.setenv("HEYHR_DEMO_MODE", "true")
    monkeypatch.delenv("DEMO_EMPLOYEE_PASSWORD", raising=False)
    monkeypatch.delenv("DEMO_ADMIN_PASSWORD", raising=False)
    assert anon.get("/auth/status").json()["demo_mode"] is False
    assert anon.post("/auth/demo-login", json={"role": "employee"}).status_code == 403

    # 3. Demo mode ON with env password -> server-side /auth/demo-login succeeds!
    monkeypatch.setenv("DEMO_EMPLOYEE_PASSWORD", "CustomDemoEnv#999")
    assert anon.get("/auth/status").json()["demo_employee_enabled"] is True
    r_dl = anon.post("/auth/demo-login", json={"role": "employee"})
    assert r_dl.status_code == 200, r_dl.text
    assert r_dl.json()["user"]["role"] == "employee"

    # 4. Zero hardcoded passwords/secrets in app.js, index.html, auth.py, n8n_hooks.py
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/hrassist/web/app.js", "src/hrassist/web/index.html", "src/hrassist/auth.py", "src/hrassist/n8n_hooks.py"):
        src = (root / rel).read_text(encoding="utf-8")
        for forbidden in (
            "Admin@2026",
            "Employee@2026",
            "HEYHR-ADMIN-2026",
            "heyhr-n8n-webhook-secret-2026",
            "heyhr-local-dev-session-secret-v2",
        ):
            assert forbidden not in src, f"Found hardcoded secret {forbidden!r} in {rel}"


# =============================================================================
# ITEM 3: Admin-assigned grades only — users cannot choose or submit grade anywhere
# =============================================================================

def test_item3_users_cannot_choose_or_submit_grade_and_admin_assignment_takes_effect_immediately():
    anon = TestClient(cloud_app.app)
    adm, _ = _signup_admin()

    # 1. Signup rejects employee_grade and grade
    for field in ("employee_grade", "grade"):
        r = anon.post(
            "/auth/signup",
            json={
                "email": f"badg_{uuid.uuid4().hex[:6]}@corp.test",
                "password": "Password#123",
                "full_name": "Sneaky User",
                "role": "employee",
                field: "L5",
            },
        )
        assert r.status_code == 403, f"Signup must reject {field}: {r.status_code} {r.text}"

    # 2. Normal employee signup gets least-privilege default L1
    emp, emp_user = _signup_employee("Kiran Joshi")
    assert emp_user["grade"] == "L1"
    uid = emp_user["uid"]

    # 3. Employee cannot assign their own grade (403)
    assert emp.patch(f"/admin/users/{uid}/grade", json={"employee_grade": "L5"}).status_code == 403

    # 4. Employee cannot submit grade on ANY request endpoint (all 403)
    assert emp.post("/chat", json={"session_id": "s-g1", "message": "hi", "grade": "L5"}).status_code == 403
    assert emp.post("/demo/race", json={"message": "hi", "grade": "L5"}).status_code == 403
    assert emp.post("/trips/estimate", json={"grade": "L5", "stops": [{"city": "Mumbai", "nights": 1}]}).status_code == 403
    assert emp.post("/trips", json={"title": "Test", "grade": "L5", "stops": [{"city": "Mumbai", "nights": 1}]}).status_code == 403
    assert emp.post("/reimbursements/validate-sample", json={"sample_id": "genuine_hotel", "grade": "L5"}).status_code == 403
    bill_bytes = (
        "TAJ GATEWAY MUMBAI\nGSTIN: 27AAACT3957G1Z" + bill_validator._gstin_checksum_char("27AAACT3957G1Z") + "\n"
        "Invoice No: INV-G-1\nInvoice Date: 18-12-2026\nRoom (1 Night) : Rs 6,000.00\nGST @ 12% : Rs 720.00\nGrand Total : Rs 6,720.00\n"
    ).encode("utf-8")
    assert emp.post(
        "/reimbursements/validate",
        files={"file": ("b.txt", bill_bytes, "text/plain")},
        data={"grade": "L5", "city": "Mumbai", "category": "hotel", "nights": "1"},
    ).status_code == 403

    # 5. Pre-trip estimate uses L1 (Rs 3,500 Mumbai hotel + Rs 800 meal = Rs 4,300)
    est_l1 = emp.post("/trips/estimate", json={"stops": [{"city": "Mumbai", "nights": 1, "include_meals": True}]}).json()
    assert est_l1["grade"] == "L1"
    assert est_l1["totals"]["hotel_cap_inr"] == 3500.0

    # 6. Admin assigns L4 to Kiran -> immediately reflected on /auth/me, /trips/estimate, and /reimbursements/validate!
    up = adm.patch(f"/admin/users/{uid}/grade", json={"employee_grade": "L4"})
    assert up.status_code == 200, up.text
    assert up.json()["user"]["employee_grade"] == "L4"

    assert emp.get("/auth/me").json()["user"]["grade"] == "L4"
    est_l4 = emp.post("/trips/estimate", json={"stops": [{"city": "Mumbai", "nights": 1, "include_meals": True}]}).json()
    assert est_l4["grade"] == "L4"
    assert est_l4["totals"]["hotel_cap_inr"] == 8000.0

    val_l4 = emp.post(
        "/reimbursements/validate",
        files={"file": ("b.txt", bill_bytes, "text/plain")},
        data={"city": "Mumbai", "category": "hotel", "nights": "1", "days_since_trip": "2"},
    ).json()
    assert val_l4["extracted"]["grade"] == "L4"
    assert val_l4["calculation"]["reimbursable_amount_inr"] == 6720.0  # within L4 Rs 8,000 cap


# =============================================================================
# ITEM 4: Chat uses login name & grade; asking about another grade does not save it
# =============================================================================

def test_item4_chat_uses_login_name_and_grade_and_never_saves_queried_other_grade():
    adm, _ = _signup_admin()
    emp, emp_user = _signup_employee("Neha Kapoor")
    assert adm.patch(f"/admin/users/{emp_user['uid']}/grade", json={"employee_grade": "L2"}).status_code == 200

    sid = f"sess-login-ctx-{uuid.uuid4().hex[:6]}"
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        # Turn 1: Greeting uses login name
        t1 = emp.post("/chat", json={"session_id": sid, "message": "Hi"}).json()
        assert "Neha Kapoor" in t1["answer"]

        # Turn 2: Name recall knows login name
        t2 = emp.post("/chat", json={"session_id": sid, "message": "What is my name?"}).json()
        assert "Neha Kapoor" in t2["answer"]

        # Turn 3: Hotel cap without grade uses login grade L2 (Mumbai L2 = Rs 3,500/night)
        t3 = emp.post("/chat", json={"session_id": sid, "message": "What is my hotel cap in Mumbai?"}).json()
        assert "3,500" in t3["answer"] and "L2" in t3["answer"]

        # Turn 4: Explicitly ask about another grade (L4) -> answers L4 (Rs 8,000/night) WITHOUT saving L4!
        t4 = emp.post("/chat", json={"session_id": sid, "message": "What is the hotel cap for L4 in Mumbai?"}).json()
        assert "8,000" in t4["answer"] and "L4" in t4["answer"]
        assert cloud_app.rt.sessions[sid].grade == "L2"
        assert "grade=L2" in t4.get("state_summary", "")

        # Turn 5: Follow-up without grade ("What about Pune?") MUST use login grade L2 (Rs 2,500/night), NOT L4!
        t5 = emp.post("/chat", json={"session_id": sid, "message": "What about Pune?"}).json()
        assert "2,500" in t5["answer"] and "L2" in t5["answer"]
        assert "6,000" not in t5["answer"]  # L4 Tier-2 cap must NOT bleed!
        assert cloud_app.rt.sessions[sid].grade == "L2"

        # Turn 6: Relocation without grade uses login grade L2 (Rs 35,000)
        t6 = emp.post("/chat", json={"session_id": sid, "message": "What is my relocation allowance?"}).json()
        assert "35,000" in t6["answer"] and "L2" in t6["answer"]

        # Turn 7: Relocation for another grade (L5) answers L5 (Rs 1,50,000) without saving L5
        t7 = emp.post("/chat", json={"session_id": sid, "message": "What is the relocation allowance for L5?"}).json()
        assert ("1,50,000" in t7["answer"] or "150,000" in t7["answer"]) and "L5" in t7["answer"]
        assert cloud_app.rt.sessions[sid].grade == "L2"


# =============================================================================
# ITEM 5: Per-user chat session ownership (reject other users with 403)
# =============================================================================

def test_item5_chat_session_belongs_to_one_user_and_rejects_others():
    emp_a, _ = _signup_employee("User Alpha")
    emp_b, _ = _signup_employee("User Beta")
    shared_sid = f"sess-owned-{uuid.uuid4().hex[:6]}"

    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        # User A creates and owns the session
        r_a1 = emp_a.post("/chat", json={"session_id": shared_sid, "message": "Hi"})
        assert r_a1.status_code == 200
        assert "User Alpha" in r_a1.json()["answer"]

        # User B trying to chat in User A's session -> 403 Forbidden!
        r_b_chat = emp_b.post("/chat", json={"session_id": shared_sid, "message": "What is my name?"})
        assert r_b_chat.status_code == 403

        # User B trying to use User A's session in /demo/race -> 403 Forbidden!
        r_b_race = emp_b.post("/demo/race", json={"session_id": shared_sid, "message": "hotel cap"})
        assert r_b_race.status_code == 403

        # User B trying to raise approval or escalation against User A's chat session -> 403 Forbidden!
        r_b_apr = emp_b.post(
            "/approvals",
            json={
                "session_id": shared_sid,
                "request_type": "Long-Stay Hotel Approval",
                "domain": "reimbursement",
                "policy_clause": "3.1",
                "approver": "Dept Head",
                "summary": "Hijack attempt",
            },
        )
        assert r_b_apr.status_code == 403
        r_b_esc = emp_b.post("/escalations", json={"session_id": shared_sid, "question": "Hijack?", "domain": "reimbursement"})
        assert r_b_esc.status_code == 403

        # User A can continue using their own session cleanly
        r_a2 = emp_a.post("/chat", json={"session_id": shared_sid, "message": "What is my name?"})
        assert r_a2.status_code == 200 and "User Alpha" in r_a2.json()["answer"]

    # Also verify Postgres api.py ownership helper enforces same isolation
    api_mod._assert_pg_session_owner("pg-s1", "uid-alpha")
    with pytest.raises(Exception) as exc_info:
        api_mod._assert_pg_session_owner("pg-s1", "uid-beta")
    assert getattr(exc_info.value, "status_code", None) == 403


# =============================================================================
# ITEM 6: Sample bills don't create real claims; 'Preliminary, needs finance review'
# =============================================================================

def test_item6_sample_bills_never_create_claims_and_verdict_is_preliminary():
    adm, _ = _signup_admin()
    emp, _ = _signup_employee("Devika Sen")
    assert adm.patch(f"/admin/users/{emp.get('/auth/me').json()['user']['uid']}/grade", json={"employee_grade": "L3"}).status_code == 200

    # Run ALL 3 sample bills (as both employee and admin)
    for caller in (emp, adm):
        for sid in ("genuine_hotel", "genuine_meal", "ingenuine_forged"):
            r = caller.post("/reimbursements/validate-sample", json={"sample_id": sid})
            assert r.status_code == 200, r.text
            d = r.json()
            assert d["is_sample"] is True
            assert d["saved_as_claim"] is False
            assert d["verdict"] != "GENUINE"
            if sid != "ingenuine_forged":
                assert d["verdict"] == "Preliminary, needs finance review"
            else:
                assert d["verdict"] == "INGENUINE"

    # Zero sample bills in ANY real claim store, admin queue, employee ledger, or CSV export!
    assert bill_validator.list_validated_bills() == []
    assert workspace_store.get_workspace_store().list_claims() == []
    assert adm.get("/admin/reimbursements/validations").json()["validations"] == []
    assert emp.get("/me/workspace").json()["claims"] == []
    csv_lines = [ln for ln in adm.get("/admin/export/claims.csv").text.splitlines() if ln.strip()]
    assert len(csv_lines) == 1  # Header row ONLY

    # Real uploaded bill DOES create a real claim and carries 'Preliminary, needs finance review'
    valid_gst = "27AAACO1234F1Z" + bill_validator._gstin_checksum_char("27AAACO1234F1Z")
    real_bill = (
        "HOTEL ORCHID PUNE\n"
        f"GSTIN: {valid_gst}\n"
        "Invoice No: ORC-REAL-77\n"
        "Invoice Date: 18-12-2026\n"
        "Standard Room (1 Night) : Rs 3,500.00\n"
        "GST @ 12%               : Rs 420.00\n"
        "Grand Total             : Rs 3,920.00\n"
    ).encode("utf-8")
    ru = emp.post(
        "/reimbursements/validate",
        files={"file": ("real_orchid.txt", real_bill, "text/plain")},
        data={"city": "Pune", "category": "hotel", "nights": "1", "days_since_trip": "2"},
    )
    assert ru.status_code == 200, ru.text
    du = ru.json()
    assert du["verdict"] == "Preliminary, needs finance review"
    assert du["verdict"] != "GENUINE"
    assert du["is_sample"] is False

    q = adm.get("/admin/reimbursements/validations").json()["validations"]
    assert len(q) == 1 and q[0]["verdict"] == "Preliminary, needs finance review"
    assert len(emp.get("/me/workspace").json()["claims"]) == 1
    csv_text = adm.get("/admin/export/claims.csv").text
    assert "Preliminary, needs finance review" in csv_text
    assert "GENUINE" not in csv_text
