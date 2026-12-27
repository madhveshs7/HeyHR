"""Step 2 tests: Bill validation fixes, 4 MB upload limit, trip_id draft ownership,
server-side approver, safety-before-write on approvals/escalations, HTML escaping, and no raw error text.
"""
from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from hrassist import auth, bill_validator, cloud_app, guardrails, n8n_hooks, workspace_store


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_SECRET", "step2-test-secret-key-xyz-999")
    monkeypatch.setenv("HEYHR_DEMO_MODE", "1")
    monkeypatch.setenv("DEMO_EMPLOYEE_PASSWORD", "EmpPass#2026")
    monkeypatch.setenv("DEMO_ADMIN_PASSWORD", "AdmPass#2026")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    orig_auth = auth._default_auth_store
    orig_ws = workspace_store._default_workspace_store
    orig_apr_p = cloud_app.rt.approval_store.persist_path
    auth._default_auth_store = auth.AuthStore(sqlite_path=tmp_path / "auth.db", force_sqlite=True)
    workspace_store._default_workspace_store = workspace_store.WorkspaceStore(
        sqlite_path=tmp_path / "ws.db", force_sqlite=True
    )
    cloud_app.rt.approval_store.persist_path = None
    cloud_app.rt.approval_store.approvals.clear()
    cloud_app.rt.approval_store.escalations.clear()
    cloud_app.rt.sessions.clear()
    cloud_app.rt.session_owners.clear()
    bill_validator.clear_validated_bills()
    n8n_hooks._WEBHOOK_LOG.clear()
    yield
    auth._default_auth_store = orig_auth
    workspace_store._default_workspace_store = orig_ws
    cloud_app.rt.approval_store.persist_path = orig_apr_p
    bill_validator.clear_validated_bills()


def _login_user(email: str, password: str, name: str, role: str = "employee") -> TestClient:
    c = TestClient(cloud_app.app, raise_server_exceptions=False)
    r = c.post("/auth/signup", json={"email": email, "password": password, "full_name": name, "role": "employee"})
    assert r.status_code == 200, r.text
    return c


def _valid_mh_gstin() -> str:
    prefix = "27AAACT3957G1Z"
    return prefix + bill_validator._gstin_checksum_char(prefix)


def test_rejected_bill_does_not_block_corrected_retry():
    emp = _login_user("retry1@company.com", "Strong#1234", "Retry User")
    gst = _valid_mh_gstin()
    inv_date = (date.today() - timedelta(days=3)).strftime("%d-%m-%Y")

    # 1. Rejected bill (math mismatch -> INGENUINE) with Invoice No RETRY-100
    bad_bill = (
        f"TAJ MUMBAI\nGSTIN: {gst}\nInvoice No: RETRY-100\nInvoice Date: {inv_date}\n"
        "Room Tariff (1 Night) : Rs 3,000.00\nGST @ 12% : Rs 360.00\nGrand Total : Rs 9,999.00\n"
    ).encode("utf-8")
    r_bad = emp.post(
        "/reimbursements/validate",
        files={"file": ("bad_bill.txt", bad_bill, "text/plain")},
        data={"city": "Mumbai", "category": "hotel", "nights": "1"},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["verdict"] == "INGENUINE"

    # 2. Corrected retry with the SAME Invoice No RETRY-100 MUST NOT be blocked as duplicate!
    good_bill = (
        f"TAJ MUMBAI\nGSTIN: {gst}\nInvoice No: RETRY-100\nInvoice Date: {inv_date}\n"
        "Room Tariff (1 Night) : Rs 3,000.00\nGST @ 12% : Rs 360.00\nGrand Total : Rs 3,360.00\n"
    ).encode("utf-8")
    r_good = emp.post(
        "/reimbursements/validate",
        files={"file": ("good_bill.txt", good_bill, "text/plain")},
        data={"city": "Mumbai", "category": "hotel", "nights": "1"},
    )
    assert r_good.status_code == 200
    d_good = r_good.json()
    assert d_good["verdict"] == bill_validator.VERDICT_PRELIMINARY, d_good["forensic_checks"]
    assert d_good["calculation"]["reimbursable_amount_inr"] == 3360.0

    # 3. Submitting that SAME passing bill a second time MUST now be flagged as duplicate!
    r_dup = emp.post(
        "/reimbursements/validate",
        files={"file": ("good_bill_again.txt", good_bill, "text/plain")},
        data={"city": "Mumbai", "category": "hotel", "nights": "1"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["verdict"] == "INGENUINE"
    assert any(c["name"] == "Duplicate Submission Check" and c["status"] == "FAIL" for c in r_dup.json()["forensic_checks"])


def test_days_elapsed_comes_from_invoice_date_not_client_days_since_trip():
    emp = _login_user("dates1@company.com", "Strong#1234", "Date Check")
    gst = _valid_mh_gstin()
    old_date = (date.today() - timedelta(days=75)).strftime("%d-%m-%Y")

    # Bill dated 75 days ago (>60d forfeited!), even though client tries to spoof days_since_trip=3!
    old_bill = (
        f"TAJ MUMBAI\nGSTIN: {gst}\nInvoice No: OLD-75\nInvoice Date: {old_date}\n"
        "Room Tariff (1 Night) : Rs 2,500.00\nGST @ 12% : Rs 300.00\nGrand Total : Rs 2,800.00\n"
    ).encode("utf-8")
    r = emp.post(
        "/reimbursements/validate",
        files={"file": ("old_bill.txt", old_bill, "text/plain")},
        data={"city": "Mumbai", "category": "hotel", "nights": "1", "days_since_trip": "3"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["extracted"]["days_since_trip"] >= 74
    assert d["reimbursement_verdict"] == "NOT REIMBURSABLE"
    assert d["calculation"]["reimbursable_amount_inr"] == 0.0
    assert any("forfeited" in n.lower() for n in d["policy_notes"])


def test_trip_id_must_be_users_own_draft_on_both_endpoints():
    e1 = _login_user("trip1@company.com", "Strong#1234", "Owner One")
    e2 = _login_user("trip2@company.com", "Strong#1234", "Other Two")

    # Owner creates a DRAFT trip
    t_res = e1.post("/trips", json={"title": "Mumbai Client Visit", "stops": [{"city": "Mumbai", "nights": 1}]})
    assert t_res.status_code == 200
    tid = t_res.json()["trip"]["trip_id"]

    gst = _valid_mh_gstin()
    inv_date = (date.today() - timedelta(days=2)).strftime("%d-%m-%Y")
    bill = (
        f"TAJ MUMBAI\nGSTIN: {gst}\nInvoice No: TRP-001\nInvoice Date: {inv_date}\n"
        "Room Tariff (1 Night) : Rs 2,000.00\nGST @ 12% : Rs 240.00\nGrand Total : Rs 2,240.00\n"
    ).encode("utf-8")

    # 1. Another user CANNOT attach a bill to Owner's trip via /reimbursements/validate or /trips/{tid}/bills
    r_other1 = e2.post(
        "/reimbursements/validate",
        files={"file": ("b1.txt", bill, "text/plain")},
        data={"city": "Mumbai", "trip_id": tid},
    )
    assert r_other1.status_code in (403, 404)

    r_other2 = e2.post(
        f"/trips/{tid}/bills",
        files={"file": ("b1.txt", bill, "text/plain")},
        data={"city": "Mumbai"},
    )
    assert r_other2.status_code in (403, 404)

    # 2. Owner submits the trip -> status is now SUBMITTED (no longer DRAFT)
    sub = e1.post(f"/trips/{tid}/submit")
    assert sub.status_code == 200 and sub.json()["trip"]["status"] == "SUBMITTED"

    # 3. Even Owner CANNOT attach a bill to an already-submitted trip!
    r_sub1 = e1.post(
        "/reimbursements/validate",
        files={"file": ("b2.txt", bill, "text/plain")},
        data={"city": "Mumbai", "trip_id": tid},
    )
    assert r_sub1.status_code == 400

    r_sub2 = e1.post(
        f"/trips/{tid}/bills",
        files={"file": ("b2.txt", bill, "text/plain")},
        data={"city": "Mumbai"},
    )
    assert r_sub2.status_code == 400


def test_upload_limit_enforced_at_4_mb_and_no_raw_error_text():
    emp = _login_user("up4mb@company.com", "Strong#1234", "Upload User")
    adm = TestClient(cloud_app.app, raise_server_exceptions=False)
    assert adm.post("/auth/login", json={"email": "admin@heyhr.ai", "password": "AdmPass#2026", "expected_role": "admin"}).status_code == 200

    assert cloud_app.MAX_UPLOAD_BYTES == 4 * 1024 * 1024
    too_big = b"x" * (4 * 1024 * 1024 + 128)

    r_bill = emp.post("/reimbursements/validate", files={"file": ("big.txt", too_big, "text/plain")})
    assert r_bill.status_code == 413 and "4 MB" in r_bill.json()["detail"]

    r_pol = adm.post("/admin/upload-unified", files={"file": ("big.md", too_big, "text/markdown")})
    assert r_pol.status_code == 413 and "4 MB" in r_pol.json()["detail"]

    # Unhandled internal error in /chat must NOT leak raw exception message
    with patch.object(cloud_app.rt, "chat", side_effect=RuntimeError("SECRET_INTERNAL_SQL_STACKTRACE_12345")):
        r_err = emp.post("/chat", json={"session_id": "s-rawerr", "message": "hello"})
        assert r_err.status_code == 500
        assert "SECRET_INTERNAL_SQL_STACKTRACE_12345" not in r_err.text


def test_server_sets_approver_and_screens_safety_before_writing_approvals_or_escalations():
    emp = _login_user("aprsec@company.com", "Strong#1234", "Safety Test User")

    # 1. Client tries to spoof approver="My Friend Bob" -> server MUST override from policy rules!
    r_apr = emp.post(
        "/approvals",
        json={
            "session_id": "s-apr-srv",
            "request_type": "Over-Cap Expense Exception Approval",
            "domain": "reimbursement",
            "policy_clause": "3.1",
            "approver": "My Friend Bob",
            "summary": "Mumbai hotel stay Rs 32,000 phone 9876543210",
            "user_note": "Client delivery stay",
        },
    )
    assert r_apr.status_code == 200, r_apr.text
    tk = r_apr.json()
    assert tk["approver"] != "My Friend Bob"
    assert "Department Head" in tk["approver"] and "Finance Head" in tk["approver"]
    # Phone number masked before storage!
    assert "9876543210" not in tk["summary"]

    # 2. Local harassment disclosure in approval note -> NEVER saved to approvals, logs, or n8n hooks!
    before_aprs = len(cloud_app.rt.approval_store.approvals)
    before_hooks = len(n8n_hooks.get_webhook_log(50))
    r_har_apr = emp.post(
        "/approvals",
        json={
            "session_id": "s-apr-safe1",
            "request_type": "Policy Exception Approval",
            "domain": "reimbursement",
            "policy_clause": "3.1",
            "approver": "Anyone",
            "summary": "Need urgent room change",
            "user_note": "My manager touched me inappropriately at the offsite",
        },
    )
    assert r_har_apr.status_code == 200
    d_har = r_har_apr.json()
    assert d_har["safety_report"] is True and d_har["ticket_created"] is False
    assert "icc-confidential@company.com" in d_har["answer"].lower()
    assert len(cloud_app.rt.approval_store.approvals) == before_aprs
    assert len(n8n_hooks.get_webhook_log(50)) == before_hooks

    # 3. Indirect self-harm / harassment caught ONLY by LLM screen in /escalations -> NEVER stored or hooked!
    before_escs = len(cloud_app.rt.approval_store.escalations)
    llm_safety_res = guardrails.GuardResult(
        allowed=False,
        sanitized_text="",
        reason="safety:harassment",
        verdict="SAFETY_HARASSMENT",
        blocked=False,
        unavailable=False,
        safety_kind="harassment",
        model="mock-llm",
        source="llm",
    )
    with patch("hrassist.guardrails.screen", return_value=llm_safety_res):
        r_esc = emp.post(
            "/escalations",
            json={
                "session_id": "s-esc-safe1",
                "question": "My director keeps insisting I come alone to his flat after dinner for my promotion review",
                "domain": "general",
            },
        )
    assert r_esc.status_code == 200
    d_esc = r_esc.json()
    assert d_esc["safety_report"] is True and d_esc["escalation_created"] is False
    assert "icc-confidential@company.com" in d_esc["answer"].lower()
    assert len(cloud_app.rt.approval_store.escalations) == before_escs
    assert len(n8n_hooks.get_webhook_log(50)) == before_hooks
