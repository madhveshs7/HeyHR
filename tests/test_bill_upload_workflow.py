"""Tests for Bill vs. Random Image Validation, Silent Employee Upload, and HR Admin Per-Employee Spaces."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from hrassist import auth, bill_validator, cloud_app, neon_persistence, workspace_store

# Minimal valid 1x1 PNG header + payload (>= 64 bytes)
FAKE_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
    + b"\x00" * 32
)


def _valid_mh_gstin() -> str:
    prefix = "27AAACT3957G1Z"
    return prefix + bill_validator._gstin_checksum_char(prefix)


def _setup_isolated_app(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "bill-workflow-test-secret")
    monkeypatch.setenv("ADMIN_SIGNUP_CODE", "BILL-ADM-99")
    auth_store = auth.AuthStore(sqlite_path=tmp_path / "auth.db", force_sqlite=True)
    ws_store = workspace_store.WorkspaceStore(sqlite_path=tmp_path / "ws.db", force_sqlite=True)
    db_store = neon_persistence.NeonPersistenceStore(sqlite_path=tmp_path / "persist.db", force_sqlite=True)
    monkeypatch.setattr(auth, "_default_auth_store", auth_store)
    monkeypatch.setattr(workspace_store, "_default_workspace_store", ws_store)
    bill_validator.clear_validated_bills()
    bill_validator._SEEN_BILLS.clear()
    orig_rt = cloud_app.rt
    cloud_app.rt = cloud_app.CloudRuntime(db_store=db_store)
    return orig_rt, auth_store, ws_store


def _signup_client(email: str, name: str, role: str = "employee", dept: str = "Engineering") -> tuple[TestClient, dict]:
    c = TestClient(cloud_app.app, raise_server_exceptions=False)
    payload = {
        "email": email,
        "password": "StrongPassword#2026",
        "full_name": name,
        "role": role,
        "department": dept,
    }
    if role == "admin":
        payload["admin_code"] = "BILL-ADM-99"
    r = c.post("/auth/signup", json=payload)
    assert r.status_code == 200, r.text
    return c, r.json()["user"]


def test_random_image_and_non_bill_documents_are_rejected_and_not_saved(tmp_path: Path, monkeypatch):
    orig_rt, _, _ = _setup_isolated_app(tmp_path, monkeypatch)
    try:
        adm, _ = _signup_client("hr@billtest.co", "HR Admin", role="admin", dept="HR")
        emp, _ = _signup_client("ananya@billtest.co", "Ananya Rao", role="employee", dept="Sales")

        # 1. Random selfie PNG classified by Vision as is_bill_or_receipt=False -> 400!
        with patch.object(
            bill_validator,
            "_extract_image_via_groq_vision",
            return_value={
                "is_bill_or_receipt": False,
                "document_type": "selfie",
                "vendor_name": None,
                "invoice_number": None,
                "invoice_date": None,
                "gstin": None,
                "category": "other",
                "nights": None,
                "line_items": [],
                "tax_total": 0.0,
                "grand_total": 0.0,
                "visual_tampering_detected": False,
                "visual_tampering_reason": None,
            },
        ):
            r_selfie = emp.post(
                "/reimbursements/validate",
                files={"file": ("vacation_selfie.png", FAKE_PNG_BYTES, "image/png")},
                data={"city": "Mumbai"},
            )
            assert r_selfie.status_code == 400, r_selfie.text
            assert "does not appear to be a bill" in r_selfie.json()["detail"].lower()

        # 2. Fake/corrupt bytes renamed to .jpg -> 400!
        r_corrupt = emp.post(
            "/reimbursements/validate",
            files={"file": ("random.jpg", b"not actually a jpeg image at all", "image/jpeg")},
            data={"city": "Mumbai"},
        )
        assert r_corrupt.status_code == 400

        # 3. Valid PNG when Vision APIs are unavailable -> 400 (never blindly accepts random images)
        with patch.object(bill_validator, "_extract_image_via_groq_vision", return_value=None), patch.object(
            bill_validator, "_extract_image_via_gemini_vision", return_value=None
        ):
            r_no_vis = emp.post(
                "/reimbursements/validate",
                files={"file": ("unverified.png", FAKE_PNG_BYTES, "image/png")},
                data={"city": "Mumbai"},
            )
            assert r_no_vis.status_code == 400

        # 4. Random non-bill text file -> 400!
        r_txt = emp.post(
            "/reimbursements/validate",
            files={"file": ("notes.txt", b"Meeting notes from Monday standup: finish slides and deck.", "text/plain")},
            data={"city": "Mumbai"},
        )
        assert r_txt.status_code == 400

        # Confirm NOTHING was saved to employee ledger or HR admin spaces
        assert emp.get("/me/workspace").json()["claims"] == []
        adm_res = adm.get("/admin/reimbursements/validations").json()
        assert adm_res["validations"] == []
        assert adm_res["employee_spaces"] == []
    finally:
        cloud_app.rt = orig_rt


def test_valid_bill_uploads_group_into_per_employee_hr_admin_spaces(tmp_path: Path, monkeypatch):
    orig_rt, _, _ = _setup_isolated_app(tmp_path, monkeypatch)
    try:
        adm, _ = _signup_client("hr2@billtest.co", "HR Admin", role="admin", dept="HR")
        emp1, u1 = _signup_client("rohan@billtest.co", "Rohan Mehta", role="employee", dept="Engineering")
        emp2, u2 = _signup_client("meera@billtest.co", "Meera Nair", role="employee", dept="Product")

        # Assign grades via admin
        assert adm.patch(f"/admin/users/{u1['uid']}/grade", json={"employee_grade": "L3"}).status_code == 200
        assert adm.patch(f"/admin/users/{u2['uid']}/grade", json={"employee_grade": "L4"}).status_code == 200

        gst = _valid_mh_gstin()
        inv_date = (date.today() - timedelta(days=2)).isoformat()

        # 1. Rohan uploads a valid bill image (verified by Vision as is_bill_or_receipt=True)
        with patch.object(
            bill_validator,
            "_extract_image_via_groq_vision",
            return_value={
                "is_bill_or_receipt": True,
                "document_type": "hotel_bill",
                "vendor_name": "Taj Lands End Mumbai",
                "invoice_number": "TAJ-IMG-901",
                "invoice_date": inv_date,
                "gstin": gst,
                "city": "Mumbai",
                "category": "hotel",
                "nights": 1,
                "line_items": [{"description": "Deluxe Room (1 Night)", "amount": 4500.0}],
                "tax_total": 540.0,
                "grand_total": 5040.0,
                "visual_tampering_detected": False,
                "visual_tampering_reason": None,
            },
        ):
            r1 = emp1.post(
                "/reimbursements/validate",
                files={"file": ("taj_receipt.png", FAKE_PNG_BYTES, "image/png")},
                data={"city": "Mumbai"},
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["bill_uploaded"] is True
            assert d1["is_bill_or_receipt"] is True
            assert d1["employee_message"] == "Bill uploaded."

        # 2. Meera uploads a valid text bill
        bill2 = (
            f"OBEROI MUMBAI\nGSTIN: {gst}\nInvoice No: OBR-2026-441\nInvoice Date: {inv_date}\n"
            "Business Lunch : Rs 1,200.00\nGST @ 5% : Rs 60.00\nGrand Total : Rs 1,260.00\n"
        ).encode("utf-8")
        r2 = emp2.post(
            "/reimbursements/validate",
            files={"file": ("oberoi_lunch.txt", bill2, "text/plain")},
            data={"city": "Mumbai", "category": "meals"},
        )
        assert r2.status_code == 200, r2.text

        # 3. Admin uploads a second bill on behalf of Rohan -> MUST land in Rohan's space (not Admin's!)
        bill3 = (
            f"UBER INDIA\nGSTIN: {gst}\nInvoice No: UBR-2026-882\nInvoice Date: {inv_date}\n"
            "Airport Transfer Cab : Rs 850.00\nGST @ 5% : Rs 42.50\nGrand Total : Rs 892.50\n"
        ).encode("utf-8")
        r3 = adm.post(
            "/reimbursements/validate",
            files={"file": ("uber_airport.txt", bill3, "text/plain")},
            data={"city": "Mumbai", "category": "conveyance", "employee_id": u1["uid"]},
        )
        assert r3.status_code == 200, r3.text

        # 4. HR Admin sees two distinct employee spaces: Rohan (2 bills) & Meera (1 bill)
        adm_res = adm.get("/admin/reimbursements/validations")
        assert adm_res.status_code == 200
        spaces = {s["user_email"]: s for s in adm_res.json()["employee_spaces"]}
        assert set(spaces.keys()) == {"rohan@billtest.co", "meera@billtest.co"}

        rohan_sp = spaces["rohan@billtest.co"]
        assert rohan_sp["user_name"] == "Rohan Mehta"
        assert rohan_sp["employee_grade"] == "L3"
        assert rohan_sp["department"] == "Engineering"
        assert rohan_sp["bill_count"] == 2
        assert {b["filename"] for b in rohan_sp["bills"]} == {"taj_receipt.png", "uber_airport.txt"}

        meera_sp = spaces["meera@billtest.co"]
        assert meera_sp["user_name"] == "Meera Nair"
        assert meera_sp["employee_grade"] == "L4"
        assert meera_sp["bill_count"] == 1
        assert meera_sp["bills"][0]["filename"] == "oberoi_lunch.txt"

        # 5. Each employee sees only their own uploaded bills in /me/workspace
        assert len(emp1.get("/me/workspace").json()["claims"]) == 2
        assert len(emp2.get("/me/workspace").json()["claims"]) == 1
    finally:
        cloud_app.rt = orig_rt
