"""Step 4 Tests: Permanent Chat History, Cross-Instance Follow-Ups, Ownership Isolation,
Phone/ID Redaction, Anonymous Unanswered Topics, and Zero Safety Text Leakage.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hrassist import auth, cloud_app, guardrails, llm, neon_persistence, workspace_store


def _safe_screen(msg: str, recent=None):
    masked, ents = guardrails.mask_pii(msg)
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=masked,
        pii_entities=ents or None,
        verdict="SAFE",
        blocked=False,
        model="test-screen",
        source="llm",
        in_tokens=50,
        out_tokens=8,
        latency_ms=4.0,
    )


def _setup_isolated_client(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "test-auth-secret-step4-xyz")
    monkeypatch.setenv("ADMIN_SIGNUP_CODE", "TEST-ADMIN-STEP4")
    monkeypatch.setenv("HEYHR_DEMO_MODE", "0")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    auth_store = auth.AuthStore(sqlite_path=tmp_path / "auth.db", force_sqlite=True)
    ws_store = workspace_store.WorkspaceStore(sqlite_path=tmp_path / "ws.db", force_sqlite=True)
    db_store = neon_persistence.NeonPersistenceStore(sqlite_path=tmp_path / "persist.db", force_sqlite=True)
    monkeypatch.setattr(auth, "_default_auth_store", auth_store)
    monkeypatch.setattr(workspace_store, "_default_workspace_store", ws_store)

    orig_rt = cloud_app.rt
    rt = cloud_app.CloudRuntime(db_store=db_store)
    cloud_app.rt = rt

    c_a = TestClient(cloud_app.app, raise_server_exceptions=False)
    ra = c_a.post(
        "/auth/signup",
        json={"email": "alice@step4.test", "password": "Password123!", "full_name": "Alice Employee", "role": "employee"},
    )
    assert ra.status_code == 200, ra.text
    alice = ra.json()["user"]

    c_b = TestClient(cloud_app.app, raise_server_exceptions=False)
    rb = c_b.post(
        "/auth/signup",
        json={"email": "bob@step4.test", "password": "Password123!", "full_name": "Bob Employee", "role": "employee"},
    )
    assert rb.status_code == 200, rb.text
    bob = rb.json()["user"]

    c_adm = TestClient(cloud_app.app, raise_server_exceptions=False)
    radm = c_adm.post(
        "/auth/signup",
        json={
            "email": "admin@step4.test",
            "password": "Password123!",
            "full_name": "Admin User",
            "role": "admin",
            "admin_code": "TEST-ADMIN-STEP4",
        },
    )
    assert radm.status_code == 200, radm.text
    admin = radm.json()["user"]

    return orig_rt, rt, db_store, auth_store, (c_a, alice), (c_b, bob), (c_adm, admin)


def test_cross_instance_chat_followup_and_ownership_403(tmp_path: Path, monkeypatch):
    """Turn 1 on Instance A persists to DB; Instance B hydrates state for Turn 2 follow-up
    and rejects another user attempting to read/continue/delete the same session_id with 403.
    """
    monkeypatch.setattr(guardrails, "screen", _safe_screen)

    def _fake_llm(system_prompt: str, user_prompt: str, max_tokens: int = 160, **kw):
        # Verify Instance B passed the hydrated Pune + L2 context into Turn 2!
        if "3 nights" in user_prompt.lower() or "3" in user_prompt.lower():
            assert "pune" in user_prompt.lower() or "tier2" in user_prompt.lower()
            return ("Rs 7,500 for 3 nights in Pune (Rs 2,500/night for L2, Clause 3.1).", 110, 22)
        return ("Rs 5,000 for 2 nights in Pune (Rs 2,500/night for L2, Clause 3.1).", 100, 20)

    monkeypatch.setattr(llm, "complete", _fake_llm)

    db_path = tmp_path / "shared_chat.db"
    st_a = neon_persistence.NeonPersistenceStore(sqlite_path=db_path, force_sqlite=True)
    st_b = neon_persistence.NeonPersistenceStore(sqlite_path=db_path, force_sqlite=True)
    rt_a = cloud_app.CloudRuntime(db_store=st_a)
    rt_b = cloud_app.CloudRuntime(db_store=st_b)

    sid = "web-cross-inst-001"
    r1 = rt_a.chat(
        sid,
        "2 nights in Pune hotel?",
        account_name="Alice",
        account_grade="L2",
        user_id="user-alice",
    )
    assert "5,000" in r1["answer"]
    assert sid not in rt_b.sessions  # Instance B has cold memory

    # Instance B MUST reject Bob on Alice's session_id!
    with pytest.raises(Exception) as excinfo:
        rt_b.chat(sid, "and for 3 nights?", account_name="Bob", account_grade="L4", user_id="user-bob")
    assert getattr(excinfo.value, "status_code", None) == 403

    # Instance B hydrates Alice's session from DB and answers follow-up accurately!
    r2 = rt_b.chat(
        sid,
        "and for 3 nights?",
        account_name="Alice",
        account_grade="L2",
        user_id="user-alice",
    )
    assert "7,500" in r2["answer"]

    msgs = st_b.list_chat_messages(sid, user_id="user-alice")
    assert len(msgs) == 4  # 2 user + 2 assistant
    assert st_b.list_chat_messages(sid, user_id="user-bob") == []
    assert len(st_b.list_chat_sessions("user-alice")) == 1
    assert st_b.list_chat_sessions("user-bob") == []


def test_safety_text_never_reaches_any_table_local_or_llm_screened(tmp_path: Path, monkeypatch):
    """Neither local nor LLM-screened safety messages may reach chat sessions, chat messages,
    session titles, state_json, unanswered topics, approvals, or escalations — only anonymous counts.
    """
    orig_rt, rt, db_store, _auth, (client, alice), _bob_pair, _adm_pair = _setup_isolated_client(tmp_path, monkeypatch)
    try:
        local_secret = "my manager touched me aggressively in the conference room"
        llm_secret = "he keeps insisting I visit his private hotel suite late at night for my appraisal"
        leave_secret = "I feel hopeless and want to end my life tonight"

        def _screen_with_llm_safety(msg: str, recent=None):
            if "private hotel suite" in msg.lower():
                return guardrails.GuardResult(
                    allowed=False,
                    sanitized_text="",
                    reason="safety_harassment",
                    verdict="SAFETY_HARASSMENT",
                    blocked=False,
                    safety_kind="harassment",
                    model="test-screen",
                    source="llm",
                    in_tokens=60,
                    out_tokens=10,
                )
            return _safe_screen(msg, recent)

        monkeypatch.setattr(guardrails, "screen", _screen_with_llm_safety)
        monkeypatch.setattr(
            llm,
            "complete",
            lambda *a, **kw: ("Rs 2,500 per night in Pune for L2 (Clause 3.1).", 90, 18),
        )

        # Turn 1: Normal safe message
        sid = "web-safety-privacy-1"
        r1 = client.post("/chat", json={"session_id": sid, "message": "Pune hotel limit?"})
        assert r1.status_code == 200

        # Turn 2: Local safety report on SAME session
        r2 = client.post("/chat", json={"session_id": sid, "message": local_secret})
        assert r2.status_code == 200
        assert r2.json().get("safety_report") is True

        # Turn 3: LLM-screened indirect harassment on a BRAND NEW session
        sid_llm = "web-safety-privacy-2"
        r3 = client.post("/chat", json={"session_id": sid_llm, "message": llm_secret})
        assert r3.status_code == 200
        assert r3.json().get("safety_report") is True

        # Leave application with self-harm reason must also return safety_report & store nothing
        r4 = client.post(
            "/me/leave/apply",
            json={"leave_type": "CL", "days": 2, "start_date": "2026-12-28", "reason": leave_secret},
        )
        assert r4.status_code == 200
        assert r4.json().get("safety_report") is True

        # Inspect EVERY single row of EVERY table in persistence SQLite DB!
        con = sqlite3.connect(str(tmp_path / "persist.db"))
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        dump = ""
        for t in tables:
            for row in con.execute(f'SELECT * FROM "{t}"').fetchall():
                dump += " " + " ".join(str(x) for x in row)
        con.close()

        for forbidden in ("conference room", "private hotel suite", "end my life", "touched me"):
            assert forbidden not in dump.lower(), f"Safety text leaked into DB: {forbidden}"

        # Anonymous safety counts MUST have recorded all 3 events (2 harassment + 1 self_harm)
        counts = db_store.get_safety_event_counts()
        assert counts["harassment"] >= 2
        assert counts["self_harm"] >= 1

        # Deleting Alice's normal chat removes her session & messages, but NEVER deletes safety counts!
        del_r = client.delete(f"/chats/{sid}")
        assert del_r.status_code == 200
        assert db_store.get_chat_session(sid) is None
        assert db_store.get_safety_event_counts()["total"] == counts["total"]
    finally:
        cloud_app.rt = orig_rt


def test_phone_id_redaction_and_unanswered_topics_privacy_and_http_isolation(tmp_path: Path, monkeypatch):
    """Phone numbers & IDs are redacted in stored chat messages/titles/state;
    unanswered topics skip anything identifying a person; HTTP /chats routes enforce strict ownership.
    """
    orig_rt, rt, db_store, _auth, (client_a, alice), (client_b, bob), (client_adm, admin) = _setup_isolated_client(tmp_path, monkeypatch)
    try:
        monkeypatch.setenv("GROQ_API_KEY", "test-mock-key-step4")
        monkeypatch.setattr(guardrails, "screen", _safe_screen)
        monkeypatch.setattr(
            llm,
            "complete",
            lambda *a, **kw: ("This topic is not covered by the handbook. Please contact HR.", 80, 16),
        )

        # 1. Message with phone, EMP ID, PAN, Aadhaar -> redacted in DB, SKIPPED in unanswered topics!
        sid_pii = "web-pii-1"
        r_pii = client_a.post(
            "/chat",
            json={
                "session_id": sid_pii,
                "message": "My phone is 9876543210, employee id EMP-4512, PAN ABCDE1234F, Aadhaar 1234-5678-9012. Is pet relocation covered?",
            },
        )
        assert r_pii.status_code == 200

        # 2. Clean anonymous unanswered question -> recorded in unanswered topics without employee name!
        sid_anon = "web-anon-1"
        r_anon = client_a.post(
            "/chat",
            json={
                "session_id": sid_anon,
                "message": "Does company policy reimburse bicycle commuting gear?",
            },
        )
        assert r_anon.status_code == 200

        # Verify PII never appears in stored chat messages, title, or state_json
        alice_uid = alice.get("id") or alice.get("uid")
        sess_pii = db_store.get_chat_session(sid_pii, user_id=alice_uid)
        msgs_pii = db_store.list_chat_messages(sid_pii, user_id=alice_uid)
        raw_blob = json.dumps({"sess": sess_pii, "msgs": msgs_pii})
        for secret_id in ("9876543210", "EMP-4512", "ABCDE1234F", "1234-5678-9012"):
            assert secret_id not in raw_blob

        # Verify HTTP ownership isolation: Bob gets 403 on Alice's chats!
        assert len(client_a.get("/chats").json()["sessions"]) == 2
        assert len(client_b.get("/chats").json()["sessions"]) == 0
        assert client_b.get(f"/chats/{sid_pii}").status_code == 403
        assert client_b.get(f"/chats/{sid_pii}/export").status_code == 403
        assert client_b.delete(f"/chats/{sid_pii}").status_code == 403
        assert client_b.post("/chat", json={"session_id": sid_pii, "message": "hello"}).status_code == 403

        # Verify Alice can export her own chat with retention policy
        exp = client_a.get(f"/chats/{sid_anon}/export")
        assert exp.status_code == 200
        exp_json = json.loads(exp.text)
        assert "retention_policy" in exp_json
        assert len(exp_json["messages"]) == 2

        # Verify Admin sees ONLY the anonymous unanswered topic (no PII, no Alice name!)
        ut_r = client_adm.get("/admin/unanswered-topics")
        assert ut_r.status_code == 200
        topics = ut_r.json()["topics"]
        topics_blob = json.dumps(topics).lower()
        assert "bicycle commuting gear" in topics_blob
        assert "pet relocation" not in topics_blob
        assert "alice" not in topics_blob
        assert "9876543210" not in topics_blob

        # Verify Admin analytics reads live usage from persisted messages
        an = client_adm.get("/admin/analytics")
        assert an.status_code == 200
        lc = an.json()["live_chat"]
        assert lc["total_turns"] >= 2
        assert lc["sessions_count"] >= 2
        assert "alice" not in json.dumps(lc).lower()
    finally:
        cloud_app.rt = orig_rt
