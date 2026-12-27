"""Step 3 tests: Cross-instance DB-generated approval/escalation IDs, cross-instance
policy edit & rollback reload, and anonymous safety event counts with zero stored text.
(Note: SQLite tests verify logic offline; live Neon proof is run separately against real Neon Postgres.)
"""
from __future__ import annotations

from unittest.mock import patch

from hrassist import cloud_app, guardrails, neon_persistence


def _safe_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
    l1 = guardrails.check_input(message or "")
    if not l1.allowed or l1.blocked:
        return l1
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=l1.sanitized_text,
        pii_entities=l1.pii_entities,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        model="mock-screen",
        source="mock",
    )


def test_two_instances_generate_unique_db_ids_for_approvals_and_escalations(tmp_path):
    db_file = tmp_path / "shared_step3.db"
    st_a = neon_persistence.NeonPersistenceStore(sqlite_path=db_file, force_sqlite=True)
    st_b = neon_persistence.NeonPersistenceStore(sqlite_path=db_file, force_sqlite=True)

    rt_a = cloud_app.CloudRuntime(db_store=st_a)
    rt_b = cloud_app.CloudRuntime(db_store=st_b)

    t1 = rt_a.approval_store.create_approval(
        session_id="s-a",
        request_type="Long-Stay Hotel Approval",
        domain="reimbursement",
        policy_clause="3.1",
        approver="Department Head",
        summary="12 consecutive nights in Mumbai",
        requester_name="Alice",
        user_id="u-1",
    )
    t2 = rt_b.approval_store.create_approval(
        session_id="s-b",
        request_type="Cab / Conveyance Approval",
        domain="reimbursement",
        policy_clause="5.1",
        approver="Reporting Manager",
        summary="Intercity cab Pune to Mumbai",
        requester_name="Bob",
        user_id="u-2",
    )
    assert t1["ticket_id"] != t2["ticket_id"]
    assert t1["ticket_id"].startswith("APR-") and t2["ticket_id"].startswith("APR-")
    n1 = int(t1["ticket_id"].split("-")[1])
    n2 = int(t2["ticket_id"].split("-")[1])
    assert n2 == n1 + 1

    # Instance B sees Instance A's approval and can decide it; Instance A sees the decision!
    assert any(x["ticket_id"] == t1["ticket_id"] for x in rt_b.approval_store.list_approvals())
    rt_b.approval_store.decide_approval(t1["ticket_id"], "APPROVED", reviewer_remark="Approved by B")
    from_a = [x for x in rt_a.approval_store.list_approvals() if x["ticket_id"] == t1["ticket_id"]]
    assert from_a and from_a[0]["status"] == "APPROVED" and from_a[0]["reviewer_remark"] == "Approved by B"

    # Escalations also get unique DB-generated sequential IDs across instances
    e1 = rt_a.approval_store.create_escalation(session_id="s-a", question="Question from A?", domain="general", user_id="u-1")
    e2 = rt_b.approval_store.create_escalation(session_id="s-b", question="Question from B?", domain="general", user_id="u-2")
    assert e1["escalation_id"] != e2["escalation_id"]
    assert int(e2["escalation_id"].split("-")[1]) == int(e1["escalation_id"].split("-")[1]) + 1
    assert len(rt_a.approval_store.list_escalations()) == 2


def test_policy_edit_and_rollback_on_instance_a_immediately_changes_answers_on_instance_b(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    db_file = tmp_path / "shared_policy_sync.db"
    st_a = neon_persistence.NeonPersistenceStore(sqlite_path=db_file, force_sqlite=True)
    st_b = neon_persistence.NeonPersistenceStore(sqlite_path=db_file, force_sqlite=True)

    rt_a = cloud_app.CloudRuntime(db_store=st_a)
    rt_b = cloud_app.CloudRuntime(db_store=st_b)

    with patch("hrassist.guardrails.screen", side_effect=_safe_screen):
        # 1. Baseline on Instance B: L2, 2 nights in Pune = Rs 5,000 (Rs 2,500/night)
        r0 = rt_b.chat("s-sync-0", "L2, 2 nights in Pune hotel")
        assert "5,000" in r0["answer"] and "2,500" in r0["answer"]

        # 2. Instance A edits L2 Tier-2 hotel cap from Rs 2,500 -> Rs 4,100
        edit_res = rt_a.apply_rule_edit(
            "reimbursement",
            {"kind": "hotel", "grade": "L2", "city_tier": "tier2", "limit_per_night": 4100},
            allow_remote_vectors=False,
        )
        audit = rt_a.history_store.record_snapshot(
            domain="reimbursement",
            version_before=edit_res["version_before"],
            version_after=edit_res["version_after"],
            action="inline_rule_patch",
            target="reimbursement:hotel",
            summary=edit_res["summary"],
            old_value=edit_res["old_value"],
            new_value=edit_res["new_value"],
            state_snapshot=edit_res["snapshot_before"],
        )

        # 3. Instance B (WITHOUT restarting!) immediately answers Rs 8,200 (Rs 4,100 x 2)!
        r1 = rt_b.chat("s-sync-1", "L2, 2 nights in Pune hotel")
        assert "8,200" in r1["answer"] and "4,100" in r1["answer"], f"Instance B did not reload edit: {r1['answer']}"

        # 4. Instance A rolls back via persisted snapshot -> Instance B immediately returns to Rs 5,000!
        snap = rt_a.history_store.get_snapshot(audit["snapshot_id"])
        assert snap is not None
        rt_a.restore_snapshot_state(snap["state"])

        r2 = rt_b.chat("s-sync-2", "L2, 2 nights in Pune hotel")
        assert "5,000" in r2["answer"] and "2,500" in r2["answer"], f"Instance B did not reload rollback: {r2['answer']}"


def test_safety_events_record_anonymous_counts_only_with_zero_text(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")
    db_file = tmp_path / "shared_safety.db"
    st = neon_persistence.NeonPersistenceStore(sqlite_path=db_file, force_sqlite=True)
    rt = cloud_app.CloudRuntime(db_store=st)

    secret_phrase = "UNIQUE_SAFETY_DISCLOSURE_TOKEN_98123"
    r_har = rt.chat("s-sec-1", f"my manager touched me at offsite {secret_phrase}")
    assert r_har.get("safety_report") is True
    counts = st.get_safety_event_counts()
    assert counts["harassment"] == 1 and counts["total"] == 1

    # Confirm the raw secret disclosure phrase appears NOWHERE in the entire SQLite database file!
    raw_bytes = db_file.read_bytes()
    assert secret_phrase.encode("utf-8") not in raw_bytes
