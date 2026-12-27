"""TDD Suite for Item 3: Follow-ups, Topic Drift, Pending Questions, Unclear Messages & Casual Leave.

Tests BOTH cloud_app.py AND assistant.py/api.py paths (with mocked SAFE screen() so tests run
deterministically without needing live API calls).
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from hrassist import api as api_mod
from hrassist import cloud_app, guardrails, handbook
from hrassist.assistant import CONFIGS, OptimisedAssistant
from hrassist.state import SessionState


def _mock_safe_screen(message, recent_user_messages=None, **kw):
    masked, ents = guardrails.mask_pii(message or "")
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=masked,
        reason=f"pii_masked:{','.join(ents)}" if ents else None,
        pii_entities=ents,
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
    api_mod._pg_recent_user_msgs.clear()
    yield
    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()


def test_bug2_followups_stay_on_reimbursement_and_return_52500(monkeypatch):
    """After 'Mumbai 10 nights chennai 5 nights l1', 'So how much can I get back' and
    'So howuch can be reimbursed' must stay on reimbursement (NOT relocation) and give Rs 52,500.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        # Conversation A: "So how much can I get back"
        r1 = cloud_app.rt.chat("s-fup-a", "Mumbai 10 nights chennai 5 nights l1")
        assert r1["domain"] == "reimbursement"
        assert "52,500" in r1["answer"]

        r2 = cloud_app.rt.chat("s-fup-a", "So how much can I get back")
        assert r2["domain"] == "reimbursement", f"Drifted to {r2['domain']}: {r2['answer']}"
        assert "52,500" in r2["answer"], r2["answer"]
        assert "relocation" not in r2["answer"].lower(), r2["answer"]

        # Conversation B: "So howuch can be reimbursed" (with typo!)
        r3 = cloud_app.rt.chat("s-fup-b", "Mumbai 10 nights chennai 5 nights l1")
        assert r3["domain"] == "reimbursement"

        r4 = cloud_app.rt.chat("s-fup-b", "So howuch can be reimbursed")
        assert r4["domain"] == "reimbursement", f"Drifted to {r4['domain']}: {r4['answer']}"
        assert "52,500" in r4["answer"], r4["answer"]
        assert "relocation" not in r4["answer"].lower(), r4["answer"]


def test_bug2_router_does_not_drift_generic_reimbursed_to_relocation():
    rt = cloud_app.rt
    route = handbook.route_query_across_policies(
        "So howuch can be reimbursed",
        active_domains=rt.active_domains,
        chunks_by_domain=rt.chunks_by_domain,
        default_domain="reimbursement",
        previous_domain="reimbursement",
    )
    assert route.domain == "reimbursement", f"Expected reimbursement, got {route}"

    route2 = handbook.route_query_across_policies(
        "So how much can I get back",
        active_domains=rt.active_domains,
        chunks_by_domain=rt.chunks_by_domain,
        default_domain="reimbursement",
        previous_domain="reimbursement",
    )
    assert route2.domain == "reimbursement", f"Expected reimbursement, got {route2}"


def test_bug3_pending_question_resolves_consecutive_yes_separate_before_routing(monkeypatch):
    """SessionState stores pending_question with its domain; 'Consecutive', 'yes', 'separate'
    resolve against it BEFORE routing and state required approval when over limit.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    st = SessionState(session_id="check-pq")
    assert hasattr(st, "pending_question"), "SessionState must have pending_question field"

    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        # Case A: "Consecutive"
        r1 = cloud_app.rt.chat("s-pq-1", "Mumbai 10 nights chennai 5 nights l1")
        st1 = cloud_app.rt.sessions["s-pq-1"]
        assert st1.pending_question is not None
        assert st1.pending_question.domain == "reimbursement"
        assert st1.pending_question.kind == "consecutive_stay"

        r2 = cloud_app.rt.chat("s-pq-1", "Consecutive")
        assert r2["domain"] == "reimbursement", f"Drifted to {r2['domain']}: {r2['answer']}"
        assert "department head" in r2["answer"].lower(), r2["answer"]
        assert "52,500" in r2["answer"], r2["answer"]
        assert cloud_app.rt.sessions["s-pq-1"].pending_question is None

        # Case B: "yes"
        cloud_app.rt.chat("s-pq-2", "Mumbai 10 nights chennai 5 nights l1")
        r_yes = cloud_app.rt.chat("s-pq-2", "yes")
        assert r_yes["domain"] == "reimbursement", r_yes
        assert "department head" in r_yes["answer"].lower(), r_yes["answer"]
        assert "52,500" in r_yes["answer"], r_yes["answer"]

        # Case C: "separate"
        cloud_app.rt.chat("s-pq-3", "Mumbai 10 nights chennai 5 nights l1")
        r_sep = cloud_app.rt.chat("s-pq-3", "separate")
        assert r_sep["domain"] == "reimbursement", r_sep
        assert "separate" in r_sep["answer"].lower() or "non-consecutive" in r_sep["answer"].lower(), r_sep["answer"]
        assert "52,500" in r_sep["answer"], r_sep["answer"]
        assert "no stop exceeds" in r_sep["answer"].lower() or "no long-stay approval" in r_sep["answer"].lower(), r_sep["answer"]


def test_bug3_pending_question_works_in_assistant_path():
    """Verify pending_question resolution also works in OptimisedAssistant (assistant.py)."""
    fake_store: dict[str, str] = {}
    mock_rds = MagicMock()
    mock_rds.get.side_effect = lambda k: fake_store.get(k)
    mock_rds.setex.side_effect = lambda k, ttl, v: fake_store.__setitem__(k, v)
    mock_con = MagicMock()
    mock_con.execute.return_value.fetchone.return_value = {"active_version": "1.0"}
    mock_emb = MagicMock()
    mock_emb.name = "local-bge-small"
    mock_emb.embed.return_value = [[0.1] * 8]

    with (
        patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen),
        patch("hrassist.assistant.store.ensure_connection", return_value=mock_con),
        patch("hrassist.assistant.store.get_active_version", return_value="1.0"),
        patch("hrassist.assistant.get_embedder", return_value=mock_emb),
        patch("hrassist.assistant.verify_clause_top1", return_value=(True, "3.1", [])),
    ):
        bot = OptimisedAssistant(CONFIGS["opt-7-final"], con=mock_con, rds=mock_rds, domain="reimbursement", version="1.0")
        r1 = bot.chat("s-ast-pq", "Mumbai 10 nights chennai 5 nights l1")
        assert "52,500" in r1["answer"]
        r2 = bot.chat("s-ast-pq", "Consecutive")
        assert "department head" in r2["answer"].lower(), r2["answer"]
        assert "52,500" in r2["answer"], r2["answer"]


def test_bug4_unclear_message_asks_clarifying_question_before_oos(monkeypatch):
    """Unclear/ambiguous messages ask ONE short clarifying question before refusing as OOS."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        r = cloud_app.rt.chat("s-unclear-1", "how much do I get?")
        ans = r["answer"].lower()
        assert r["model"] != "router:oos_refusal", f"Should ask clarifying question, not OOS: {r}"
        assert "?" in r["answer"], f"Expected a short clarifying question: {r['answer']}"
        assert "falls outside" not in ans
        assert cloud_app.rt.sessions["s-unclear-1"].pending_question is not None

        # Clearly off-topic questions (weather, cricket) STILL refuse as out of scope
        r_oos = cloud_app.rt.chat("s-clear-oos", "What is the weather forecast in Bengaluru this weekend?")
        assert r_oos["model"] == "router:oos_refusal"
        assert "contact hr" in r_oos["answer"].lower()


def test_bug5_casual_leave_removes_fabricated_dept_head_hr_exception_and_button(monkeypatch):
    """Clause L2.1 has NO 'Department Head and HR exception approval' for over-quota casual leave.
    Remove that fabricated claim and its auto-approval button.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
        r = cloud_app.rt.chat("s-cl-12", "I need 12 days of casual leave this year")
        ans = r["answer"].lower()
        assert r["domain"] == "leave"
        assert "8 days" in ans
        assert "department head and hr exception" not in ans, f"Fabricated exception still present: {r['answer']}"
        assert "department head" not in ans, f"Fabricated approver still present: {r['answer']}"
        assert r.get("approval_prompt") is None, f"Over-quota casual leave should NOT show fabricated exception button: {r['approval_prompt']}"
