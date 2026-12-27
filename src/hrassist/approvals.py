"""In-Chat Approval Detection, Approvals Queue & Admin 1-Click Approve/Reject (Round 3 P0 #4).

Also includes the NW3 Unanswered HR Escalation queue (allowing HR to resolve an
unresolved query once and push the verified answer into Tier 1 Semantic Cache).
Works both with Postgres persistence (local Docker) and JSON/in-memory storage (Vercel).
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import n8n_hooks

APPROVAL_TRIGGER_RE = re.compile(
    r"\b(?:requires?|needs?|subject\s+to)\s+(?:special\s+)?(?:prior\s+)?"
    r"(department\s+head|reporting\s+manager|finance\s+head|hr|manager)(?:\s+and\s+(?:department\s+head|finance\s+head|hr))?(?:\s+exception)?\s+approval\b"
    r"|\bmedical\s+(?:practitioner'?s\s+)?certificate\s+is\s+required\b"
    r"|\bapproved\s+by\s+the\s+(department\s+head\s+and\s+hr)\b",
    re.I,
)
NO_APPROVAL_RE = re.compile(
    r"\bno\s+(?:long[- ]?stay\s+|extra\s+|prior\s+|medical\s+certificate\s+)?(?:approval|certificate)\s+(?:is\s+)?(?:needed|required)\b",
    re.I,
)
OVER_CAP_BEAR_RE = re.compile(r"\byou\s+bear\s+(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)\b", re.I)
EXCEEDS_LIMIT_RE = re.compile(
    r"\bexceeds\s+(?:the\s+)?(?:annual|standard|maximum|grade|policy|claim|allowed|carry[- ]?forward)\b"
    r"|\b(?:forfeited|older\s+than\s+\d+\s+days)\b"
    r"|\bnot\s+permitted\s+during\s+the\s+resignation\s+notice\s+period\b"
    r"|\bexcess\s+above\s+(?:the\s+)?(?:grade\s+)?cap\b",
    re.I,
)
ON_DEMAND_APPROVAL_RE = re.compile(
    r"\b(?:raise|submit|file|create|send|request|apply\s+for|want\s+to\s+(?:raise|request|submit))\s+"
    r"(?:an?\s+)?(?:special\s+|exception\s+|prior\s+|manager\s+|hr\s+|leave\s+|expense\s+|travel\s+|hotel\s+)?approval(?:\s+request)?\b",
    re.I,
)


def is_explicit_approval_intent(user_message: str) -> bool:
    return bool(ON_DEMAND_APPROVAL_RE.search(user_message or ""))


_AMT_IN_SUMMARY_RE = re.compile(
    r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)\s*(k)?\b|\b(\d+(?:\.\d+)?)k\s*(?:rs\.?|inr|rupees?)\b",
    re.I,
)


def resolve_server_approver(
    *,
    request_type: str,
    domain: str = "reimbursement",
    policy_clause: str = "",
    summary: str = "",
    user_note: str = "",
    reimb_rules=None,
    leave_rules=None,
) -> str:
    """Derive the authoritative approver strictly on the server from active policy rules.

    Never trusts a client-submitted approver field.
    """
    dom = (domain or "reimbursement").strip().lower()
    rt_low = (request_type or "").strip().lower()
    cl_up = (policy_clause or "").strip().upper()
    blob = f"{request_type} {summary} {user_note}".lower()

    # 1. Leave domain
    if dom == "leave" or cl_up.startswith("L"):
        if "notice period" in blob or "over-quota" in rt_low or "over quota" in blob:
            return "Department Head & HR"
        if "medical" in blob or "sick" in blob or cl_up == "L2.2":
            return "Reporting Manager & HR (Medical Certificate)"
        if "earned" in blob or cl_up == "L3.1":
            ear_apr = (
                leave_rules.earned.approver.strip().title()
                if (leave_rules and getattr(leave_rules, "earned", None) and leave_rules.earned.approver)
                else "Reporting Manager"
            )
            return f"{ear_apr} & HR"
        return "Reporting Manager & HR"

    # 2. Reimbursement domain — inspect active compiled rules first
    if dom == "reimbursement" or re.match(r"^\d+\.\d+$", cl_up):
        # Over-cap expense exception
        if "over-cap" in rt_low or "over cap" in blob or "exceeds policy cap" in blob:
            return "Department Head & Finance Head"
        # Late claim exception (Clause 7.1)
        if "late" in rt_low or "late claim" in blob or cl_up == "7.1":
            if "forfeited" in blob or "over 60" in blob:
                return "Department Head & Finance Head"
            ext_apr = (
                reimb_rules.deadlines.extended_approver.strip().title()
                if (reimb_rules and getattr(reimb_rules, "deadlines", None) and reimb_rules.deadlines.extended_approver)
                else "Department Head"
            )
            return ext_apr
        # Long-stay hotel approval (Clause 3.1)
        if "long-stay" in rt_low or "long stay" in blob or "consecutive" in blob:
            ls_apr = (
                reimb_rules.long_stay.approver.strip().title()
                if (reimb_rules and getattr(reimb_rules, "long_stay", None) and reimb_rules.long_stay.approver)
                else "Department Head"
            )
            return ls_apr
        # Client entertainment (Clause 6.1)
        if "entertainment" in blob or "client dinner" in blob or cl_up == "6.1":
            ent_apr = (
                reimb_rules.entertainment.approver.strip().title()
                if (reimb_rules and getattr(reimb_rules, "entertainment", None) and reimb_rules.entertainment.approver)
                else "Department Head"
            )
            return ent_apr
        # Cab / conveyance (Clause 5.1)
        if "cab" in blob or "conveyance" in blob or cl_up == "5.1":
            return "Reporting Manager"
        # Flight > fare threshold (Clause 2.1)
        if "flight" in blob or "airfare" in blob or cl_up == "2.1":
            return "Department Head"
        # Claim amount approval bands (Clause 8.1)
        amounts: list[float] = []
        for m in _AMT_IN_SUMMARY_RE.finditer(f"{summary} {user_note}"):
            try:
                if m.group(1):
                    v = float(m.group(1).replace(",", ""))
                    if m.group(2):
                        v *= 1000.0
                    amounts.append(v)
                elif m.group(3):
                    amounts.append(float(m.group(3)) * 1000.0)
            except ValueError:
                pass
        if amounts and reimb_rules and getattr(reimb_rules, "approval_bands", None):
            amt = max(amounts)
            for band in reimb_rules.approval_bands:
                lo = float(band.min_inr or 0)
                hi = float(band.max_inr) if band.max_inr is not None else float("inf")
                if lo <= amt <= hi:
                    return str(band.approvers).strip()
        if "exception" in rt_low:
            return "Department Head & Finance Head"
        return "Reporting Manager & Department Head"

    # 3. Other HR policy domains
    if dom == "wfh":
        return "Reporting Manager & Department Head"
    if dom in ("relocation", "probation_exit", "workplace_conduct"):
        return "Department Head & HR"
    return "Reporting Manager & HR"


def detect_approval_opportunity(
    user_message: str,
    answer: str,
    domain: str = "reimbursement",
    retrieved_clauses: list[str] | None = None,
    blocked: bool = False,
) -> dict[str, Any] | None:
    """Inspect a chat turn to see if the employee should be offered an Approval / Exception Request.

    Triggers automatically for:
      1) Standard policy-mandated approvals (>10 nights, intercity cab, client entertainment, earned/sick leave thresholds).
      2) Over-cap / over-quota / past-deadline exceptions (when the query demands MORE than policy normally allows).
      3) Explicit employee request to raise an approval in chat.
    """
    if blocked or not answer:
        return None
    clean_ans = answer.replace("**", "").replace("*", "")
    low = clean_ans.lower()

    # Do not auto-prompt approval for hard policy prohibitions (alcohol, fines, minibar) unless user explicitly asked to raise one
    explicit_req = is_explicit_approval_intent(user_message)
    if ("never reimbursed" in low or "strictly non-reimbursable" in low) and not explicit_req:
        return None

    clause = (retrieved_clauses[0] if retrieved_clauses else "")
    cm = re.search(r"Clause\s+([A-Za-z]?\d+\.\d+)", clean_ans, re.I)
    if cm:
        clause = cm.group(1)

    # Check 1: Exceeds policy cap / employee bears positive out-of-pocket excess / over-quota / past-deadline forfeiture
    bear_m = OVER_CAP_BEAR_RE.search(clean_ans)
    bear_amt = 0.0
    if bear_m:
        try:
            bear_amt = float(bear_m.group(1).replace(",", ""))
        except ValueError:
            bear_amt = 0.0

    is_over_limit = False
    if bear_amt > 0:
        is_over_limit = True
    elif EXCEEDS_LIMIT_RE.search(clean_ans) and "no hotel spend amount was provided" not in low:
        # Never invent an exception approval button when the policy has no over-quota exception (e.g. Clause L2.1 casual leave)
        if "does not provide an over-quota" not in low and "does not specify a paid over-quota" not in low:
            is_over_limit = True

    if is_over_limit:
        if bear_amt > 0:
            req_type = "Over-Cap Expense Exception Approval"
            approver = "Department Head & Finance Head"
            reason_tag = f"Exceeds policy cap by Rs {bear_amt:,.0f}"
        elif "forfeited" in low or "older than" in low:
            req_type = "Late Claim Exception Approval"
            approver = "Department Head & Finance Head"
            reason_tag = "Exceeds standard submission deadline window"
        elif "notice period" in low:
            req_type = "Notice Period Leave Exception Approval"
            approver = "Department Head & HR"
            reason_tag = "Planned leave normally restricted during notice period"
        elif (domain == "leave" or "leave" in low) and "casual leave" not in low and "sick leave" not in low:
            req_type = "Over-Quota Leave Exception Approval"
            approver = "Department Head & HR"
            reason_tag = "Exceeds standard annual leave quota"
        elif domain == "leave" or "leave" in low:
            is_over_limit = False
        else:
            req_type = "Policy Limit Exception Approval"
            approver = "Department Head & Finance Head"
            reason_tag = "Exceeds standard policy limit"
        if is_over_limit:
            return {
                "required": True,
                "is_exception": True,
                "reason_tag": reason_tag,
                "request_type": req_type,
                "approver": approver,
                "domain": domain,
                "policy_clause": clause or "Policy",
                "suggested_summary": (user_message or "").strip()[:180],
            }

    # Check 2: Explicit on-demand approval intent in user message
    if explicit_req:
        req_type = "Leave Approval Request" if domain == "leave" else "Policy Exception Approval"
        approver = "Reporting Manager & HR" if domain == "leave" else "Reporting Manager / Department Head"
        return {
            "required": True,
            "is_exception": False,
            "reason_tag": "On-demand approval request",
            "request_type": req_type,
            "approver": approver,
            "domain": domain,
            "policy_clause": clause or "Policy",
            "suggested_summary": (user_message or "").strip()[:180],
        }

    # Check 3: Standard policy-mandated approvals
    if NO_APPROVAL_RE.search(low):
        return None
    if "not eligible" in low:
        return None

    m = APPROVAL_TRIGGER_RE.search(clean_ans)
    if not m:
        return None

    approver = (m.group(1) or m.group(2) or "Reporting Manager / Dept Head").strip().title()
    if "medical certificate" in m.group(0).lower():
        approver = "Reporting Manager & HR (Medical Certificate)"
    elif "department head" in low and "finance head" in low:
        approver = "Reporting Manager, Department Head & Finance Head"
    elif "department head" in low and "hr" in low and domain == "leave":
        approver = "Department Head & HR"
    elif "reporting manager" in low and "department head" in low:
        approver = "Reporting Manager & Department Head"

    req_type = "Leave Approval" if domain == "leave" else "Expense / Travel Approval"
    if "consecutive nights" in low:
        req_type = "Long-Stay Hotel Approval"
    elif "intercity cab" in low or "cab" in low:
        req_type = "Cab / Conveyance Approval"
    elif "entertainment" in low:
        req_type = "Client Entertainment Approval"
    elif "late claim" in low or "justification" in low:
        req_type = "Late Claim Exception Approval"
    elif "sick leave" in low or "medical" in low:
        req_type = "Medical Leave Approval"
    elif "earned leave" in low:
        req_type = "Earned Leave Approval"

    return {
        "required": True,
        "is_exception": False,
        "reason_tag": "Policy approval required",
        "request_type": req_type,
        "approver": approver,
        "domain": domain,
        "policy_clause": clause or "Policy",
        "suggested_summary": (user_message or "").strip()[:180],
    }


class ApprovalQueueStore:
    """Stores raised chat approvals & HR escalations with Neon Postgres (DB-generated IDs) or in-memory/JSON fallback."""

    def __init__(self, persist_path: Path | None = None, db_store: Any = None, *, force_db: bool = False):
        self.persist_path = persist_path
        self.db_store = db_store
        self._force_db = force_db
        self.approvals: list[dict[str, Any]] = []
        self.escalations: list[dict[str, Any]] = []
        self._seq = 100
        self._esc_seq = 100
        self._load()

    def _use_db(self) -> bool:
        if os.environ.get("PYTEST_CURRENT_TEST") and not self._force_db:
            return False
        return self.db_store is not None and (self._force_db or self.persist_path is not None)

    def _load(self):
        if self.persist_path and self.persist_path.exists():
            try:
                data = json.loads(self.persist_path.read_text(encoding="utf-8"))
                self.approvals = data.get("approvals", [])
                self.escalations = data.get("escalations", [])
                self._seq = int(data.get("seq", 100 + len(self.approvals)))
                self._esc_seq = int(data.get("esc_seq", 100 + len(self.escalations)))
            except Exception:
                pass

    def _save(self):
        if self.persist_path:
            try:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                self.persist_path.write_text(
                    json.dumps(
                        {
                            "approvals": self.approvals[:100],
                            "escalations": self.escalations[:100],
                            "seq": self._seq,
                            "esc_seq": self._esc_seq,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def create_approval(
        self,
        *,
        session_id: str,
        request_type: str,
        domain: str,
        policy_clause: str,
        approver: str,
        summary: str,
        requester_name: str = "Employee",
        user_note: str = "",
        user_id: str | None = None,
        con=None,
    ) -> dict[str, Any]:
        req_name = (requester_name or "Employee").strip() or "Employee"
        note_clean = (user_note or "").strip()

        if self._use_db() and con is None:
            ticket = self.db_store.create_approval(
                session_id=session_id,
                user_id=user_id or "",
                requester_name=req_name,
                request_type=request_type,
                domain=domain,
                policy_clause=policy_clause,
                approver=approver,
                summary=summary,
                user_note=note_clean,
                n8n_status="",
            )
            hook_res = n8n_hooks.emit_approval_event("approval_requested", ticket)
            ticket["n8n_status"] = hook_res["mode"]
            try:
                self.db_store.update_approval_n8n_status(ticket["ticket_id"], ticket["n8n_status"])
            except Exception:
                pass
            return ticket

        self._seq += 1
        ticket_id = f"APR-{self._seq}"
        ts = datetime.now(timezone.utc).isoformat()
        ticket = {
            "ticket_id": ticket_id,
            "session_id": session_id,
            "user_id": user_id or "",
            "requester_name": req_name,
            "request_type": request_type,
            "domain": domain,
            "policy_clause": policy_clause,
            "approver": approver,
            "summary": summary,
            "user_note": note_clean,
            "status": "PENDING",
            "reviewer_remark": "",
            "created_at": ts,
            "decided_at": None,
        }
        hook_res = n8n_hooks.emit_approval_event("approval_requested", ticket)
        ticket["n8n_status"] = hook_res["mode"]

        if con is not None:
            try:
                con.execute(
                    """
                    INSERT INTO approval_requests(
                      ticket_id, session_id, requester_name, request_type, domain,
                      policy_clause, approver, summary, user_note, status, n8n_status
                    ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        ticket_id, session_id, ticket["requester_name"], request_type, domain,
                        policy_clause, approver, summary, ticket["user_note"], "PENDING", ticket["n8n_status"],
                    ),
                )
                con.commit()
            except Exception:
                try:
                    con.rollback()
                except Exception:
                    pass

        self.approvals.insert(0, ticket)
        self._save()
        return ticket

    def list_approvals(
        self,
        status: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        con=None,
    ) -> list[dict[str, Any]]:
        if self._use_db() and con is None:
            return self.db_store.list_approvals(status=status, session_id=session_id, user_id=user_id)
        rows: list[dict[str, Any]] = []
        if con is not None and not user_id:
            try:
                where, params = [], []
                if status and status.upper() != "ALL":
                    where.append("status=%s")
                    params.append(status.upper())
                if session_id:
                    where.append("session_id=%s")
                    params.append(session_id)
                wsql = ("WHERE " + " AND ".join(where)) if where else ""
                db_rows = con.execute(
                    f"SELECT * FROM approval_requests {wsql} ORDER BY id DESC LIMIT 100",
                    params,
                ).fetchall()
                for r in db_rows:
                    d = dict(r)
                    for k in ("created_at", "decided_at"):
                        if d.get(k) and hasattr(d[k], "isoformat"):
                            d[k] = d[k].isoformat()
                    rows.append(d)
                return rows
            except Exception:
                pass

        for item in self.approvals:
            if status and status.upper() != "ALL" and item["status"].upper() != status.upper():
                continue
            if user_id and (item.get("user_id") or "") != user_id:
                continue
            if session_id and item["session_id"] != session_id:
                continue
            rows.append(item)
        return rows

    def decide_approval(
        self,
        ticket_id: str,
        decision: str,
        reviewer_remark: str = "",
        source: str = "admin_ui",
        con=None,
    ) -> dict[str, Any] | None:
        dec = decision.strip().upper()
        if dec not in ("APPROVED", "REJECTED"):
            raise ValueError("Decision must be APPROVED or REJECTED")
        if self._use_db() and con is None:
            updated = self.db_store.decide_approval(ticket_id, dec, reviewer_remark=reviewer_remark, source=source)
            if updated is not None:
                hook_res = n8n_hooks.emit_approval_event(f"approval_{dec.lower()}", updated)
                updated["n8n_decision_status"] = hook_res["mode"]
            return updated
        ts = datetime.now(timezone.utc).isoformat()
        updated: dict[str, Any] | None = None

        for item in self.approvals:
            if item["ticket_id"] == ticket_id:
                item["status"] = dec
                item["reviewer_remark"] = (reviewer_remark or "").strip()
                item["decided_at"] = ts
                item["decided_via"] = source
                updated = dict(item)
                break

        if con is not None:
            try:
                row = con.execute(
                    """
                    UPDATE approval_requests
                    SET status=%s, reviewer_remark=%s, decided_at=now()
                    WHERE ticket_id=%s
                    RETURNING *
                    """,
                    (dec, (reviewer_remark or "").strip(), ticket_id),
                ).fetchone()
                con.commit()
                if row:
                    d = dict(row)
                    for k in ("created_at", "decided_at"):
                        if d.get(k) and hasattr(d[k], "isoformat"):
                            d[k] = d[k].isoformat()
                    d["decided_via"] = source
                    updated = d
            except Exception:
                try:
                    con.rollback()
                except Exception:
                    pass

        if updated is not None:
            hook_res = n8n_hooks.emit_approval_event(f"approval_{dec.lower()}", updated)
            updated["n8n_decision_status"] = hook_res["mode"]
            self._save()
        return updated

    def create_escalation(
        self, *, session_id: str, question: str, domain: str = "general", user_id: str = ""
    ) -> dict[str, Any]:
        if self._use_db():
            rec = self.db_store.create_escalation(
                session_id=session_id,
                user_id=user_id or "",
                domain=domain,
                question=question,
                n8n_status="",
            )
            hook_res = n8n_hooks.emit_escalation_or_alert("hr_question_escalated", rec)
            rec["n8n_status"] = hook_res["mode"]
            try:
                self.db_store.update_escalation_n8n_status(rec["escalation_id"], rec["n8n_status"])
            except Exception:
                pass
            return rec
        self._esc_seq += 1
        esc_id = f"ESC-{self._esc_seq}"
        ts = datetime.now(timezone.utc).isoformat()
        rec = {
            "escalation_id": esc_id,
            "session_id": session_id,
            "user_id": user_id or "",
            "domain": domain,
            "question": question,
            "status": "OPEN",
            "hr_answer": "",
            "published_to_cache": False,
            "created_at": ts,
        }
        hook_res = n8n_hooks.emit_escalation_or_alert("hr_question_escalated", rec)
        rec["n8n_status"] = hook_res["mode"]
        self.escalations.insert(0, rec)
        self._save()
        return rec

    def list_escalations(self, limit: int = 100) -> list[dict[str, Any]]:
        if self._use_db():
            return self.db_store.list_escalations(limit=limit)
        return list(self.escalations[:limit])

    def resolve_escalation(self, escalation_id: str, hr_answer: str, published_to_cache: bool = False) -> dict[str, Any] | None:
        if self._use_db():
            return self.db_store.resolve_escalation(escalation_id, hr_answer, published_to_cache=published_to_cache)
        for item in self.escalations:
            if item["escalation_id"] == escalation_id:
                item["status"] = "RESOLVED"
                item["hr_answer"] = hr_answer.strip()
                item["published_to_cache"] = bool(published_to_cache)
                item["resolved_at"] = datetime.now(timezone.utc).isoformat()
                self._save()
                return dict(item)
        return None

    def delete_approval(self, ticket_id: str, con=None) -> bool:
        if self._use_db() and con is None:
            return self.db_store.delete_approval(ticket_id)
        before = len(self.approvals)
        self.approvals = [a for a in self.approvals if a["ticket_id"] != ticket_id]
        removed = len(self.approvals) < before
        if con is not None:
            try:
                cur = con.execute("DELETE FROM approval_requests WHERE ticket_id=%s", (ticket_id,))
                con.commit()
                if cur.rowcount and cur.rowcount > 0:
                    removed = True
            except Exception:
                try:
                    con.rollback()
                except Exception:
                    pass
        if removed:
            self._save()
        return removed

    def clear_approvals(self, scope: str = "all", con=None) -> int:
        if self._use_db() and con is None:
            return self.db_store.clear_approvals(scope=scope)
        sc = (scope or "all").strip().lower()
        before = len(self.approvals)
        if sc == "decided":
            self.approvals = [a for a in self.approvals if a.get("status") == "PENDING"]
        else:
            self.approvals = []
        removed = before - len(self.approvals)
        if con is not None:
            try:
                if sc == "decided":
                    cur = con.execute("DELETE FROM approval_requests WHERE status <> 'PENDING'")
                else:
                    cur = con.execute("DELETE FROM approval_requests")
                con.commit()
                if cur.rowcount and cur.rowcount > removed:
                    removed = cur.rowcount
            except Exception:
                try:
                    con.rollback()
                except Exception:
                    pass
        self._save()
        return removed

    def delete_escalation(self, escalation_id: str) -> bool:
        if self._use_db():
            return self.db_store.delete_escalation(escalation_id)
        before = len(self.escalations)
        self.escalations = [e for e in self.escalations if e["escalation_id"] != escalation_id]
        removed = len(self.escalations) < before
        if removed:
            self._save()
        return removed

    def clear_escalations(self, scope: str = "all") -> int:
        if self._use_db():
            return self.db_store.clear_escalations(scope=scope)
        sc = (scope or "all").strip().lower()
        before = len(self.escalations)
        if sc == "resolved":
            self.escalations = [e for e in self.escalations if e.get("status") != "RESOLVED"]
        else:
            self.escalations = []
        removed = before - len(self.escalations)
        self._save()
        return removed
