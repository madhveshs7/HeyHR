"""Add-Only Neon Postgres Persistence for Policy State, Snapshots, Audit, Approvals, Escalations & Anonymous Safety Counts.

Guarantees:
  - Strictly ADD-ONLY DDL (`CREATE TABLE IF NOT EXISTS`, `CREATE SEQUENCE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`).
    Never drops or alters existing Neon tables (`rag_chunk_embeddings`, `heyhr_users`, `heyhr_claims`, etc.).
  - Database-generated monotonic IDs for approvals (`APR-<seq>`) and escalations (`ESC-<seq>`) so concurrent
    instances can never collide.
  - Atomic `revision` counter on `heyhr_policy_state` so every running instance reloads active chunks,
    versions, and rules immediately whenever another instance edits or rolls back a policy.
  - `heyhr_safety_events` stores ONLY anonymous counts (`event_id`, `kind`, `source`, `created_at`) —
    zero user IDs, zero session IDs, zero message text.
  - Automatic SQLite fallback ONLY for offline unit tests (never counted as Neon proof).
"""
from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import guardrails, pg_conn, safety_reports

PG_CORE_DDL: tuple[str, ...] = (
    "CREATE SEQUENCE IF NOT EXISTS heyhr_approvals_seq START WITH 101 INCREMENT BY 1",
    "CREATE SEQUENCE IF NOT EXISTS heyhr_escalations_seq START WITH 101 INCREMENT BY 1",
    """
    CREATE TABLE IF NOT EXISTS heyhr_approvals (
        ticket_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL DEFAULT '',
        requester_name TEXT NOT NULL DEFAULT 'Employee',
        request_type TEXT NOT NULL,
        domain TEXT NOT NULL DEFAULT 'reimbursement',
        policy_clause TEXT NOT NULL DEFAULT 'Policy',
        approver TEXT NOT NULL,
        summary TEXT NOT NULL,
        user_note TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'PENDING',
        reviewer_remark TEXT NOT NULL DEFAULT '',
        decided_via TEXT NOT NULL DEFAULT '',
        n8n_status TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        decided_at TIMESTAMPTZ
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heyhr_approvals_user ON heyhr_approvals (user_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_heyhr_approvals_session ON heyhr_approvals (session_id, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS heyhr_escalations (
        escalation_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL DEFAULT '',
        domain TEXT NOT NULL DEFAULT 'general',
        question TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'OPEN',
        hr_answer TEXT NOT NULL DEFAULT '',
        published_to_cache BOOLEAN NOT NULL DEFAULT FALSE,
        n8n_status TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        resolved_at TIMESTAMPTZ
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heyhr_escalations_created ON heyhr_escalations (created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS heyhr_safety_events (
        event_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'local',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_policy_state (
        state_key TEXT PRIMARY KEY,
        revision BIGINT NOT NULL DEFAULT 1,
        active_version TEXT NOT NULL,
        source_file TEXT NOT NULL,
        domain_versions_json TEXT NOT NULL,
        chunks_by_domain_json TEXT NOT NULL,
        reimb_rules_json TEXT,
        leave_rules_json TEXT,
        updated_by TEXT NOT NULL DEFAULT 'system',
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_policy_snapshots (
        snapshot_id TEXT PRIMARY KEY,
        domain TEXT NOT NULL,
        version_before TEXT NOT NULL,
        version_after TEXT NOT NULL,
        action TEXT NOT NULL,
        summary TEXT NOT NULL,
        state_json TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_policy_audit (
        audit_id TEXT PRIMARY KEY,
        snapshot_id TEXT NOT NULL,
        domain TEXT NOT NULL,
        label TEXT NOT NULL,
        version_before TEXT NOT NULL,
        version_after TEXT NOT NULL,
        action TEXT NOT NULL,
        target TEXT NOT NULL,
        summary TEXT NOT NULL,
        old_value_json TEXT NOT NULL DEFAULT '{}',
        new_value_json TEXT NOT NULL DEFAULT '{}',
        patch_cost_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heyhr_policy_audit_created ON heyhr_policy_audit (created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS heyhr_chat_sessions (
        session_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT 'New conversation',
        domain TEXT NOT NULL DEFAULT 'reimbursement',
        policy_version TEXT NOT NULL DEFAULT '1.0',
        state_json TEXT NOT NULL DEFAULT '{}',
        turn_count INTEGER NOT NULL DEFAULT 0,
        direct_variable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        all_in_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heyhr_chat_sessions_user ON heyhr_chat_sessions (user_id, updated_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS heyhr_chat_messages (
        message_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES heyhr_chat_sessions(session_id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        turn_index INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        domain TEXT NOT NULL DEFAULT 'reimbursement',
        cited_clauses_json TEXT NOT NULL DEFAULT '[]',
        tier INTEGER,
        model TEXT NOT NULL DEFAULT '',
        config_id TEXT NOT NULL DEFAULT '',
        in_tokens INTEGER NOT NULL DEFAULT 0,
        out_tokens INTEGER NOT NULL DEFAULT 0,
        direct_variable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        local_estimate_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        fixed_infra_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        amortized_ingest_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        all_in_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
        offline_mode BOOLEAN NOT NULL DEFAULT FALSE,
        blocked BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heyhr_chat_messages_session ON heyhr_chat_messages (session_id, turn_index ASC, created_at ASC)",
    "CREATE INDEX IF NOT EXISTS idx_heyhr_chat_messages_created ON heyhr_chat_messages (created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS heyhr_unanswered_topics (
        topic_id TEXT PRIMARY KEY,
        domain TEXT NOT NULL DEFAULT 'general',
        topic_summary TEXT NOT NULL,
        normalized_key TEXT NOT NULL UNIQUE,
        hit_count INTEGER NOT NULL DEFAULT 1,
        first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_heyhr_unanswered_hits ON heyhr_unanswered_topics (hit_count DESC, last_seen_at DESC)",
)

SQLITE_CORE_DDL = """
CREATE TABLE IF NOT EXISTS heyhr_seq_apr (id INTEGER PRIMARY KEY AUTOINCREMENT);
CREATE TABLE IF NOT EXISTS heyhr_seq_esc (id INTEGER PRIMARY KEY AUTOINCREMENT);
CREATE TABLE IF NOT EXISTS heyhr_approvals (
    ticket_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    requester_name TEXT NOT NULL DEFAULT 'Employee',
    request_type TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'reimbursement',
    policy_clause TEXT NOT NULL DEFAULT 'Policy',
    approver TEXT NOT NULL,
    summary TEXT NOT NULL,
    user_note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PENDING',
    reviewer_remark TEXT NOT NULL DEFAULT '',
    decided_via TEXT NOT NULL DEFAULT '',
    n8n_status TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE TABLE IF NOT EXISTS heyhr_escalations (
    escalation_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL DEFAULT 'general',
    question TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    hr_answer TEXT NOT NULL DEFAULT '',
    published_to_cache INTEGER NOT NULL DEFAULT 0,
    n8n_status TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);
CREATE TABLE IF NOT EXISTS heyhr_safety_events (
    event_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'local',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_policy_state (
    state_key TEXT PRIMARY KEY,
    revision INTEGER NOT NULL DEFAULT 1,
    active_version TEXT NOT NULL,
    source_file TEXT NOT NULL,
    domain_versions_json TEXT NOT NULL,
    chunks_by_domain_json TEXT NOT NULL,
    reimb_rules_json TEXT,
    leave_rules_json TEXT,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_policy_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    version_before TEXT NOT NULL,
    version_after TEXT NOT NULL,
    action TEXT NOT NULL,
    summary TEXT NOT NULL,
    state_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_policy_audit (
    audit_id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    label TEXT NOT NULL,
    version_before TEXT NOT NULL,
    version_after TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    summary TEXT NOT NULL,
    old_value_json TEXT NOT NULL DEFAULT '{}',
    new_value_json TEXT NOT NULL DEFAULT '{}',
    patch_cost_inr REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_chat_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT 'New conversation',
    domain TEXT NOT NULL DEFAULT 'reimbursement',
    policy_version TEXT NOT NULL DEFAULT '1.0',
    state_json TEXT NOT NULL DEFAULT '{}',
    turn_count INTEGER NOT NULL DEFAULT 0,
    direct_variable_inr REAL NOT NULL DEFAULT 0,
    all_in_inr REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_chat_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES heyhr_chat_sessions(session_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'reimbursement',
    cited_clauses_json TEXT NOT NULL DEFAULT '[]',
    tier INTEGER,
    model TEXT NOT NULL DEFAULT '',
    config_id TEXT NOT NULL DEFAULT '',
    in_tokens INTEGER NOT NULL DEFAULT 0,
    out_tokens INTEGER NOT NULL DEFAULT 0,
    direct_variable_inr REAL NOT NULL DEFAULT 0,
    local_estimate_inr REAL NOT NULL DEFAULT 0,
    fixed_infra_inr REAL NOT NULL DEFAULT 0,
    amortized_ingest_inr REAL NOT NULL DEFAULT 0,
    all_in_inr REAL NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0,
    offline_mode INTEGER NOT NULL DEFAULT 0,
    blocked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_unanswered_topics (
    topic_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL DEFAULT 'general',
    topic_summary TEXT NOT NULL,
    normalized_key TEXT NOT NULL UNIQUE,
    hit_count INTEGER NOT NULL DEFAULT 1,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);
"""

_EXTRA_STORAGE_REDACT_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    # Spaced/hyphenated Indian & international phone numbers (10+ digits)
    ("PHONE", re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3,5})[\s.\-]\d{3,5}[\s.\-]?\d{3,5}(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)0?[6-9]\d{9}(?!\d)")),
    # Unspaced 12-digit Aadhaar / national ID numbers
    ("AADHAAR", re.compile(r"(?<!\d)\d{12}(?!\d)")),
    # Explicit labeled IDs (employee ID, badge ID, passport, voter ID, SSN, gov ID)
    (
        "ID_NUMBER",
        re.compile(
            r"(?i)\b(?:employee|emp|staff|badge|payroll|passport|voter|gov(?:t|ernment)?|national|tax|ssn|uan|pf)\s*"
            r"(?:id|no\.?|number|#)\s*(?:is\s+|[:=\-]\s*)?([A-Z0-9][A-Z0-9\-/]{3,16})\b"
        ),
    ),
    ("ID_NUMBER", re.compile(r"\b(?:EID|STF|UID|USR)[-_]?\d{3,10}\b", re.I)),
)

_PII_TOKEN_RE = re.compile(r"<(?:EMAIL|PHONE|EMP_ID|PAN|AADHAAR|BANK_ACCT|ID_NUMBER|PERSON|CREDIT_CARD|IBAN_CODE)>")
_UNANSWERED_PERSON_CUE_RE = re.compile(
    r"(?:\bmy\s+name\s+is\b|\bcall\s+me\b|\bi\s+am\s+[A-Z][a-z]{2,}\b|\bi'm\s+[A-Z][a-z]{2,}\b|"
    r"\b(?:mr|mrs|ms|dr)\.\s*[A-Z][a-z]+\b|"
    r"\b(?:my\s+)?(?:manager|boss|lead|supervisor|colleague|coworker|teammate|director)\s+[A-Z][a-z]{2,}\b|"
    r"\b(?:phone|mobile|cell|contact\s+number|email|address|pan|aadhaar|passport|employee\s+id|emp\s*id|salary\s+of)\b)",
)


def redact_sensitive_for_storage(text: str) -> str:
    """Redact emails, phone numbers, PAN, Aadhaar, bank accounts, and ID numbers before DB storage.

    Preserves legitimate policy numbers such as rupee amounts, clause numbers, grades (L1-L5), and nights/days.
    """
    if not text:
        return ""
    masked, _ = guardrails.mask_pii(str(text))
    for label, pat in _EXTRA_STORAGE_REDACT_PATTERNS:
        if label == "ID_NUMBER" and pat.groups >= 1:
            masked = pat.sub(lambda m: m.group(0).replace(m.group(1), "<ID_NUMBER>"), masked)
        else:
            masked = pat.sub(f"<{label}>", masked)
    return masked


def sanitize_unanswered_topic(raw_text: str) -> str | None:
    """Return an anonymous redacted topic summary, or None if the text could identify any person or is a safety report."""
    raw = (raw_text or "").strip()
    if not raw:
        return None
    if safety_reports.detect_local_safety_kind(raw) is not None:
        return None
    redacted = redact_sensitive_for_storage(raw)
    if "@" in redacted or _PII_TOKEN_RE.search(redacted):
        return None
    if _UNANSWERED_PERSON_CUE_RE.search(raw) or _UNANSWERED_PERSON_CUE_RE.search(redacted):
        return None
    compact = re.sub(r"\s+", " ", redacted).strip()
    if len(compact) < 12 or len(compact.split()) < 3:
        return None
    return compact[:160]


def _iso(val: Any) -> Any:
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return val


class NeonPersistenceStore:
    """Thread-safe add-only persistence store backed by Neon Postgres (with offline SQLite fallback)."""

    def __init__(
        self,
        *,
        sqlite_path: Path | None = None,
        force_sqlite: bool = False,
        allow_pg_in_pytest: bool = False,
    ):
        self._force_sqlite = force_sqlite
        self._allow_pg_in_pytest = allow_pg_in_pytest
        self._sqlite_path = sqlite_path or (Path(tempfile.gettempdir()) / "heyhr_persistence.db")
        self._lock = threading.RLock()
        self._pg_conn: Any = None
        self._dsn: str | None = None
        self._backend: str = "uninitialized"
        self._ready: bool = False

    def close(self) -> None:
        with self._lock:
            if self._pg_conn is not None:
                try:
                    self._pg_conn.close()
                except Exception:
                    pass
                self._pg_conn = None

    def _get_pg(self):
        with self._lock:
            con = self._pg_conn
            if con is not None and not getattr(con, "closed", False) and not getattr(con, "broken", False):
                return con
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass
                self._pg_conn = None
            assert self._dsn is not None
            con = pg_conn.connect_pg(self._dsn, dict_rows=True, autocommit=True, connect_timeout=12)
            self._pg_conn = con
            return con

    def _reset_pg(self) -> None:
        with self._lock:
            if self._pg_conn is not None:
                try:
                    self._pg_conn.close()
                except Exception:
                    pass
                self._pg_conn = None

    def _connect_sqlite(self):
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(self._sqlite_path), check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            dsn, kind = (
                (None, "sqlite_fallback")
                if self._force_sqlite
                else pg_conn.resolve_pg_dsn(allow_in_pytest=self._allow_pg_in_pytest)
            )
            if dsn:
                try:
                    self._dsn = dsn
                    con = self._get_pg()
                    for stmt in PG_CORE_DDL:
                        con.execute(stmt)
                    self._backend = kind
                    self._ready = True
                    return
                except Exception:
                    self._reset_pg()
                    self._dsn = None
            with self._connect_sqlite() as con:
                con.executescript(SQLITE_CORE_DDL)
                con.commit()
            self._dsn = None
            self._backend = "sqlite_fallback"
            self._ready = True

    @property
    def backend(self) -> str:
        self._ensure_ready()
        return self._backend

    @property
    def is_postgres(self) -> bool:
        self._ensure_ready()
        return self._dsn is not None

    def _pg_exec(self, fn):
        """Execute a callable receiving a reusable PG connection, retrying once on stale/closed socket."""
        for attempt in range(2):
            try:
                with self._lock:
                    con = self._get_pg()
                    return fn(con)
            except Exception:
                self._reset_pg()
                if attempt == 1:
                    raise

    # ------------------------------------------------------------------
    # ANONYMOUS SAFETY EVENTS (ZERO user_id, ZERO session_id, ZERO text)
    # ------------------------------------------------------------------
    def record_safety_event(self, kind: str, source: str = "local") -> str:
        self._ensure_ready()
        eid = f"SEV-{uuid.uuid4().hex[:10].upper()}"
        k = "self_harm" if str(kind or "").strip().lower() == "self_harm" else "harassment"
        src = (source or "local").strip()[:32]
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            self._pg_exec(
                lambda con: con.execute(
                    "INSERT INTO heyhr_safety_events (event_id, kind, source) VALUES (%s, %s, %s)",
                    (eid, k, src),
                )
            )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    "INSERT INTO heyhr_safety_events (event_id, kind, source, created_at) VALUES (?, ?, ?, ?)",
                    (eid, k, src, now_iso),
                )
                con.commit()
        return eid

    def get_safety_event_counts(self) -> dict[str, int]:
        self._ensure_ready()
        if self._dsn:
            rows = self._pg_exec(
                lambda con: con.execute(
                    "SELECT kind, COUNT(*) AS cnt FROM heyhr_safety_events GROUP BY kind"
                ).fetchall()
            )
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    "SELECT kind, COUNT(*) AS cnt FROM heyhr_safety_events GROUP BY kind"
                ).fetchall()
        counts = {"harassment": 0, "self_harm": 0, "total": 0}
        for r in rows:
            k = str(r["kind"])
            c = int(r["cnt"] or 0)
            if k in counts:
                counts[k] = c
            counts["total"] += c
        return counts

    # ------------------------------------------------------------------
    # APPROVALS (DB-GENERATED MONOTONIC IDs)
    # ------------------------------------------------------------------
    def create_approval(
        self,
        *,
        session_id: str,
        user_id: str,
        requester_name: str,
        request_type: str,
        domain: str,
        policy_clause: str,
        approver: str,
        summary: str,
        user_note: str,
        n8n_status: str = "",
    ) -> dict[str, Any]:
        self._ensure_ready()
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            def _do(con):
                seq_row = con.execute("SELECT nextval('heyhr_approvals_seq') AS n").fetchone()
                tid = f"APR-{int(seq_row['n'])}"
                row = con.execute(
                    """
                    INSERT INTO heyhr_approvals (
                        ticket_id, session_id, user_id, requester_name, request_type, domain,
                        policy_clause, approver, summary, user_note, status, n8n_status
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'PENDING',%s)
                    RETURNING *
                    """,
                    (
                        tid, session_id, user_id, requester_name, request_type, domain,
                        policy_clause, approver, summary, user_note, n8n_status,
                    ),
                ).fetchone()
                return dict(row)
            d = self._pg_exec(_do)
            d["created_at"] = _iso(d.get("created_at"))
            d["decided_at"] = _iso(d.get("decided_at"))
            return d

        with self._connect_sqlite() as con:
            cur = con.execute("INSERT INTO heyhr_seq_apr DEFAULT VALUES")
            tid = f"APR-{100 + int(cur.lastrowid)}"
            con.execute(
                """
                INSERT INTO heyhr_approvals (
                    ticket_id, session_id, user_id, requester_name, request_type, domain,
                    policy_clause, approver, summary, user_note, status, reviewer_remark,
                    decided_via, n8n_status, created_at, decided_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,'PENDING','','',?,?,NULL)
                """,
                (
                    tid, session_id, user_id, requester_name, request_type, domain,
                    policy_clause, approver, summary, user_note, n8n_status, now_iso,
                ),
            )
            con.commit()
            row = con.execute("SELECT * FROM heyhr_approvals WHERE ticket_id=?", (tid,)).fetchone()
            return dict(row)

    def update_approval_n8n_status(self, ticket_id: str, n8n_status: str) -> None:
        self._ensure_ready()
        if self._dsn:
            self._pg_exec(
                lambda con: con.execute(
                    "UPDATE heyhr_approvals SET n8n_status=%s WHERE ticket_id=%s",
                    (n8n_status, ticket_id),
                )
            )
        else:
            with self._connect_sqlite() as con:
                con.execute("UPDATE heyhr_approvals SET n8n_status=? WHERE ticket_id=?", (n8n_status, ticket_id))
                con.commit()

    def list_approvals(
        self,
        *,
        status: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        self._ensure_ready()
        ph = "%s" if self._dsn else "?"
        where, params = [], []
        if status and status.upper() != "ALL":
            where.append(f"UPPER(status) = {ph}")
            params.append(status.upper())
        if session_id:
            where.append(f"session_id = {ph}")
            params.append(session_id)
        if user_id:
            where.append(f"user_id = {ph}")
            params.append(user_id)
        wsql = ("WHERE " + " AND ".join(where)) if where else ""
        sql = f"SELECT * FROM heyhr_approvals {wsql} ORDER BY created_at DESC LIMIT {ph}"
        params.append(limit)
        if self._dsn:
            rows = self._pg_exec(lambda con: con.execute(sql, tuple(params)).fetchall())
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(sql, tuple(params)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _iso(d.get("created_at"))
            d["decided_at"] = _iso(d.get("decided_at"))
            out.append(d)
        return out

    def decide_approval(
        self,
        ticket_id: str,
        decision: str,
        reviewer_remark: str = "",
        source: str = "admin_ui",
    ) -> dict[str, Any] | None:
        self._ensure_ready()
        dec = decision.strip().upper()
        if dec not in ("APPROVED", "REJECTED"):
            raise ValueError("Decision must be APPROVED or REJECTED")
        rem = (reviewer_remark or "").strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    """
                    UPDATE heyhr_approvals
                    SET status=%s, reviewer_remark=%s, decided_via=%s, decided_at=NOW()
                    WHERE ticket_id=%s
                    RETURNING *
                    """,
                    (dec, rem, source, ticket_id),
                ).fetchone()
            )
            if not row:
                return None
            d = dict(row)
            d["created_at"] = _iso(d.get("created_at"))
            d["decided_at"] = _iso(d.get("decided_at"))
            return d
        with self._connect_sqlite() as con:
            cur = con.execute(
                """
                UPDATE heyhr_approvals
                SET status=?, reviewer_remark=?, decided_via=?, decided_at=?
                WHERE ticket_id=?
                """,
                (dec, rem, source, now_iso, ticket_id),
            )
            con.commit()
            if not cur.rowcount:
                return None
            row = con.execute("SELECT * FROM heyhr_approvals WHERE ticket_id=?", (ticket_id,)).fetchone()
            return dict(row) if row else None

    def delete_approval(self, ticket_id: str) -> bool:
        self._ensure_ready()
        if self._dsn:
            rc = self._pg_exec(
                lambda con: con.execute("DELETE FROM heyhr_approvals WHERE ticket_id=%s", (ticket_id,)).rowcount
            )
            return bool(rc and rc > 0)
        with self._connect_sqlite() as con:
            cur = con.execute("DELETE FROM heyhr_approvals WHERE ticket_id=?", (ticket_id,))
            con.commit()
            return bool(cur.rowcount and cur.rowcount > 0)

    def clear_approvals(self, scope: str = "all") -> int:
        self._ensure_ready()
        sc = (scope or "all").strip().lower()
        sql = "DELETE FROM heyhr_approvals WHERE status <> 'PENDING'" if sc == "decided" else "DELETE FROM heyhr_approvals"
        if self._dsn:
            return int(self._pg_exec(lambda con: con.execute(sql).rowcount) or 0)
        with self._connect_sqlite() as con:
            cur = con.execute(sql)
            con.commit()
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # ESCALATIONS (DB-GENERATED MONOTONIC IDs)
    # ------------------------------------------------------------------
    def create_escalation(
        self,
        *,
        session_id: str,
        user_id: str,
        domain: str,
        question: str,
        n8n_status: str = "",
    ) -> dict[str, Any]:
        self._ensure_ready()
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            def _do(con):
                seq_row = con.execute("SELECT nextval('heyhr_escalations_seq') AS n").fetchone()
                eid = f"ESC-{int(seq_row['n'])}"
                row = con.execute(
                    """
                    INSERT INTO heyhr_escalations (
                        escalation_id, session_id, user_id, domain, question, status, n8n_status
                    ) VALUES (%s,%s,%s,%s,%s,'OPEN',%s)
                    RETURNING *
                    """,
                    (eid, session_id, user_id, domain, question, n8n_status),
                ).fetchone()
                return dict(row)
            d = self._pg_exec(_do)
            d["created_at"] = _iso(d.get("created_at"))
            d["resolved_at"] = _iso(d.get("resolved_at"))
            d["published_to_cache"] = bool(d.get("published_to_cache"))
            return d

        with self._connect_sqlite() as con:
            cur = con.execute("INSERT INTO heyhr_seq_esc DEFAULT VALUES")
            eid = f"ESC-{100 + int(cur.lastrowid)}"
            con.execute(
                """
                INSERT INTO heyhr_escalations (
                    escalation_id, session_id, user_id, domain, question, status,
                    hr_answer, published_to_cache, n8n_status, created_at, resolved_at
                ) VALUES (?,?,?,?,?,'OPEN','',0,?,?,NULL)
                """,
                (eid, session_id, user_id, domain, question, n8n_status, now_iso),
            )
            con.commit()
            row = con.execute("SELECT * FROM heyhr_escalations WHERE escalation_id=?", (eid,)).fetchone()
            d = dict(row)
            d["published_to_cache"] = bool(d.get("published_to_cache"))
            return d

    def update_escalation_n8n_status(self, escalation_id: str, n8n_status: str) -> None:
        self._ensure_ready()
        if self._dsn:
            self._pg_exec(
                lambda con: con.execute(
                    "UPDATE heyhr_escalations SET n8n_status=%s WHERE escalation_id=%s",
                    (n8n_status, escalation_id),
                )
            )
        else:
            with self._connect_sqlite() as con:
                con.execute("UPDATE heyhr_escalations SET n8n_status=? WHERE escalation_id=?", (n8n_status, escalation_id))
                con.commit()

    def list_escalations(self, limit: int = 100) -> list[dict[str, Any]]:
        self._ensure_ready()
        if self._dsn:
            rows = self._pg_exec(
                lambda con: con.execute(
                    "SELECT * FROM heyhr_escalations ORDER BY created_at DESC LIMIT %s", (limit,)
                ).fetchall()
            )
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    "SELECT * FROM heyhr_escalations ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _iso(d.get("created_at"))
            d["resolved_at"] = _iso(d.get("resolved_at"))
            d["published_to_cache"] = bool(d.get("published_to_cache"))
            out.append(d)
        return out

    def resolve_escalation(
        self, escalation_id: str, hr_answer: str, *, published_to_cache: bool = False
    ) -> dict[str, Any] | None:
        self._ensure_ready()
        ans = (hr_answer or "").strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    """
                    UPDATE heyhr_escalations
                    SET status='RESOLVED', hr_answer=%s, published_to_cache=%s, resolved_at=NOW()
                    WHERE escalation_id=%s
                    RETURNING *
                    """,
                    (ans, bool(published_to_cache), escalation_id),
                ).fetchone()
            )
            if not row:
                return None
            d = dict(row)
            d["created_at"] = _iso(d.get("created_at"))
            d["resolved_at"] = _iso(d.get("resolved_at"))
            d["published_to_cache"] = bool(d.get("published_to_cache"))
            return d
        with self._connect_sqlite() as con:
            cur = con.execute(
                """
                UPDATE heyhr_escalations
                SET status='RESOLVED', hr_answer=?, published_to_cache=?, resolved_at=?
                WHERE escalation_id=?
                """,
                (ans, 1 if published_to_cache else 0, now_iso, escalation_id),
            )
            con.commit()
            if not cur.rowcount:
                return None
            row = con.execute("SELECT * FROM heyhr_escalations WHERE escalation_id=?", (escalation_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["published_to_cache"] = bool(d.get("published_to_cache"))
            return d

    def delete_escalation(self, escalation_id: str) -> bool:
        self._ensure_ready()
        if self._dsn:
            rc = self._pg_exec(
                lambda con: con.execute("DELETE FROM heyhr_escalations WHERE escalation_id=%s", (escalation_id,)).rowcount
            )
            return bool(rc and rc > 0)
        with self._connect_sqlite() as con:
            cur = con.execute("DELETE FROM heyhr_escalations WHERE escalation_id=?", (escalation_id,))
            con.commit()
            return bool(cur.rowcount and cur.rowcount > 0)

    def clear_escalations(self, scope: str = "all") -> int:
        self._ensure_ready()
        sc = (scope or "all").strip().lower()
        sql = "DELETE FROM heyhr_escalations WHERE status = 'RESOLVED'" if sc == "resolved" else "DELETE FROM heyhr_escalations"
        if self._dsn:
            return int(self._pg_exec(lambda con: con.execute(sql).rowcount) or 0)
        with self._connect_sqlite() as con:
            cur = con.execute(sql)
            con.commit()
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # POLICY STATE (CROSS-INSTANCE REVISION RELOAD), SNAPSHOTS & AUDIT
    # ------------------------------------------------------------------
    def get_policy_revision(self) -> int | None:
        self._ensure_ready()
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    "SELECT revision FROM heyhr_policy_state WHERE state_key='active'"
                ).fetchone()
            )
        else:
            with self._connect_sqlite() as con:
                row = con.execute(
                    "SELECT revision FROM heyhr_policy_state WHERE state_key='active'"
                ).fetchone()
        return int(row["revision"]) if row else None

    def load_policy_state(self) -> dict[str, Any] | None:
        self._ensure_ready()
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    "SELECT * FROM heyhr_policy_state WHERE state_key='active'"
                ).fetchone()
            )
        else:
            with self._connect_sqlite() as con:
                row = con.execute(
                    "SELECT * FROM heyhr_policy_state WHERE state_key='active'"
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        return {
            "revision": int(d["revision"]),
            "active_version": str(d["active_version"]),
            "source_file": str(d["source_file"]),
            "domain_versions": json.loads(d["domain_versions_json"] or "{}"),
            "chunks_by_domain": json.loads(d["chunks_by_domain_json"] or "{}"),
            "reimb_rules": json.loads(d["reimb_rules_json"]) if d.get("reimb_rules_json") else None,
            "leave_rules": json.loads(d["leave_rules_json"]) if d.get("leave_rules_json") else None,
            "updated_by": str(d.get("updated_by") or "system"),
            "updated_at": _iso(d.get("updated_at")),
        }

    def seed_policy_state_if_empty(
        self,
        *,
        active_version: str,
        source_file: str,
        domain_versions: dict[str, str],
        chunks_by_domain: dict[str, list[dict[str, Any]]],
        reimb_rules: dict[str, Any] | None,
        leave_rules: dict[str, Any] | None,
    ) -> int:
        """Insert initial policy state ONLY if no active row exists; returns current revision."""
        self._ensure_ready()
        now_iso = datetime.now(timezone.utc).isoformat()
        dv_j = json.dumps(domain_versions, ensure_ascii=False)
        ch_j = json.dumps(chunks_by_domain, ensure_ascii=False)
        rr_j = json.dumps(reimb_rules, ensure_ascii=False) if reimb_rules is not None else None
        lr_j = json.dumps(leave_rules, ensure_ascii=False) if leave_rules is not None else None
        if self._dsn:
            def _do(con):
                con.execute(
                    """
                    INSERT INTO heyhr_policy_state (
                        state_key, revision, active_version, source_file,
                        domain_versions_json, chunks_by_domain_json,
                        reimb_rules_json, leave_rules_json, updated_by
                    ) VALUES ('active', 1, %s, %s, %s, %s, %s, %s, 'system_seed')
                    ON CONFLICT (state_key) DO NOTHING
                    """,
                    (str(active_version), source_file, dv_j, ch_j, rr_j, lr_j),
                )
                r = con.execute("SELECT revision FROM heyhr_policy_state WHERE state_key='active'").fetchone()
                return int(r["revision"]) if r else 1
            return self._pg_exec(_do)

        with self._connect_sqlite() as con:
            con.execute(
                """
                INSERT OR IGNORE INTO heyhr_policy_state (
                    state_key, revision, active_version, source_file,
                    domain_versions_json, chunks_by_domain_json,
                    reimb_rules_json, leave_rules_json, updated_by, updated_at
                ) VALUES ('active', 1, ?, ?, ?, ?, ?, ?, 'system_seed', ?)
                """,
                (str(active_version), source_file, dv_j, ch_j, rr_j, lr_j, now_iso),
            )
            con.commit()
            r = con.execute("SELECT revision FROM heyhr_policy_state WHERE state_key='active'").fetchone()
            return int(r["revision"]) if r else 1

    def save_policy_state(
        self,
        *,
        active_version: str,
        source_file: str,
        domain_versions: dict[str, str],
        chunks_by_domain: dict[str, list[dict[str, Any]]],
        reimb_rules: dict[str, Any] | None,
        leave_rules: dict[str, Any] | None,
        updated_by: str = "admin",
    ) -> int:
        """Persist active policy state and atomically bump `revision` so all instances reload."""
        self._ensure_ready()
        now_iso = datetime.now(timezone.utc).isoformat()
        dv_j = json.dumps(domain_versions, ensure_ascii=False)
        ch_j = json.dumps(chunks_by_domain, ensure_ascii=False)
        rr_j = json.dumps(reimb_rules, ensure_ascii=False) if reimb_rules is not None else None
        lr_j = json.dumps(leave_rules, ensure_ascii=False) if leave_rules is not None else None
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    """
                    INSERT INTO heyhr_policy_state (
                        state_key, revision, active_version, source_file,
                        domain_versions_json, chunks_by_domain_json,
                        reimb_rules_json, leave_rules_json, updated_by, updated_at
                    ) VALUES ('active', 1, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (state_key) DO UPDATE SET
                        revision = heyhr_policy_state.revision + 1,
                        active_version = EXCLUDED.active_version,
                        source_file = EXCLUDED.source_file,
                        domain_versions_json = EXCLUDED.domain_versions_json,
                        chunks_by_domain_json = EXCLUDED.chunks_by_domain_json,
                        reimb_rules_json = EXCLUDED.reimb_rules_json,
                        leave_rules_json = EXCLUDED.leave_rules_json,
                        updated_by = EXCLUDED.updated_by,
                        updated_at = NOW()
                    RETURNING revision
                    """,
                    (str(active_version), source_file, dv_j, ch_j, rr_j, lr_j, updated_by),
                ).fetchone()
            )
            return int(row["revision"])

        with self._connect_sqlite() as con:
            cur_r = con.execute("SELECT revision FROM heyhr_policy_state WHERE state_key='active'").fetchone()
            next_rev = (int(cur_r["revision"]) + 1) if cur_r else 1
            con.execute(
                """
                INSERT OR REPLACE INTO heyhr_policy_state (
                    state_key, revision, active_version, source_file,
                    domain_versions_json, chunks_by_domain_json,
                    reimb_rules_json, leave_rules_json, updated_by, updated_at
                ) VALUES ('active', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (next_rev, str(active_version), source_file, dv_j, ch_j, rr_j, lr_j, updated_by, now_iso),
            )
            con.commit()
            return next_rev

    def save_policy_snapshot_and_audit(
        self,
        *,
        snapshot_id: str,
        audit_id: str,
        domain: str,
        label: str,
        version_before: str,
        version_after: str,
        action: str,
        target: str,
        summary: str,
        old_value: Any,
        new_value: Any,
        state_snapshot: dict[str, Any],
        patch_cost_inr: float = 0.0,
        ts: str | None = None,
    ) -> None:
        self._ensure_ready()
        now_iso = ts or datetime.now(timezone.utc).isoformat()
        state_j = json.dumps(state_snapshot, default=str, ensure_ascii=False)
        old_j = json.dumps(old_value, default=str, ensure_ascii=False)
        new_j = json.dumps(new_value, default=str, ensure_ascii=False)
        if self._dsn:
            def _do(con):
                con.execute(
                    """
                    INSERT INTO heyhr_policy_snapshots (
                        snapshot_id, domain, version_before, version_after, action, summary, state_json
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (snapshot_id) DO NOTHING
                    """,
                    (snapshot_id, domain, str(version_before), str(version_after), action, summary, state_j),
                )
                con.execute(
                    """
                    INSERT INTO heyhr_policy_audit (
                        audit_id, snapshot_id, domain, label, version_before, version_after,
                        action, target, summary, old_value_json, new_value_json, patch_cost_inr
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (audit_id) DO NOTHING
                    """,
                    (
                        audit_id, snapshot_id, domain, label, str(version_before), str(version_after),
                        action, target, summary, old_j, new_j, round(float(patch_cost_inr), 6),
                    ),
                )
            self._pg_exec(_do)
            return

        with self._connect_sqlite() as con:
            con.execute(
                """
                INSERT OR IGNORE INTO heyhr_policy_snapshots (
                    snapshot_id, domain, version_before, version_after, action, summary, state_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?)
                """,
                (snapshot_id, domain, str(version_before), str(version_after), action, summary, state_j, now_iso),
            )
            con.execute(
                """
                INSERT OR IGNORE INTO heyhr_policy_audit (
                    audit_id, snapshot_id, domain, label, version_before, version_after,
                    action, target, summary, old_value_json, new_value_json, patch_cost_inr, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    audit_id, snapshot_id, domain, label, str(version_before), str(version_after),
                    action, target, summary, old_j, new_j, round(float(patch_cost_inr), 6), now_iso,
                ),
            )
            con.commit()

    def get_policy_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        self._ensure_ready()
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    "SELECT * FROM heyhr_policy_snapshots WHERE snapshot_id=%s", (snapshot_id,)
                ).fetchone()
            )
        else:
            with self._connect_sqlite() as con:
                row = con.execute(
                    "SELECT * FROM heyhr_policy_snapshots WHERE snapshot_id=?", (snapshot_id,)
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        return {
            "snapshot_id": d["snapshot_id"],
            "domain": d["domain"],
            "version": d["version_before"],
            "version_after": d["version_after"],
            "action": d["action"],
            "summary": d["summary"],
            "ts": _iso(d.get("created_at")),
            "state": json.loads(d["state_json"]),
        }

    def list_policy_audit(self, limit: int = 25) -> list[dict[str, Any]]:
        self._ensure_ready()
        if self._dsn:
            rows = self._pg_exec(
                lambda con: con.execute(
                    "SELECT * FROM heyhr_policy_audit ORDER BY created_at DESC LIMIT %s", (limit,)
                ).fetchall()
            )
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    "SELECT * FROM heyhr_policy_audit ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            out.append({
                "audit_id": d["audit_id"],
                "snapshot_id": d["snapshot_id"],
                "domain": d["domain"],
                "label": d["label"],
                "version_before": d["version_before"],
                "version_after": d["version_after"],
                "action": d["action"],
                "target": d["target"],
                "summary": d["summary"],
                "old_value": json.loads(d["old_value_json"] or "{}"),
                "new_value": json.loads(d["new_value_json"] or "{}"),
                "patch_cost_inr": float(d.get("patch_cost_inr") or 0.0),
                "ts": _iso(d.get("created_at")),
            })
        return out

    # ------------------------------------------------------------------
    # PERMANENT CHAT SESSIONS & MESSAGES (PER-USER ISOLATED + REDACTED)
    # ------------------------------------------------------------------
    def get_chat_session_owner(self, session_id: str) -> str | None:
        self._ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            return None
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    "SELECT user_id FROM heyhr_chat_sessions WHERE session_id=%s", (sid,)
                ).fetchone()
            )
        else:
            with self._connect_sqlite() as con:
                row = con.execute(
                    "SELECT user_id FROM heyhr_chat_sessions WHERE session_id=?", (sid,)
                ).fetchone()
        return str(row["user_id"]) if row and row["user_id"] else None

    def get_chat_session(self, session_id: str, user_id: str | None = None) -> dict[str, Any] | None:
        self._ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            return None
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    "SELECT * FROM heyhr_chat_sessions WHERE session_id=%s", (sid,)
                ).fetchone()
            )
        else:
            with self._connect_sqlite() as con:
                row = con.execute(
                    "SELECT * FROM heyhr_chat_sessions WHERE session_id=?", (sid,)
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        if user_id and d["user_id"] != user_id:
            return None
        d["created_at"] = _iso(d.get("created_at"))
        d["updated_at"] = _iso(d.get("updated_at"))
        d["direct_variable_inr"] = float(d.get("direct_variable_inr") or 0.0)
        d["all_in_inr"] = float(d.get("all_in_inr") or 0.0)
        d["turn_count"] = int(d.get("turn_count") or 0)
        return d

    def list_chat_sessions(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_ready()
        uid = (user_id or "").strip()
        if not uid:
            return []
        if self._dsn:
            rows = self._pg_exec(
                lambda con: con.execute(
                    """
                    SELECT session_id, user_id, title, domain, policy_version, turn_count,
                           direct_variable_inr, all_in_inr, created_at, updated_at
                    FROM heyhr_chat_sessions
                    WHERE user_id=%s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (uid, limit),
                ).fetchall()
            )
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    """
                    SELECT session_id, user_id, title, domain, policy_version, turn_count,
                           direct_variable_inr, all_in_inr, created_at, updated_at
                    FROM heyhr_chat_sessions
                    WHERE user_id=?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (uid, limit),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _iso(d.get("created_at"))
            d["updated_at"] = _iso(d.get("updated_at"))
            d["direct_variable_inr"] = float(d.get("direct_variable_inr") or 0.0)
            d["all_in_inr"] = float(d.get("all_in_inr") or 0.0)
            d["turn_count"] = int(d.get("turn_count") or 0)
            out.append(d)
        return out

    def list_chat_messages(self, session_id: str, user_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        self._ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            return []
        if user_id:
            owner = self.get_chat_session_owner(sid)
            if owner != user_id:
                return []
        if self._dsn:
            rows = self._pg_exec(
                lambda con: con.execute(
                    """
                    SELECT * FROM heyhr_chat_messages
                    WHERE session_id=%s
                    ORDER BY turn_index ASC, CASE WHEN role='user' THEN 0 ELSE 1 END ASC, created_at ASC
                    LIMIT %s
                    """,
                    (sid, limit),
                ).fetchall()
            )
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    """
                    SELECT * FROM heyhr_chat_messages
                    WHERE session_id=?
                    ORDER BY turn_index ASC, CASE WHEN role='user' THEN 0 ELSE 1 END ASC, created_at ASC
                    LIMIT ?
                    """,
                    (sid, limit),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["cited_clauses"] = json.loads(d.pop("cited_clauses_json", "[]") or "[]")
            d["offline_mode"] = bool(d.get("offline_mode"))
            d["blocked"] = bool(d.get("blocked"))
            d["created_at"] = _iso(d.get("created_at"))
            out.append(d)
        return out

    def save_chat_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        turn_index: int,
        user_content: str,
        assistant_content: str,
        domain: str,
        policy_version: str,
        state_json: str,
        cited_clauses: list[str] | None = None,
        tier: int | None = None,
        model: str = "",
        config_id: str = "",
        in_tokens: int = 0,
        out_tokens: int = 0,
        direct_variable_inr: float = 0.0,
        local_estimate_inr: float = 0.0,
        fixed_infra_inr: float = 0.0,
        amortized_ingest_inr: float = 0.0,
        all_in_inr: float = 0.0,
        latency_ms: float = 0.0,
        offline_mode: bool = False,
        blocked: bool = False,
    ) -> dict[str, Any]:
        """Persist a verified non-safety chat turn atomically with phone/ID redaction and ownership checks."""
        self._ensure_ready()
        sid = (session_id or "").strip()
        uid = (user_id or "").strip()
        if not sid or not uid:
            raise ValueError("session_id and user_id are required to persist chat turns.")
        existing_owner = self.get_chat_session_owner(sid)
        if existing_owner is not None and existing_owner != uid:
            raise PermissionError("Chat session belongs to another user.")

        safe_user = redact_sensitive_for_storage(user_content)
        safe_title_raw = re.sub(r"\s+", " ", safe_user).strip()
        default_title = (safe_title_raw[:54].rstrip() + "…") if len(safe_title_raw) > 55 else (safe_title_raw or "New conversation")
        clauses_j = json.dumps(list(cited_clauses or []), ensure_ascii=False)
        now_iso = datetime.now(timezone.utc).isoformat()
        u_mid = f"MSG-{uuid.uuid4().hex[:12].upper()}"
        a_mid = f"MSG-{uuid.uuid4().hex[:12].upper()}"

        if self._dsn:
            def _do(con):
                con.execute(
                    """
                    INSERT INTO heyhr_chat_sessions (
                        session_id, user_id, title, domain, policy_version, state_json,
                        turn_count, direct_variable_inr, all_in_inr, created_at, updated_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,1,%s,%s,NOW(),NOW())
                    ON CONFLICT (session_id) DO UPDATE SET
                        domain = EXCLUDED.domain,
                        policy_version = EXCLUDED.policy_version,
                        state_json = EXCLUDED.state_json,
                        turn_count = GREATEST(heyhr_chat_sessions.turn_count + 1, %s),
                        direct_variable_inr = heyhr_chat_sessions.direct_variable_inr + EXCLUDED.direct_variable_inr,
                        all_in_inr = heyhr_chat_sessions.all_in_inr + EXCLUDED.all_in_inr,
                        title = CASE
                            WHEN heyhr_chat_sessions.title = '' OR heyhr_chat_sessions.title = 'New conversation'
                            THEN EXCLUDED.title ELSE heyhr_chat_sessions.title END,
                        updated_at = NOW()
                    """,
                    (
                        sid, uid, default_title, domain, str(policy_version), state_json,
                        float(direct_variable_inr), float(all_in_inr), int(turn_index),
                    ),
                )
                con.execute(
                    """
                    INSERT INTO heyhr_chat_messages (
                        message_id, session_id, user_id, turn_index, role, content, domain,
                        cited_clauses_json, tier, model, config_id, in_tokens, out_tokens,
                        direct_variable_inr, local_estimate_inr, fixed_infra_inr, amortized_ingest_inr,
                        all_in_inr, latency_ms, offline_mode, blocked
                    ) VALUES (%s,%s,%s,%s,'user',%s,%s,'[]',NULL,'',%s,0,0,0,0,0,0,0,0,FALSE,FALSE)
                    """,
                    (u_mid, sid, uid, int(turn_index), safe_user, domain, config_id),
                )
                con.execute(
                    """
                    INSERT INTO heyhr_chat_messages (
                        message_id, session_id, user_id, turn_index, role, content, domain,
                        cited_clauses_json, tier, model, config_id, in_tokens, out_tokens,
                        direct_variable_inr, local_estimate_inr, fixed_infra_inr, amortized_ingest_inr,
                        all_in_inr, latency_ms, offline_mode, blocked
                    ) VALUES (%s,%s,%s,%s,'assistant',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (
                        a_mid, sid, uid, int(turn_index), assistant_content, domain, clauses_j,
                        tier, model, config_id, int(in_tokens), int(out_tokens),
                        float(direct_variable_inr), float(local_estimate_inr), float(fixed_infra_inr),
                        float(amortized_ingest_inr), float(all_in_inr), float(latency_ms),
                        bool(offline_mode), bool(blocked),
                    ),
                )
            self._pg_exec(_do)
            return {"session_id": sid, "user_message_id": u_mid, "assistant_message_id": a_mid}

        with self._connect_sqlite() as con:
            existing = con.execute(
                "SELECT title, turn_count, direct_variable_inr, all_in_inr FROM heyhr_chat_sessions WHERE session_id=?",
                (sid,),
            ).fetchone()
            if existing is None:
                con.execute(
                    """
                    INSERT INTO heyhr_chat_sessions (
                        session_id, user_id, title, domain, policy_version, state_json,
                        turn_count, direct_variable_inr, all_in_inr, created_at, updated_at
                    ) VALUES (?,?,?,?,?,?,1,?,?,?,?)
                    """,
                    (
                        sid, uid, default_title, domain, str(policy_version), state_json,
                        float(direct_variable_inr), float(all_in_inr), now_iso, now_iso,
                    ),
                )
            else:
                kept_title = existing["title"] if (existing["title"] and existing["title"] != "New conversation") else default_title
                new_turns = max(int(existing["turn_count"] or 0) + 1, int(turn_index))
                con.execute(
                    """
                    UPDATE heyhr_chat_sessions
                    SET title=?, domain=?, policy_version=?, state_json=?, turn_count=?,
                        direct_variable_inr=?, all_in_inr=?, updated_at=?
                    WHERE session_id=?
                    """,
                    (
                        kept_title, domain, str(policy_version), state_json, new_turns,
                        float(existing["direct_variable_inr"] or 0.0) + float(direct_variable_inr),
                        float(existing["all_in_inr"] or 0.0) + float(all_in_inr),
                        now_iso, sid,
                    ),
                )
            con.execute(
                """
                INSERT INTO heyhr_chat_messages (
                    message_id, session_id, user_id, turn_index, role, content, domain,
                    cited_clauses_json, tier, model, config_id, in_tokens, out_tokens,
                    direct_variable_inr, local_estimate_inr, fixed_infra_inr, amortized_ingest_inr,
                    all_in_inr, latency_ms, offline_mode, blocked, created_at
                ) VALUES (?,?,?,?,'user',?,?,'[]',NULL,'',?,0,0,0,0,0,0,0,0,0,0,?)
                """,
                (u_mid, sid, uid, int(turn_index), safe_user, domain, config_id, now_iso),
            )
            con.execute(
                """
                INSERT INTO heyhr_chat_messages (
                    message_id, session_id, user_id, turn_index, role, content, domain,
                    cited_clauses_json, tier, model, config_id, in_tokens, out_tokens,
                    direct_variable_inr, local_estimate_inr, fixed_infra_inr, amortized_ingest_inr,
                    all_in_inr, latency_ms, offline_mode, blocked, created_at
                ) VALUES (?,?,?,?,'assistant',?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    a_mid, sid, uid, int(turn_index), assistant_content, domain, clauses_j,
                    tier, model, config_id, int(in_tokens), int(out_tokens),
                    float(direct_variable_inr), float(local_estimate_inr), float(fixed_infra_inr),
                    float(amortized_ingest_inr), float(all_in_inr), float(latency_ms),
                    1 if offline_mode else 0, 1 if blocked else 0, now_iso,
                ),
            )
            con.commit()
        return {"session_id": sid, "user_message_id": u_mid, "assistant_message_id": a_mid}

    def delete_chat_session(self, session_id: str, *, user_id: str | None = None, allow_admin: bool = False) -> bool:
        """Delete a chat session and cascade-delete its messages. Never affects heyhr_safety_events."""
        self._ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            return False
        owner = self.get_chat_session_owner(sid)
        if owner is None:
            return False
        if not allow_admin and (not user_id or owner != user_id):
            raise PermissionError("Cannot delete another user's chat session.")
        if self._dsn:
            n = self._pg_exec(
                lambda con: con.execute("DELETE FROM heyhr_chat_sessions WHERE session_id=%s", (sid,)).rowcount
            )
            return int(n or 0) > 0
        with self._connect_sqlite() as con:
            cur = con.execute("DELETE FROM heyhr_chat_sessions WHERE session_id=?", (sid,))
            con.commit()
            return cur.rowcount > 0

    def get_live_usage_summary(self, limit_sessions: int = 15) -> dict[str, Any]:
        """Aggregate live chat cost/token telemetry from persisted assistant messages (zero employee names/text)."""
        self._ensure_ready()
        if self._dsn:
            def _do(con):
                tot = con.execute(
                    """
                    SELECT
                        COUNT(DISTINCT session_id) AS sessions_count,
                        COUNT(*) AS total_turns,
                        COALESCE(SUM(in_tokens), 0) AS llm_in_tokens,
                        COALESCE(SUM(out_tokens), 0) AS llm_out_tokens,
                        COALESCE(SUM(direct_variable_inr), 0) AS direct_variable_inr,
                        COALESCE(SUM(local_estimate_inr), 0) AS local_estimate_inr,
                        COALESCE(SUM(fixed_infra_inr), 0) AS fixed_infra_inr,
                        COALESCE(SUM(amortized_ingest_inr), 0) AS amortized_ingest_inr,
                        COALESCE(SUM(all_in_inr), 0) AS all_in_inr
                    FROM heyhr_chat_messages
                    WHERE role = 'assistant'
                    """
                ).fetchone()
                sess_rows = con.execute(
                    """
                    SELECT
                        session_id,
                        COUNT(*) AS turns,
                        COALESCE(SUM(in_tokens), 0) AS llm_in_tokens,
                        COALESCE(SUM(out_tokens), 0) AS llm_out_tokens,
                        COALESCE(SUM(direct_variable_inr), 0) AS direct_variable_inr,
                        COALESCE(SUM(local_estimate_inr), 0) AS local_estimate_inr,
                        COALESCE(SUM(fixed_infra_inr), 0) AS fixed_infra_inr,
                        COALESCE(SUM(amortized_ingest_inr), 0) AS amortized_ingest_inr,
                        COALESCE(SUM(all_in_inr), 0) AS all_in_inr,
                        MAX(created_at) AS last_ts
                    FROM heyhr_chat_messages
                    WHERE role = 'assistant'
                    GROUP BY session_id
                    ORDER BY MAX(created_at) DESC
                    LIMIT %s
                    """,
                    (limit_sessions,),
                ).fetchall()
                return dict(tot or {}), [dict(r) for r in sess_rows]
            tot, sess_rows = self._pg_exec(_do)
        else:
            with self._connect_sqlite() as con:
                tot = dict(
                    con.execute(
                        """
                        SELECT
                            COUNT(DISTINCT session_id) AS sessions_count,
                            COUNT(*) AS total_turns,
                            COALESCE(SUM(in_tokens), 0) AS llm_in_tokens,
                            COALESCE(SUM(out_tokens), 0) AS llm_out_tokens,
                            COALESCE(SUM(direct_variable_inr), 0) AS direct_variable_inr,
                            COALESCE(SUM(local_estimate_inr), 0) AS local_estimate_inr,
                            COALESCE(SUM(fixed_infra_inr), 0) AS fixed_infra_inr,
                            COALESCE(SUM(amortized_ingest_inr), 0) AS amortized_ingest_inr,
                            COALESCE(SUM(all_in_inr), 0) AS all_in_inr
                        FROM heyhr_chat_messages
                        WHERE role = 'assistant'
                        """
                    ).fetchone()
                    or {}
                )
                sess_rows = [
                    dict(r)
                    for r in con.execute(
                        """
                        SELECT
                            session_id,
                            COUNT(*) AS turns,
                            COALESCE(SUM(in_tokens), 0) AS llm_in_tokens,
                            COALESCE(SUM(out_tokens), 0) AS llm_out_tokens,
                            COALESCE(SUM(direct_variable_inr), 0) AS direct_variable_inr,
                            COALESCE(SUM(local_estimate_inr), 0) AS local_estimate_inr,
                            COALESCE(SUM(fixed_infra_inr), 0) AS fixed_infra_inr,
                            COALESCE(SUM(amortized_ingest_inr), 0) AS amortized_ingest_inr,
                            COALESCE(SUM(all_in_inr), 0) AS all_in_inr,
                            MAX(created_at) AS last_ts
                        FROM heyhr_chat_messages
                        WHERE role = 'assistant'
                        GROUP BY session_id
                        ORDER BY MAX(created_at) DESC
                        LIMIT ?
                        """,
                        (limit_sessions,),
                    ).fetchall()
                ]
        sessions_clean = [
            {
                "session_id": str(r["session_id"]),
                "turns": int(r["turns"] or 0),
                "llm_in_tokens": int(r["llm_in_tokens"] or 0),
                "llm_out_tokens": int(r["llm_out_tokens"] or 0),
                "direct_variable_inr": float(r["direct_variable_inr"] or 0.0),
                "local_estimate_inr": float(r["local_estimate_inr"] or 0.0),
                "fixed_infra_inr": float(r["fixed_infra_inr"] or 0.0),
                "amortized_ingest_inr": float(r["amortized_ingest_inr"] or 0.0),
                "all_in_inr": float(r["all_in_inr"] or 0.0),
                "last_ts": _iso(r.get("last_ts")) or "",
            }
            for r in sess_rows
        ]
        return {
            "source": self._backend,
            "sessions_count": int(tot.get("sessions_count") or 0),
            "total_turns": int(tot.get("total_turns") or 0),
            "totals": {
                "direct_variable_inr": float(tot.get("direct_variable_inr") or 0.0),
                "local_estimate_inr": float(tot.get("local_estimate_inr") or 0.0),
                "fixed_infra_inr": float(tot.get("fixed_infra_inr") or 0.0),
                "amortized_ingest_inr": float(tot.get("amortized_ingest_inr") or 0.0),
                "all_in_inr": float(tot.get("all_in_inr") or 0.0),
                "llm_in_tokens": int(tot.get("llm_in_tokens") or 0),
                "llm_out_tokens": int(tot.get("llm_out_tokens") or 0),
            },
            "sessions": sessions_clean,
        }

    # ------------------------------------------------------------------
    # ANONYMOUS UNANSWERED TOPICS (NO NAMES, NO USER_ID, NO SAFETY TEXT)
    # ------------------------------------------------------------------
    def record_unanswered_topic(self, domain: str, raw_text: str) -> dict[str, Any] | None:
        """Record an anonymous unanswered policy topic after strict redaction and person-identifier filtering."""
        summary = sanitize_unanswered_topic(raw_text)
        if not summary:
            return None
        self._ensure_ready()
        dom = (domain or "general").strip().lower() or "general"
        norm_key = re.sub(r"[^a-z0-9]+", " ", summary.lower()).strip()[:120]
        if not norm_key:
            return None
        tid = f"UTP-{uuid.uuid4().hex[:10].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            row = self._pg_exec(
                lambda con: con.execute(
                    """
                    INSERT INTO heyhr_unanswered_topics (topic_id, domain, topic_summary, normalized_key, hit_count, first_seen_at, last_seen_at)
                    VALUES (%s, %s, %s, %s, 1, NOW(), NOW())
                    ON CONFLICT (normalized_key) DO UPDATE SET
                        hit_count = heyhr_unanswered_topics.hit_count + 1,
                        last_seen_at = NOW()
                    RETURNING topic_id, domain, topic_summary, hit_count, first_seen_at, last_seen_at
                    """,
                    (tid, dom, summary, norm_key),
                ).fetchone()
            )
            d = dict(row)
            d["first_seen_at"] = _iso(d.get("first_seen_at"))
            d["last_seen_at"] = _iso(d.get("last_seen_at"))
            return d

        with self._connect_sqlite() as con:
            existing = con.execute(
                "SELECT topic_id, hit_count FROM heyhr_unanswered_topics WHERE normalized_key=?",
                (norm_key,),
            ).fetchone()
            if existing:
                con.execute(
                    "UPDATE heyhr_unanswered_topics SET hit_count=?, last_seen_at=? WHERE topic_id=?",
                    (int(existing["hit_count"] or 0) + 1, now_iso, existing["topic_id"]),
                )
                tid = existing["topic_id"]
            else:
                con.execute(
                    """
                    INSERT INTO heyhr_unanswered_topics (
                        topic_id, domain, topic_summary, normalized_key, hit_count, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, 1, ?, ?)
                    """,
                    (tid, dom, summary, norm_key, now_iso, now_iso),
                )
            con.commit()
            row = con.execute(
                "SELECT topic_id, domain, topic_summary, hit_count, first_seen_at, last_seen_at FROM heyhr_unanswered_topics WHERE topic_id=?",
                (tid,),
            ).fetchone()
            return dict(row) if row else None

    def list_unanswered_topics(self, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_ready()
        if self._dsn:
            rows = self._pg_exec(
                lambda con: con.execute(
                    """
                    SELECT topic_id, domain, topic_summary, hit_count, first_seen_at, last_seen_at
                    FROM heyhr_unanswered_topics
                    ORDER BY hit_count DESC, last_seen_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                ).fetchall()
            )
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    """
                    SELECT topic_id, domain, topic_summary, hit_count, first_seen_at, last_seen_at
                    FROM heyhr_unanswered_topics
                    ORDER BY hit_count DESC, last_seen_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["first_seen_at"] = _iso(d.get("first_seen_at"))
            d["last_seen_at"] = _iso(d.get("last_seen_at"))
            out.append(d)
        return out


_default_persistence_store: NeonPersistenceStore | None = None


def get_persistence_store() -> NeonPersistenceStore:
    global _default_persistence_store
    if _default_persistence_store is None:
        _default_persistence_store = NeonPersistenceStore()
    return _default_persistence_store
