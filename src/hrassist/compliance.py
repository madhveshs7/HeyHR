"""Proactive Policy Change Alerts & Mandatory Employee Read-Acknowledgment (Neon Postgres + SQLite Fallback).

Closes the enterprise HR compliance loop (inspired by Rippling / Darwinbox Policy Governance):
  - Whenever an HR Admin edits a rule, patches a clause, or uploads a revised handbook, a
    versioned policy notice is published automatically to `heyhr_policy_notices`.
  - Employees immediately see an unacknowledged Policy Update Banner in the Employee Portal,
    inspect the exact before/after diff, and click "I Have Read & Acknowledge".
  - HR Admins track real-time company-wide sign-off rates in the Policy Compliance Matrix
    (`GET /admin/compliance/matrix`) and export audit CSVs for legal/ISO audits.
"""
from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import auth, pg_conn

PG_COMPLIANCE_DDL = (
    """
    CREATE TABLE IF NOT EXISTS heyhr_policy_notices (
        notice_id TEXT PRIMARY KEY,
        domain TEXT NOT NULL,
        version_after TEXT NOT NULL,
        action TEXT NOT NULL,
        title TEXT NOT NULL,
        summary TEXT NOT NULL,
        diff_json TEXT NOT NULL DEFAULT '{}',
        created_by TEXT NOT NULL DEFAULT 'HR Admin',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_policy_acks (
        notice_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        user_email TEXT NOT NULL,
        user_name TEXT NOT NULL,
        acknowledged_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (notice_id, user_id)
    )
    """,
)

SQLITE_COMPLIANCE_DDL = """
CREATE TABLE IF NOT EXISTS heyhr_policy_notices (
    notice_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    version_after TEXT NOT NULL,
    action TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    diff_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL DEFAULT 'HR Admin',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_policy_acks (
    notice_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    acknowledged_at TEXT NOT NULL,
    PRIMARY KEY (notice_id, user_id)
);
"""


class ComplianceStore:
    def __init__(self, sqlite_path: Path | None = None, force_sqlite: bool = False):
        self._force_sqlite = force_sqlite
        self._sqlite_path = sqlite_path or (Path(tempfile.gettempdir()) / "heyhr_compliance.db")
        self._dsn: str | None = None
        self._ready = False

    def _connect_pg(self, dsn: str):
        return pg_conn.connect_pg(dsn, dict_rows=True, autocommit=True, connect_timeout=15)

    def _connect_sqlite(self):
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(self._sqlite_path), check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    def _ensure_ready(self):
        if self._ready:
            return
        dsn = None if self._force_sqlite else auth.get_auth_store().pg_dsn
        if dsn:
            try:
                with self._connect_pg(dsn) as con:
                    for stmt in PG_COMPLIANCE_DDL:
                        con.execute(stmt)
                self._dsn = dsn
                self._ready = True
                return
            except Exception:
                pass
        with self._connect_sqlite() as con:
            con.executescript(SQLITE_COMPLIANCE_DDL)
            con.commit()
        self._dsn = None
        self._ready = True

    def publish_notice(
        self,
        *,
        domain: str,
        version_after: str,
        action: str,
        title: str,
        summary: str,
        diff_detail: dict[str, Any] | None = None,
        created_by: str = "HR Admin",
    ) -> dict[str, Any]:
        self._ensure_ready()
        nid = f"NTC-{uuid.uuid4().hex[:6].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()
        diff_json = json.dumps(diff_detail or {}, default=str)
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    """
                    INSERT INTO heyhr_policy_notices (notice_id, domain, version_after, action, title, summary, diff_json, created_by)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (nid, domain, str(version_after), action, title[:160], summary[:400], diff_json, created_by[:80]),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    """
                    INSERT INTO heyhr_policy_notices (notice_id, domain, version_after, action, title, summary, diff_json, created_by, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?)
                    """,
                    (nid, domain, str(version_after), action, title[:160], summary[:400], diff_json, created_by[:80], now_iso),
                )
                con.commit()
        return {
            "notice_id": nid,
            "domain": domain,
            "version_after": str(version_after),
            "action": action,
            "title": title[:160],
            "summary": summary[:400],
            "diff": diff_detail or {},
            "created_by": created_by[:80],
            "created_at": now_iso,
        }

    def list_notices(self, limit: int = 25) -> list[dict[str, Any]]:
        self._ensure_ready()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                rows = con.execute("SELECT * FROM heyhr_policy_notices ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()
        else:
            with self._connect_sqlite() as con:
                rows = con.execute("SELECT * FROM heyhr_policy_notices ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if hasattr(d.get("created_at"), "isoformat"):
                d["created_at"] = d["created_at"].isoformat()
            try:
                d["diff"] = json.loads(d.pop("diff_json", "{}") or "{}")
            except Exception:
                d["diff"] = {}
            out.append(d)
        return out

    def get_pending_for_user(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        self._ensure_ready()
        notices = self.list_notices(limit=limit * 2)
        if not notices:
            return []
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                acks = con.execute("SELECT notice_id FROM heyhr_policy_acks WHERE user_id=%s", (user_id,)).fetchall()
        else:
            with self._connect_sqlite() as con:
                acks = con.execute("SELECT notice_id FROM heyhr_policy_acks WHERE user_id=?", (user_id,)).fetchall()
        acked_ids = {r["notice_id"] for r in acks}
        return [n for n in notices if n["notice_id"] not in acked_ids][:limit]

    def acknowledge(self, notice_id: str, user: dict[str, Any]) -> dict[str, Any]:
        self._ensure_ready()
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                exists = con.execute("SELECT notice_id FROM heyhr_policy_notices WHERE notice_id=%s", (notice_id,)).fetchone()
                if not exists:
                    raise KeyError("Policy notice not found.")
                con.execute(
                    """
                    INSERT INTO heyhr_policy_acks (notice_id, user_id, user_email, user_name)
                    VALUES (%s,%s,%s,%s) ON CONFLICT (notice_id, user_id) DO NOTHING
                    """,
                    (notice_id, user["uid"], user["email"], user["name"]),
                )
        else:
            with self._connect_sqlite() as con:
                exists = con.execute("SELECT notice_id FROM heyhr_policy_notices WHERE notice_id=?", (notice_id,)).fetchone()
                if not exists:
                    raise KeyError("Policy notice not found.")
                con.execute(
                    """
                    INSERT OR IGNORE INTO heyhr_policy_acks (notice_id, user_id, user_email, user_name, acknowledged_at)
                    VALUES (?,?,?,?,?)
                    """,
                    (notice_id, user["uid"], user["email"], user["name"], now_iso),
                )
                con.commit()
        return {"acknowledged": True, "notice_id": notice_id, "user_id": user["uid"], "acknowledged_at": now_iso}

    def get_compliance_matrix(self, users: list[dict[str, Any]]) -> dict[str, Any]:
        self._ensure_ready()
        employees = [u for u in (users or []) if u.get("role") == "employee"]
        emp_count = len(employees)
        notices = self.list_notices(limit=25)
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                ack_rows = con.execute("SELECT * FROM heyhr_policy_acks ORDER BY acknowledged_at DESC").fetchall()
        else:
            with self._connect_sqlite() as con:
                ack_rows = con.execute("SELECT * FROM heyhr_policy_acks ORDER BY acknowledged_at DESC").fetchall()

        acks_by_notice: dict[str, list[dict[str, Any]]] = {}
        for r in ack_rows:
            d = dict(r)
            if hasattr(d.get("acknowledged_at"), "isoformat"):
                d["acknowledged_at"] = d["acknowledged_at"].isoformat()
            acks_by_notice.setdefault(d["notice_id"], []).append(d)

        rows: list[dict[str, Any]] = []
        total_possible = 0
        total_acked = 0
        for n in notices:
            nid = n["notice_id"]
            n_acks = acks_by_notice.get(nid, [])
            acked_uids = {a["user_id"] for a in n_acks}
            acked_emp_count = sum(1 for e in employees if e["id"] in acked_uids)
            pending_emps = [{"name": e["full_name"], "email": e["email"]} for e in employees if e["id"] not in acked_uids]
            rate = round((acked_emp_count / emp_count) * 100.0, 1) if emp_count > 0 else None
            total_possible += emp_count
            total_acked += acked_emp_count
            rows.append({
                "notice_id": nid,
                "domain": n["domain"],
                "version_after": n["version_after"],
                "action": n["action"],
                "title": n["title"],
                "summary": n["summary"],
                "created_at": n["created_at"],
                "acknowledged_count": acked_emp_count,
                "total_employees": emp_count,
                "compliance_pct": rate,
                "pending_employees": pending_emps[:10],
                "acknowledgments": n_acks[:15],
            })

        overall_pct = round((total_acked / total_possible) * 100.0, 1) if total_possible > 0 else None
        return {
            "total_employees": emp_count,
            "total_notices": len(rows),
            "overall_compliance_pct": overall_pct,
            "notices": rows,
        }


_default_compliance_store: ComplianceStore | None = None


def get_compliance_store() -> ComplianceStore:
    global _default_compliance_store
    if _default_compliance_store is None:
        _default_compliance_store = ComplianceStore()
    return _default_compliance_store
