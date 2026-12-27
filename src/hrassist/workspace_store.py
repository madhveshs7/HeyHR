"""Persistent Employee Workspace & Enterprise Ledger (Neon Postgres + Automatic SQLite Fallback).

Persists across browser refreshes and Vercel Serverless cold starts:
  - `heyhr_claims`: Per-employee validated bills, forensic scores, and exact reimbursable payouts
  - `heyhr_seen_bills`: Persistent duplicate-bill SHA-256 & invoice-key registry
  - `heyhr_leave_ledger`: Employee leave applications & real-time CL/SL/EL balance wallet
  - `heyhr_trips`: Multi-bill Trip Expense Bundles (Draft -> Submitted -> Approved/Rejected)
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
from .leave_rules import LeaveRuleSet

PG_WORKSPACE_DDL = (
    """
    CREATE TABLE IF NOT EXISTS heyhr_claims (
        validation_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        user_email TEXT NOT NULL,
        user_name TEXT NOT NULL,
        filename TEXT NOT NULL,
        vendor_name TEXT,
        invoice_number TEXT,
        gstin TEXT,
        category TEXT,
        city TEXT,
        grade TEXT,
        verdict TEXT NOT NULL,
        reimbursement_verdict TEXT NOT NULL,
        authenticity_score INTEGER NOT NULL,
        claimed_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        ineligible_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        reimbursable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        employee_borne_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        requires_approval BOOLEAN NOT NULL DEFAULT FALSE,
        trip_id TEXT,
        payload_json TEXT NOT NULL,
        ts TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_seen_bills (
        fingerprint TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        user_id TEXT,
        ts TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_leave_ledger (
        leave_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        user_email TEXT NOT NULL,
        user_name TEXT NOT NULL,
        leave_type TEXT NOT NULL,
        days DOUBLE PRECISION NOT NULL,
        start_date TEXT NOT NULL,
        reason TEXT,
        status TEXT NOT NULL DEFAULT 'PENDING',
        med_cert_required BOOLEAN NOT NULL DEFAULT FALSE,
        over_quota BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_trips (
        trip_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        user_email TEXT NOT NULL,
        user_name TEXT NOT NULL,
        grade TEXT NOT NULL DEFAULT 'L3',
        title TEXT NOT NULL,
        stops_json TEXT NOT NULL DEFAULT '[]',
        estimated_cap_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        total_claimed_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        total_reimbursable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'DRAFT',
        reviewer_remark TEXT DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        submitted_at TIMESTAMPTZ,
        decided_at TIMESTAMPTZ
    )
    """,
)

SQLITE_WORKSPACE_DDL = """
CREATE TABLE IF NOT EXISTS heyhr_claims (
    validation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    filename TEXT NOT NULL,
    vendor_name TEXT,
    invoice_number TEXT,
    gstin TEXT,
    category TEXT,
    city TEXT,
    grade TEXT,
    verdict TEXT NOT NULL,
    reimbursement_verdict TEXT NOT NULL,
    authenticity_score INTEGER NOT NULL,
    claimed_inr REAL NOT NULL DEFAULT 0,
    ineligible_inr REAL NOT NULL DEFAULT 0,
    reimbursable_inr REAL NOT NULL DEFAULT 0,
    employee_borne_inr REAL NOT NULL DEFAULT 0,
    requires_approval INTEGER NOT NULL DEFAULT 0,
    trip_id TEXT,
    payload_json TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_seen_bills (
    fingerprint TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    user_id TEXT,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_leave_ledger (
    leave_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    leave_type TEXT NOT NULL,
    days REAL NOT NULL,
    start_date TEXT NOT NULL,
    reason TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    med_cert_required INTEGER NOT NULL DEFAULT 0,
    over_quota INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS heyhr_trips (
    trip_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    grade TEXT NOT NULL DEFAULT 'L3',
    title TEXT NOT NULL,
    stops_json TEXT NOT NULL DEFAULT '[]',
    estimated_cap_inr REAL NOT NULL DEFAULT 0,
    total_claimed_inr REAL NOT NULL DEFAULT 0,
    total_reimbursable_inr REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'DRAFT',
    reviewer_remark TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    submitted_at TEXT,
    decided_at TEXT
);
"""


class WorkspaceStore:
    """Shared Neon Postgres / SQLite persistence for claims, leave wallets, and trip bundles."""

    def __init__(self, sqlite_path: Path | None = None, force_sqlite: bool = False):
        self._force_sqlite = force_sqlite
        self._sqlite_path = sqlite_path or (Path(tempfile.gettempdir()) / "heyhr_workspace.db")
        self._dsn: str | None = None
        self._ready = False
        self._backend = "uninitialized"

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
                    for stmt in PG_WORKSPACE_DDL:
                        con.execute(stmt)
                self._dsn = dsn
                self._backend = "neon_postgres" if "neon.tech" in dsn.lower() else "postgres"
                self._ready = True
                return
            except Exception:
                pass
        with self._connect_sqlite() as con:
            con.executescript(SQLITE_WORKSPACE_DDL)
            con.commit()
        self._dsn = None
        self._backend = "sqlite_fallback"
        self._ready = True

    @property
    def backend(self) -> str:
        self._ensure_ready()
        return self._backend

    # -------------------- DUPLICATE REGISTRY --------------------
    def is_duplicate_bill(self, bill_hash: str, inv_key: str | None) -> bool:
        """Read-only duplicate check (never mutates seen-bills so rejected bills don't block retries)."""
        self._ensure_ready()
        keys = [bill_hash] + ([inv_key] if inv_key else [])
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                for k in keys:
                    row = con.execute("SELECT fingerprint FROM heyhr_seen_bills WHERE fingerprint=%s", (k,)).fetchone()
                    if row:
                        return True
            return False
        with self._connect_sqlite() as con:
            for k in keys:
                row = con.execute("SELECT fingerprint FROM heyhr_seen_bills WHERE fingerprint=?", (k,)).fetchone()
                if row:
                    return True
        return False

    def record_bill_fingerprint(self, bill_hash: str, inv_key: str | None, filename: str, user_id: str = "") -> None:
        """Persist bill fingerprints ONLY after a bill passes validation (not rejected)."""
        self._ensure_ready()
        keys = [bill_hash] + ([inv_key] if inv_key else [])
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                for k in keys:
                    con.execute(
                        "INSERT INTO heyhr_seen_bills (fingerprint, filename, user_id) VALUES (%s, %s, %s) ON CONFLICT (fingerprint) DO NOTHING",
                        (k, filename, user_id),
                    )
            return
        with self._connect_sqlite() as con:
            for k in keys:
                con.execute(
                    "INSERT OR IGNORE INTO heyhr_seen_bills (fingerprint, filename, user_id, ts) VALUES (?, ?, ?, ?)",
                    (k, filename, user_id, now_iso),
                )
            con.commit()

    def check_and_record_duplicate(self, bill_hash: str, inv_key: str | None, filename: str, user_id: str = "") -> bool:
        """Legacy helper: return True if already seen, otherwise record and return False."""
        if self.is_duplicate_bill(bill_hash, inv_key):
            return True
        self.record_bill_fingerprint(bill_hash, inv_key, filename, user_id=user_id)
        return False

    # -------------------- CLAIMS --------------------
    def save_claim(self, user: dict[str, Any] | None, result: dict[str, Any], *, trip_id: str | None = None) -> dict[str, Any]:
        self._ensure_ready()
        uid = (user or {}).get("uid") or "anon"
        email = (user or {}).get("email") or "employee@heyhr.ai"
        name = (user or {}).get("name") or "Employee"
        ext = result.get("extracted") or {}
        calc = result.get("calculation") or {}
        enriched = dict(result)
        enriched["user_id"] = uid
        enriched["user_email"] = email
        enriched["user_name"] = name
        if trip_id:
            enriched["trip_id"] = trip_id
        payload_json = json.dumps(enriched, default=str)
        now_iso = datetime.now(timezone.utc).isoformat()

        vals = (
            enriched["validation_id"],
            uid,
            email,
            name,
            enriched.get("filename") or "receipt",
            ext.get("vendor_name"),
            ext.get("invoice_number"),
            ext.get("gstin"),
            ext.get("category"),
            ext.get("city"),
            ext.get("grade"),
            enriched.get("verdict") or "INGENUINE",
            enriched.get("reimbursement_verdict") or "NOT REIMBURSABLE",
            int(enriched.get("authenticity_score") or 0),
            float(calc.get("claimed_total_inr") or 0.0),
            float(calc.get("ineligible_deductions_inr") or 0.0),
            float(calc.get("reimbursable_amount_inr") or 0.0),
            float(calc.get("employee_borne_inr") or 0.0),
            bool(enriched.get("requires_approval")),
            trip_id,
            payload_json,
        )
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    """
                    INSERT INTO heyhr_claims (
                        validation_id, user_id, user_email, user_name, filename, vendor_name, invoice_number,
                        gstin, category, city, grade, verdict, reimbursement_verdict, authenticity_score,
                        claimed_inr, ineligible_inr, reimbursable_inr, employee_borne_inr, requires_approval,
                        trip_id, payload_json
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (validation_id) DO UPDATE SET trip_id=EXCLUDED.trip_id, payload_json=EXCLUDED.payload_json
                    """,
                    vals,
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    """
                    INSERT OR REPLACE INTO heyhr_claims (
                        validation_id, user_id, user_email, user_name, filename, vendor_name, invoice_number,
                        gstin, category, city, grade, verdict, reimbursement_verdict, authenticity_score,
                        claimed_inr, ineligible_inr, reimbursable_inr, employee_borne_inr, requires_approval,
                        trip_id, payload_json, ts
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    vals[:18] + (1 if vals[18] else 0, vals[19], vals[20], now_iso),
                )
                con.commit()
        if trip_id:
            self._recompute_trip_totals(trip_id)
        return enriched

    def list_claims(self, *, user_id: str | None = None, trip_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_ready()
        clauses: list[str] = []
        params: list[Any] = []
        ph = "%s" if self._dsn else "?"
        if user_id:
            clauses.append(f"user_id={ph}")
            params.append(user_id)
        if trip_id:
            clauses.append(f"trip_id={ph}")
            params.append(trip_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT payload_json FROM heyhr_claims {where} ORDER BY ts DESC LIMIT {ph}"
        params.append(limit)
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                rows = con.execute(sql, tuple(params)).fetchall()
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(sql, tuple(params)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                out.append(json.loads(r["payload_json"]))
            except Exception:
                pass
        return out

    def clear_claims(self) -> int:
        self._ensure_ready()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                cnt = con.execute("SELECT COUNT(*) AS c FROM heyhr_claims").fetchone()["c"]
                con.execute("DELETE FROM heyhr_claims")
                con.execute("DELETE FROM heyhr_seen_bills")
                return int(cnt)
        with self._connect_sqlite() as con:
            cnt = con.execute("SELECT COUNT(*) AS c FROM heyhr_claims").fetchone()["c"]
            con.execute("DELETE FROM heyhr_claims")
            con.execute("DELETE FROM heyhr_seen_bills")
            con.commit()
            return int(cnt)

    # -------------------- LEAVE WALLET & APPLICATIONS --------------------
    def get_leave_wallet(self, user_id: str, leave_rules: LeaveRuleSet | None) -> dict[str, Any]:
        self._ensure_ready()
        cl_ent = leave_rules.casual.days_per_year if (leave_rules and leave_rules.casual) else 8
        sl_ent = leave_rules.sick.days_per_year if (leave_rules and leave_rules.sick) else 10
        el_ent = leave_rules.earned.days_per_year if (leave_rules and leave_rules.earned) else 18
        sl_med_thresh = leave_rules.sick.med_cert_after_consecutive_days if (leave_rules and leave_rules.sick) else 2

        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                rows = con.execute(
                    "SELECT * FROM heyhr_leave_ledger WHERE user_id=%s ORDER BY created_at DESC LIMIT 40",
                    (user_id,),
                ).fetchall()
        else:
            with self._connect_sqlite() as con:
                rows = con.execute(
                    "SELECT * FROM heyhr_leave_ledger WHERE user_id=? ORDER BY created_at DESC LIMIT 40",
                    (user_id,),
                ).fetchall()

        used = {"CL": 0.0, "SL": 0.0, "EL": 0.0}
        pending = {"CL": 0.0, "SL": 0.0, "EL": 0.0}
        history: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if hasattr(d.get("created_at"), "isoformat"):
                d["created_at"] = d["created_at"].isoformat()
            d["med_cert_required"] = bool(d.get("med_cert_required"))
            d["over_quota"] = bool(d.get("over_quota"))
            lt = str(d.get("leave_type") or "CL").upper()
            days = float(d.get("days") or 0)
            st = str(d.get("status") or "PENDING").upper()
            if lt in used:
                if st == "APPROVED":
                    used[lt] += days
                elif st == "PENDING":
                    pending[lt] += days
            history.append(d)

        balances = {
            "CL": {
                "label": "Casual Leave",
                "clause": "L2.1",
                "entitled": cl_ent,
                "used": round(used["CL"], 1),
                "pending": round(pending["CL"], 1),
                "remaining": round(max(0.0, cl_ent - used["CL"] - pending["CL"]), 1),
            },
            "SL": {
                "label": "Sick Leave",
                "clause": "L2.2",
                "entitled": sl_ent,
                "used": round(used["SL"], 1),
                "pending": round(pending["SL"], 1),
                "remaining": round(max(0.0, sl_ent - used["SL"] - pending["SL"]), 1),
                "med_cert_after_days": sl_med_thresh,
            },
            "EL": {
                "label": "Earned Leave",
                "clause": "L3.1",
                "entitled": el_ent,
                "used": round(used["EL"], 1),
                "pending": round(pending["EL"], 1),
                "remaining": round(max(0.0, el_ent - used["EL"] - pending["EL"]), 1),
            },
        }
        return {"balances": balances, "applications": history}

    def apply_leave(
        self,
        user: dict[str, Any],
        *,
        leave_type: str,
        days: float,
        start_date: str,
        reason: str,
        leave_rules: LeaveRuleSet | None,
    ) -> dict[str, Any]:
        self._ensure_ready()
        lt = (leave_type or "CL").strip().upper()
        if lt not in ("CL", "SL", "EL"):
            raise ValueError("Leave type must be CL (Casual), SL (Sick), or EL (Earned).")
        if days <= 0 or days > 60:
            raise ValueError("Leave days must be between 0.5 and 60.")

        wallet = self.get_leave_wallet(user["uid"], leave_rules)
        bal = wallet["balances"][lt]
        over_quota = days > bal["remaining"]
        sl_thresh = leave_rules.sick.med_cert_after_consecutive_days if (leave_rules and leave_rules.sick) else 2
        med_cert_req = lt == "SL" and days > sl_thresh
        # Standard within-quota non-medical requests auto-approve; over-quota or >2d sick leave stay PENDING for HR/Manager
        status = "PENDING" if (over_quota or med_cert_req) else "APPROVED"
        lid = f"LV-{uuid.uuid4().hex[:6].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()

        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    """
                    INSERT INTO heyhr_leave_ledger (
                        leave_id, user_id, user_email, user_name, leave_type, days, start_date,
                        reason, status, med_cert_required, over_quota
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    (lid, user["uid"], user["email"], user["name"], lt, float(days), start_date, reason[:300], status, med_cert_req, over_quota),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    """
                    INSERT INTO heyhr_leave_ledger (
                        leave_id, user_id, user_email, user_name, leave_type, days, start_date,
                        reason, status, med_cert_required, over_quota, created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (lid, user["uid"], user["email"], user["name"], lt, float(days), start_date, reason[:300], status, 1 if med_cert_req else 0, 1 if over_quota else 0, now_iso),
                )
                con.commit()

        updated_wallet = self.get_leave_wallet(user["uid"], leave_rules)
        return {
            "application": {
                "leave_id": lid,
                "leave_type": lt,
                "days": float(days),
                "start_date": start_date,
                "reason": reason[:300],
                "status": status,
                "med_cert_required": med_cert_req,
                "over_quota": over_quota,
            },
            "wallet": updated_wallet,
        }

    # -------------------- MULTI-BILL TRIP BUNDLER --------------------
    def create_trip(
        self,
        user: dict[str, Any],
        *,
        title: str,
        stops: list[dict[str, Any]],
        estimated_cap_inr: float,
        grade: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_ready()
        tid = f"TRP-{uuid.uuid4().hex[:6].upper()}"
        g = (grade or user.get("grade") or "L3").upper()
        stops_json = json.dumps(stops or [])
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    """
                    INSERT INTO heyhr_trips (trip_id, user_id, user_email, user_name, grade, title, stops_json, estimated_cap_inr, status)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'DRAFT')
                    """,
                    (tid, user["uid"], user["email"], user["name"], g, title.strip()[:140], stops_json, float(estimated_cap_inr)),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    """
                    INSERT INTO heyhr_trips (trip_id, user_id, user_email, user_name, grade, title, stops_json, estimated_cap_inr, status, created_at)
                    VALUES (?,?,?,?,?,?,?,?,'DRAFT',?)
                    """,
                    (tid, user["uid"], user["email"], user["name"], g, title.strip()[:140], stops_json, float(estimated_cap_inr), now_iso),
                )
                con.commit()
        return self.get_trip(tid)  # type: ignore[return-value]

    def _hydrate_trip(self, row: dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        for k in ("created_at", "submitted_at", "decided_at"):
            if hasattr(d.get(k), "isoformat"):
                d[k] = d[k].isoformat()
        try:
            d["stops"] = json.loads(d.pop("stops_json", "[]") or "[]")
        except Exception:
            d["stops"] = []
        d["bills"] = self.list_claims(trip_id=d["trip_id"], limit=30)
        d["bill_count"] = len(d["bills"])
        return d

    def get_trip(self, trip_id: str) -> dict[str, Any] | None:
        self._ensure_ready()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                row = con.execute("SELECT * FROM heyhr_trips WHERE trip_id=%s", (trip_id,)).fetchone()
        else:
            with self._connect_sqlite() as con:
                row = con.execute("SELECT * FROM heyhr_trips WHERE trip_id=?", (trip_id,)).fetchone()
        return self._hydrate_trip(dict(row)) if row else None

    def list_trips(self, *, user_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        self._ensure_ready()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                if user_id:
                    rows = con.execute("SELECT * FROM heyhr_trips WHERE user_id=%s ORDER BY created_at DESC LIMIT %s", (user_id, limit)).fetchall()
                else:
                    rows = con.execute("SELECT * FROM heyhr_trips ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()
        else:
            with self._connect_sqlite() as con:
                if user_id:
                    rows = con.execute("SELECT * FROM heyhr_trips WHERE user_id=? ORDER BY created_at DESC LIMIT ?", (user_id, limit)).fetchall()
                else:
                    rows = con.execute("SELECT * FROM heyhr_trips ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._hydrate_trip(dict(r)) for r in rows]

    def _recompute_trip_totals(self, trip_id: str) -> None:
        bills = self.list_claims(trip_id=trip_id, limit=50)
        tot_claimed = round(sum(float((b.get("calculation") or {}).get("claimed_total_inr") or 0) for b in bills), 2)
        tot_reimb = round(sum(float((b.get("calculation") or {}).get("reimbursable_amount_inr") or 0) for b in bills), 2)
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    "UPDATE heyhr_trips SET total_claimed_inr=%s, total_reimbursable_inr=%s WHERE trip_id=%s",
                    (tot_claimed, tot_reimb, trip_id),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    "UPDATE heyhr_trips SET total_claimed_inr=?, total_reimbursable_inr=? WHERE trip_id=?",
                    (tot_claimed, tot_reimb, trip_id),
                )
                con.commit()

    def submit_trip(self, trip_id: str, user_id: str) -> dict[str, Any]:
        trip = self.get_trip(trip_id)
        if not trip or trip["user_id"] != user_id:
            raise KeyError("Trip bundle not found.")
        if str(trip.get("status") or "").upper() != "DRAFT":
            raise ValueError("Only DRAFT trip bundles can be submitted.")
        self._recompute_trip_totals(trip_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute("UPDATE heyhr_trips SET status='SUBMITTED', submitted_at=NOW() WHERE trip_id=%s", (trip_id,))
        else:
            with self._connect_sqlite() as con:
                con.execute("UPDATE heyhr_trips SET status='SUBMITTED', submitted_at=? WHERE trip_id=?", (now_iso, trip_id))
                con.commit()
        return self.get_trip(trip_id)  # type: ignore[return-value]

    def decide_trip(self, trip_id: str, decision: str, reviewer_remark: str = "") -> dict[str, Any]:
        dec = (decision or "").strip().upper()
        if dec not in ("APPROVED", "REJECTED"):
            raise ValueError("Decision must be APPROVED or REJECTED.")
        trip = self.get_trip(trip_id)
        if not trip:
            raise KeyError("Trip bundle not found.")
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    "UPDATE heyhr_trips SET status=%s, reviewer_remark=%s, decided_at=NOW() WHERE trip_id=%s",
                    (dec, reviewer_remark[:300], trip_id),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    "UPDATE heyhr_trips SET status=?, reviewer_remark=?, decided_at=? WHERE trip_id=?",
                    (dec, reviewer_remark[:300], now_iso, trip_id),
                )
                con.commit()
        return self.get_trip(trip_id)  # type: ignore[return-value]


_default_workspace_store: WorkspaceStore | None = None


def get_workspace_store() -> WorkspaceStore:
    global _default_workspace_store
    if _default_workspace_store is None:
        _default_workspace_store = WorkspaceStore()
    return _default_workspace_store
