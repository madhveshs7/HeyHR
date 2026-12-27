"""Enterprise Authentication & Role-Based Access Control (Neon Postgres + Signed Session Cookies).

Supports strictly separated portals:
- `employee`: Employee Policy Chat, Bill Upload, Voice, Approvals — blocked from ALL `/admin/*` routes (403).
- `admin`: HR Admin Console (Handbook, Inline Editor, Claim Audit, Approvals, Cost & Analytics, Users) — blocked from `/chat` (403).

Storage backend priority:
1. `NEON_DATABASE_URL` (explicit Neon Serverless Postgres DSN — recommended for both local & Vercel)
2. `POSTGRES_URL` (Vercel Marketplace Neon integration variable)
3. `DATABASE_URL` (standard Postgres / Neon variable)
4. Local SQLite fallback (`/tmp/heyhr_auth.db`) ONLY if no Postgres DSN is configured or reachable.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import tempfile
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from . import pg_conn


class AuthConfigError(RuntimeError):
    """Raised when required authentication secrets (e.g. AUTH_SECRET) are missing."""


class SignupIn(BaseModel):
    email: str
    password: str
    full_name: str
    role: str = "employee"
    employee_grade: str | None = None
    grade: str | None = None
    department: str = "General"
    admin_code: str = ""


class LoginIn(BaseModel):
    email: str
    password: str
    expected_role: str | None = None


class DemoLoginIn(BaseModel):
    role: str = "employee"


class UpdateUserGradeIn(BaseModel):
    employee_grade: str


VALID_GRADES = ("L1", "L2", "L3", "L4", "L5")
DEFAULT_EMPLOYEE_GRADE = "L1"
DEFAULT_ADMIN_GRADE = "L5"

COOKIE_NAME = "heyhr_session"
OAUTH_STATE_COOKIE = "heyhr_oauth_state"
OAUTH_STATE_TTL_SECONDS = 600
SESSION_TTL_SECONDS = 60 * 60 * 24  # 24 hours
PBKDF2_ITERATIONS = 200_000
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

DEMO_EMPLOYEE_EMAIL = "employee@heyhr.ai"
DEMO_ADMIN_EMAIL = "admin@heyhr.ai"

_REVOKED_JTIS: dict[str, int] = {}
_AUTH_RATE_BUCKETS: dict[str, list[float]] = {}
_AUTH_RATE_WINDOW_SEC = 300.0
_AUTH_RATE_MAX_ATTEMPTS = 40


def _active_admin_signup_code() -> str | None:
    """Return ADMIN_SIGNUP_CODE from env, or None when unset/empty (admin signup disabled)."""
    val = (os.environ.get("ADMIN_SIGNUP_CODE") or "").strip()
    return val or None


def auth_secret_configured() -> bool:
    """True only when AUTH_SECRET is explicitly configured in the environment."""
    return bool((os.environ.get("AUTH_SECRET") or "").strip())


def demo_accounts_enabled() -> bool:
    """Demo accounts are strictly OFF unless HEYHR_DEMO_MODE or ENABLE_DEMO_ACCOUNTS is enabled."""
    flag = (os.environ.get("HEYHR_DEMO_MODE") or os.environ.get("ENABLE_DEMO_ACCOUNTS") or "").strip().lower()
    return flag in ("1", "true", "yes")


def demo_employee_email() -> str:
    return (os.environ.get("DEMO_EMPLOYEE_EMAIL") or DEMO_EMPLOYEE_EMAIL).strip().lower()


def demo_admin_email() -> str:
    return (os.environ.get("DEMO_ADMIN_EMAIL") or DEMO_ADMIN_EMAIL).strip().lower()


def demo_employee_credentials() -> tuple[str, str] | None:
    """Return (email, password) for demo employee ONLY when demo mode is enabled AND password is in env."""
    if not demo_accounts_enabled():
        return None
    pw = (os.environ.get("DEMO_EMPLOYEE_PASSWORD") or "").strip()
    if not pw:
        return None
    return demo_employee_email(), pw


def demo_admin_credentials() -> tuple[str, str] | None:
    """Return (email, password) for demo admin ONLY when demo mode is enabled AND password is in env."""
    if not demo_accounts_enabled():
        return None
    pw = (os.environ.get("DEMO_ADMIN_PASSWORD") or "").strip()
    if not pw:
        return None
    return demo_admin_email(), pw


def _reserved_demo_emails() -> set[str]:
    return {DEMO_EMPLOYEE_EMAIL, DEMO_ADMIN_EMAIL, demo_employee_email(), demo_admin_email()}


def _google_oauth_config() -> tuple[str, str] | None:
    cid = (os.environ.get("GOOGLE_CLIENT_ID") or "").strip()
    csec = (os.environ.get("GOOGLE_CLIENT_SECRET") or "").strip()
    if cid and csec:
        return cid, csec
    return None


def _google_admin_allowlist() -> set[str]:
    raw = os.environ.get("GOOGLE_ADMIN_EMAILS") or ""
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def _google_redirect_uri(request: Request) -> str:
    override = (os.environ.get("GOOGLE_REDIRECT_URI") or "").strip()
    if override:
        return override
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc).split(",")[0].strip()
    return f"{proto}://{host}/auth/google/callback"


def _sign_oauth_state(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_auth_secret(), f"oauth:{b64}".encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_oauth_state(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    try:
        b64, sig = token.rsplit(".", 1)
        expected = hmac.new(_auth_secret(), f"oauth:{b64}".encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        pad = "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return data
    except Exception:
        return None


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _auth_secret() -> bytes:
    """Read AUTH_SECRET strictly from env — never fall back to any hardcoded or ephemeral default."""
    raw = (os.environ.get("AUTH_SECRET") or "").strip()
    if not raw:
        raise AuthConfigError("AUTH_SECRET environment variable is required.")
    return hashlib.sha256(f"heyhr-hmac-v2:{raw}".encode("utf-8")).digest()


def require_auth_secret_on_startup() -> None:
    """Validate that AUTH_SECRET is set before serving requests."""
    _auth_secret()


def _check_auth_rate_limit(bucket_key: str) -> None:
    now = time.time()
    cutoff = now - _AUTH_RATE_WINDOW_SEC
    hits = [t for t in _AUTH_RATE_BUCKETS.get(bucket_key, []) if t > cutoff]
    if len(hits) >= _AUTH_RATE_MAX_ATTEMPTS:
        _AUTH_RATE_BUCKETS[bucket_key] = hits
        raise HTTPException(status_code=429, detail="Too many authentication attempts. Please wait a few minutes and retry.")
    hits.append(now)
    _AUTH_RATE_BUCKETS[bucket_key] = hits


def _revoke_token(token: str | None) -> None:
    payload = decode_session_token(token)
    if not payload:
        return
    jti = payload.get("jti")
    exp = int(payload.get("exp") or (time.time() + SESSION_TTL_SECONDS))
    if jti:
        _REVOKED_JTIS[str(jti)] = exp
        # Prune expired revocations lazily
        now = int(time.time())
        if len(_REVOKED_JTIS) > 512:
            for k in [k for k, v in _REVOKED_JTIS.items() if v < now]:
                _REVOKED_JTIS.pop(k, None)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iters_s, salt_hex, dk_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters_s))
        return hmac.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


def create_session_token(user: dict[str, Any]) -> str:
    payload = {
        "jti": secrets.token_hex(12),
        "uid": user["id"],
        "email": user["email"],
        "name": user["full_name"],
        "role": user["role"],
        "grade": user.get("employee_grade") or "L3",
        "dept": user.get("department") or "General",
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_auth_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def decode_session_token(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    try:
        b64, sig = token.rsplit(".", 1)
        expected = hmac.new(_auth_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        pad = "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        jti = payload.get("jti")
        if jti and str(jti) in _REVOKED_JTIS:
            return None
        if payload.get("role") not in ("employee", "admin"):
            return None
        return payload
    except Exception:
        return None


def _is_https_request(request: Request | None = None) -> bool:
    return bool(
        os.environ.get("VERCEL")
        or (request is not None and (request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"))
    )


def set_session_cookie(response: Response, token: str, request: Request | None = None):
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def clear_session_cookie(response: Response, request: Request | None = None):
    response.set_cookie(
        key=COOKIE_NAME,
        value="",
        max_age=0,
        expires=0,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def _extract_raw_token(request: Request) -> str | None:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        auth_hdr = request.headers.get("Authorization") or ""
        if auth_hdr.lower().startswith("bearer "):
            token = auth_hdr[7:].strip()
    return token


def get_current_user(request: Request) -> dict[str, Any] | None:
    payload = decode_session_token(_extract_raw_token(request))
    if not payload:
        return None
    uid = payload.get("uid")
    if uid:
        try:
            db_user = get_auth_store().get_user_by_id(str(uid))
            if db_user:
                payload = dict(payload)
                payload["grade"] = db_user.get("employee_grade") or DEFAULT_EMPLOYEE_GRADE
                payload["name"] = db_user.get("full_name") or payload.get("name")
                payload["role"] = db_user.get("role") or payload.get("role")
                payload["dept"] = db_user.get("department") or payload.get("dept")
        except Exception:
            pass
    return payload


def require_authenticated(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in to HeyHR.")
    return user


def require_employee(request: Request) -> dict[str, Any]:
    user = require_authenticated(request)
    if user.get("role") != "employee":
        raise HTTPException(
            status_code=403,
            detail="Admin accounts cannot access the Employee Chat portal. Please sign in with an Employee account.",
        )
    return user


def require_admin(request: Request) -> dict[str, Any]:
    user = require_authenticated(request)
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=403,
            detail="Employee accounts cannot access the Admin Console. Administrator privileges required.",
        )
    return user


def _resolve_pg_dsn() -> tuple[str | None, str]:
    """Resolve Postgres DSN with Neon prioritized cleanly."""
    return pg_conn.resolve_pg_dsn()


PG_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS heyhr_users (
        id TEXT PRIMARY KEY,
        email TEXT UNIQUE NOT NULL,
        full_name TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('employee', 'admin')),
        employee_grade TEXT NOT NULL DEFAULT 'L3',
        department TEXT NOT NULL DEFAULT 'General',
        password_hash TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_login_at TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS heyhr_login_audit (
        id TEXT PRIMARY KEY,
        user_id TEXT,
        email TEXT NOT NULL,
        role TEXT NOT NULL,
        event_type TEXT NOT NULL,
        ip_addr TEXT,
        ts TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
)

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS heyhr_users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('employee', 'admin')),
    employee_grade TEXT NOT NULL DEFAULT 'L3',
    department TEXT NOT NULL DEFAULT 'General',
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login_at TEXT
);
CREATE TABLE IF NOT EXISTS heyhr_login_audit (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    email TEXT NOT NULL,
    role TEXT NOT NULL,
    event_type TEXT NOT NULL,
    ip_addr TEXT,
    ts TEXT NOT NULL
);
"""


class AuthStore:
    """User & login-audit store backed by Neon Postgres (with automatic SQLite fallback offline)."""

    def __init__(self, sqlite_path: Path | None = None, force_sqlite: bool = False):
        self._force_sqlite = force_sqlite
        self._sqlite_path = sqlite_path or (Path(tempfile.gettempdir()) / "heyhr_auth.db")
        self._backend: str = "uninitialized"
        self._dsn: str | None = None
        self._seeded: bool = False
        self._last_error: str | None = None

    def _connect_pg(self, dsn: str):
        return pg_conn.connect_pg(dsn, dict_rows=True, autocommit=True, connect_timeout=15)

    def _connect_sqlite(self):
        self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(self._sqlite_path), check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    def _ensure_ready(self):
        if self._seeded:
            return
        dsn, kind = (None, "sqlite_fallback") if self._force_sqlite else _resolve_pg_dsn()
        if dsn:
            try:
                with self._connect_pg(dsn) as con:
                    for stmt in PG_STATEMENTS:
                        con.execute(stmt)
                self._dsn = dsn
                self._backend = kind
                self._last_error = None
                self._seeded = True
                self._seed_demo_accounts()
                return
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
        with self._connect_sqlite() as con:
            con.executescript(SQLITE_SCHEMA)
            con.commit()
        self._dsn = None
        self._backend = "sqlite_fallback"
        self._seeded = True
        self._seed_demo_accounts()

    @property
    def backend_name(self) -> str:
        self._ensure_ready()
        return self._backend

    @property
    def pg_dsn(self) -> str | None:
        self._ensure_ready()
        return self._dsn

    def status_info(self) -> dict[str, Any]:
        self._ensure_ready()
        label_map = {
            "neon_postgres": "Neon Postgres (Cloud Synced)",
            "postgres": "PostgreSQL Connected",
            "sqlite_fallback": "Local Auth Store",
        }
        emp_demo = demo_employee_credentials()
        adm_demo = demo_admin_credentials()
        return {
            "backend": self._backend,
            "auth_configured": auth_secret_configured(),
            "demo_mode": bool(emp_demo or adm_demo),
            "demo_employee_enabled": bool(emp_demo),
            "demo_admin_enabled": bool(adm_demo),
            "google_oauth_enabled": _google_oauth_config() is not None,
            "backend_label": label_map.get(self._backend, self._backend),
            "neon_connected": self._backend == "neon_postgres",
            "admin_code_required": True,
            "admin_signup_enabled": bool(_active_admin_signup_code()),
        }

    def _seed_demo_accounts(self):
        """Seed demo accounts ONLY when demo mode is explicitly enabled and env passwords are set."""
        if not demo_accounts_enabled():
            return
        candidates: list[tuple[str, str, str, str, str, str]] = []
        emp_cred = demo_employee_credentials()
        if emp_cred:
            emp_grade = (os.environ.get("DEMO_EMPLOYEE_GRADE") or "L3").strip().upper()
            if emp_grade not in VALID_GRADES:
                emp_grade = "L3"
            candidates.append((emp_cred[0], "Aarav Sharma", "employee", emp_grade, "Engineering", emp_cred[1]))
        adm_cred = demo_admin_credentials()
        if adm_cred:
            candidates.append((adm_cred[0], "Meera Nair", "admin", DEFAULT_ADMIN_GRADE, "HR Operations", adm_cred[1]))

        for email, name, role, grade, dept, pw in candidates:
            existing = self.get_user_by_email(email)
            if not existing:
                self._insert_user(
                    uid=f"usr-{uuid.uuid4().hex[:10]}",
                    email=email,
                    full_name=name,
                    role=role,
                    grade=grade,
                    department=dept,
                    pw_hash=hash_password(pw),
                )
            elif not verify_password(pw, existing.get("password_hash") or ""):
                # Keep demo password synced with current env var when demo mode is active
                new_hash = hash_password(pw)
                if self._dsn:
                    with self._connect_pg(self._dsn) as con:
                        con.execute("UPDATE heyhr_users SET password_hash=%s WHERE id=%s", (new_hash, existing["id"]))
                else:
                    with self._connect_sqlite() as con:
                        con.execute("UPDATE heyhr_users SET password_hash=? WHERE id=?", (new_hash, existing["id"]))
                        con.commit()

    def ensure_demo_accounts_seeded(self):
        self._ensure_ready()
        self._seed_demo_accounts()

    def _insert_user(self, *, uid: str, email: str, full_name: str, role: str, grade: str, department: str, pw_hash: str):
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    "INSERT INTO heyhr_users (id, email, full_name, role, employee_grade, department, password_hash) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (email) DO NOTHING",
                    (uid, email.lower(), full_name, role, grade, department, pw_hash),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    "INSERT OR IGNORE INTO heyhr_users (id, email, full_name, role, employee_grade, department, password_hash, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (uid, email.lower(), full_name, role, grade, department, pw_hash, now_iso),
                )
                con.commit()

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        self._ensure_ready()
        em = (email or "").strip().lower()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                row = con.execute("SELECT * FROM heyhr_users WHERE email=%s", (em,)).fetchone()
                return dict(row) if row else None
        with self._connect_sqlite() as con:
            row = con.execute("SELECT * FROM heyhr_users WHERE email=?", (em,)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, uid: str) -> dict[str, Any] | None:
        self._ensure_ready()
        target = (uid or "").strip()
        if not target:
            return None
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                row = con.execute("SELECT * FROM heyhr_users WHERE id=%s", (target,)).fetchone()
                return dict(row) if row else None
        with self._connect_sqlite() as con:
            row = con.execute("SELECT * FROM heyhr_users WHERE id=?", (target,)).fetchone()
            return dict(row) if row else None

    def update_user_grade(
        self,
        user_id: str,
        employee_grade: str,
        *,
        admin_email: str = "",
        ip_addr: str = "",
    ) -> dict[str, Any]:
        """Admin-only: assign an employee's official grade (L1-L5) on their account."""
        self._ensure_ready()
        grade = (employee_grade or "").strip().upper()
        if grade not in VALID_GRADES:
            raise ValueError(f"Invalid grade '{employee_grade}'. Must be one of {', '.join(VALID_GRADES)}.")
        existing = self.get_user_by_id(user_id)
        if not existing:
            raise KeyError(f"User {user_id} not found.")
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute("UPDATE heyhr_users SET employee_grade=%s WHERE id=%s", (grade, user_id))
        else:
            with self._connect_sqlite() as con:
                con.execute("UPDATE heyhr_users SET employee_grade=? WHERE id=?", (grade, user_id))
                con.commit()
        self.record_audit(
            user_id=user_id,
            email=existing["email"],
            role=existing["role"],
            event_type=f"grade_assigned:{grade}",
            ip_addr=ip_addr or admin_email,
        )
        updated = self.get_user_by_id(user_id)
        assert updated is not None
        return self._public_user(updated)

    def record_audit(self, *, user_id: str | None, email: str, role: str, event_type: str, ip_addr: str = ""):
        self._ensure_ready()
        aid = f"log-{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute(
                    "INSERT INTO heyhr_login_audit (id, user_id, email, role, event_type, ip_addr) VALUES (%s, %s, %s, %s, %s, %s)",
                    (aid, user_id, email.lower(), role, event_type, ip_addr[:64]),
                )
        else:
            with self._connect_sqlite() as con:
                con.execute(
                    "INSERT INTO heyhr_login_audit (id, user_id, email, role, event_type, ip_addr, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (aid, user_id, email.lower(), role, event_type, ip_addr[:64], now_iso),
                )
                con.commit()

    def signup(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        role: str,
        department: str = "General",
        admin_code: str = "",
        ip_addr: str = "",
    ) -> dict[str, Any]:
        self._ensure_ready()
        em = (email or "").strip().lower()
        name = (full_name or "").strip()
        r = (role or "employee").strip().lower()
        if not EMAIL_RE.match(em):
            raise ValueError("Please enter a valid work email address.")
        if len(name) < 2:
            raise ValueError("Please enter your full name (at least 2 characters).")
        if len(password or "") < 6:
            raise ValueError("Password must be at least 6 characters long.")
        if r not in ("employee", "admin"):
            raise ValueError("Role must be 'employee' or 'admin'.")
        if r == "admin":
            expected_code = _active_admin_signup_code()
            if not expected_code:
                raise PermissionError("Administrator self-registration is disabled because ADMIN_SIGNUP_CODE is not configured.")
            if not hmac.compare_digest((admin_code or "").strip(), expected_code):
                raise ValueError("Invalid Admin Access Code. Contact HR IT to obtain your administrator signup key.")
        if self.get_user_by_email(em):
            raise ValueError("An account with this email already exists. Please sign in instead.")

        # Employees cannot choose their own grade at signup — assign least-privilege default until Admin updates it.
        grade = DEFAULT_ADMIN_GRADE if r == "admin" else DEFAULT_EMPLOYEE_GRADE
        dept = (department or ("HR Operations" if r == "admin" else "General")).strip()[:60]
        uid = f"usr-{uuid.uuid4().hex[:10]}"
        self._insert_user(
            uid=uid,
            email=em,
            full_name=name,
            role=r,
            grade=grade,
            department=dept,
            pw_hash=hash_password(password),
        )
        self.record_audit(user_id=uid, email=em, role=r, event_type="signup", ip_addr=ip_addr)
        user = self.get_user_by_email(em)
        assert user is not None
        return self._public_user(user)

    def authenticate(self, *, email: str, password: str, expected_role: str | None = None, ip_addr: str = "") -> dict[str, Any]:
        self._ensure_ready()
        em = (email or "").strip().lower()
        if em in _reserved_demo_emails():
            if not demo_accounts_enabled():
                self.record_audit(user_id=None, email=em, role=expected_role or "unknown", event_type="demo_disabled", ip_addr=ip_addr)
                raise PermissionError("Demo accounts are disabled on this server.")
            self._seed_demo_accounts()
        user = self.get_user_by_email(em)
        if not user or not verify_password(password or "", user["password_hash"]):
            self.record_audit(user_id=None, email=em, role=expected_role or "unknown", event_type="login_failed", ip_addr=ip_addr)
            raise ValueError("Invalid email or password.")
        if expected_role and user["role"] != expected_role:
            self.record_audit(user_id=user["id"], email=em, role=user["role"], event_type="role_mismatch", ip_addr=ip_addr)
            portal_name = "Admin Console" if expected_role == "admin" else "Employee Portal"
            actual_name = "Administrator" if user["role"] == "admin" else "Employee"
            raise PermissionError(
                f"This account is registered as an {actual_name}. Please switch to the {actual_name} login portal instead of {portal_name}."
            )
        now_iso = datetime.now(timezone.utc).isoformat()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute("UPDATE heyhr_users SET last_login_at=NOW() WHERE id=%s", (user["id"],))
        else:
            with self._connect_sqlite() as con:
                con.execute("UPDATE heyhr_users SET last_login_at=? WHERE id=?", (now_iso, user["id"]))
                con.commit()
        self.record_audit(user_id=user["id"], email=em, role=user["role"], event_type="login_success", ip_addr=ip_addr)
        return self._public_user(user)

    def authenticate_google(
        self,
        *,
        email: str,
        full_name: str,
        expected_role: str = "employee",
        ip_addr: str = "",
    ) -> dict[str, Any]:
        """Sign in or provision an employee via verified Google OIDC identity (strict RBAC preserved)."""
        self._ensure_ready()
        em = (email or "").strip().lower()
        role_req = (expected_role or "employee").strip().lower()
        if role_req not in ("employee", "admin"):
            role_req = "employee"
        if not EMAIL_RE.match(em):
            raise ValueError("Google did not return a valid email address.")

        user = self.get_user_by_email(em)
        now_iso = datetime.now(timezone.utc).isoformat()
        if user:
            if user["role"] != role_req:
                self.record_audit(user_id=user["id"], email=em, role=user["role"], event_type="role_mismatch", ip_addr=ip_addr)
                portal_name = "Admin Console" if role_req == "admin" else "Employee Portal"
                actual_name = "Administrator" if user["role"] == "admin" else "Employee"
                raise PermissionError(
                    f"This Google account is registered as an {actual_name}. Switch to the {actual_name} portal instead of {portal_name}."
                )
            if self._dsn:
                with self._connect_pg(self._dsn) as con:
                    con.execute("UPDATE heyhr_users SET last_login_at=NOW() WHERE id=%s", (user["id"],))
            else:
                with self._connect_sqlite() as con:
                    con.execute("UPDATE heyhr_users SET last_login_at=? WHERE id=?", (now_iso, user["id"]))
                    con.commit()
            self.record_audit(user_id=user["id"], email=em, role=user["role"], event_type="google_login_success", ip_addr=ip_addr)
            return self._public_user(user)

        # Auto-provisioning policy: employees auto-provision; admins fail-closed unless explicitly allowlisted
        if role_req == "admin" and em not in _google_admin_allowlist():
            self.record_audit(user_id=None, email=em, role="admin", event_type="google_admin_denied", ip_addr=ip_addr)
            raise PermissionError(
                "No administrator account exists for this Google email. Sign up with your Admin Access Code or sign in on the Employee Portal."
            )

        clean_name = (full_name or em.split("@")[0]).strip()[:80]
        if len(clean_name) < 2:
            clean_name = "HeyHR User"
        uid = f"usr-{uuid.uuid4().hex[:10]}"
        self._insert_user(
            uid=uid,
            email=em,
            full_name=clean_name,
            role=role_req,
            grade=DEFAULT_ADMIN_GRADE if role_req == "admin" else DEFAULT_EMPLOYEE_GRADE,
            department="HR Operations" if role_req == "admin" else "General",
            pw_hash=hash_password(secrets.token_urlsafe(32)),
        )
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                con.execute("UPDATE heyhr_users SET last_login_at=NOW() WHERE id=%s", (uid,))
        else:
            with self._connect_sqlite() as con:
                con.execute("UPDATE heyhr_users SET last_login_at=? WHERE id=?", (now_iso, uid))
                con.commit()
        self.record_audit(user_id=uid, email=em, role=role_req, event_type="google_signup", ip_addr=ip_addr)
        created = self.get_user_by_email(em)
        assert created is not None
        return self._public_user(created)

    def list_users_and_audit(self, limit: int = 40) -> dict[str, Any]:
        self._ensure_ready()
        if self._dsn:
            with self._connect_pg(self._dsn) as con:
                urows = con.execute(
                    "SELECT id, email, full_name, role, employee_grade, department, created_at, last_login_at "
                    "FROM heyhr_users ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                ).fetchall()
                arows = con.execute(
                    "SELECT id, email, role, event_type, ip_addr, ts FROM heyhr_login_audit ORDER BY ts DESC LIMIT %s",
                    (limit,),
                ).fetchall()
        else:
            with self._connect_sqlite() as con:
                urows = con.execute(
                    "SELECT id, email, full_name, role, employee_grade, department, created_at, last_login_at "
                    "FROM heyhr_users ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                arows = con.execute(
                    "SELECT id, email, role, event_type, ip_addr, ts FROM heyhr_login_audit ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()

        users = []
        for r in urows:
            d = dict(r)
            for k in ("created_at", "last_login_at"):
                if hasattr(d.get(k), "isoformat"):
                    d[k] = d[k].isoformat()
            users.append(d)
        audits = []
        for r in arows:
            d = dict(r)
            if hasattr(d.get("ts"), "isoformat"):
                d["ts"] = d["ts"].isoformat()
            audits.append(d)
        return {
            "storage": self.status_info(),
            "counts": {
                "total": len(users),
                "employees": sum(1 for u in users if u["role"] == "employee"),
                "admins": sum(1 for u in users if u["role"] == "admin"),
            },
            "users": users,
            "recent_logins": audits,
        }

    @staticmethod
    def _public_user(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "role": row["role"],
            "employee_grade": row.get("employee_grade") or "L3",
            "department": row.get("department") or "General",
        }


_default_auth_store: AuthStore | None = None


def get_auth_store() -> AuthStore:
    global _default_auth_store
    if _default_auth_store is None:
        _default_auth_store = AuthStore()
    return _default_auth_store


def register_auth_middleware_and_routes(app, *, get_active_policies_fn):
    """Attach strict Employee/Admin default-deny RBAC, security headers, and /auth/* routes."""
    from fastapi.responses import JSONResponse

    EMPLOYEE_ONLY_EXACT = {
        "/chat", "/demo/race", "/voice/script", "/policies/active",
        "/approvals", "/escalations", "/trips", "/trips/estimate",
        "/policies/notices/pending",
    }
    EMPLOYEE_ONLY_PREFIXES = ("/policy/clause/", "/cost/", "/me/", "/trips/", "/policies/notices/")
    ADMIN_ONLY_PREFIXES = ("/admin/", "/qa/")
    AUTH_ANY_PREFIXES = ("/reimbursements/",)
    NO_STORE_PREFIXES = (
        "/auth/", "/admin/", "/chat", "/approvals", "/escalations",
        "/reimbursements/", "/cost/", "/me/", "/trips", "/policies/", "/policy/",
    )

    def _apply_security_headers(resp: Response, path: str, request: Request) -> Response:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if _is_https_request(request):
            resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if path == "/" or path.startswith(NO_STORE_PREFIXES):
            resp.headers["Cache-Control"] = "no-store, private"
            resp.headers["Pragma"] = "no-cache"
        return resp

    @app.middleware("http")
    async def rbac_middleware(request: Request, call_next):
        raw_path = request.url.path
        path = raw_path.rstrip("/") or "/"

        if request.method == "OPTIONS":
            return _apply_security_headers(await call_next(request), path, request)

        # Public allowlist (strictly minimal; /reports/ is NO LONGER public; docs disabled on Vercel)
        is_public_docs = (not os.environ.get("VERCEL")) and path in ("/docs", "/openapi.json", "/redoc", "/docs/oauth2-redirect")
        if (
            path in ("/", "/favicon.ico", "/health")
            or is_public_docs
            or path.startswith(("/static/", "/auth/", "/webhooks/"))
        ):
            return _apply_security_headers(await call_next(request), path, request)

        need_admin = path.startswith(ADMIN_ONLY_PREFIXES) or path in ("/docs", "/openapi.json", "/redoc")
        need_employee = path in EMPLOYEE_ONLY_EXACT or path.startswith(EMPLOYEE_ONLY_PREFIXES)
        need_any = path.startswith(AUTH_ANY_PREFIXES)

        # Fail closed if AUTH_SECRET is missing on any protected route
        if not auth_secret_configured():
            return _apply_security_headers(
                JSONResponse(
                    status_code=503,
                    content={"detail": "Authentication is disabled: AUTH_SECRET environment variable is not configured."},
                ),
                path,
                request,
            )

        # Default-deny: every non-public route requires authentication
        user = get_current_user(request)
        if not user:
            return _apply_security_headers(
                JSONResponse(status_code=401, content={"detail": "Authentication required. Please sign in to HeyHR."}),
                path,
                request,
            )
        if need_admin and user.get("role") != "admin":
            return _apply_security_headers(
                JSONResponse(
                    status_code=403,
                    content={"detail": "Employee accounts cannot access the Admin Console. Administrator privileges required."},
                ),
                path,
                request,
            )
        if need_employee and user.get("role") != "employee":
            return _apply_security_headers(
                JSONResponse(
                    status_code=403,
                    content={"detail": "Admin accounts cannot access the Employee Chat portal. Please sign in with an Employee account."},
                ),
                path,
                request,
            )
        if not (need_admin or need_employee or need_any):
            # Any unrecognized protected path defaults to authenticated access only
            pass
        return _apply_security_headers(await call_next(request), path, request)

    @app.get("/auth/status")
    def auth_status():
        return get_auth_store().status_info()

    @app.get("/auth/me")
    def auth_me(request: Request):
        user = get_current_user(request)
        if not user:
            return {"authenticated": False, "user": None}
        return {"authenticated": True, "user": user}

    @app.post("/auth/signup")
    def auth_signup(body: SignupIn, request: Request, response: Response):
        if not auth_secret_configured():
            raise HTTPException(status_code=503, detail="Authentication is disabled: AUTH_SECRET environment variable is not configured.")
        if body.employee_grade is not None or body.grade is not None:
            raise HTTPException(
                status_code=403,
                detail="Users cannot choose or submit their own grade at signup. Grades are assigned by an administrator.",
            )
        ip = request.client.host if request.client else ""
        _check_auth_rate_limit(f"signup:{ip}")
        try:
            user = get_auth_store().signup(
                email=body.email,
                password=body.password,
                full_name=body.full_name,
                role=body.role,
                department=body.department,
                admin_code=body.admin_code,
                ip_addr=ip,
            )
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        try:
            token = create_session_token(user)
        except AuthConfigError as e:
            raise HTTPException(status_code=503, detail=str(e))
        set_session_cookie(response, token, request)
        return {
            "authenticated": True,
            "user": {
                "uid": user["id"],
                "email": user["email"],
                "name": user["full_name"],
                "role": user["role"],
                "grade": user["employee_grade"],
                "dept": user["department"],
            },
            "storage": get_auth_store().status_info(),
        }

    @app.post("/auth/login")
    def auth_login(body: LoginIn, request: Request, response: Response):
        if not auth_secret_configured():
            raise HTTPException(status_code=503, detail="Authentication is disabled: AUTH_SECRET environment variable is not configured.")
        ip = request.client.host if request.client else ""
        _check_auth_rate_limit(f"login:{ip}:{(body.email or '').strip().lower()}")
        try:
            user = get_auth_store().authenticate(
                email=body.email,
                password=body.password,
                expected_role=body.expected_role,
                ip_addr=ip,
            )
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=401, detail=str(e))
        try:
            token = create_session_token(user)
        except AuthConfigError as e:
            raise HTTPException(status_code=503, detail=str(e))
        set_session_cookie(response, token, request)
        return {
            "authenticated": True,
            "user": {
                "uid": user["id"],
                "email": user["email"],
                "name": user["full_name"],
                "role": user["role"],
                "grade": user["employee_grade"],
                "dept": user["department"],
            },
            "storage": get_auth_store().status_info(),
        }

    @app.post("/auth/demo-login")
    def auth_demo_login(body: DemoLoginIn, request: Request, response: Response):
        """Server-side demo sign-in (only when demo mode + env passwords are enabled; zero passwords in client JS)."""
        if not auth_secret_configured():
            raise HTTPException(status_code=503, detail="Authentication is disabled: AUTH_SECRET environment variable is not configured.")
        target_role = (body.role or "employee").strip().lower()
        if target_role not in ("employee", "admin"):
            raise HTTPException(status_code=400, detail="Role must be 'employee' or 'admin'.")
        creds = demo_admin_credentials() if target_role == "admin" else demo_employee_credentials()
        if not creds:
            raise HTTPException(status_code=403, detail="Demo accounts are disabled on this server.")
        ip = request.client.host if request.client else ""
        _check_auth_rate_limit(f"demo:{ip}:{target_role}")
        em, pw = creds
        store_inst = get_auth_store()
        store_inst.ensure_demo_accounts_seeded()
        try:
            user = store_inst.authenticate(email=em, password=pw, expected_role=target_role, ip_addr=ip)
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=401, detail=str(e))
        try:
            token = create_session_token(user)
        except AuthConfigError as e:
            raise HTTPException(status_code=503, detail=str(e))
        set_session_cookie(response, token, request)
        return {
            "authenticated": True,
            "user": {
                "uid": user["id"],
                "email": user["email"],
                "name": user["full_name"],
                "role": user["role"],
                "grade": user["employee_grade"],
                "dept": user["department"],
            },
            "storage": store_inst.status_info(),
        }

    @app.post("/auth/logout")
    def auth_logout(request: Request, response: Response):
        _revoke_token(_extract_raw_token(request))
        clear_session_cookie(response, request)
        return {"authenticated": False, "logged_out": True}

    def _oauth_error_redirect(msg: str, role: str = "employee") -> RedirectResponse:
        qs = urllib.parse.urlencode({"auth_error": msg, "auth_role": role})
        return RedirectResponse(url=f"/?{qs}", status_code=302)

    @app.get("/auth/google/start")
    def auth_google_start(request: Request, role: str = "employee"):
        target_role = "admin" if (role or "").strip().lower() == "admin" else "employee"
        if not auth_secret_configured():
            return _oauth_error_redirect("Authentication is not configured on this server (AUTH_SECRET missing).", target_role)
        cfg = _google_oauth_config()
        if not cfg:
            return _oauth_error_redirect("Google sign-in is not configured on this server.", target_role)
        client_id, _ = cfg
        state_nonce = secrets.token_urlsafe(24)
        verifier = secrets.token_urlsafe(48)
        redirect_uri = _google_redirect_uri(request)
        params = urllib.parse.urlencode({
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state_nonce,
            "code_challenge": _pkce_challenge(verifier),
            "code_challenge_method": "S256",
            "prompt": "select_account",
        })
        resp = RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=302)
        signed = _sign_oauth_state({
            "state": state_nonce,
            "verifier": verifier,
            "role": target_role,
            "redirect_uri": redirect_uri,
            "exp": int(time.time()) + OAUTH_STATE_TTL_SECONDS,
        })
        resp.set_cookie(
            key=OAUTH_STATE_COOKIE,
            value=signed,
            max_age=OAUTH_STATE_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request),
            path="/",
        )
        return resp

    @app.get("/auth/google/callback")
    def auth_google_callback(
        request: Request,
        code: str | None = None,
        state: str | None = None,
        error: str | None = None,
    ):
        cookie_raw = request.cookies.get(OAUTH_STATE_COOKIE)
        st = _verify_oauth_state(cookie_raw)
        target_role = (st or {}).get("role") or "employee"

        def _fail(msg: str) -> RedirectResponse:
            r = _oauth_error_redirect(msg, target_role)
            r.delete_cookie(OAUTH_STATE_COOKIE, path="/")
            return r

        if error:
            return _fail("Google sign-in was cancelled.")
        if not st or not state or not code or not hmac.compare_digest(str(st.get("state") or ""), str(state)):
            return _fail("Sign-in session expired or invalid. Please try again.")

        cfg = _google_oauth_config()
        if not cfg:
            return _fail("Google sign-in is not configured on this server.")
        client_id, client_secret = cfg
        ip = request.client.host if request.client else ""
        _check_auth_rate_limit(f"google:{ip}")

        try:
            with httpx.Client(timeout=15.0) as hc:
                tok_res = hc.post(
                    GOOGLE_TOKEN_URL,
                    data={
                        "code": code,
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "redirect_uri": st.get("redirect_uri") or _google_redirect_uri(request),
                        "grant_type": "authorization_code",
                        "code_verifier": st.get("verifier") or "",
                    },
                )
                if tok_res.status_code != 200:
                    return _fail("Could not verify Google authorization code. Check your GCP redirect URI and credentials.")
                access_token = (tok_res.json() or {}).get("access_token")
                if not access_token:
                    return _fail("Google did not return an access token.")
                ui_res = hc.get(
                    GOOGLE_USERINFO_URL,
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                if ui_res.status_code != 200:
                    return _fail("Could not fetch Google profile details.")
                profile = ui_res.json() or {}
        except Exception:
            return _fail("Could not reach Google authentication servers. Please try again.")

        if not profile.get("email") or not profile.get("email_verified"):
            return _fail("A verified Google email address is required to sign in.")

        try:
            user = get_auth_store().authenticate_google(
                email=str(profile["email"]),
                full_name=str(profile.get("name") or ""),
                expected_role=target_role,
                ip_addr=ip,
            )
        except (PermissionError, ValueError) as exc:
            return _fail(str(exc))

        token = create_session_token(user)
        resp = RedirectResponse(url="/", status_code=302)
        set_session_cookie(resp, token, request)
        resp.delete_cookie(OAUTH_STATE_COOKIE, path="/")
        return resp

    @app.get("/policies/active")
    def employee_active_policies():
        return get_active_policies_fn()

    @app.get("/admin/users")
    def admin_users():
        return get_auth_store().list_users_and_audit(limit=50)

    @app.patch("/admin/users/{user_id}/grade")
    def admin_update_user_grade(user_id: str, body: UpdateUserGradeIn, request: Request):
        admin_user = require_admin(request)
        ip = request.client.host if request.client else ""
        try:
            updated = get_auth_store().update_user_grade(
                user_id,
                body.employee_grade,
                admin_email=admin_user.get("email") or "",
                ip_addr=ip,
            )
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"updated": True, "user": updated}

