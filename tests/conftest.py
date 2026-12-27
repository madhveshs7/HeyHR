"""Pytest test configuration: provide isolated test-only auth/webhook/demo env vars.

Production code has zero hardcoded default secrets or demo passwords; tests that verify
missing-secret / disabled-demo fail-closed behavior explicitly clear these with `monkeypatch.delenv`.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("AUTH_SECRET", "pytest-isolated-auth-secret-key-do-not-use-in-prod-0123456789")
os.environ.setdefault("ADMIN_SIGNUP_CODE", "PYTEST-ADMIN-KEY-2026")
os.environ.setdefault("N8N_WEBHOOK_SECRET", "PYTEST-N8N-WEBHOOK-KEY-2026")
os.environ.setdefault("HEYHR_DEMO_MODE", "true")
os.environ.setdefault("DEMO_EMPLOYEE_PASSWORD", "PytestEmpPass!2026")
os.environ.setdefault("DEMO_ADMIN_PASSWORD", "PytestAdmPass!2026")

# Isolate local SQLite auth/workspace stores during pytest so tests never mutate a live Neon DB.
os.environ["NEON_DATABASE_URL"] = ""
os.environ["POSTGRES_URL"] = ""
os.environ["POSTGRES_PRISMA_URL"] = ""
if "neon.tech" in (os.environ.get("DATABASE_URL") or "").lower():
    os.environ["DATABASE_URL"] = ""

_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="heyhr_pytest_"))
from hrassist import auth as _auth  # noqa: E402

_auth._default_auth_store = _auth.AuthStore(sqlite_path=_TEST_DB_DIR / "auth.db", force_sqlite=True)
