"""Provision the exact HeyHR PostgreSQL/Neon database schema in strict isolation.

Guarantees:
  - NEVER fuses with or modifies an existing populated database.
  - Database mode (default): creates a brand-new database (e.g. `heyhr_isolated`) on the target
    Postgres/Neon server and ABORTS if that database already exists.
  - Schema mode (`--schema <name>`): creates a brand-new PostgreSQL schema on a server where
    only a single database is permitted, and ABORTS if that schema already exists.
  - Applies the exact DDL from `infra/isolated-db/01_heyhr_complete_schema.sql` (and optionally
    `02_local_eval_schema.sql`) and verifies every expected table & sequence is created.

Examples:
  # 1. Provision a brand-new isolated database on Neon or Postgres (never touches existing DBs):
  python scripts/setup_isolated_db.py --admin-dsn "$NEON_ADMIN_URL" --create-database heyhr_isolated

  # 2. Provision a brand-new isolated schema when restricted to one DB:
  python scripts/setup_isolated_db.py --admin-dsn "$NEON_DATABASE_URL" --schema heyhr_isolated

  # 3. Preview without executing:
  python scripts/setup_isolated_db.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrassist import pg_conn  # noqa: E402

SCHEMA_DIR = ROOT / "infra" / "isolated-db"
CLOUD_SCHEMA_FILE = SCHEMA_DIR / "01_heyhr_complete_schema.sql"
LOCAL_EVAL_SCHEMA_FILE = SCHEMA_DIR / "02_local_eval_schema.sql"

IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{1,62}$")

EXPECTED_CLOUD_TABLES: tuple[str, ...] = (
    "rag_chunk_embeddings",
    "heyhr_users",
    "heyhr_login_audit",
    "heyhr_policy_notices",
    "heyhr_policy_acks",
    "heyhr_claims",
    "heyhr_seen_bills",
    "heyhr_leave_ledger",
    "heyhr_trips",
    "heyhr_approvals",
    "heyhr_escalations",
    "heyhr_safety_events",
    "heyhr_policy_state",
    "heyhr_policy_snapshots",
    "heyhr_policy_audit",
    "heyhr_chat_sessions",
    "heyhr_chat_messages",
    "heyhr_unanswered_topics",
)

EXPECTED_CLOUD_SEQUENCES: tuple[str, ...] = (
    "heyhr_approvals_seq",
    "heyhr_escalations_seq",
)

EXPECTED_LOCAL_EVAL_TABLES: tuple[str, ...] = (
    "chunks",
    "cost_log",
    "cache",
    "domain_versions",
    "eval_runs",
    "approval_requests",
)


def validate_identifier(name: str, kind: str = "identifier") -> str:
    clean = (name or "").strip().lower()
    if not IDENT_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid {kind} {name!r}: must start with a lowercase letter and use only [a-z0-9_] (2-63 chars)."
        )
    if clean in ("public", "postgres", "template0", "template1", "neondb"):
        raise ValueError(
            f"Refusing to target reserved/default {kind} {clean!r}; pick a dedicated isolated name (e.g. 'heyhr_isolated')."
        )
    return clean


def replace_dsn_database(dsn: str, new_db: str) -> str:
    parsed = urllib.parse.urlsplit(dsn)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, f"/{new_db}", parsed.query, parsed.fragment))


def redact_dsn(dsn: str) -> str:
    parsed = urllib.parse.urlsplit(dsn)
    if parsed.password is None:
        return dsn
    user = parsed.username or ""
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{user}:***@{host}{port}" if user else f"{host}{port}"
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def load_schema_sql(*, include_local_eval: bool = False) -> str:
    parts = [CLOUD_SCHEMA_FILE.read_text(encoding="utf-8")]
    if include_local_eval:
        parts.append(LOCAL_EVAL_SCHEMA_FILE.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def split_sql_statements(sql: str) -> list[str]:
    stmts: list[str] = []
    buf: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buf.append(line)
        if stripped.endswith(";"):
            stmts.append("\n".join(buf).strip())
            buf = []
    if buf:
        tail = "\n".join(buf).strip()
        if tail:
            stmts.append(tail)
    return stmts


def provision_isolated_database(
    admin_dsn: str,
    *,
    db_name: str = "heyhr_isolated",
    include_local_eval: bool = False,
    connect_fn: Any = None,
) -> dict[str, Any]:
    """Create a brand-new database `db_name` (refusing if it already exists) and apply the exact HeyHR schema."""
    target_db = validate_identifier(db_name, kind="database")
    conn_fn = connect_fn or (lambda d: pg_conn.connect_pg(d, dict_rows=False, autocommit=True, connect_timeout=15))

    with conn_fn(admin_dsn) as admin_con:
        row = admin_con.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,)).fetchone()
        if row is not None:
            raise RuntimeError(
                f"Database '{target_db}' already exists. Refusing to fuse with an existing database — "
                "choose a fresh --create-database name."
            )
        admin_con.execute(f'CREATE DATABASE "{target_db}"')

    target_dsn = replace_dsn_database(admin_dsn, target_db)
    sql_text = load_schema_sql(include_local_eval=include_local_eval)
    statements = split_sql_statements(sql_text)

    with conn_fn(target_dsn) as con:
        for stmt in statements:
            con.execute(stmt)
        found_tables = {
            str(r[0])
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
            ).fetchall()
        }
        found_seqs = {
            str(r[0])
            for r in con.execute(
                "SELECT sequence_name FROM information_schema.sequences WHERE sequence_schema = 'public'"
            ).fetchall()
        }

    expected_tables = list(EXPECTED_CLOUD_TABLES) + (list(EXPECTED_LOCAL_EVAL_TABLES) if include_local_eval else [])
    missing_tables = [t for t in expected_tables if t not in found_tables]
    missing_seqs = [s for s in EXPECTED_CLOUD_SEQUENCES if s not in found_seqs]
    if missing_tables or missing_seqs:
        raise RuntimeError(f"Schema verification failed: missing_tables={missing_tables}, missing_seqs={missing_seqs}")

    return {
        "mode": "database",
        "database": target_db,
        "target_dsn_redacted": redact_dsn(target_dsn),
        "tables_created": len(expected_tables),
        "sequences_created": len(EXPECTED_CLOUD_SEQUENCES),
        "include_local_eval": include_local_eval,
    }


def provision_isolated_schema(
    dsn: str,
    *,
    schema_name: str = "heyhr_isolated",
    include_local_eval: bool = False,
    connect_fn: Any = None,
) -> dict[str, Any]:
    """Create a brand-new isolated schema (refusing if it already exists) and apply the exact HeyHR DDL inside it."""
    target_schema = validate_identifier(schema_name, kind="schema")
    conn_fn = connect_fn or (lambda d: pg_conn.connect_pg(d, dict_rows=False, autocommit=True, connect_timeout=15))

    sql_text = load_schema_sql(include_local_eval=include_local_eval)
    statements = split_sql_statements(sql_text)

    with conn_fn(dsn) as con:
        row = con.execute(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s",
            (target_schema,),
        ).fetchone()
        if row is not None:
            raise RuntimeError(
                f"Schema '{target_schema}' already exists. Refusing to fuse with an existing schema — "
                "choose a fresh --schema name."
            )
        con.execute("CREATE EXTENSION IF NOT EXISTS vector")
        con.execute(f'CREATE SCHEMA "{target_schema}"')
        con.execute(f'SET search_path TO "{target_schema}", public')
        for stmt in statements:
            if stmt.upper().startswith("CREATE EXTENSION"):
                continue
            con.execute(stmt)
        found_tables = {
            str(r[0])
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s",
                (target_schema,),
            ).fetchall()
        }
        found_seqs = {
            str(r[0])
            for r in con.execute(
                "SELECT sequence_name FROM information_schema.sequences WHERE sequence_schema = %s",
                (target_schema,),
            ).fetchall()
        }

    expected_tables = list(EXPECTED_CLOUD_TABLES) + (list(EXPECTED_LOCAL_EVAL_TABLES) if include_local_eval else [])
    missing_tables = [t for t in expected_tables if t not in found_tables]
    missing_seqs = [s for s in EXPECTED_CLOUD_SEQUENCES if s not in found_seqs]
    if missing_tables or missing_seqs:
        raise RuntimeError(f"Schema verification failed: missing_tables={missing_tables}, missing_seqs={missing_seqs}")

    return {
        "mode": "schema",
        "schema": target_schema,
        "target_dsn_redacted": redact_dsn(dsn),
        "tables_created": len(expected_tables),
        "sequences_created": len(EXPECTED_CLOUD_SEQUENCES),
        "include_local_eval": include_local_eval,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an isolated HeyHR PostgreSQL/Neon database without fusing with existing DBs.")
    parser.add_argument(
        "--admin-dsn",
        type=str,
        default="",
        help="Postgres/Neon DSN (falls back to HEYHR_ISOLATED_ADMIN_DSN env var; intentionally ignores active NEON_DATABASE_URL unless passed explicitly).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--create-database", type=str, default="heyhr_isolated", help="Create a brand-new isolated database (default: heyhr_isolated).")
    group.add_argument("--schema", type=str, default=None, help="Create a brand-new isolated PostgreSQL schema instead of a new database.")
    parser.add_argument("--include-local-eval", action="store_true", help="Also create the 6 local/eval tables from 02_local_eval_schema.sql.")
    parser.add_argument("--dry-run", action="store_true", help="Validate identifiers and print the exact SQL statements without connecting.")
    args = parser.parse_args()

    if args.dry_run:
        target = validate_identifier(args.schema or args.create_database, kind=("schema" if args.schema else "database"))
        stmts = split_sql_statements(load_schema_sql(include_local_eval=args.include_local_eval))
        print(f"DRY RUN OK: target={'schema:' if args.schema else 'database:'}{target} | statements={len(stmts)}")
        return 0

    dsn = (args.admin_dsn or os.environ.get("HEYHR_ISOLATED_ADMIN_DSN") or "").strip()
    if not dsn:
        print(
            "ERROR: Provide --admin-dsn or set HEYHR_ISOLATED_ADMIN_DSN. "
            "(Active NEON_DATABASE_URL is intentionally NOT auto-used to prevent fusing with existing databases.)",
            file=sys.stderr,
        )
        return 2

    if args.schema:
        res = provision_isolated_schema(dsn, schema_name=args.schema, include_local_eval=args.include_local_eval)
    else:
        res = provision_isolated_database(dsn, db_name=args.create_database, include_local_eval=args.include_local_eval)
    print(f"SUCCESS: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
