"""Unit tests verifying the isolated database setup matches 100% of HeyHR tables
and strictly refuses to fuse with any existing database or schema.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import setup_isolated_db as iso  # noqa: E402


def _extract_tables(sql: str) -> set[str]:
    return {m.group(1).lower() for m in re.finditer(r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-z0-9_]+)", sql, re.I)}


def _extract_sequences(sql: str) -> set[str]:
    return {m.group(1).lower() for m in re.finditer(r"CREATE\s+SEQUENCE\s+IF\s+NOT\s+EXISTS\s+([a-z0-9_]+)", sql, re.I)}


def test_isolated_sql_matches_every_runtime_table_and_sequence():
    cloud_sql = iso.CLOUD_SCHEMA_FILE.read_text(encoding="utf-8")
    local_sql = iso.LOCAL_EVAL_SCHEMA_FILE.read_text(encoding="utf-8")

    # Verify every table/sequence defined in source modules is covered
    src_cloud_tables: set[str] = set()
    src_cloud_seqs: set[str] = set()
    for rel in ("auth.py", "cloud_rag.py", "compliance.py", "workspace_store.py", "neon_persistence.py"):
        txt = (ROOT / "src" / "hrassist" / rel).read_text(encoding="utf-8")
        src_cloud_tables |= _extract_tables(txt)
        src_cloud_seqs |= _extract_sequences(txt)

    # Ignore SQLite-only helper sequence tables (heyhr_seq_apr / heyhr_seq_esc)
    src_cloud_tables -= {"heyhr_seq_apr", "heyhr_seq_esc"}

    assert _extract_tables(cloud_sql) == src_cloud_tables == set(iso.EXPECTED_CLOUD_TABLES)
    assert _extract_sequences(cloud_sql) == src_cloud_seqs == set(iso.EXPECTED_CLOUD_SEQUENCES)

    store_txt = (ROOT / "src" / "hrassist" / "store.py").read_text(encoding="utf-8")
    assert _extract_tables(local_sql) == _extract_tables(store_txt) == set(iso.EXPECTED_LOCAL_EVAL_TABLES)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in cloud_sql


def test_isolated_compose_never_collides_with_default_compose():
    default_cfg = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    iso_cfg = yaml.safe_load((ROOT / "docker-compose.isolated.yml").read_text(encoding="utf-8"))

    # Dedicated project name & completely separate volumes (never fuses with default volumes)
    assert iso_cfg.get("name") == "heyhr"
    assert set(default_cfg["volumes"].keys()).isdisjoint(set(iso_cfg["volumes"].keys()))
    # Matches the full 5-container stack (postgres, redis, n8n, grafana, langfuse)
    assert set(iso_cfg["services"].keys()) == {"postgres", "redis", "n8n", "grafana", "langfuse"}
    pg_vols = str(iso_cfg["services"]["postgres"]["volumes"])
    assert "./infra/isolated-db:/docker-entrypoint-initdb.d:ro" in pg_vols
    assert (ROOT / "infra" / "isolated-db" / "00_create_dbs.sql").exists()


def test_setup_script_rejects_reserved_names_and_existing_databases():
    for bad in ("public", "postgres", "neondb", "template1", "BAD-NAME"):
        with pytest.raises(ValueError):
            iso.validate_identifier(bad)

    class _FakeCursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _ExistingDbConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            if "FROM pg_database" in sql:
                return _FakeCursor([(1,)])  # Simulate existing database
            return _FakeCursor([])

    with pytest.raises(RuntimeError, match="Refusing to fuse"):
        iso.provision_isolated_database(
            "postgresql://u:p@localhost:5432/postgres",
            db_name="heyhr_isolated",
            connect_fn=lambda _d: _ExistingDbConn(),
        )


def test_setup_script_creates_fresh_isolated_database_end_to_end():
    executed: list[tuple[str, str]] = []

    class _FakeCursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FreshConn:
        def __init__(self, dsn: str):
            self.dsn = dsn

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            executed.append((self.dsn, sql.strip().splitlines()[0]))
            if "FROM pg_database" in sql:
                return _FakeCursor([])
            if "information_schema.tables" in sql:
                return _FakeCursor([(t,) for t in iso.EXPECTED_CLOUD_TABLES])
            if "information_schema.sequences" in sql:
                return _FakeCursor([(s,) for s in iso.EXPECTED_CLOUD_SEQUENCES])
            return _FakeCursor([])

    res = iso.provision_isolated_database(
        "postgresql://u:secret@ep-demo.neon.tech/neondb?sslmode=require",
        db_name="heyhr_isolated",
        connect_fn=lambda d: _FreshConn(d),
    )
    assert res["database"] == "heyhr_isolated"
    assert res["tables_created"] == len(iso.EXPECTED_CLOUD_TABLES)
    assert res["sequences_created"] == len(iso.EXPECTED_CLOUD_SEQUENCES)
    assert "secret" not in res["target_dsn_redacted"]
    assert any('CREATE DATABASE "heyhr_isolated"' in sql for _, sql in executed)
    assert any("/heyhr_isolated?" in dsn for dsn, _ in executed)
