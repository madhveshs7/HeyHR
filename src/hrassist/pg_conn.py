"""Shared Neon / PostgreSQL Connection Helper with Standard OS DNS + Google DoH Fallback.

On Vercel Serverless and standard networks, connects directly via OS DNS (`psycopg.connect(dsn)`).
On restricted/local networks where the default DNS resolver refuses `*.neon.tech`, resolves the
IPv4/IPv6 address via Google Public DNS-over-HTTPS (`https://dns.google/resolve`), caches it in
memory, and connects with `hostaddr=<ip>` while preserving full TLS verification (`sslmode=require`)
and SNI hostname (`host=<neon_host>`). Never prints or logs credentials or DSNs.
"""
from __future__ import annotations

import os
import re
import threading
import time
import urllib.parse
from typing import Any

import httpx

_DOH_LOCK = threading.RLock()
_DOH_CACHE: dict[str, tuple[str, float]] = {}
_DOH_TTL_SECONDS = 600.0


def resolve_pg_dsn(*, allow_in_pytest: bool = False) -> tuple[str | None, str]:
    """Resolve Postgres DSN prioritizing Neon cleanly.

    During pytest runs, returns `(None, 'sqlite_fallback')` unless `HEYHR_ALLOW_LIVE_PG_IN_TEST=1`
    or `allow_in_pytest=True` so offline unit tests never mutate the live Neon database.
    """
    if (
        not allow_in_pytest
        and os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("HEYHR_ALLOW_LIVE_PG_IN_TEST", "").strip() != "1"
    ):
        return None, "sqlite_fallback"
    for env_key in ("NEON_DATABASE_URL", "POSTGRES_URL", "POSTGRES_PRISMA_URL", "DATABASE_URL"):
        val = (os.environ.get(env_key) or "").strip()
        if val and val.startswith(("postgres://", "postgresql://")):
            is_neon = "neon.tech" in val.lower() or env_key == "NEON_DATABASE_URL"
            return val, ("neon_postgres" if is_neon else "postgres")
    return None, "sqlite_fallback"


def _normalize_dsn(dsn: str) -> str:
    conn_dsn = (dsn or "").strip()
    if "neon.tech" in conn_dsn.lower() and "sslmode=" not in conn_dsn.lower():
        sep = "&" if "?" in conn_dsn else "?"
        conn_dsn = f"{conn_dsn}{sep}sslmode=require"
    return conn_dsn


def _is_dns_error(exc: BaseException) -> bool:
    low = str(exc or "").lower()
    return any(
        needle in low
        for needle in (
            "getaddrinfo",
            "failed to resolve host",
            "could not translate host name",
            "name or service not known",
            "temporary failure in name resolution",
            "no such host",
        )
    )


def _resolve_host_via_doh(hostname: str) -> str | None:
    if not hostname:
        return None
    now = time.monotonic()
    with _DOH_LOCK:
        cached = _DOH_CACHE.get(hostname)
        if cached and (now - cached[1]) < _DOH_TTL_SECONDS:
            return cached[0]
    for qtype in ("A", "AAAA"):
        try:
            r = httpx.get(
                "https://dns.google/resolve",
                params={"name": hostname, "type": qtype},
                timeout=6.0,
            )
            if r.status_code == 200:
                for ans in (r.json().get("Answer") or []):
                    if ans.get("type") in (1, 28) and ans.get("data"):
                        ip = str(ans["data"]).strip()
                        with _DOH_LOCK:
                            _DOH_CACHE[hostname] = (ip, now)
                        return ip
        except Exception:
            continue
    return None


def connect_pg(
    dsn: str,
    *,
    dict_rows: bool = True,
    autocommit: bool = True,
    connect_timeout: int = 12,
) -> Any:
    """Open a psycopg connection with automatic `channel_binding` compatibility and DoH DNS fallback."""
    import psycopg
    from psycopg.rows import dict_row

    conn_dsn = _normalize_dsn(dsn)
    kwargs: dict[str, Any] = {
        "autocommit": autocommit,
        "connect_timeout": connect_timeout,
    }
    if dict_rows:
        kwargs["row_factory"] = dict_row

    def _try_connect(target_dsn: str, extra: dict[str, Any] | None = None):
        kw = dict(kwargs)
        if extra:
            kw.update(extra)
        try:
            return psycopg.connect(target_dsn, **kw)
        except Exception as exc:
            if "channel_binding=" in target_dsn and not _is_dns_error(exc):
                cleaned = re.sub(r"([?&])channel_binding=[^&]*&?", r"\1", target_dsn).rstrip("?&")
                return psycopg.connect(cleaned, **kw)
            raise

    host = (urllib.parse.urlparse(conn_dsn).hostname or "").strip()
    # If we already know OS DNS failed for this host recently, use cached hostaddr directly (0ms overhead!)
    cached_ip: str | None = None
    if host:
        with _DOH_LOCK:
            entry = _DOH_CACHE.get(host)
            if entry and (time.monotonic() - entry[1]) < _DOH_TTL_SECONDS:
                cached_ip = entry[0]
    if cached_ip:
        try:
            return _try_connect(conn_dsn, {"hostaddr": cached_ip})
        except Exception:
            with _DOH_LOCK:
                _DOH_CACHE.pop(host, None)

    try:
        return _try_connect(conn_dsn)
    except Exception as exc:
        if host and _is_dns_error(exc):
            ip = _resolve_host_via_doh(host)
            if ip:
                return _try_connect(conn_dsn, {"hostaddr": ip})
        raise
