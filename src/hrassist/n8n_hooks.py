"""Clean-Slate Outbound & Inbound n8n Webhook Dispatcher (Hardened per REA Audit).

FastAPI stays 100% independent of n8n for the fast 4-Tier AI hot path.
When N8N_WEBHOOK_BASE_URL is configured (e.g. http://localhost:5678/webhook),
this dispatcher fires non-blocking background webhooks with shared secret authentication
(`X-N8N-Webhook-Secret`) for our 3 active Round 3 workflows:
  - NW1 (nw1-approval-escalation): In-chat approval requests + Admin approve/reject updates
  - NW2 (nw2-policy-sync-notify): Inline policy edit diffs + unified handbook uploads
  - NW3 (nw3-escalation-alerts): Unanswered HR escalations + guardrail alerts

If n8n is offline or unset (e.g. Vercel serverless), every call degrades gracefully to
`mode="local_only"` and logs the event locally without blocking the user request.
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any

import httpx

_WEBHOOK_LOG: list[dict[str, Any]] = []


def webhook_base_url() -> str:
    val = (os.environ.get("N8N_WEBHOOK_BASE_URL") or "").strip().rstrip("/")
    if not val and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from dotenv import load_dotenv
            from . import config
            load_dotenv(config.ROOT / ".env", override=False)
            val = (os.environ.get("N8N_WEBHOOK_BASE_URL") or "").strip().rstrip("/")
        except Exception:
            pass
    return val


def webhook_secret() -> str | None:
    """Shared secret for outbound n8n calls and inbound `/webhooks/n8n/*` callbacks.
    Read strictly from N8N_WEBHOOK_SECRET env var; returns None (disabled) when unset.
    """
    val = (os.environ.get("N8N_WEBHOOK_SECRET") or "").strip()
    return val or None


def verify_inbound_webhook_secret(provided_secret: str | None) -> bool:
    """Constant-time verification of `X-N8N-Webhook-Secret` header (always fail-closed)."""
    expected = webhook_secret()
    if not expected or not provided_secret:
        return False
    return hmac.compare_digest(provided_secret.strip(), expected)


def fire_n8n_webhook(workflow_slug: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an outbound webhook to n8n asynchronously so request hot-paths never block."""
    base = webhook_base_url()
    ts = datetime.now(timezone.utc).isoformat()
    envelope = {
        "workflow": workflow_slug,
        "event_type": event_type,
        "timestamp": ts,
        "payload": payload,
    }

    if not base:
        rec = {
            "workflow": workflow_slug,
            "event_type": event_type,
            "configured": False,
            "delivered": False,
            "mode": "local_only",
            "status_code": None,
            "latency_ms": 0.0,
            "ts": ts,
            "summary": payload.get("summary") or payload.get("ticket_id") or event_type,
        }
        _WEBHOOK_LOG.insert(0, rec)
        del _WEBHOOK_LOG[40:]
        return rec

    url = f"{base}/{workflow_slug}"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    sec = webhook_secret()
    if sec:
        headers["X-N8N-Webhook-Secret"] = sec

    rec: dict[str, Any] = {
        "workflow": workflow_slug,
        "event_type": event_type,
        "configured": True,
        "delivered": False,
        "mode": "async_dispatched",
        "endpoint": url,
        "status_code": None,
        "error": None,
        "latency_ms": 0.0,
        "ts": ts,
        "summary": payload.get("summary") or payload.get("ticket_id") or event_type,
    }
    _WEBHOOK_LOG.insert(0, rec)
    del _WEBHOOK_LOG[40:]

    def _deliver():
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.post(url, json=envelope, headers=headers)
                rec["status_code"] = r.status_code
                rec["delivered"] = 200 <= r.status_code < 300
                rec["mode"] = "live_webhook" if rec["delivered"] else "webhook_offline_fallback"
        except Exception as exc:
            rec["error"] = str(exc)[:140]
            rec["mode"] = "webhook_offline_fallback"
        finally:
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    threading.Thread(target=_deliver, daemon=True).start()
    return rec


def emit_approval_event(event_type: str, ticket: dict[str, Any]) -> dict[str, Any]:
    return fire_n8n_webhook("nw1-approval-escalation", event_type, ticket)


def emit_policy_change_event(event_type: str, diff_payload: dict[str, Any]) -> dict[str, Any]:
    return fire_n8n_webhook("nw2-policy-sync-notify", event_type, diff_payload)


def emit_escalation_or_alert(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    return fire_n8n_webhook("nw3-escalation-alerts", event_type, payload)


def get_webhook_log(limit: int = 20) -> list[dict[str, Any]]:
    return _WEBHOOK_LOG[:limit]
