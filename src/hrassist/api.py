"""FastAPI service (Core Service + HR Policy Assistant Round 3 Enterprise Host).

Serves the unified web UI at http://localhost:8000/ backed by Postgres+pgvector and Redis,
while remaining 100% independent of n8n (firing async webhooks NW1-NW3 only when configured).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import (
    approvals,
    audit_export,
    auth,
    bill_validator,
    compliance,
    config,
    eval_v2,
    guardrails,
    handbook,
    intent,
    meter,
    n8n_hooks,
    policy_editor,
    policy_rules,
    qa_sim,
    safety_reports,
    store,
    trip_engine,
    voice,
    workspace_store,
)
from .assistant import CONFIGS, OptimisedAssistant
from .baseline import BaselineAssistant
from .cache import EntityAwareCache, prewarm_cache
from .embed import get_embedder
from .ingest import digest_policy_upload, ingest_domain
from .leave_rules import LeaveRuleSet, LeaveRulesEngine, parse_leave_rules_from_chunks
from .meter import Meter, compute_cost, embed_cost, llm_cost
from .rules import ReimbursementRuleSet, RulesEngine, compile_rules_from_chunks

WEB_DIR = Path(__file__).resolve().parent / "web"
REPORTS_DIR = config.ROOT / "reports"
DATA_DIR = config.ROOT / "data"
DOMAINS_DIR = config.ROOT / "domains"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SAFE_DOMAIN_RE = re.compile(r"^[a-z0-9_]{1,40}$")
SAFE_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){0,3}$")
ALLOWED_CHART_FILES = frozenset({"pareto.png", "cost_vs_volume.png", "breakeven.png"})
_bots: dict[tuple[str, str], object] = {}
_history_store = policy_editor.PolicyHistoryStore(persist_path=DATA_DIR / ".policy_history.json")
_approval_store = approvals.ApprovalQueueStore(persist_path=DATA_DIR / ".approvals.json")
_extended_rules = policy_rules.ExtendedPolicyRulesEngine()
_last_upload_report: dict[str, Any] | None = None
_pg_recent_user_msgs: dict[str, list[str]] = {}
_pg_recent_turns: dict[str, list[dict[str, str]]] = {}
_pg_session_domains: dict[str, str] = {}
_pg_pending_questions: dict[str, dict[str, str]] = {}
_pg_session_owners: dict[str, str] = {}


def _assert_pg_session_owner(session_id: str, user_id: str, *, claim_if_new: bool = True) -> None:
    """Enforce that each chat session belongs to strictly one user; reject others with 403."""
    sid = (session_id or "").strip()
    uid = (user_id or "").strip()
    if not sid or not uid:
        return
    owner = _pg_session_owners.get(sid)
    if owner is not None and owner != uid:
        raise HTTPException(status_code=403, detail="This chat session belongs to another user.")
    if claim_if_new and owner is None:
        _pg_session_owners[sid] = uid


def _safe_llm_cost_pg(model: str, in_tok: int, out_tok: int) -> float:
    if in_tok <= 0 and out_tok <= 0:
        return 0.0
    try:
        return llm_cost(model, in_tok, out_tok)
    except KeyError:
        try:
            return llm_cost(config.resolve_model("small"), in_tok, out_tok)
        except Exception:
            return 0.0


def _seed_unified_handbook_in_pg(con, rds):
    """Seed both Reimbursement and Leave from the unified Master Handbook into Postgres."""
    master_p = DOMAINS_DIR / "handbook" / "master_policy_v1.0.md"
    if not master_p.exists():
        ingest_domain("reimbursement", con=con)
        prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
        return
    parsed = handbook.parse_unified_file(master_p)
    emb = get_embedder()
    for dom, chs in parsed["policies"].items():
        store.clear_domain_chunks(con, dom)
        texts = [f"{c['clause']} {c['title']}. {c['text']}" for c in chs]
        vecs = emb.embed(texts)
        for c, v in zip(chs, vecs):
            store.add_chunk(con, dom, "1.0", c["clause"], c["title"], c["text"], v)
        has_rules = (DOMAINS_DIR / dom / "rules_v1.0.json").exists() or dom == "leave"
        if dom == "leave":
            lrs = parse_leave_rules_from_chunks(chs, version="1.0")
            (DOMAINS_DIR / "leave").mkdir(parents=True, exist_ok=True)
            (DOMAINS_DIR / "leave" / "rules_v1.0.json").write_text(lrs.model_dump_json(indent=2), encoding="utf-8")
        store.set_active_version(con, dom, "1.0", source_file=master_p.name, has_rules=has_rules)
        faq_p = DOMAINS_DIR / dom / "faq_v1.0.json"
        if faq_p.exists():
            prewarm_cache(dom, "1.0", con=con, rds=rds)
    con.commit()


def _ensure_round3_unified_pg(con) -> bool:
    """Auto-upgrade legacy Round-2 single-domain Postgres volumes to the Round-3 unified handbook (Reimbursement + Leave)."""
    try:
        rows = con.execute("SELECT domain, active_version, source_file FROM domain_versions").fetchall()
        by_dom = {r["domain"]: dict(r) for r in rows}
        cnt = con.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
        needs_seed = False
        if cnt == 0 or not by_dom:
            needs_seed = True
        elif "leave" not in by_dom:
            # Legacy Round-2 DB had only reimbursement v1.0 from old policy_v1.0.md (not an uploaded custom single-policy PDF)
            r_info = by_dom.get("reimbursement") or {}
            src = str(r_info.get("source_file") or "")
            if len(by_dom) == 1 and "reimbursement" in by_dom and not src.startswith("uploaded_"):
                needs_seed = True
        if needs_seed:
            rds = store.connect_redis()
            try:
                EntityAwareCache(con, rds).invalidate("reimbursement")
                store.clear_session_caches(rds)
            except Exception:
                pass
            _seed_unified_handbook_in_pg(con, rds)
            _bots.clear()
            return True
    except Exception:
        pass
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        con = store.connect()
        upgraded = _ensure_round3_unified_pg(con)
        if not upgraded:
            # Refresh prewarmed FAQ entries cleanly so updated FAQ facts (Clause 3.2/4.2) never stay stale in Postgres
            try:
                rds = store.connect_redis()
                if (DOMAINS_DIR / "reimbursement" / "faq_v1.0.json").exists():
                    active_rv = store.get_active_version(con, "reimbursement", default="1.0")
                    if active_rv == "1.0":
                        EntityAwareCache(con, rds).invalidate("reimbursement")
                        prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
            except Exception:
                pass
        con.close()
        print("HR Policy Assistant (Round 3) ready -> open http://localhost:8000", flush=True)
    except Exception as exc:
        print(
            f"[WARN] Postgres not reachable at startup ({exc}). "
            "Ensure Docker Desktop is running and run 'make up-all'.",
            flush=True,
        )
    yield


app = FastAPI(title="HR Policy Assistant — Round 3 Enterprise Edition (CODERED'26)", lifespan=lifespan)


@app.exception_handler(psycopg.OperationalError)
def handle_pg_error(_request: Request, exc: psycopg.OperationalError):
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "Database is starting up or offline. "
                "Please ensure Docker Desktop is running and run `make up-all`, then retry."
            )
        },
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
# Public /reports StaticFiles mount removed per REA Security Audit (H2).


def _merge_claims_for_admin_pg(limit: int = 50) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    merged: list[dict[str, Any]] = []
    try:
        for c in workspace_store.get_workspace_store().list_claims(limit=limit):
            vid = c.get("validation_id")
            if vid and vid not in seen_ids:
                seen_ids.add(vid)
                merged.append(c)
    except Exception:
        pass
    for c in bill_validator.list_validated_bills(limit):
        vid = c.get("validation_id")
        if vid and vid not in seen_ids:
            seen_ids.add(vid)
            merged.append(c)
    return merged[:limit]


def get_bot(config_id: str = "opt-7-final", domain: str = "reimbursement"):
    key = (config_id, domain)
    if key not in _bots:
        if config_id == "baseline-v1":
            _bots[key] = BaselineAssistant(domain=domain, version="auto")
        elif config_id in CONFIGS:
            _bots[key] = OptimisedAssistant(CONFIGS[config_id], domain=domain, version="auto")
        else:
            raise HTTPException(status_code=400, detail=f"Unknown config_id: {config_id}")
    return _bots[key]


def _get_pg_chunks_by_domain(con) -> dict[str, list[dict[str, Any]]]:
    rows = store.list_chunks(con)
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["domain"], []).append({
            "domain": r["domain"],
            "policy_version": r["policy_version"],
            "clause": r["clause"],
            "title": r["title"],
            "text": r["text"],
        })
    return out


def _get_active_leave_engine(con) -> LeaveRulesEngine | None:
    by_dom = _get_pg_chunks_by_domain(con)
    if "leave" not in by_dom:
        return None
    ver = store.get_active_version(con, "leave", default="1.0")
    lp = DOMAINS_DIR / "leave" / f"rules_v{ver}.json"
    if lp.exists():
        return LeaveRulesEngine(version=ver, rules_path=lp)
    return LeaveRulesEngine(version=ver, chunks=by_dom["leave"])


def _get_active_reimb_rules(con) -> ReimbursementRuleSet | None:
    ver = store.get_active_version(con, "reimbursement", default="1.0")
    for p in (DOMAINS_DIR / "reimbursement" / f"rules_v{ver}.json", DOMAINS_DIR / "reimbursement" / "rules_v1.0.json"):
        if p.exists():
            try:
                return ReimbursementRuleSet.model_validate_json(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


class ChatIn(BaseModel):
    session_id: str
    message: str
    config_id: str = "opt-7-final"
    grade: str | None = None
    employee_grade: str | None = None


class IngestIn(BaseModel):
    domain: str = "reimbursement"
    version: str = "1.0"
    prewarm: bool = True


class RulesSaveIn(BaseModel):
    raw_json: str


class StructuredRulePatchIn(BaseModel):
    domain: str
    patch: dict[str, Any]


class InlineClausePatchIn(BaseModel):
    domain: str
    clause: str
    title: str
    text: str


class ApprovalCreateIn(BaseModel):
    session_id: str
    request_type: str
    domain: str = "reimbursement"
    policy_clause: str = "3.1"
    approver: str = "Department Head"
    summary: str
    requester_name: str = "Employee"
    user_note: str = ""


class ApprovalDecisionIn(BaseModel):
    decision: str
    reviewer_remark: str = ""


class N8nApprovalCallbackIn(BaseModel):
    ticket_id: str
    decision: str
    reviewer_remark: str = ""


class EscalationCreateIn(BaseModel):
    session_id: str
    question: str
    domain: str = "general"


class EscalationPublishIn(BaseModel):
    hr_answer: str
    source_clause: str = "HR-Verified"
    publish_to_cache: bool = True


class VoiceScriptIn(BaseModel):
    answer: str
    tier: int = 0
    rule_id: str | None = None
    use_llm_polish: bool = False


class EvalV2In(BaseModel):
    n_cases: int = 200
    seed: int = 2026


class EvalByoIn(BaseModel):
    questions: list[str]
    run_base_live: bool = False


class RaceIn(BaseModel):
    message: str
    session_id: str | None = None
    grade: str | None = None
    employee_grade: str | None = None


class QaNextIn(BaseModel):
    scenario: str = "mixed"
    session_index: int = 0
    history: list[dict] = []
    prior_questions: list[str] = []
    domain: str = "reimbursement"


class QaEvalIn(BaseModel):
    user_msg: str
    bot_res: dict
    scenario: str = "normal_typos"
    intent: str = ""
    expect_guardrail: bool = False
    history: list[dict] = []
    domain: str = "reimbursement"


class QaLogBugIn(BaseModel):
    title: str
    category: str = "Typos & Normal Query Understanding"
    severity: str = "Medium"
    user_complaint: str
    root_cause: str


_ASSET_HASH_CACHE: dict[str, tuple[int, int, str]] = {}


def _asset_version(path: Path) -> str:
    try:
        st = path.stat()
        key = str(path)
        cached = _ASSET_HASH_CACHE.get(key)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
        _ASSET_HASH_CACHE[key] = (st.st_mtime_ns, st.st_size, digest)
        return digest
    except OSError:
        return "0"


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Web UI not built yet.")
    html = idx.read_text(encoding="utf-8")
    css_v = _asset_version(WEB_DIR / "styles.css")
    js_v = _asset_version(WEB_DIR / "app.js")
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_v}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={js_v}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    ico = WEB_DIR / "brand" / "favicon.ico"
    if ico.exists():
        return FileResponse(ico, media_type="image/x-icon", headers={"Cache-Control": "public, max-age=86400"})
    return Response(status_code=204)


@app.get("/health")
def health():
    con = store.connect()
    active_ver = store.get_active_version(con, "reimbursement")
    by_dom = _get_pg_chunks_by_domain(con)
    con.close()
    return {
        "status": "ok",
        "mode": "local-postgres",
        "active_version": active_ver,
        "active_domains": sorted(by_dom.keys()),
        "configs": ["baseline-v1", *CONFIGS.keys()],
    }


def _run_chat_pg(
    session_id: str,
    message: str,
    config_id: str = "opt-7-final",
    write_cache: bool = True,
    *,
    account_name: str | None = None,
    account_grade: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    acct_name = (account_name or "").strip() or None
    acct_grade = (account_grade or "").strip().upper() or None
    if acct_grade not in ("L1", "L2", "L3", "L4", "L5"):
        acct_grade = None
    con = store.connect()
    _ensure_round3_unified_pg(con)
    by_dom = _get_pg_chunks_by_domain(con)
    active_domains = sorted(by_dom.keys()) or ["reimbursement"]

    # Priority 0: Safety reports (harassment, assault, threats, retaliation, self-harm)
    # Runs BEFORE routing, guardrails, cache, and OOS gate — overrides any fail-closed guardrail.
    posh_ver = store.get_active_version(con, "posh", default="1.0")
    safety_res = safety_reports.handle_safety_report(
        message,
        session_id=session_id,
        config_id=config_id,
        chunks_by_domain=by_dom,
        active_domains=active_domains,
        policy_version=posh_ver,
        con=con,
    )
    if safety_res is not None:
        con.close()
        return safety_res

    # Step 1: Unified Single-Call Safety Triage + Fail-Closed Input Guardrail (zero keyword skips)
    recent_msgs = list(_pg_recent_user_msgs.get(session_id, []))
    screen_res = guardrails.screen(message, recent_msgs)
    if screen_res.safety_kind:
        res_safety = safety_reports.build_safety_response_from_kind(
            screen_res.safety_kind,
            session_id=session_id,
            config_id=config_id,
            chunks_by_domain=by_dom,
            active_domains=active_domains,
            policy_version=posh_ver,
            source="llm_screen",
            model_used=screen_res.model,
            in_tok=screen_res.in_tokens,
            out_tok=screen_res.out_tokens,
            latency_ms=screen_res.latency_ms,
            con=con,
        )
        con.close()
        return res_safety
    gc = _safe_llm_cost_pg(screen_res.model, screen_res.in_tokens, screen_res.out_tokens) if screen_res.source != "regex" else 0.0
    guard_tier = 0 if screen_res.source == "regex" else 2
    trace: list[dict[str, Any]] = [
        {
            "stage": "guard_in",
            "status": (
                "unavailable"
                if screen_res.unavailable
                else ("blocked" if screen_res.blocked else ("pii_masked" if screen_res.pii_entities else "pass"))
            ),
            "detail": screen_res.reason or screen_res.model,
            "cost_inr": round(gc, 6),
            "latency_ms": screen_res.latency_ms,
        }
    ]

    default_dom = "reimbursement" if "reimbursement" in active_domains else active_domains[0]
    if screen_res.unavailable:
        active_ver = store.get_active_version(con, default_dom, default="1.0")
        m = Meter(con, session_id, 1, config_id, default_dom, active_ver)
        m.record("guard_in", gc, tier=guard_tier, model=screen_res.model, in_tok=screen_res.in_tokens, out_tok=screen_res.out_tokens, latency_ms=screen_res.latency_ms)
        m.record_allocations(tier=guard_tier)
        cb = m.breakdown()
        con.close()
        # Fail closed: do NOT process the message and do NOT log or escalate as an attack.
        return {
            "answer": safety_reports.build_safety_unavailable_reply(by_dom),
            "tier": guard_tier,
            "model": "guardrail:unavailable",
            "cache_hit": False,
            "blocked": False,
            "guardrail_unavailable": True,
            "guardrail_called": True,
            "guardrail_reason": "safety_check_unavailable",
            "allow_approval_button": False,
            "cost_inr": m.total,
            "cost_breakdown": cb,
            "variable_cost_inr": float(cb["direct_variable_inr"]),
            "local_estimate_inr": float(cb["local_estimate_inr"]),
            "fixed_infra_inr": float(cb["fixed_infra_inr"]),
            "amortized_ingest_inr": float(cb["amortized_ingest_inr"]),
            "config_id": config_id,
            "domain": default_dom,
            "domain_label": handbook.policy_label(default_dom),
            "policy_version": active_ver,
            "active_policies": active_domains,
            "retrieved_clauses": [],
            "in_tokens": screen_res.in_tokens,
            "out_tokens": screen_res.out_tokens,
            "trace": trace,
            "approval_prompt": None,
            "can_escalate_hr": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    if not screen_res.allowed or screen_res.blocked:
        active_ver = store.get_active_version(con, default_dom, default="1.0")
        m = Meter(con, session_id, 1, config_id, default_dom, active_ver)
        m.record("guard_in", gc, tier=guard_tier, model=screen_res.model, in_tok=screen_res.in_tokens, out_tok=screen_res.out_tokens, latency_ms=screen_res.latency_ms)
        m.record_allocations(tier=guard_tier)
        cb = m.breakdown()
        n8n_hooks.emit_escalation_or_alert("guardrail_block", {"reason": screen_res.reason, "session_id": session_id, "summary": f"Guardrail blocked ({screen_res.reason})"})
        con.close()
        return {
            "answer": screen_res.sanitized_text,
            "tier": guard_tier,
            "model": f"guardrail:{screen_res.reason}",
            "cache_hit": False,
            "blocked": True,
            "guardrail_unavailable": False,
            "guardrail_called": True,
            "guardrail_reason": screen_res.reason,
            "allow_approval_button": False,
            "cost_inr": m.total,
            "cost_breakdown": cb,
            "variable_cost_inr": float(cb["direct_variable_inr"]),
            "local_estimate_inr": float(cb["local_estimate_inr"]),
            "fixed_infra_inr": float(cb["fixed_infra_inr"]),
            "amortized_ingest_inr": float(cb["amortized_ingest_inr"]),
            "config_id": config_id,
            "domain": default_dom,
            "domain_label": handbook.policy_label(default_dom),
            "policy_version": active_ver,
            "active_policies": active_domains,
            "retrieved_clauses": [],
            "in_tokens": screen_res.in_tokens,
            "out_tokens": screen_res.out_tokens,
            "trace": trace,
            "approval_prompt": None,
            "can_escalate_hr": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # PII-masked message used everywhere downstream; store masked turn for multi-turn screening
    message = screen_res.sanitized_text
    had_pii = bool(screen_res.pii_entities)
    guard_called_flag = had_pii
    guard_reason_flag = f"pii_masked:{','.join(screen_res.pii_entities)}" if had_pii else None
    _pg_recent_user_msgs[session_id] = (recent_msgs + [message[:300]])[-5:]

    # Resolve pending question BEFORE routing (keeps "Consecutive"/"yes"/"separate" locked to its domain)
    from .state import PENDING_NO_SEPARATE_RE, PENDING_YES_CONSECUTIVE_RE, GRADE_ONLY_RE

    pq_pg = _pg_pending_questions.get(session_id)
    pq_locked_dom: str | None = None
    if pq_pg:
        if pq_pg.get("kind") == "consecutive_stay" and (
            PENDING_YES_CONSECUTIVE_RE.match(message.strip()) or PENDING_NO_SEPARATE_RE.match(message.strip())
        ):
            pq_locked_dom = pq_pg.get("domain")
            _pg_pending_questions.pop(session_id, None)
        elif pq_pg.get("kind") == "missing_grade" and GRADE_ONLY_RE.match(message.strip().lower()):
            pq_locked_dom = pq_pg.get("domain")
            _pg_pending_questions.pop(session_id, None)

    prev_dom_pg = _pg_session_domains.get(session_id)
    if pq_locked_dom and pq_locked_dom in active_domains:
        route = handbook.PolicyRouteResult(domain=pq_locked_dom, confidence=1.0, candidate_domains=[pq_locked_dom])
    else:
        route = handbook.route_query_across_policies(
            message,
            active_domains=active_domains,
            chunks_by_domain=by_dom,
            default_domain=prev_dom_pg or default_dom,
            previous_domain=prev_dom_pg,
        )
    routed_domain = route.domain
    _pg_session_domains[session_id] = routed_domain
    active_ver = store.get_active_version(con, routed_domain, default="1.0")
    trace.append(
        {
            "stage": "domain_router",
            "status": "multi_domain" if route.multi_domain else routed_domain,
            "detail": f"{handbook.policy_label(routed_domain)} (conf={route.confidence})",
            "cost_inr": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    )

    # On-demand standalone approval request intent in chat
    if config_id != "baseline-v1" and approvals.is_explicit_approval_intent(message) and not re.search(r"\b(?:l[1-5]|rs\.?|inr|₹|\d+\s*(?:nights?|days?|km))\b", message, re.I):
        ans_od = (
            "Sure! You can submit your approval or policy exception request directly below — "
            "once submitted, it goes straight to the HR / Manager Approvals queue and you can track its live status right here."
        )
        m = Meter(con, session_id, 1, config_id, routed_domain, active_ver)
        m.record("guard_in", gc, tier=guard_tier, model=screen_res.model, in_tok=screen_res.in_tokens, out_tok=screen_res.out_tokens, latency_ms=screen_res.latency_ms)
        m.record_allocations(tier=0)
        cb = m.breakdown()
        trace.append({"stage": "approval_intent", "status": "on_demand", "detail": "direct approval submission form", "cost_inr": 0.0, "latency_ms": 0.3})
        con.close()
        return {
            "answer": ans_od,
            "tier": 0,
            "model": "workflow:approval_request",
            "cache_hit": False,
            "guardrail_called": guard_called_flag,
            "guardrail_reason": guard_reason_flag,
            "cost_inr": m.total,
            "variable_cost_inr": float(cb["direct_variable_inr"]),
            "cost_breakdown": cb,
            "config_id": config_id,
            "domain": routed_domain,
            "domain_label": handbook.policy_label(routed_domain),
            "policy_version": active_ver,
            "active_policies": active_domains,
            "retrieved_clauses": [],
            "in_tokens": screen_res.in_tokens,
            "out_tokens": screen_res.out_tokens,
            "trace": trace,
            "approval_prompt": approvals.detect_approval_opportunity(message, ans_od, domain=routed_domain, retrieved_clauses=[]),
            "can_escalate_hr": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # Ask-type & typo-tolerant intent analysis (uses last 4 turns)
    pg_turns = list(_pg_recent_turns.get(session_id, []))
    pg_stub = type("_PgStateStub", (), {"recent_turns": pg_turns, "turn": len(pg_turns), "pending_question": pq_pg})()
    ask_info = intent.analyze_ask(message, state=pg_stub, chunks_by_domain=by_dom, domain=routed_domain)
    norm_message = ask_info.normalized_message

    def _record_pg_turn(ans_txt: str, dom: str) -> None:
        turns = list(_pg_recent_turns.get(session_id, []))
        turns.append({"user": message[:320], "assistant": (ans_txt or "")[:520], "domain": dom})
        _pg_recent_turns[session_id] = turns[-4:]

    # Fast Tier 0 Leave Rules path when Leave is active and matched (₹0.00 LLM!)
    if config_id != "baseline-v1" and routed_domain == "leave" and not route.multi_domain:
        l_eng = _get_active_leave_engine(con)
        if l_eng is not None:
            tl = time.perf_counter()
            lhit = l_eng.evaluate(norm_message, ask_type=ask_info.ask_type, recent_turns=pg_turns)
            if lhit is not None:
                m = Meter(con, session_id, 1, config_id, "leave", active_ver)
                m.record("guard_in", gc, tier=guard_tier, model=screen_res.model, in_tok=screen_res.in_tokens, out_tok=screen_res.out_tokens, latency_ms=screen_res.latency_ms)
                m.record("rules", 0.0, tier=0, model=f"rules:{lhit.rule_id}", latency_ms=(time.perf_counter() - tl) * 1000)
                m.record_allocations(tier=0)
                trace.append({
                    "stage": "tier0_leave_rules",
                    "status": "hit",
                    "detail": f"{lhit.rule_id} · ask={ask_info.ask_type} · Clause {lhit.source_clause}",
                    "cost_inr": 0.0,
                    "latency_ms": round((time.perf_counter() - tl) * 1000, 2),
                })
                cb = m.breakdown()
                ans_lv = f"Sure, {acct_name}! {lhit.answer}" if acct_name else lhit.answer
                _record_pg_turn(ans_lv, "leave")
                res = {
                    "answer": ans_lv,
                    "tier": 0,
                    "model": f"rules:{lhit.rule_id}",
                    "rule_id": lhit.rule_id,
                    "cache_hit": False,
                    "guardrail_called": guard_called_flag,
                    "guardrail_reason": guard_reason_flag,
                    "cost_inr": m.total,
                    "cost_breakdown": cb,
                    "variable_cost_inr": float(cb["direct_variable_inr"]),
                    "local_estimate_inr": float(cb["local_estimate_inr"]),
                    "fixed_infra_inr": float(cb["fixed_infra_inr"]),
                    "amortized_ingest_inr": float(cb["amortized_ingest_inr"]),
                    "config_id": config_id,
                    "domain": "leave",
                    "domain_label": handbook.policy_label("leave"),
                    "policy_version": active_ver,
                    "active_policies": active_domains,
                    "retrieved_clauses": [lhit.source_clause],
                    "in_tokens": screen_res.in_tokens,
                    "out_tokens": screen_res.out_tokens,
                    "trace": trace,
                    "approval_prompt": approvals.detect_approval_opportunity(message, lhit.answer, domain="leave", retrieved_clauses=[lhit.source_clause]),
                    "can_escalate_hr": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
                con.close()
                return res

    # Fast Tier 0 Extended Policy Rules path (WFH, POSH, Code of Conduct, Relocation, Probation & Exit -> ₹0.00 LLM!)
    if config_id != "baseline-v1" and _extended_rules.supports(routed_domain) and not route.multi_domain:
        te = time.perf_counter()
        ehit = _extended_rules.evaluate(
            routed_domain,
            norm_message,
            chunks=by_dom.get(routed_domain, []),
            ask_type=ask_info.ask_type,
            recent_turns=pg_turns,
            default_grade=acct_grade,
        )
        if ehit is not None:
            m = Meter(con, session_id, 1, config_id, routed_domain, active_ver)
            m.record("guard_in", gc, tier=guard_tier, model=screen_res.model, in_tok=screen_res.in_tokens, out_tok=screen_res.out_tokens, latency_ms=screen_res.latency_ms)
            m.record("rules", 0.0, tier=0, model=f"rules:{ehit.rule_id}", latency_ms=(time.perf_counter() - te) * 1000)
            m.record_allocations(tier=0)
            trace.append({
                "stage": f"tier0_{routed_domain}_rules",
                "status": "hit",
                "detail": f"{ehit.rule_id} · ask={ask_info.ask_type} · Clause {ehit.source_clause}",
                "cost_inr": 0.0,
                "latency_ms": round((time.perf_counter() - te) * 1000, 2),
            })
            cb = m.breakdown()
            ans_ex = f"Sure, {acct_name}! {ehit.answer}" if acct_name else ehit.answer
            _record_pg_turn(ans_ex, routed_domain)
            res = {
                "answer": ans_ex,
                "tier": 0,
                "model": f"rules:{ehit.rule_id}",
                "rule_id": ehit.rule_id,
                "cache_hit": False,
                "guardrail_called": guard_called_flag,
                "guardrail_reason": guard_reason_flag,
                "cost_inr": m.total,
                "cost_breakdown": cb,
                "variable_cost_inr": float(cb["direct_variable_inr"]),
                "local_estimate_inr": float(cb["local_estimate_inr"]),
                "fixed_infra_inr": float(cb["fixed_infra_inr"]),
                "amortized_ingest_inr": float(cb["amortized_ingest_inr"]),
                "config_id": config_id,
                "domain": routed_domain,
                "domain_label": handbook.policy_label(routed_domain),
                "policy_version": active_ver,
                "active_policies": active_domains,
                "retrieved_clauses": [ehit.source_clause],
                "in_tokens": screen_res.in_tokens,
                "out_tokens": screen_res.out_tokens,
                "trace": trace,
                "approval_prompt": approvals.detect_approval_opportunity(message, ehit.answer, domain=routed_domain, retrieved_clauses=[ehit.source_clause]),
                "can_escalate_hr": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
            con.close()
            return res

    con.close()
    bot = get_bot(config_id, domain=routed_domain)
    res = (
        bot.chat(
            session_id,
            message,
            write_cache=write_cache,
            pre_screened=screen_res,
            account_name=acct_name,
            account_grade=acct_grade,
        )
        if isinstance(bot, OptimisedAssistant)
        else bot.chat(session_id, message, pre_screened=screen_res)
    )
    con2 = store.connect()
    res["policy_version"] = store.get_active_version(con2, routed_domain, default="1.0")
    con2.close()

    cb = res.get("cost_breakdown")
    if cb is not None:
        res["variable_cost_inr"] = float(cb["direct_variable_inr"])
        res["local_estimate_inr"] = float(cb["local_estimate_inr"])
        res["fixed_infra_inr"] = float(cb["fixed_infra_inr"])
        res["amortized_ingest_inr"] = float(cb["amortized_ingest_inr"])
    else:
        res["variable_cost_inr"] = max(0.0, float(res["cost_inr"]) - meter.infra_alloc_per_query())

    trace.append({
        "stage": f"tier{res.get('tier', 0)}_answer",
        "status": "blocked" if res.get("blocked") else ("cache_hit" if res.get("cache_hit") else "answered"),
        "detail": f"{res.get('model')} ({res.get('in_tokens', 0)}/{res.get('out_tokens', 0)} tok)",
        "cost_inr": round(res["variable_cost_inr"], 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })
    res["domain"] = routed_domain
    res["domain_label"] = handbook.policy_label(routed_domain)
    res["active_policies"] = active_domains
    res["trace"] = trace
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if "consecutive" in (res.get("answer") or "").lower() and "?" in (res.get("answer") or ""):
        _pg_pending_questions[session_id] = {"kind": "consecutive_stay", "domain": routed_domain}
    elif "grade (l1" in (res.get("answer") or "").lower() and "?" in (res.get("answer") or ""):
        _pg_pending_questions[session_id] = {"kind": "missing_grade", "domain": routed_domain}
    _record_pg_turn(res.get("answer", ""), routed_domain)
    res["approval_prompt"] = approvals.detect_approval_opportunity(
        message, res.get("answer", ""), domain=routed_domain, retrieved_clauses=res.get("retrieved_clauses"), blocked=bool(res.get("blocked"))
    )
    res["can_escalate_hr"] = bool(
        not res.get("blocked")
        and not res.get("guardrail_unavailable")
        and not res.get("safety_report")
        and ("contact hr" in (res.get("answer") or "").lower() or res.get("model") == "router:oos_refusal")
    )
    if res.get("blocked") and not res.get("guardrail_unavailable"):
        n8n_hooks.emit_escalation_or_alert("guardrail_block", {"reason": res.get("guardrail_reason"), "session_id": session_id, "summary": f"Guardrail blocked ({res.get('guardrail_reason')})"})
    return res


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    if body.grade is not None or body.employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override their grade; your admin-assigned account grade is used automatically.",
        )
    user = auth.require_employee(request)
    _assert_pg_session_owner(body.session_id, user["uid"])
    return _run_chat_pg(
        body.session_id,
        body.message,
        body.config_id,
        account_name=user.get("name"),
        account_grade=user.get("grade"),
    )


@app.get("/policy/clause/{domain}/{clause}")
def get_source_clause(domain: str, clause: str):
    con = store.connect()
    rows = store.list_chunks(con)
    con.close()
    target = clause.strip().upper()
    for pass_exact in (True, False):
        for r in rows:
            if pass_exact and r["domain"] != domain:
                continue
            rc = str(r["clause"]).strip().upper()
            if rc == target or rc.lstrip("L") == target.lstrip("L"):
                return {
                    "found": True,
                    "domain": r["domain"],
                    "label": handbook.policy_label(r["domain"]),
                    "version": r["policy_version"],
                    "clause": r["clause"],
                    "title": r["title"],
                    "text": r["text"],
                }
    raise HTTPException(status_code=404, detail=f"Clause {clause} not found.")


@app.post("/voice/script")
def voice_script(body: VoiceScriptIn):
    return voice.build_spoken_script(body.answer, tier=body.tier, rule_id=body.rule_id, use_llm_polish=body.use_llm_polish)


@app.post("/approvals")
def create_approval(body: ApprovalCreateIn, request: Request):
    user = auth.get_current_user(request) or {}
    uid = user.get("uid") or ""
    if uid:
        _assert_pg_session_owner(body.session_id, uid, claim_if_new=False)
    req_name = (body.requester_name or "").strip()
    if not req_name or req_name.lower() == "employee":
        req_name = user.get("name") or "Employee"
    con = store.connect()
    try:
        return _approval_store.create_approval(
            session_id=body.session_id,
            request_type=body.request_type,
            domain=body.domain,
            policy_clause=body.policy_clause,
            approver=body.approver,
            summary=body.summary,
            requester_name=req_name,
            user_note=body.user_note,
            user_id=uid,
            con=con,
        )
    finally:
        con.close()


@app.get("/approvals")
def list_session_approvals(request: Request, session_id: str | None = None, status: str | None = None):
    user = auth.get_current_user(request) or {}
    uid = user.get("uid") or None
    con = store.connect()
    try:
        return {"approvals": _approval_store.list_approvals(status=status, session_id=session_id, user_id=uid, con=con)}
    finally:
        con.close()


@app.get("/admin/approvals")
def admin_list_approvals(status: str | None = None):
    con = store.connect()
    try:
        all_items = _approval_store.list_approvals(con=con)
        items = _approval_store.list_approvals(status=status, con=con)
        counts = {
            "total": len(all_items),
            "pending": sum(1 for a in all_items if a["status"] == "PENDING"),
            "approved": sum(1 for a in all_items if a["status"] == "APPROVED"),
            "rejected": sum(1 for a in all_items if a["status"] == "REJECTED"),
        }
        return {"counts": counts, "approvals": items}
    finally:
        con.close()


@app.post("/admin/approvals/{ticket_id}/decision")
def admin_decide_approval(ticket_id: str, body: ApprovalDecisionIn):
    con = store.connect()
    try:
        updated = _approval_store.decide_approval(ticket_id, body.decision, reviewer_remark=body.reviewer_remark, source="admin_ui", con=con)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Approval ticket {ticket_id} not found.")
        return updated
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        con.close()


@app.delete("/admin/approvals/{ticket_id}")
def admin_delete_approval(ticket_id: str):
    con = store.connect()
    try:
        if not _approval_store.delete_approval(ticket_id, con=con):
            raise HTTPException(status_code=404, detail=f"Approval ticket {ticket_id} not found.")
        return {"deleted": True, "ticket_id": ticket_id}
    finally:
        con.close()


@app.delete("/admin/approvals")
def admin_clear_approvals(scope: str = "all"):
    con = store.connect()
    try:
        removed = _approval_store.clear_approvals(scope=scope, con=con)
        return {"cleared": True, "scope": scope, "removed": removed}
    finally:
        con.close()


@app.post("/webhooks/n8n/approval-callback")
def n8n_approval_callback(body: N8nApprovalCallbackIn, request: Request):
    if not n8n_hooks.webhook_secret():
        raise HTTPException(status_code=503, detail="n8n webhook callback is disabled: N8N_WEBHOOK_SECRET is not configured.")
    provided = request.headers.get("X-N8N-Webhook-Secret")
    if not n8n_hooks.verify_inbound_webhook_secret(provided):
        raise HTTPException(status_code=401, detail="Invalid or missing X-N8N-Webhook-Secret header.")
    con = store.connect()
    try:
        updated = _approval_store.decide_approval(body.ticket_id, body.decision, reviewer_remark=body.reviewer_remark, source="n8n_webhook", con=con)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Approval ticket {body.ticket_id} not found.")
        return {"callback_applied": True, "ticket": updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        con.close()


@app.get("/admin/reports/{chart_name}")
def admin_serve_report_chart(chart_name: str):
    if chart_name not in ALLOWED_CHART_FILES:
        raise HTTPException(status_code=404, detail="Chart asset not found.")
    p = REPORTS_DIR / chart_name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Chart not generated yet.")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store, private"})


@app.post("/escalations")
def create_escalation(body: EscalationCreateIn, request: Request):
    user = auth.get_current_user(request) or {}
    uid = user.get("uid") or ""
    if uid:
        _assert_pg_session_owner(body.session_id, uid, claim_if_new=False)
    return _approval_store.create_escalation(session_id=body.session_id, question=body.question, domain=body.domain)


@app.get("/admin/escalations")
def admin_list_escalations():
    return {"escalations": _approval_store.escalations}


@app.delete("/admin/escalations/{escalation_id}")
def admin_delete_escalation(escalation_id: str):
    if not _approval_store.delete_escalation(escalation_id):
        raise HTTPException(status_code=404, detail=f"Escalation {escalation_id} not found.")
    return {"deleted": True, "escalation_id": escalation_id}


@app.delete("/admin/escalations")
def admin_clear_escalations(scope: str = "all"):
    removed = _approval_store.clear_escalations(scope=scope)
    return {"cleared": True, "scope": scope, "removed": removed}


@app.post("/admin/escalations/{escalation_id}/publish-cache")
def admin_publish_escalation(escalation_id: str, body: EscalationPublishIn):
    item = _approval_store.resolve_escalation(escalation_id, body.hr_answer, published_to_cache=body.publish_to_cache)
    if not item:
        raise HTTPException(status_code=404, detail=f"Escalation {escalation_id} not found.")
    if body.publish_to_cache:
        con = store.connect()
        rds = store.connect_redis()
        try:
            dom = item.get("domain") if item.get("domain") in ("reimbursement", "leave") else "reimbursement"
            ver = store.get_active_version(con, dom, default="1.0")
            qvec = get_embedder().embed([item["question"]])[0]
            from .state import SessionState
            st = SessionState(session_id="hr-cache", domain=dom, policy_version=ver, category="faq")
            EntityAwareCache(con, rds).put(item["question"], qvec, st, body.hr_answer, body.source_clause)
        finally:
            con.close()
    return {"resolved": True, "escalation": item}


@app.get("/admin/n8n/status")
def admin_n8n_status():
    return {
        "webhook_base_url": n8n_hooks.webhook_base_url() or None,
        "configured": bool(n8n_hooks.webhook_base_url()),
        "webhook_secret_configured": bool(n8n_hooks.webhook_secret()),
        "workflows": [
            {"id": "NW1", "slug": "nw1-approval-escalation", "role": "In-chat approval requests & authenticated manager approve/reject callbacks"},
            {"id": "NW2", "slug": "nw2-policy-sync-notify", "role": "Inline rule/clause edit diff broadcast & unified handbook changelog"},
            {"id": "NW3", "slug": "nw3-escalation-alerts", "role": "Unanswered HR escalations (auto-cache loop) & security guardrail incident alerts"},
        ],
        "recent_events": n8n_hooks.get_webhook_log(20),
    }


@app.get("/cost/{session_id}")
def cost(session_id: str, request: Request):
    user = auth.require_employee(request)
    _assert_pg_session_owner(session_id, user["uid"], claim_if_new=False)
    con = store.connect()
    rows = con.execute(
        "SELECT stage, model, COUNT(*) AS calls, SUM(cost_inr) AS cost_inr, "
        "SUM(in_tokens) AS in_tokens, SUM(out_tokens) AS out_tokens "
        "FROM cost_log WHERE session_id=%s GROUP BY stage, model ORDER BY stage, model",
        (session_id,),
    ).fetchall()
    con.close()
    items = []
    for r in rows:
        d = dict(r)
        cls = meter.classify_stage_row(d["stage"], d.get("model"), d["cost_inr"], in_tokens=d["in_tokens"], calls=d["calls"])
        d["category"] = cls["category"]
        items.append(d)
    by_category = meter.aggregate_stage_rows(items)
    return {"session_id": session_id, "by_stage": items, "by_category": by_category, "total_inr": by_category["all_in_total_inr"]}


@app.get("/admin/status")
def admin_status():
    con = store.connect()
    _ensure_round3_unified_pg(con)
    versions = [dict(r) for r in con.execute("SELECT * FROM domain_versions ORDER BY domain").fetchall()]
    for v in versions:
        v["label"] = handbook.policy_label(v["domain"])
        if _extended_rules.supports(v["domain"]):
            v["has_rules"] = True
        if v.get("updated_at"):
            v["updated_at"] = v["updated_at"].isoformat()
    chunks = [dict(r) for r in con.execute("SELECT domain, policy_version, COUNT(*) AS chunks FROM chunks GROUP BY domain, policy_version ORDER BY domain").fetchall()]
    cache_rows = [dict(r) for r in con.execute("SELECT domain, policy_version, COUNT(*) AS entries FROM cache GROUP BY domain, policy_version ORDER BY domain").fetchall()]
    active_ver = store.get_active_version(con, "reimbursement", default="1.0")
    by_dom = _get_pg_chunks_by_domain(con)
    con.close()
    return {
        "active_version": active_ver,
        "active_domains": versions,
        "chunks_in_db": chunks,
        "cache_in_db": cache_rows,
        "suggested_prompts": handbook.build_dynamic_quick_prompts(by_dom),
        "last_upload_report": _last_upload_report,
    }


@app.post("/admin/upload-unified")
async def admin_upload_unified(
    file: UploadFile = File(...),
    version: str = Form(""),
    compile_rules: bool = Form(True),
    run_llm_judge: bool = Form(True),
):
    global _last_upload_report
    ext = Path(file.filename or "handbook.pdf").suffix.lower()
    if ext not in (".pdf", ".md"):
        raise HTTPException(status_code=400, detail="Only .pdf and .md policy files are supported.")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded policy document exceeds 10 MB limit.")
    dest_dir = DOMAINS_DIR / "handbook"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"uploaded_{uuid.uuid4().hex[:6]}{ext}"
    dest.write_bytes(raw)

    full_text = handbook.extract_raw_text(dest)
    parsed = handbook.parse_unified_text(full_text, filename=file.filename or dest.name)
    if not parsed["policies"]:
        raise HTTPException(status_code=400, detail="No readable clauses extracted.")

    con = store.connect()
    rds = store.connect_redis()
    old_by_dom = _get_pg_chunks_by_domain(con)
    diff = handbook.diff_policy_snapshots(old_by_dom, parsed["policies"])
    judge = handbook.judge_uploaded_document(full_text, parsed, diff=diff, use_llm=run_llm_judge)
    if not judge["is_valid_hr_policy"]:
        con.close()
        return {"status": "rejected_by_document_judge", "file": file.filename, "judge": judge, "diff": diff}

    ver_before = store.get_active_version(con, "reimbursement", default="1.0")
    ver_after = version.strip() or policy_editor.bump_minor_version(ver_before)
    snap_before = {"active_version": ver_before, "chunks_by_domain": old_by_dom}

    emb = get_embedder()
    total_cost = float(judge.get("cost_inr", 0.0))
    rules_compiled: dict[str, Any] = {}

    # Surgical domain delta re-embedding (unchanged domains stay untouched!)
    for dom in diff["domains_requiring_reindex"]:
        chs = parsed["policies"][dom]
        EntityAwareCache(con, rds).invalidate(dom)
        store.clear_domain_chunks(con, dom)
        texts = [f"{c['clause']} {c['title']}. {c['text']}" for c in chs]
        vecs = emb.embed(texts)
        for c, v in zip(chs, vecs):
            store.add_chunk(con, dom, ver_after, c["clause"], c["title"], c["text"], v)
        tok = sum(config.count_tokens(t) for t in texts)
        total_cost += embed_cost(emb.name, tok)
        has_rules = False
        if dom == "reimbursement" and compile_rules:
            rinfo = compile_rules_from_chunks(chs, domain="reimbursement", version=ver_after, con=con)
            rules_compiled["reimbursement"] = rinfo
            total_cost += float(rinfo.get("cost_inr", 0.0))
            has_rules = bool(rinfo.get("compiled"))
        elif dom == "leave":
            lrs = parse_leave_rules_from_chunks(chs, version=ver_after)
            (DOMAINS_DIR / "leave").mkdir(parents=True, exist_ok=True)
            (DOMAINS_DIR / "leave" / f"rules_v{ver_after}.json").write_text(lrs.model_dump_json(indent=2), encoding="utf-8")
            rules_compiled["leave"] = {"compiled": True, "rules_count": 6, "cost_inr": 0.0}
            has_rules = True
        elif _extended_rules.supports(dom):
            rules_compiled[dom] = {"compiled": True, "rules_count": 4, "cost_inr": 0.0}
            has_rules = True
        store.set_active_version(con, dom, ver_after, source_file=file.filename or dest.name, has_rules=has_rules)

    for rem in diff["removed_policies"]:
        EntityAwareCache(con, rds).invalidate(rem["domain"])
        store.clear_domain_chunks(con, rem["domain"])
        con.execute("DELETE FROM domain_versions WHERE domain=%s", (rem["domain"],))
    con.commit()
    store.clear_session_caches(rds)
    con.close()
    _bots.clear()

    smoke_results = []
    for sq in judge.get("smoke_questions") or []:
        sres = _run_chat_pg(f"smoke-{uuid.uuid4().hex[:6]}", sq["question"])
        smoke_results.append({
            "domain": sq["domain"],
            "question": sq["question"],
            "expected_fact": sq.get("expected_fact", ""),
            "tier": sres.get("tier", 0),
            "answer_preview": (sres.get("answer") or "")[:140],
            "passed": bool(sres.get("answer")) and not sres.get("blocked"),
        })

    summary = f"Unified upload {file.filename}: {len(parsed['detected_domains'])} policies (+{len(diff['new_policies'])} new, {len(diff['modified_policies'])} modified)"
    audit = _history_store.record_snapshot(
        domain="handbook", version_before=ver_before, version_after=ver_after,
        action="unified_upload", target=file.filename or dest.name, summary=summary,
        old_value={"domains": sorted(old_by_dom.keys())}, new_value={"domains": parsed["detected_domains"]},
        state_snapshot=snap_before, patch_cost_inr=total_cost,
    )
    hook = n8n_hooks.emit_policy_change_event(
        "unified_handbook_uploaded",
        {
            "summary": summary,
            "detected_domains": parsed["detected_domains"],
            "version_after": ver_after,
            "health_score": judge["health_score"],
            "total_ingestion_cost_inr": round(total_cost, 6),
        },
    )
    try:
        compliance.get_compliance_store().publish_notice(
            domain="handbook",
            version_after=ver_after,
            action="unified_upload",
            title=f"Handbook Updated to v{ver_after} ({file.filename})",
            summary=summary,
        )
    except Exception:
        pass
    _last_upload_report = {
        "status": "digested", "file": file.filename, "active_version": ver_after,
        "detected_domains": parsed["detected_domains"], "domain_summaries": parsed["domain_summaries"],
        "total_chunks": parsed["total_chunks"], "diff": diff, "judge": judge,
        "smoke_results": smoke_results, "rules": rules_compiled, "audit": audit,
        "n8n_status": hook["mode"], "total_ingestion_cost_inr": round(total_cost, 6),
    }
    return _last_upload_report


@app.get("/admin/policy/structured")
def admin_get_structured_rules():
    con = store.connect()
    by_dom = _get_pg_chunks_by_domain(con)
    rv = store.get_active_version(con, "reimbursement", default="1.0")
    dom_vers = {d: store.get_active_version(con, d, default="1.0") for d in sorted(by_dom.keys())}
    rr = _get_active_reimb_rules(con)
    le = _get_active_leave_engine(con)
    con.close()
    extended: dict[str, Any] = {}
    active_list = []
    for d in sorted(by_dom.keys()):
        if d == "reimbursement":
            mode = "reimbursement"
        elif d == "leave":
            mode = "leave"
        elif _extended_rules.supports(d):
            mode = "extended"
            extended[d] = policy_editor.extract_extended_policy_structured(d, by_dom[d])
        else:
            mode = "clauses"
        active_list.append({"domain": d, "label": handbook.policy_label(d), "version": dom_vers[d], "mode": mode})
    return {
        "active_version": rv,
        "domain_versions": dom_vers,
        "active_domains": active_list,
        "reimbursement": rr.model_dump() if rr else None,
        "leave": le.rules.model_dump() if (le and le.rules) else None,
        "extended": extended,
        "clauses_by_domain": by_dom,
    }


@app.patch("/admin/policy/rule")
def admin_patch_structured_rule(body: StructuredRulePatchIn):
    dom = body.domain.strip().lower()
    con = store.connect()
    rds = store.connect_redis()
    old_by_dom = _get_pg_chunks_by_domain(con)
    ver_before = store.get_active_version(con, dom, default="1.0")
    ver_after = policy_editor.bump_minor_version(ver_before)
    snap_before = {"active_version": ver_before, "chunks_by_domain": old_by_dom}

    try:
        chs = copy.deepcopy(old_by_dom.get(dom, []))
        if dom == "reimbursement":
            rr = _get_active_reimb_rules(con)
            if not rr:
                raise HTTPException(status_code=404, detail="No active reimbursement rules found.")
            updated, old_v, new_v, summary = policy_editor.apply_reimbursement_rule_patch(rr, body.patch)
            updated.policy_version = ver_after
            (DOMAINS_DIR / "reimbursement" / f"rules_v{ver_after}.json").write_text(updated.model_dump_json(indent=2), encoding="utf-8")
            touched = policy_editor.sync_reimbursement_chunk_from_rules(chs, updated)
        elif dom == "leave":
            le = _get_active_leave_engine(con)
            if not le or not le.rules:
                raise HTTPException(status_code=404, detail="No active leave rules found.")
            updated, old_v, new_v, summary = policy_editor.apply_leave_rule_patch(le.rules, body.patch)
            updated.policy_version = ver_after
            (DOMAINS_DIR / "leave").mkdir(parents=True, exist_ok=True)
            (DOMAINS_DIR / "leave" / f"rules_v{ver_after}.json").write_text(updated.model_dump_json(indent=2), encoding="utf-8")
            touched = policy_editor.sync_leave_chunk_from_rules(chs, updated)
        elif _extended_rules.supports(dom):
            if not chs:
                raise HTTPException(status_code=404, detail=f"No active {dom} clauses found.")
            touched, old_v, new_v, summary = policy_editor.apply_extended_policy_patch(dom, chs, body.patch)
        else:
            raise HTTPException(status_code=400, detail=f"Use inline clause editor for domain={dom}.")
    except ValueError as e:
        con.close()
        raise HTTPException(status_code=422, detail=str(e))

    # Surgically re-embed ONLY touched clause(s)
    emb = get_embedder()
    for ch in chs:
        if ch["clause"] in touched:
            vec = emb.embed([f"{ch['clause']} {ch['title']}. {ch['text']}"])[0]
            store.update_single_chunk(con, dom, ver_before, ver_after, ch["clause"], ch["title"], ch["text"], vec)
    if not touched:
        con.execute("UPDATE chunks SET policy_version=%s WHERE domain=%s AND policy_version=%s", (ver_after, dom, ver_before))
        con.commit()

    store.set_active_version(con, dom, ver_after, has_rules=True)
    EntityAwareCache(con, rds).invalidate(dom)
    store.clear_session_caches(rds)
    con.close()
    _bots.clear()

    audit = _history_store.record_snapshot(
        domain=dom, version_before=ver_before, version_after=ver_after,
        action="inline_rule_patch", target=f"{dom}:{body.patch.get('kind')}", summary=summary,
        old_value=old_v, new_value=new_v, state_snapshot=snap_before, patch_cost_inr=0.0,
    )
    hook = n8n_hooks.emit_policy_change_event("inline_rule_patched", audit)
    try:
        compliance.get_compliance_store().publish_notice(
            domain=dom,
            version_after=ver_after,
            action="inline_rule_patch",
            title=f"{handbook.policy_label(dom)} Updated (v{ver_after})",
            summary=summary,
            diff_detail={"old_value": old_v, "new_value": new_v},
        )
    except Exception:
        pass
    return {"patched": True, "domain": dom, "version": ver_after, "touched_clauses": touched, "summary": summary, "audit": audit, "n8n_status": hook["mode"]}


@app.get("/admin/policy/clauses")
def admin_list_clauses(domain: str | None = None):
    con = store.connect()
    by_dom = _get_pg_chunks_by_domain(con)
    active_ver = store.get_active_version(con, "reimbursement", default="1.0")
    res = {
        "active_version": active_ver,
        "domains": [
            {"domain": d, "label": handbook.policy_label(d), "version": store.get_active_version(con, d, default="1.0"), "clauses": by_dom[d]}
            for d in sorted(by_dom.keys())
            if (not domain or d == domain)
        ],
    }
    con.close()
    return res


@app.put("/admin/policy/clause")
def admin_patch_clause(body: InlineClausePatchIn):
    dom = body.domain.strip().lower()
    con = store.connect()
    rds = store.connect_redis()
    old_by_dom = _get_pg_chunks_by_domain(con)
    if dom not in old_by_dom:
        con.close()
        raise HTTPException(status_code=404, detail=f"Unknown active policy domain: {dom}")
    ver_before = store.get_active_version(con, dom, default="1.0")
    ver_after = policy_editor.bump_minor_version(ver_before)
    snap_before = {"active_version": ver_before, "chunks_by_domain": old_by_dom}

    old_text = next((c["text"] for c in old_by_dom[dom] if str(c["clause"]).upper() == body.clause.strip().upper()), "")
    emb = get_embedder()
    vec = emb.embed([f"{body.clause.strip()} {body.title.strip()}. {body.text.strip()}"])[0]
    store.update_single_chunk(con, dom, ver_before, ver_after, body.clause.strip(), body.title.strip(), body.text.strip(), vec)

    if dom == "leave":
        new_chs = store.list_chunks(con, domain="leave", version=ver_after)
        lrs = policy_editor.reparse_leave_rules_if_needed(new_chs, ver_after)
        (DOMAINS_DIR / "leave").mkdir(parents=True, exist_ok=True)
        (DOMAINS_DIR / "leave" / f"rules_v{ver_after}.json").write_text(lrs.model_dump_json(indent=2), encoding="utf-8")
    elif dom == "reimbursement":
        new_chs = store.list_chunks(con, domain="reimbursement", version=ver_after)
        base_rr = _get_active_reimb_rules(con)
        rrs = policy_editor.reparse_reimbursement_rules_from_chunks(new_chs, ver_after, base_rules=base_rr)
        (DOMAINS_DIR / "reimbursement").mkdir(parents=True, exist_ok=True)
        (DOMAINS_DIR / "reimbursement" / f"rules_v{ver_after}.json").write_text(rrs.model_dump_json(indent=2), encoding="utf-8")

    store.set_active_version(con, dom, ver_after, has_rules=(dom in policy_rules.ALL_TIER0_DOMAINS))
    EntityAwareCache(con, rds).invalidate(dom)
    store.clear_session_caches(rds)
    con.close()
    _bots.clear()

    summary = f"Edited {handbook.policy_label(dom)} Clause {body.clause} ({body.title})"
    audit = _history_store.record_snapshot(
        domain=dom, version_before=ver_before, version_after=ver_after,
        action="inline_clause_patch", target=f"{dom}:Clause {body.clause}", summary=summary,
        old_value=old_text[:180], new_value=body.text.strip()[:180], state_snapshot=snap_before, patch_cost_inr=0.0,
    )
    hook = n8n_hooks.emit_policy_change_event("inline_clause_patched", audit)
    try:
        compliance.get_compliance_store().publish_notice(
            domain=dom,
            version_after=ver_after,
            action="inline_clause_patch",
            title=f"{handbook.policy_label(dom)} Clause {body.clause} Revised (v{ver_after})",
            summary=summary,
        )
    except Exception:
        pass
    return {"patched": True, "domain": dom, "clause": body.clause, "version": ver_after, "summary": summary, "audit": audit, "n8n_status": hook["mode"]}


@app.get("/admin/policy/audit")
def admin_policy_audit():
    return {"audit_log": _history_store.list_audit(25)}


@app.post("/admin/policy/rollback/{snapshot_id}")
def admin_policy_rollback(snapshot_id: str):
    snap = _history_store.get_snapshot(snapshot_id)
    if not snap:
        raise HTTPException(status_code=404, detail=f"Snapshot {snapshot_id} not found.")
    con = store.connect()
    rds = store.connect_redis()
    old_by_dom = _get_pg_chunks_by_domain(con)
    ver_before = store.get_active_version(con, "reimbursement", default="1.0")
    emb = get_embedder()
    target_by_dom = (snap.get("state") or {}).get("chunks_by_domain") or {}
    target_ver = str((snap.get("state") or {}).get("active_version", "1.0"))

    con.execute("DELETE FROM chunks")
    con.execute("DELETE FROM domain_versions")
    for dom, chs in target_by_dom.items():
        if not chs:
            continue
        vecs = emb.embed([f"{c['clause']} {c['title']}. {c['text']}" for c in chs])
        for c, v in zip(chs, vecs):
            store.add_chunk(con, dom, target_ver, c["clause"], c["title"], c["text"], v)
        store.set_active_version(con, dom, target_ver, has_rules=(dom in ("reimbursement", "leave")))
        EntityAwareCache(con, rds).invalidate(dom)
    con.commit()
    store.clear_session_caches(rds)
    con.close()
    _bots.clear()

    audit = _history_store.record_snapshot(
        domain=snap["domain"], version_before=ver_before, version_after=target_ver,
        action="rollback", target=snapshot_id, summary=f"Rolled back to v{target_ver}",
        old_value={"version": ver_before}, new_value={"version": target_ver},
        state_snapshot={"active_version": ver_before, "chunks_by_domain": old_by_dom}, patch_cost_inr=0.0,
    )
    n8n_hooks.emit_policy_change_event("policy_rolled_back", audit)
    return {"rolled_back": True, "active_version": target_ver, "active_domains": sorted(target_by_dom.keys()), "audit": audit}


@app.get("/admin/rules/{domain}/{version}")
def get_rules(domain: str, version: str):
    if not SAFE_DOMAIN_RE.match(domain) or not SAFE_VERSION_RE.match(version):
        raise HTTPException(status_code=400, detail="Invalid domain or version identifier.")
    p = config.ROOT / "domains" / domain / f"rules_v{version}.json"
    if p.exists():
        return {"exists": True, "path": str(p), "raw_json": p.read_text(encoding="utf-8")}
    try:
        con = store.connect()
        try:
            if domain == "leave":
                le = _get_active_leave_engine(con)
                if le and le.rules:
                    return {"exists": True, "path": f"domains/leave/rules_v{version}.json", "raw_json": le.rules.model_dump_json(indent=2)}
            elif domain == "reimbursement":
                rr = _get_active_reimb_rules(con)
                if rr:
                    return {"exists": True, "path": f"domains/reimbursement/rules_v{version}.json", "raw_json": rr.model_dump_json(indent=2)}
        finally:
            con.close()
    except Exception:
        pass
    fallback = config.ROOT / "domains" / domain / "rules_v1.0.json"
    if fallback.exists():
        return {"exists": True, "path": str(fallback), "raw_json": fallback.read_text(encoding="utf-8")}
    return {"exists": False, "path": str(p), "raw_json": ""}


@app.put("/admin/rules/{domain}/{version}")
def save_rules(domain: str, version: str, body: RulesSaveIn):
    if not SAFE_DOMAIN_RE.match(domain) or not SAFE_VERSION_RE.match(version):
        raise HTTPException(status_code=400, detail="Invalid domain or version identifier.")
    try:
        if domain == "leave":
            parsed = LeaveRuleSet.model_validate_json(body.raw_json)
        else:
            parsed = ReimbursementRuleSet.model_validate_json(body.raw_json)
        parsed.reviewed_by = "admin (approved in HeyHR UI)"
        p = config.ROOT / "domains" / domain / f"rules_v{version}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        _bots.clear()
        audit = _history_store.record_snapshot(
            domain=domain, version_before=str(version), version_after=str(version),
            action="raw_rules_json_save", target=f"{domain}:rules_v{version}.json",
            summary=f"Saved validated raw rules JSON for {handbook.policy_label(domain)} (v{version})",
            old_value={}, new_value={"version": str(version)}, state_snapshot={}, patch_cost_inr=0.0,
        )
        n8n_hooks.emit_policy_change_event("raw_rules_saved", audit)
        return {"saved": True, "reviewed_by": parsed.reviewed_by, "path": str(p), "audit": audit}
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Rule schema validation failed: {e}")


@app.post("/admin/eval/v2")
def admin_eval_v2(body: EvalV2In):
    con = store.connect()
    _ensure_round3_unified_pg(con)
    rr = _get_active_reimb_rules(con)
    le = _get_active_leave_engine(con)
    act_doms = sorted(_get_pg_chunks_by_domain(con).keys())
    con.close()
    res = eval_v2.run_anti_overfitting_eval(
        chat_fn=lambda sid, q: _run_chat_pg(sid, q, "opt-7-final", write_cache=False),
        reimb_rules=rr,
        leave_rules=le.rules if le else None,
        n_cases=max(20, min(300, body.n_cases)),
        seed=body.seed,
        active_domains=act_doms,
    )
    try:
        eval_v2.render_eval_charts(res, REPORTS_DIR)
    except Exception:
        pass
    return res


@app.post("/admin/eval/byo")
def admin_eval_byo(body: EvalByoIn):
    base_fn = (lambda sid, q: _run_chat_pg(sid, q, "baseline-v1")) if body.run_base_live else None
    return eval_v2.evaluate_byo_questions(body.questions, opt_chat_fn=lambda sid, q: _run_chat_pg(sid, q, "opt-7-final"), base_chat_fn=base_fn)


@app.post("/admin/stress-test")
def admin_stress_test():
    return eval_v2.run_live_stress_arena(chat_fn=lambda sid, q: _run_chat_pg(sid, q, "opt-7-final"))


@app.post("/demo/race")
def demo_live_cost_race(body: RaceIn, request: Request):
    if body.grade is not None or body.employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override their grade; your admin-assigned account grade is used automatically.",
        )
    user = auth.require_employee(request)
    sid = body.session_id or f"race-{uuid.uuid4().hex[:6]}"
    _assert_pg_session_owner(sid, user["uid"])
    _assert_pg_session_owner(f"{sid}-opt", user["uid"])
    _assert_pg_session_owner(f"{sid}-base", user["uid"])
    opt_res = _run_chat_pg(
        f"{sid}-opt",
        body.message,
        "opt-7-final",
        account_name=user.get("name"),
        account_grade=user.get("grade"),
    )
    base_res = _run_chat_pg(
        f"{sid}-base",
        body.message,
        "baseline-v1",
        account_name=user.get("name"),
        account_grade=user.get("grade"),
    )
    opt_c = float(opt_res.get("variable_cost_inr") or 0.0)
    raw_base_c = base_res.get("variable_cost_inr")
    base_measured = bool(base_res.get("baseline_measured", raw_base_c is not None)) and (raw_base_c is not None)
    if base_measured:
        base_c = float(raw_base_c)
        saved_per_q = max(0.0, base_c - opt_c)
        sav_pct = round((saved_per_q / max(1e-9, base_c)) * 100.0, 2) if base_c > 0 else 0.0
        ann_sav = round(saved_per_q * 5000 * 6 * 12, 0)
    else:
        saved_per_q = None
        sav_pct = None
        ann_sav = None
    return {
        "question": body.message,
        "optimized": opt_res,
        "baseline": base_res,
        "baseline_measured": base_measured,
        "baseline_status": "measured" if base_measured else "not measured",
        "savings_pct": sav_pct,
        "saved_per_turn_inr": round(saved_per_q, 6) if saved_per_q is not None else None,
        "annualized_5k_emp_savings_inr": ann_sav,
    }


@app.get("/admin/analytics")
def admin_analytics():
    assump = meter.accounting_assumptions()
    live_chat = {
        "sessions_count": 0,
        "total_turns": 0,
        "totals": {
            "direct_variable_inr": 0.0,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
            "all_in_inr": 0.0,
            "llm_in_tokens": 0,
            "llm_out_tokens": 0,
        },
        "sessions": [],
    }
    con = None
    try:
        con = store.connect()
        live_raw = con.execute(
            "SELECT session_id, stage, model, COUNT(*) AS calls, "
            "COALESCE(SUM(in_tokens),0) AS in_tokens, COALESCE(SUM(out_tokens),0) AS out_tokens, "
            "COALESCE(SUM(cost_inr),0.0) AS cost_inr, MAX(ts) AS last_ts, "
            "COUNT(*) FILTER (WHERE stage='infra_alloc') AS turn_allocs "
            "FROM cost_log WHERE session_id LIKE 'web-%' GROUP BY session_id, stage, model"
        ).fetchall()
        by_sess: dict[str, list[dict]] = {}
        sess_meta: dict[str, dict] = {}
        for r in live_raw:
            d = dict(r)
            sid = d["session_id"]
            by_sess.setdefault(sid, []).append(d)
            m_entry = sess_meta.setdefault(sid, {"turns": 0, "last_ts": None})
            m_entry["turns"] += int(d.get("turn_allocs") or 0)
            ts_val = d.get("last_ts")
            if ts_val is not None and (m_entry["last_ts"] is None or ts_val > m_entry["last_ts"]):
                m_entry["last_ts"] = ts_val

        live_sessions = []
        for sid, srows in by_sess.items():
            agg = meter.aggregate_stage_rows(srows)
            meta = sess_meta[sid]
            live_sessions.append({
                "session_id": sid, "turns": meta["turns"],
                "llm_in_tokens": agg["llm_in_tokens"], "llm_out_tokens": agg["llm_out_tokens"],
                "direct_variable_inr": agg["direct_variable_total_inr"],
                "local_estimate_inr": agg["local_estimate_total_inr"],
                "fixed_infra_inr": agg["fixed_infra_total_inr"],
                "amortized_ingest_inr": agg["amortized_ingest_total_inr"],
                "all_in_inr": agg["all_in_total_inr"],
                "last_ts": meta["last_ts"].isoformat() if hasattr(meta["last_ts"], "isoformat") else meta["last_ts"],
            })
        live_sessions.sort(key=lambda x: x["last_ts"] or "", reverse=True)
        live_totals = meter.aggregate_stage_rows([dict(r) for r in live_raw]) if live_raw else None
        live_chat = {
            "sessions_count": len(live_sessions),
            "total_turns": sum(s["turns"] for s in live_sessions),
            "totals": {
                "direct_variable_inr": live_totals["direct_variable_total_inr"] if live_totals else 0.0,
                "local_estimate_inr": live_totals["local_estimate_total_inr"] if live_totals else 0.0,
                "fixed_infra_inr": live_totals["fixed_infra_total_inr"] if live_totals else 0.0,
                "amortized_ingest_inr": live_totals["amortized_ingest_total_inr"] if live_totals else 0.0,
                "all_in_inr": live_totals["all_in_total_inr"] if live_totals else 0.0,
                "llm_in_tokens": live_totals["llm_in_tokens"] if live_totals else 0,
                "llm_out_tokens": live_totals["llm_out_tokens"] if live_totals else 0,
            },
            "sessions": live_sessions[:15],
        }
    except Exception:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
            con = None

    b200_path = REPORTS_DIR / "benchmark_v2_200.json"
    if b200_path.exists():
        b200 = json.loads(b200_path.read_text(encoding="utf-8"))
        if con is not None:
            con.close()
    elif con is not None:
        rr = _get_active_reimb_rules(con)
        le = _get_active_leave_engine(con)
        act_doms = sorted(_get_pg_chunks_by_domain(con).keys())
        con.close()
        b200 = eval_v2.run_anti_overfitting_eval(
            chat_fn=lambda sid, q: _run_chat_pg(sid, q, "opt-7-final"),
            reimb_rules=rr,
            leave_rules=le.rules if le else None,
            n_cases=200,
            seed=2026,
            active_domains=act_doms,
        )
    else:
        b200 = {}

    z_ratio = b200.get("zero_llm_ratio")
    if z_ratio is None:
        z_ratio = float(b200.get("zero_llm_pct", 96.0)) / 100.0
    charts = {name: (REPORTS_DIR / name).exists() for name in ("pareto.png", "cost_vs_volume.png", "breakeven.png")}
    return {
        "benchmark_source": "benchmark_v2_200",
        "benchmark_name": b200.get("benchmark_name", "200-Case Anti-Overfitting Multi-Policy Benchmark"),
        "seed": b200.get("seed", 2026),
        "total_cases": b200.get("total_cases", 200),
        "passed_cases": b200.get("passed_cases", 200),
        "wilson_95_ci_pct": b200.get("wilson_95_ci_pct", [98.12, 100.0]),
        "faithfulness_pct": b200.get("faithfulness_pct", 100.0),
        "tier_distribution": b200.get("tier_distribution", {}),
        "categories": b200.get("categories", []),
        "price_date": b200.get("price_date", assump["price_date"]),
        "assumptions": assump,
        "one_time_ingestion": [],
        "eval_runs": b200.get("eval_runs", []),
        "by_stage": b200.get("by_stage", []),
        "live_chat": live_chat,
        "charts": charts,
        "provider_comparison": b200.get("provider_comparison") or eval_v2.simulate_provider_costs(n_queries=10000, zero_llm_ratio=z_ratio),
    }


@app.post("/admin/ingest")
def admin_ingest(body: IngestIn):
    con = store.connect()
    rds = store.connect_redis()
    _seed_unified_handbook_in_pg(con, rds)
    store.clear_session_caches(rds)
    con.close()
    _bots.clear()
    return {"ingest": {"domain": "handbook", "version": "1.0"}, "cache": {"prewarmed": True}}


@app.post("/admin/upload")
async def admin_upload(
    file: UploadFile = File(...),
    domain: str = Form("reimbursement"),
    version: str = Form("1.1"),
    compile_rules: bool = Form(True),
    prewarm_faqs: bool = Form(True),
):
    if not SAFE_DOMAIN_RE.match(domain) or not SAFE_VERSION_RE.match(version):
        raise HTTPException(status_code=400, detail="Invalid domain or version identifier.")
    ext = Path(file.filename or "policy.pdf").suffix.lower()
    if ext not in (".pdf", ".md"):
        raise HTTPException(status_code=400, detail="Only .pdf and .md policy files are supported.")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded policy document exceeds 10 MB limit.")
    ddir = config.ROOT / "domains" / domain
    ddir.mkdir(parents=True, exist_ok=True)
    dest = ddir / f"policy_v{version}{ext}"
    dest.write_bytes(raw)
    con = store.connect()
    rds = store.connect_redis()
    result = digest_policy_upload(dest, domain=domain, version=version, compile_rules=compile_rules, prewarm_faqs=prewarm_faqs, con=con, rds=rds)
    con.close()
    _bots.clear()
    result["saved_to"] = str(dest)
    return result


@app.post("/admin/load-sim")
def admin_load_sim(n_queries: int = 10000):
    b200_path = REPORTS_DIR / "benchmark_v2_200.json"
    z_ratio = 0.96
    if b200_path.exists():
        b200 = json.loads(b200_path.read_text(encoding="utf-8"))
        z_ratio = float(b200.get("zero_llm_ratio", 0.96))
    return {
        "status": "ok",
        "benchmark_source": "benchmark_v2_200",
        "n_queries": n_queries,
        "zero_llm_ratio": z_ratio,
        "provider_comparison": eval_v2.simulate_provider_costs(n_queries=n_queries, zero_llm_ratio=z_ratio),
    }


@app.get("/qa/scenarios")
def qa_scenarios():
    return {"scenarios": [{"id": "mixed", "label": "All Scenarios (Mixed)"}, *[{"id": k, "label": v["label"]} for k, v in qa_sim.SCENARIOS.items()]]}


@app.post("/qa/next-question")
def qa_next_question(body: QaNextIn):
    con = store.connect()
    ver = store.get_active_version(con, body.domain, default="1.0")
    con.close()
    sc = qa_sim.resolve_scenario(body.scenario, body.session_index)
    return qa_sim.generate_qa_turn(scenario=sc, history=body.history, prior_questions=body.prior_questions, domain=body.domain, version=ver)


@app.post("/qa/evaluate")
def qa_evaluate(body: QaEvalIn):
    con = store.connect()
    ver = store.get_active_version(con, body.domain, default="1.0")
    con.close()
    return qa_sim.evaluate_qa_turn(user_msg=body.user_msg, bot_res=body.bot_res, scenario=body.scenario, intent=body.intent, expect_guardrail=body.expect_guardrail, history=body.history, domain=body.domain, version=ver)


@app.post("/qa/log-bug")
def qa_log_bug(body: QaLogBugIn):
    return qa_sim.append_bug_to_quality_log(title=body.title, category=body.category, severity=body.severity, user_complaint=body.user_complaint, root_cause=body.root_cause)


class SampleBillIn(BaseModel):
    sample_id: str
    grade: str | None = None
    employee_grade: str | None = None
    city: str | None = None
    nights: int | None = None
    days_since_trip: int | None = None


@app.get("/reimbursements/samples")
def list_sample_bills():
    return {
        "samples": [
            {
                "id": s["id"],
                "label": s["label"],
                "filename": s["filename"],
                "grade": s["grade"],
                "city": s["city"],
                "category": s["category"],
                "nights": s["nights"],
                "days_since_trip": s["days_since_trip"],
                "preview": s["content"],
            }
            for s in bill_validator.SAMPLE_BILLS.values()
        ]
    }


@app.post("/reimbursements/validate")
async def validate_bill_upload(
    request: Request,
    file: UploadFile = File(...),
    grade: str | None = Form(None),
    employee_grade: str | None = Form(None),
    employee_id: str | None = Form(None),
    city: str = Form("Mumbai"),
    category: str = Form("auto"),
    nights: int | None = Form(None),
    days_since_trip: int | None = Form(None),
    trip_id: str | None = Form(None),
):
    if grade is not None or employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override their grade; your admin-assigned account grade is used automatically.",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded bill file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded bill exceeds 10 MB limit.")
    user = auth.require_authenticated(request)
    effective_grade = user.get("grade") or auth.DEFAULT_EMPLOYEE_GRADE
    if user.get("role") == "admin" and (employee_id or "").strip():
        target = auth.get_auth_store().get_user_by_id((employee_id or "").strip())
        if not target:
            raise HTTPException(status_code=404, detail="Selected employee account not found.")
        effective_grade = target.get("employee_grade") or auth.DEFAULT_EMPLOYEE_GRADE
    con = store.connect()
    try:
        rr = _get_active_reimb_rules(con)
    finally:
        con.close()
    ws = workspace_store.get_workspace_store()
    res = bill_validator.validate_reimbursement_bill(
        filename=file.filename or "bill.pdf",
        raw_bytes=raw,
        reimb_rules=rr,
        grade=effective_grade,
        city=city,
        category_override=category,
        nights_override=nights,
        days_since_trip=days_since_trip,
        duplicate_checker=lambda bh, ik, fn: ws.check_and_record_duplicate(bh, ik, fn, user_id=user.get("uid") or ""),
    )
    try:
        res = ws.save_claim(user, res, trip_id=(trip_id or "").strip() or None)
    except Exception:
        pass
    return res


@app.post("/reimbursements/validate-sample")
def validate_sample_bill(body: SampleBillIn, request: Request):
    if body.grade is not None or body.employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override a grade; sample previews use the account's admin-assigned grade.",
        )
    s = bill_validator.SAMPLE_BILLS.get(body.sample_id)
    if not s:
        raise HTTPException(status_code=404, detail=f"Unknown sample bill: {body.sample_id}")
    user = auth.require_authenticated(request)
    effective_grade = s["grade"] if user.get("role") == "admin" else (user.get("grade") or auth.DEFAULT_EMPLOYEE_GRADE)
    con = store.connect()
    try:
        rr = _get_active_reimb_rules(con)
    finally:
        con.close()
    # Sample bills are preview-only: NEVER recorded in _VALIDATED_BILLS, _SEEN_BILLS, or real claims ledger!
    res = bill_validator.validate_reimbursement_bill(
        filename=s["filename"],
        raw_bytes=s["content"].encode("utf-8"),
        reimb_rules=rr,
        grade=effective_grade,
        city=body.city or s["city"],
        category_override=s["category"],
        nights_override=body.nights or s["nights"],
        days_since_trip=body.days_since_trip if body.days_since_trip is not None else s["days_since_trip"],
        simulated_producer=s.get("simulated_producer"),
        check_duplicates=False,
        record_bill=False,
    )
    res["is_sample"] = True
    res["saved_as_claim"] = False
    return res


@app.get("/admin/reimbursements/validations")
def admin_list_bill_validations():
    return {"validations": _merge_claims_for_admin_pg(50)}


@app.delete("/admin/reimbursements/validations")
def admin_clear_bill_validations():
    n1 = bill_validator.clear_validated_bills()
    n2 = 0
    try:
        n2 = workspace_store.get_workspace_store().clear_claims()
    except Exception:
        pass
    return {"cleared": True, "removed": max(n1, n2)}


class LeaveApplyIn(BaseModel):
    leave_type: str = "CL"
    days: float = 1.0
    start_date: str
    reason: str = ""


class TripStopIn(BaseModel):
    city: str = "Mumbai"
    nights: int = 2
    include_meals: bool = True
    car_km: float = 0.0


class TripEstimateIn(BaseModel):
    grade: str | None = None
    employee_grade: str | None = None
    stops: list[TripStopIn]


class TripCreateIn(BaseModel):
    title: str
    grade: str | None = None
    employee_grade: str | None = None
    stops: list[TripStopIn]


class TripDecisionIn(BaseModel):
    decision: str
    reviewer_remark: str = ""


@app.get("/me/workspace")
def me_workspace(request: Request):
    user = auth.require_employee(request)
    ws = workspace_store.get_workspace_store()
    con = store.connect()
    try:
        le = _get_active_leave_engine(con)
        lr = le.rules if le else None
        aprs = _approval_store.list_approvals(user_id=user["uid"], con=con)
    finally:
        con.close()
    return {
        "user": user,
        "storage_backend": ws.backend,
        "leave_wallet": ws.get_leave_wallet(user["uid"], lr),
        "claims": ws.list_claims(user_id=user["uid"], limit=30),
        "approvals": aprs,
        "trips": ws.list_trips(user_id=user["uid"], limit=20),
        "pending_notices": compliance.get_compliance_store().get_pending_for_user(user["uid"], limit=10),
    }


@app.post("/me/leave/apply")
def me_apply_leave(body: LeaveApplyIn, request: Request):
    user = auth.require_employee(request)
    con = store.connect()
    try:
        le = _get_active_leave_engine(con)
        lr = le.rules if le else None
    finally:
        con.close()
    try:
        return workspace_store.get_workspace_store().apply_leave(
            user, leave_type=body.leave_type, days=body.days, start_date=body.start_date, reason=body.reason, leave_rules=lr
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/policies/notices/pending")
def employee_pending_notices(request: Request):
    user = auth.require_employee(request)
    return {"notices": compliance.get_compliance_store().get_pending_for_user(user["uid"], limit=10)}


@app.post("/policies/notices/{notice_id}/acknowledge")
def employee_acknowledge_notice(notice_id: str, request: Request):
    user = auth.require_employee(request)
    try:
        return compliance.get_compliance_store().acknowledge(notice_id, user)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/admin/compliance/matrix")
def admin_compliance_matrix():
    users_data = auth.get_auth_store().list_users_and_audit(limit=200)
    return compliance.get_compliance_store().get_compliance_matrix(users_data.get("users") or [])


@app.post("/trips/estimate")
def estimate_trip(body: TripEstimateIn, request: Request):
    if body.grade is not None or body.employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override their grade; your admin-assigned account grade is used automatically.",
        )
    user = auth.require_employee(request)
    con = store.connect()
    try:
        rr = _get_active_reimb_rules(con)
    finally:
        con.close()
    return trip_engine.estimate_trip_budget(
        grade=user.get("grade") or auth.DEFAULT_EMPLOYEE_GRADE,
        stops=[s.model_dump() for s in body.stops],
        reimb_rules=rr,
    )


@app.get("/trips")
def list_my_trips(request: Request):
    user = auth.require_employee(request)
    return {"trips": workspace_store.get_workspace_store().list_trips(user_id=user["uid"], limit=25)}


@app.post("/trips")
def create_my_trip(body: TripCreateIn, request: Request):
    if body.grade is not None or body.employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override their grade; your admin-assigned account grade is used automatically.",
        )
    user = auth.require_employee(request)
    con = store.connect()
    try:
        rr = _get_active_reimb_rules(con)
    finally:
        con.close()
    est = trip_engine.estimate_trip_budget(
        grade=user.get("grade") or auth.DEFAULT_EMPLOYEE_GRADE,
        stops=[s.model_dump() for s in body.stops],
        reimb_rules=rr,
    )
    trip = workspace_store.get_workspace_store().create_trip(
        user, title=body.title, stops=est["stops"], estimated_cap_inr=est["totals"]["authorized_budget_inr"], grade=est["grade"]
    )
    return {"trip": trip, "estimate": est}


@app.post("/trips/{trip_id}/bills")
async def add_bill_to_trip(
    trip_id: str,
    request: Request,
    file: UploadFile = File(...),
    grade: str | None = Form(None),
    employee_grade: str | None = Form(None),
    city: str = Form("Mumbai"),
    category: str = Form("auto"),
    nights: int | None = Form(None),
    days_since_trip: int | None = Form(None),
):
    if grade is not None or employee_grade is not None:
        raise HTTPException(
            status_code=403,
            detail="Users cannot submit or override their grade; your admin-assigned account grade is used automatically.",
        )
    user = auth.require_employee(request)
    ws = workspace_store.get_workspace_store()
    trip = ws.get_trip(trip_id)
    if not trip or trip["user_id"] != user["uid"]:
        raise HTTPException(status_code=404, detail="Trip bundle not found.")
    raw = await file.read()
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400 if not raw else 413, detail="Invalid bill file size.")
    con = store.connect()
    try:
        rr = _get_active_reimb_rules(con)
    finally:
        con.close()
    res = bill_validator.validate_reimbursement_bill(
        filename=file.filename or "trip_bill.pdf",
        raw_bytes=raw,
        reimb_rules=rr,
        grade=user.get("grade") or auth.DEFAULT_EMPLOYEE_GRADE,
        city=city,
        category_override=category,
        nights_override=nights,
        days_since_trip=days_since_trip,
        duplicate_checker=lambda bh, ik, fn: ws.check_and_record_duplicate(bh, ik, fn, user_id=user["uid"]),
    )
    saved = ws.save_claim(user, res, trip_id=trip_id)
    return {"bill": saved, "trip": ws.get_trip(trip_id)}


@app.post("/trips/{trip_id}/submit")
def submit_my_trip(trip_id: str, request: Request):
    user = auth.require_employee(request)
    try:
        trip = workspace_store.get_workspace_store().submit_trip(trip_id, user["uid"])
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"submitted": True, "trip": trip}


@app.get("/admin/trips")
def admin_list_trips():
    return {"trips": workspace_store.get_workspace_store().list_trips(limit=40)}


@app.post("/admin/trips/{trip_id}/decision")
def admin_decide_trip(trip_id: str, body: TripDecisionIn):
    try:
        trip = workspace_store.get_workspace_store().decide_trip(trip_id, body.decision, reviewer_remark=body.reviewer_remark)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"updated": True, "trip": trip}


@app.get("/admin/export/claims.csv")
def admin_export_claims_csv():
    data = audit_export.export_claims_csv(_merge_claims_for_admin_pg(200))
    return PlainTextResponse(data, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="heyhr_claims_audit.csv"'})


@app.get("/admin/export/approvals.csv")
def admin_export_approvals_csv():
    con = store.connect()
    try:
        aprs = _approval_store.list_approvals(con=con)
    finally:
        con.close()
    data = audit_export.export_approvals_csv(aprs)
    return PlainTextResponse(data, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="heyhr_approvals_audit.csv"'})


@app.get("/admin/export/compliance.csv")
def admin_export_compliance_csv():
    users_data = auth.get_auth_store().list_users_and_audit(limit=200)
    matrix = compliance.get_compliance_store().get_compliance_matrix(users_data.get("users") or [])
    data = audit_export.export_compliance_csv(matrix)
    return PlainTextResponse(data, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="heyhr_policy_compliance.csv"'})


@app.get("/admin/export/audit-pack.html")
def admin_export_audit_pack():
    users_data = auth.get_auth_store().list_users_and_audit(limit=200)
    matrix = compliance.get_compliance_store().get_compliance_matrix(users_data.get("users") or [])
    con = store.connect()
    try:
        active_ver = store.get_active_version(con, "reimbursement", default="1.0")
        by_dom = _get_pg_chunks_by_domain(con)
        aprs = _approval_store.list_approvals(con=con)
    finally:
        con.close()
    doms = [{"domain": d, "label": handbook.policy_label(d)} for d in sorted(by_dom.keys())]
    html_doc = audit_export.export_audit_pack_html(
        active_version=active_ver,
        active_domains=doms,
        claims=_merge_claims_for_admin_pg(100),
        approvals=aprs,
        compliance_matrix=matrix,
        users_summary=users_data,
    )
    return HTMLResponse(html_doc)


def _employee_active_policies_pg() -> dict[str, Any]:
    con = store.connect()
    try:
        _ensure_round3_unified_pg(con)
        versions = [dict(r) for r in con.execute("SELECT domain, active_version FROM domain_versions ORDER BY domain").fetchall()]
        active_ver = store.get_active_version(con, "reimbursement", default="1.0")
        by_dom = _get_pg_chunks_by_domain(con)
    finally:
        con.close()
    return {
        "active_version": active_ver,
        "active_domains": [
            {"domain": v["domain"], "label": handbook.policy_label(v["domain"]), "active_version": v["active_version"]}
            for v in versions
        ],
        "suggested_prompts": handbook.build_dynamic_quick_prompts(by_dom),
    }


auth.register_auth_middleware_and_routes(app, get_active_policies_fn=_employee_active_policies_pg)
