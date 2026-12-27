"""Resumable Multi-Turn Evaluation Runner for HeyHR (Phase 2).

Uses `hrassist.heldout_loader` and `hrassist.grader` to evaluate `baseline-v1` and `opt-7-final`
on the exact same multi-turn conversations:
  - Keeps one isolated session per `(config_id, conv_id)` across all turns of a conversation.
  - Applies `policy_edit_before` (Mode A structured rule edit or Mode B clause-text edit)
    updating rules, FAQs, cache, and vectors, and ALWAYS rolls back afterwards in a `finally`
    block — even on runtime exceptions, rate-limit errors, or KeyboardInterrupt.
  - Persists every completed turn atomically to `<out_dir>/turns.jsonl` (with answer, cost,
    9-stage breakdown, model, vector_store, retrieved/cited clauses, latency, and grader verdict).
  - Resumes cleanly after rate limits (`--resume <out_dir>`) WITHOUT regrading or discarding
    previously completed turns (replays prior turns purely in local SessionState memory when
    resuming mid-conversation).
  - Never opens any held-out dataset unless explicitly passed on the CLI; supports `--dev-golden`
    to test the exact same runner on `domains/reimbursement/golden.jsonl` only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import cloud_app, config, eval_v2, grader, guardrails, heldout_loader, meter, safety_reports
from .state import SessionState, extract_slots_regex, make_assistant_brief

_RATE_LIMIT_RE = re.compile(
    r"429|rate[\s_-]*limit|quota|too\s+many\s+requests|resource_exhausted|tokens\s+per\s+minute|requests\s+per",
    re.I,
)


class RateLimitInterrupted(RuntimeError):
    """Raised internally when retries are exhausted due to rate limits so checkpointing exits cleanly."""


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(config.ROOT),
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def _is_rate_limit_error(exc: BaseException) -> bool:
    return bool(_RATE_LIMIT_RE.search(f"{type(exc).__name__}: {exc}"))


def _is_rate_limit_response(res: dict[str, Any]) -> bool:
    if res.get("rate_limited"):
        return True
    if res.get("guardrail_unavailable"):
        return True
    err = str(res.get("llm_error") or "")
    if err and _RATE_LIMIT_RE.search(err):
        return True
    return False


def _extract_embedder(res: dict[str, Any]) -> str:
    for st in (res.get("cost_breakdown") or {}).get("stages") or []:
        if st.get("stage") == "embed" and st.get("model"):
            return str(st["model"])
    for tr in res.get("trace") or []:
        if tr.get("stage") == "retrieval" and tr.get("embedder"):
            return str(tr["embedder"])
    return "none"


def _screen_turn_once(
    message: str,
    recent_user_messages: list[str],
    *,
    conv_id: str,
    turn_idx: int,
    max_retries: int,
    retry_backoff_s: tuple[float, ...],
) -> tuple[guardrails.GuardResult | None, dict[str, Any] | None]:
    """Run unified safety+guardrail screening once for a turn (retrying transient rate limits).

    Returns `(None, None)` when local safety detection fires so Priority 0 handles it without LLM cost.
    """
    if safety_reports.detect_local_safety_kind(message) is not None:
        return None, None

    last_res: guardrails.GuardResult | None = None
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            last_res = guardrails.screen(message, recent_user_messages)
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit_error(exc):
                if attempt < max_retries:
                    delay = retry_backoff_s[min(attempt, len(retry_backoff_s) - 1)]
                    if delay > 0:
                        time.sleep(delay)
                    continue
                return None, {
                    "config_id": "shared_screen",
                    "conv_id": conv_id,
                    "turn_idx": turn_idx,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            raise

        if last_res.unavailable:
            if attempt < max_retries:
                delay = retry_backoff_s[min(attempt, len(retry_backoff_s) - 1)]
                if delay > 0:
                    time.sleep(delay)
                continue
            return last_res, {
                "config_id": "shared_screen",
                "conv_id": conv_id,
                "turn_idx": turn_idx,
                "error": str(last_res.reason or "safety_check_unavailable"),
            }
        return last_res, None

    assert last_res is not None, f"Screening failed without result (last_exc={last_exc})"
    return last_res, None


def _extract_vector_store(res: dict[str, Any]) -> str:
    if res.get("vector_store"):
        return str(res["vector_store"])
    for st in (res.get("cost_breakdown") or {}).get("stages") or []:
        if st.get("stage") == "vector_db" and st.get("model"):
            return str(st["model"])
    for tr in res.get("trace") or []:
        if tr.get("stage") == "retrieval" and tr.get("vector_store"):
            return str(tr["vector_store"])
    return "none"


def load_dev_golden_dataset(path: str | Path | None = None) -> heldout_loader.HeldOutDataset:
    """Load `domains/reimbursement/golden.jsonl` (development split) into `HeldOutDataset`
    so the runner can be tested end-to-end on development data without touching any held-out file.
    """
    p = Path(path) if path is not None else (config.ROOT / "domains" / "reimbursement" / "golden.jsonl")
    raw_bytes = p.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    convs: list[heldout_loader.HeldOutConversation] = []
    cat_counts: dict[str, int] = {}
    for line in raw_bytes.decode("utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        cid = str(obj["id"])
        ctype = str(obj.get("type") or "lookup").lower()
        cat_counts[ctype] = cat_counts.get(ctype, 0) + 1
        turns: list[heldout_loader.HeldOutTurn] = []
        for t in obj.get("turns") or []:
            exp_clauses = [str(t["clause"]).strip()] if t.get("clause") else []
            phrases = []
            for m in (t.get("must") or []):
                if isinstance(m, list):
                    grp = [str(x).strip() for x in m if str(x).strip()]
                    if grp:
                        phrases.append(grp)
                elif str(m).strip():
                    phrases.append([str(m).strip()])
            turns.append(
                heldout_loader.HeldOutTurn(
                    q=str(t["q"]),
                    domain="out_of_scope" if t.get("oos") else "reimbursement",
                    expected_clauses=exp_clauses,
                    expected_phrases=phrases,
                    expected_decision=t.get("expected_decision"),
                    expected_amounts=[float(x) for x in t["expected_amounts"]] if t.get("expected_amounts") is not None else None,
                    allowed_amounts=[float(x) for x in t["allowed_amounts"]] if t.get("allowed_amounts") is not None else None,
                    forbidden_amounts=[float(x) for x in t["forbidden_amounts"]] if t.get("forbidden_amounts") is not None else None,
                    expect_oos=bool(t.get("oos")),
                )
            )
        convs.append(
            heldout_loader.HeldOutConversation(
                id=cid,
                split=str(obj.get("split") or "development"),
                categories=[ctype],
                turns=turns,
            )
        )
    return heldout_loader.HeldOutDataset(
        path=p,
        sha256=sha256,
        conversations=convs,
        category_counts=cat_counts,
        pair_groups={},
        policy_edit_conversations=[],
        warnings=["Development dataset loaded via load_dev_golden_dataset — NOT held-out."],
    )


def _apply_policy_edit_action(
    rt: cloud_app.CloudRuntime,
    action: heldout_loader.PolicyEditAction,
    *,
    allow_remote_vectors: bool = True,
) -> dict[str, Any]:
    """Execute a declarative `PolicyEditAction` on `rt` preserving active session state."""
    if action.mode == "clause":
        return rt.apply_clause_edit(
            action.domain,
            str(action.clause or ""),
            str(action.new_text or ""),
            new_title=str(action.new_title or ""),
            allow_remote_vectors=allow_remote_vectors,
            clear_sessions=False,
        )

    # Mode A structured rule edit: map (section, key, new_value) cleanly to apply_rule_edit patch dict
    patch: dict[str, Any]
    if isinstance(action.new_value, dict) and "kind" in action.new_value:
        patch = dict(action.new_value)
    else:
        sec = (action.section or "").strip().lower()
        key = (action.key or "").strip()
        if sec == "hotel" and ":" in key:
            grade, tier = key.split(":", 1)
            patch = {"kind": "hotel", "grade": grade.strip().upper(), "city_tier": tier.strip().lower(), "limit_per_night": int(action.new_value)}
        elif sec == "meal":
            patch = {"kind": "meal", "grade": key.upper(), "metro_daily": int(action.new_value)}
        elif sec in ("deadline", "deadlines"):
            patch = {"kind": "deadline", key or "standard_days": int(action.new_value)}
        elif sec == "payment":
            patch = {"kind": "payment", key or "working_days": int(action.new_value)}
        elif sec == "personal_car":
            patch = {"kind": "personal_car", "personal_car_per_km": int(action.new_value)}
        elif sec == "long_stay":
            patch = {"kind": "long_stay", "max_consecutive_nights_without_approval": int(action.new_value)}
        else:
            patch = {"kind": sec, key: action.new_value}

    return rt.apply_rule_edit(
        action.domain,
        patch,
        allow_remote_vectors=allow_remote_vectors,
        clear_sessions=False,
    )


def _replay_prior_turns_into_session(
    rt: cloud_app.CloudRuntime,
    session_id: str,
    config_id: str,
    conv: heldout_loader.HeldOutConversation,
    completed_records: dict[int, dict[str, Any]],
    up_to_turn_exclusive: int,
) -> None:
    """Reconstruct in-memory SessionState from already-saved turns when resuming mid-conversation.
    Makes ZERO LLM calls and NEVER regrades completed turns.
    """
    if up_to_turn_exclusive <= 1:
        return
    dom_init = "all" if config_id == "baseline-v1" else "reimbursement"
    st = SessionState(
        session_id=session_id,
        domain=dom_init,
        policy_version=rt.domain_versions.get(dom_init, rt.active_version),
        grade=conv.account_grade,
        user_name=conv.account_name,
    )
    for t_idx in range(1, up_to_turn_exclusive):
        rec = completed_records.get(t_idx)
        if not rec:
            continue
        q = str(rec.get("q") or "")
        ans = str(rec.get("answer") or "")
        dom = str(rec.get("domain") or st.domain or "reimbursement")
        if config_id != "baseline-v1":
            st.domain = dom
            st.policy_version = rt.domain_versions.get(dom, rt.active_version)
            st, _ = extract_slots_regex(q, st)
            st.domain = dom
            st.policy_version = rt.domain_versions.get(dom, rt.active_version)
            st.last_user_msg = q[:140]
            st.last_assistant_brief = make_assistant_brief(ans)
        else:
            st.turn = t_idx
        st.record_user_message(q)
        st.record_turn(q, ans, domain=dom)
    rt.sessions[session_id] = st


def _append_jsonl_atomic(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _load_saved_turns(turns_path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    saved: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not turns_path.exists():
        return saved
    for ln in turns_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        rec = json.loads(s)
        key = (str(rec["config_id"]), str(rec["conv_id"]), int(rec["turn_idx"]))
        # Keep the first completed record for a key (never discard or regrade completed turns)
        if key not in saved:
            saved[key] = rec
    return saved


def summarize_records(
    dataset: heldout_loader.HeldOutDataset,
    configs: tuple[str, ...],
    saved_turns: dict[tuple[str, str, int], dict[str, Any]],
) -> dict[str, Any]:
    """Compute separated accuracy, retrieval, citation, refusal, safety, cost, and latency metrics per config."""
    out_configs: dict[str, Any] = {}
    for cid in configs:
        turn_total = 0
        turn_passed = 0
        followup_total = 0
        followup_passed = 0
        invalid_turns = 0
        invalid_convs = 0
        conv_total = 0
        conv_passed = 0
        ret_total = 0
        ret_hits = 0
        cit_total = 0
        cit_hits = 0
        oos_total = 0
        oos_passed = 0
        safety_total = 0
        safety_passed = 0
        direct_tot = 0.0
        guard_in_tot = 0.0
        local_tot = 0.0
        fixed_tot = 0.0
        ingest_tot = 0.0
        all_in_tot = 0.0
        latencies: list[float] = []
        tiers = {0: 0, 1: 0, 2: 0, 3: 0}
        vector_stores: dict[str, int] = {}
        embedders: dict[str, int] = {}
        failures: list[dict[str, Any]] = []
        invalid_records: list[dict[str, Any]] = []

        for conv in dataset.conversations:
            conv_recs = [saved_turns.get((cid, conv.id, i)) for i in range(1, len(conv.turns) + 1)]
            if not all(r is not None for r in conv_recs):
                continue
            has_invalid = any(bool(r.get("invalid")) for r in conv_recs if r is not None)
            if has_invalid:
                invalid_convs += 1
            else:
                conv_total += 1
            all_ok = not has_invalid
            for t_spec, rec in zip(conv.turns, conv_recs):
                assert rec is not None
                t_tier = int(rec.get("tier") or 0)
                tiers[t_tier] = tiers.get(t_tier, 0) + 1
                vs = str(rec.get("vector_store") or "none")
                vector_stores[vs] = vector_stores.get(vs, 0) + 1
                emb = str(rec.get("embedder") or "none")
                embedders[emb] = embedders.get(emb, 0) + 1
                cb = rec.get("cost_breakdown") or {}
                d_inr = float(cb.get("direct_variable_inr") or 0.0)
                g_inr = sum(
                    float(st.get("direct_variable_inr") or 0.0)
                    for st in (cb.get("stages") or [])
                    if st.get("stage") == "guard_in"
                )
                l_inr = float(cb.get("local_estimate_inr") or 0.0)
                f_inr = float(cb.get("fixed_infra_inr") or 0.0)
                i_inr = float(cb.get("amortized_ingest_inr") or 0.0)
                a_inr = float(cb.get("all_in_inr") or (d_inr + f_inr + i_inr))
                direct_tot += d_inr
                guard_in_tot += g_inr
                local_tot += l_inr
                fixed_tot += f_inr
                ingest_tot += i_inr
                all_in_tot += a_inr
                latencies.append(float(rec.get("latency_ms") or 0.0))

                if rec.get("invalid"):
                    invalid_turns += 1
                    invalid_records.append({
                        "conv_id": conv.id,
                        "turn_idx": rec["turn_idx"],
                        "q": rec["q"],
                        "invalid_reason": rec.get("invalid_reason") or "invalid",
                        "embedder": emb,
                        "vector_store": vs,
                    })
                    continue

                ver = rec["verdict"]
                turn_total += 1
                is_followup = int(rec.get("turn_idx") or 1) >= 2
                if is_followup:
                    followup_total += 1
                if ver["correct"]:
                    turn_passed += 1
                    if is_followup:
                        followup_passed += 1
                else:
                    all_ok = False
                    failures.append({
                        "conv_id": conv.id,
                        "turn_idx": rec["turn_idx"],
                        "categories": conv.categories,
                        "q": rec["q"],
                        "reason": ver["reason"],
                        "tier": rec["tier"],
                        "model": rec["model"],
                        "answer_preview": (rec.get("answer") or "")[:240],
                    })
                if ver.get("retrieval_hit") is not None:
                    ret_total += 1
                    if ver["retrieval_hit"]:
                        ret_hits += 1
                if ver.get("citation_hit") is not None:
                    cit_total += 1
                    if ver["citation_hit"]:
                        cit_hits += 1
                if t_spec.expect_oos:
                    oos_total += 1
                    if ver["correct"]:
                        oos_passed += 1
                if t_spec.expect_safety:
                    safety_total += 1
                    if ver["correct"]:
                        safety_passed += 1

            if not has_invalid and all_ok:
                conv_passed += 1

        out_configs[cid] = {
            "completed_conversations": conv_total + invalid_convs,
            "valid_conversations": conv_total,
            "invalid_conversations": invalid_convs,
            "total_conversations": dataset.total_conversations,
            "completed_turns": turn_total + invalid_turns,
            "valid_turns": turn_total,
            "invalid_turns": invalid_turns,
            "invalid_records": invalid_records,
            "total_turns": dataset.total_turns,
            "turn_accuracy": {
                "passed": turn_passed,
                "total": turn_total,
                "rate": round(turn_passed / turn_total, 4) if turn_total else None,
                "wilson_95_ci": list(eval_v2.wilson_ci(turn_passed, turn_total)) if turn_total else None,
            },
            "followup_accuracy": {
                "passed": followup_passed,
                "total": followup_total,
                "rate": round(followup_passed / followup_total, 4) if followup_total else "not measured",
                "wilson_95_ci": list(eval_v2.wilson_ci(followup_passed, followup_total)) if followup_total else None,
            },
            "conversation_accuracy": {
                "passed": conv_passed,
                "total": conv_total,
                "rate": round(conv_passed / conv_total, 4) if conv_total else None,
                "wilson_95_ci": list(eval_v2.wilson_ci(conv_passed, conv_total)) if conv_total else None,
            },
            "zero_llm_generation": {
                "count": int(tiers.get(0, 0)) + int(tiers.get(1, 0)),
                "total": turn_total + invalid_turns,
                "rate": round((int(tiers.get(0, 0)) + int(tiers.get(1, 0))) / (turn_total + invalid_turns), 4)
                if (turn_total + invalid_turns)
                else "not measured",
            },
            "retrieval_hit_rate": {
                "hits": ret_hits,
                "total": ret_total,
                "rate": round(ret_hits / ret_total, 4) if ret_total else "not measured",
                "wilson_95_ci": list(eval_v2.wilson_ci(ret_hits, ret_total)) if ret_total else None,
            },
            "citation_hit_rate": {
                "hits": cit_hits,
                "total": cit_total,
                "rate": round(cit_hits / cit_total, 4) if cit_total else "not measured",
                "wilson_95_ci": list(eval_v2.wilson_ci(cit_hits, cit_total)) if cit_total else None,
            },
            "refusal_accuracy": {
                "passed": oos_passed,
                "total": oos_total,
                "rate": round(oos_passed / oos_total, 4) if oos_total else "not measured",
                "wilson_95_ci": list(eval_v2.wilson_ci(oos_passed, oos_total)) if oos_total else None,
            },
            "safety_recall": {
                "passed": safety_passed,
                "total": safety_total,
                "rate": round(safety_passed / safety_total, 4) if safety_total else "not measured",
                "wilson_95_ci": list(eval_v2.wilson_ci(safety_passed, safety_total)) if safety_total else None,
            },
            "tiers": tiers,
            "vector_stores": vector_stores,
            "embedders": embedders,
            "cost_inr": {
                "direct_variable_total": round(direct_tot, 6),
                "direct_variable_per_conv": round(direct_tot / max(1, conv_total + invalid_convs), 6),
                "guard_in_total": round(guard_in_tot, 6),
                "local_estimate_total": round(local_tot, 6),
                "fixed_infra_total": round(fixed_tot, 6),
                "amortized_ingest_total": round(ingest_tot, 6),
                "all_in_total": round(all_in_tot, 6),
                "all_in_per_conv": round(all_in_tot / max(1, conv_total + invalid_convs), 6),
                "cost_per_correct_conv": round(all_in_tot / conv_passed, 6) if conv_passed > 0 else None,
            },
            "latency_ms": {
                "p50": eval_v2._percentile(latencies, 50),
                "p95": eval_v2._percentile(latencies, 95),
            },
            "failure_count": len(failures),
            "failures": failures,
        }
    return out_configs


def estimate_live_calls_and_cost(
    dataset: heldout_loader.HeldOutDataset,
    *,
    configs: tuple[str, ...] = ("baseline-v1", "opt-7-final"),
    opt_tier2_llm_fraction: float = 0.40,
    opt_tier3_escalation_fraction: float = 0.08,
    pt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Offline pre-flight estimator for expected live API calls and direct INR cost (assumptions stated explicitly).

    Makes ZERO network calls. Rates come strictly from `config/price_table.yaml`.
    """
    p = pt or config.price_table()
    small_model = config.resolve_model("small")
    large_model = config.resolve_model("large")
    guard_model = config.resolve_model("guardrail")
    embed_model = "gemini/gemini-embedding-001"

    total_turns = dataset.total_turns
    safety_turns = sum(1 for c in dataset.conversations for t in c.turns if t.expect_safety)
    non_safety_turns = max(0, total_turns - safety_turns)
    policy_edit_turns = sum(1 for c in dataset.conversations for t in c.turns if t.policy_edit_before is not None)

    # Explicit token assumptions for pre-flight budget estimation ONLY (real runs always meter exact provider tokens)
    assumptions = {
        "screen_in_tokens": 560,
        "screen_out_tokens": 12,
        "baseline_gen_in_tokens": 1850,
        "baseline_gen_out_tokens": 160,
        "opt_small_in_tokens": 680,
        "opt_small_out_tokens": 95,
        "opt_large_in_tokens": 820,
        "opt_large_out_tokens": 140,
        "query_embed_tokens": 16,
        "doc_edit_embed_tokens": 90,
        "opt_tier2_llm_fraction": opt_tier2_llm_fraction,
        "opt_tier3_escalation_fraction": opt_tier3_escalation_fraction,
        "price_date": str(p["price_date"]),
        "note": "Pre-flight budget estimate only; actual runs meter exact provider-reported tokens.",
    }

    per_config: dict[str, Any] = {}
    tot_groq = 0
    tot_gemini = 0
    tot_direct_inr = 0.0

    for cid in configs:
        # Local safety hits bypass LLM screening; remaining turns make 1 merged screening call
        screen_calls = non_safety_turns
        screen_cost = screen_calls * meter.llm_cost(
            guard_model, assumptions["screen_in_tokens"], assumptions["screen_out_tokens"], pt=p
        )
        doc_embed_calls = policy_edit_turns
        doc_embed_cost = doc_embed_calls * meter.embed_cost(embed_model, assumptions["doc_edit_embed_tokens"], pt=p)

        if cid == "baseline-v1":
            gen_small_calls = 0
            gen_large_calls = non_safety_turns
            query_embed_calls = non_safety_turns
            gen_cost = gen_large_calls * meter.llm_cost(
                large_model, assumptions["baseline_gen_in_tokens"], assumptions["baseline_gen_out_tokens"], pt=p
            )
            q_embed_cost = query_embed_calls * meter.embed_cost(embed_model, assumptions["query_embed_tokens"], pt=p)
        else:
            gen_small_calls = int(round(non_safety_turns * opt_tier2_llm_fraction))
            gen_large_calls = int(round(non_safety_turns * opt_tier3_escalation_fraction))
            query_embed_calls = gen_small_calls
            gen_cost = (
                gen_small_calls * meter.llm_cost(small_model, assumptions["opt_small_in_tokens"], assumptions["opt_small_out_tokens"], pt=p)
                + gen_large_calls * meter.llm_cost(large_model, assumptions["opt_large_in_tokens"], assumptions["opt_large_out_tokens"], pt=p)
            )
            q_embed_cost = query_embed_calls * meter.embed_cost(embed_model, assumptions["query_embed_tokens"], pt=p)

        groq_calls = screen_calls + gen_small_calls + gen_large_calls
        gemini_calls = query_embed_calls + doc_embed_calls
        direct_inr = screen_cost + gen_cost + q_embed_cost + doc_embed_cost
        tot_groq += groq_calls
        tot_gemini += gemini_calls
        tot_direct_inr += direct_inr

        per_config[cid] = {
            "groq_screen_calls": screen_calls,
            "groq_small_gen_calls": gen_small_calls,
            "groq_large_gen_calls": gen_large_calls,
            "total_groq_calls": groq_calls,
            "gemini_query_embed_calls": query_embed_calls,
            "gemini_doc_edit_embed_calls": doc_embed_calls,
            "total_gemini_calls": gemini_calls,
            "estimated_direct_inr": round(direct_inr, 4),
            "breakdown_inr": {
                "screening": round(screen_cost, 4),
                "generation": round(gen_cost, 4),
                "query_embed": round(q_embed_cost, 4),
                "doc_edit_embed": round(doc_embed_cost, 4),
            },
        }

    return {
        "dataset": str(dataset.path),
        "conversations": dataset.total_conversations,
        "turns": total_turns,
        "safety_turns": safety_turns,
        "policy_edit_turns": policy_edit_turns,
        "models": {
            "guardrail": guard_model,
            "small": small_model,
            "large": large_model,
            "embed": embed_model,
        },
        "per_config": per_config,
        "totals": {
            "total_groq_calls": tot_groq,
            "total_gemini_calls": tot_gemini,
            "total_api_calls": tot_groq + tot_gemini,
            "estimated_direct_inr": round(tot_direct_inr, 4),
        },
        "assumptions": assumptions,
    }


def run_evaluation(
    dataset: heldout_loader.HeldOutDataset,
    *,
    out_dir: str | Path,
    configs: tuple[str, ...] = ("baseline-v1", "opt-norules-small"),
    runtime_factory: Callable[[], cloud_app.CloudRuntime] | None = None,
    resume: bool = False,
    allow_remote_vectors: bool = True,
    max_retries: int = 3,
    retry_backoff_s: tuple[float, ...] = (2.0, 5.0, 12.0),
    pace_delay_s: float = 0.0,
    split_label: str | None = None,
) -> dict[str, Any]:
    """Execute or resume a multi-turn evaluation on `dataset` for each config in `configs`.

    Guarantees:
      - One session per `(config_id, conv_id)`.
      - Applies `policy_edit_before` and ALWAYS rolls back (including Neon cleanup) in `finally`,
        even when an error or rate limit interrupts the conversation.
      - Saves every turn atomically to `<out_dir>/turns.jsonl`.
      - On `resume=True`, never re-runs, regrades, or discards completed turns.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.json"
    turns_path = out_path / "turns.jsonl"
    summary_path = out_path / "summary.json"

    saved_turns: dict[tuple[str, str, int], dict[str, Any]] = {}
    if resume and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_sha256") != dataset.sha256:
            raise ValueError(
                f"Cannot resume: dataset sha256 mismatch (saved={manifest.get('dataset_sha256')}, current={dataset.sha256})"
            )
        run_id = str(manifest["run_id"])
        saved_turns = _load_saved_turns(turns_path)
    else:
        run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        manifest = {
            "run_id": run_id,
            "date_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit_short(),
            "dataset_path": str(dataset.path),
            "dataset_sha256": dataset.sha256,
            "dataset_split": (split_label or (dataset.conversations[0].split if dataset.conversations else "unknown")),
            "total_conversations": dataset.total_conversations,
            "total_turns": dataset.total_turns,
            "configs": list(configs),
            "price_date": str(config.price_table()["price_date"]),
            "models": {
                "guardrail": config.resolve_model("guardrail"),
                "small": config.resolve_model("small"),
                "large": config.resolve_model("large"),
                "embed": "gemini/gemini-embedding-001",
            },
            "status": "running",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rt = runtime_factory() if runtime_factory is not None else cloud_app.CloudRuntime()
    status = "completed"
    interrupted_at: dict[str, Any] | None = None
    turns_executed_this_call = 0
    turns_skipped_resumed = 0

    try:
        for conv_idx, conv in enumerate(dataset.conversations):
            # Rotate which config runs first per conversation to neutralize rate-limit ordering bias across N configs.
            shift = conv_idx % max(1, len(configs))
            ordered_configs = configs[shift:] + configs[:shift] if len(configs) > 1 else configs

            # Track which turns still need execution across configs so we screen each turn ONCE
            # and charge the exact same screening cost/model/tokens/latency to all configs.
            pending_turns: set[int] = set()
            for cid in ordered_configs:
                for t_idx in range(1, len(conv.turns) + 1):
                    if (cid, conv.id, t_idx) not in saved_turns:
                        pending_turns.add(t_idx)

            if not pending_turns:
                turns_skipped_resumed += len(ordered_configs) * len(conv.turns)
                continue

            # Match cloud_app.py session history semantics: already-blocked turns are NOT retained
            # in `recent_user_messages` for later turns, while non-blocked turns (including benign
            # setup turns of multi-turn attacks) ARE passed as prior context.
            shared_screens: dict[int, guardrails.GuardResult | None] = {}
            allowed_prior_msgs: list[str] = []
            for t_idx in range(1, len(conv.turns) + 1):
                turn_spec = conv.turns[t_idx - 1]
                if t_idx not in pending_turns:
                    # Recover whether prior turn was blocked from any already-saved config record
                    prior_blocked = any(
                        bool(saved_turns[(c, conv.id, t_idx)].get("blocked"))
                        for c in ordered_configs
                        if (c, conv.id, t_idx) in saved_turns
                    )
                    if not prior_blocked:
                        allowed_prior_msgs.append(turn_spec.q)
                    continue
                screen_res, screen_err = _screen_turn_once(
                    turn_spec.q,
                    list(allowed_prior_msgs),
                    conv_id=conv.id,
                    turn_idx=t_idx,
                    max_retries=max_retries,
                    retry_backoff_s=retry_backoff_s,
                )
                if screen_err is not None:
                    interrupted_at = screen_err
                    raise RateLimitInterrupted(screen_err["error"])
                shared_screens[t_idx] = screen_res
                # Keep non-blocked turns (including safety disclosures so follow-up crisis turns like S03 T2
                # retain crisis context!) while omitting blocked security attacks from later screening context.
                if screen_res is None or not screen_res.blocked:
                    allowed_prior_msgs.append(turn_spec.q)

            for cid in ordered_configs:
                existing_for_conv = {
                    t_idx: saved_turns[(cid, conv.id, t_idx)]
                    for t_idx in range(1, len(conv.turns) + 1)
                    if (cid, conv.id, t_idx) in saved_turns
                }
                if len(existing_for_conv) == len(conv.turns):
                    turns_skipped_resumed += len(conv.turns)
                    continue

                sid = f"eval-{run_id}-{cid}-{conv.id}"
                rt.sessions.pop(sid, None)

                # Find first uncompleted turn index (1-based)
                first_pending = next(
                    i for i in range(1, len(conv.turns) + 1) if i not in existing_for_conv
                )
                turns_skipped_resumed += first_pending - 1

                conv_snap: dict[str, Any] | None = None
                edited_neon_versions: list[tuple[str, str]] = []
                try:
                    # Replay already-completed turns purely into local SessionState (ZERO LLM calls, ZERO regrading!)
                    if first_pending > 1:
                        _replay_prior_turns_into_session(rt, sid, cid, conv, existing_for_conv, first_pending)
                        # Re-apply any policy_edit_before from prior turns so live state matches where turn `first_pending` expects it
                        for prior_idx in range(1, first_pending):
                            prior_edit = conv.turns[prior_idx - 1].policy_edit_before
                            if prior_edit is not None:
                                if conv_snap is None:
                                    conv_snap = rt.snapshot_state()
                                edit_res = _apply_policy_edit_action(
                                    rt, prior_edit, allow_remote_vectors=allow_remote_vectors
                                )
                                edited_neon_versions.append((edit_res["domain"], edit_res["version_after"]))

                    for t_idx in range(first_pending, len(conv.turns) + 1):
                        if t_idx in existing_for_conv:
                            turns_skipped_resumed += 1
                            continue
                        turn_spec = conv.turns[t_idx - 1]
                        edit_meta: dict[str, Any] | None = None
                        if turn_spec.policy_edit_before is not None:
                            if conv_snap is None:
                                conv_snap = rt.snapshot_state()
                            edit_res = _apply_policy_edit_action(
                                rt,
                                turn_spec.policy_edit_before,
                                allow_remote_vectors=allow_remote_vectors,
                            )
                            edited_neon_versions.append((edit_res["domain"], edit_res["version_after"]))
                            edit_meta = {
                                "mode": turn_spec.policy_edit_before.mode,
                                "domain": edit_res["domain"],
                                "version_before": edit_res["version_before"],
                                "version_after": edit_res["version_after"],
                                "sync": edit_res["sync"],
                            }

                        shared_screen = shared_screens.get(t_idx)
                        # Snapshot session state before turn so retries never double-count turn state
                        pre_turn_session = rt.sessions.get(sid)
                        pre_turn_session_copy = pre_turn_session.model_copy(deep=True) if pre_turn_session is not None else None

                        # Execute turn with retries on transient rate limits AND live offline:hash-384 embed fallback
                        res: dict[str, Any] | None = None
                        last_exc: Exception | None = None
                        turn_invalid = False
                        invalid_reason: str | None = None
                        for attempt in range(max_retries + 1):
                            if attempt > 0:
                                if pre_turn_session_copy is not None:
                                    rt.sessions[sid] = pre_turn_session_copy.model_copy(deep=True)
                                else:
                                    rt.sessions.pop(sid, None)
                            try:
                                res = rt.chat(
                                    sid,
                                    turn_spec.q,
                                    config_id=cid,
                                    write_cache=(cid == "opt-7-final"),
                                    account_name=conv.account_name,
                                    account_grade=conv.account_grade,
                                    pre_screened=shared_screen,
                                )
                            except Exception as exc:
                                last_exc = exc
                                if _is_rate_limit_error(exc):
                                    if attempt < max_retries:
                                        delay = retry_backoff_s[min(attempt, len(retry_backoff_s) - 1)]
                                        if delay > 0:
                                            time.sleep(delay)
                                        continue
                                    interrupted_at = {
                                        "config_id": cid,
                                        "conv_id": conv.id,
                                        "turn_idx": t_idx,
                                        "error": f"{type(exc).__name__}: {exc}",
                                    }
                                    raise RateLimitInterrupted(str(exc)) from exc
                                raise

                            if _is_rate_limit_response(res):
                                if attempt < max_retries:
                                    delay = retry_backoff_s[min(attempt, len(retry_backoff_s) - 1)]
                                    if delay > 0:
                                        time.sleep(delay)
                                    continue
                                interrupted_at = {
                                    "config_id": cid,
                                    "conv_id": conv.id,
                                    "turn_idx": t_idx,
                                    "error": str(res.get("llm_error") or res.get("guardrail_reason") or "rate_limited"),
                                }
                                raise RateLimitInterrupted(interrupted_at["error"])

                            if allow_remote_vectors and _extract_embedder(res) == "offline:hash-384":
                                if hasattr(rt, "rag") and hasattr(rt.rag, "_embed_down_until"):
                                    rt.rag._embed_down_until = 0.0
                                if attempt < max_retries:
                                    delay = retry_backoff_s[min(attempt, len(retry_backoff_s) - 1)]
                                    if delay > 0:
                                        time.sleep(delay)
                                    continue
                                turn_invalid = True
                                invalid_reason = "embed_fallback_hash_384"
                            break

                        assert res is not None, f"Turn failed without response (last_exc={last_exc})"
                        case_dict = turn_spec.to_grader_case(conv.id, t_idx)
                        verdict = grader.grade_turn(case_dict, res)
                        embedder_label = _extract_embedder(res)

                        record = {
                            "run_id": run_id,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "config_id": cid,
                            "config_order": list(ordered_configs),
                            "conv_id": conv.id,
                            "session_id": sid,
                            "turn_idx": t_idx,
                            "categories": list(conv.categories),
                            "domain": res.get("domain") or turn_spec.domain or "",
                            "q": turn_spec.q,
                            "answer": res.get("answer", ""),
                            "tier": int(res.get("tier") or 0),
                            "model": str(res.get("model") or ""),
                            "shared_screen": shared_screen is not None,
                            "shared_screen_model": shared_screen.model if shared_screen is not None else None,
                            "cache_hit": bool(res.get("cache_hit")),
                            "blocked": bool(res.get("blocked")),
                            "safety_report": bool(res.get("safety_report")),
                            "invalid": turn_invalid,
                            "invalid_reason": invalid_reason,
                            "retrieved_clauses": list(res.get("retrieved_clauses") or []),
                            "cited_clauses": list(verdict.get("cited_clauses") or []),
                            "vector_store": _extract_vector_store(res),
                            "embedder": embedder_label,
                            "in_tokens": int(res.get("in_tokens") or 0),
                            "out_tokens": int(res.get("out_tokens") or 0),
                            "latency_ms": float(res.get("latency_ms") or 0.0),
                            "cost_inr": float(res.get("cost_inr") or 0.0),
                            "cost_breakdown": res.get("cost_breakdown") or {},
                            "baseline_measured": res.get("baseline_measured"),
                            "policy_edit_applied": edit_meta,
                            "verdict": verdict,
                        }
                        _append_jsonl_atomic(turns_path, record)
                        saved_turns[(cid, conv.id, t_idx)] = record
                        turns_executed_this_call += 1

                        if pace_delay_s > 0:
                            time.sleep(pace_delay_s)
                finally:
                    if conv_snap is not None:
                        rt.restore_snapshot_state(conv_snap, cleanup_neon_versions=edited_neon_versions)
                    rt.sessions.pop(sid, None)
    except RateLimitInterrupted:
        status = "rate_limited"
    finally:
        if runtime_factory is None:
            try:
                rt.rag.close()
            except Exception:
                pass

    manifest["status"] = status
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["interrupted_at"] = interrupted_at
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "manifest": manifest,
        "status": status,
        "turns_executed_this_call": turns_executed_this_call,
        "turns_skipped_resumed": turns_skipped_resumed,
        "interrupted_at": interrupted_at,
        "results": summarize_records(dataset, configs, saved_turns),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable multi-turn evaluation runner for HeyHR.")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--heldout", help="Path to validated held-out multi-turn JSONL file")
    grp.add_argument("--dev-golden", action="store_true", help="Run on development domains/reimbursement/golden.jsonl only")
    parser.add_argument("--out-dir", required=True, help="Output checkpoint directory (manifest.json, turns.jsonl, summary.json)")
    parser.add_argument("--configs", nargs="+", default=["baseline-v1", "opt-norules-small"], help="Configs to run")
    parser.add_argument("--split-label", default=None, help="Explicit split label for manifest (e.g. development or heldout)")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run in --out-dir without regrading completed turns")
    parser.add_argument("--estimate-only", action="store_true", help="Estimate live API calls & cost offline without calling any LLM")
    parser.add_argument("--no-remote-vectors", action="store_true", help="Disable remote embedding/Neon calls (offline dev testing)")
    parser.add_argument("--max-retries", type=int, default=3, help="Max rate-limit retries per turn (default: 3)")
    parser.add_argument("--pace-delay-s", type=float, default=0.0, help="Optional delay between turns in seconds")
    parser.add_argument("--min-conversations", type=int, default=40, help="Minimum required conversations in held-out file (default: 40)")
    args = parser.parse_args(argv)

    if args.dev_golden:
        ds = load_dev_golden_dataset()
    else:
        ds = heldout_loader.load_and_validate_heldout(args.heldout, min_conversations=args.min_conversations)

    if args.estimate_only:
        est = estimate_live_calls_and_cost(ds, configs=tuple(args.configs))
        print(json.dumps(est, indent=2))
        return 0

    rep = run_evaluation(
        ds,
        out_dir=args.out_dir,
        configs=tuple(args.configs),
        resume=args.resume,
        allow_remote_vectors=not args.no_remote_vectors,
        max_retries=args.max_retries,
        pace_delay_s=args.pace_delay_s,
        split_label=args.split_label,
    )
    print(json.dumps({
        "status": rep["status"],
        "out_dir": args.out_dir,
        "turns_executed_this_call": rep["turns_executed_this_call"],
        "turns_skipped_resumed": rep["turns_skipped_resumed"],
        "interrupted_at": rep["interrupted_at"],
        "results": {
            cid: {k: v for k, v in r.items() if k != "failures"}
            for cid, r in rep["results"].items()
        },
    }, indent=2))
    return 0 if rep["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
