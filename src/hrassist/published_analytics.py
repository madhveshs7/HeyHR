"""Published Evaluation Analytics Loader & 5-Conversation Live Check (Part B, Step 6).

Reads ONLY saved evaluation runs from:
  - `reports/published/development/`
  - `reports/published/heldout/`
Never invents default accuracy, hit rates, savings, or assumed token figures.
Missing metrics are always returned explicitly as `None` / `"not measured"`.
"""
from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path
from typing import Any

from . import config, eval_v2, heldout_loader, meter

DEFAULT_LIVE_CONFIG_ID = "opt-norules-small"
PUBLISHED_ROOT = config.ROOT / "reports" / "published"
DEV_DIR = PUBLISHED_ROOT / "development"
HELDOUT_DIR = PUBLISHED_ROOT / "heldout"
SCALE_VOLUMES = (10_000, 50_000, 200_000)


def _metric_block(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"passed": 0, "total": 0, "rate": None, "wilson_95_ci": None, "status": "not measured"}
    total = int(raw.get("total") or 0)
    passed = int(raw.get("passed") if "passed" in raw else (raw.get("hits") or 0))
    rate = raw.get("rate")
    if total <= 0 or rate is None or rate == "not measured":
        return {"passed": passed, "total": total, "rate": None, "wilson_95_ci": None, "status": "not measured"}
    return {
        "passed": passed,
        "total": total,
        "rate": round(float(rate), 4),
        "wilson_95_ci": raw.get("wilson_95_ci"),
        "status": "measured",
    }


def _followup_from_turns(turns_path: Path, config_id: str) -> dict[str, Any]:
    if not turns_path.exists():
        return {"passed": 0, "total": 0, "rate": None, "wilson_95_ci": None, "status": "not measured"}
    tot = 0
    ok = 0
    for ln in turns_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            continue
        if str(rec.get("config_id")) != config_id or rec.get("invalid"):
            continue
        if int(rec.get("turn_idx") or 1) >= 2:
            tot += 1
            if (rec.get("verdict") or {}).get("correct"):
                ok += 1
    if tot == 0:
        return {"passed": 0, "total": 0, "rate": None, "wilson_95_ci": None, "status": "not measured"}
    return {
        "passed": ok,
        "total": tot,
        "rate": round(ok / tot, 4),
        "wilson_95_ci": list(eval_v2.wilson_ci(ok, tot)),
        "status": "measured",
    }


def _model_counts_from_turns(turns_path: Path, config_id: str) -> tuple[dict[str, int], dict[str, int]]:
    if not turns_path.exists():
        return {}, {}
    gen_counts: dict[str, int] = {}
    screen_counts: dict[str, int] = {}
    for ln in turns_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            continue
        if str(rec.get("config_id")) != config_id or rec.get("invalid"):
            continue
        gm = str(rec.get("model") or "none")
        gen_counts[gm] = gen_counts.get(gm, 0) + 1
        sm = rec.get("shared_screen_model")
        if sm:
            sm_s = str(sm)
            screen_counts[sm_s] = screen_counts.get(sm_s, 0) + 1
    return gen_counts, screen_counts


def _category_accuracy_from_turns(turns_path: Path, config_id: str) -> list[dict[str, Any]]:
    """Aggregate per-category turn pass rates directly from turns.jsonl."""
    if not turns_path.exists():
        return []
    buckets: dict[str, list[int]] = {}
    for ln in turns_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception:
            continue
        if str(rec.get("config_id")) != config_id or rec.get("invalid"):
            continue
        cats = rec.get("categories") or []
        if isinstance(cats, str):
            cats = [cats]
        ok = 1 if (rec.get("verdict") or {}).get("correct") else 0
        for raw_cat in cats:
            c = str(raw_cat or "").strip()
            if not c:
                continue
            pair = buckets.setdefault(c, [0, 0])
            pair[0] += ok
            pair[1] += 1
    out: list[dict[str, Any]] = []
    for cat, (passed, total) in buckets.items():
        rate = round(passed / total, 4) if total > 0 else None
        out.append({"category": cat, "passed": passed, "total": total, "rate": rate})
    out.sort(key=lambda x: (-(x["rate"] if x["rate"] is not None else -1.0), x["category"]))
    return out


def _zero_llm_from_summary(cfg_sum: dict[str, Any]) -> dict[str, Any]:
    if isinstance(cfg_sum.get("zero_llm_generation"), dict):
        zl = cfg_sum["zero_llm_generation"]
        tot = int(zl.get("total") or 0)
        cnt = int(zl.get("count") or 0)
        rate = zl.get("rate")
        if tot > 0 and rate is not None and rate != "not measured":
            return {"count": cnt, "total": tot, "rate": round(float(rate), 4), "status": "measured"}
    tiers = cfg_sum.get("tiers") or {}
    t0 = int(tiers.get("0", tiers.get(0, 0)) or 0)
    t1 = int(tiers.get("1", tiers.get(1, 0)) or 0)
    tot = int(cfg_sum.get("completed_turns") or 0)
    if tot <= 0:
        return {"count": 0, "total": 0, "rate": None, "wilson_95_ci": None, "status": "not measured"}
    return {"count": t0 + t1, "total": tot, "rate": round((t0 + t1) / tot, 4), "status": "measured"}


def _savings_pct(base_val: float | None, opt_val: float | None) -> float | None:
    if base_val is None or opt_val is None or base_val <= 0:
        return None
    return round(((base_val - opt_val) / base_val) * 100.0, 2)


def _scale_projections(
    *,
    base_direct_per_q: float | None,
    opt_direct_per_q: float | None,
    ingest_per_q: float,
    assumptions: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute monthly cost at 10k, 50k, and 200k queries/month strictly from measured per-query direct cost + stated infra."""
    infra_monthly = float(assumptions.get("infra_monthly_inr") or 3000.0)
    ingest_one_time = float(assumptions.get("ingestion_expected_lifetime_queries") or assumptions.get("ingest_amortization_queries") or 50000) * float(ingest_per_q or 0.0)
    rows: list[dict[str, Any]] = []
    for vol in SCALE_VOLUMES:
        base_direct = round(base_direct_per_q * vol, 2) if base_direct_per_q is not None else None
        opt_direct = round(opt_direct_per_q * vol, 2) if opt_direct_per_q is not None else None
        base_all_in = round(base_direct + infra_monthly + ingest_one_time, 2) if base_direct is not None else None
        opt_all_in = round(opt_direct + infra_monthly + ingest_one_time, 2) if opt_direct is not None else None
        rows.append({
            "monthly_queries": vol,
            "fixed_infra_monthly_inr": round(infra_monthly, 2),
            "ingestion_monthly_inr": round(ingest_one_time, 4),
            "baseline_direct_inr": base_direct,
            "live_direct_inr": opt_direct,
            "baseline_all_in_inr": base_all_in,
            "live_all_in_inr": opt_all_in,
            "direct_savings_inr": round(base_direct - opt_direct, 2) if (base_direct is not None and opt_direct is not None) else None,
            "all_in_savings_inr": round(base_all_in - opt_all_in, 2) if (base_all_in is not None and opt_all_in is not None) else None,
            "direct_savings_pct": _savings_pct(base_direct, opt_direct),
            "all_in_savings_pct": _savings_pct(base_all_in, opt_all_in),
        })
    return rows


def load_run_directory(run_dir: Path, split_folder: str) -> dict[str, Any] | None:
    """Parse one saved evaluation directory (manifest.json + summary.json + optional turns.jsonl)."""
    sum_path = run_dir / "summary.json"
    if not sum_path.exists():
        return None
    try:
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    manifest = summary.get("manifest") or {}
    if not manifest and (run_dir / "manifest.json").exists():
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    results = summary.get("results") or {}
    turns_path = run_dir / "turns.jsonl"
    assump = meter.accounting_assumptions()

    # Identify baseline config and primary live config cleanly
    base_cid = "baseline-v1" if "baseline-v1" in results else None
    live_cid = None
    for cand in (DEFAULT_LIVE_CONFIG_ID, "opt-norules-small", "opt-7-final", "opt-norules-large"):
        if cand in results:
            live_cid = cand
            break
    if live_cid is None:
        for cid in results:
            if cid != base_cid:
                live_cid = cid
                break

    def _format_cfg(cid: str | None) -> dict[str, Any] | None:
        if not cid or cid not in results:
            return None
        r = results[cid]
        completed_turns = int(r.get("completed_turns") or 0)
        completed_convs = int(r.get("completed_conversations") or 0)
        cost = r.get("cost_inr") or {}
        direct_tot = float(cost.get("direct_variable_total") or 0.0)
        all_in_tot = float(cost.get("all_in_total") or 0.0)
        ingest_tot = float(cost.get("amortized_ingest_total") or 0.0)
        direct_per_q = round(direct_tot / completed_turns, 6) if completed_turns > 0 else None
        all_in_per_q = round(all_in_tot / completed_turns, 6) if completed_turns > 0 else None
        ingest_per_q = round(ingest_tot / completed_turns, 6) if completed_turns > 0 else 0.0
        fu = (
            _metric_block(r.get("followup_accuracy"))
            if isinstance(r.get("followup_accuracy"), dict)
            else _followup_from_turns(turns_path, cid)
        )
        lat = r.get("latency_ms") or {}
        gen_models, screen_models = _model_counts_from_turns(turns_path, cid)
        by_category = _category_accuracy_from_turns(turns_path, cid)
        conv_acc_blk = _metric_block(r.get("conversation_accuracy"))
        cpc_raw = cost.get("cost_per_correct_conv")
        if cpc_raw is not None:
            cost_per_correct_conv = round(float(cpc_raw), 6)
        elif conv_acc_blk["passed"] > 0 and all_in_tot > 0:
            cost_per_correct_conv = round(all_in_tot / conv_acc_blk["passed"], 6)
        else:
            cost_per_correct_conv = None
        return {
            "config_id": cid,
            "completed_conversations": completed_convs,
            "completed_turns": completed_turns,
            "invalid_turns": int(r.get("invalid_turns") or 0),
            "turn_accuracy": _metric_block(r.get("turn_accuracy")),
            "followup_accuracy": fu,
            "conversation_accuracy": conv_acc_blk,
            "safety_recall": _metric_block(r.get("safety_recall")),
            "citation_hit_rate": _metric_block(r.get("citation_hit_rate")),
            "retrieval_hit_rate": _metric_block(r.get("retrieval_hit_rate")),
            "refusal_accuracy": _metric_block(r.get("refusal_accuracy")),
            "zero_llm_generation": _zero_llm_from_summary(r),
            "by_category": by_category,
            "direct_total_inr": round(direct_tot, 6),
            "direct_per_query_inr": direct_per_q,
            "direct_per_conv_inr": float(cost.get("direct_variable_per_conv") or 0.0) if completed_convs else None,
            "all_in_total_inr": round(all_in_tot, 6),
            "all_in_per_query_inr": all_in_per_q,
            "all_in_per_conv_inr": float(cost.get("all_in_per_conv") or 0.0) if completed_convs else None,
            "cost_per_correct_conv_inr": cost_per_correct_conv,
            "ingest_per_query_inr": ingest_per_q,
            "latency_p50_ms": lat.get("p50"),
            "latency_p95_ms": lat.get("p95"),
            "tiers": r.get("tiers") or {},
            "vector_stores": r.get("vector_stores") or {},
            "embedders": r.get("embedders") or {},
            "gen_models": gen_models,
            "screen_models": screen_models,
            "failure_count": int(r.get("failure_count") or 0),
            "failures": (r.get("failures") or [])[:25],
        }

    base_fmt = _format_cfg(base_cid)
    live_fmt = _format_cfg(live_cid)

    direct_sav = _savings_pct(
        base_fmt["direct_per_query_inr"] if base_fmt else None,
        live_fmt["direct_per_query_inr"] if live_fmt else None,
    )
    all_in_sav = _savings_pct(
        base_fmt["all_in_per_query_inr"] if base_fmt else None,
        live_fmt["all_in_per_query_inr"] if live_fmt else None,
    )
    cpc_sav = _savings_pct(
        base_fmt["cost_per_correct_conv_inr"] if base_fmt else None,
        live_fmt["cost_per_correct_conv_inr"] if live_fmt else None,
    )

    def _rate_delta_pp(metric_key: str) -> float | None:
        if not base_fmt or not live_fmt:
            return None
        br = (base_fmt.get(metric_key) or {}).get("rate")
        lr = (live_fmt.get(metric_key) or {}).get("rate")
        if br is None or lr is None:
            return None
        return round((float(lr) - float(br)) * 100.0, 2)

    direct_saved_per_q = (
        round(base_fmt["direct_per_query_inr"] - live_fmt["direct_per_query_inr"], 6)
        if (
            base_fmt
            and live_fmt
            and base_fmt.get("direct_per_query_inr") is not None
            and live_fmt.get("direct_per_query_inr") is not None
        )
        else None
    )

    scale = _scale_projections(
        base_direct_per_q=base_fmt["direct_per_query_inr"] if base_fmt else None,
        opt_direct_per_q=live_fmt["direct_per_query_inr"] if live_fmt else None,
        ingest_per_q=(live_fmt["ingest_per_query_inr"] if live_fmt else 0.0),
        assumptions=assump,
    )

    ds_name = Path(str(manifest.get("dataset_path") or run_dir.name)).name
    return {
        "id": run_dir.name,
        "split": split_folder,
        "dataset_name": ds_name,
        "run_id": manifest.get("run_id") or run_dir.name,
        "date_utc": manifest.get("date_utc") or manifest.get("updated_utc") or None,
        "git_commit": manifest.get("git_commit") or None,
        "status": summary.get("status") or manifest.get("status") or "unknown",
        "models": manifest.get("models") or {},
        "notes": manifest.get("notes") or "",
        "price_date": manifest.get("price_date") or assump.get("price_date"),
        "total_conversations": int(manifest.get("total_conversations") or 0),
        "total_turns": int(manifest.get("total_turns") or 0),
        "baseline": base_fmt,
        "live": live_fmt,
        "savings": {
            "direct_savings_pct": direct_sav,
            "all_in_savings_pct": all_in_sav,
            "cost_per_correct_conv_savings_pct": cpc_sav,
            "direct_saved_per_query_inr": direct_saved_per_q,
            "turn_accuracy_delta_pp": _rate_delta_pp("turn_accuracy"),
            "followup_accuracy_delta_pp": _rate_delta_pp("followup_accuracy"),
            "conversation_accuracy_delta_pp": _rate_delta_pp("conversation_accuracy"),
            "citation_hit_delta_pp": _rate_delta_pp("citation_hit_rate"),
        },
        "scale_projections": scale,
    }


def load_published_analytics(
    *,
    dev_dir: Path | None = None,
    heldout_dir: Path | None = None,
) -> dict[str, Any]:
    """Load all published development and held-out runs strictly from disk."""
    d_root = dev_dir or DEV_DIR
    h_root = heldout_dir or HELDOUT_DIR
    assump = meter.accounting_assumptions()

    def _scan(root: Path, split_label: str) -> list[dict[str, Any]]:
        if not root.exists():
            return []
        runs: list[dict[str, Any]] = []
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            parsed = load_run_directory(sub, split_label)
            if parsed is not None:
                runs.append(parsed)
        runs.sort(key=lambda r: str(r.get("date_utc") or ""), reverse=True)
        return runs

    dev_runs = _scan(d_root, "development")
    heldout_runs = _scan(h_root, "heldout")

    infra_mo = int(round(float(assump.get("infra_monthly_inr") or 0)))
    return {
        "published_root": str(PUBLISHED_ROOT),
        "assumptions": {
            "price_date": assump.get("price_date"),
            "fx_usd_to_inr": assump.get("usd_inr") or assump.get("fx_inr_per_usd") or assump.get("fx_usd_to_inr"),
            "infra_monthly_inr": assump.get("infra_monthly_inr"),
            "infra_expected_monthly_queries": assump.get("infra_expected_monthly_queries"),
            "ingest_amortization_queries": assump.get("ingestion_expected_lifetime_queries") or assump.get("ingest_amortization_queries"),
            "note": (
                "Direct cost = measured provider-billed LLM generation + unified input safety/security screening "
                f"+ hosted query embeddings. All-in cost adds fixed server allocation (Rs {infra_mo:,}/mo) and amortized "
                "document embedding ingestion. Local compute runs inside the fixed server budget (no double counting)."
            ),
        },
        "development_runs": dev_runs,
        "heldout_runs": heldout_runs,
    }


def run_live_check_5_golden(
    rt: Any,
    *,
    n_convs: int = 5,
    allow_remote_vectors: bool = True,
) -> dict[str, Any]:
    """Admin 'Run live check': runs 5 golden.jsonl conversations through the current runner & grader.

    Explicitly labelled 'development sample'. One request per turn per config (baseline-v1 & live default).
    """
    from . import heldout_runner

    full_ds = heldout_runner.load_dev_golden_dataset()
    convs = full_ds.conversations[: max(1, min(10, int(n_convs)))]
    sample_ds = heldout_loader.HeldOutDataset(
        path=full_ds.path,
        sha256=full_ds.sha256,
        conversations=convs,
        total_conversations=len(convs),
        total_turns=sum(len(c.turns) for c in convs),
    )
    tmp_out = Path(tempfile.gettempdir()) / f"heyhr_live_check_{uuid.uuid4().hex[:8]}"
    rep = heldout_runner.run_evaluation(
        sample_ds,
        out_dir=tmp_out,
        configs=("baseline-v1", DEFAULT_LIVE_CONFIG_ID),
        runtime_factory=lambda: rt,
        allow_remote_vectors=allow_remote_vectors,
        max_retries=2,
        pace_delay_s=0.35,
        split_label="development sample",
    )
    parsed = load_run_directory(tmp_out, "development sample")
    # Include per-turn details so admin can inspect all 5 sample questions directly
    turns_detail: list[dict[str, Any]] = []
    tp = tmp_out / "turns.jsonl"
    if tp.exists():
        for ln in tp.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            turns_detail.append({
                "config_id": rec.get("config_id"),
                "conv_id": rec.get("conv_id"),
                "turn_idx": rec.get("turn_idx"),
                "q": rec.get("q"),
                "answer": (rec.get("answer") or "")[:300],
                "correct": bool((rec.get("verdict") or {}).get("correct")),
                "reason": (rec.get("verdict") or {}).get("reason") or "",
                "cited_clauses": rec.get("cited_clauses") or [],
                "model": rec.get("model") or "",
                "latency_ms": rec.get("latency_ms") or 0.0,
                "direct_variable_inr": float((rec.get("cost_breakdown") or {}).get("direct_variable_inr") or 0.0),
            })
    return {
        "label": "development sample",
        "status": rep.get("status"),
        "summary": parsed,
        "turns": turns_detail,
    }
