"""Run the Balanced Live Head-to-Head Benchmark (Track 1: 50 Real-World Non-Rule RAG + Track 2: Dynamic Math)
against real Groq & Google APIs, executing BOTH `opt-7-final` and `baseline-v1` live with ZERO hardcoded
baseline token assumptions and ZERO assumed 220/50 Tier-2 fallbacks.

Persists results to `reports/benchmark_v2_200.json`, `reports/QUALITY_REPORT.md`, `reports/summary.md`,
and regenerates `pareto.png`, `cost_vs_volume.png`, and `breakeven.png` strictly from measured runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from hrassist import cloud_app, config, eval_v2, guardrails, meter, safety_reports  # noqa: E402

REPORTS_DIR = config.ROOT / "reports"
OUT_JSON = REPORTS_DIR / "benchmark_v2_200.json"


def _write_reports(payload: dict[str, Any]) -> None:
    tracks = payload.get("tracks") or {}
    t1 = tracks.get("real_world_rag") or {}
    t2 = tracks.get("dynamic_policy_math") or {}
    runs = payload.get("eval_runs") or []
    base = next((r for r in runs if r["config_id"] == "baseline-v1"), None)
    opt = next((r for r in runs if r["config_id"] == "opt-7-final"), runs[-1] if runs else {})
    vs = opt.get("vs_baseline") or {}
    assump = payload.get("assumptions") or meter.accounting_assumptions()
    rag_st = payload.get("rag_pipeline") or {}
    n = payload.get("total_cases", 0)
    ci = payload.get("wilson_95_ci_pct", [0.0, 0.0])
    basis = payload.get("measurement_basis", "unknown")
    bmode = payload.get("baseline_mode", "unknown")

    base_var = float(base["variable_cost_per_conv_inr"]) if base else 0.0
    opt_var = float(opt.get("variable_cost_per_conv_inr", 0.0))
    base_all = float(base["cost_per_conv_inr"]) if base else 0.0
    opt_all = float(opt.get("cost_per_conv_inr", 0.0))
    base_acc = float(base["accuracy"]) * 100.0 if base else 0.0
    opt_acc = float(opt.get("accuracy", 0.0)) * 100.0
    dir_sav = float(vs.get("direct_variable_savings_pct", 0.0))
    all_sav = float(vs.get("all_in_savings_pct", 0.0))

    t1_base = t1.get("baseline") or {}
    t2_base = t2.get("baseline") or {}

    summary_lines = [
        f"# {payload.get('benchmark_name', 'Balanced Live Benchmark')} (price date: `{payload.get('price_date')}`)",
        "",
        f"- **Measurement Basis:** `{basis}` · **Baseline Execution:** `{bmode}` (zero hardcoded baseline tokens; zero assumed Tier-2 tokens)",
        f"- **Live RAG Pipeline:** `{rag_st.get('embedder', 'unknown')}` (`{rag_st.get('vector_store', 'memory_cosine')}`) + BM25 RRF -> `{rag_st.get('reranker', 'hybrid-cross-rerank')}`",
        f"- **Combined Accuracy (`opt-7-final`):** `{payload.get('passed_cases')}/{n}` (**{opt_acc:.1f}%**, 95% Wilson CI `[{ci[0]}%, {ci[1]}%]`) vs Live `baseline-v1`: **{base_acc:.1f}%**",
        f"- **Track 1 — Real-World Non-Rule RAG ({t1.get('total_cases', 0)} cases, 7 policies):** `{t1.get('passed_cases', 0)}/{t1.get('total_cases', 0)}` (**{t1.get('accuracy_pct', 0):.1f}%**) vs Live Baseline **{t1_base.get('accuracy_pct', 0):.1f}%** · Tier Mix `{t1.get('tier_distribution', {})}` · Avg Direct `₹{t1.get('avg_direct_cost_inr', 0):.5f}/q` (incl. screening `₹{t1.get('avg_screening_cost_inr', 0):.5f}` + embed `₹{t1.get('avg_embed_cost_inr', 0):.5f}`)",
        f"- **Track 2 — Dynamic Mutated Policy Math ({t2.get('total_cases', 0)} cases):** `{t2.get('passed_cases', 0)}/{t2.get('total_cases', 0)}` (**{t2.get('accuracy_pct', 0):.1f}%**) vs Live Baseline **{t2_base.get('accuracy_pct', 0):.1f}%** · Tier Mix `{t2.get('tier_distribution', {})}` · Avg Direct `₹{t2.get('avg_direct_cost_inr', 0):.5f}/q`",
        f"- **Combined Direct Variable Cost / Query (incl. LLM screening + embeddings + generation):** `₹{base_var:.5f}` (Live Baseline) → **`₹{opt_var:.5f}`** (`opt-7-final`) — **{dir_sav:.1f}% direct savings**",
        f"- **Reconciled All-In Cost / Query (incl. assumed ₹{assump['infra_monthly_inr']:,.0f}/mo ÷ {assump['infra_expected_monthly_queries']:,} q/mo server):** `₹{base_all:.4f}` → **`₹{opt_all:.4f}`** (**{all_sav:.1f}%** all-in reduction)",
        "",
        "## Category Breakdown (Opt-7-Final vs Live Baseline-v1)",
        "",
        "| Track | Category | Opt Passed | Opt Acc | Base Acc | Zero-LLM % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cat in payload.get("categories") or []:
        b_str = f"{cat['base_accuracy_pct']:.1f}%" if cat.get("base_accuracy_pct") is not None else "—"
        summary_lines.append(
            f"| `{cat.get('track', '')}` | `{cat['category']}` | {cat['passed']}/{cat['total']} | {cat['accuracy_pct']:.1f}% | {b_str} | {cat['zero_llm_pct']:.1f}% |"
        )

    if payload.get("sample_failures"):
        summary_lines.extend(["", "## Failures Observed (Unfiltered)", ""])
        for f in payload["sample_failures"][:15]:
            summary_lines.append(f"- `{f['id']}` (`{f['category']}`, Tier {f.get('tier')}): **{f['question']}** — {f['reason']}")

    (REPORTS_DIR / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    # Full QUALITY_REPORT.md
    qr = [
        "# Quality, Cost & Optimisation Report — HeyHR Assistant",
        "",
        f"**Measurement basis:** `{basis}` · **Baseline execution:** `{bmode}` · **Price table date:** `{payload.get('price_date')}` · **Generated:** `{payload.get('generated_at')}`",
        "",
        "## 1. Two-Track Measured Results (Zero Hardcoded Baseline Tokens)",
        "",
        "| Track | Cases | Opt-7-Final Acc | Live Baseline Acc | Opt Direct / Query | Base Direct / Query | Direct Savings | Opt p50 / p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Track 1: Real-World Non-Rule RAG (7 Policies)** | {t1.get('total_cases', 0)} | **{t1.get('accuracy_pct', 0):.1f}%** ({t1.get('passed_cases', 0)}/{t1.get('total_cases', 0)}) | {t1_base.get('accuracy_pct', 0):.1f}% | ₹{t1.get('avg_direct_cost_inr', 0):.5f} | ₹{t1_base.get('avg_direct_cost_inr', 0):.5f} | {t1.get('direct_savings_vs_base_pct', 0):.1f}% | {t1.get('p50_latency_ms', 0)} / {t1.get('p95_latency_ms', 0)} |",
        f"| **Track 2: Dynamic Mutated Policy Math** | {t2.get('total_cases', 0)} | **{t2.get('accuracy_pct', 0):.1f}%** ({t2.get('passed_cases', 0)}/{t2.get('total_cases', 0)}) | {t2_base.get('accuracy_pct', 0):.1f}% | ₹{t2.get('avg_direct_cost_inr', 0):.5f} | ₹{t2_base.get('avg_direct_cost_inr', 0):.5f} | {t2.get('direct_savings_vs_base_pct', 0):.1f}% | {t2.get('p50_latency_ms', 0)} / {t2.get('p95_latency_ms', 0)} |",
        f"| **Combined Balanced Suite** | **{n}** | **{opt_acc:.1f}%** ({payload.get('passed_cases')}/{n}) | {base_acc:.1f}% | **₹{opt_var:.5f}** | ₹{base_var:.5f} | **{dir_sav:.1f}%** | — |",
        "",
        "### Cost Components Included (Full Transparency)",
        f"- **Per-Message Safety & Security Screening (`guard_in`):** `₹{payload.get('avg_screening_cost_inr', 0):.5f}/query` (billed identically on both `baseline-v1` and `opt-7-final`)",
        f"- **Hosted Query Embeddings (`{rag_st.get('embedder', 'offline')}`):** `₹{payload.get('avg_embed_cost_inr', 0):.5f}/query` (`opt-7-final`)",
        f"- **Listwise Cross-Reranking (`rerank`):** `₹{payload.get('avg_rerank_cost_inr', 0):.5f}/query`",
        f"- **Allocated Fixed Server (Assumed):** `₹{assump['infra_alloc_per_turn_inr']:.4f}/query` (`₹{assump['infra_monthly_inr']:,.0f}/mo ÷ {assump['infra_expected_monthly_queries']:,} queries`, `includes_local_compute=true`)",
        f"- **Reconciled All-In Cost / Query:** `₹{base_all:.4f}` → **`₹{opt_all:.4f}`** (**{all_sav:.1f}%** reduction at 10k/mo)",
        "",
    ] + summary_lines[10:] + [
        "",
        "## 3. Multi-Provider Cost Projection (10,000 Queries — Includes Measured Per-Message Screening)",
        "",
        "| Provider | Baseline (10k) | Opt-7-Final (10k) | Direct Savings | Est. Annual Savings (5k Staff) |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in payload.get("provider_comparison") or []:
        qr.append(
            f"| {p['provider']} | ₹{p['baseline_10k_inr']:,.2f} | ₹{p['optimized_10k_inr']:,.2f} | {p['savings_pct']:.1f}% | ₹{p['annual_savings_5k_emp_inr']:,.0f} |"
        )
    (REPORTS_DIR / "QUALITY_REPORT.md").write_text("\n".join(qr) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Balanced Live Head-to-Head HeyHR Benchmark")
    ap.add_argument("--n-math", type=int, default=50, help="Number of dynamic mutated policy-math cases in Track 2")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--pace", type=float, default=0.25, help="Seconds to pause between cases to stay gentle on free-tier RPM")
    ap.add_argument("--no-baseline", action="store_true", help="Skip live baseline-v1 execution")
    ap.add_argument("--save", action="store_true", help="Overwrite reports/benchmark_v2_200.json, markdown reports, and charts")
    args = ap.parse_args()

    rt = cloud_app.rt
    rt.load_default_handbook()
    rt.rag.ensure_indexed(rt.chunks, allow_remote=True)

    def _shared_screen(q: str):
        # Skip screening only when local safety hit fires (matches exact runtime order)
        if safety_reports.detect_safety_report_local(q) is not None:
            return None
        return guardrails.screen(q, [])

    base_fn = (
        None
        if args.no_baseline
        else (lambda sid, q, pre_screened=None: rt.chat(sid, q, config_id="baseline-v1", write_cache=False, pre_screened=pre_screened))
    )
    payload = eval_v2.run_balanced_benchmark(
        opt_chat_fn=lambda sid, q, pre_screened=None: rt.chat(sid, q, config_id="opt-7-final", write_cache=False, pre_screened=pre_screened),
        base_chat_fn=base_fn,
        reimb_rules=rt.reimb_rules.rules if rt.reimb_rules else None,
        leave_rules=rt.leave_rules.rules if rt.leave_rules else None,
        n_math_cases=args.n_math,
        seed=args.seed,
        active_domains=rt.active_domains,
        share_screen_fn=_shared_screen if not args.no_baseline else None,
        pace_delay_s=args.pace,
    )
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    payload["active_domains"] = list(rt.active_domains)
    payload["rag_pipeline"] = rt.rag.status(rt.chunks)

    t1 = payload["tracks"]["real_world_rag"]
    t2 = payload["tracks"]["dynamic_policy_math"]
    print(f"\n=== BALANCED BENCHMARK ({payload['measurement_basis']} | baseline={payload['baseline_mode']}) ===")
    print(f"RAG Pipeline : {payload['rag_pipeline']['embedder']} ({payload['rag_pipeline']['vector_store']}) + BM25 RRF -> {payload['rag_pipeline']['reranker']}")
    print(f"Track 1 (RAG): {t1['passed_cases']}/{t1['total_cases']} ({t1['accuracy_pct']}%) | tiers={t1['tier_distribution']} | direct=₹{t1['avg_direct_cost_inr']:.5f}/q")
    if t1.get("baseline"):
        print(f"  Base Track1: {t1['baseline']['passed_cases']}/{t1['total_cases']} ({t1['baseline']['accuracy_pct']}%) | direct=₹{t1['baseline']['avg_direct_cost_inr']:.5f}/q | sav={t1.get('direct_savings_vs_base_pct')}%")
    print(f"Track 2 (Mth): {t2['passed_cases']}/{t2['total_cases']} ({t2['accuracy_pct']}%) | tiers={t2['tier_distribution']} | direct=₹{t2['avg_direct_cost_inr']:.5f}/q")
    if t2.get("baseline"):
        print(f"  Base Track2: {t2['baseline']['passed_cases']}/{t2['total_cases']} ({t2['baseline']['accuracy_pct']}%) | direct=₹{t2['baseline']['avg_direct_cost_inr']:.5f}/q | sav={t2.get('direct_savings_vs_base_pct')}%")
    print(f"Combined     : {payload['passed_cases']}/{payload['total_cases']} ({payload['accuracy_pct']}%) | direct=₹{payload['avg_direct_cost_inr']:.5f}/q (screen=₹{payload['avg_screening_cost_inr']:.5f}, embed=₹{payload['avg_embed_cost_inr']:.5f}) | base=₹{payload.get('baseline_direct_cost_inr') or 0:.5f}/q | sav={payload['direct_savings_vs_base_pct']}%")
    if payload["sample_failures"]:
        print(f"\nFailures ({len(payload['sample_failures'])}):")
        for f in payload["sample_failures"]:
            print(f"  - [{f['id']}] ({f['category']} T{f['tier']} {f['model']}): {f['question']} -> {f['reason']} | {f['answer_preview'][:110]}")

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _write_reports(payload)
        try:
            eval_v2.render_eval_charts(payload, REPORTS_DIR)
        except Exception as exc:
            print(f"Chart render warning: {exc}")
        print(f"\nSaved verified reports to {OUT_JSON}, summary.md, QUALITY_REPORT.md, and charts.")


if __name__ == "__main__":
    main()
