"""Run & persist the Dynamic Multi-Policy Benchmark (reports/benchmark_v2_200.json)
using strictly measured tokens/costs (ZERO hardcoded 1019/137 baseline tokens,
ZERO assumed 220/50 fallback tokens, ZERO fixed retrieval_hit_rate / refusal_accuracy).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Any

from hrassist import cloud_app, config, eval_v2, meter

REPORTS_DIR = config.ROOT / "reports"
OUT_JSON = REPORTS_DIR / "benchmark_v2_200.json"


def run_and_save_200_benchmark(
    n_cases: int = 200,
    seed: int = 2026,
    *,
    run_base_live: bool = False,
) -> dict[str, Any]:
    rt = cloud_app.rt
    assump = meter.accounting_assumptions()

    base_fn = (
        (lambda sid, q: rt.chat(sid, q, config_id="baseline-v1", write_cache=False))
        if run_base_live
        else None
    )
    payload = eval_v2.run_anti_overfitting_eval(
        chat_fn=lambda sid, q: rt.chat(sid, q, config_id="opt-7-final", write_cache=False),
        reimb_rules=rt.reimb_rules.rules if rt.reimb_rules else None,
        leave_rules=rt.leave_rules.rules if rt.leave_rules else None,
        n_cases=n_cases,
        seed=seed,
        active_domains=rt.active_domains,
        base_chat_fn=base_fn,
    )
    payload["benchmark_name"] = f"{n_cases}-Case Dynamic Multi-Policy Benchmark"
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    payload["price_date"] = assump["price_date"]
    payload["active_domains"] = list(rt.active_domains)
    payload["zero_llm_ratio"] = round(float(payload.get("zero_llm_pct", 0.0)) / 100.0, 4)
    payload["rag_pipeline"] = rt.rag.status(rt.chunks)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    eval_v2.render_eval_charts(payload, REPORTS_DIR)
    _write_200_summary_md(payload, assump)
    return payload


def _fmt_val(v: Any, prefix: str = "", suffix: str = "", decimals: int = 5) -> str:
    if v is None or v == "not measured":
        return "not measured"
    if isinstance(v, (int, float)):
        return f"{prefix}{v:.{decimals}f}{suffix}"
    return str(v)


def _write_200_summary_md(payload: dict[str, Any], assump: dict[str, Any]) -> None:
    runs = payload.get("eval_runs") or []
    base = next((r for r in runs if r.get("config_id") == "baseline-v1"), None)
    opt = next((r for r in runs if r.get("config_id") == "opt-7-final"), runs[-1] if runs else {})
    ci = payload["wilson_95_ci_pct"]
    vs = opt.get("vs_baseline") or {}

    base_var_str = _fmt_val(base["variable_cost_per_conv_inr"], "₹", "", 5) if base else "not measured"
    opt_var_str = _fmt_val(opt.get("variable_cost_per_conv_inr"), "₹", "", 5)
    sav_str = _fmt_val(vs.get("direct_variable_savings_pct"), "", "%", 2) if base else "not measured"
    ret_str = _fmt_val(payload.get("retrieval_hit_rate"), "", "", 4)
    ref_str = _fmt_val(payload.get("refusal_accuracy"), "", "", 4)

    lines = [
        f"# {payload['total_cases']}-Case Multi-Policy Benchmark Summary (price date: `{payload['price_date']}`)",
        "",
        f"- **Execution Mode:** `{payload.get('execution_mode')}` · **Baseline Mode:** `{payload.get('baseline_mode')}`",
        f"- **Workload:** `{payload['total_cases']}` dynamically generated mutated policy cases (seed `{payload['seed']}`).",
        f"- **Accuracy (`opt-7-final`):** `{payload['passed_cases']}/{payload['total_cases']}` (**{payload['accuracy_pct']:.1f}%**), **95% Wilson CI `[{ci[0]}%, {ci[1]}%]`**.",
        f"- **Retrieval Hit Rate:** `{ret_str}` · **Refusal Accuracy:** `{ref_str}`.",
        f"- **Zero-LLM Coverage (Tier 0 + Tier 1):** **{payload['zero_llm_pct']:.1f}%** (Tier distribution: `{payload['tier_distribution']}`).",
        f"- **Direct API Cost / Query:** `{base_var_str}` (Baseline-v1) → `{opt_var_str}` (Opt-7-Final) — **{sav_str}**.",
        f"- **Assumptions:** Fixed server `₹{assump['infra_monthly_inr']:,.0f}/mo ÷ {assump['infra_expected_monthly_queries']:,} queries = ₹{assump['infra_alloc_per_turn_inr']:.4f}/query` (`includes_local_compute=true`).",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Accuracy | Zero-LLM % |",
        "|---|---:|---:|---:|",
    ]
    for c in payload["categories"]:
        lines.append(f"| `{c['category']}` | {c['passed']}/{c['total']} | {c['accuracy_pct']:.1f}% | {c['zero_llm_pct']:.1f}% |")
    (REPORTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run dynamic multi-policy benchmark without hardcoded baselines.")
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--live-baseline", action="store_true", help="Also execute live baseline-v1 LLM calls")
    args = ap.parse_args()

    cloud_app.rt.approval_store.persist_path = None
    cloud_app.rt.history_store.persist_path = None
    res = run_and_save_200_benchmark(n_cases=args.cases, seed=args.seed, run_base_live=args.live_baseline)
    print(
        f"Saved {OUT_JSON}: {res['passed_cases']}/{res['total_cases']} ({res['accuracy_pct']}%), "
        f"CI={res['wilson_95_ci_pct']}, Zero-LLM={res['zero_llm_pct']:.1f}%, "
        f"Baseline={res['baseline_mode']}, Direct Sav={res['direct_savings_vs_base_pct']}"
    )
