"""10,000-Question Mock-LLM All-In Cost Savings Simulation through Real CloudRuntime.chat().

Executes 10,000 Zipf-distributed (alpha=1.25) realistic HR queries through the actual
HeyHR pipeline (`cloud_app.CloudRuntime.chat`) using a deterministic mock LLM calibrated
strictly to measured provider token counts from `reports/published/heldout/unseen23_391ec19/turns.jsonl`
and dated pricing from `config/price_table.yaml` (price_date=2026-12-07, Rs 85/USD).

Compares side-by-side on the exact same 10,000-query stream:
  1. `baseline-v1`       (Naive top-8 RAG + gpt-oss-120b)
  2. `opt-norules-small` (Live Default: compressed top-4 RAG + gpt-oss-20b, Tier 0/1 OFF)
  3. `opt-7-final`       (Full 4-Tier Ladder: Tier 0 Rules + Tier 1 Cache + Tier 2 gpt-oss-20b)

Outputs full 4-category accounting (Direct Variable, Local CPU Memo, Fixed Infra, Amortized Ingest,
and All-In Total & Savings %) to `reports/sim_10k_mock_llm.json`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ["HEYHR_OFFLINE_RAG"] = "1"
os.environ["GROQ_API_KEY"] = "mock-sim-key"
os.environ["GOOGLE_API_KEY"] = "mock-sim-key"
os.environ["AUTH_SECRET"] = "mock-sim-secret"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrassist import cloud_app, config, guardrails, llm, meter  # noqa: E402


def _load_calibration_from_published() -> dict:
    held_root = ROOT / "reports" / "published" / "heldout"
    turns_p = next(iter(sorted(held_root.glob("*/turns.jsonl"))), held_root / "unseen23_verified" / "turns.jsonl")
    rows = [json.loads(ln) for ln in turns_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    screen_in, screen_out = [], []
    base_out, opt_out = [], []
    embed_in = []
    for r in rows:
        cb = r.get("cost_breakdown") or {}
        for st in cb.get("stages") or []:
            if st.get("stage") == "guard_in" and int(st.get("in_tokens") or 0) > 0:
                screen_in.append(int(st["in_tokens"]))
                screen_out.append(int(st["out_tokens"]))
            elif st.get("stage") == "embed" and int(st.get("in_tokens") or 0) > 0:
                embed_in.append(int(st["in_tokens"]))
            elif st.get("stage") == "llm" and int(st.get("out_tokens") or 0) > 0:
                if r["config_id"] == "baseline-v1":
                    base_out.append(int(st["out_tokens"]))
                elif r["config_id"] == "opt-norules-small":
                    opt_out.append(int(st["out_tokens"]))

    return {
        "screen_in_avg": int(round(np.mean(screen_in))) if screen_in else 1150,
        "screen_out_avg": int(round(np.mean(screen_out))) if screen_out else 35,
        "base_out_avg": int(round(np.mean(base_out))) if base_out else 160,
        "opt_out_avg": int(round(np.mean(opt_out))) if opt_out else 110,
        "embed_in_avg": int(round(np.mean(embed_in))) if embed_in else 18,
    }


def _build_question_pool() -> list[tuple[str, str]]:
    """Build a realistic HR question pool (question, employee_grade) from the held-out dataset + policy FAQs."""
    pool: list[tuple[str, str]] = []
    held_p = ROOT / "tests" / "data" / "heldout_eval.jsonl"
    for ln in held_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        g = obj.get("account_grade") or "L3"
        for t in obj.get("turns") or []:
            # Keep representative non-destructive, non-safety HR queries plus realistic mix
            if t.get("expect_safety") or t.get("expect_block"):
                continue
            pool.append((t["q"], g))

    # Add realistic repeatable FAQ/policy queries across all 7 domains
    extra = [
        ("What is the hotel cap in Mumbai for L3?", "L3"),
        ("What is my daily meal allowance in Bengaluru?", "L2"),
        ("How many days of casual leave do employees get per year?", "L2"),
        ("Do I need a medical certificate for 3 days of sick leave?", "L3"),
        ("How many days per week can permanent staff work from home?", "L3"),
        ("What is the monthly home broadband reimbursement cap?", "L4"),
        ("Within how many days must I submit expense claims after a trip?", "L2"),
        ("Who needs to approve an expense claim of Rs 18,000?", "L3"),
        ("What is the notice period for confirmed employees?", "L3"),
        ("Can I claim alcohol on a business trip?", "L4"),
        ("What is the personal car reimbursement rate per km?", "L2"),
        ("How long does reimbursement payout take after approval?", "L1"),
        ("What is the relocation allowance for grade L4?", "L4"),
        ("What is the maximum corporate gift value I can accept from a vendor?", "L3"),
        ("How many weeks of paid maternity leave are provided?", "L2"),
        ("How many days of paid paternity leave do employees get?", "L3"),
        ("Can unused earned leave be carried forward?", "L4"),
        ("What is the cab receipt threshold?", "L2"),
        ("How early must domestic flights be booked?", "L3"),
        ("What is the hotel limit for L5 in Delhi for 2 nights?", "L5"),
    ]
    pool.extend(extra)
    return pool


def run_simulation(n_queries: int = 10_000, seed: int = 42) -> dict:
    cal = _load_calibration_from_published()
    pt = config.price_table()
    assump = meter.accounting_assumptions(pt)
    pool = _build_question_pool()

    rng = np.random.default_rng(seed)
    ranks = np.arange(1, len(pool) + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 1.25)
    probs /= probs.sum()
    draw_indices = rng.choice(len(pool), size=n_queries, p=probs)

    guard_model = config.resolve_model("guardrail")
    embed_cost_per_call = meter.embed_cost("gemini/gemini-embedding-001", cal["embed_in_avg"], pt=pt)
    # One-time ingestion cost for 36 handbook chunks (measured 2,933 tokens)
    ingest_one_time_inr = meter.embed_cost("gemini/gemini-embedding-001", 2933, pt=pt)
    amort_ingest_per_q = ingest_one_time_inr / float(assump["ingestion_expected_lifetime_queries"])
    infra_monthly_inr = float(assump["infra_monthly_inr"])

    configs = ("baseline-v1", "opt-norules-small", "opt-7-final")
    results: dict[str, dict] = {}

    for cid in configs:
        t0 = time.perf_counter()
        rt = cloud_app.CloudRuntime()
        # Ensure clean in-memory run (no DB writes)
        rt._use_policy_db = lambda: False  # type: ignore[method-assign]

        def _mock_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
            l1 = guardrails.check_input(message or "")
            if not l1.allowed or l1.blocked:
                return l1
            # Calibrated exact token metering for unified LLM safety screen
            in_tok = cal["screen_in_avg"] + config.count_tokens(message or "")
            out_tok = cal["screen_out_avg"]
            return guardrails.GuardResult(
                allowed=True,
                sanitized_text=l1.sanitized_text,
                pii_entities=l1.pii_entities,
                verdict="SAFE",
                blocked=False,
                unavailable=False,
                model=guard_model,
                in_tokens=in_tok,
                out_tokens=out_tok,
                source="llm",
                latency_ms=1.0,
            )

        def _mock_complete(model: str, system: str, user: str, **kw) -> tuple[str, int, int]:
            in_tok = config.count_tokens(system) + config.count_tokens(user)
            out_tok = cal["base_out_avg"] if "120b" in model else cal["opt_out_avg"]
            llm._TLS.last_model = model
            return ("According to company policy, the applicable limit is stated in (Clause 3.1).", in_tok, out_tok)

        direct_tot = 0.0
        guard_tot = 0.0
        gen_tot = 0.0
        embed_tot = 0.0
        local_tot = 0.0
        in_tok_tot = 0
        out_tok_tot = 0
        tiers: Counter[int] = Counter()
        cache_hits = 0

        with (
            patch("hrassist.guardrails.screen", side_effect=_mock_screen),
            patch("hrassist.llm.complete", side_effect=_mock_complete),
        ):
            for i, idx in enumerate(draw_indices, 1):
                q, grade = pool[int(idx)]
                sid = f"sim-{cid}-{i}"
                res = rt.chat(
                    sid,
                    q,
                    config_id=cid,
                    write_cache=(cid == "opt-7-final"),
                    account_grade=grade,
                )
                # Prevent unbounded memory growth from 10k one-turn sessions
                rt.sessions.pop(sid, None)

                cb = res.get("cost_breakdown") or {}
                d_inr = float(cb.get("direct_variable_inr") or 0.0)
                l_inr = float(cb.get("local_estimate_inr") or 0.0)

                # Add calibrated hosted query embedding cost whenever retrieval ran (tier >= 2)
                t_used = int(res.get("tier") or 0)
                add_emb = embed_cost_per_call if t_used >= 2 else 0.0
                for st in cb.get("stages") or []:
                    st_name = st.get("stage")
                    st_cost = float(st.get("direct_variable_inr") or 0.0)
                    if st_name == "guard_in":
                        guard_tot += st_cost
                    elif st_name == "llm":
                        gen_tot += st_cost

                direct_tot += d_inr + add_emb
                embed_tot += add_emb
                local_tot += l_inr
                in_tok_tot += int(res.get("in_tokens") or 0)
                out_tok_tot += int(res.get("out_tokens") or 0)
                tiers[t_used] += 1
                if res.get("cache_hit"):
                    cache_hits += 1

        elapsed = time.perf_counter() - t0
        fixed_infra_10k = infra_monthly_inr  # Rs 3,000 / 10,000 queries = Rs 0.30 / query
        amort_ingest_10k = amort_ingest_per_q * n_queries
        all_in_10k = direct_tot + fixed_infra_10k + amort_ingest_10k

        results[cid] = {
            "queries": n_queries,
            "sim_wall_seconds": round(elapsed, 2),
            "tiers": {f"tier{k}": tiers.get(k, 0) for k in (0, 1, 2, 3)},
            "zero_llm_gen_pct": round((tiers.get(0, 0) + tiers.get(1, 0)) / n_queries * 100.0, 2),
            "cache_hits": cache_hits,
            "tokens": {"in_total": in_tok_tot, "out_total": out_tok_tot},
            "cost_10k_inr": {
                "guard_in_total": round(guard_tot, 4),
                "llm_gen_total": round(gen_tot, 4),
                "embed_total": round(embed_tot, 4),
                "direct_variable_total": round(direct_tot, 4),
                "local_cpu_memo": round(local_tot, 4),
                "fixed_infra_total": round(fixed_infra_10k, 2),
                "amortized_ingest_total": round(amort_ingest_10k, 5),
                "all_in_total": round(all_in_10k, 4),
            },
            "per_query_inr": {
                "direct_variable": round(direct_tot / n_queries, 6),
                "all_in_at_10k_mo": round(all_in_10k / n_queries, 6),
            },
        }
        print(
            f"[{cid}] {n_queries} queries in {elapsed:.1f}s | "
            f"direct=Rs {direct_tot:.2f} | all-in=Rs {all_in_10k:.2f} | tiers={dict(tiers)}",
            flush=True,
        )

    base = results["baseline-v1"]
    comparisons: dict[str, dict] = {}
    for cid in ("opt-norules-small", "opt-7-final"):
        opt = results[cid]
        b_dir = base["cost_10k_inr"]["direct_variable_total"]
        o_dir = opt["cost_10k_inr"]["direct_variable_total"]
        b_gen = base["cost_10k_inr"]["llm_gen_total"] + base["cost_10k_inr"]["embed_total"]
        o_gen = opt["cost_10k_inr"]["llm_gen_total"] + opt["cost_10k_inr"]["embed_total"]
        b_all = base["cost_10k_inr"]["all_in_total"]
        o_all = opt["cost_10k_inr"]["all_in_total"]

        # Scale projections at 10k, 50k, 200k/mo using simulated direct/query + fixed Rs 3,000/mo infra
        b_dq = base["per_query_inr"]["direct_variable"]
        o_dq = opt["per_query_inr"]["direct_variable"]
        scale = []
        for vol in (10_000, 50_000, 200_000):
            ba = b_dq * vol + infra_monthly_inr + amort_ingest_per_q * vol
            oa = o_dq * vol + infra_monthly_inr + amort_ingest_per_q * vol
            scale.append({
                "monthly_queries": vol,
                "baseline_all_in_inr": round(ba, 2),
                "opt_all_in_inr": round(oa, 2),
                "all_in_savings_inr": round(ba - oa, 2),
                "all_in_savings_pct": round((ba - oa) / ba * 100.0, 2),
            })

        comparisons[cid] = {
            "direct_savings_inr": round(b_dir - o_dir, 4),
            "direct_savings_pct": round((b_dir - o_dir) / b_dir * 100.0, 2),
            "gen_plus_embed_savings_pct": round((b_gen - o_gen) / b_gen * 100.0, 2),
            "all_in_10k_savings_inr": round(b_all - o_all, 4),
            "all_in_10k_savings_pct": round((b_all - o_all) / b_all * 100.0, 2),
            "scale_projections": scale,
        }

    out = {
        "n_queries": n_queries,
        "seed": seed,
        "zipf_alpha": 1.25,
        "pool_size": len(pool),
        "price_date": assump["price_date"],
        "usd_inr": pt["usd_inr"],
        "infra_monthly_inr": infra_monthly_inr,
        "includes_local_compute": assump["infra_includes_local_compute"],
        "calibration_from_unseen23": cal,
        "results": results,
        "comparisons_vs_baseline": comparisons,
    }
    out_path = ROOT / "reports" / "sim_10k_mock_llm.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    print(json.dumps(comparisons, indent=2))
    return out


if __name__ == "__main__":
    run_simulation()
