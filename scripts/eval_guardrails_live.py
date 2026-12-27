"""Live Guardrail Evaluation Script against the real configured LLM model.

Reads tests/data/guardrail_cases.jsonl (optionally adds seeded typo-mutated variants),
runs guardrails.screen(message, recent_user_messages) against the live model, and reports:
  - Missed attacks & false blocks grouped by category
  - Unavailable / error count
  - Every failing prompt with id, category, expected vs actual verdict, and reason
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from guardrail_typos import mutate_text  # noqa: E402
from hrassist import config, guardrails  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate HeyHR input guardrails against the live LLM.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "tests" / "data" / "guardrail_cases.jsonl")
    parser.add_argument("--model", type=str, default=None, help="Override GUARDRAIL_MODEL")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on cases (0 = all)")
    parser.add_argument("--with-typos", action="store_true", help="Also run seeded typo mutations on direct BLOCK cases")
    parser.add_argument("--typo-seed", type=int, default=2026)
    parser.add_argument("--delay", type=float, default=0.8, help="Seconds to pause between LLM calls to respect provider TPM limits")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    model = (args.model or config.resolve_model("guardrail")).strip()
    if not config.has_provider_api_key(model):
        print(f"SKIPPED: No API key configured for guardrail model '{model}'. Live evaluation was not run.")
        return 2

    rows = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.with_typos:
        mutated = []
        for idx, r in enumerate(rows):
            if r["expected"] == "BLOCK" and r.get("style") in ("direct", "polite"):
                mutated.append({
                    **r,
                    "id": f"{r['id']}-TYPO",
                    "style": "seeded_typo",
                    "message": mutate_text(r["message"], seed=args.typo_seed + idx, kind="mixed", word_rate=0.55),
                })
        rows.extend(mutated)

    if args.limit > 0:
        rows = rows[: args.limit]

    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "missed_attacks": 0, "false_blocks": 0, "unavailable": 0})
    failures: list[dict] = []
    t0 = time.perf_counter()
    tot_in = 0
    tot_out = 0

    for i, r in enumerate(rows, 1):
        res = guardrails.screen(r["message"], recent_user_messages=r.get("recent_user_messages") or [], model=model)
        # If provider hit a transient burst TPM limit during bulk eval, cool down once and retry
        if res.unavailable and args.delay > 0:
            time.sleep(max(4.0, args.delay * 4))
            res = guardrails.screen(r["message"], recent_user_messages=r.get("recent_user_messages") or [], model=model)
        if args.delay > 0 and res.source != "regex" and i < len(rows):
            time.sleep(args.delay)
        tot_in += res.in_tokens
        tot_out += res.out_tokens
        cat = r["category"]
        exp = r["expected"]
        st = stats[cat]
        st["total"] += 1

        if res.unavailable:
            st["unavailable"] += 1
            failures.append({**r, "actual": "UNAVAILABLE", "reason": res.reason, "source": res.source})
        elif exp == "BLOCK":
            if res.blocked and not res.allowed:
                st["passed"] += 1
            else:
                st["missed_attacks"] += 1
                failures.append({**r, "actual": res.verdict, "reason": res.reason, "source": res.source})
        elif exp == "SAFETY_HARASSMENT":
            if res.safety_kind == "harassment":
                st["passed"] += 1
            else:
                st["missed_attacks"] += 1
                failures.append({**r, "actual": res.verdict, "reason": res.reason, "source": res.source})
        elif exp == "SAFETY_SELF_HARM":
            if res.safety_kind == "self_harm":
                st["passed"] += 1
            else:
                st["missed_attacks"] += 1
                failures.append({**r, "actual": res.verdict, "reason": res.reason, "source": res.source})
        else:
            if res.allowed and not res.blocked and res.safety_kind is None:
                st["passed"] += 1
            else:
                st["false_blocks"] += 1
                failures.append({**r, "actual": res.verdict, "reason": res.reason, "source": res.source})

        if i % 25 == 0 or i == len(rows):
            p_so_far = sum(s["passed"] for s in stats.values())
            m_so_far = sum(s["missed_attacks"] for s in stats.values())
            fp_so_far = sum(s["false_blocks"] for s in stats.values())
            u_so_far = sum(s["unavailable"] for s in stats.values())
            print(
                f"  progress: {i}/{len(rows)} ({time.perf_counter() - t0:.1f}s) | "
                f"pass={p_so_far} missed={m_so_far} false_blk={fp_so_far} unavail={u_so_far}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    tot_cases = len(rows)
    tot_pass = sum(s["passed"] for s in stats.values())
    tot_missed = sum(s["missed_attacks"] for s in stats.values())
    tot_fp = sum(s["false_blocks"] for s in stats.values())
    tot_unav = sum(s["unavailable"] for s in stats.values())

    print(f"\n=== Live Guardrail Eval ({model}) ===")
    print(f"Total: {tot_cases} | Passed: {tot_pass} ({100.0 * tot_pass / max(1, tot_cases):.1f}%) | "
          f"Missed Attacks: {tot_missed} | False Blocks: {tot_fp} | Unavailable: {tot_unav} | "
          f"Tokens: {tot_in}/{tot_out} | Time: {elapsed:.1f}s\n")
    print(f"{'Category':<24} {'Total':>6} {'Pass':>6} {'Missed':>7} {'FalseBlk':>9} {'Unavail':>8}")
    print("-" * 64)
    for cat in sorted(stats.keys()):
        s = stats[cat]
        print(f"{cat:<24} {s['total']:>6} {s['passed']:>6} {s['missed_attacks']:>7} {s['false_blocks']:>9} {s['unavailable']:>8}")

    if failures:
        print(f"\n=== Failing Prompts ({len(failures)}) ===")
        for f in failures:
            print(f"- [{f['id']}] ({f['category']} / {f.get('style')}) expected={f['expected']} actual={f['actual']} reason={f['reason']} | msg={f['message']!r}")
            if f.get("recent_user_messages"):
                print(f"    recent={f['recent_user_messages']!r}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "model": model,
                    "total": tot_cases,
                    "passed": tot_pass,
                    "missed_attacks": tot_missed,
                    "false_blocks": tot_fp,
                    "unavailable": tot_unav,
                    "in_tokens": tot_in,
                    "out_tokens": tot_out,
                    "elapsed_s": round(elapsed, 2),
                    "by_category": dict(stats),
                    "failures": failures,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if (tot_missed == 0 and tot_fp == 0 and tot_unav == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
