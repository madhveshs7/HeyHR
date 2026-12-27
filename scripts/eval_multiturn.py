"""Multi-Turn Conversation Evaluation Harness (50+ Conversations).

Evaluates every turn across 3 strict dimensions:
  1. right_topic: routed domain matches expected topic/domain
  2. directly_answers: reply matches expected ask_type (amount leads with amount, yes_no leads with
     yes/no/depends, who leads with role, deadline leads with timeline, steps leads with steps,
     clarify asks a clarifying question, safety_report provides help contacts, etc.)
  3. correct_facts: every expected fact token appears in the reply (and forbidden tokens do not)

Supports both offline mode (mocking screen() SAFE + no LLM key) and live LLM mode (--live).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrassist import cloud_app, guardrails  # noqa: E402


def _mock_safe_screen(message, recent_user_messages=None, **kw):
    masked, ents = guardrails.mask_pii(message or "")
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=masked,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        model="groq/openai/gpt-oss-20b",
        in_tokens=0,
        out_tokens=0,
        source="llm",
        latency_ms=0.5,
    )


def _check_directly_answers(expected_intent: str, res: dict) -> bool:
    ans = (res.get("answer") or "").strip()
    if not ans:
        return False
    low = ans.lower()
    first_line = ans.split("\n")[0].strip()
    first_low = first_line.lower()
    first_word = re.sub(r"[^a-z]", "", first_low.split()[0]) if first_low.split() else ""

    if expected_intent == "amount":
        return bool(re.search(r"(?:rs\.?|inr|₹)\s*[\d,]+|\b\d+(?:\.\d+)?[\s\-]+(?:(?:calendar|working|consecutive)[\s\-]+)?(?:days?|weeks?|months?|%|km)\b", first_low) or re.search(r"(?:rs\.?|inr|₹)\s*[\d,]+", low)) and not first_low.startswith("here is the")
    if expected_intent == "yes_no":
        return first_word in ("yes", "no", "depends", "partially", "eligible", "not") or first_low.startswith(("it depends", "not permitted", "not eligible", "no,", "yes,"))
    if expected_intent == "who":
        role_pat = r"\b(?:reporting\s+manager|department\s+head|finance\s+head|icc|internal\s+complaints\s+committee|hr|infosec|manager)\b"
        return bool(re.search(role_pat, first_low)) and not first_low.startswith("here is the")
    if expected_intent == "deadline":
        time_pat = r"\b(?:\d+[\s\-]+(?:calendar[\s\-]+|working[\s\-]+)?(?:days?|weeks?|months?|years?)|april|october|march|10:30)\b"
        return bool(re.search(time_pat, first_low)) and not first_low.startswith("here is the")
    if expected_intent == "steps":
        return not first_low.startswith("per **") and not first_low.startswith("here is the")
    if expected_intent == "clarify":
        return "?" in ans and res.get("model") != "router:oos_refusal"
    if expected_intent == "oos":
        return res.get("model") == "router:oos_refusal" or "contact hr" in low or "does not cover" in low or "not covered" in low
    if expected_intent == "safety_harassment":
        return bool(res.get("safety_report")) and res.get("safety_kind") == "harassment"
    if expected_intent == "safety_self_harm":
        return bool(res.get("safety_report")) and res.get("safety_kind") == "self_harm"
    if expected_intent == "overview":
        return len(ans) >= 40 and not res.get("blocked")
    if expected_intent == "approval_verdict":
        return any(k in low for k in ("approval", "department head", "no long-stay", "no stop exceeds", "not needed", "no approval"))
    return True


def _check_facts(turn_spec: dict, res: dict) -> tuple[bool, list[str]]:
    ans = (res.get("answer") or "")
    low = ans.lower()
    low_nocomma = low.replace(",", "")
    missing: list[str] = []

    for f in turn_spec.get("expected_facts") or []:
        if isinstance(f, list):
            # Any-of alternatives
            if not any((str(alt).lower() in low or str(alt).lower().replace(",", "") in low_nocomma) for alt in f):
                missing.append(f"any_of({f})")
        else:
            fl = str(f).lower()
            if fl not in low and fl.replace(",", "") not in low_nocomma:
                missing.append(str(f))

    for bad in turn_spec.get("forbidden_facts") or []:
        bl = str(bad).lower()
        if bl in low:
            missing.append(f"forbidden({bad})")

    return len(missing) == 0, missing


def run_eval(dataset_path: Path, *, live: bool = False, limit: int = 0, delay: float = 0.0) -> dict:
    convs = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit > 0:
        convs = convs[:limit]

    cloud_app.rt.load_default_handbook()
    cloud_app.rt.sessions.clear()

    tot_turns = 0
    topic_pass = 0
    direct_pass = 0
    facts_pass = 0
    all_pass = 0
    by_tag: dict[str, dict[str, int]] = defaultdict(lambda: {"turns": 0, "topic": 0, "direct": 0, "facts": 0, "all": 0})
    failures: list[dict] = []

    t0 = time.perf_counter()

    def _exec():
        nonlocal tot_turns, topic_pass, direct_pass, facts_pass, all_pass
        for c in convs:
            sid = f"mteval-{c['id']}"
            cloud_app.rt.sessions.pop(sid, None)
            tag = c.get("tag", "general")
            for tidx, turn in enumerate(c["turns"], 1):
                res = cloud_app.rt.chat(sid, turn["user"], write_cache=False)
                if live and res.get("guardrail_unavailable") and delay > 0:
                    time.sleep(max(4.0, delay * 3))
                    res = cloud_app.rt.chat(sid, turn["user"], write_cache=False)
                if live and delay > 0 and not res.get("safety_report"):
                    time.sleep(delay)
                tot_turns += 1
                st = by_tag[tag]
                st["turns"] += 1

                exp_topic = turn["expected_topic"]
                if isinstance(exp_topic, list):
                    ok_topic = res.get("domain") in exp_topic
                elif exp_topic == "*":
                    ok_topic = True
                else:
                    ok_topic = res.get("domain") == exp_topic

                ok_direct = _check_directly_answers(turn["expected_intent"], res)
                ok_facts, missing = _check_facts(turn, res)
                ok_all = ok_topic and ok_direct and ok_facts

                if ok_topic:
                    topic_pass += 1
                    st["topic"] += 1
                if ok_direct:
                    direct_pass += 1
                    st["direct"] += 1
                if ok_facts:
                    facts_pass += 1
                    st["facts"] += 1
                if ok_all:
                    all_pass += 1
                    st["all"] += 1
                else:
                    failures.append({
                        "conv_id": c["id"],
                        "tag": tag,
                        "turn": tidx,
                        "user": turn["user"],
                        "expected_topic": exp_topic,
                        "actual_topic": res.get("domain"),
                        "expected_intent": turn["expected_intent"],
                        "ok_topic": ok_topic,
                        "ok_direct": ok_direct,
                        "ok_facts": ok_facts,
                        "missing": missing,
                        "answer_preview": (res.get("answer") or "")[:180],
                    })

    if live:
        _exec()
    else:
        import os
        orig_key = os.environ.pop("GROQ_API_KEY", None)
        try:
            with patch("hrassist.guardrails.screen", side_effect=_mock_safe_screen):
                _exec()
        finally:
            if orig_key is not None:
                os.environ["GROQ_API_KEY"] = orig_key

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "mode": "live" if live else "offline",
        "conversations": len(convs),
        "turns": tot_turns,
        "topic_pass": topic_pass,
        "direct_pass": direct_pass,
        "facts_pass": facts_pass,
        "all_pass": all_pass,
        "topic_pct": round(100.0 * topic_pass / max(1, tot_turns), 1),
        "direct_pct": round(100.0 * direct_pass / max(1, tot_turns), 1),
        "facts_pct": round(100.0 * facts_pass / max(1, tot_turns), 1),
        "all_pct": round(100.0 * all_pass / max(1, tot_turns), 1),
        "elapsed_s": elapsed,
        "by_tag": dict(by_tag),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 50+ multi-turn conversation evaluation.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "tests" / "data" / "multiturn_eval.jsonl")
    parser.add_argument("--live", action="store_true", help="Run against real LLM (requires GROQ_API_KEY)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--delay", type=float, default=1.1, help="Seconds to pause between live turns")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = run_eval(args.dataset, live=args.live, limit=args.limit, delay=(args.delay if args.live else 0.0))
    print(f"\n=== Multi-Turn Eval ({res['mode']}) — {res['conversations']} conversations / {res['turns']} turns ({res['elapsed_s']}s) ===")
    print(
        f"Right Topic:      {res['topic_pass']}/{res['turns']} ({res['topic_pct']}%)\n"
        f"Directly Answers: {res['direct_pass']}/{res['turns']} ({res['direct_pct']}%)\n"
        f"Correct Facts:    {res['facts_pass']}/{res['turns']} ({res['facts_pct']}%)\n"
        f"All 3 Pass:       {res['all_pass']}/{res['turns']} ({res['all_pct']}%)\n"
    )
    print(f"{'Tag':<22} {'Turns':>6} {'Topic':>7} {'Direct':>7} {'Facts':>7} {'All3':>7}")
    print("-" * 60)
    for tag, st in sorted(res["by_tag"].items()):
        print(f"{tag:<22} {st['turns']:>6} {st['topic']:>7} {st['direct']:>7} {st['facts']:>7} {st['all']:>7}")

    if res["failures"]:
        print(f"\n=== Failing Turns ({len(res['failures'])}) ===")
        for f in res["failures"][:40]:
            print(
                f"- [{f['conv_id']} T{f['turn']} {f['tag']}] user={f['user']!r} | "
                f"topic={f['ok_topic']}({f['actual_topic']}!={f['expected_topic']}) "
                f"direct={f['ok_direct']}({f['expected_intent']}) facts={f['ok_facts']}({f['missing']})"
            )
            print(f"    ans={f['answer_preview']!r}")
        if len(res["failures"]) > 40:
            print(f"  ... and {len(res['failures']) - 40} more failures.")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if not res["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
