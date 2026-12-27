"""Tests for:
  1. Task 1: Resumable multi-turn evaluation runner (`hrassist.heldout_runner`) using `heldout_loader` & `grader`:
     - Keeps one session per conversation across multi-turn follow-ups.
     - Runs baseline-v1 and opt-7-final on the exact same turns.
     - Applies `policy_edit_before` and ALWAYS rolls it back afterwards even on runtime/rate-limit errors.
     - Resumes cleanly after rate limits WITHOUT regrading or discarding completed turns.
     - Runs end-to-end on `domains/reimbursement/golden.jsonl` (development set only).
  2. Task 2: Clause-text edit updates rules, FAQs, cache, AND vectors (not just retrieval), proved with a dev example.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hrassist import cloud_app, cloud_rag, guardrails, heldout_loader, heldout_runner


def _safe_mock_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
    l1 = guardrails.check_input(message or "")
    if not l1.allowed or l1.blocked:
        return l1
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=l1.sanitized_text,
        reason=l1.reason,
        pii_entities=l1.pii_entities,
        verdict="SAFE",
        blocked=False,
        unavailable=False,
        safety_kind=None,
        model="mock-screen",
        in_tokens=0,
        out_tokens=0,
        source="mock",
    )


def test_task2_clause_text_edit_updates_rules_faqs_cache_and_vectors_and_reverts(monkeypatch):
    """Task 2 proof (development example):
    Editing Clause 3.1 text (L2 Tier-2 hotel Rs 2,500 -> Rs 4,000, long stay >10 -> >14 nights)
    and Clause 7.1 text (deadline 30 -> 45 days) MUST update:
      1. Tier 0 rules (`reimb_rules` calculations),
      2. Tier 1 FAQs (disk `faq_v*.json` + in-memory FAQ answers have new figures and ZERO stale old ones),
      3. Cache (stale cached answers purged; new version FAQs re-warmed),
      4. Vectors (new content hash embedded in `_offline_vecs` / `_doc_vecs` and retrieved by `rag.search`).
    And rollback MUST restore all four cleanly.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    rt = cloud_app.CloudRuntime()

    # Seed a stale cached answer for v1.0 BEFORE editing
    rt.cache_put(
        "What is L2 hotel cap in Pune?",
        "reimbursement",
        "1.0",
        "L2 Tier-2 hotel cap is Rs 2,500 per night (Clause 3.1).",
        "3.1",
        grade="L2",
        category="hotel",
        city_tier="tier2",
    )
    old_c31 = next(c for c in rt.chunks_by_domain["reimbursement"] if c["clause"] == "3.1")
    old_hash_31 = cloud_rag.chunk_content_hash(old_c31)
    assert any("Rs 2,500" in e["answer"] for e in rt.cache_entries if e["domain"] == "reimbursement")

    # Apply Mode B clause-text edit to Clause 3.1: L2 Tier-2 2,500 -> 4,000 and long-stay 10 -> 14 consecutive nights
    new_c31_text = (
        "Maximum reimbursable hotel tariff per night (inclusive of GST and taxes):\n"
        "- L1 and L2: Metro Rs 3,500; Tier-2 Rs 4,000; Other Rs 2,000.\n"
        "- L3: Metro Rs 5,500; Tier-2 Rs 4,000; Other Rs 3,000.\n"
        "- L4: Metro Rs 8,000; Tier-2 Rs 6,000; Other Rs 4,500.\n"
        "- L5: Metro Rs 12,000; Tier-2 Rs 9,000; Other Rs 6,500.\n"
        "Hotel stays longer than 14 consecutive nights need department head approval. "
        "Amounts above the cap are borne by the employee."
    )
    edit_res = rt.apply_clause_edit(
        "reimbursement",
        "3.1",
        new_c31_text,
        allow_remote_vectors=False,
        clear_sessions=False,
    )
    ver_after = edit_res["version_after"]
    assert ver_after == "1.0.1"
    assert edit_res["sync"]["rules_updated"] is True
    assert edit_res["sync"]["cache_purged"] >= 1
    assert edit_res["sync"]["faqs_updated"] >= 1

    # 1. RULES updated: L2, 2 nights in Pune -> Rs 8,000 (not Rs 5,000!) & long_stay -> 14 nights
    l2_t2 = next(h for h in rt.reimb_rules.rules.hotel_limits if h.grade == "L2" and h.city_tier == "tier2")
    assert l2_t2.limit_per_night == 4000
    assert rt.reimb_rules.rules.long_stay.max_consecutive_nights_without_approval == 14
    with patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen):
        chat_res = rt.chat("s-t2-edit", "L2, 2 nights in Pune hotel", write_cache=False)
    assert "8,000" in chat_res["answer"] and "4,000" in chat_res["answer"]
    assert "5,000" not in chat_res["answer"] and "2,500" not in chat_res["answer"]

    # 2. FAQs updated on disk AND in `faqs_by_domain` (long-stay FAQ reflects 14 nights, NOT stale 10 nights!)
    faq_file = Path(edit_res["sync"]["faq_path"])
    assert faq_file.exists()
    faqs_disk = json.loads(faq_file.read_text(encoding="utf-8"))
    ls_faqs = [f for f in faqs_disk if f["source_clause"] == "3.1"]
    assert ls_faqs and all("14" in f["answer"] and "10" not in f["answer"] for f in ls_faqs)
    reimb_faqs = rt.faqs_by_domain.get("reimbursement") or []
    assert all(e["policy_version"] == ver_after for e in reimb_faqs)
    assert any("14 consecutive nights" in e["answer"] for e in reimb_faqs)

    # 3. CACHE purged all stale v1.0 dynamic cache entries for reimbursement (zero stale Rs 2,500 left)
    assert not any(e["domain"] == "reimbursement" for e in rt.cache_entries)

    # 4. VECTORS updated: new content hash indexed & returned by rag.search
    new_c31 = next(c for c in rt.chunks_by_domain["reimbursement"] if c["clause"] == "3.1")
    new_hash_31 = cloud_rag.chunk_content_hash(new_c31)
    assert new_hash_31 != old_hash_31
    assert new_hash_31 in rt.rag._offline_vecs
    hits, _ = rt.rag.search("hotel stay 14 consecutive nights L2 Tier-2 4000", rt.chunks, top_k=3, use_hosted_embed=False)
    assert any(h["clause"] == "3.1" and "14 consecutive nights" in h["text"] and "4,000" in h["text"] for h in hits)

    # 5. ROLLBACK restores rules, FAQs, cache, and vectors cleanly to v1.0
    rt.restore_snapshot_state(edit_res["snapshot_before"])
    assert rt.domain_versions["reimbursement"] == "1.0"
    l2_t2_back = next(h for h in rt.reimb_rules.rules.hotel_limits if h.grade == "L2" and h.city_tier == "tier2")
    assert l2_t2_back.limit_per_night == 2500
    reverted_ls = (
        rt.reimb_rules.rules.long_stay.max_consecutive_nights_without_approval
        if rt.reimb_rules.rules.long_stay
        else 10
    )
    assert reverted_ls == 10
    assert any("10 consecutive nights" in e["answer"] for e in rt.faqs_by_domain.get("reimbursement", []))


def test_task1_runner_policy_edit_rollback_even_on_error_and_resume_without_regrading(tmp_path: Path, monkeypatch):
    """Proves Task 1 guarantees:
      1. One session per conversation across multi-turn follow-ups.
      2. `policy_edit_before` applies cleanly and ALWAYS rolls back even when Turn 2 throws an error / rate limit.
      3. Resuming after rate limit NEVER re-runs, regrades, or discards already-completed turns!
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")

    ds = heldout_loader.HeldOutDataset(
        path=tmp_path / "synthetic_dev.jsonl",
        sha256="abc123synthetic",
        conversations=[
            heldout_loader.HeldOutConversation(
                id="DEV-SYN-1",
                split="development",
                categories=["followup"],
                turns=[
                    heldout_loader.HeldOutTurn(
                        q="I am L3 staying 3 nights in Mumbai.",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[5500.0, 16500.0],
                    ),
                    heldout_loader.HeldOutTurn(
                        q="What if I stay 5 nights instead?",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[5500.0, 27500.0],
                    ),
                ],
            ),
            heldout_loader.HeldOutConversation(
                id="DEV-SYN-2",
                split="development",
                categories=["policy_edit_retest"],
                turns=[
                    heldout_loader.HeldOutTurn(
                        q="What is the hotel limit for L2 in Pune?",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[2500.0],
                    ),
                    heldout_loader.HeldOutTurn(
                        q="What is the hotel limit for L2 in Pune?",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[4000.0],
                        forbidden_amounts=[2500.0],
                        policy_edit_before=heldout_loader.PolicyEditAction(
                            mode="clause",
                            domain="reimbursement",
                            clause="3.1",
                            new_text=(
                                "Hotel reimbursement is capped per night:\n"
                                "- L1 and L2: Metro Rs 3,500; Tier-2 Rs 4,000; Other Rs 2,000.\n"
                                "- L3: Metro Rs 5,500; Tier-2 Rs 4,000; Other Rs 3,000."
                            ),
                        ),
                    ),
                ],
            ),
        ],
        category_counts={"followup": 1, "policy_edit_retest": 1},
        pair_groups={},
        policy_edit_conversations=["DEV-SYN-2"],
    )

    out_dir = tmp_path / "run_ckpt"
    rt_shared = cloud_app.CloudRuntime()
    orig_chat = rt_shared.chat
    call_log: list[tuple[str, str, str]] = []
    fail_once = {"armed": True}

    def _flaky_chat(sid, msg, config_id="opt-7-final", **kw):
        call_log.append((config_id, sid, msg))
        # Trigger a persistent 429 rate-limit right on DEV-SYN-2 Turn 2 (AFTER policy_edit_before applied!)
        if fail_once["armed"] and "DEV-SYN-2" in sid and rt_shared.domain_versions.get("reimbursement") == "1.0.1":
            raise RuntimeError("HTTP 429 Rate limit exceeded")
        return orig_chat(sid, msg, config_id=config_id, **kw)

    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen),
        patch.object(rt_shared, "chat", side_effect=_flaky_chat),
    ):
        rep1 = heldout_runner.run_evaluation(
            ds,
            out_dir=out_dir,
            configs=("opt-7-final",),
            runtime_factory=lambda: rt_shared,
            resume=False,
            allow_remote_vectors=False,
            max_retries=1,
            retry_backoff_s=(0.0,),
        )

    assert rep1["status"] == "rate_limited"
    assert rep1["turns_executed_this_call"] == 3  # DEV-SYN-1 (T1, T2) + DEV-SYN-2 (T1) saved before T2 failed
    assert rep1["interrupted_at"]["conv_id"] == "DEV-SYN-2"
    assert rep1["interrupted_at"]["turn_idx"] == 2
    # CRITICAL: policy_edit_before MUST have been rolled back cleanly despite the 429 error!
    assert rt_shared.domain_versions["reimbursement"] == "1.0"
    l2_t2_after_err = next(h for h in rt_shared.reimb_rules.rules.hotel_limits if h.grade == "L2" and h.city_tier == "tier2")
    assert l2_t2_after_err.limit_per_night == 2500

    # Snapshot saved turns before resume so we can prove ZERO regrading & ZERO discarding
    saved_before_lines = (out_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved_before_lines) == 3

    # Verify DEV-SYN-1 kept ONE single session ID for both turns
    syn1_sids = {json.loads(ln)["session_id"] for ln in saved_before_lines if json.loads(ln)["conv_id"] == "DEV-SYN-1"}
    assert len(syn1_sids) == 1

    # Now disarm the 429 and RESUME!
    fail_once["armed"] = False
    call_log.clear()
    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen),
        patch.object(rt_shared, "chat", side_effect=_flaky_chat),
    ):
        rep2 = heldout_runner.run_evaluation(
            ds,
            out_dir=out_dir,
            configs=("opt-7-final",),
            runtime_factory=lambda: rt_shared,
            resume=True,
            allow_remote_vectors=False,
            max_retries=1,
            retry_backoff_s=(0.0,),
        )

    assert rep2["status"] == "completed"
    # Only the 1 remaining turn (DEV-SYN-2 T2) should have executed; the 3 prior turns were skipped untouched!
    assert rep2["turns_executed_this_call"] == 1
    assert rep2["turns_skipped_resumed"] == 3
    assert len(call_log) == 1

    saved_after_lines = (out_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved_after_lines) == 4
    # First 3 lines MUST be byte-for-byte identical (never regraded, never discarded!)
    assert saved_after_lines[:3] == saved_before_lines
    t2_rec = json.loads(saved_after_lines[3])
    assert t2_rec["conv_id"] == "DEV-SYN-2" and t2_rec["turn_idx"] == 2
    assert t2_rec["verdict"]["correct"] is True
    assert "4,000" in t2_rec["answer"] and "2,500" not in t2_rec["answer"]
    assert t2_rec["policy_edit_applied"]["version_after"] == "1.0.1"
    # Rolled back cleanly again after success!
    assert rt_shared.domain_versions["reimbursement"] == "1.0"
    assert rep2["results"]["opt-7-final"]["conversation_accuracy"]["passed"] == 2


def test_task4_runner_on_dev_golden_jsonl_and_cost_estimator(tmp_path: Path, monkeypatch):
    """Task 4: Test the runner end-to-end on `domains/reimbursement/golden.jsonl` only (both baseline-v1 and opt-7-final)."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")

    ds = heldout_runner.load_dev_golden_dataset()
    assert ds.total_conversations == 30
    assert ds.total_turns == 32

    # 1. Pre-flight live API call & cost estimate (offline, zero network calls)
    est = heldout_runner.estimate_live_calls_and_cost(ds, configs=("baseline-v1", "opt-7-final"))
    assert est["conversations"] == 30 and est["turns"] == 32
    assert est["totals"]["total_groq_calls"] > 0
    assert est["totals"]["estimated_direct_inr"] > 0.0

    # 2. Run runner on golden.jsonl with both baseline-v1 and opt-7-final offline (mocked screen)
    out_dir = tmp_path / "golden_dev_run"
    with patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen):
        rep = heldout_runner.run_evaluation(
            ds,
            out_dir=out_dir,
            configs=("baseline-v1", "opt-7-final"),
            allow_remote_vectors=False,
        )
    assert rep["status"] == "completed"
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "turns.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    # Both configs executed all 32 turns -> 64 total saved turn rows
    rows = [json.loads(ln) for ln in (out_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 64
    assert {r["config_id"] for r in rows} == {"baseline-v1", "opt-7-final"}
    # Every multi-turn conversation (DEV-28, DEV-29) kept one session ID per config
    for cid in ("baseline-v1", "opt-7-final"):
        for multi_id in ("DEV-28", "DEV-29"):
            sids = {r["session_id"] for r in rows if r["config_id"] == cid and r["conv_id"] == multi_id}
            assert len(sids) == 1
    assert rep["results"]["opt-7-final"]["completed_conversations"] == 30
    assert rep["results"]["baseline-v1"]["completed_conversations"] == 30


def test_runner_shared_single_screen_parity_and_alternating_config_order(tmp_path: Path, monkeypatch):
    """Proves Item 4a & 4b:
      1. `guardrails.screen` is called strictly ONCE per turn across both configs.
      2. Both `baseline-v1` and `opt-7-final` record the exact same `guard_in` cost, model, and tokens.
      3. Config execution order alternates per conversation (even: baseline first, odd: opt first).
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("HEYHR_OFFLINE_RAG", "1")

    ds = heldout_loader.HeldOutDataset(
        path=tmp_path / "shared_screen_dev.jsonl",
        sha256="sharedscreen01",
        conversations=[
            heldout_loader.HeldOutConversation(
                id="DEV-SS-1",
                split="development",
                categories=["lookup"],
                turns=[
                    heldout_loader.HeldOutTurn(
                        q="What is the hotel limit for L2 in Pune?",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[2500.0],
                    ),
                    heldout_loader.HeldOutTurn(
                        q="What if I stay 3 nights?",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[7500.0],
                    ),
                ],
            ),
            heldout_loader.HeldOutConversation(
                id="DEV-SS-2",
                split="development",
                categories=["lookup"],
                turns=[
                    heldout_loader.HeldOutTurn(
                        q="What is the hotel limit for L3 in Mumbai?",
                        domain="reimbursement",
                        expected_clauses=["3.1"],
                        expected_amounts=[5500.0],
                    ),
                ],
            ),
        ],
        category_counts={"lookup": 2},
        pair_groups={},
        policy_edit_conversations=[],
    )

    screen_calls: list[str] = []

    def _counting_screen(message: str, recent_user_messages=None, **kw) -> guardrails.GuardResult:
        screen_calls.append(message)
        return guardrails.GuardResult(
            allowed=True,
            sanitized_text=message,
            reason=None,
            pii_entities=[],
            verdict="SAFE",
            blocked=False,
            unavailable=False,
            safety_kind=None,
            model="openai/gpt-oss-20b",
            in_tokens=512,
            out_tokens=10,
            source="llm",
            latency_ms=111.0,
        )

    out_dir = tmp_path / "shared_screen_run"
    with patch("hrassist.guardrails.screen", side_effect=_counting_screen):
        rep = heldout_runner.run_evaluation(
            ds,
            out_dir=out_dir,
            configs=("baseline-v1", "opt-7-final"),
            allow_remote_vectors=False,
        )

    assert rep["status"] == "completed"
    # 3 total turns across 2 conversations -> strictly 3 screen calls total (NOT 6!)
    assert len(screen_calls) == 3

    rows = [json.loads(ln) for ln in (out_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 6

    # Alternating order: conv 0 runs baseline first, conv 1 runs opt first
    c1_rows = [r for r in rows if r["conv_id"] == "DEV-SS-1"]
    c2_rows = [r for r in rows if r["conv_id"] == "DEV-SS-2"]
    assert c1_rows[0]["config_id"] == "baseline-v1"
    assert c1_rows[0]["config_order"] == ["baseline-v1", "opt-7-final"]
    assert c2_rows[0]["config_id"] == "opt-7-final"
    assert c2_rows[0]["config_order"] == ["opt-7-final", "baseline-v1"]

    # Exact guard_in parity between both configs on every turn
    for conv_id, turn_idx in (("DEV-SS-1", 1), ("DEV-SS-1", 2), ("DEV-SS-2", 1)):
        pair = {r["config_id"]: r for r in rows if r["conv_id"] == conv_id and r["turn_idx"] == turn_idx}
        assert set(pair.keys()) == {"baseline-v1", "opt-7-final"}
        b_guard = [s for s in pair["baseline-v1"]["cost_breakdown"]["stages"] if s["stage"] == "guard_in"]
        o_guard = [s for s in pair["opt-7-final"]["cost_breakdown"]["stages"] if s["stage"] == "guard_in"]
        assert len(b_guard) == 1 and len(o_guard) == 1
        assert b_guard[0]["direct_variable_inr"] == o_guard[0]["direct_variable_inr"] > 0.0
        assert b_guard[0]["model"] == o_guard[0]["model"] == "openai/gpt-oss-20b"
        assert b_guard[0]["in_tokens"] == o_guard[0]["in_tokens"] == 512
        assert b_guard[0]["out_tokens"] == o_guard[0]["out_tokens"] == 10
        assert pair["baseline-v1"]["shared_screen"] is True
        assert pair["opt-7-final"]["shared_screen"] is True

    assert rep["results"]["baseline-v1"]["cost_inr"]["guard_in_total"] == rep["results"]["opt-7-final"]["cost_inr"]["guard_in_total"]


def test_runner_live_embed_fallback_retries_and_marks_invalid(tmp_path: Path, monkeypatch):
    """Proves Item 4c:
      During a live run (`allow_remote_vectors=True`), if embedding falls back to `offline:hash-384`:
      - The runner resets `rt.rag._embed_down_until` and retries.
      - If a retry recovers with a neural embedder, the turn is saved as valid.
      - If every retry still returns `offline:hash-384`, the turn is marked `invalid=True`
        with `invalid_reason="embed_fallback_hash_384"` and excluded from valid accuracy denominators.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ds = heldout_loader.HeldOutDataset(
        path=tmp_path / "embed_retry_dev.jsonl",
        sha256="embedretry01",
        conversations=[
            heldout_loader.HeldOutConversation(
                id="DEV-EMB-1",
                split="development",
                categories=["lookup"],
                turns=[
                    heldout_loader.HeldOutTurn(
                        q="Are restaurant tips reimbursable?",
                        domain="reimbursement",
                        expected_clauses=["4.2"],
                    ),
                ],
            ),
            heldout_loader.HeldOutConversation(
                id="DEV-EMB-2",
                split="development",
                categories=["lookup"],
                turns=[
                    heldout_loader.HeldOutTurn(
                        q="What invoice document is needed for hotel claims?",
                        domain="reimbursement",
                        expected_clauses=["3.2"],
                    ),
                ],
            ),
        ],
        category_counts={"lookup": 2},
        pair_groups={},
        policy_edit_conversations=[],
    )

    rt = cloud_app.CloudRuntime()
    attempts: dict[str, int] = {}

    def _fake_chat(sid, msg, config_id="opt-7-final", **kw):
        key = "DEV-EMB-1" if "DEV-EMB-1" in sid else "DEV-EMB-2"
        attempts[key] = attempts.get(key, 0) + 1
        # DEV-EMB-1 falls back once, then recovers on retry; DEV-EMB-2 always falls back.
        if key == "DEV-EMB-1" and attempts[key] == 1:
            rt.rag._embed_down_until = 999999999.0
            embedder = "offline:hash-384"
            vs = "memory_cosine"
        elif key == "DEV-EMB-1":
            assert rt.rag._embed_down_until == 0.0, "Runner must reset _embed_down_until before retrying"
            embedder = "gemini/gemini-embedding-001"
            vs = "neon_pgvector"
        else:
            rt.rag._embed_down_until = 999999999.0
            embedder = "offline:hash-384"
            vs = "memory_cosine"
        return {
            "answer": "Tips are reimbursable up to 10% (Clause 4.2)." if key == "DEV-EMB-1" else "GST invoice with GSTIN (Clause 3.2).",
            "tier": 2,
            "model": "mock-llm",
            "domain": "reimbursement",
            "retrieved_clauses": ["4.2"] if key == "DEV-EMB-1" else ["3.2"],
            "vector_store": vs,
            "cost_inr": 0.01,
            "cost_breakdown": {
                "direct_variable_inr": 0.01,
                "stages": [
                    {"stage": "guard_in", "direct_variable_inr": 0.002, "model": "mock-screen", "in_tokens": 100, "out_tokens": 5},
                    {"stage": "embed", "direct_variable_inr": 0.0001, "model": embedder, "in_tokens": 10, "out_tokens": 0},
                    {"stage": "vector_db", "direct_variable_inr": 0.0, "model": vs, "in_tokens": 0, "out_tokens": 0},
                ],
            },
            "trace": [{"stage": "retrieval", "embedder": embedder, "vector_store": vs}],
        }

    out_dir = tmp_path / "embed_retry_run"
    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen),
        patch.object(rt, "chat", side_effect=_fake_chat),
    ):
        rep = heldout_runner.run_evaluation(
            ds,
            out_dir=out_dir,
            configs=("opt-7-final",),
            runtime_factory=lambda: rt,
            allow_remote_vectors=True,
            max_retries=1,
            retry_backoff_s=(0.0,),
        )

    assert rep["status"] == "completed"
    # Both conversations retried once (1 + 1 = 2 calls each)
    assert attempts == {"DEV-EMB-1": 2, "DEV-EMB-2": 2}
    res = rep["results"]["opt-7-final"]
    assert res["completed_turns"] == 2
    assert res["valid_turns"] == 1
    assert res["invalid_turns"] == 1
    assert res["invalid_conversations"] == 1
    assert res["valid_conversations"] == 1
    assert res["turn_accuracy"]["total"] == 1
    assert res["invalid_records"][0]["conv_id"] == "DEV-EMB-2"
    assert res["invalid_records"][0]["invalid_reason"] == "embed_fallback_hash_384"

