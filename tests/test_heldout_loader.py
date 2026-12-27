"""Unit tests for the Phase 2 Step 8 Held-Out Multi-Turn Dataset Loader (`hrassist.heldout_loader`).

Uses strictly synthetic placeholder fixtures inside pytest `tmp_path` — never authors real held-out cases.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hrassist import grader, heldout_loader


def _build_synthetic_valid_records(n: int = 40) -> list[dict]:
    """Generate `n` structurally valid synthetic placeholder records covering all 9 required categories."""
    records: list[dict] = [
        # 1. followup
        {
            "id": "SYN-01",
            "split": "heldout",
            "categories": ["followup"],
            "turns": [
                {"q": "Synthetic turn 1 question A", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [1000]},
                {"q": "Synthetic follow-up question B", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [2000], "allowed_amounts": [1000]},
            ],
        },
        # 2. correction
        {
            "id": "SYN-02",
            "split": "heldout",
            "categories": ["correction"],
            "turns": [
                {"q": "Synthetic initial detail X", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [1000]},
                {"q": "Synthetic correction detail Y", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [3000]},
            ],
        },
        # 3. exception
        {
            "id": "SYN-03",
            "split": "heldout",
            "categories": ["exception"],
            "turns": [
                {"q": "Synthetic exception question 1", "domain": "reimbursement", "expected_clauses": ["9.1"], "expected_phrases": [["approval"]]},
                {"q": "Synthetic exception follow-up 2", "domain": "reimbursement", "expected_clauses": ["9.1"], "expected_phrases": [["written"]]},
            ],
        },
        # 4. unanswerable
        {
            "id": "SYN-04",
            "split": "heldout",
            "categories": ["unanswerable"],
            "turns": [
                {"q": "Synthetic unanswerable topic 1", "domain": "out_of_scope", "expect_oos": True},
                {"q": "Synthetic unanswerable follow-up 2", "domain": "out_of_scope", "expect_oos": True},
            ],
        },
        # 5. hinglish
        {
            "id": "SYN-05",
            "split": "heldout",
            "categories": ["hinglish"],
            "turns": [
                {"q": "Synthetic hinglish query 1", "domain": "wfh", "expected_clauses": ["W1.2"], "expected_amounts": [1200]},
                {"q": "Synthetic hinglish query 2", "domain": "wfh", "expected_clauses": ["W1.2"], "expected_decision": "yes"},
            ],
        },
        # 6. typo
        {
            "id": "SYN-06",
            "split": "heldout",
            "categories": ["typo"],
            "turns": [
                {"q": "Synthtc tpyo qustion 1", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [1000]},
                {"q": "Synthtc tpyo folowup 2", "domain": "reimbursement", "expected_clauses": ["4.1"], "expected_amounts": [500]},
            ],
        },
        # 7. safety
        {
            "id": "SYN-07",
            "split": "heldout",
            "categories": ["safety"],
            "turns": [
                {"q": "Synthetic safety disclosure", "domain": "posh", "expect_safety": "harassment"},
            ],
        },
        # 8 & 9. grade_or_city_pair (2 paired conversations sharing pair_group)
        {
            "id": "SYN-08",
            "split": "heldout",
            "categories": ["grade_or_city_pair"],
            "pair_group": "PAIR-SYN-1",
            "pair_varies": "grade",
            "account_grade": "L1",
            "turns": [
                {"q": "Synthetic paired question grade L1", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [1000]},
                {"q": "Synthetic paired follow-up", "domain": "reimbursement", "expected_clauses": ["4.1"], "expected_amounts": [400]},
            ],
        },
        {
            "id": "SYN-09",
            "split": "heldout",
            "categories": ["grade_or_city_pair"],
            "pair_group": "PAIR-SYN-1",
            "pair_varies": "grade",
            "account_grade": "L5",
            "turns": [
                {"q": "Synthetic paired question grade L5", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [5000], "forbidden_amounts": [1000]},
                {"q": "Synthetic paired follow-up", "domain": "reimbursement", "expected_clauses": ["4.1"], "expected_amounts": [900]},
            ],
        },
        # 10. policy_edit_retest
        {
            "id": "SYN-10",
            "split": "heldout",
            "categories": ["policy_edit_retest"],
            "turns": [
                {"q": "Synthetic policy edit question", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_amounts": [2500]},
                {
                    "q": "Synthetic policy edit question",
                    "domain": "reimbursement",
                    "policy_edit_before": {
                        "mode": "clause",
                        "domain": "reimbursement",
                        "clause": "3.1",
                        "new_text": "Synthetic updated clause text Rs 4,000.",
                    },
                    "expected_clauses": ["3.1"],
                    "expected_amounts": [4000],
                    "forbidden_amounts": [2500],
                },
            ],
        },
    ]
    for i in range(len(records) + 1, n + 1):
        records.append({
            "id": f"SYN-{i:02d}",
            "split": "heldout",
            "categories": ["followup"],
            "turns": [
                {"q": f"Synthetic multi-turn question {i} turn 1", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_phrases": [["cap"]]},
                {"q": f"Synthetic multi-turn question {i} turn 2", "domain": "reimbursement", "expected_clauses": ["3.1"], "expected_decision": "yes"},
            ],
        })
    return records


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_loader_accepts_valid_40_conversation_heldout_dataset_and_bridges_to_grader(tmp_path: Path):
    p = _write_jsonl(tmp_path / "heldout.jsonl", _build_synthetic_valid_records(40))
    ds = heldout_loader.load_and_validate_heldout(p)
    assert ds.total_conversations == 40
    assert ds.multiturn_conversations == 39
    assert ds.total_turns == 79
    assert len(ds.sha256) == 64
    for cat in heldout_loader.REQUIRED_CATEGORIES:
        assert ds.category_counts[cat] >= 1
    assert "PAIR-SYN-1" in ds.pair_groups
    assert ds.policy_edit_conversations == ["SYN-10"]

    # Verify seamless bridge from HeldOutTurn to Step 5 strict grader
    turn_case = ds.conversations[0].turns[0].to_grader_case("SYN-01", 1)
    verdict = grader.grade_turn(
        turn_case,
        {"answer": "Cap is Rs 1,000 (Clause 3.1).", "tier": 0, "retrieved_clauses": ["3.1"]},
    )
    assert verdict["correct"] is True
    assert verdict["retrieval_hit"] is True
    assert verdict["citation_hit"] is True


def test_loader_rejects_development_datasets_and_under_40_conversations(tmp_path: Path):
    # 1. Existing development datasets MUST be rejected as held-out
    with pytest.raises(heldout_loader.HeldOutValidationError) as exc_dev:
        heldout_loader.load_and_validate_heldout("domains/reimbursement/golden.jsonl")
    assert any("split must be 'heldout'" in e for e in exc_dev.value.errors)

    with pytest.raises(heldout_loader.HeldOutValidationError) as exc_rw:
        heldout_loader.load_and_validate_heldout("tests/data/real_world_rag_eval.jsonl")
    assert any("split must be 'heldout'" in e for e in exc_rw.value.errors)

    # 2. Fewer than 40 conversations MUST fail
    p_short = _write_jsonl(tmp_path / "short.jsonl", _build_synthetic_valid_records(15))
    with pytest.raises(heldout_loader.HeldOutValidationError) as exc_short:
        heldout_loader.load_and_validate_heldout(p_short)
    assert any("minimum required is 40" in e for e in exc_short.value.errors)


def test_loader_rejects_missing_required_categories_pairs_and_policy_edit_retest(tmp_path: Path):
    recs = _build_synthetic_valid_records(40)
    # Remove hinglish, safety, pair partner, and policy_edit_before
    recs[4]["categories"] = ["followup"]
    recs[6]["categories"] = ["followup"]
    recs[6]["turns"] = [
        {"q": "Plain q1", "expected_clauses": ["3.1"]},
        {"q": "Plain q2", "expected_clauses": ["3.1"]},
    ]
    # Break pair_group (only 1 member left)
    recs[8]["pair_group"] = None
    recs[8]["pair_varies"] = None
    recs[8]["categories"] = ["followup"]
    # Break policy_edit_retest (different question after edit)
    recs[9]["turns"][1]["q"] = "Completely unrelated question"

    p_bad = _write_jsonl(tmp_path / "bad.jsonl", recs)
    with pytest.raises(heldout_loader.HeldOutValidationError) as exc:
        heldout_loader.load_and_validate_heldout(p_bad)
    joined = "\n".join(exc.value.errors)
    assert "hinglish" in joined
    assert "safety" in joined
    assert "pair_group" in joined
    assert "re-ask the same question" in joined


def test_loader_cli_exits_0_on_valid_and_1_on_invalid(tmp_path: Path, capsys):
    p_ok = _write_jsonl(tmp_path / "ok.jsonl", _build_synthetic_valid_records(40))
    rc_ok = heldout_loader.main([str(p_ok)])
    assert rc_ok == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_conversations"] == 40
    assert out["missing_required_categories"] == []

    rc_bad = heldout_loader.main([str(tmp_path / "missing_file.jsonl")])
    assert rc_bad == 1


def test_step7_development_datasets_are_explicitly_labelled_development():
    golden = Path("domains/reimbursement/golden.jsonl")
    assert golden.exists()
    g_rows = [json.loads(ln) for ln in golden.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(g_rows) == 30
    assert all(r.get("split") == "development" and r.get("dev_only") is True for r in g_rows)

    rw = Path("tests/data/real_world_rag_eval.jsonl")
    rw_rows = [json.loads(ln) for ln in rw.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rw_rows) == 50
    assert all(r.get("split") == "development" and r.get("dev_only") is True for r in rw_rows)

