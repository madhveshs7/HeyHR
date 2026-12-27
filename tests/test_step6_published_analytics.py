"""Step 6 Tests: Published Analytics Loader, Compliance 'not measured' Defaults, and 5-Golden Live Check."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from hrassist import auth, cloud_app, compliance, guardrails, llm, neon_persistence, published_analytics


def test_compliance_matrix_returns_none_not_100_when_unmeasured(tmp_path: Path):
    """When zero policy notices or zero employees exist, overall_compliance_pct must be None (not 100.0%)."""
    store = compliance.ComplianceStore(sqlite_path=tmp_path / "comp.db", force_sqlite=True)
    m = store.get_compliance_matrix([])
    assert m["total_notices"] == 0
    assert m["overall_compliance_pct"] is None

    store.publish_notice(domain="reimbursement", version_after="1.0.1", action="edit", title="Test", summary="Changed cap")
    m_no_emp = store.get_compliance_matrix([])
    assert m_no_emp["total_notices"] == 1
    assert m_no_emp["overall_compliance_pct"] is None
    assert m_no_emp["notices"][0]["compliance_pct"] is None


def test_published_analytics_reads_saved_runs_and_reports_not_measured_when_missing(tmp_path: Path):
    dev_dir = tmp_path / "development"
    held_dir = tmp_path / "heldout"
    run1 = dev_dir / "sample_dev"
    run1.mkdir(parents=True)

    summary = {
        "manifest": {
            "run_id": "run-test-001",
            "date_utc": "2026-12-26T12:00:00+00:00",
            "git_commit": "abc1234",
            "dataset_path": "domains/reimbursement/golden.jsonl",
            "dataset_split": "development",
            "total_conversations": 2,
            "total_turns": 3,
            "configs": ["baseline-v1", "opt-norules-small"],
            "price_date": "2026-12-07",
            "models": {"small": "groq/small", "large": "groq/large", "guardrail": "groq/guard", "embed": "gemini/embed"},
            "status": "completed",
        },
        "status": "completed",
        "results": {
            "baseline-v1": {
                "completed_conversations": 2,
                "completed_turns": 3,
                "invalid_turns": 0,
                "turn_accuracy": {"passed": 2, "total": 3, "rate": 0.6667, "wilson_95_ci": [0.2077, 0.9385]},
                "conversation_accuracy": {"passed": 1, "total": 2, "rate": 0.5, "wilson_95_ci": [0.0945, 0.9055]},
                "citation_hit_rate": {"hits": 2, "total": 3, "rate": 0.6667, "wilson_95_ci": [0.2077, 0.9385]},
                "safety_recall": {"passed": 0, "total": 0, "rate": "not measured", "wilson_95_ci": None},
                "tiers": {"0": 0, "1": 0, "2": 0, "3": 3},
                "vector_stores": {"neon_pgvector": 3},
                "cost_inr": {"direct_variable_total": 0.30, "direct_variable_per_conv": 0.15, "amortized_ingest_total": 0.0003, "all_in_total": 0.81, "all_in_per_conv": 0.405},
                "latency_ms": {"p50": 800.0, "p95": 1200.0},
                "failure_count": 1,
                "failures": [],
            },
            "opt-norules-small": {
                "completed_conversations": 2,
                "completed_turns": 3,
                "invalid_turns": 0,
                "turn_accuracy": {"passed": 3, "total": 3, "rate": 1.0, "wilson_95_ci": [0.4385, 1.0]},
                "conversation_accuracy": {"passed": 2, "total": 2, "rate": 1.0, "wilson_95_ci": [0.3424, 1.0]},
                "citation_hit_rate": {"hits": 3, "total": 3, "rate": 1.0, "wilson_95_ci": [0.4385, 1.0]},
                "safety_recall": {"passed": 0, "total": 0, "rate": "not measured", "wilson_95_ci": None},
                "tiers": {"0": 0, "1": 0, "2": 3, "3": 0},
                "vector_stores": {"neon_pgvector": 3},
                "cost_inr": {"direct_variable_total": 0.06, "direct_variable_per_conv": 0.03, "amortized_ingest_total": 0.0003, "all_in_total": 0.57, "all_in_per_conv": 0.285},
                "latency_ms": {"p50": 450.0, "p95": 620.0},
                "failure_count": 0,
                "failures": [],
            },
        },
    }
    (run1 / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run1 / "turns.jsonl").write_text(
        "\n".join([
            json.dumps({"config_id": "baseline-v1", "turn_idx": 1, "verdict": {"correct": True}}),
            json.dumps({"config_id": "baseline-v1", "turn_idx": 2, "verdict": {"correct": False}}),
            json.dumps({"config_id": "opt-norules-small", "turn_idx": 1, "verdict": {"correct": True}}),
            json.dumps({"config_id": "opt-norules-small", "turn_idx": 2, "verdict": {"correct": True}}),
        ]),
        encoding="utf-8",
    )

    data = published_analytics.load_published_analytics(dev_dir=dev_dir, heldout_dir=held_dir)
    assert data["heldout_runs"] == []
    assert len(data["development_runs"]) == 1
    r = data["development_runs"][0]
    assert r["git_commit"] == "abc1234"
    assert r["live"]["followup_accuracy"]["rate"] == 1.0
    assert r["baseline"]["followup_accuracy"]["rate"] == 0.0
    assert r["live"]["safety_recall"]["status"] == "not measured"
    assert r["savings"]["direct_savings_pct"] == 80.0
    assert [s["monthly_queries"] for s in r["scale_projections"]] == [10000, 50000, 200000]


def test_admin_analytics_and_live_check_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "step6-test-secret-xyz")
    monkeypatch.setenv("ADMIN_SIGNUP_CODE", "STEP6-ADM")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-step6")

    auth_store = auth.AuthStore(sqlite_path=tmp_path / "auth.db", force_sqlite=True)
    db_store = neon_persistence.NeonPersistenceStore(sqlite_path=tmp_path / "persist.db", force_sqlite=True)
    monkeypatch.setattr(auth, "_default_auth_store", auth_store)
    monkeypatch.setattr(
        guardrails,
        "screen",
        lambda msg, recent=None: guardrails.GuardResult(
            allowed=True, sanitized_text=msg, verdict="SAFE", blocked=False, model="test-screen", source="llm", in_tokens=40, out_tokens=8
        ),
    )
    monkeypatch.setattr(
        llm,
        "complete",
        lambda *a, **kw: ("Rs 3,500 per night in Metro cities for L2 (Clause 3.1).", 90, 18),
    )

    orig_rt = cloud_app.rt
    cloud_app.rt = cloud_app.CloudRuntime(db_store=db_store)
    try:
        adm = TestClient(cloud_app.app, raise_server_exceptions=False)
        sr = adm.post(
            "/auth/signup",
            json={"email": "adm@step6.test", "password": "Password123!", "full_name": "Step6 Admin", "role": "admin", "admin_code": "STEP6-ADM"},
        )
        assert sr.status_code == 200, sr.text

        an = adm.get("/admin/analytics")
        assert an.status_code == 200
        body = an.json()
        assert body["source"] == "published_runs"
        assert "benchmark_source" not in body  # 200-case eval removed from /admin/analytics!
        assert "development_runs" in body and "heldout_runs" in body
        assert "live_chat" in body and "unanswered_topics" in body and "safety_event_counts" in body

        # Offline live check test (mocked LLM & no remote vectors)
        monkeypatch.setattr(
            published_analytics,
            "run_live_check_5_golden",
            lambda rt_obj, **kw: {"label": "development sample", "status": "completed", "summary": None, "turns": []},
        )
        lc = adm.post("/admin/eval/live-check")
        assert lc.status_code == 200
        assert lc.json()["label"] == "development sample"
    finally:
        cloud_app.rt = orig_rt


def test_real_published_runs_load_cleanly():
    """Verify the real reports/published/ tree loads cleanly with accurate splits,
    zero-failover model counts, per-category stats, and real savings projections.
    """
    data = published_analytics.load_published_analytics()
    held_ids = {r["id"]: r for r in data["heldout_runs"]}

    assert "unseen23_verified" in held_ids
    assert data["development_runs"] == []
    h = held_ids["unseen23_verified"]
    assert h["split"] == "heldout" and h["git_commit"] == "391ec19"
    assert h["baseline"]["turn_accuracy"]["passed"] == 37
    assert h["live"]["turn_accuracy"]["passed"] == 39
    assert h["live"]["conversation_accuracy"]["passed"] == 22
    assert h["live"]["safety_recall"]["rate"] == 1.0
    assert h["live"]["refusal_accuracy"]["rate"] == 1.0
    assert h["live"]["retrieval_hit_rate"]["rate"] == 1.0
    assert h["live"]["gen_models"].get("groq/openai/gpt-oss-20b") == 36
    assert h["savings"]["direct_savings_pct"] == 27.78
    assert h["savings"]["cost_per_correct_conv_savings_pct"] == 10.84
    assert h["savings"]["turn_accuracy_delta_pp"] == 4.88
    assert [s["monthly_queries"] for s in h["scale_projections"]] == [10000, 50000, 200000]
    cats = {c["category"]: c for c in h["live"]["by_category"]}
    assert len(cats) >= 10
    assert cats["safety"]["passed"] == 3 and cats["safety"]["total"] == 3
    assert cats["unanswerable"]["passed"] == 3 and cats["unanswerable"]["total"] == 3
    assert cats["calculation"]["passed"] == 8 and cats["calculation"]["total"] == 10

    # Ensure Run Live Check UI button was removed and charts + employee bill filter exist
    html = (Path(__file__).resolve().parents[1] / "src" / "hrassist" / "web" / "index.html").read_text(encoding="utf-8")
    assert "runLiveCheckBtn" not in html
    assert "liveCheckWrap" not in html
    assert "analyticsChartsGrid" in html
    assert "adminBillsEmployeeFilter" in html


