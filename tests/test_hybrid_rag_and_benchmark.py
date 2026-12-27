"""Offline verification suite for:
  1. Serverless Hybrid Vector + BM25 + RRF + 2-Stage Reranker (`cloud_rag.py` + `cloud_app.py`)
  2. Hosted embedding (`gemini/gemini-embedding-001`) and LLM listwise reranker cost accounting (`meter.py`)
  3. 50-case Real-World Non-Rule RAG dataset integrity (`tests/data/real_world_rag_eval.jsonl`)
  4. Two-Track Balanced Benchmark (`eval_v2.run_balanced_benchmark`) with zero hardcoded baseline tokens
     and honest `measurement_basis` labelling + `/admin/eval/rag` RBAC.

Runs 100% offline with zero live LLM/embedding network calls.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from hrassist import auth, cloud_app, cloud_rag, eval_v2, guardrails, meter


def _make_unit_vec(hot_idx: int, dim: int = cloud_rag.EMBED_DIM) -> list[float]:
    v = [0.0] * dim
    v[hot_idx % dim] = 1.0
    return v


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
        model="groq/openai/gpt-oss-20b",
        in_tokens=500,
        out_tokens=10,
        source="llm",
        latency_ms=42.0,
    )


def test_default_handbook_precomputed_embeddings_cache_loads_zero_latency():
    """All 36 default handbook chunks must load precomputed 384-d Gemini vectors from disk without network."""
    rag = cloud_rag.CloudHybridRAG()
    chunks = cloud_app.rt.chunks
    assert len(chunks) >= 30
    info = rag.ensure_indexed(chunks, allow_remote=False)
    assert info["total"] == len(chunks)
    assert info["neural_indexed"] == len(chunks), "Expected every default handbook chunk to have a cached neural vector"
    assert info["newly_embedded"] == 0


def test_hybrid_rag_neural_vector_beats_zero_keyword_overlap_paraphrase(monkeypatch):
    """When real neural embeddings are active, a paraphrase with ZERO keyword overlap must rank #1 via RRF + Rerank."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setenv("HEYHR_ALLOW_LIVE_EMBED_IN_TEST", "1")

    chunks = [
        {"domain": "leave", "clause": "L4.1", "title": "Maternity and paternity leave", "text": "Eligible female employees receive 26 weeks of paid maternity leave."},
        {"domain": "reimbursement", "clause": "3.1", "title": "Hotel accommodation limits", "text": "Maximum reimbursable hotel tariff per night for L3 is Rs 5,500."},
        {"domain": "wfh", "clause": "W1.2", "title": "Home Office Broadband", "text": "Monthly broadband reimbursement of Rs 1,200 upon ISP bill."},
    ]
    rag = cloud_rag.CloudHybridRAG()
    # Seed distinct orthogonal neural vectors for each chunk
    for idx, c in enumerate(chunks):
        rag._doc_vecs[cloud_rag.chunk_content_hash(c)] = _make_unit_vec(idx)

    # Query has ZERO literal keyword overlap with "maternity", but its neural vector points at chunk 0 (L4.1)
    q_vec = [0.75 if i == 0 else (0.10 if i in (1, 2) else 0.0) for i in range(cloud_rag.EMBED_DIM)]
    q_vec = cloud_rag._l2_normalize(q_vec)

    with patch.object(rag, "_embed_query_google", return_value=(q_vec, 12, 85.0)):
        hits, meta = rag.search("Can I take time off if I am expecting a baby?", chunks, top_k=3, use_hosted_embed=True)

    assert meta.used_neural_vectors is True
    assert meta.embedder == cloud_rag.EMBED_MODEL
    assert meta.fusion == "rrf_vector_bm25"
    assert meta.embed_in_tokens == 12
    assert meta.embed_cost_inr == pytest.approx(meter.embed_cost(cloud_rag.EMBED_MODEL, 12), rel=1e-9)
    assert hits[0]["clause"] == "L4.1"
    assert hits[0]["vec_sim"] >= 0.90
    assert hits[0]["norm_score"] >= 0.50


def test_hybrid_rag_ambiguity_triggered_llm_listwise_reranker(monkeypatch):
    """When vector #1 and BM25 #1 disagree within tight rerank margin, listwise LLM reranker reorders & meters tokens."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("HEYHR_ALLOW_LIVE_EMBED_IN_TEST", "1")

    chunks = [
        {"domain": "reimbursement", "clause": "3.1", "title": "Hotel room limits", "text": "Hotel limit per night is Rs 5,500."},
        {"domain": "reimbursement", "clause": "3.2", "title": "Hotel bills and exclusions", "text": "Original GST invoice mandatory; minibar and laundry under 5 nights excluded."},
        {"domain": "reimbursement", "clause": "4.1", "title": "Daily meal allowance", "text": "Daily meal cap is Rs 1,200; alcohol is never reimbursed."},
    ]
    rag = cloud_rag.CloudHybridRAG()
    # Make vec scores almost tied between 3.1 and 3.2, with 3.1 slightly ahead on vector while 3.2 wins BM25
    v0 = cloud_rag._l2_normalize([0.70, 0.70] + [0.0] * (cloud_rag.EMBED_DIM - 2))
    v1 = cloud_rag._l2_normalize([0.69, 0.71] + [0.0] * (cloud_rag.EMBED_DIM - 2))
    v2 = cloud_rag._l2_normalize([0.10, 0.10, 0.98] + [0.0] * (cloud_rag.EMBED_DIM - 3))
    rag._doc_vecs[cloud_rag.chunk_content_hash(chunks[0])] = v0
    rag._doc_vecs[cloud_rag.chunk_content_hash(chunks[1])] = v1
    rag._doc_vecs[cloud_rag.chunk_content_hash(chunks[2])] = v2
    qv = cloud_rag._l2_normalize([0.72, 0.69] + [0.0] * (cloud_rag.EMBED_DIM - 2))

    with (
        patch.object(rag, "_embed_query_google", return_value=(qv, 10, 40.0)),
        patch("hrassist.llm.complete", return_value=("3.2, 3.1, 4.1", 180, 12)),
    ):
        hits, meta = rag.search("hotel minibar exclusion", chunks, top_k=3, use_hosted_embed=True, allow_llm_rerank=True)

    assert hits[0]["clause"] == "3.2"
    if meta.used_llm_rerank:
        assert meta.rerank_in_tokens == 180
        assert meta.rerank_out_tokens == 12
        assert meta.rerank_cost_inr > 0.0


def test_meter_classifies_gemini_embed_and_llm_rerank_as_direct_variable():
    """Both hosted Gemini embeddings and LLM listwise reranking must bill as direct_variable (never hidden)."""
    ec = meter.embed_cost("gemini/gemini-embedding-001", 1000)
    assert ec == pytest.approx(0.01275, rel=1e-9)
    row_e = meter.classify_stage_row("embed", "gemini/gemini-embedding-001", ec, in_tokens=1000)
    assert row_e["category"] == "direct_variable"
    assert row_e["direct_variable_inr"] == pytest.approx(ec, rel=1e-9)

    row_rr = meter.classify_stage_row("rerank", "groq/openai/gpt-oss-20b", 0.0015, in_tokens=180)
    assert row_rr["category"] == "direct_variable"
    assert row_rr["direct_variable_inr"] == pytest.approx(0.0015, rel=1e-9)


def test_health_exposes_rag_pipeline_status():
    client = TestClient(cloud_app.app)
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert "rag_pipeline" in data
    rp = data["rag_pipeline"]
    assert rp["mode"] == "hybrid_vector_bm25_rrf_rerank"
    assert rp["embed_dim"] == 384
    assert rp["fusion"] == "reciprocal_rank_fusion"
    assert rp["neural_cached_chunks"] == data["chunks"]


def test_real_world_rag_dataset_covers_all_7_policies_and_non_rule_tracks():
    cases = eval_v2.load_real_world_rag_cases()
    assert len(cases) == 50
    cats = {c["category"] for c in cases}
    assert cats == {"paraphrase_rag", "nuanced_rag", "policy_gap_oos", "hinglish_typo", "safety_and_security"}
    domains = {c["domain"] for c in cases}
    for required_dom in ("reimbursement", "leave", "wfh", "posh", "workplace_conduct", "relocation", "probation_exit"):
        assert required_dom in domains, f"Missing policy domain in real-world RAG suite: {required_dom}"


def test_balanced_benchmark_measures_both_tracks_and_live_baseline_honestly(monkeypatch):
    """When both opt and baseline execute (even with mocked LLM tokens), zero hardcoded 1019/137 or 220/50 are used."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sample_rw = eval_v2.load_real_world_rag_cases()[:10]

    def _fake_opt(sid, q, pre_screened=None):
        # Return realistic metered Tier 2 response with exact custom token counts (NOT 220/50)
        return {
            "answer": "Eligible female employees receive 26 weeks of paid maternity leave (Clause L4.1).",
            "tier": 2,
            "model": "groq/openai/gpt-oss-20b",
            "cache_hit": False,
            "retrieved_clauses": ["L4.1"],
            "in_tokens": 500 + 310,
            "out_tokens": 10 + 42,
            "cost_breakdown": {"direct_variable_inr": 0.003445 + 0.003049},
            "trace": [
                {"stage": "guard_in", "source": "llm", "model": "groq/openai/gpt-oss-20b", "in_tokens": 500, "out_tokens": 10, "cost_inr": 0.003445},
                {"stage": "retrieval", "embedder": "gemini/gemini-embedding-001", "reranker": "hybrid-cross-rerank", "in_tokens": 14, "out_tokens": 0, "cost_inr": 0.000179},
            ],
            "latency_ms": 310.0,
        }

    def _fake_base(sid, q, pre_screened=None):
        return {
            "answer": "Eligible female employees receive 26 weeks of paid maternity leave (Clause L4.1).",
            "tier": 3,
            "model": "groq/openai/gpt-oss-120b",
            "cache_hit": False,
            "retrieved_clauses": ["L4.1"],
            "in_tokens": 500 + 1340,
            "out_tokens": 10 + 165,
            "cost_breakdown": {"direct_variable_inr": 0.003445 + 0.025500},
            "trace": [
                {"stage": "guard_in", "source": "llm", "model": "groq/openai/gpt-oss-20b", "in_tokens": 500, "out_tokens": 10, "cost_inr": 0.003445},
            ],
            "embed_tokens": 14,
            "embed_cost_inr": 0.000179,
            "latency_ms": 1120.0,
        }

    res = eval_v2.run_balanced_benchmark(
        opt_chat_fn=_fake_opt,
        base_chat_fn=_fake_base,
        reimb_rules=cloud_app.rt.reimb_rules.rules,
        leave_rules=cloud_app.rt.leave_rules.rules,
        n_math_cases=4,
        seed=2026,
        real_world_cases=sample_rw[:2],
    )
    assert res["measurement_basis"] == "live_measured"
    assert res["baseline_mode"] == "live_measured"
    assert res["total_cases"] == 6
    assert res["tracks"]["real_world_rag"]["total_cases"] == 2
    assert res["tracks"]["dynamic_policy_math"]["total_cases"] == 4
    # Must reflect actual measured baseline tokens (1340-14 = 1326 in / 165 out), NEVER hardcoded 1019/137!
    b_track = res["tracks"]["real_world_rag"]["baseline"]
    assert b_track["avg_gen_in_tokens"] != 1019.0
    assert b_track["avg_gen_out_tokens"] == 165.0
    assert res["screening_included"] is True
    assert res["avg_screening_cost_inr"] > 0.003
    assert res["avg_embed_cost_inr"] > 0.0


def test_admin_eval_rag_endpoint_rbac_and_offline_contract(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    emp = TestClient(cloud_app.app)
    adm = TestClient(cloud_app.app)
    ec = auth.demo_employee_credentials()
    ac = auth.demo_admin_credentials()
    assert ec and ac
    assert emp.post("/auth/login", json={"email": ec[0], "password": ec[1], "expected_role": "employee"}).status_code == 200
    assert adm.post("/auth/login", json={"email": ac[0], "password": ac[1], "expected_role": "admin"}).status_code == 200

    # Employee is blocked (403)
    assert emp.post("/admin/eval/rag", json={"n_math_cases": 5, "run_base_live": False}).status_code == 403

    with patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen):
        r = adm.post("/admin/eval/rag", json={"n_math_cases": 5, "run_base_live": False})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["suite"] == "balanced_live_v3"
        assert d["tracks"]["real_world_rag"]["total_cases"] == 50
        assert d["tracks"]["dynamic_policy_math"]["total_cases"] == 5
        assert "rag_pipeline" in d


def test_cloud_rag_upserts_cached_vectors_to_neon_even_when_newly_embedded_is_zero(monkeypatch):
    """Cached disk vectors MUST be upserted into Neon with `(domain, policy_version)` even when newly_embedded == 0."""
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    monkeypatch.setenv("HEYHR_ALLOW_LIVE_PG_IN_TEST", "1")

    chunks = [
        {"domain": "reimbursement", "clause": "3.1", "title": "Hotel", "text": "Hotel limit Rs 5,500."},
        {"domain": "leave", "clause": "L2.1", "title": "Casual Leave", "text": "8 days casual leave."},
    ]
    rag = cloud_rag.CloudHybridRAG()
    # Pre-populate disk-cached neural vectors (simulating embeddings_cache.json load -> newly_embedded == 0)
    for i, c in enumerate(chunks):
        rag._doc_vecs[cloud_rag.chunk_content_hash(c)] = _make_unit_vec(i)

    upserted_batches = []

    def _fake_upsert(items):
        upserted_batches.append(list(items))
        for h, dom, ver, _cl, _v in items:
            rag._pg_synced_keys.add((h, dom, ver))
        return True

    with (
        patch.object(rag, "_ensure_pg_schema", return_value=True),
        patch.object(rag, "_pg_upsert_vectors", side_effect=_fake_upsert),
    ):
        rag._pg_has_vector_ext = True
        info = rag.ensure_indexed(
            chunks,
            allow_remote=True,
            policy_version="1.0",
            domain_versions={"reimbursement": "1.2", "leave": "1.0"},
        )
        assert info["newly_embedded"] == 0
        assert info["pg_upserted"] == 2
        assert len(upserted_batches) == 1
        by_clause = {cl: (dom, ver) for (_h, dom, ver, cl, _v) in upserted_batches[0]}
        assert by_clause["3.1"] == ("reimbursement", "1.2")
        assert by_clause["L2.1"] == ("leave", "1.0")


def test_cloud_rag_labels_neon_pgvector_only_when_filtered_pgvector_query_served_results(monkeypatch):
    """`vector_store == 'neon_pgvector'` MUST appear ONLY when `_pgvector_search` (filtered by domain + policy_version)
    actually served the search; falling back to in-memory cosine MUST label `memory_cosine`.
    """
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setenv("NEON_DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    monkeypatch.setenv("HEYHR_ALLOW_LIVE_EMBED_IN_TEST", "1")
    monkeypatch.setenv("HEYHR_ALLOW_LIVE_PG_IN_TEST", "1")

    chunks = [
        {"domain": "reimbursement", "clause": "3.1", "title": "Hotel accommodation limits", "text": "Hotel cap L3 Metro Rs 5,500."},
        {"domain": "reimbursement", "clause": "4.1", "title": "Daily meal allowance", "text": "Meal cap L3 Metro Rs 1,200."},
    ]
    rag = cloud_rag.CloudHybridRAG()
    h0 = cloud_rag.chunk_content_hash(chunks[0])
    h1 = cloud_rag.chunk_content_hash(chunks[1])
    rag._doc_vecs[h0] = _make_unit_vec(0)
    rag._doc_vecs[h1] = _make_unit_vec(1)
    rag._pg_synced_keys.add((h0, "reimbursement", "2.1"))
    rag._pg_synced_keys.add((h1, "reimbursement", "2.1"))
    qv = _make_unit_vec(0)

    executed_sql = []

    class _FakeCursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def __init__(self, rows):
            self._rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            executed_sql.append((sql, params))
            return _FakeCursor(self._rows)

    # Case 1: Filtered pgvector SQL query succeeds and serves rows -> MUST be labelled neon_pgvector
    pg_rows = [
        (h0, "reimbursement", "2.1", "3.1", 0.91),
        (h1, "reimbursement", "2.1", "4.1", 0.42),
    ]
    with (
        patch.object(rag, "_ensure_pg_schema", return_value=True),
        patch.object(rag, "_embed_query_google", return_value=(qv, 8, 25.0)),
        patch("psycopg.connect", return_value=_FakeConn(pg_rows)),
    ):
        rag._pg_has_vector_ext = True
        rag._pg_available = True
        rag._pg_dsn = "postgresql://user:pass@localhost:5432/db"
        hits, meta = rag.search(
            "hotel limit",
            chunks,
            top_k=2,
            use_hosted_embed=True,
            policy_version="2.1",
            domain_versions={"reimbursement": "2.1"},
        )
        assert meta.vector_store == "neon_pgvector"
        assert meta.pgvector_backed is True
        assert hits[0]["clause"] == "3.1"
        assert hits[0]["vector_store"] == "neon_pgvector"
        assert any("policy_version" in sql and "<=>" in sql for sql, _ in executed_sql)
        assert any(params and ["reimbursement"] in params and ["2.1"] in params for _, params in executed_sql)

    # Case 2: pgvector SQL query fails -> falls back to memory cosine -> MUST be labelled memory_cosine!
    with (
        patch.object(rag, "_ensure_pg_schema", return_value=True),
        patch.object(rag, "_embed_query_google", return_value=(qv, 8, 25.0)),
        patch("psycopg.connect", side_effect=RuntimeError("pg timeout")),
    ):
        rag._pg_has_vector_ext = True
        rag._pg_available = True
        hits2, meta2 = rag.search(
            "hotel limit",
            chunks,
            top_k=2,
            use_hosted_embed=True,
            policy_version="2.1",
            domain_versions={"reimbursement": "2.1"},
        )
        assert meta2.vector_store == "memory_cosine"
        assert meta2.pgvector_backed is False
        assert hits2[0]["vector_store"] == "memory_cosine"


def test_no_hardcoded_baseline_or_220_50_tokens_when_offline(monkeypatch):
    """Without a live LLM API key, baseline and Tier-2 fallback MUST report 'not measured' / 0 tokens — never 1019/137 or 220/50."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen):
        # 1. _chat_baseline must NOT invent 140/145 output tokens or 0.01999 cost offline
        b = cloud_app.rt.chat("s-base-off", "What is the hotel cap for L3 in Mumbai?", config_id="baseline-v1")
        assert b["baseline_measured"] is False
        assert b["baseline_status"] == "not measured"
        assert b["variable_cost_inr"] is None

        # 2. run_anti_overfitting_eval without base_chat_fn must NOT synthesize baseline-v1 or 220/50 tokens
        ev = eval_v2.run_anti_overfitting_eval(
            chat_fn=lambda sid, q: cloud_app.rt.chat(sid, q, config_id="opt-7-final", write_cache=False),
            reimb_rules=cloud_app.rt.reimb_rules.rules,
            leave_rules=cloud_app.rt.leave_rules.rules,
            n_cases=25,
            seed=2026,
            active_domains=cloud_app.rt.active_domains,
        )
        assert ev["baseline_mode"] == "not measured"
        assert ev["baseline_direct_cost_inr"] == "not measured"
        assert ev["direct_savings_vs_base_pct"] == "not measured"
        assert all(r["config_id"] != "baseline-v1" for r in ev["eval_runs"])
        # No assumed 220/50 tokens injected for offline extractive fallbacks
        llm_stages = [s for s in ev["by_stage"] if s["stage"] == "llm"]
        assert all(s["in_tokens"] == 0 and s["out_tokens"] == 0 for s in llm_stages)
        # Retrieval hit rate and refusal accuracy are measured (float in [0,1]) or "not measured"
        assert isinstance(ev["retrieval_hit_rate"], float) or ev["retrieval_hit_rate"] == "not measured"
        assert isinstance(ev["refusal_accuracy"], float) or ev["refusal_accuracy"] == "not measured"

        # 3. BYO eval without live baseline must report baseline_status="not measured" and savings_pct=None
        byo = eval_v2.evaluate_byo_questions(
            ["What is the hotel cap for L3 in Mumbai?"],
            opt_chat_fn=lambda sid, q: cloud_app.rt.chat(sid, q, config_id="opt-7-final", write_cache=False),
            base_chat_fn=None,
        )
        assert byo["baseline_status"] == "not measured"
        assert byo["base_total_direct_inr"] is None
        assert byo["savings_pct"] is None


def test_step6_document_embedding_ingestion_metered_and_all_9_cost_components_present(monkeypatch):
    """Step 6: Document embedding is metered at ingestion and included in amortized_ingest_inr & all_in_inr,
    alongside infrastructure, screening, query embedding, vector DB, retrieval, reranking, context, and LLM.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setenv("HEYHR_ALLOW_LIVE_EMBED_IN_TEST", "1")

    # 1. Verify active handbook document-embedding ingestion metering
    emb_metrics = cloud_app.rt.rag.active_ingest_embedding_metrics(cloud_app.rt.chunks)
    assert emb_metrics["chunks"] == len(cloud_app.rt.chunks)
    assert emb_metrics["tokens"] > 0
    expected_ingest_direct = meter.embed_cost(cloud_rag.EMBED_MODEL, emb_metrics["tokens"])
    assert emb_metrics["direct_cost_inr"] == pytest.approx(expected_ingest_direct, rel=1e-9)
    assert emb_metrics["direct_cost_inr"] > 0.0

    # 2. Verify newly embedded chunks during ensure_indexed() meter token & INR ingestion cost
    fresh_rag = cloud_rag.CloudHybridRAG()
    new_chunks = [
        {"domain": "benefits", "clause": "B1.1", "title": "Wellness", "text": "Annual wellness stipend is Rs 10,000."},
    ]
    with patch.object(fresh_rag, "_embed_documents_google", return_value=[_make_unit_vec(0)]):
        idx_info = fresh_rag.ensure_indexed(new_chunks, allow_remote=True, policy_version="1.0")
    assert idx_info["newly_embedded"] == 1
    assert idx_info["newly_embedded_tokens"] > 0
    assert idx_info["newly_embedded_cost_inr"] == pytest.approx(
        meter.embed_cost(cloud_rag.EMBED_MODEL, idx_info["newly_embedded_tokens"]), rel=1e-9
    )
    assert idx_info["active_ingest_tokens"] == idx_info["newly_embedded_tokens"]
    assert idx_info["active_ingest_cost_inr"] == pytest.approx(idx_info["newly_embedded_cost_inr"], rel=1e-9)

    # 3. Verify a RAG turn emits ALL 9 cost components in cost_breakdown["stages"] and reconciles all_in_inr
    with (
        patch("hrassist.guardrails.screen", side_effect=_safe_mock_screen),
        patch.object(cloud_app.rt.rag, "_embed_query_google", return_value=(_make_unit_vec(0), 11, 30.0)),
        patch("hrassist.llm.complete", return_value=("Original GST invoice with GSTIN is mandatory (Clause 3.2).", 280, 24)),
        monkeypatch.context() as mctx,
    ):
        mctx.setenv("GROQ_API_KEY", "fake-groq-key")
        res = cloud_app.rt.chat(
            "s-step6-all9",
            "What exact invoice elements must be printed on a hotel GST bill for audit?",
            config_id="opt-7-final",
            write_cache=False,
        )
    cb = res["cost_breakdown"]
    assert cb["amortized_ingest_inr"] > 0.0
    assert cb["fixed_infra_inr"] > 0.0
    assert cb["direct_variable_inr"] > 0.0
    assert cb["all_in_inr"] == pytest.approx(
        cb["direct_variable_inr"] + cb["fixed_infra_inr"] + cb["amortized_ingest_inr"], rel=1e-9
    )
    stage_names = {s["stage"] for s in cb["stages"]}
    required_9 = {"guard_in", "embed", "vector_db", "retrieve", "rerank", "context", "llm", "infra_alloc", "ingest_alloc"}
    missing = required_9 - stage_names
    assert not missing, f"Missing metered stage(s) on RAG turn: {missing} (got {stage_names})"
    # Context stage MUST remain strictly Rs 0 telemetry (never double-billed!)
    ctx_rows = [s for s in cb["stages"] if s["stage"] == "context"]
    assert all(s["direct_variable_inr"] == 0.0 and s["local_estimate_inr"] == 0.0 for s in ctx_rows)


def test_savings_calculation_with_clearly_labelled_fake_baseline_and_opt_costs():
    """Unit test of savings arithmetic using clearly labelled FAKE/SYNTHETIC baseline and optimised costs.
    These numbers are strictly synthetic test inputs — NOT measured model costs.
    """
    fake_pt = {
        "price_date": "2026-12-25",
        "usd_inr": 85.0,
        "models": {},
        "embedding": {},
        "reranker": {},
        "compute": {"inr_per_cpu_second": 0.0005, "basis": "fake_test"},
        "infra": {
            "monthly_inr": 3000.0,
            "expected_monthly_queries": 10000,  # Rs 0.30 / turn
            "includes_local_compute": True,
            "basis": "fake_test",
        },
        "ingestion": {"expected_lifetime_queries": 50000, "basis": "fake_test"},
    }

    # 1. Exact reconciliation & savings formulas in meter.compare_to_baseline (fake numbers)
    fake_base = meter.compute_cost_metrics(
        conversations=10,
        turns=10,
        correct_conversations=8,
        direct_variable_total_inr=1.00,
        local_estimate_total_inr=0.02,
        amortized_ingest_total_inr=0.01,
        pt=fake_pt,
    )
    fake_opt = meter.compute_cost_metrics(
        conversations=10,
        turns=10,
        correct_conversations=10,
        direct_variable_total_inr=0.25,
        local_estimate_total_inr=0.01,
        amortized_ingest_total_inr=0.01,
        pt=fake_pt,
    )
    cmp = meter.compare_to_baseline(fake_opt, fake_base)
    # Direct savings: (1.00 - 0.25) / 1.00 = 75.0%
    assert cmp["direct_variable_savings_pct"] == pytest.approx(75.0, rel=1e-9)
    # All-in savings (including Rs 3.00 fixed infra + Rs 0.01 amortized ingest):
    # base = 4.01, opt = 3.26 -> (4.01 - 3.26) / 4.01 = 18.70324...%
    assert fake_base["all_in_total_inr"] == pytest.approx(4.01, rel=1e-9)
    assert fake_opt["all_in_total_inr"] == pytest.approx(3.26, rel=1e-9)
    assert cmp["all_in_savings_pct"] == pytest.approx((4.01 - 3.26) / 4.01 * 100.0, rel=1e-9)
    # Cost-per-correct savings: base = 4.01/8 = 0.50125, opt = 3.26/10 = 0.326
    expected_cpc_sav = ((4.01 / 8.0) - (3.26 / 10.0)) / (4.01 / 8.0) * 100.0
    assert cmp["cost_per_correct_savings_pct"] == pytest.approx(expected_cpc_sav, rel=1e-9)
    assert cmp["accuracy_diff_pp"] == pytest.approx(20.0, rel=1e-9)

    # 2. End-to-end eval_v2.run_balanced_benchmark savings arithmetic with clearly labelled fake costs
    fake_cases = [
        {
            "id": f"FAKE-{i}",
            "category": "paraphrase_rag",
            "domain": "leave",
            "question": f"Fake question {i}",
            "any_of_groups": [["26"], ["week"]],
            "expected_clauses": ["L4.1"],
        }
        for i in range(1, 5)
    ]

    def _fake_base_chat(sid, q, pre_screened=None):
        return {
            "answer": "Eligible female employees receive 26 weeks of paid maternity leave (Clause L4.1).",
            "tier": 3,
            "model": "fake-test-baseline",
            "cache_hit": False,
            "retrieved_clauses": ["L4.1"],
            "in_tokens": 1000,
            "out_tokens": 100,
            "cost_breakdown": {
                "direct_variable_inr": 0.0200,
                "amortized_ingest_inr": 0.0010,
                "fixed_infra_inr": 0.3000,
                "local_estimate_inr": 0.0,
            },
            "trace": [],
            "latency_ms": 500.0,
        }

    def _fake_opt_chat(sid, q, pre_screened=None):
        return {
            "answer": "Eligible female employees receive 26 weeks of paid maternity leave (Clause L4.1).",
            "tier": 2,
            "model": "fake-test-opt",
            "cache_hit": False,
            "retrieved_clauses": ["L4.1"],
            "in_tokens": 250,
            "out_tokens": 25,
            "cost_breakdown": {
                "direct_variable_inr": 0.0050,
                "amortized_ingest_inr": 0.0010,
                "fixed_infra_inr": 0.3000,
                "local_estimate_inr": 0.0,
            },
            "trace": [],
            "latency_ms": 120.0,
        }

    ev = eval_v2.run_balanced_benchmark(
        opt_chat_fn=_fake_opt_chat,
        base_chat_fn=_fake_base_chat,
        reimb_rules=None,
        leave_rules=None,
        n_math_cases=0,
        real_world_cases=fake_cases,
    )
    # Direct: fake base 0.0200 vs fake opt 0.0050 -> exact 75.0% saving
    assert ev["baseline_direct_cost_inr"] == pytest.approx(0.0200, abs=1e-6)
    assert ev["avg_direct_cost_inr"] == pytest.approx(0.0050, abs=1e-6)
    assert ev["direct_savings_vs_base_pct"] == pytest.approx(75.0, abs=0.05)
    opt_run = next(r for r in ev["eval_runs"] if r["config_id"] == "opt-7-final")
    base_run = next(r for r in ev["eval_runs"] if r["config_id"] == "baseline-v1")
    assert opt_run["vs_baseline"]["direct_variable_savings_pct"] == pytest.approx(75.0, abs=0.05)
    expected_all_in_sav = (
        (base_run["cost_breakdown"]["all_in_total_inr"] - opt_run["cost_breakdown"]["all_in_total_inr"])
        / base_run["cost_breakdown"]["all_in_total_inr"]
        * 100.0
    )
    assert opt_run["vs_baseline"]["all_in_savings_pct"] == pytest.approx(expected_all_in_sav, abs=0.05)
    assert opt_run["cost_breakdown"]["amortized_ingest_total_inr"] == pytest.approx(0.0040, rel=1e-9)



