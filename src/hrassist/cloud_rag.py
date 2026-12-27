"""Serverless-Native Hybrid Vector + BM25 + RRF + 2-Stage Reranker RAG Pipeline.

Designed to run inside Vercel Python Serverless (~65 MB bundle, zero PyTorch/sentence-transformers bloat)
while delivering real neural semantic retrieval, Neon pgvector persistence, Reciprocal Rank Fusion (RRF),
and cross-signal + ambiguity-triggered listwise reranking:

1. Dense Vector Search:
   - Primary (live): Google AI Studio `gemini/gemini-embedding-001` (384-d Matryoshka, normalized,
     asymmetric RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY) via direct httpx REST calls.
   - Zero-cold-start vector cache: loads precomputed vectors from `domains/handbook/embeddings_cache.json`
     keyed by `sha256(model | clause | title | text)` and syncs new/edited chunks automatically.
   - Neon Postgres (`pgvector`) persistence: when `NEON_DATABASE_URL` / `POSTGRES_URL` / `DATABASE_URL`
     is configured, persists chunk vectors into `rag_chunk_embeddings` (using `vector(384)` if pgvector
     is available, or `JSONB` fallback) and serves an in-memory cosine mirror for sub-ms queries.
   - Offline / no-key fallback: deterministic 384-d signed char 3-5 gram + word 1-2 gram cosine
     (`offline:hash-384`), transparently reported (never mislabelled as neural).

2. Sparse BM25 Search:
   - Okapi BM25 (`k1=1.5, b=0.45`) with light suffix stemming and 3x title weighting.

3. Reciprocal Rank Fusion (RRF):
   - Fuses top-N dense vector ranks and top-N BM25 ranks (`w_vec/(60+r_vec) + w_bm25/(60+r_bm25)`).

4. Stage 2 Reranker (Top-8 RRF -> Top-K):
   - Computes calibrated cross-signal rerank score combining neural cosine, BM25, best-sentence
     lexical match (MaxSim over sentences), and title hit ratio.
   - Optional ambiguity-triggered LLM listwise cross-reranker when top-1 vector and top-1 BM25
     disagree with tight margin (metered honestly as `stage="rerank"` direct variable cost).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from . import config, llm, pg_conn
from .meter import embed_cost, llm_cost

EMBED_MODEL = "gemini/gemini-embedding-001"
EMBED_API_MODEL = "gemini-embedding-001"
EMBED_DIM = 384
RRF_K = 60.0

DEFAULT_CACHE_FILE = config.ROOT / "domains" / "handbook" / "embeddings_cache.json"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "get",
    "have", "how", "i", "if", "in", "is", "it", "may", "me", "my", "of", "on", "or", "our", "per",
    "please", "should", "that", "the", "their", "this", "to", "us", "we", "what", "when", "where",
    "which", "who", "will", "with", "you", "your",
})

_RERANK_SYSTEM = (
    "You are a precision HR policy reranker. Given a user query and numbered policy clauses, "
    "return ONLY a comma-separated list of the top 3 most relevant clause IDs in ranked order "
    "(most relevant first). Output clause IDs only, nothing else."
)


def _stem_light(tok: str) -> str:
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 4 and not tok.endswith(("ses", "xes", "zes")):
        return tok[:-1]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def tokenize(text: str, *, stem: bool = False) -> list[str]:
    toks = [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in _STOPWORDS]
    return [_stem_light(t) for t in toks] if stem else toks


def chunk_content_hash(chunk: dict[str, Any], model: str = EMBED_MODEL) -> str:
    raw = f"{model}|{chunk.get('domain','')}|{chunk.get('clause','')}|{chunk.get('title','')}|{chunk.get('text','')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    inv = 1.0 / norm
    return [x * inv for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _offline_hash_embed(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic, zero-dependency 384-d signed char 3-5 gram + word 1-2 gram cosine vector."""
    vec = [0.0] * dim
    clean = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not clean:
        return vec
    words = tokenize(clean, stem=True)
    # Word unigrams & bigrams (higher weight)
    for i, w in enumerate(words):
        h = int.from_bytes(hashlib.blake2b(f"w:{w}".encode("utf-8"), digest_size=4).digest(), "little")
        idx = h % dim
        sign = 1.0 if (h & 1) else -1.0
        vec[idx] += sign * 1.4
        if i + 1 < len(words):
            bg = f"b:{w}_{words[i+1]}"
            hb = int.from_bytes(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).digest(), "little")
            vec[hb % dim] += (1.0 if (hb & 1) else -1.0) * 1.1
    # Character 3-5 grams (helps typo & morphological similarity)
    padded = f" {clean[:600]} "
    for n in (3, 4):
        for i in range(0, max(0, len(padded) - n + 1)):
            g = padded[i : i + n]
            if g.strip():
                hc = int.from_bytes(hashlib.blake2b(f"c:{g}".encode("utf-8"), digest_size=4).digest(), "little")
                vec[hc % dim] += (1.0 if (hc & 1) else -1.0) * 0.35
    return _l2_normalize(vec)


def bm25_search(query: str, chunks: list[dict[str, Any]], top_k: int = 8) -> list[dict[str, Any]]:
    """Okapi BM25 sparse search with light suffix stemming and title boost."""
    if not chunks:
        return []
    q_raw = tokenize(query, stem=False)
    q_stem = tokenize(query, stem=True)
    q_toks = list(dict.fromkeys(q_raw + q_stem))
    if not q_toks:
        return [{**c, "score": 0.0, "bm25_score": 0.0, "norm_score": 0.0} for c in chunks[:top_k]]

    docs_toks = []
    for c in chunks:
        raw_str = f"{c.get('clause','')} {c.get('title','')} {c.get('title','')} {c.get('title','')} {c.get('text','')}"
        docs_toks.append(tokenize(raw_str, stem=False) + tokenize(raw_str, stem=True))
    n_docs = len(docs_toks)
    avg_dl = sum(len(d) for d in docs_toks) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs_toks:
        for w in set(d):
            df[w] += 1

    k1, b = 1.5, 0.45
    q_set = set(q_toks)
    q_stem_set = set(q_stem) or q_set
    scored = []
    for chunk, d_toks in zip(chunks, docs_toks):
        tf = Counter(d_toks)
        dl = len(d_toks) or 1
        bm25 = 0.0
        for w in q_set:
            if w in tf:
                idf = math.log(1.0 + (n_docs - df[w] + 0.5) / (df[w] + 0.5))
                bm25 += idf * ((tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))))
        title_toks = set(tokenize(chunk.get("title", ""), stem=True))
        title_hits = len(q_stem_set & title_toks)
        bm25 += 1.5 * title_hits
        overlap = len(q_stem_set & set(d_toks)) / max(1, len(q_stem_set))
        norm = min(1.0, (1.0 - math.exp(-bm25 / 5.5)) * 0.65 + overlap * 0.35)
        scored.append({**chunk, "score": bm25, "bm25_score": round(bm25, 4), "norm_score": norm})

    scored.sort(key=lambda x: (x["score"], x["norm_score"]), reverse=True)
    return scored[:top_k]


@dataclass
class SearchMeta:
    embedder: str
    vector_store: str
    fusion: str
    reranker: str
    embed_in_tokens: int = 0
    embed_cost_inr: float = 0.0
    embed_latency_ms: float = 0.0
    vector_db_latency_ms: float = 0.0
    retrieve_latency_ms: float = 0.0
    retrieve_cpu_s: float = 0.0
    rerank_model: str | None = None
    rerank_in_tokens: int = 0
    rerank_out_tokens: int = 0
    rerank_cost_inr: float = 0.0
    rerank_latency_ms: float = 0.0
    rerank_cpu_s: float = 0.0
    used_neural_vectors: bool = False
    used_llm_rerank: bool = False
    pgvector_backed: bool = False


class CloudHybridRAG:
    """Thread-safe Hybrid Vector + BM25 + RRF + 2-Stage Reranker engine for Vercel & local runtimes."""

    def __init__(self, cache_file: Path | None = None):
        self.cache_file = cache_file or DEFAULT_CACHE_FILE
        self._lock = threading.RLock()
        # Neural vectors keyed by content_hash (gemini-embedding-001)
        self._doc_vecs: dict[str, list[float]] = {}
        # Offline deterministic hash vectors keyed by content_hash
        self._offline_vecs: dict[str, list[float]] = {}
        # Query neural vector LRU cache
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._query_cache_max = 512
        # Neon Postgres vector store state
        self._pg_lock = threading.RLock()
        self._pg_conn: Any = None
        self._pg_checked = False
        self._pg_available = False
        self._pg_has_vector_ext = False
        self._pg_dsn: str | None = None
        # Track (content_hash, domain, policy_version) tuples already confirmed upserted into Neon
        self._pg_synced_keys: set[tuple[str, str, str]] = set()
        self._last_query_vector_store: str = "not_run"
        # Cooldown if Google embedding API transiently fails (avoid stalling every turn)
        self._embed_down_until = 0.0
        self._load_disk_cache()

    def close(self) -> None:
        """Close any persistent Neon Postgres connection held by this instance."""
        with self._pg_lock:
            self._reset_pg_conn()

    def delete_domain_version(self, domain: str, version: str) -> int:
        """Remove temporary or rolled-back `(domain, policy_version)` rows from Neon and local sync cache."""
        dom = (domain or "").strip()
        ver = (version or "").strip()
        if not dom or not ver:
            return 0
        with self._lock:
            self._pg_synced_keys = {k for k in self._pg_synced_keys if not (k[1] == dom and k[2] == ver)}
        if not self._resolve_pg_dsn() or not self._ensure_pg_schema():
            return 0
        try:
            with self._pg_lock:
                con, is_real = self._get_pg_conn(self._pg_dsn)
                if con is None:
                    return 0
                try:
                    cur = con.execute(
                        "DELETE FROM rag_chunk_embeddings WHERE model = %s AND domain = %s AND policy_version = %s",
                        (EMBED_MODEL, dom, ver),
                    )
                    return int(cur.rowcount or 0)
                finally:
                    if not is_real:
                        try:
                            con.close()
                        except Exception:
                            pass
        except Exception:
            with self._pg_lock:
                self._reset_pg_conn()
            return 0

    def _reset_pg_conn(self) -> None:
        con = self._pg_conn
        self._pg_conn = None
        if con is not None:
            try:
                con.close()
            except Exception:
                pass

    def _get_pg_conn(self, dsn: str | None = None):
        """Return a reusable autocommit psycopg connection to Neon (creating or reconnecting if closed/broken).

        Only persists genuine psycopg connections (with `.closed` & `.info`) so unit test stubs remain isolated.
        """
        target_dsn = dsn or self._pg_dsn or self._resolve_pg_dsn()
        if not target_dsn:
            return None, False
        with self._pg_lock:
            con = self._pg_conn
            if con is not None:
                if self._pg_dsn == target_dsn and not getattr(con, "closed", False) and not getattr(con, "broken", False):
                    return con, True
                self._reset_pg_conn()
            con = pg_conn.connect_pg(target_dsn, dict_rows=False, autocommit=True, connect_timeout=10)
            is_real_pg = hasattr(con, "closed") and hasattr(con, "info")
            if is_real_pg:
                self._pg_dsn = target_dsn
                self._pg_conn = con
            return con, is_real_pg

    def _google_api_key(self) -> str:
        if os.environ.get("HEYHR_OFFLINE_RAG", "").strip().lower() in ("1", "true", "yes"):
            return ""
        # During pytest offline unit runs, avoid accidental live Google network calls unless opted in
        if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HEYHR_ALLOW_LIVE_EMBED_IN_TEST", "") != "1":
            return ""
        return (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()

    def _resolve_pg_dsn(self) -> str | None:
        if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HEYHR_ALLOW_LIVE_PG_IN_TEST", "") != "1":
            return None
        for var in ("NEON_DATABASE_URL", "POSTGRES_URL", "DATABASE_URL"):
            val = (os.environ.get(var) or "").strip()
            if val.startswith(("postgres://", "postgresql://")):
                return val
        return None

    def _load_disk_cache(self) -> None:
        if not self.cache_file.exists():
            return
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if data.get("model") != EMBED_MODEL:
                return
            vecs = data.get("vectors") or {}
            loaded = 0
            with self._lock:
                for h, v in vecs.items():
                    if isinstance(v, list) and len(v) == EMBED_DIM:
                        self._doc_vecs[str(h)] = _l2_normalize([float(x) for x in v])
                        loaded += 1
        except Exception:
            pass

    def save_disk_cache(self, path: Path | None = None) -> int:
        out_p = path or self.cache_file
        with self._lock:
            payload = {
                "model": EMBED_MODEL,
                "dim": EMBED_DIM,
                "count": len(self._doc_vecs),
                "vectors": {k: [round(x, 6) for x in v] for k, v in sorted(self._doc_vecs.items())},
            }
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return len(payload["vectors"])

    def _ensure_pg_schema(self) -> bool:
        dsn = self._resolve_pg_dsn()
        if not dsn:
            return False
        if self._pg_checked and self._pg_dsn == dsn:
            return self._pg_available
        self._pg_dsn = dsn
        self._pg_checked = True
        try:
            with self._pg_lock:
                con, is_real = self._get_pg_conn(dsn)
                if con is None:
                    self._pg_available = False
                    self._pg_has_vector_ext = False
                    return False
                try:
                    # Fast 1-RTT readiness check: skip all DDL when vector ext + table + policy_version already exist
                    probe = con.execute(
                        """
                        SELECT
                            EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector') AS has_vec,
                            (to_regclass('public.rag_chunk_embeddings') IS NOT NULL) AS has_tbl,
                            EXISTS(
                                SELECT 1 FROM information_schema.columns
                                WHERE table_schema = 'public'
                                  AND table_name = 'rag_chunk_embeddings'
                                  AND column_name = 'policy_version'
                            ) AS has_ver
                        """
                    ).fetchone()
                    if probe and bool(probe[0]) and bool(probe[1]) and bool(probe[2]):
                        self._pg_has_vector_ext = True
                        self._pg_available = True
                        return True

                    has_vec = bool(probe[0]) if probe else False
                    if not has_vec:
                        try:
                            con.execute("CREATE EXTENSION IF NOT EXISTS vector")
                            has_vec = True
                        except Exception:
                            has_vec = False
                    self._pg_has_vector_ext = has_vec
                    if has_vec:
                        con.execute(
                            f"""
                            CREATE TABLE IF NOT EXISTS rag_chunk_embeddings (
                                content_hash TEXT NOT NULL,
                                model TEXT NOT NULL,
                                domain TEXT NOT NULL DEFAULT '',
                                policy_version TEXT NOT NULL DEFAULT '',
                                clause TEXT NOT NULL DEFAULT '',
                                embedding vector({EMBED_DIM}) NOT NULL,
                                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                                PRIMARY KEY (content_hash, model, domain, policy_version)
                            )
                            """
                        )
                    else:
                        con.execute(
                            """
                            CREATE TABLE IF NOT EXISTS rag_chunk_embeddings (
                                content_hash TEXT NOT NULL,
                                model TEXT NOT NULL,
                                domain TEXT NOT NULL DEFAULT '',
                                policy_version TEXT NOT NULL DEFAULT '',
                                clause TEXT NOT NULL DEFAULT '',
                                embedding_json JSONB NOT NULL,
                                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                                PRIMARY KEY (content_hash, model, domain, policy_version)
                            )
                            """
                        )
                    con.execute(
                        "ALTER TABLE rag_chunk_embeddings ADD COLUMN IF NOT EXISTS policy_version TEXT NOT NULL DEFAULT ''"
                    )
                    con.execute(
                        "CREATE INDEX IF NOT EXISTS idx_rag_chunk_emb_policy_ver ON rag_chunk_embeddings (model, domain, policy_version)"
                    )
                    self._pg_available = True
                finally:
                    if not is_real:
                        try:
                            con.close()
                        except Exception:
                            pass
        except Exception:
            with self._pg_lock:
                self._reset_pg_conn()
            self._pg_available = False
            self._pg_has_vector_ext = False
        return self._pg_available

    @staticmethod
    def _chunk_domain_version(
        chunk: dict[str, Any],
        *,
        policy_version: str | None = None,
        domain_versions: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        dom = str(chunk.get("domain") or "").strip()
        ver = str(
            chunk.get("policy_version")
            or (domain_versions or {}).get(dom)
            or policy_version
            or "1.0"
        ).strip()
        return dom, ver

    def _pg_existing_keys(self, keys: list[tuple[str, str, str]]) -> set[tuple[str, str, str]]:
        """Check in 1 RTT which `(content_hash, domain, policy_version)` rows already exist in Neon,
        so restarts skip redundant upserts while still guaranteeing missing/edited chunks get upserted.
        """
        if not keys or self._pg_conn is None or not self._pg_available:
            return set()
        hashes = [k[0] for k in keys]
        doms = [k[1] for k in keys]
        vers = [k[2] for k in keys]
        try:
            with self._pg_lock:
                con, _ = self._get_pg_conn(self._pg_dsn)
                if con is None:
                    return set()
                rows = con.execute(
                    """
                    SELECT e.content_hash, e.domain, e.policy_version
                    FROM rag_chunk_embeddings e
                    JOIN UNNEST(%s::text[], %s::text[], %s::text[]) AS k(content_hash, domain, policy_version)
                      ON e.content_hash = k.content_hash
                     AND e.domain = k.domain
                     AND e.policy_version = k.policy_version
                    WHERE e.model = %s
                    """,
                    (hashes, doms, vers, EMBED_MODEL),
                ).fetchall()
                return {(str(r[0]), str(r[1]), str(r[2])) for r in rows}
        except Exception:
            with self._pg_lock:
                self._reset_pg_conn()
            return set()

    def _pg_load_hashes(self, hashes: list[str]) -> dict[str, list[float]]:
        if not hashes or not self._ensure_pg_schema():
            return {}
        out: dict[str, list[float]] = {}
        try:
            with self._pg_lock:
                con, is_real = self._get_pg_conn(self._pg_dsn)
                if con is None:
                    return {}
                try:
                    col = "embedding::text" if self._pg_has_vector_ext else "embedding_json"
                    rows = con.execute(
                        f"SELECT content_hash, {col} FROM rag_chunk_embeddings WHERE model = %s AND content_hash = ANY(%s)",
                        (EMBED_MODEL, hashes),
                    ).fetchall()
                    for h, raw in rows:
                        vec = json.loads(raw) if isinstance(raw, str) else raw
                        if isinstance(vec, list) and len(vec) == EMBED_DIM:
                            out[str(h)] = _l2_normalize([float(x) for x in vec])
                finally:
                    if not is_real:
                        try:
                            con.close()
                        except Exception:
                            pass
        except Exception:
            with self._pg_lock:
                self._reset_pg_conn()
        return out

    def _pg_upsert_vectors(self, items: list[tuple[str, str, str, str, list[float]]]) -> bool:
        """Batch-upsert `(content_hash, domain, policy_version, clause, vector)` rows into Neon in 1 RTT."""
        if not items or not self._ensure_pg_schema():
            return False
        hashes = [h for h, _, _, _, _ in items]
        doms = [dom for _, dom, _, _, _ in items]
        vers = [ver for _, _, ver, _, _ in items]
        clauses = [cl for _, _, _, cl, _ in items]
        try:
            with self._pg_lock:
                for attempt in range(2):
                    con, is_real = self._get_pg_conn(self._pg_dsn)
                    if con is None:
                        return False
                    try:
                        if self._pg_has_vector_ext:
                            vecs = ["[" + ",".join(f"{x:.6f}" for x in vec) + "]" for _, _, _, _, vec in items]
                            con.execute(
                                """
                                INSERT INTO rag_chunk_embeddings (content_hash, model, domain, policy_version, clause, embedding, updated_at)
                                SELECT u.content_hash, %s, u.domain, u.policy_version, u.clause, u.embedding::vector, NOW()
                                FROM UNNEST(%s::text[], %s::text[], %s::text[], %s::text[], %s::text[])
                                  AS u(content_hash, domain, policy_version, clause, embedding)
                                ON CONFLICT (content_hash, model, domain, policy_version) DO UPDATE
                                  SET clause = EXCLUDED.clause,
                                      embedding = EXCLUDED.embedding,
                                      updated_at = NOW()
                                """,
                                (EMBED_MODEL, hashes, doms, vers, clauses, vecs),
                            )
                        else:
                            jvecs = [json.dumps([round(x, 6) for x in vec]) for _, _, _, _, vec in items]
                            con.execute(
                                """
                                INSERT INTO rag_chunk_embeddings (content_hash, model, domain, policy_version, clause, embedding_json, updated_at)
                                SELECT u.content_hash, %s, u.domain, u.policy_version, u.clause, u.embedding_json::jsonb, NOW()
                                FROM UNNEST(%s::text[], %s::text[], %s::text[], %s::text[], %s::text[])
                                  AS u(content_hash, domain, policy_version, clause, embedding_json)
                                ON CONFLICT (content_hash, model, domain, policy_version) DO UPDATE
                                  SET clause = EXCLUDED.clause,
                                      embedding_json = EXCLUDED.embedding_json,
                                      updated_at = NOW()
                                """,
                                (EMBED_MODEL, hashes, doms, vers, clauses, jvecs),
                            )
                        break
                    except Exception:
                        self._reset_pg_conn()
                        if attempt == 1 or not is_real:
                            return False
                    finally:
                        if not is_real:
                            try:
                                con.close()
                            except Exception:
                                pass
            with self._lock:
                for h, dom, ver, _, _ in items:
                    self._pg_synced_keys.add((h, dom, ver))
            return True
        except Exception:
            return False

    def _pgvector_search(
        self,
        q_vec: list[float],
        chunks: list[dict[str, Any]],
        *,
        policy_version: str | None = None,
        domain_versions: dict[str, str] | None = None,
    ) -> list[tuple[float, dict[str, Any]]] | None:
        """Run a real Neon pgvector `<=>` cosine search filtered strictly by `(domain, policy_version)`.

        Reuses a persistent autocommit connection (1 single network RTT per warm search, auto-reconnecting
        once on stale/broken connection). Returns ranked `(vec_sim, chunk)` pairs ONLY when the SQL query
        succeeds and covers candidate chunks; otherwise returns None so the caller falls back honestly to `memory_cosine`.
        """
        if not chunks or not self._ensure_pg_schema() or not self._pg_has_vector_ext:
            return None

        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        chunk_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for c in chunks:
            dom, ver = self._chunk_domain_version(c, policy_version=policy_version, domain_versions=domain_versions)
            h = chunk_content_hash(c)
            chunk_by_key[(h, dom, ver)] = c
            if (dom, ver) not in seen_pairs:
                seen_pairs.add((dom, ver))
                pairs.append((dom, ver))
        if not pairs:
            return None

        dom_list = [p[0] for p in pairs]
        ver_list = [p[1] for p in pairs]
        vstr = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
        sql = """
            SELECT e.content_hash, e.domain, e.policy_version, e.clause,
                   (1.0 - (e.embedding <=> %s::vector))::double precision AS vec_sim
            FROM rag_chunk_embeddings e
            JOIN UNNEST(%s::text[], %s::text[]) AS f(domain, policy_version)
              ON e.domain = f.domain AND e.policy_version = f.policy_version
            WHERE e.model = %s
            ORDER BY e.embedding <=> %s::vector ASC
            LIMIT %s
        """
        params = (vstr, dom_list, ver_list, EMBED_MODEL, vstr, max(len(chunks) * 2, 16))

        rows = None
        try:
            with self._pg_lock:
                for attempt in range(2):
                    con, is_real = self._get_pg_conn(self._pg_dsn)
                    if con is None:
                        return None
                    try:
                        rows = con.execute(sql, params).fetchall()
                        break
                    except Exception:
                        self._reset_pg_conn()
                        if attempt == 1 or not is_real:
                            return None
                    finally:
                        if not is_real:
                            try:
                                con.close()
                            except Exception:
                                pass
        except Exception:
            return None

        if not rows:
            return None

        matched: list[tuple[float, dict[str, Any]]] = []
        seen_hashes: set[tuple[str, str, str]] = set()
        for h, dom, ver, _cl, sim in rows:
            key = (str(h), str(dom), str(ver))
            c = chunk_by_key.get(key)
            if c is not None and key not in seen_hashes:
                seen_hashes.add(key)
                matched.append((max(0.0, float(sim)), c))
        if not matched:
            return None
        matched.sort(key=lambda x: x[0], reverse=True)
        return matched

    def _embed_documents_google(self, chunks: list[dict[str, Any]]) -> list[list[float]] | None:
        api_key = self._google_api_key()
        if not api_key or time.monotonic() < self._embed_down_until or not chunks:
            return None
        all_vecs: list[list[float]] = []
        # Google batchEmbedContents accepts up to 100 requests per batch
        batch_size = 64
        try:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                reqs = [
                    {
                        "model": f"models/{EMBED_API_MODEL}",
                        "content": {
                            "parts": [
                                {
                                    "text": f"Clause {c.get('clause','')} - {c.get('title','')}: {(c.get('text') or '')[:1800]}"
                                }
                            ]
                        },
                        "taskType": "RETRIEVAL_DOCUMENT",
                        "title": str(c.get("title") or "")[:120],
                        "outputDimensionality": EMBED_DIM,
                    }
                    for c in batch
                ]
                r = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_API_MODEL}:batchEmbedContents",
                    params={"key": api_key},
                    json={"requests": reqs},
                    timeout=15.0,
                )
                if r.status_code != 200:
                    self._embed_down_until = time.monotonic() + 30.0
                    return None
                embs = r.json().get("embeddings") or []
                if len(embs) != len(batch):
                    return None
                for e in embs:
                    vals = e.get("values") or []
                    if len(vals) != EMBED_DIM:
                        return None
                    all_vecs.append(_l2_normalize([float(x) for x in vals]))
            return all_vecs
        except Exception:
            self._embed_down_until = time.monotonic() + 30.0
            return None

    def _embed_query_google(self, query: str) -> tuple[list[float] | None, int, float]:
        """Embed one query with Google gemini-embedding-001 (LRU-cached). Returns (vec, in_tokens, latency_ms)."""
        norm_q = " ".join((query or "").strip().split())
        if not norm_q:
            return None, 0, 0.0
        with self._lock:
            cached = self._query_cache.get(norm_q)
            if cached is not None:
                self._query_cache.move_to_end(norm_q)
                return cached, 0, 0.0
        api_key = self._google_api_key()
        if not api_key or time.monotonic() < self._embed_down_until:
            return None, 0, 0.0
        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_API_MODEL}:embedContent",
                params={"key": api_key},
                json={
                    "model": f"models/{EMBED_API_MODEL}",
                    "content": {"parts": [{"text": norm_q[:1200]}]},
                    "taskType": "RETRIEVAL_QUERY",
                    "outputDimensionality": EMBED_DIM,
                },
                timeout=8.0,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                self._embed_down_until = time.monotonic() + 30.0
                return None, 0, lat_ms
            vals = (r.json().get("embedding") or {}).get("values") or []
            if len(vals) != EMBED_DIM:
                return None, 0, lat_ms
            vec = _l2_normalize([float(x) for x in vals])
            in_tok = max(1, config.count_tokens(norm_q))
            with self._lock:
                self._query_cache[norm_q] = vec
                self._query_cache.move_to_end(norm_q)
                while len(self._query_cache) > self._query_cache_max:
                    self._query_cache.popitem(last=False)
            return vec, in_tok, lat_ms
        except Exception:
            self._embed_down_until = time.monotonic() + 30.0
            return None, 0, (time.perf_counter() - t0) * 1000.0

    def active_ingest_embedding_metrics(self, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute exact one-time document embedding tokens and INR cost for the currently active chunks
        that have neural embeddings (whether freshly embedded or loaded from cache/Neon).
        """
        if not chunks:
            return {"model": EMBED_MODEL, "chunks": 0, "tokens": 0, "direct_cost_inr": 0.0}
        tok_total = 0
        neural_chunks = 0
        with self._lock:
            for c in chunks:
                if chunk_content_hash(c) in self._doc_vecs:
                    neural_chunks += 1
                    txt = f"Clause {c.get('clause','')} - {c.get('title','')}: {(c.get('text') or '')[:1800]}"
                    tok_total += max(1, config.count_tokens(txt))
        cost_inr = embed_cost(EMBED_MODEL, tok_total) if neural_chunks > 0 else 0.0
        return {
            "model": EMBED_MODEL if neural_chunks > 0 else "offline:hash-384",
            "chunks": neural_chunks,
            "tokens": tok_total,
            "direct_cost_inr": cost_inr,
        }

    def ensure_indexed(
        self,
        chunks: list[dict[str, Any]],
        *,
        allow_remote: bool = True,
        policy_version: str | None = None,
        domain_versions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Ensure every chunk has an offline hash vector AND (when key/Neon available) a neural vector
        synced into Neon Postgres (`rag_chunk_embeddings`) with its exact `(domain, policy_version)` —
        including pre-cached disk vectors even when nothing is newly embedded.
        """
        if not chunks:
            return {
                "total": 0,
                "neural_indexed": 0,
                "newly_embedded": 0,
                "newly_embedded_tokens": 0,
                "newly_embedded_cost_inr": 0.0,
                "active_ingest_tokens": 0,
                "active_ingest_cost_inr": 0.0,
                "pgvector_synced": False,
                "pg_upserted": 0,
            }
        missing_neural: list[tuple[str, dict[str, Any]]] = []
        with self._lock:
            for c in chunks:
                h = chunk_content_hash(c)
                if h not in self._offline_vecs:
                    self._offline_vecs[h] = _offline_hash_embed(f"{c.get('title','')} {c.get('text','')}")
                if h not in self._doc_vecs:
                    missing_neural.append((h, c))

        newly = 0
        newly_tokens = 0
        newly_cost_inr = 0.0
        if missing_neural and allow_remote:
            # 1. Try loading existing vectors from Neon Postgres first
            pg_hits = self._pg_load_hashes([h for h, _ in missing_neural])
            if pg_hits:
                with self._lock:
                    self._doc_vecs.update(pg_hits)
                missing_neural = [(h, c) for h, c in missing_neural if h not in pg_hits]

            # 2. Embed any remaining chunks via one Google batchEmbedContents call and meter exact doc tokens
            if missing_neural and self._google_api_key():
                vecs = self._embed_documents_google([c for _, c in missing_neural])
                if vecs:
                    with self._lock:
                        for (h, c), v in zip(missing_neural, vecs):
                            self._doc_vecs[h] = v
                            txt = f"Clause {c.get('clause','')} - {c.get('title','')}: {(c.get('text') or '')[:1800]}"
                            newly_tokens += max(1, config.count_tokens(txt))
                    newly = len(vecs)
                    newly_cost_inr = embed_cost(EMBED_MODEL, newly_tokens)

        # 3. Always upsert any unsynced vectors (including pre-cached disk vectors when newly == 0!) into Neon,
        # skipping rows already confirmed present in Neon via 1-RTT key check on cold starts.
        pg_synced = False
        pg_upserted = 0
        if allow_remote and self._resolve_pg_dsn() and self._ensure_pg_schema():
            candidate_upsert: list[tuple[str, str, str, str, list[float]]] = []
            with self._lock:
                for c in chunks:
                    h = chunk_content_hash(c)
                    vec = self._doc_vecs.get(h)
                    if vec is None:
                        continue
                    dom, ver = self._chunk_domain_version(
                        c, policy_version=policy_version, domain_versions=domain_versions
                    )
                    if (h, dom, ver) not in self._pg_synced_keys:
                        candidate_upsert.append((h, dom, ver, str(c.get("clause") or ""), vec))
            if candidate_upsert:
                already_in_pg = self._pg_existing_keys([(h, dom, ver) for h, dom, ver, _, _ in candidate_upsert])
                if already_in_pg:
                    with self._lock:
                        self._pg_synced_keys.update(already_in_pg)
                to_upsert = [item for item in candidate_upsert if (item[0], item[1], item[2]) not in already_in_pg]
                if to_upsert:
                    pg_synced = self._pg_upsert_vectors(to_upsert)
                    if pg_synced:
                        pg_upserted = len(to_upsert)
                else:
                    pg_synced = True
            else:
                pg_synced = True

        active_ing = self.active_ingest_embedding_metrics(chunks)
        return {
            "total": len(chunks),
            "neural_indexed": active_ing["chunks"],
            "newly_embedded": newly,
            "newly_embedded_tokens": newly_tokens,
            "newly_embedded_cost_inr": newly_cost_inr,
            "active_ingest_tokens": active_ing["tokens"],
            "active_ingest_cost_inr": active_ing["direct_cost_inr"],
            "pgvector_synced": bool(pg_synced and self._pg_has_vector_ext),
            "pg_upserted": pg_upserted,
        }

    def _llm_listwise_rerank(
        self, query: str, candidates: list[dict[str, Any]], top_k: int
    ) -> tuple[list[dict[str, Any]], str | None, int, int, float, float]:
        """Ambiguity-triggered listwise LLM cross-reranker (metered honestly as direct variable cost)."""
        rmodel = config.resolve_model("small")
        if not config.has_provider_api_key(rmodel):
            return candidates, None, 0, 0, 0.0, 0.0
        lines = []
        by_cid: dict[str, dict[str, Any]] = {}
        for c in candidates[:6]:
            cid = str(c.get("clause") or "").strip()
            by_cid[cid.upper()] = c
            lines.append(f"[{cid}] {c.get('title','')}: {(c.get('text') or '')[:190]}")
        prompt = f"Query: {query}\n\nClauses:\n" + "\n".join(lines)
        t0 = time.perf_counter()
        try:
            raw, itok, otok = llm.complete(rmodel, _RERANK_SYSTEM, prompt, max_tokens=48, temperature=0.0, reasoning_effort="low")
            lat_ms = (time.perf_counter() - t0) * 1000.0
            try:
                cost = llm_cost(rmodel, itok, otok)
            except Exception:
                cost = 0.0
            ordered: list[dict[str, Any]] = []
            seen: set[str] = set()
            for tok in re.findall(r"[A-Za-z]?\d+\.\d+", raw or ""):
                ku = tok.upper()
                if ku in by_cid and ku not in seen:
                    seen.add(ku)
                    item = dict(by_cid[ku])
                    item["llm_reranked"] = True
                    ordered.append(item)
            for c in candidates:
                ku = str(c.get("clause") or "").upper()
                if ku not in seen:
                    seen.add(ku)
                    ordered.append(c)
            return ordered, rmodel, itok, otok, cost, lat_ms
        except Exception:
            return candidates, None, 0, 0, 0.0, (time.perf_counter() - t0) * 1000.0

    def search(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 4,
        *,
        use_hosted_embed: bool = True,
        allow_llm_rerank: bool = False,
        policy_version: str | None = None,
        domain_versions: dict[str, str] | None = None,
    ) -> tuple[list[dict[str, Any]], SearchMeta]:
        """Run Hybrid Dense Vector + Sparse BM25 -> RRF Fusion -> 2-Stage Reranker.

        When Neon pgvector is available and neural vectors are active, dense search runs a real
        pgvector SQL query filtered by `(domain, policy_version)`. Results are labelled `neon_pgvector`
        ONLY when that SQL query actually served them; otherwise they are labelled `memory_cosine`.
        """
        if not chunks:
            return [], SearchMeta(
                embedder="none",
                vector_store="empty",
                fusion="rrf",
                reranker="none",
            )

        # Fast-path: skip repeated ensure_indexed() setup when all chunks are already indexed & synced
        needs_index = False
        with self._lock:
            for c in chunks:
                h = chunk_content_hash(c)
                if h not in self._offline_vecs or (use_hosted_embed and h not in self._doc_vecs):
                    needs_index = True
                    break
                if use_hosted_embed and self._pg_available:
                    dom, ver = self._chunk_domain_version(c, policy_version=policy_version, domain_versions=domain_versions)
                    if (h, dom, ver) not in self._pg_synced_keys:
                        needs_index = True
                        break
            if use_hosted_embed and not self._pg_checked and self._resolve_pg_dsn():
                needs_index = True
        if needs_index:
            self.ensure_indexed(
                chunks,
                allow_remote=use_hosted_embed,
                policy_version=policy_version,
                domain_versions=domain_versions,
            )
        pool_k = min(len(chunks), max(8, top_k * 2))

        # 1. Sparse BM25 candidates
        t_ret0 = time.perf_counter()
        c_ret0 = time.process_time()
        bm25_ranked = bm25_search(query, chunks, top_k=len(chunks))
        bm25_rank_by_id: dict[str, int] = {}
        bm25_info_by_id: dict[str, dict[str, Any]] = {}
        for rank, item in enumerate(bm25_ranked, start=1):
            cid_key = f"{item.get('domain','')}:{item.get('clause','')}"
            bm25_rank_by_id[cid_key] = rank
            bm25_info_by_id[cid_key] = item
        ret_lat_ms = (time.perf_counter() - t_ret0) * 1000.0
        ret_cpu_s = max(0.0, time.process_time() - c_ret0)

        # 2. Dense Vector candidates (real Gemini neural vectors when available, else offline hash cosine)
        used_neural = False
        embed_in_tok = 0
        embed_lat_ms = 0.0
        embed_inr = 0.0
        q_vec: list[float] | None = None

        with self._lock:
            all_have_neural = all(chunk_content_hash(c) in self._doc_vecs for c in chunks)

        if use_hosted_embed and all_have_neural and self._google_api_key():
            q_vec, embed_in_tok, embed_lat_ms = self._embed_query_google(query)
            if q_vec is not None:
                used_neural = True
                if embed_in_tok > 0:
                    embed_inr = embed_cost(EMBED_MODEL, embed_in_tok)

        if q_vec is None:
            q_vec = _offline_hash_embed(query)

        served_by_pgvector = False
        vdb_lat_ms = 0.0
        vec_scored: list[tuple[float, dict[str, Any]]] = []
        if used_neural and use_hosted_embed:
            t_vdb = time.perf_counter()
            pg_hits = self._pgvector_search(
                q_vec,
                chunks,
                policy_version=policy_version,
                domain_versions=domain_versions,
            )
            vdb_lat_ms = (time.perf_counter() - t_vdb) * 1000.0
            if pg_hits is not None:
                vec_scored = pg_hits
                served_by_pgvector = True

        if not served_by_pgvector:
            t_vdb_mem = time.perf_counter()
            c_vdb_mem = time.process_time()
            with self._lock:
                for c in chunks:
                    h = chunk_content_hash(c)
                    c_vec = self._doc_vecs.get(h) if used_neural else self._offline_vecs.get(h)
                    if c_vec is None:
                        c_vec = _offline_hash_embed(f"{c.get('title','')} {c.get('text','')}")
                    sim = max(0.0, _dot(q_vec, c_vec))
                    vec_scored.append((sim, c))
            vec_scored.sort(key=lambda x: x[0], reverse=True)
            vdb_lat_ms = (time.perf_counter() - t_vdb_mem) * 1000.0
            ret_cpu_s += max(0.0, time.process_time() - c_vdb_mem)

        vec_rank_by_id: dict[str, int] = {}
        vec_sim_by_id: dict[str, float] = {}
        for rank, (sim, item) in enumerate(vec_scored, start=1):
            cid_key = f"{item.get('domain','')}:{item.get('clause','')}"
            vec_rank_by_id[cid_key] = rank
            vec_sim_by_id[cid_key] = sim

        # 3. Reciprocal Rank Fusion (RRF) over top-pool_k from each leg
        cand_keys: list[str] = []
        seen_k: set[str] = set()
        for item in bm25_ranked[:pool_k]:
            k = f"{item.get('domain','')}:{item.get('clause','')}"
            if k not in seen_k:
                seen_k.add(k)
                cand_keys.append(k)
        for _, item in vec_scored[:pool_k]:
            k = f"{item.get('domain','')}:{item.get('clause','')}"
            if k not in seen_k:
                seen_k.add(k)
                cand_keys.append(k)

        w_vec = 0.58 if used_neural else 0.22
        w_bm25 = 1.0 - w_vec

        # 4. Stage 2 Cross-Signal Reranking (Neural Cosine + BM25 + Best-Sentence MaxSim + Title Match)
        t_rr = time.perf_counter()
        c_rr0 = time.process_time()
        q_stems = set(tokenize(query, stem=True))
        reranked: list[dict[str, Any]] = []
        for k in cand_keys:
            b_item = bm25_info_by_id[k]
            r_bm25 = bm25_rank_by_id.get(k, 1000)
            r_vec = vec_rank_by_id.get(k, 1000)
            rrf = (w_vec / (RRF_K + r_vec)) + (w_bm25 / (RRF_K + r_bm25))
            v_sim = float(vec_sim_by_id.get(k, 0.0))
            b_score = float(b_item.get("bm25_score", b_item.get("score", 0.0)))
            b_norm = float(b_item.get("norm_score", 0.0))

            # Sentence-level max overlap inside clause (catches rules embedded inside multi-sentence clauses)
            sents = [s for s in _SENT_SPLIT_RE.split(str(b_item.get("text") or "")) if s.strip()]
            best_sent = 0.0
            if q_stems and sents:
                for s in sents:
                    st = set(tokenize(s, stem=True))
                    ov = len(q_stems & st) / max(1, len(q_stems))
                    if ov > best_sent:
                        best_sent = ov
            title_stems = set(tokenize(str(b_item.get("title") or ""), stem=True))
            title_ratio = (len(q_stems & title_stems) / max(1, len(q_stems))) if q_stems else 0.0

            if used_neural:
                # Calibrate Gemini 384-d cosine (~0.50 OOS floor -> 0.72+ strong semantic match)
                cal_vec = max(0.0, min(1.0, (v_sim - 0.46) / 0.30))
                rr_score = min(1.0, 0.52 * cal_vec + 0.26 * b_norm + 0.14 * best_sent + 0.08 * title_ratio)
                # Blend calibrated neural + lexical score into norm_score so semantic paraphrases aren't suppressed
                eff_norm = max(b_norm, rr_score)
            else:
                rr_score = min(1.0, 0.14 * v_sim + 0.62 * b_norm + 0.14 * best_sent + 0.10 * title_ratio)
                eff_norm = b_norm

            enriched = dict(b_item)
            enriched["vec_sim"] = round(v_sim, 4)
            enriched["bm25_score"] = round(b_score, 4)
            enriched["rrf_score"] = round(rrf, 6)
            enriched["rerank_score"] = round(rr_score, 4)
            enriched["norm_score"] = round(eff_norm, 4)
            enriched["score"] = round(rr_score * 10.0 + rrf * 100.0, 4)
            enriched["used_neural_vectors"] = used_neural
            reranked.append(enriched)

        reranked.sort(key=lambda x: (x["rerank_score"], x["rrf_score"], x["bm25_score"]), reverse=True)
        rerank_lat_ms = (time.perf_counter() - t_rr) * 1000.0
        rerank_cpu_s = max(0.0, time.process_time() - c_rr0)

        # Optional Stage 2b: Ambiguity-triggered LLM listwise cross-reranker
        used_llm_rr = False
        rr_model = None
        rr_in = rr_out = 0
        rr_cost = 0.0
        if allow_llm_rerank and used_neural and len(reranked) >= 3:
            top1_vec_sim = float(vec_scored[0][0]) if vec_scored else 0.0
            top1_vec_k = f"{vec_scored[0][1].get('domain','')}:{vec_scored[0][1].get('clause','')}"
            top1_bm25_k = f"{bm25_ranked[0].get('domain','')}:{bm25_ranked[0].get('clause','')}"
            margin = abs(float(reranked[0]["rerank_score"]) - float(reranked[1]["rerank_score"]))
            if top1_vec_sim >= 0.58 and top1_vec_k != top1_bm25_k and margin < 0.045:
                reranked, rr_model, rr_in, rr_out, rr_cost, llm_rr_lat = self._llm_listwise_rerank(query, reranked, top_k)
                rerank_lat_ms += llm_rr_lat
                used_llm_rr = rr_model is not None

        # Label `neon_pgvector` ONLY if the pgvector SQL query actually served this search!
        vec_store = "neon_pgvector" if served_by_pgvector else "memory_cosine"
        self._last_query_vector_store = vec_store
        embed_label = EMBED_MODEL if used_neural else "offline:hash-384"
        rerank_label = f"llm_listwise:{rr_model}" if used_llm_rr else "hybrid-cross-rerank"
        backend_tag = f"hybrid:{embed_label}({vec_store})+bm25+rrf+{rerank_label}"

        final_hits = reranked[:top_k]
        for h in final_hits:
            h["rag_backend"] = backend_tag
            h["vector_store"] = vec_store

        meta = SearchMeta(
            embedder=embed_label,
            vector_store=vec_store,
            fusion="rrf_vector_bm25",
            reranker=rerank_label,
            embed_in_tokens=embed_in_tok,
            embed_cost_inr=embed_inr,
            embed_latency_ms=round(embed_lat_ms, 2),
            vector_db_latency_ms=round(vdb_lat_ms, 2),
            retrieve_latency_ms=round(ret_lat_ms, 2),
            retrieve_cpu_s=ret_cpu_s,
            rerank_model=rr_model,
            rerank_in_tokens=rr_in,
            rerank_out_tokens=rr_out,
            rerank_cost_inr=rr_cost,
            rerank_latency_ms=round(rerank_lat_ms, 2),
            rerank_cpu_s=rerank_cpu_s,
            used_neural_vectors=used_neural,
            used_llm_rerank=used_llm_rr,
            pgvector_backed=served_by_pgvector,
        )
        return final_hits, meta

    def status(self, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            neural_n = sum(1 for c in chunks if chunk_content_hash(c) in self._doc_vecs)
        has_key = bool(self._google_api_key())
        return {
            "mode": "hybrid_vector_bm25_rrf_rerank",
            "embedder": EMBED_MODEL if (has_key and neural_n > 0) else "offline:hash-384",
            "embed_dim": EMBED_DIM,
            "vector_store": self._last_query_vector_store if self._last_query_vector_store != "not_run" else "memory_cosine",
            "vector_store_configured": "neon_pgvector" if self._pg_has_vector_ext else "memory_cosine",
            "fusion": "reciprocal_rank_fusion",
            "reranker": "hybrid_cross_rerank+ambiguity_llm_listwise",
            "indexed_chunks": len(chunks),
            "neural_cached_chunks": neural_n,
            "google_embed_configured": has_key,
            "pgvector_enabled": self._pg_has_vector_ext,
        }
