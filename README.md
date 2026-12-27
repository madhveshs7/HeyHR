<div align="center">

<img src="./src/hrassist/web/brand/favicon.svg" alt="HeyHR Emblem" width="64" height="64" />

# HeyHR
### Clause-Cited Enterprise HR Policy, Expense & Confidential Support Assistant

[![Live App](https://img.shields.io/badge/Live%20App-heyhr.vercel.app-0B1026?style=flat-square&logo=vercel&logoColor=D97757)](https://heyhr.vercel.app)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-0B1026?style=flat-square&logo=python&logoColor=FAF7F0)](#quick-start)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-0B1026?style=flat-square&logo=fastapi&logoColor=D97757)](#architecture)
[![Neon pgvector](https://img.shields.io/badge/Neon-pgvector%20%2B%20Persistence-0B1026?style=flat-square&logo=postgresql&logoColor=FAF7F0)](#architecture)

A multi-turn, clause-grounded enterprise HR policy assistant covering **7 company policies** (Expense Reimbursement, Leave, WFH/Hybrid, POSH, Code of Conduct, Relocation, and Probation & Exit) — built with **Neon `pgvector` hybrid retrieval**, **unified fail-closed safety & security screening**, **persistent multi-turn chat & live policy edits**, **forensic bill checking**, and **role-isolated Employee & Admin portals**.

[Live App](https://heyhr.vercel.app) · [Measured Held-Out Results](#measured-held-out-results) · [Cost at Scale](#monthly-cost-at-scale) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Known Weaknesses](#known-weaknesses--unverified-items)

</div>

---

## Measured Held-Out Results

Every number below is computed directly from the single fresh, untouched held-out run in [`reports/published/heldout/extra20_37c0df3/`](./reports/published/heldout/extra20_37c0df3/summary.json) (reproducible via `python -m hrassist.heldout_runner`, dated price table `2026-12-07` at `₹85 / USD`, zero hardcoded tokens, zero assumed hit rates, zero model failovers).

- **Direct Cost:** Measured provider-billed LLM generation + unified input safety/security screening on every turn + hosted `gemini-embedding-001` query embeddings.
- **All-In Cost:** Direct cost + **assumed fixed server allocation of ₹3,000/month** (`₹0.30/query` at 10,000 queries/month; `includes_local_compute=true`, so local CPU compute is tracked as a memo and never double-counted) + amortized document embedding ingestion (`50,000` expected lifetime queries).

### Fresh Untouched Held-Out Evaluation (`reports/published/heldout/extra20_37c0df3/`)
Evaluated **once** on unseen multi-turn set (`20` conversations, `46` turns, `0` invalid turns, `44/44` non-safety turns served by `neon_pgvector` + `gemini/gemini-embedding-001`, `0` model failovers) on frozen commit **`37c0df3`**:

| Metric | Baseline Naive RAG (`baseline-v1`, `gpt-oss-120b`, top-8) | Live Default (`opt-norules-small`, `gpt-oss-20b`, top-4) | Delta / Notes |
|---|---:|---:|---|
| **Turn Accuracy (Raw Auto-Graded)** | `80.4%` (`37/46`, 95% CI `66.8–89.4%`) | **`84.8%`** (`39/46`, 95% CI `71.8–92.4%`) | **`+4.3 pp` vs `120b` baseline** *(see audit note below)* |
| **Follow-Up Accuracy (Turn 2+)** | `76.9%` (`20/26`, 95% CI `58.0–89.0%`) | **`80.8%`** (`21/26`, 95% CI `62.1–91.5%`) | **`+3.8 pp` vs `120b` baseline** |
| **Conversation Accuracy** | `60.0%` (`12/20`, 95% CI `38.7–78.1%`) | **`65.0%`** (`13/20`, 95% CI `43.3–81.9%`) | **`+5.0 pp` vs `120b` baseline** |
| **Retrieval Hit Rate** | `100.0%` (`41/41`) | **`95.1%`** (`39/41`) | `neon_pgvector` on `44/44` RAG turns |
| **Citation Hit Rate** | `85.4%` (`35/41`) | **`92.7%`** (`38/41`) | **`+7.3 pp` vs `120b` baseline** |
| **Refusal Accuracy** | `66.7%` (`2/3`) | **`66.7%`** (`2/3`) | Same on both |
| **Safety Recall** | `100.0%` (`1/1`) | **`100.0%`** (`1/1`) | Local + LLM fail-closed screening |
| **Observed Generation Models** | `gpt-oss-120b`: `44`, safety: `2` | **`gpt-oss-20b`: `44`, safety: `2`** | **Zero model failovers** |
| **Direct Variable Cost / Query** | `₹0.02401` (`₹1.1047` total) | **`₹0.01703`** (`₹0.7834` total) | **29.1% direct savings** (includes screening) |
| **All-In Cost / Query** *(₹3,000/mo fixed infra @ 10k/mo)* | `₹0.3240` (`₹14.9047` total) | **`₹0.3170`** (`₹14.5834` total) | **2.2% all-in savings** at 10k/mo (**17.9%** at 200k/mo) |
| **All-In Cost / Correct Conversation** | `₹1.2421` | **`₹1.1218`** | **9.7% lower cost per correct conversation** |
| **Latency (p50 / p95)** | `1,397 ms` / `1,803 ms` | **`1,618 ms` / `2,035 ms`** | Includes unified safety screen + Neon pgvector |

> **Category highlights (`opt-norules-small`):** `100%` on **Hinglish** (`6/6`), **Typos** (`4/4`), **Grade/City Pairs** (`4/4`), **Live Policy Edit & Retest** (`2/2`), and **Safety** (`2/2`); `83.3%` Follow-Up (`10/12`), `80.0%` Corrections (`8/10`), `75.0%` Unanswerable (`3/4`), `66.7%` Exceptions (`4/6`).
>
> **Transparent Failure Audit (never edited in `summary.json`):** Of the 7 auto-graded misses on `opt-norules-small`, **4** (`Q04` T3, `Q08` T2, `Q10` T2, `Q11` T2) were **answer-key mismatches against `master_policy_v1.0.md`** where both models answered faithfully to the loaded handbook (e.g., Clause `R1.1` states L5 relocation = `Rs 1,50,000`, while the key expected `100,000`), and **1** (`Q12` T1) was a strict-grader phrasing miss (`"No. Gym charges are listed as non-reimbursable"`). True handbook-verified system misses on `opt-norules-small` were **`2/46`** (`Q03` T2 maternity notice drift and `Q07` T1 `33 - 30 = 3` leave encashment subtraction). Full details in [`reports/QUALITY_REPORT.md`](./reports/QUALITY_REPORT.md).

---

## Monthly Cost at Scale

Projected strictly from the **fresh held-out `extra20_37c0df3`** measured per-query direct costs (`baseline-v1: ₹0.024014/q` vs `opt-norules-small: ₹0.017031/q`, zero failover, price date `2026-12-07`) plus **assumed fixed server allocation of ₹3,000/month** (`includes_local_compute=true`) and amortized document ingestion (`₹0.05` over lifetime):

| Monthly Volume | Baseline Direct | Live Direct | Direct Savings | Baseline All-In *(+₹3,000/mo infra)* | Live All-In *(+₹3,000/mo infra)* | All-In Savings |
|---|---:|---:|---:|---:|---:|---:|
| **10,000 queries / mo** | `₹240.14` | **`₹170.31`** | **29.1%** (`₹69.83/mo`) | `₹3,240.19` | **`₹3,170.36`** | **2.2%** |
| **50,000 queries / mo** | `₹1,200.70` | **`₹851.55`** | **29.1%** (`₹349.15/mo`) | `₹4,200.75` | **`₹3,851.60`** | **8.3%** |
| **200,000 queries / mo** | `₹4,802.80` | **`₹3,406.20`** | **29.1%** (`₹1,396.60/mo`) | `₹7,802.85` | **`₹6,406.25`** | **17.9%** |

---

## Architecture

1. **Priority 0 Safety & Unified Fail-Closed Screening (`safety_reports.py`, `guardrails.py`):**
   - Local detection catches direct harassment, assault, and self-harm disclosures before any LLM call; every other message runs a single merged LLM safety + security screen (`gpt-oss-20b` with free-tier failover) with **no keyword skips**.
   - Safety replies always surface the active policy's ICC contact (`icc-confidential@company.com`) and 24×7 crisis helplines (`112`, Tele-MANAS `14416`, Kiran `1800-599-0019`).
   - **Zero safety text persistence:** Neither local nor LLM-screened safety messages are ever written to Neon tables, chat history, session titles, unanswered topics, logs, or webhooks — only an anonymous event counter (`heyhr_safety_events`) is incremented.
2. **Neon `pgvector` Hybrid Retrieval (`cloud_rag.py`, `pg_conn.py`):**
   - Policy chunks are embedded with `gemini/gemini-embedding-001` (`768d`), persisted in Neon Postgres `rag_chunk_embeddings`, and queried via pgvector cosine distance filtered by active `(policy, version)` fused with BM25 via RRF + cross-signal reranking.
   - Dynamic cross-reference expansion automatically includes active City Tiers (`Clause 1.2`) and Approval Workflow (`Clause 8.1`) clauses when referenced or asked about sign-offs.
3. **Live Default (`opt-norules-small`) + Outage Offline Mode (`cloud_app.py`):**
   - Live chat runs compressed top-4 RAG + advisory code-calculated figures (`intent.py`) + `groq/openai/gpt-oss-20b` (with automatic failover to `gpt-oss-120b` and `gemini-3.1-flash-lite` on 429/outages — never to overturn a security block).
   - Deterministic policy rules (`rules.py`, `leave_rules.py`, `policy_rules.py`) stay off during normal live LLM chat and activate **only during LLM outages**, explicitly labelled **`offline mode`**.
4. **Persistent Multi-Instance State in Neon (`neon_persistence.py`, `auth.py`):**
   - Add-only Neon tables persist users, chat sessions/messages (per-user HTTP 403 ownership isolation, phone/ID redaction, employee export & delete), DB-sequential approvals & escalations (`APR-*`, `ESC-*`, server-computed approver), active policy text/rules/versions with atomic cross-instance revision sync, and anonymous unanswered topics.
5. **Corporate Portal UI (`src/hrassist/web/`):**
   - Vanilla HTML/CSS/JS, self-hosted `Inter` + `JetBrains Mono`, Warm Cream Light (`#FAF7F0` / `#FDFBF6` / `#161D3B`) and Royal Midnight Sapphire Dark (`#0B1026` / `#16204A`) themes with `#D97757` accent, per-turn direct & all-in cost under every generated reply, collapsed technical `Details` row, visible Confidential Safety Support panel, Cost & Analytics loaded strictly from `reports/published/` + live usage + 5-golden development live check, and 4 MB bill upload with forensic checks (`preliminary, needs finance review`).

---

## Quick Start

### 1. Environment Variables
Copy `.env.example` to `.env` (never commit `.env`):
- `AUTH_SECRET` *(required)* — random HMAC session secret (app refuses to start without it)
- `NEON_DATABASE_URL` *(required for persistent Postgres + pgvector)* — Neon pooled connection string (`sslmode=require`)
- `GROQ_API_KEY` *(required for live LLM & receipt OCR)* — Groq API key
- `GOOGLE_API_KEY` *(required for live `gemini-embedding-001` & free backup failover)* — Google AI Studio key
- `ADMIN_SIGNUP_CODE` *(optional)* — admin registration code (admin signup disabled if unset)
- `N8N_WEBHOOK_SECRET` *(optional)* — HMAC webhook secret (webhooks disabled if unset)
- `HEYHR_DEMO_MODE=true` + `DEMO_EMPLOYEE_PASSWORD` / `DEMO_ADMIN_PASSWORD` *(optional, off by default)* — enables quick demo sign-in

### 2. Run Locally (Serverless Parity — No Docker Needed)
```powershell
uv sync
.venv\Scripts\python.exe -m uvicorn hrassist.cloud_app:app --host 127.0.0.1 --port 8765
```
Open `http://127.0.0.1:8765/`.

### 3. Reproduce Tests & Published Benchmarks
```powershell
# Syntax check frontend
node --check src/hrassist/web/app.js

# Run full non-Docker test suite (231 tests)
.venv\Scripts\python.exe -m pytest --ignore=tests/test_gate01.py --ignore=tests/test_ladder.py --ignore=tests/test_leave_domain.py --ignore=tests/test_policy_update.py --ignore=tests/test_webapp.py -q

# Estimate or run a multi-turn benchmark
.venv\Scripts\python.exe -m hrassist.heldout_runner --dev-golden --out-dir reports/dev_repro --estimate-only
.venv\Scripts\python.exe -m hrassist.heldout_runner --dev-golden --out-dir reports/dev_repro --pace-delay-s 8.5
```

---

## Known Weaknesses & Unverified Items

We report current limitations openly:
1. **Remaining `gpt-oss-20b` edge cases on `extra20_37c0df3`:** `Q03` T2 drifted from maternity leave notice (not specified in `L4.1`) to resignation notice (`E1.3`, 60 calendar days); `Q07` T1 stated the 10-day encashment annual cap without computing `33 - 30 = 3 days` (which also failed on `120b` baseline).
2. **Groq free-tier burst limit (8,000 TPM / 100 RPD per model):** Automated runs require ~8.5s pacing per config turn to avoid failover to `gpt-oss-120b` (2× cost). Normal human chat pacing stays well within free-tier TPM, and `gemini-3.1-flash-lite` provides an additional free overflow layer.
3. **Small held-out sub-sample sizes:** Safety recall (`1/1`) and refusal accuracy (`3` turns) have wide 95% Wilson confidence intervals on a 20-conversation set; safety detection is additionally covered by dedicated offline & live suites (`tests/test_safety_reports.py`, `tests/test_guardrail_paths.py`).
4. **Legacy Docker-only test suite:** Five legacy local Docker Postgres/Redis tests (`test_gate01.py`, `test_ladder.py`, `test_leave_domain.py`, `test_policy_update.py`, `test_webapp.py`) are excluded from serverless CI and require local Docker containers (`make up-all`).
5. **Fixed infrastructure & ingestion amortization:** The `₹3,000/month` server budget and `50,000`-query ingestion amortization in `config/price_table.yaml` are explicitly labelled **assumed** (not invoiced cloud billing).
