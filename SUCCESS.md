# CODERED '26 Grand Finale Master Plan (`SUCCESS.md`)

> **Team:** `sheru.dev` (Bhrugu Sarma Thotapalli, Kushal MV, Manoj N, Madhvesh S)  
> **Track:** Track 6 — Startup Track · **HeyHR** (*Cost-Efficient AI-Powered HR Assistant*)  
> **Status:** **Qualified for Round 3 Grand Finale — #02 of 3 Finalist Teams**  
> **Finale Sprint:** Dec 28–29, 2026 · BMSIT&M, Bengaluru  
> **Repo Boundary:** Strictly **CODERED '26** only (kept 100% separate from VentureX '26).

---

## Core Mission for Round 3

Transform our Round 2 finalist prototype (`opt-7-final` — `100.0%` accuracy, `93.1%` zero-LLM coverage, `-99.1%` direct LLM API cost, `0` wrong cache hits, `27/27` red-team blocks) into an **unmistakable production-grade enterprise HR platform** that directly executes **judge feedback** and blows every judge away during the live demo.

---

## Master To-Do Roadmap (Round 3 Implementation Status)

### P0 — Judge Feedback & Must-Ship Core Features (COMPLETED)

#### 1. Unified Single-PDF Policy Engine: Auto-Detect All Policies (Leave, Reimbursement & Any New Policy) + On-the-Spot Diff & One-Shot Document Judge
- [x] **One Unified Document for All Policies (Zero Manual Domain Dropdown):**
  - Replace separate per-domain uploads with **one single Master HR Handbook PDF** containing all company policies together (Reimbursement, Leave, WFH, IT Assets, POSH, Relocation, or any unseen policy a judge adds).
  - Remove hardcoded domain assumptions: on upload, the ingestion pipeline automatically segments and **detects every policy type present** inside the document (`Reimbursement`, `Leave`, and any newly discovered policy category) and displays live policy badges in Admin & Chat.
- [x] **On-the-Spot Change & New-Policy Detector (Smart Delta Ingestion):**
  - Automatically diffs the uploaded unified PDF against the currently active handbook and reports live in Admin:
    - **Existing / Unchanged Policies:** Reused as-is (zero unnecessary re-embedding or cache loss).
    - **Newly Added Policies / Clauses:** Highlighted immediately (`NEW POLICY DETECTED`), auto-compiled into rules + chunks, and activated live on the spot.
    - **Modified Policies / Clauses:** Side-by-side diff (`old → new`), surgical re-embedding of only changed chunks, and selective invalidation of affected cache keys.
    - **Removed Policies / Clauses:** Flagged and purged cleanly so deleted rules are never cited.
- [x] **One-Shot Document Judge (Judged Once at Upload, Amortized Across All Future Queries):**
  - Run a **single upfront LLM/rule audit** when a document is uploaded (transparently logged as one-time ingestion cost, `₹0` added per runtime chat turn):
    - **Document Gate:** Verifies the upload is a valid HR policy document before swapping live state.
    - **Policy Health & Contradiction Audit:** Flags ambiguous caps, missing grade tiers, or conflicting clauses across sections (e.g., table vs. paragraph mismatch) and surfaces an instant **Document Health Score & Warnings** to HR.
    - **Auto-Generated Upload Smoke Check:** Automatically generates & runs targeted sanity checks on every newly entered or modified policy before promoting the document live.
- [x] **Full Leave Policy Support & Strict Domain Isolation (Zero Cross-Policy Bleed):**
  - Ship a rich unified default handbook covering both **Reimbursement** and **Leave Policy** (Annual/Earned, Sick, Casual, Maternity/Paternity, carry-forward, encashment, sandwich rules, medical certificate thresholds, notice/approval triggers).
  - Route every query through a fast deterministic policy-type router and enforce `policy_type` + `doc_version` + `entity_slots` filtering on pgvector hybrid search and semantic cache so Leave chunks can **never** leak into Reimbursement (permanently preventing `opt-1-memory`-style bleed) while hitting **Tier 0 (`₹0.00`)** across both domains.

#### 2. Live Inline Policy Editing ("Edit Policies Then & There" — *Direct Round 2 Judge Suggestion!*)
- [x] **No More Full Re-Upload for Small Edits:** Build an **Inline Policy & Rule Editor** inside the Admin tab so HR can update a rule or clause in seconds without editing external PDFs and re-uploading the whole document.
- [x] **Mode A — Structured Rule Table Editor:**
  - Interactive UI table for live caps, allowances, city tiers, grade limits, leave quotas, and approval thresholds (e.g., change L4 Metro hotel cap or Casual Leave quota right in the UI).
  - Clicking **Save & Hot-Patch** atomically updates the compiled JSON rules with **₹0.00 LLM cost**.
- [x] **Mode B — Clause-Level Text Patch (Surgical Re-Indexing):**
  - Allow HR to edit an individual clause paragraph (`Clause 3.1`, `Leave Clause 2.4`, etc.) inline.
  - Re-embed **only the edited chunk(s)** instead of re-embedding the entire PDF (minimal CPU/API cost, logged transparently).
- [x] **Smart Cache Invalidation, Versioning & Audit Trail:**
  - Auto-bump minor policy version (`v1.0 → v1.0.1`), selectively invalidate affected semantic cache entries (zero stale answers!), log an **Audit Diff** (`admin`, `clause/rule`, `old → new`, `timestamp`, `patch cost`), and add **1-Click Rollback** to any previous policy version.
- [x] **Stage Demo Moment:** Invite a judge to pick any number (e.g., *"Change L3 Chennai hotel cap to ₹9,500"*), edit it live in 3 seconds, and immediately query the chatbot to show instant Tier 0 accuracy (`v1.0.1`, `₹0.00`).

#### 3. Crisp, Spoken-First Voice Playback ("Listen to Clean Response")
- [x] **Design Rule — NEVER Read Raw Generated Markdown Blindly:**
  - Raw chat text with bullets, brackets, `Rs 14,000/night (Clause 3.1)`, and disclaimers sounds robotic and painful to listen to.
  - Build a dedicated **Spoken-Script Generator** that produces a **short, warm, natural, easy-to-follow 1–2 sentence spoken version** of each answer.
- [x] **Zero-Waste On-Demand Cost Architecture:**
  - Generate/synthesize audio **only when the user clicks the 🔊 Listen button** (₹0 extra cost on normal text-only chats).
  - **Tier 0 Replies:** Construct crisp spoken scripts deterministically in Python (`₹0.00` LLM cost), converting symbols/abbreviations cleanly (`Rs 14,000` → *"fourteen thousand rupees"*, `L5` → *"Level five"*, omitting clause syntax noise).
  - **Tier 1/2/3 Replies:** Apply deterministic speech-cleanup normalization (and optional ultra-compact 8B spoken condenser cached by reply hash so replays cost `₹0.00`).
- [x] **Natural Voice Playback UI + Cost Transparency:**
  - Clean audio player inside each assistant bubble (Play / Pause / Stop / subtle progress indicator) using natural Indian-English neural TTS (e.g., `edge-tts` / Groq TTS / cached audio) with instant fallback to browser Web Speech API (`en-IN`) so it **never breaks offline on campus Wi-Fi**.
  - Log any TTS cost cleanly as its own transparent line item in the Cost Breakdown.

#### 4. Clean-Slate, Active **n8n** Workflow Suite (Remove Unused `W1`–`W7`, Build 3 Real Live Workflows!)
- [x] **Phase 1 — Remove Unused Legacy Blueprints (Zero Dead Weight):**
  - Remove the redundant `n8n/W1_ingest.json` through `W7_alerts.json` workflows (which merely duplicated endpoints FastAPI already handles) and clean up unused passive helper hooks in `src/hrassist/api.py`.
  - **Architectural Guarantee:** Keep FastAPI **100% independent** for the millisecond 4-Tier AI hot path so Chat, Inline Policy Editing, Voice, and Vercel Serverless **never break** even if n8n is offline — n8n plugs in cleanly via async outbound webhooks.
- [x] **Phase 2 — Build 3 Fresh, Purpose-Built Live n8n Workflows for Round 3:**
  - **`NW1_approval_escalation.json` (Approval & Leave Escalation + In-App Admin Approval Queue):**
    - When a user query triggers a policy exception (`>10 consecutive nights`, intercity cab, or leave approval threshold), show a **"Request Approval"** button in chat → stores a `PENDING` ticket in Postgres (returns live Ticket ID in chat) and fires the `NW1` n8n webhook to notify the manager (Email/Slack/Telegram).
    - **Admin → Approvals Tab:** Add a dedicated **Approvals Queue** inside the Admin section listing all raised requests (`PENDING` / `APPROVED` / `REJECTED` with employee info, policy clause, summary, and timestamp) with **1-click Approve / Reject** buttons + optional reviewer remark — updating Postgres immediately, triggering an `NW1` decision callback/notification via n8n, and reflecting the live updated status back in Chat!
  - **`NW2_policy_sync_and_notify.json` (Policy Diff Broadcast + Zero-Touch Drive Sync):** Fires automatically when HR hot-patches a clause inline (#2) or drops an updated unified Master Handbook PDF into a watched Google Drive folder → broadcasts the exact policy changelog diff and **Document Health Score** to HR/employees & records the audit event.
  - **`NW3_escalation_and_alerts.json` (HR Escalation Auto-Learning Loop + Guardrail/Spend Alerts):** Routes unresolved/out-of-policy employee questions to an HR inbox/sheet (with optional 1-click publish back into Tier 1 Semantic Cache so future asks cost `₹0.00`), and alerts Admin on guardrail attack spikes or LLM budget breaches.

#### 5. Rigorous, Anti-Overfitting Accuracy Evaluation Framework (Replacing the 50-Question `golden.jsonl` Benchmark)
- [x] **Why Upgrade:** A static 50-question hand-written JSONL suite looks easy to overfit and collapses nuanced failures into one pass/fail `%`. Replace it with a **production-grade, tamper-resistant evaluation harness** vs. the base model:
- [x] **Held-Out + Programmatically Mutated Test Suite (200+ Cases, Zero Memorization):**
  - Separate **Dev Set** vs. strict **Held-Out Test Set** spanning Reimbursement, Leave Policy, cross-domain switches, multi-turn follow-ups, typos/colloquial phrasing, out-of-scope refusals, and adversarial red-team prompts.
  - Add a **Dynamic Property/Mutation Generator** that synthesizes randomized itineraries, grades (`L1`–`L5`), city tiers, night counts, and leave durations at eval time — plus **Policy-Patch Invariance Tests** (mutating a policy number and verifying answers update accurately with zero stale cache hits).
- [x] **3-Layer Hybrid Scoring (Instead of Naive Single-Pass LLM Grading):**
  1. **Exact Deterministic Verifier:** Programmatically validates numeric caps, multi-city arithmetic, approval triggers (`>10 nights`), required clause citations, and refusal/guardrail flags against ground truth (zero LLM-judge arithmetic errors).
  2. **Claim-Level Faithfulness / Groundedness Score (RAGAS-style):** Verifies every stated policy fact is strictly entailed by retrieved policy chunks (catches subtle hallucinations even when final totals match).
  3. **Blinded Pairwise A/B Evaluation (`Optimized` vs. `Base Model`):** Cross-family judge scores anonymized randomized pairs (`Response A` vs. `Response B`) on a 4-axis rubric (*Numeric/Rule Accuracy*, *Citation Faithfulness*, *Clarity/Conciseness*, *Scope/Safety*) to report **Win / Tie / Loss % vs. Base** alongside **95% Wilson Confidence Intervals** (statistically credible metrics, not just a flat `100%` on 50 rows).
- [x] **Live "Judge Bring-Your-Own-Questions" Eval Runner in Admin:**
  - Allow judges to paste their own unseen questions (or upload a test CSV/JSONL) directly in the Admin UI to run a live head-to-head accuracy + cost benchmark against the base model on the spot.

---

### P1 — High-Impact Finale "Wow Factor" Polish (COMPLETED)

- [x] **Live Split-Screen "Cost Race" Mode (Baseline Naive RAG vs. `Opt-7-Final`):**
  - Toggle in Admin/Demo view where a judge types *one* multi-turn prompt and watches Naive RAG (left) vs. our 4-Tier Ladder (right) race live — displaying latency, exact per-turn `₹`, and live **Annualized ₹ Saved for 5,000 Employees**.
- [x] **Per-Message "Pipeline X-Ray" Drawer + Clickable Source Clause Highlighter:**
  - Click **"Inspect Trace"** on any message to see exact waterfall telemetry (`Guard In → Domain Router → Tier 0/1/2/3 → Cosine Score → Tokens & Direct/All-In ₹ → Guard Out`).
  - Click any `Policy Clause X.Y` pill to inspect the exact verbatim highlighted source text from the active policy version.
  - Add a **Provider Pricing Simulator** toggle in Admin (*Groq vs. GPT-4o vs. Claude*) to show multi-LLM cost resilience.
- [x] **One-Click "Live Red-Team & Cache-Poisoning Audit" Button in Admin:**
  - Fires 10 live adversarial/edge tests on stage (L5→L1 cache poisoning, typo-obfuscated prompt injection, cross-domain leave/reimbursement switch, multi-city trap, PII leak probe) showing **10/10 PASS** with live cost tracking.

---

### P2 — Pre-Finale Readiness & Safety Checklist

- [ ] **Live Cloud Deployment Verification:** Fix & verify `GROQ_API_KEY` on Vercel (`https://hr-reimbursment-policy-rag-based-ai.vercel.app`) and confirm zero cold-start errors.
- [ ] **Offline / Campus-Wi-Fi Resilience Plan:** Ensure full local Docker + FastAPI + Postgres + Redis + n8n stack runs 100% smoothly on laptop as instant backup if venue Wi-Fi drops.
- [ ] **Repo Hygiene:** Move VentureX '26 PDFs (`Hey_HR_VentureX26_Pitch_Deck.pdf`, `Hey_HR_Pre_Incubation_Application_Letter.pdf`) out of `Codered26` before Finale push so git history stays strictly CODERED '26.
- [ ] **Automated LLM Stress-Tester Run:** Run an automated adversarial test pass across both **Reimbursement** and **Leave** domains prior to judging and update `reports/QUALITY_ISSUES_LOG.pdf` with every fixed edge case.

---

## Suggested Round 3 Build Order (Zero-Panic Execution)

1. **Unified Single-PDF Policy Engine (Auto-Detect Policies + Leave & Reimbursement + On-the-Spot Diff + One-Shot Document Judge)** — replaces manual multi-PDF uploads and enforces strict per-policy isolation.
2. **Inline Policy Editor + Surgical Re-Index + Version Rollback** — the #1 Round 2 judge request!
3. **Clean-Slate Live n8n Suite + Admin Approvals Queue (Remove Unused `W1`–`W7`, Wire `NW1`–`NW3` Webhooks)** — keeps FastAPI 100% independent while powering in-chat Approval Requests, 1-click Approve/Reject inside Admin, Policy Diff/Drive Sync, and HR Escalation/Alerts.
4. **Spoken-First Crisp Voice Playback (🔊 Listen)** — deterministic spoken scripts + cached TTS.
5. **Rigorous Anti-Overfitting Eval Harness** — 200+ held-out/mutated cases, deterministic + faithfulness + blinded A/B pairwise scoring vs. base model (with 95% CI & live Judge BYO-Eval runner).
6. **Split-Screen Cost Race + Pipeline X-Ray + One-Click Red-Team Audit** — seals the #1 trophy on stage!
