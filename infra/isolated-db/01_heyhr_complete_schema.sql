-- =============================================================================
-- HeyHR Exact Complete Cloud / Neon PostgreSQL Schema (Strictly Isolated Setup)
-- =============================================================================
-- Matches 100% of the tables, sequences, and indexes across:
--   - src/hrassist/cloud_rag.py         (rag_chunk_embeddings + pgvector)
--   - src/hrassist/auth.py              (heyhr_users, heyhr_login_audit)
--   - src/hrassist/compliance.py        (heyhr_policy_notices, heyhr_policy_acks)
--   - src/hrassist/workspace_store.py   (heyhr_claims, heyhr_seen_bills, heyhr_leave_ledger, heyhr_trips)
--   - src/hrassist/neon_persistence.py  (approvals, escalations, safety_events, policy state/snapshots/audit,
--                                        chat sessions/messages, unanswered topics)
--
-- SAFETY: Intended ONLY for a fresh, dedicated database (e.g. `heyhr_isolated`)
-- or dedicated schema. Never run against an existing populated database.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- 1. Vector RAG Store (src/hrassist/cloud_rag.py)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag_chunk_embeddings (
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT '',
    policy_version TEXT NOT NULL DEFAULT '',
    clause TEXT NOT NULL DEFAULT '',
    embedding vector(384) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (content_hash, model, domain, policy_version)
);
CREATE INDEX IF NOT EXISTS idx_rag_chunk_emb_policy_ver
    ON rag_chunk_embeddings (model, domain, policy_version);

-- -----------------------------------------------------------------------------
-- 2. Auth & Login Audit (src/hrassist/auth.py)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS heyhr_users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('employee', 'admin')),
    employee_grade TEXT NOT NULL DEFAULT 'L3',
    department TEXT NOT NULL DEFAULT 'General',
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS heyhr_login_audit (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    email TEXT NOT NULL,
    role TEXT NOT NULL,
    event_type TEXT NOT NULL,
    ip_addr TEXT,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- -----------------------------------------------------------------------------
-- 3. Compliance Notices & Acknowledgments (src/hrassist/compliance.py)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS heyhr_policy_notices (
    notice_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    version_after TEXT NOT NULL,
    action TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    diff_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL DEFAULT 'HR Admin',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_policy_acks (
    notice_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    acknowledged_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (notice_id, user_id)
);

-- -----------------------------------------------------------------------------
-- 4. Employee Workspace & Ledger (src/hrassist/workspace_store.py)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS heyhr_claims (
    validation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    filename TEXT NOT NULL,
    vendor_name TEXT,
    invoice_number TEXT,
    gstin TEXT,
    category TEXT,
    city TEXT,
    grade TEXT,
    verdict TEXT NOT NULL,
    reimbursement_verdict TEXT NOT NULL,
    authenticity_score INTEGER NOT NULL,
    claimed_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    ineligible_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    reimbursable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    employee_borne_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    requires_approval BOOLEAN NOT NULL DEFAULT FALSE,
    trip_id TEXT,
    payload_json TEXT NOT NULL,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_seen_bills (
    fingerprint TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    user_id TEXT,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_leave_ledger (
    leave_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    leave_type TEXT NOT NULL,
    days DOUBLE PRECISION NOT NULL,
    start_date TEXT NOT NULL,
    reason TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    med_cert_required BOOLEAN NOT NULL DEFAULT FALSE,
    over_quota BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_trips (
    trip_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_email TEXT NOT NULL,
    user_name TEXT NOT NULL,
    grade TEXT NOT NULL DEFAULT 'L3',
    title TEXT NOT NULL,
    stops_json TEXT NOT NULL DEFAULT '[]',
    estimated_cap_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_claimed_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_reimbursable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'DRAFT',
    reviewer_remark TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    submitted_at TIMESTAMPTZ,
    decided_at TIMESTAMPTZ
);

-- -----------------------------------------------------------------------------
-- 5. Core Persistence: Approvals, Escalations, Policy State, Chat & Analytics
--    (src/hrassist/neon_persistence.py)
-- -----------------------------------------------------------------------------
CREATE SEQUENCE IF NOT EXISTS heyhr_approvals_seq START WITH 101 INCREMENT BY 1;
CREATE SEQUENCE IF NOT EXISTS heyhr_escalations_seq START WITH 101 INCREMENT BY 1;

CREATE TABLE IF NOT EXISTS heyhr_approvals (
    ticket_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    requester_name TEXT NOT NULL DEFAULT 'Employee',
    request_type TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'reimbursement',
    policy_clause TEXT NOT NULL DEFAULT 'Policy',
    approver TEXT NOT NULL,
    summary TEXT NOT NULL,
    user_note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PENDING',
    reviewer_remark TEXT NOT NULL DEFAULT '',
    decided_via TEXT NOT NULL DEFAULT '',
    n8n_status TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    decided_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_heyhr_approvals_user
    ON heyhr_approvals (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_heyhr_approvals_session
    ON heyhr_approvals (session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS heyhr_escalations (
    escalation_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL DEFAULT 'general',
    question TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    hr_answer TEXT NOT NULL DEFAULT '',
    published_to_cache BOOLEAN NOT NULL DEFAULT FALSE,
    n8n_status TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_heyhr_escalations_created
    ON heyhr_escalations (created_at DESC);

CREATE TABLE IF NOT EXISTS heyhr_safety_events (
    event_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'local',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_policy_state (
    state_key TEXT PRIMARY KEY,
    revision BIGINT NOT NULL DEFAULT 1,
    active_version TEXT NOT NULL,
    source_file TEXT NOT NULL,
    domain_versions_json TEXT NOT NULL,
    chunks_by_domain_json TEXT NOT NULL,
    reimb_rules_json TEXT,
    leave_rules_json TEXT,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_policy_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    version_before TEXT NOT NULL,
    version_after TEXT NOT NULL,
    action TEXT NOT NULL,
    summary TEXT NOT NULL,
    state_json TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS heyhr_policy_audit (
    audit_id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    label TEXT NOT NULL,
    version_before TEXT NOT NULL,
    version_after TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    summary TEXT NOT NULL,
    old_value_json TEXT NOT NULL DEFAULT '{}',
    new_value_json TEXT NOT NULL DEFAULT '{}',
    patch_cost_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_heyhr_policy_audit_created
    ON heyhr_policy_audit (created_at DESC);

CREATE TABLE IF NOT EXISTS heyhr_chat_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT 'New conversation',
    domain TEXT NOT NULL DEFAULT 'reimbursement',
    policy_version TEXT NOT NULL DEFAULT '1.0',
    state_json TEXT NOT NULL DEFAULT '{}',
    turn_count INTEGER NOT NULL DEFAULT 0,
    direct_variable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    all_in_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_heyhr_chat_sessions_user
    ON heyhr_chat_sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS heyhr_chat_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES heyhr_chat_sessions(session_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'reimbursement',
    cited_clauses_json TEXT NOT NULL DEFAULT '[]',
    tier INTEGER,
    model TEXT NOT NULL DEFAULT '',
    config_id TEXT NOT NULL DEFAULT '',
    in_tokens INTEGER NOT NULL DEFAULT 0,
    out_tokens INTEGER NOT NULL DEFAULT 0,
    direct_variable_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    local_estimate_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    fixed_infra_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    amortized_ingest_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    all_in_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    offline_mode BOOLEAN NOT NULL DEFAULT FALSE,
    blocked BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_heyhr_chat_messages_session
    ON heyhr_chat_messages (session_id, turn_index ASC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_heyhr_chat_messages_created
    ON heyhr_chat_messages (created_at DESC);

CREATE TABLE IF NOT EXISTS heyhr_unanswered_topics (
    topic_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL DEFAULT 'general',
    topic_summary TEXT NOT NULL,
    normalized_key TEXT NOT NULL UNIQUE,
    hit_count INTEGER NOT NULL DEFAULT 1,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_heyhr_unanswered_hits
    ON heyhr_unanswered_topics (hit_count DESC, last_seen_at DESC);
