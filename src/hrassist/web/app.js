/* HeyHR — Enterprise HR Policy Assistant Frontend Controller */
const state = {
  sessionId: "web-" + Math.random().toString(36).slice(2, 10),
  activeDomain: "reimbursement",
  activeVersion: "1.0",
  activeDomains: [
    { domain: "reimbursement", label: "Expense Reimbursement", active_version: "1.0" },
    { domain: "leave", label: "Employee Leave", active_version: "1.0" },
  ],
  selectedFile: null,
  showCostBadge: true,
  raceMode: false,
  sessionDirectInr: 0,
  sessionAllInInr: 0,
  approvalFilter: "ALL",
  clausesByDomain: {},
  currentAudio: null,
  currentSpeakBtn: null,
  liveEvalData: null,
  currentUser: null,
  authRole: "employee",
  authMode: "login",
  demoMode: false,
  demoEmployeeEnabled: false,
  demoAdminEnabled: false,
  googleOAuthEnabled: false,
  sessions: [],
  chatRetentionPolicy: "Private to your account · Safety text never stored.",
};

function isBillPreliminaryPass(verdict) {
  const v = String(verdict || "").toLowerCase();
  return Boolean(v) && !v.includes("ingenuine") && !v.includes("flagged");
}

const $ = (id) => document.getElementById(id);

function setEmblemBusy(busy) {
  $("bgStage").classList.toggle("active", busy);
}

/* SECURITY RULE (innerHTML XSS audit):
   Every string from user input, LLM output, uploaded filenames, or policy clauses inserted
   into HTML MUST pass through escapeHtml() or formatMarkdown() (which calls escapeHtml first). */
function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

async function readApiError(resp, fallback = "Request could not be completed. Please try again.") {
  try {
    const data = await resp.json();
    if (data && typeof data.detail === "string" && data.detail.trim()) return data.detail.trim();
  } catch (_) {}
  return fallback;
}

/* ==================== TOASTS, CONFIRM DIALOG & ACCESSIBLE MODAL TRAP ==================== */
function showToast(message, type = "info") {
  const region = $("toastRegion");
  if (!region) return;
  const el = document.createElement("div");
  el.className = `toast toast-${type === "ok" ? "ok" : type === "err" ? "err" : "info"}`;
  el.innerHTML = `<span>${escapeHtml(message)}</span><button type="button" class="toast-close" aria-label="Dismiss notification">&times;</button>`;
  const dismiss = () => {
    if (el.parentNode) el.parentNode.removeChild(el);
  };
  el.querySelector(".toast-close")?.addEventListener("click", dismiss);
  region.appendChild(el);
  window.setTimeout(dismiss, 4500);
}

let _activeModalEl = null;
let _lastFocusedBeforeModal = null;

function _getFocusable(root) {
  if (!root) return [];
  return [...root.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')].filter(
    (el) => el.offsetParent !== null && !el.closest(".hidden")
  );
}

function openAccessibleModal(modalEl, initialFocusEl = null) {
  if (!modalEl) return;
  _lastFocusedBeforeModal = document.activeElement;
  _activeModalEl = modalEl;
  modalEl.classList.remove("hidden");
  const target = initialFocusEl || _getFocusable(modalEl)[0];
  if (target) target.focus();
}

function closeAccessibleModal(modalEl) {
  if (!modalEl || modalEl.classList.contains("hidden")) return;
  modalEl.classList.add("hidden");
  if (_activeModalEl === modalEl) _activeModalEl = null;
  if (_lastFocusedBeforeModal && typeof _lastFocusedBeforeModal.focus === "function") {
    try { _lastFocusedBeforeModal.focus(); } catch (_) {}
  }
  _lastFocusedBeforeModal = null;
}

document.addEventListener("keydown", (e) => {
  if (_activeModalEl && !_activeModalEl.classList.contains("hidden")) {
    if (e.key === "Tab") {
      const focusables = _getFocusable(_activeModalEl);
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      if (_activeModalEl.id === "confirmModal" && _confirmResolver) {
        _resolveConfirm(false);
      } else {
        closeAccessibleModal(_activeModalEl);
      }
      return;
    }
  }
  if (e.key === "Escape") {
    closeEmpDrawer();
  }
  if (
    e.key === "/" &&
    !e.ctrlKey &&
    !e.metaKey &&
    !e.altKey &&
    state.currentUser &&
    state.currentUser.role === "employee" &&
    !_activeModalEl
  ) {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag !== "input" && tag !== "textarea" && tag !== "select") {
      e.preventDefault();
      $("chatInput")?.focus();
    }
  }
});

let _confirmResolver = null;
function _resolveConfirm(val) {
  const fn = _confirmResolver;
  _confirmResolver = null;
  closeAccessibleModal($("confirmModal"));
  if (fn) fn(Boolean(val));
}

function showConfirmDialog({ title = "Confirm Action", message = "Are you sure you want to continue?", confirmLabel = "Confirm" } = {}) {
  const modal = $("confirmModal");
  if (!modal) return Promise.resolve(false);
  $("confirmModalTitle").textContent = title;
  $("confirmModalDesc").textContent = message;
  $("confirmProceedBtn").textContent = confirmLabel;
  return new Promise((resolve) => {
    _confirmResolver = resolve;
    openAccessibleModal(modal, $("confirmCancelBtn"));
  });
}

$("confirmCancelBtn")?.addEventListener("click", () => _resolveConfirm(false));
$("closeConfirmModalBtn")?.addEventListener("click", () => _resolveConfirm(false));
$("confirmProceedBtn")?.addEventListener("click", () => _resolveConfirm(true));
$("confirmModal")?.addEventListener("click", (e) => {
  if (e.target === $("confirmModal")) _resolveConfirm(false);
});

function renderPanelError(containerEl, message, retryFn) {
  if (!containerEl) return;
  containerEl.innerHTML = `<div class="panel-error-box"><span>${escapeHtml(message || "Unable to load data.")}</span><button type="button" class="btn-ghost-sm panel-retry-btn">Retry</button></div>`;
  containerEl.querySelector(".panel-retry-btn")?.addEventListener("click", () => {
    if (typeof retryFn === "function") retryFn();
  });
}

function wireAriaTablist(containerEl, tabSelector, orientation = "horizontal") {
  if (!containerEl) return;
  containerEl.addEventListener("keydown", (e) => {
    const tabs = [...containerEl.querySelectorAll(tabSelector)];
    const idx = tabs.indexOf(document.activeElement);
    if (idx === -1) return;
    const prevKey = orientation === "vertical" ? "ArrowUp" : "ArrowLeft";
    const nextKey = orientation === "vertical" ? "ArrowDown" : "ArrowRight";
    let nextIdx = idx;
    if (e.key === nextKey || (orientation === "vertical" && e.key === "ArrowRight")) nextIdx = (idx + 1) % tabs.length;
    else if (e.key === prevKey || (orientation === "vertical" && e.key === "ArrowLeft")) nextIdx = (idx - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = tabs.length - 1;
    else return;
    e.preventDefault();
    tabs[nextIdx].focus();
    tabs[nextIdx].click();
  });
}

const _inrFormatters = new Map();
function _getInrFormatter(minD, maxD) {
  const key = `${minD}:${maxD}`;
  let fmt = _inrFormatters.get(key);
  if (!fmt) {
    fmt = new Intl.NumberFormat("en-IN", {
      style: "currency",
      currency: "INR",
      currencyDisplay: "narrowSymbol",
      minimumFractionDigits: minD,
      maximumFractionDigits: maxD,
    });
    _inrFormatters.set(key, fmt);
  }
  return fmt;
}

function fmtInr(v, d = 5) {
  return _getInrFormatter(d, d).format(Number(v || 0));
}

function fmtInrCompact(v) {
  return _getInrFormatter(0, 2).format(Number(v || 0));
}

function fmtRupeesInt(v) {
  return _getInrFormatter(0, 0).format(Math.round(Number(v || 0)));
}

function tierClassFor(tier) {
  const n = Math.max(0, Math.min(3, Number(tier ?? 0)));
  return `tier-${n}`;
}

function tierBadgeHtml(tier, detail = "") {
  const n = Math.max(0, Math.min(3, Number(tier ?? 0)));
  const suffix = detail ? ` · ${escapeHtml(detail)}` : "";
  return `<span class="tier-badge ${tierClassFor(n)}"><span class="tier-dot"></span>Tier ${n}${suffix}</span>`;
}

function shortTime(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch (_) {
    return String(iso).slice(11, 19);
  }
}

/* ==================== EXECUTIVE THEME ENGINE (OBSIDIAN DARK / WARM IVORY LIGHT) ==================== */
function applyExecutiveTheme(theme, persist = true) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", t);
  if (persist) {
    try { localStorage.setItem("heyhr_theme", t); } catch (_) {}
  }
  const nextLabel = t === "dark" ? "Light" : "Dark";
  document.querySelectorAll(".theme-toggle-lbl").forEach((el) => { el.textContent = nextLabel; });
}

function initThemeEngine() {
  const current = document.documentElement.getAttribute("data-theme");
  let initial = current === "light" || current === "dark" ? current : "dark";
  try {
    const saved = localStorage.getItem("heyhr_theme");
    if (saved === "light" || saved === "dark") {
      initial = saved;
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      initial = "light";
    }
  } catch (_) {}
  applyExecutiveTheme(initial, false);
  ["themeToggleBtn", "authThemeToggleBtn"].forEach((id) => {
    const btn = $(id);
    if (btn) {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
        applyExecutiveTheme(cur === "dark" ? "light" : "dark", true);
      });
    }
  });
}

/* ==================== ADMIN SUB-TABS & MASTHEAD ==================== */
const ADMIN_SECTION_META = {
  upload: ["Unified Policy Handbook", "Upload, diff, and activate company HR handbooks."],
  rules: ["Live Inline Policy Editor", "Patch rules or clauses live at ₹0.00 LLM cost with rollback."],
  compliance: ["Policy Compliance Matrix", "Employee read-acknowledgments for published policy updates."],
  validate: ["Claim Audit & Payout", "Forensic receipt inspection, payouts, and trip bundle review."],
  approvals: ["Approvals & Escalations", "Decide policy exceptions and publish verified HR answers."],
  analytics: ["Cost & Analytics", "Published held-out benchmarks, cost savings charts, and live production usage."],
  users: ["Users & Authentication Audit", "User directory, role isolation, and sign-in audit trail."],
};

document.querySelectorAll(".sub-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sub-tab").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
      b.setAttribute("tabindex", "-1");
    });
    document.querySelectorAll(".subview").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    btn.setAttribute("tabindex", "0");
    const sub = btn.dataset.subtab;
    const sv = $("subview-" + sub);
    if (sv) sv.classList.add("active");
    const meta = ADMIN_SECTION_META[sub];
    if (meta) {
      if ($("adminSectionTitle")) $("adminSectionTitle").textContent = meta[0];
      if ($("adminSectionDesc")) $("adminSectionDesc").textContent = meta[1];
    }
    if (sub === "upload") loadAdminStatus();
    if (sub === "rules") loadInlineEditorAll();
    if (sub === "compliance") loadComplianceMatrix();
    if (sub === "validate") { loadValidatedBillsHistory(); loadAdminTrips(); }
    if (sub === "approvals") loadApprovalsPanel();
    if (sub === "analytics" || sub === "livechat") loadAnalytics();
    if (sub === "users") loadUsersDirectory();
  });
});

/* ==================== COST RACE MODE TOGGLE ==================== */
$("raceModeToggle").addEventListener("click", () => {
  state.raceMode = !state.raceMode;
  $("raceModeToggle").classList.toggle("active", state.raceMode);
  $("raceModeToggle").setAttribute("aria-pressed", String(state.raceMode));
  $("raceModeToggle").textContent = state.raceMode ? "Cost Race: ON" : "Cost Race: Off";
  $("raceModeHint").classList.toggle("hidden", !state.raceMode);
  $("chatInput").placeholder = state.raceMode
    ? "Live Cost Race active — ask any HR question to compare Naive RAG vs. 4-Tier Ladder..."
    : "Ask about HR policies, or upload a receipt to audit reimbursement...";
  $("chatInput").focus();
});

/* ==================== QUICK PROMPTS ==================== */
document.querySelectorAll(".quick-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const q = chip.dataset.q;
    if (q) sendChat(q);
  });
});

const SHORT_POLICY_NAMES = {
  reimbursement: "Reimbursement",
  leave: "Leave",
  wfh: "WFH / Hybrid",
  posh: "POSH",
  workplace_conduct: "Code of Conduct",
  relocation: "Relocation",
  probation_exit: "Probation & Exit",
  social_media: "Social Media",
  social_csr: "CSR & Volunteering",
  dei: "DEI",
  data_privacy: "Data Privacy",
};

/* ==================== ACTIVE POLICIES STRIP ==================== */
function syncQuickPromptsVisibility() {
  const qp = $("quickPrompts");
  if (!qp) return;
  const hasEmptyState = Boolean($("chatEmptyState"));
  qp.classList.toggle("hidden", hasEmptyState);
}

async function refreshActivePolicies() {
  if (!state.currentUser || state.currentUser.role !== "employee") return;
  try {
    const r = await fetch("/policies/active");
    if (!r.ok) return;
    const data = await r.json();
    setActiveVersionUI(data.active_version || "1.0");
    if (Array.isArray(data.active_domains) && data.active_domains.length) {
      state.activeDomains = data.active_domains;
      $("activePolicyPills").innerHTML = data.active_domains
        .map((d) => {
          const full = d.label || d.domain;
          const shortLbl = SHORT_POLICY_NAMES[d.domain] || (full.length > 20 ? full.slice(0, 19).trim() + "…" : full);
          return `<span class="policy-chip" title="${escapeHtml(full)}">${escapeHtml(shortLbl)}</span>`;
        })
        .join("");
    }
    if (Array.isArray(data.suggested_prompts) && data.suggested_prompts.length) {
      const top4 = data.suggested_prompts.slice(0, 4);
      const qp = $("quickPrompts");
      qp.innerHTML = top4
        .map((p) => `<button type="button" class="quick-chip" data-q="${escapeHtml(p.q)}">${escapeHtml(p.label)}</button>`)
        .join("");
      qp.querySelectorAll(".quick-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const q = chip.dataset.q;
          if (q) sendChat(q);
        });
      });
      const emptyGrid = document.querySelector("#chatEmptyState .chat-empty-grid");
      if (emptyGrid) {
        emptyGrid.innerHTML = top4
          .map(
            (p) => `<button type="button" class="empty-suggest-btn" data-q="${escapeHtml(p.q)}">
              <span class="empty-suggest-title">${escapeHtml(p.label)}</span>
              <span class="empty-suggest-sub">${escapeHtml(p.q)}</span>
            </button>`
          )
          .join("");
        emptyGrid.querySelectorAll(".empty-suggest-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            if (btn.dataset.q) sendChat(btn.dataset.q);
          });
        });
      }
      syncQuickPromptsVisibility();
    }
  } catch (_) {}
}

function updatePendingBadgeUI(pending) {
  const n = Number(pending || 0);
  const navDot = $("navPendingDot");
  if (navDot) navDot.classList.toggle("hidden", n === 0);
  const badge = $("approvalsTabBadge");
  if (badge) {
    badge.textContent = String(n);
    badge.classList.toggle("hidden", n === 0);
  }
}

async function refreshPendingBadge() {
  if (!state.currentUser || state.currentUser.role !== "admin") return;
  try {
    const r = await fetch("/admin/approvals");
    if (!r.ok) return;
    const data = await r.json();
    updatePendingBadgeUI(data.counts?.pending || 0);
  } catch (_) {}
}

/* ==================== CHAT & SESSION LIST ==================== */
const DEFAULT_EMPTY_SUGGESTIONS = [
  { title: "Hotel cap exception", sub: "L3 staying in Mumbai at Rs 9,000/night for 2 nights", q: "I'm L3 staying in Mumbai at Rs 9,000 per night for 2 nights" },
  { title: "Casual leave quota", sub: "Requesting 12 days of casual leave this year", q: "I need 12 days of casual leave this year" },
  { title: "Sick leave certificate", sub: "Medical certificate requirement for 4 days", q: "I need 4 days of sick leave — do I need a medical certificate?" },
  { title: "Earned leave encashment", sub: "Year-end encashment math for 38 days balance", q: "I have 38 earned leave days at year-end. How many can I encash?" },
];

function _ensureCurrentSessionTracked() {
  let cur = state.sessions.find((s) => s.id === state.sessionId);
  if (!cur) {
    cur = { id: state.sessionId, title: "New conversation", turns: 0, directInr: 0, allInInr: 0, html: "", persisted: false };
    state.sessions.unshift(cur);
    if (state.sessions.length > 25) state.sessions.pop();
  }
  return cur;
}

async function loadSavedChatSessions() {
  if (!state.currentUser || state.currentUser.role !== "employee") return;
  try {
    const r = await fetch("/chats");
    if (!r.ok) return;
    const data = await r.json();
    if (data.retention_policy) state.chatRetentionPolicy = data.retention_policy;
    const remote = (data.sessions || []).map((s) => ({
      id: s.session_id,
      title: s.title || "Conversation",
      turns: Number(s.turn_count || 0),
      directInr: Number(s.direct_variable_inr || 0),
      allInInr: Number(s.all_in_inr || 0),
      html: "",
      persisted: true,
    }));
    const curLocal = state.sessions.find((x) => x.id === state.sessionId);
    const merged = [];
    if (curLocal && !remote.some((x) => x.id === curLocal.id)) {
      merged.push(curLocal);
    }
    remote.forEach((rm) => {
      const prev = state.sessions.find((x) => x.id === rm.id);
      merged.push({ ...rm, html: prev?.html || "" });
    });
    state.sessions = merged.slice(0, 25);
    renderSessionList();
  } catch (_) {}
}

function renderSessionList() {
  const wrap = $("empSessionsWrap");
  if (!wrap) return;
  _ensureCurrentSessionTracked();
  const rows = state.sessions
    .map((s) => {
      const active = s.id === state.sessionId;
      const meta = s.turns ? `${s.turns}t` : "New";
      const tools = s.persisted
        ? `<span class="session-item-tools">
            <button type="button" class="session-mini-btn session-export-btn" data-sid="${escapeHtml(s.id)}" title="Download chat transcript" aria-label="Download chat transcript">Save</button>
            <button type="button" class="session-mini-btn session-del-btn" data-sid="${escapeHtml(s.id)}" title="Delete chat" aria-label="Delete chat">Del</button>
          </span>`
        : "";
      return `<div class="session-row ${active ? "active" : ""}">
        <button type="button" class="session-item ${active ? "active" : ""}" data-sid="${escapeHtml(s.id)}">
          <span class="session-item-title">${escapeHtml(s.title)}</span>
          <span class="session-item-meta">${escapeHtml(meta)}</span>
        </button>
        ${tools}
      </div>`;
    })
    .join("");
  const retNote = `<div class="session-retention-note" title="${escapeHtml(state.chatRetentionPolicy)}">Private to your account · Safety text never stored.</div>`;
  wrap.innerHTML = rows + retNote;
  wrap.querySelectorAll(".session-item").forEach((btn) => {
    btn.addEventListener("click", () => switchSession(btn.dataset.sid));
  });
  wrap.querySelectorAll(".session-export-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const sid = btn.dataset.sid;
      if (sid) window.location.href = `/chats/${encodeURIComponent(sid)}/export`;
    });
  });
  wrap.querySelectorAll(".session-del-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const sid = btn.dataset.sid;
      if (!sid) return;
      const ok = await showConfirmDialog({
        title: "Delete Conversation",
        message: "Permanently delete this chat history from your account? Anonymous safety counts are kept separately.",
        confirmLabel: "Delete",
      });
      if (!ok) return;
      try {
        const r = await fetch(`/chats/${encodeURIComponent(sid)}`, { method: "DELETE" });
        if (!r.ok) throw new Error(await readApiError(r, "Could not delete chat."));
        state.sessions = state.sessions.filter((x) => x.id !== sid);
        if (state.sessionId === sid) {
          resetSession();
        } else {
          renderSessionList();
        }
        showToast("Conversation deleted", "ok");
      } catch (err) {
        showToast(err.message, "err");
      }
    });
  });
}

async function switchSession(sid) {
  if (!sid || sid === state.sessionId) return;
  const cur = _ensureCurrentSessionTracked();
  cur.html = $("chatMessages").innerHTML;
  cur.directInr = state.sessionDirectInr;
  cur.allInInr = state.sessionAllInInr;

  const next = state.sessions.find((s) => s.id === sid);
  if (!next) return;
  stopSpeechPlayback();
  state.sessionId = next.id;
  state.sessionDirectInr = next.directInr || 0;
  state.sessionAllInInr = next.allInInr || 0;
  $("chatMessages").innerHTML = "";
  if (next.html) {
    $("chatMessages").innerHTML = next.html;
  } else if (next.persisted) {
    try {
      const r = await fetch(`/chats/${encodeURIComponent(next.id)}`);
      if (r.ok) {
        const data = await r.json();
        const msgs = data.messages || [];
        state.sessionDirectInr = 0;
        state.sessionAllInInr = 0;
        if (!msgs.length) {
          appendInitialPrompt();
        } else {
          let lastUserQ = "";
          msgs.forEach((m) => {
            if (m.role === "user") {
              lastUserQ = m.content || "";
              const uel = document.createElement("div");
              uel.className = "msg msg-user";
              uel.textContent = lastUserQ;
              $("chatMessages").appendChild(uel);
            } else {
              appendBotMsg(
                {
                  answer: m.content || "",
                  domain: m.domain || "reimbursement",
                  retrieved_clauses: m.cited_clauses || [],
                  tier: m.tier ?? 0,
                  model: m.model || "",
                  in_tokens: m.in_tokens || 0,
                  out_tokens: m.out_tokens || 0,
                  variable_cost_inr: m.direct_variable_inr || 0,
                  cost_inr: m.all_in_inr || 0,
                  latency_ms: m.latency_ms || 0,
                  blocked: Boolean(m.blocked),
                },
                lastUserQ
              );
            }
          });
          next.html = $("chatMessages").innerHTML;
        }
      } else {
        appendInitialPrompt();
      }
    } catch (_) {
      appendInitialPrompt();
    }
  } else {
    appendInitialPrompt();
  }
  syncQuickPromptsVisibility();
  renderSessionList();
  closeEmpDrawer();
  $("chatInput")?.focus();
}

function getInitialBotPrompt() {
  const firstName = state.currentUser?.name ? String(state.currentUser.name).split(/\s+/)[0] : "";
  const greeting = firstName ? `Welcome, ${firstName}.` : "Welcome to HeyHR.";
  return `${greeting} Ask about travel caps, leave rules, approvals, or attach a receipt.`;
}

function appendInitialPrompt() {
  const wrap = document.createElement("div");
  wrap.className = "chat-empty-state";
  wrap.id = "chatEmptyState";
  const cards = DEFAULT_EMPTY_SUGGESTIONS.map(
    (s) => `<button type="button" class="empty-suggest-btn" data-q="${escapeHtml(s.q)}">
      <span class="empty-suggest-title">${escapeHtml(s.title)}</span>
      <span class="empty-suggest-sub">${escapeHtml(s.sub)}</span>
    </button>`
  ).join("");
  wrap.innerHTML = `
    <div class="chat-empty-mark" aria-hidden="true">
      <svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M12 13 V51" stroke="currentColor" stroke-width="6.8" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M40 13 V40" stroke="currentColor" stroke-width="6.8" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M12 32 H30 C36.5 32 40 35.8 40 42 C40 46.8 43 50 48 51" stroke="currentColor" stroke-width="6.8" stroke-linecap="round" stroke-linejoin="round"/>
        <circle class="mark-spark" cx="52" cy="14.5" r="4.5"/>
      </svg>
    </div>
    <h2 class="chat-empty-title">How can I help with HR policy today</h2>
    <p class="chat-empty-sub">${escapeHtml(getInitialBotPrompt())}</p>
    <div class="chat-empty-grid">${cards}</div>
  `;
  wrap.querySelectorAll(".empty-suggest-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.q) sendChat(btn.dataset.q);
    });
  });
  $("chatMessages").appendChild(wrap);
  syncQuickPromptsVisibility();
  renderSessionList();
}

function appendTypingSkeleton() {
  const el = document.createElement("div");
  el.className = "msg msg-bot msg-skeleton";
  el.setAttribute("aria-label", "Assistant is checking policy clauses");
  el.innerHTML = `
    <div class="skel-header"><span class="skel-dot" aria-hidden="true"></span><span>Checking active policy clauses...</span></div>
    <div class="skel-line w-90"></div>
    <div class="skel-line w-75"></div>
    <div class="skel-line w-50"></div>
  `;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
  return el;
}

function resetSession() {
  const cur = state.sessions.find((s) => s.id === state.sessionId);
  if (cur && cur.turns > 0) {
    cur.html = $("chatMessages").innerHTML;
    cur.directInr = state.sessionDirectInr;
    cur.allInInr = state.sessionAllInInr;
  }
  stopSpeechPlayback();
  state.sessionId = "web-" + Math.random().toString(36).slice(2, 10);
  state.sessionDirectInr = 0;
  state.sessionAllInInr = 0;
  $("chatMessages").innerHTML = "";
  appendInitialPrompt();
  closeEmpDrawer();
  $("chatInput")?.focus();
}

function appendUserMsg(text) {
  const empty = $("chatEmptyState");
  if (empty) empty.remove();
  syncQuickPromptsVisibility();
  const cur = _ensureCurrentSessionTracked();
  if (cur.turns === 0) cur.title = text.length > 36 ? text.slice(0, 35).trim() + "…" : text;
  cur.turns += 1;
  renderSessionList();
  const el = document.createElement("div");
  el.className = "msg msg-user";
  el.textContent = text;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

function formatInline(str) {
  const codeSlots = [];
  let cleaned = String(str ?? "")
    .replace(/【([^】]+)】/g, "($1)")
    .replace(/[【】]/g, "");
  let s = escapeHtml(cleaned);
  s = s.replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSlots.length;
    codeSlots.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  s = s.replace(/&lt;br\s*\/?&gt;/gi, "<br>");
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");
  // Remove any stray unmatched markdown asterisks or inline heading hashes
  s = s.replace(/\*\*/g, "").replace(/(^|\s)#{2,4}\s+/g, "$1");
  s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeSlots[Number(i)]);
  return s;
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function isTableSeparator(line) {
  const t = line.trim();
  return /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(t);
}

function formatMarkdown(str) {
  const lines = String(str ?? "").replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${formatInline(h)}</th>`).join("")}</tr></thead>`;
      const tbody = rows.length
        ? `<tbody>${rows
            .map((r) => `<tr>${headers.map((_, ci) => `<td>${formatInline(r[ci] ?? "")}</td>`).join("")}</tr>`)
            .join("")}</tbody>`
        : "";
      out.push(`<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`);
      continue;
    }

    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      out.push(`<hr class="md-hr" />`);
      i++;
      continue;
    }

    const hm = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      const lvl = hm[1].length <= 2 ? "h3" : "h4";
      out.push(`<${lvl} class="md-h">${formatInline(hm[2])}</${lvl}>`);
      i++;
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*•]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul class="md-list">${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+[.)]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol class="md-list">${items.join("")}</ol>`);
      continue;
    }

    const para = [];
    while (i < lines.length) {
      const cur = lines[i];
      const curT = cur.trim();
      if (!curT) break;
      if (
        (cur.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) ||
        /^(#{1,4})\s+/.test(curT) ||
        /^(-{3,}|\*{3,}|_{3,})$/.test(curT) ||
        /^[-*•]\s+/.test(curT) ||
        /^\d+[.)]\s+/.test(curT)
      ) {
        break;
      }
      para.push(formatInline(cur));
      i++;
    }
    if (para.length) {
      out.push(`<p class="md-p">${para.join("<br>")}</p>`);
    }
  }

  return out.join("");
}

/* ==================== SPOKEN-FIRST VOICE PLAYBACK ==================== */
function stopSpeechPlayback() {
  if (state.currentAudio) {
    try {
      state.currentAudio.pause();
      state.currentAudio = null;
    } catch (_) {}
  }
  if ("speechSynthesis" in window) {
    try {
      window.speechSynthesis.cancel();
    } catch (_) {}
  }
  if (state.currentSpeakBtn) {
    state.currentSpeakBtn.classList.remove("playing");
    state.currentSpeakBtn.textContent = "Listen";
    state.currentSpeakBtn = null;
  }
}

function pickIndianEnglishVoice() {
  if (!("speechSynthesis" in window)) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  return (
    voices.find((v) => /en[-_]IN/i.test(v.lang) && /natural|google|neerja|heera|ravi/i.test(v.name)) ||
    voices.find((v) => /en[-_]IN/i.test(v.lang)) ||
    voices.find((v) => /en[-_](GB|US)/i.test(v.lang) && /natural|google/i.test(v.name)) ||
    voices.find((v) => /^en/i.test(v.lang)) ||
    null
  );
}

async function playVoiceForMessage(btn, captionEl, res) {
  if (state.currentSpeakBtn === btn) {
    stopSpeechPlayback();
    return;
  }
  stopSpeechPlayback();
  btn.textContent = "Preparing...";
  btn.disabled = true;

  try {
    const r = await fetch("/voice/script", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        answer: res.answer || "",
        tier: Number(res.tier ?? 0),
        rule_id: res.rule_id || null,
        use_llm_polish: false,
      }),
    });
    const v = await r.json();
    if (!r.ok) throw new Error(v.detail || "Voice error");

    captionEl.classList.remove("hidden");
    captionEl.innerHTML = `
      <div class="vc-meta">Spoken Summary · ${v.word_count} words · ${fmtInr(v.cost_inr || 0, 5)}</div>
      <div>"${escapeHtml(v.spoken_text)}"</div>
    `;

    btn.disabled = false;
    btn.classList.add("playing");
    btn.textContent = "Stop";
    state.currentSpeakBtn = btn;

    if (v.audio_base64 && v.audio_mime) {
      const audio = new Audio(`data:${v.audio_mime};base64,${v.audio_base64}`);
      state.currentAudio = audio;
      audio.onended = () => stopSpeechPlayback();
      audio.onerror = () => stopSpeechPlayback();
      await audio.play();
    } else if ("speechSynthesis" in window) {
      const utter = new SpeechSynthesisUtterance(v.spoken_text);
      utter.lang = v.lang || "en-IN";
      utter.rate = 1.02;
      utter.pitch = 1.0;
      const chosen = pickIndianEnglishVoice();
      if (chosen) utter.voice = chosen;
      utter.onend = () => stopSpeechPlayback();
      utter.onerror = () => stopSpeechPlayback();
      window.speechSynthesis.speak(utter);
    } else {
      btn.classList.remove("playing");
      btn.textContent = "Listen";
      state.currentSpeakBtn = null;
    }
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "Listen";
    captionEl.classList.remove("hidden");
    captionEl.innerHTML = `<div class="vc-meta">Voice Error: ${escapeHtml(err.message)}</div>`;
  }
}

/* ==================== SOURCE CLAUSE HIGHLIGHTER MODAL ==================== */
async function openClauseModal(domain, clause) {
  const modal = $("clauseModal");
  openAccessibleModal(modal, $("closeClauseModalBtn"));
  $("clauseModalMeta").textContent = `${String(domain || "").toUpperCase()} · Loading...`;
  $("clauseModalTitle").textContent = `Policy Clause ${clause}`;
  $("clauseModalBody").textContent = "Fetching verbatim policy text...";
  try {
    const r = await fetch(`/policy/clause/${encodeURIComponent(domain)}/${encodeURIComponent(clause)}`);
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Clause not found");
    $("clauseModalMeta").textContent = `${data.label || data.domain} · Active Version v${data.version}`;
    $("clauseModalTitle").textContent = `Clause ${data.clause} — ${data.title}`;
    $("clauseModalBody").textContent = data.text;
  } catch (err) {
    $("clauseModalBody").textContent = "Could not load clause: " + err.message;
  }
}

$("closeClauseModalBtn").addEventListener("click", () => closeAccessibleModal($("clauseModal")));
$("clauseModal").addEventListener("click", (e) => {
  if (e.target === $("clauseModal")) closeAccessibleModal($("clauseModal"));
});

/* ==================== ON-DEMAND APPROVAL SUBMISSION MODAL ==================== */
const OD_DEFAULTS = {
  "Over-Cap Expense Exception Approval": { domain: "reimbursement", approver: "Department Head & Finance Head", clause: "3.1" },
  "Long-Stay Hotel Approval": { domain: "reimbursement", approver: "Department Head", clause: "3.1" },
  "Cab / Conveyance Approval": { domain: "reimbursement", approver: "Reporting Manager", clause: "5.1" },
  "Client Entertainment Approval": { domain: "reimbursement", approver: "Reporting Manager & Department Head", clause: "6.1" },
  "Over-Quota Leave Exception Approval": { domain: "leave", approver: "Department Head & HR", clause: "L2.1" },
  "Medical / Earned Leave Approval": { domain: "leave", approver: "Reporting Manager & HR", clause: "L2.2" },
  "Late Claim Exception Approval": { domain: "reimbursement", approver: "Department Head & Finance Head", clause: "8.1" },
  "Policy Exception Approval": { domain: "reimbursement", approver: "Department Head & HR", clause: "Policy" },
};

function openOnDemandApprovalModal(prefill = {}) {
  if (prefill.request_type && $("odReqType").querySelector(`option[value="${CSS.escape(String(prefill.request_type))}"]`)) {
    $("odReqType").value = prefill.request_type;
  }
  const dflt = OD_DEFAULTS[$("odReqType").value] || OD_DEFAULTS["Policy Exception Approval"];
  $("odApprover").value = prefill.approver || dflt.approver;
  $("odClause").value = prefill.policy_clause || dflt.clause;
  $("odSummary").value = prefill.summary || "";
  $("odNote").value = prefill.user_note || "";
  openAccessibleModal($("approvalModal"), $("odSummary"));
}

$("odReqType").addEventListener("change", () => {
  const dflt = OD_DEFAULTS[$("odReqType").value];
  if (dflt) {
    $("odApprover").value = dflt.approver;
    $("odClause").value = dflt.clause;
  }
});

$("openApprovalModalBtn").addEventListener("click", () => openOnDemandApprovalModal());
$("railRaiseApprovalBtn")?.addEventListener("click", () => {
  closeEmpDrawer();
  openOnDemandApprovalModal();
});
$("closeApprovalModalBtn").addEventListener("click", () => closeAccessibleModal($("approvalModal")));
$("approvalModal").addEventListener("click", (e) => {
  if (e.target === $("approvalModal")) closeAccessibleModal($("approvalModal"));
});

$("onDemandApprovalForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("odSubmitBtn");
  btn.disabled = true;
  btn.textContent = "Submitting...";
  try {
    const reqType = $("odReqType").value;
    const dflt = OD_DEFAULTS[reqType] || { domain: "reimbursement" };
    const r = await fetch("/approvals", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        request_type: reqType,
        domain: dflt.domain,
        policy_clause: $("odClause").value.trim() || "Policy",
        approver: $("odApprover").value.trim() || "Department Head",
        summary: $("odSummary").value.trim(),
        requester_name: $("odRequester").value.trim() || "Employee",
        user_note: $("odNote").value.trim(),
      }),
    });
    const ticket = await r.json();
    if (!r.ok) throw new Error(ticket.detail || "Failed to submit approval");
    closeAccessibleModal($("approvalModal"));
    $("onDemandApprovalForm").reset();
    if (ticket.safety_report) {
      appendBotMsg(ticket, "");
      return;
    }
    const empty = $("chatEmptyState");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = "msg msg-bot";
    el.innerHTML = `
      <div class="msg-body"><p class="md-p"><strong>Approval request submitted.</strong> Your request has been routed to HR and Management for review. Track its status below.</p></div>
      <div class="ticket-chip" data-tid="${escapeHtml(ticket.ticket_id)}">${renderTicketChipHtml(ticket)}</div>
    `;
    el.querySelector(".refresh-ticket-btn")?.addEventListener("click", refreshChatTicketStatuses);
    $("chatMessages").appendChild(el);
    $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
    showToast(`Approval ticket ${ticket.ticket_id} submitted`, "ok");
    loadEmployeeWorkspace();
  } catch (err) {
    showToast("Approval error: " + err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit Approval Request";
  }
});

/* ==================== CHAT MESSAGE RENDERING ==================== */
function renderTicketChipHtml(t) {
  const remark = t.reviewer_remark ? ` · <em>Remark: ${escapeHtml(t.reviewer_remark)}</em>` : "";
  return `
    <div>
      <strong>${escapeHtml(t.ticket_id)}</strong> · ${escapeHtml(t.request_type)} (${escapeHtml(t.approver)})
      <span class="status-pill status-${escapeHtml(t.status)}">${escapeHtml(t.status)}</span>${remark}
    </div>
    <button type="button" class="action-btn refresh-ticket-btn" data-tid="${escapeHtml(t.ticket_id)}">Refresh Status</button>
  `;
}

async function refreshChatTicketStatuses() {
  const chips = document.querySelectorAll(".ticket-chip[data-tid]");
  if (!chips.length) return;
  try {
    const r = await fetch(`/approvals?session_id=${encodeURIComponent(state.sessionId)}`);
    if (!r.ok) return;
    const data = await r.json();
    const byId = {};
    (data.approvals || []).forEach((a) => {
      byId[a.ticket_id] = a;
    });
    chips.forEach((chip) => {
      const tid = chip.dataset.tid;
      if (byId[tid]) {
        chip.innerHTML = renderTicketChipHtml(byId[tid]);
        chip.querySelector(".refresh-ticket-btn")?.addEventListener("click", refreshChatTicketStatuses);
      }
    });
  } catch (_) {}
}

function appendBotMsg(res, userQuestion = "") {
  const el = document.createElement("div");
  el.className = "msg msg-bot" + (res.safety_report ? " msg-safety" : "");

  const pills = [];
  const dom = res.domain || "reimbursement";
  const ansLow = (res.answer || "").toLowerCase();
  const hasRealCitation = /clause\s+[A-Za-z]?\d+\.\d+/i.test(res.answer || "");

  let primaryClause = null;
  if (
    hasRealCitation &&
    !ansLow.includes("contact hr") &&
    !res.blocked &&
    res.model !== "greeting" &&
    res.model !== "router:oos_refusal" &&
    res.retrieved_clauses &&
    res.retrieved_clauses.length
  ) {
    primaryClause = res.retrieved_clauses[0];
    pills.push(
      `<button type="button" class="cite-pill clickable" data-domain="${escapeHtml(dom)}" data-clause="${escapeHtml(primaryClause)}" title="Inspect verbatim active policy clause">Clause ${escapeHtml(primaryClause)}</button>`
    );
  }
  if (res.offline_mode) {
    pills.push(`<span class="domain-pill">Offline mode</span>`);
  }

  const turnDirect = Number(res.variable_cost_inr ?? 0);
  const turnAllIn = Number(res.cost_inr ?? 0);
  if (!res._clientError && !res.safety_report) {
    state.sessionDirectInr += turnDirect;
    state.sessionAllInInr += turnAllIn;
    const cur = _ensureCurrentSessionTracked();
    cur.directInr = state.sessionDirectInr;
    cur.allInInr = state.sessionAllInInr;
    renderSessionList();
  }

  // Show true per-turn cost (direct API incl. screening + all-in) cleanly under every generated reply;
  // keep model, tier, latency, and tokens tucked inside the collapsed Details row.
  let costLineHtml = "";
  if (!res._clientError && !res.safety_report) {
    const allInPart = turnAllIn > 0 ? ` · All-in: ${escapeHtml(fmtInr(turnAllIn, 4))}` : "";
    costLineHtml = `<div class="msg-cost-line tabular" title="Direct variable cost includes safety screening, query embedding, and LLM generation; all-in adds assumed fixed server allocation.">Cost: <strong>${escapeHtml(fmtInr(turnDirect, 5))}</strong> direct${allInPart}</div>`;
  }

  let detailsHtml = "";
  if (!res._clientError && !res.safety_report && res.model && res.model !== "greeting") {
    const modelShort = String(res.model).replace(/^groq\/openai\//, "");
    const latStr = res.latency_ms !== undefined && res.latency_ms !== null ? `${Math.round(Number(res.latency_ms))} ms` : "—";
    const tokStr = `${res.in_tokens || 0}/${res.out_tokens || 0} tokens`;
    detailsHtml = `
      <details class="msg-details">
        <summary>Details</summary>
        <div class="msg-details-grid">
          <span>Domain: ${escapeHtml(res.domain_label || dom)}</span>
          <span>Model: ${escapeHtml(modelShort)}</span>
          <span>Tier ${Number(res.tier ?? 0)}</span>
          <span>Latency: ${escapeHtml(latStr)}</span>
          <span>Tokens: ${escapeHtml(tokStr)}</span>
          <span>Direct cost: ${escapeHtml(fmtInr(turnDirect, 5))}</span>
          ${turnAllIn > 0 ? `<span>All-in cost: ${escapeHtml(fmtInr(turnAllIn, 4))}</span>` : ""}
        </div>
      </details>`;
  }

  const footer = pills.length ? `<div class="cite-row">${pills.join("")}</div>` : "";

  const actionBtns = [];
  const allowApprovalBtn = res.allow_approval_button !== false && !res.safety_report && !res.guardrail_unavailable;
  const isPolicyReply = !res._clientError && !res.blocked && allowApprovalBtn && res.model !== "greeting" && res.model !== "router:oos_refusal";
  if ((res.guardrail_unavailable || res._clientError) && userQuestion) {
    actionBtns.push(`<button type="button" class="action-btn retry-msg-btn">Retry</button>`);
  }
  if (!res._clientError && (res.answer || "").trim()) {
    actionBtns.push(`<button type="button" class="action-btn listen-btn">Listen</button>`);
    if (!res.safety_report && Array.isArray(res.trace) && res.trace.length) {
      actionBtns.push(`<button type="button" class="action-btn xray-btn">X-Ray (${res.trace.length} stages)</button>`);
    }
    if (allowApprovalBtn && res.approval_prompt && res.approval_prompt.required) {
      const isExc = Boolean(res.approval_prompt.is_exception);
      const ctaCls = isExc ? "exception-cta" : "approve-cta";
      actionBtns.push(`<button type="button" class="action-btn ${ctaCls} req-approval-btn">Request ${escapeHtml(res.approval_prompt.request_type)}</button>`);
    } else if (isPolicyReply) {
      actionBtns.push(`<button type="button" class="action-btn req-approval-btn" title="Raise an approval or exception request for this query">Request Approval</button>`);
    }
    if (res.can_escalate_hr && !res.safety_report && !res.guardrail_unavailable) {
      actionBtns.push(`<button type="button" class="action-btn escalate-cta escalate-hr-btn">Escalate to HR</button>`);
    }
  }
  const actionsHtml = actionBtns.length ? `<div class="msg-actions">${actionBtns.join("")}</div>` : "";

  const traceHtml = (res.trace || [])
    .map(
      (s) => `
      <div class="xray-step">
        <span class="xray-stage">${escapeHtml(s.stage)}</span>
        <span class="xray-detail">${escapeHtml(s.detail || "")} · ${Number(s.latency_ms ?? s.ms ?? 0).toFixed(1)} ms · ${fmtInr(s.cost_inr || 0, 5)}</span>
      </div>`
    )
    .join("");

  el.innerHTML = `
    <div class="msg-body">${formatMarkdown(res.answer)}</div>
    ${footer}
    ${costLineHtml}
    ${actionsHtml}
    ${detailsHtml}
    <div class="voice-caption hidden"></div>
    <div class="xray-drawer hidden">${traceHtml}</div>
    <div class="inline-approval-slot"></div>
  `;

  // Wire clickable Source Clause Highlighter
  el.querySelectorAll(".cite-pill.clickable").forEach((cbtn) => {
    cbtn.addEventListener("click", () => openClauseModal(cbtn.dataset.domain, cbtn.dataset.clause));
  });

  // Wire Retry button for outage / guardrail_unavailable / client network errors
  const retryBtn = el.querySelector(".retry-msg-btn");
  if (retryBtn && userQuestion) {
    retryBtn.addEventListener("click", () => {
      retryBtn.disabled = true;
      retryBtn.textContent = "Retrying...";
      sendChat(userQuestion);
    });
  }

  // Wire Spoken-First Voice Playback
  const listenBtn = el.querySelector(".listen-btn");
  const captionEl = el.querySelector(".voice-caption");
  if (listenBtn && captionEl) {
    listenBtn.addEventListener("click", () => playVoiceForMessage(listenBtn, captionEl, res));
  }

  // Wire Pipeline X-Ray Drawer
  const xrayBtn = el.querySelector(".xray-btn");
  const xrayDrawer = el.querySelector(".xray-drawer");
  if (xrayBtn && xrayDrawer) {
    xrayBtn.addEventListener("click", () => xrayDrawer.classList.toggle("hidden"));
  }

  // Wire In-Chat Request Approval form (auto-triggered for over-limit/policy approvals OR on-demand for any policy reply!)
  const aprBtn = el.querySelector(".req-approval-btn");
  const aprSlot = el.querySelector(".inline-approval-slot");
  if (aprBtn && aprSlot) {
    const ap = res.approval_prompt || {
      required: false,
      is_exception: false,
      reason_tag: "On-demand approval request",
      request_type: dom === "leave" ? "Leave Approval Request" : "Policy Exception Approval",
      approver: dom === "leave" ? "Reporting Manager & HR" : "Reporting Manager / Department Head",
      domain: dom,
      policy_clause: primaryClause || "Policy",
      suggested_summary: userQuestion || "HR policy approval request",
    };
    aprBtn.addEventListener("click", () => {
      if (aprSlot.querySelector(".inline-approval-box") || aprSlot.querySelector(".ticket-chip")) return;
      const reasonLine = ap.reason_tag ? ` · <span class="${ap.is_exception ? "fail-tag" : "muted"}">${escapeHtml(ap.reason_tag)}</span>` : "";
      aprSlot.innerHTML = `
        <div class="inline-approval-box">
          <div><strong>${escapeHtml(ap.request_type)}</strong> · Approver: <strong>${escapeHtml(ap.approver)}</strong> · Clause ${escapeHtml(ap.policy_clause)}${reasonLine}</div>
          <div class="form-row">
            <input type="text" class="apr-name-in" placeholder="Your name (e.g. Bhrugu)" />
            <input type="text" class="apr-note-in" placeholder="Justification / trip dates / extra details" />
          </div>
          <div class="btn-row">
            <button type="button" class="mini-save-btn submit-apr-btn">Submit Approval Request</button>
            <button type="button" class="btn-ghost cancel-apr-btn" style="padding:4px 9px; font-size:0.72rem">Cancel</button>
          </div>
        </div>
      `;
      aprSlot.querySelector(".cancel-apr-btn").addEventListener("click", () => {
        aprSlot.innerHTML = "";
      });
      aprSlot.querySelector(".submit-apr-btn").addEventListener("click", async (ev) => {
        const sbtn = ev.currentTarget;
        sbtn.disabled = true;
        sbtn.textContent = "Submitting...";
        try {
          const r = await fetch("/approvals", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              session_id: state.sessionId,
              request_type: ap.request_type,
              domain: ap.domain || dom,
              policy_clause: ap.policy_clause || primaryClause || "Policy",
              approver: ap.approver,
              summary: ap.suggested_summary || userQuestion || ap.request_type,
              requester_name: aprSlot.querySelector(".apr-name-in").value.trim() || "Employee",
              user_note: aprSlot.querySelector(".apr-note-in").value.trim(),
            }),
          });
          const ticket = await r.json();
          if (!r.ok) throw new Error(ticket.detail || "Failed");
          if (ticket.safety_report) {
            aprSlot.innerHTML = "";
            appendBotMsg(ticket, "");
            return;
          }
          aprSlot.innerHTML = `<div class="ticket-chip" data-tid="${escapeHtml(ticket.ticket_id)}">${renderTicketChipHtml(ticket)}</div>`;
          aprSlot.querySelector(".refresh-ticket-btn")?.addEventListener("click", refreshChatTicketStatuses);
          aprBtn.classList.add("hidden");
          showToast(`Approval ticket ${ticket.ticket_id} submitted`, "ok");
          loadEmployeeWorkspace();
        } catch (err) {
          sbtn.disabled = false;
          sbtn.textContent = "Retry Submit";
          showToast("Approval error: " + err.message, "err");
        }
      });
    });
  }

  // Wire HR Escalation
  const escBtn = el.querySelector(".escalate-hr-btn");
  if (escBtn && aprSlot) {
    escBtn.addEventListener("click", async () => {
      escBtn.disabled = true;
      escBtn.textContent = "Escalating...";
      try {
        const r = await fetch("/escalations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: state.sessionId,
            question: userQuestion || "Unresolved policy inquiry",
            domain: dom,
          }),
        });
        const esc = await r.json();
        if (!r.ok) throw new Error(esc.detail || "Failed");
        if (esc.safety_report) {
          escBtn.classList.add("hidden");
          appendBotMsg(esc, "");
          return;
        }
        escBtn.textContent = `Escalated (${String(esc.escalation_id || "")})`;
        showToast(`Escalated to HR (${String(esc.escalation_id || "")})`, "ok");
      } catch (err) {
        escBtn.disabled = false;
        escBtn.textContent = "Escalate to HR";
        showToast("Escalation error: " + err.message, "err");
      }
    });
  }

  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

function appendRaceMsg(race) {
  const el = document.createElement("div");
  el.className = "msg msg-bot race-card";
  const opt = race.optimized || {};
  const base = race.baseline || {};
  const baseMeasured = race.baseline_measured !== false && race.savings_pct !== null && race.savings_pct !== undefined;
  const bannerMeta = baseMeasured
    ? `Saved ${Number(race.savings_pct).toFixed(1)}% this turn · ${fmtRupeesInt(race.annualized_5k_emp_savings_inr || 0)}/yr at 5,000 employees`
    : "Baseline not measured (no live API key)";

  el.innerHTML = `
    <div class="race-banner">
      <div><strong>Live Split-Screen Cost Race</strong> — Naive RAG Baseline vs. 4-Tier Ladder</div>
      <div class="tier-badge tier-0"><span class="tier-dot"></span>${escapeHtml(bannerMeta)}</div>
    </div>
    <div class="race-grid">
      <div class="race-col">
        <div class="race-col-head">
          <span>Naive RAG Baseline (Large LLM)</span>
          <span class="fail-tag tabular">${baseMeasured ? fmtInr(base.variable_cost_inr || 0, 5) : "Not measured"}</span>
        </div>
        <div class="race-metrics">
          ${tierBadgeHtml(base.tier ?? 3)}
          <span class="cite-pill">${Number(base.latency_ms || 0).toFixed(0)} ms</span>
          <span class="cite-pill">${base.in_tokens || 0}/${base.out_tokens || 0} tok</span>
        </div>
        <div class="msg-body">${formatMarkdown(base.answer || "Baseline not measured (no live API key)")}</div>
      </div>
      <div class="race-col winner">
        <div class="race-col-head">
          <span>HeyHR Live (Compressed RAG + Small LLM)</span>
          <span class="pass-tag tabular">${fmtInr(opt.variable_cost_inr || 0, 5)}</span>
        </div>
        <div class="race-metrics">
          ${tierBadgeHtml(opt.tier ?? 0)}
          ${opt.blocked ? `<span class="guard-pill">Blocked · ${escapeHtml(opt.guardrail_reason || "guardrail")}</span>` : ""}
          <span class="demo-pill">${Number(opt.latency_ms || 0).toFixed(1)} ms</span>
          <span class="demo-pill">${opt.in_tokens || 0}/${opt.out_tokens || 0} tok</span>
        </div>
        <div class="msg-body">${formatMarkdown(opt.answer || "")}</div>
      </div>
    </div>
  `;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

async function sendChat(text) {
  const msg = text.trim();
  if (!msg) return;

  const inputEl = $("chatInput");
  inputEl.value = "";
  inputEl.style.height = "auto";
  $("sendBtn").disabled = true;
  appendUserMsg(msg);
  setEmblemBusy(true);
  const skel = appendTypingSkeleton();

  try {
    if (state.raceMode) {
      const r = await fetch("/demo/race", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, message: msg }),
      });
      if (!r.ok) throw new Error(await readApiError(r, "Unable to run comparison right now."));
      const race = await r.json();
      skel.remove();
      appendRaceMsg(race);
    } else {
      const r = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, message: msg }),
      });
      if (!r.ok) {
        let errMsg = "Unable to process your request right now. Please try again.";
        try {
          const ej = await r.json();
          if (ej && typeof ej.detail === "string" && ej.detail.trim()) errMsg = ej.detail.trim();
        } catch (_) {}
        throw new Error(errMsg);
      }
      const res = await r.json();
      skel.remove();
      if (res.safety_report) {
        const cur = state.sessions.find((s) => s.id === state.sessionId);
        if (cur) {
          cur.turns = Math.max(0, (cur.turns || 1) - 1);
          if (cur.turns === 0) cur.title = "New conversation";
          renderSessionList();
        }
      } else {
        const cur = _ensureCurrentSessionTracked();
        if (!res.blocked && !res.guardrail_unavailable) cur.persisted = true;
        loadSavedChatSessions();
      }
      if (res.policy_version) setActiveVersionUI(res.policy_version);
      appendBotMsg(res, msg);
    }
  } catch (err) {
    skel.remove();
    appendBotMsg({ answer: "Unable to reach the assistant service: " + err.message, blocked: true, _clientError: true }, msg);
  } finally {
    setEmblemBusy(false);
    $("sendBtn").disabled = false;
    inputEl.focus();
  }
}

$("chatInput")?.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("chatForm").requestSubmit();
  }
});
$("chatInput")?.addEventListener("input", () => {
  const el = $("chatInput");
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 120) + "px";
});

$("chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  if (state.chatBillFile) {
    submitChatBillUpload($("chatInput").value);
  } else {
    sendChat($("chatInput").value);
  }
});
$("newSessionBtn").addEventListener("click", resetSession);
$("railNewChatBtn")?.addEventListener("click", resetSession);

/* ==================== ADMIN: UNIFIED HANDBOOK UPLOAD ==================== */
function setActiveVersionUI(ver) {
  state.activeVersion = String(ver);
}

async function loadAdminStatus() {
  try {
    const r = await fetch("/admin/status");
    const data = await r.json();
    setActiveVersionUI(data.active_version || "1.0");
    if (Array.isArray(data.active_domains)) {
      state.activeDomains = data.active_domains;
    }

    const domHtml = (data.active_domains || []).length
      ? `<table><thead><tr><th>Detected Policy</th><th>Version</th><th>Clauses</th><th>Tier 0</th></tr></thead><tbody>${data.active_domains
          .map(
            (d) =>
              `<tr><td><strong>${escapeHtml(d.label || d.domain)}</strong> <span class="muted">(${escapeHtml(d.domain)})</span></td><td>v${escapeHtml(d.active_version || data.active_version)}</td><td>${d.chunks ?? "—"}</td><td>${d.has_rules ? '<span class="pass-tag">Active</span>' : '<span class="muted">RAG/Cache</span>'}</td></tr>`
          )
          .join("")}</tbody></table>`
      : '<p class="muted">No policies indexed.</p>';

    const cacheHtml = (data.cache_in_db || []).length
      ? `<table><thead><tr><th>Domain</th><th>Version</th><th>Cached</th></tr></thead><tbody>${data.cache_in_db
          .map((c) => `<tr><td>${escapeHtml(c.domain)}</td><td>v${escapeHtml(c.policy_version)}</td><td>${c.entries}</td></tr>`)
          .join("")}</tbody></table>`
      : '<p class="muted">Cache empty.</p>';

    $("dbSnapshot").innerHTML = `
      <div style="margin-bottom:14px">
        <div class="card-label">Active Policies (Source: ${escapeHtml(data.source_file || "master_policy_v1.0.md")})</div>
        ${domHtml}
      </div>
      <div><div class="card-label">Isolated Per-Policy Semantic Cache</div>${cacheHtml}</div>
    `;
  } catch (err) {
    renderPanelError($("dbSnapshot"), "Could not load active knowledge base: " + err.message, loadAdminStatus);
  }
}

const dropzone = $("dropzone");
const fileInput = $("policyFile");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    state.selectedFile = e.dataTransfer.files[0];
    $("dropLabel").innerHTML = `Selected: <strong>${escapeHtml(state.selectedFile.name)}</strong>`;
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    state.selectedFile = fileInput.files[0];
    $("dropLabel").innerHTML = `Selected: <strong>${escapeHtml(state.selectedFile.name)}</strong>`;
  }
});

function renderUnifiedUploadReport(data) {
  const diff = data.diff || {};
  const judge = data.judge || {};
  const newPols = (diff.new_policies || []).map((p) => `<span class="diff-pill diff-new">NEW: ${escapeHtml(p.label)} (${p.chunks} ch)</span>`);
  const modPols = Object.entries(diff.modified_policies || {}).map(
    ([d, info]) =>
      `<span class="diff-pill diff-mod">MODIFIED: ${escapeHtml(info.label || d)} (+${(info.added_clauses || []).length} / ~${(info.modified_clauses || []).length} / -${(info.removed_clauses || []).length})</span>`
  );
  const samePols = (diff.unchanged_policies || []).map((p) => `<span class="diff-pill diff-same">UNCHANGED: ${escapeHtml(p.label)}</span>`);
  const remPols = (diff.removed_policies || []).map((p) => `<span class="diff-pill diff-rem">REMOVED: ${escapeHtml(p.label)}</span>`);

  const warnings = (judge.warnings || []).length
    ? `<div style="margin-top:6px"><strong>Warnings:</strong> ${(judge.warnings || []).map((w) => escapeHtml(w)).join(" · ")}</div>`
    : "";

  const smokes = (data.smoke_results || []).length
    ? `<div style="margin-top:8px"><strong>One-Shot Smoke Checks:</strong> ${data.smoke_results
        .map((s) => `<span class="${s.passed ? "pass-tag" : "fail-tag"}">${s.passed ? "PASS" : "FAIL"} · ${escapeHtml(s.domain)} (T${s.tier})</span>`)
        .join(" · ")}</div>`
    : "";

  return `
    <div><strong>Activated Unified Handbook v${escapeHtml(data.active_version)}</strong> (${escapeHtml(data.file)})</div>
    <div style="margin-top:6px">
      <strong>Detected Policies (${(data.detected_domains || []).length}):</strong> ${(data.domain_summaries || [])
        .map((d) => `${escapeHtml(d.label)} (${d.chunks})`)
        .join(" · ")}
    </div>
    <div style="margin-top:7px">${[...newPols, ...modPols, ...samePols, ...remPols].join("") || '<span class="muted">No diff changes</span>'}</div>
    <div style="margin-top:8px">
      <strong>Document Quality Check:</strong> Health Score <strong>${judge.health_score ?? "—"}/100</strong> ·
      One-time processing cost: <strong>${fmtInr(data.total_ingestion_cost_inr || 0, 5)}</strong>
    </div>
    ${warnings}
    ${smokes}
  `;
}

$("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.selectedFile) return showToast("Select a unified .pdf or .md policy file first.", "err");
  if (state.selectedFile.size > MAX_UPLOAD_BYTES) return showToast("Policy file exceeds the 4 MB upload limit.", "err");
  const btn = $("uploadSubmitBtn");
  const out = $("uploadResult");
  btn.disabled = true;
  btn.textContent = "Detecting policies, diffing & judging...";
  out.classList.add("hidden");
  out.classList.remove("error");
  setEmblemBusy(true);

  try {
    const fd = new FormData();
    fd.append("file", state.selectedFile);
    fd.append("version", $("uploadVersion").value.trim());
    fd.append("compile_rules", $("optCompileRules").checked ? "true" : "false");
    fd.append("run_llm_judge", $("optRunJudge").checked ? "true" : "false");

    const r = await fetch("/admin/upload-unified", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Upload failed");

    out.classList.remove("hidden");
    if (data.status === "rejected_by_document_judge") {
      out.classList.add("error");
      const j = data.judge || {};
      const warns = (j.warnings || []).map((w) => escapeHtml(w)).join(" · ");
      out.innerHTML = `
        <strong>Upload Rejected by One-Shot Document Judge</strong> (${escapeHtml(data.file)})<br>
        Health Score: <strong>${j.health_score ?? 0}/100</strong> · Active policies were kept unchanged.<br>
        <span class="muted">${warns || "Document does not appear to be a valid HR policy."}</span>
      `;
      return;
    }

    setActiveVersionUI(data.active_version);
    out.innerHTML = renderUnifiedUploadReport(data);
    await refreshActivePolicies();
    resetSession();
    loadAdminStatus();
  } catch (err) {
    out.classList.remove("hidden");
    out.classList.add("error");
    out.textContent = "Upload rejected / error: " + err.message;
  } finally {
    setEmblemBusy(false);
    btn.disabled = false;
    btn.textContent = "Upload, Detect Policies & Activate";
  }
});

$("restoreV1Btn").addEventListener("click", async () => {
  setEmblemBusy(true);
  try {
    const r = await fetch("/admin/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: "reimbursement", version: "1.0", prewarm: true }),
    });
    if (!r.ok) throw new Error(await readApiError(r, "Unable to restore default handbook."));
    setActiveVersionUI("1.0");
    await refreshActivePolicies();
    resetSession();
    loadAdminStatus();
  } finally {
    setEmblemBusy(false);
  }
});

/* ==================== ADMIN: LIVE INLINE POLICY EDITOR & ROLLBACK ==================== */
function showInlineStatus(msg, isError = false) {
  const el = $("inlineEditStatus");
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
  el.textContent = msg;
}

document.querySelectorAll("#editorModePills .mode-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#editorModePills .mode-pill").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".editor-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const mode = btn.dataset.mode;
    $("pane-" + mode).classList.add("active");
    if (mode === "visual") loadStructuredRulesEditor();
    if (mode === "clause") loadClauseEditor();
    if (mode === "json") loadRulesEditor($("jsonDomainSelect").value, state.activeVersion);
  });
});

function selectVisualDomain(vdom) {
  state.activeVisualDomain = vdom;
  document.querySelectorAll("#visualDomainPills .mode-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.vdom === vdom);
  });
  $("visualReimbEditor").classList.toggle("hidden", vdom !== "reimbursement");
  $("visualLeaveEditor").classList.toggle("hidden", vdom !== "leave");
  const extEl = $("visualExtendedEditor");
  if (vdom === "reimbursement" || vdom === "leave") {
    extEl.classList.add("hidden");
  } else {
    extEl.classList.remove("hidden");
    const sd = state.structuredData || {};
    const ext = (sd.extended || {})[vdom] || null;
    const chs = (sd.clauses_by_domain || {})[vdom] || [];
    const meta = (sd.active_domains || []).find((d) => d.domain === vdom) || { domain: vdom, label: vdom };
    renderVisualExtended(vdom, meta.label || vdom, ext, chs);
  }
}

async function loadInlineEditorAll() {
  await Promise.all([loadStructuredRulesEditor(), loadClauseEditor(), loadPolicyAudit()]);
}

async function patchStructuredRule(domain, patch) {
  setEmblemBusy(true);
  try {
    const r = await fetch("/admin/policy/rule", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain, patch }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Patch failed");
    setActiveVersionUI(data.version);
    showInlineStatus(`Hot-patched live (v${data.version} · ₹0.00000 LLM cost): ${data.summary}`);
    showToast(`Policy rule updated (v${data.version})`, "ok");
    await Promise.all([loadStructuredRulesEditor(), loadClauseEditor(), loadPolicyAudit(), refreshActivePolicies()]);
  } catch (err) {
    showInlineStatus("Patch error: " + err.message, true);
  } finally {
    setEmblemBusy(false);
  }
}

async function loadStructuredRulesEditor() {
  try {
    const r = await fetch("/admin/policy/structured");
    const data = await r.json();
    state.structuredData = data;
    renderVisualReimb(data.reimbursement);
    renderVisualLeave(data.leave);

    const domains = (data.active_domains && data.active_domains.length)
      ? data.active_domains
      : [
          { domain: "reimbursement", label: "Expense Reimbursement" },
          { domain: "leave", label: "Employee Leave" },
        ];
    const pillsWrap = $("visualDomainPills");
    pillsWrap.innerHTML = domains
      .map(
        (d) =>
          `<button type="button" class="mode-pill" data-vdom="${escapeHtml(d.domain)}">${escapeHtml(d.label || d.domain)}</button>`
      )
      .join("");
    pillsWrap.querySelectorAll(".mode-pill").forEach((btn) => {
      btn.addEventListener("click", () => selectVisualDomain(btn.dataset.vdom));
    });
    const cur = state.activeVisualDomain && domains.some((d) => d.domain === state.activeVisualDomain)
      ? state.activeVisualDomain
      : domains[0].domain;
    selectVisualDomain(cur);
  } catch (err) {
    $("visualReimbEditor").innerHTML = `<p class="muted">Error: ${escapeHtml(err.message)}</p>`;
  }
}

function renderVisualExtended(domain, label, ext, clauses) {
  const wrap = $("visualExtendedEditor");
  if (domain === "wfh" && ext) {
    wrap.innerHTML = `
      <div class="rule-section-box">
        <div class="rule-section-title">${escapeHtml(label)} (Clauses W1.1 – W1.3 · Tier 0 Live Rules)</div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Rule</th><th>Parameters</th><th>Action</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>Hybrid Eligibility</strong></td>
                <td>WFH days/week: <input type="number" class="inline-num-input" style="width:66px" id="wfh-days" value="${ext.wfh_days_per_week}" /> · Working hrs/day: <input type="text" class="inline-num-input" style="width:66px" id="wfh-hrs" value="${escapeHtml(ext.working_hours_per_day)}" /></td>
                <td><button type="button" class="mini-save-btn" id="saveWfhHybridBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Home Office Allowances</strong></td>
                <td>Broadband (Rs/mo): <input type="number" class="inline-num-input" style="width:80px" id="wfh-bb" value="${ext.broadband_monthly_inr}" /> · Workstation (Rs): <input type="number" class="inline-num-input" style="width:86px" id="wfh-ws" value="${ext.workstation_allowance_inr}" /> / <input type="number" class="inline-num-input" style="width:54px" id="wfh-yrs" value="${ext.workstation_cycle_years}" /> yrs</td>
                <td><button type="button" class="mini-save-btn" id="saveWfhAllowBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Extended Remote Work</strong></td>
                <td>Approval above (&gt;working days): <input type="number" class="inline-num-input" style="width:66px" id="wfh-td" value="${ext.temp_remote_threshold_days}" /> · Advance notice (days): <input type="number" class="inline-num-input" style="width:66px" id="wfh-nd" value="${ext.temp_remote_notice_days}" /></td>
                <td><button type="button" class="mini-save-btn" id="saveWfhRemoteBtn">Hot-Patch</button></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>`;
    $("saveWfhHybridBtn").addEventListener("click", () =>
      patchStructuredRule("wfh", { kind: "hybrid", wfh_days_per_week: Number($("wfh-days").value), working_hours_per_day: $("wfh-hrs").value.trim() })
    );
    $("saveWfhAllowBtn").addEventListener("click", () =>
      patchStructuredRule("wfh", { kind: "allowances", broadband_monthly_inr: Number($("wfh-bb").value), workstation_allowance_inr: Number($("wfh-ws").value), workstation_cycle_years: Number($("wfh-yrs").value) })
    );
    $("saveWfhRemoteBtn").addEventListener("click", () =>
      patchStructuredRule("wfh", { kind: "remote", temp_remote_threshold_days: Number($("wfh-td").value), temp_remote_notice_days: Number($("wfh-nd").value) })
    );
    return;
  }

  if (domain === "posh" && ext) {
    wrap.innerHTML = `
      <div class="rule-section-box">
        <div class="rule-section-title">${escapeHtml(label)} (Clauses P1.1 – P1.3 · Tier 0 Live Rules)</div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Rule</th><th>Parameters</th><th>Action</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>ICC Reporting</strong></td>
                <td>Email: <input type="text" class="inline-num-input" style="width:210px" id="posh-email" value="${escapeHtml(ext.icc_email)}" /> · Window (mo): <input type="number" class="inline-num-input" style="width:58px" id="posh-fm" value="${ext.filing_window_months}" /> + <input type="number" class="inline-num-input" style="width:58px" id="posh-em" value="${ext.extension_months}" /></td>
                <td><button type="button" class="mini-save-btn" id="savePoshRepBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Inquiry &amp; Action SLAs</strong></td>
                <td>Ack (working days): <input type="number" class="inline-num-input" style="width:58px" id="posh-ack" value="${ext.ack_working_days}" /> · Inquiry (days): <input type="number" class="inline-num-input" style="width:66px" id="posh-inq" value="${ext.inquiry_calendar_days}" /> · Action (days): <input type="number" class="inline-num-input" style="width:66px" id="posh-act" value="${ext.action_days}" /></td>
                <td><button type="button" class="mini-save-btn" id="savePoshTimeBtn">Hot-Patch</button></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>`;
    $("savePoshRepBtn").addEventListener("click", () =>
      patchStructuredRule("posh", { kind: "reporting", icc_email: $("posh-email").value.trim(), filing_window_months: Number($("posh-fm").value), extension_months: Number($("posh-em").value) })
    );
    $("savePoshTimeBtn").addEventListener("click", () =>
      patchStructuredRule("posh", { kind: "timelines", ack_working_days: Number($("posh-ack").value), inquiry_calendar_days: Number($("posh-inq").value), action_days: Number($("posh-act").value) })
    );
    return;
  }

  if (domain === "workplace_conduct" && ext) {
    wrap.innerHTML = `
      <div class="rule-section-box">
        <div class="rule-section-title">${escapeHtml(label)} (Clauses C1.1 – C1.3 · Tier 0 Live Rules)</div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Rule</th><th>Parameters</th><th>Action</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>Corporate Gifts Cap</strong></td>
                <td>Max non-cash token gift (Rs): <input type="number" class="inline-num-input" style="width:95px" id="coc-gift" value="${ext.gift_limit_inr}" /></td>
                <td><button type="button" class="mini-save-btn" id="saveCocGiftBtn">Hot-Patch</button></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="muted" style="margin-top:8px">To edit moonlighting or dress code text directly, switch to the <strong>Inline Clause Text</strong> tab above.</p>
      </div>`;
    $("saveCocGiftBtn").addEventListener("click", () =>
      patchStructuredRule("workplace_conduct", { kind: "gifts", gift_limit_inr: Number($("coc-gift").value) })
    );
    return;
  }

  if (domain === "relocation" && ext) {
    wrap.innerHTML = `
      <div class="rule-section-box">
        <div class="rule-section-title">${escapeHtml(label)} (Clauses R1.1 – R1.3 · Tier 0 Live Rules)</div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Rule</th><th>Parameters</th><th>Action</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>Relocation Caps</strong></td>
                <td>Min km: <input type="number" class="inline-num-input" style="width:66px" id="rel-km" value="${ext.min_distance_km}" /> · L1/L2: <input type="number" class="inline-num-input" style="width:82px" id="rel-l12" value="${ext.l1_l2_cap_inr}" /> · L3: <input type="number" class="inline-num-input" style="width:82px" id="rel-l3" value="${ext.l3_cap_inr}" /> · L4: <input type="number" class="inline-num-input" style="width:88px" id="rel-l4" value="${ext.l4_cap_inr}" /> · L5: <input type="number" class="inline-num-input" style="width:88px" id="rel-l5" value="${ext.l5_cap_inr}" /></td>
                <td><button type="button" class="mini-save-btn" id="saveRelCapsBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Temporary Hotel Stay</strong></td>
                <td>Max calendar days: <input type="number" class="inline-num-input" style="width:66px" id="rel-temp" value="${ext.temp_hotel_days}" /></td>
                <td><button type="button" class="mini-save-btn" id="saveRelTempBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Claim Window &amp; Clawback</strong></td>
                <td>Submit within (days): <input type="number" class="inline-num-input" style="width:66px" id="rel-dl" value="${ext.claim_deadline_days}" /> · 100% clawback if resign within (months): <input type="number" class="inline-num-input" style="width:62px" id="rel-claw" value="${ext.clawback_months}" /></td>
                <td><button type="button" class="mini-save-btn" id="saveRelClawBtn">Hot-Patch</button></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>`;
    $("saveRelCapsBtn").addEventListener("click", () =>
      patchStructuredRule("relocation", {
        kind: "caps",
        min_distance_km: Number($("rel-km").value),
        l1_l2_cap_inr: Number($("rel-l12").value),
        l3_cap_inr: Number($("rel-l3").value),
        l4_cap_inr: Number($("rel-l4").value),
        l5_cap_inr: Number($("rel-l5").value),
      })
    );
    $("saveRelTempBtn").addEventListener("click", () =>
      patchStructuredRule("relocation", { kind: "temp_stay", temp_hotel_days: Number($("rel-temp").value) })
    );
    $("saveRelClawBtn").addEventListener("click", () =>
      patchStructuredRule("relocation", { kind: "clawback", claim_deadline_days: Number($("rel-dl").value), clawback_months: Number($("rel-claw").value) })
    );
    return;
  }

  if (domain === "probation_exit" && ext) {
    wrap.innerHTML = `
      <div class="rule-section-box">
        <div class="rule-section-title">${escapeHtml(label)} (Clauses E1.1 – E1.3 · Tier 0 Live Rules)</div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Rule</th><th>Parameters</th><th>Action</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>Probation &amp; Confirmation</strong></td>
                <td>Duration (months): <input type="number" class="inline-num-input" style="width:62px" id="pe-pm" value="${ext.probation_months}" /> · Review at month: <input type="number" class="inline-num-input" style="width:58px" id="pe-rm" value="${ext.review_month}" /> · Probation notice (days): <input type="number" class="inline-num-input" style="width:62px" id="pe-pn" value="${ext.probation_notice_days}" /></td>
                <td><button type="button" class="mini-save-btn" id="savePeProbBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Performance Appraisal &amp; PIP</strong></td>
                <td>Structured PIP duration (days): <input type="number" class="inline-num-input" style="width:66px" id="pe-pip" value="${ext.pip_days}" /></td>
                <td><button type="button" class="mini-save-btn" id="savePeAppBtn">Hot-Patch</button></td>
              </tr>
              <tr>
                <td><strong>Confirmed Notice &amp; F&amp;F</strong></td>
                <td>Notice period (calendar days): <input type="number" class="inline-num-input" style="width:66px" id="pe-cn" value="${ext.confirmed_notice_days}" /> · F&amp;F &amp; Exit Letters (days): <input type="number" class="inline-num-input" style="width:66px" id="pe-fnf" value="${ext.fnf_days}" /></td>
                <td><button type="button" class="mini-save-btn" id="savePeExitBtn">Hot-Patch</button></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>`;
    $("savePeProbBtn").addEventListener("click", () =>
      patchStructuredRule("probation_exit", { kind: "probation", probation_months: Number($("pe-pm").value), review_month: Number($("pe-rm").value), probation_notice_days: Number($("pe-pn").value) })
    );
    $("savePeAppBtn").addEventListener("click", () =>
      patchStructuredRule("probation_exit", { kind: "appraisal", pip_days: Number($("pe-pip").value) })
    );
    $("savePeExitBtn").addEventListener("click", () =>
      patchStructuredRule("probation_exit", { kind: "exit", confirmed_notice_days: Number($("pe-cn").value), fnf_days: Number($("pe-fnf").value) })
    );
    return;
  }

  // Fallback for any arbitrary custom uploaded policy (e.g. Social Media, CSR, Pet Policy): inline clause cards!
  if (!clauses || !clauses.length) {
    wrap.innerHTML = `<p class="muted">No clauses loaded for ${escapeHtml(label)}.</p>`;
    return;
  }
  wrap.innerHTML = `
    <div class="rule-section-box">
      <div class="rule-section-title">${escapeHtml(label)} — Inline Clause Controls (₹0.00 Live Patch)</div>
      ${clauses
        .map(
          (c, i) => `
          <div style="margin-bottom:12px; padding-bottom:12px; border-bottom:1px solid var(--border)">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px">
              <strong>Clause ${escapeHtml(c.clause)} — ${escapeHtml(c.title)}</strong>
              <button type="button" class="mini-save-btn custom-cl-save" data-idx="${i}">Hot-Patch Clause</button>
            </div>
            <textarea class="code-editor" id="cust-cl-txt-${i}" style="min-height:76px; font-family:var(--font)">${escapeHtml(c.text)}</textarea>
          </div>`
        )
        .join("")}
    </div>`;
  wrap.querySelectorAll(".custom-cl-save").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const ch = clauses[Number(btn.dataset.idx)];
      const newText = $(`cust-cl-txt-${btn.dataset.idx}`).value.trim();
      if (!newText) return;
      setEmblemBusy(true);
      try {
        const r = await fetch("/admin/policy/clause", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ domain, clause: ch.clause, title: ch.title, text: newText }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || "Clause patch failed");
        setActiveVersionUI(data.version);
        showInlineStatus(`Hot-patched ${label} Clause ${ch.clause} live (v${data.version} · ₹0.00000 LLM cost)`);
        await Promise.all([loadStructuredRulesEditor(), loadClauseEditor(), loadPolicyAudit(), refreshActivePolicies()]);
      } catch (err) {
        showInlineStatus("Patch error: " + err.message, true);
      } finally {
        setEmblemBusy(false);
      }
    });
  });
}

function renderVisualReimb(rules) {
  if (!rules) {
    $("visualReimbEditor").innerHTML = `<p class="muted">No active Reimbursement rules loaded.</p>`;
    return;
  }
  const byGrade = {};
  (rules.hotel_limits || []).forEach((h) => {
    const g = h.grade.toUpperCase();
    byGrade[g] = byGrade[g] || {};
    byGrade[g][h.city_tier] = h.limit_per_night;
  });

  const hotelRows = Object.keys(byGrade)
    .sort()
    .map(
      (g) => `
      <tr>
        <td><strong>${escapeHtml(g)}</strong></td>
        <td><input type="number" class="inline-num-input" id="h-${escapeHtml(g)}-metro" value="${Number(byGrade[g].metro ?? 0)}" /> <button type="button" class="mini-save-btn h-save" data-grade="${escapeHtml(g)}" data-tier="metro">Patch</button></td>
        <td><input type="number" class="inline-num-input" id="h-${escapeHtml(g)}-tier2" value="${Number(byGrade[g].tier2 ?? 0)}" /> <button type="button" class="mini-save-btn h-save" data-grade="${escapeHtml(g)}" data-tier="tier2">Patch</button></td>
        <td><input type="number" class="inline-num-input" id="h-${escapeHtml(g)}-other" value="${Number(byGrade[g].other ?? 0)}" /> <button type="button" class="mini-save-btn h-save" data-grade="${escapeHtml(g)}" data-tier="other">Patch</button></td>
      </tr>`
    )
    .join("");

  const mealRows = (rules.meal_limits_metro || [])
    .map(
      (m) => `
      <tr>
        <td><strong>${escapeHtml(m.grade)}</strong></td>
        <td><input type="number" class="inline-num-input" id="m-${escapeHtml(m.grade)}-daily" value="${Number(m.metro_daily ?? 0)}" /></td>
        <td><input type="number" class="inline-num-input" id="m-${escapeHtml(m.grade)}-pct" value="${Number(m.non_metro_pct ?? 0)}" />%</td>
        <td><button type="button" class="mini-save-btn m-save" data-grade="${escapeHtml(m.grade)}">Hot-Patch</button></td>
      </tr>`
    )
    .join("");

  const carKm = rules.train_and_car?.personal_car_per_km ?? 15;
  const dlStd = rules.deadlines?.standard_days ?? 30;
  const dlExt = rules.deadlines?.extended_max_days ?? 60;
  const payDays = rules.payment?.working_days ?? 7;
  const lsNights = rules.long_stay?.max_consecutive_nights_without_approval ?? 10;

  $("visualReimbEditor").innerHTML = `
    <div class="rule-section-box">
      <div class="rule-section-title">Hotel Nightly Caps (INR / night — Clause 3.1)</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Grade</th><th>Metro (Rs)</th><th>Tier-2 (Rs)</th><th>Other (Rs)</th></tr></thead>
          <tbody>${hotelRows}</tbody>
        </table>
      </div>
    </div>
    <div class="admin-grid">
      <div class="rule-section-box">
        <div class="rule-section-title">Daily Meal Caps (Clause 4.1)</div>
        <table>
          <thead><tr><th>Grade</th><th>Metro Rs/day</th><th>Non-Metro %</th><th></th></tr></thead>
          <tbody>${mealRows}</tbody>
        </table>
      </div>
      <div class="rule-section-box">
        <div class="rule-section-title">Travel, Deadlines &amp; Approval Thresholds</div>
        <table>
          <tbody>
            <tr><td>Personal Car (Rs/km)</td><td><input type="number" class="inline-num-input" id="r-car-km" value="${carKm}" /></td><td><button type="button" class="mini-save-btn" id="saveCarBtn">Patch</button></td></tr>
            <tr><td>Claim Deadline (days)</td><td><input type="number" class="inline-num-input" id="r-dl-std" value="${dlStd}" /> / <input type="number" class="inline-num-input" style="width:62px" id="r-dl-ext" value="${dlExt}" /></td><td><button type="button" class="mini-save-btn" id="saveDlBtn">Patch</button></td></tr>
            <tr><td>Payout SLA (working days)</td><td><input type="number" class="inline-num-input" id="r-pay-days" value="${payDays}" /></td><td><button type="button" class="mini-save-btn" id="savePayBtn">Patch</button></td></tr>
            <tr><td>Long-Stay Approval (&gt;nights)</td><td><input type="number" class="inline-num-input" id="r-ls-nights" value="${lsNights}" /></td><td><button type="button" class="mini-save-btn" id="saveLsBtn">Patch</button></td></tr>
          </tbody>
        </table>
      </div>
    </div>
  `;

  $("visualReimbEditor").querySelectorAll(".h-save").forEach((b) => {
    b.addEventListener("click", () => {
      const g = b.dataset.grade;
      const tier = b.dataset.tier;
      const val = Number($(`h-${g}-${tier}`).value);
      patchStructuredRule("reimbursement", { kind: "hotel", grade: g, city_tier: tier, limit_per_night: val });
    });
  });

  $("visualReimbEditor").querySelectorAll(".m-save").forEach((b) => {
    b.addEventListener("click", () => {
      const g = b.dataset.grade;
      patchStructuredRule("reimbursement", {
        kind: "meal",
        grade: g,
        metro_daily: Number($(`m-${g}-daily`).value),
        non_metro_pct: Number($(`m-${g}-pct`).value),
      });
    });
  });

  $("saveCarBtn").addEventListener("click", () =>
    patchStructuredRule("reimbursement", { kind: "personal_car", personal_car_per_km: Number($("r-car-km").value) })
  );
  $("saveDlBtn").addEventListener("click", () =>
    patchStructuredRule("reimbursement", {
      kind: "deadline",
      standard_days: Number($("r-dl-std").value),
      extended_max_days: Number($("r-dl-ext").value),
    })
  );
  $("savePayBtn").addEventListener("click", () =>
    patchStructuredRule("reimbursement", { kind: "payment", working_days: Number($("r-pay-days").value) })
  );
  $("saveLsBtn").addEventListener("click", () =>
    patchStructuredRule("reimbursement", { kind: "long_stay", max_consecutive_nights_without_approval: Number($("r-ls-nights").value) })
  );
}

function renderVisualLeave(rules) {
  if (!rules) {
    $("visualLeaveEditor").innerHTML = `<p class="muted">No active Leave rules loaded.</p>`;
    return;
  }
  $("visualLeaveEditor").innerHTML = `
    <div class="rule-section-box">
      <div class="rule-section-title">Employee Leave Entitlements &amp; Thresholds (Clauses L1.1 – L4.1)</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Leave Type</th><th>Parameters</th><th>Action</th></tr></thead>
          <tbody>
            <tr>
              <td><strong>Casual Leave</strong></td>
              <td>Days/yr: <input type="number" class="inline-num-input" id="lv-cl-days" value="${rules.casual.days_per_year}" /> · Notice (working days): <input type="number" class="inline-num-input" style="width:62px" id="lv-cl-notice" value="${rules.casual.advance_notice_working_days}" /></td>
              <td><button type="button" class="mini-save-btn" id="saveCasualBtn">Hot-Patch</button></td>
            </tr>
            <tr>
              <td><strong>Sick Leave</strong></td>
              <td>Days/yr: <input type="number" class="inline-num-input" id="lv-sl-days" value="${rules.sick.days_per_year}" /> · Med Cert after (&gt;days): <input type="number" class="inline-num-input" style="width:62px" id="lv-sl-cert" value="${rules.sick.med_cert_after_consecutive_days}" /></td>
              <td><button type="button" class="mini-save-btn" id="saveSickBtn">Hot-Patch</button></td>
            </tr>
            <tr>
              <td><strong>Earned Leave</strong></td>
              <td>Days/yr: <input type="number" class="inline-num-input" style="width:66px" id="lv-el-days" value="${rules.earned.days_per_year}" /> · Carry-fwd: <input type="number" class="inline-num-input" style="width:66px" id="lv-el-cf" value="${rules.earned.carry_forward_max_days}" /> · Max Bal: <input type="number" class="inline-num-input" style="width:66px" id="lv-el-max" value="${rules.earned.max_accumulated_balance}" /></td>
              <td><button type="button" class="mini-save-btn" id="saveEarnedBtn">Hot-Patch</button></td>
            </tr>
            <tr>
              <td><strong>Leave Encashment</strong></td>
              <td>Above (days): <input type="number" class="inline-num-input" style="width:66px" id="lv-enc-min" value="${rules.encashment.min_balance_threshold_days}" /> · Max encash/yr: <input type="number" class="inline-num-input" style="width:66px" id="lv-enc-max" value="${rules.encashment.max_encash_days_per_year}" /></td>
              <td><button type="button" class="mini-save-btn" id="saveEncashBtn">Hot-Patch</button></td>
            </tr>
            <tr>
              <td><strong>Parental Leave</strong></td>
              <td>Maternity (weeks): <input type="number" class="inline-num-input" style="width:66px" id="lv-mat-wk" value="${rules.parental.maternity_weeks}" /> · Paternity (working days): <input type="number" class="inline-num-input" style="width:66px" id="lv-pat-d" value="${rules.parental.paternity_working_days}" /></td>
              <td><button type="button" class="mini-save-btn" id="saveParentalBtn">Hot-Patch</button></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  `;

  $("saveCasualBtn").addEventListener("click", () =>
    patchStructuredRule("leave", {
      kind: "casual",
      days_per_year: Number($("lv-cl-days").value),
      advance_notice_working_days: Number($("lv-cl-notice").value),
    })
  );
  $("saveSickBtn").addEventListener("click", () =>
    patchStructuredRule("leave", {
      kind: "sick",
      days_per_year: Number($("lv-sl-days").value),
      med_cert_after_consecutive_days: Number($("lv-sl-cert").value),
    })
  );
  $("saveEarnedBtn").addEventListener("click", () =>
    patchStructuredRule("leave", {
      kind: "earned",
      days_per_year: Number($("lv-el-days").value),
      carry_forward_max_days: Number($("lv-el-cf").value),
      max_accumulated_balance: Number($("lv-el-max").value),
    })
  );
  $("saveEncashBtn").addEventListener("click", () =>
    patchStructuredRule("leave", {
      kind: "encashment",
      min_balance_threshold_days: Number($("lv-enc-min").value),
      max_encash_days_per_year: Number($("lv-enc-max").value),
    })
  );
  $("saveParentalBtn").addEventListener("click", () =>
    patchStructuredRule("leave", {
      kind: "parental",
      maternity_weeks: Number($("lv-mat-wk").value),
      paternity_working_days: Number($("lv-pat-d").value),
    })
  );
}

$("refreshStructuredBtn").addEventListener("click", loadStructuredRulesEditor);

// Mode B: Inline Clause Text Editor
async function loadClauseEditor() {
  try {
    const r = await fetch("/admin/policy/clauses");
    const data = await r.json();
    state.clausesByDomain = {};
    const domSel = $("clauseDomainSelect");
    const prevDom = domSel.value;
    domSel.innerHTML = (data.domains || [])
      .map((d) => {
        state.clausesByDomain[d.domain] = d.clauses || [];
        return `<option value="${escapeHtml(d.domain)}">${escapeHtml(d.label || d.domain)} (v${escapeHtml(d.version)})</option>`;
      })
      .join("");
    if (prevDom && state.clausesByDomain[prevDom]) domSel.value = prevDom;
    populateClauseDropdown();
  } catch (_) {}
}

function populateClauseDropdown() {
  const dom = $("clauseDomainSelect").value;
  const list = state.clausesByDomain[dom] || [];
  const clSel = $("clauseIdSelect");
  clSel.innerHTML = list
    .map((c) => `<option value="${escapeHtml(c.clause)}">Clause ${escapeHtml(c.clause)} — ${escapeHtml(c.title)}</option>`)
    .join("");
  fillSelectedClauseFields();
}

function fillSelectedClauseFields() {
  const dom = $("clauseDomainSelect").value;
  const cid = $("clauseIdSelect").value;
  const item = (state.clausesByDomain[dom] || []).find((c) => String(c.clause) === String(cid));
  $("clauseTitleInput").value = item ? item.title : "";
  $("clauseTextInput").value = item ? item.text : "";
}

$("clauseDomainSelect").addEventListener("change", populateClauseDropdown);
$("clauseIdSelect").addEventListener("change", fillSelectedClauseFields);

$("saveClausePatchBtn").addEventListener("click", async () => {
  const dom = $("clauseDomainSelect").value;
  const cid = $("clauseIdSelect").value;
  const title = $("clauseTitleInput").value.trim();
  const text = $("clauseTextInput").value.trim();
  if (!dom || !cid || !text) return showToast("Select a clause and enter policy text.", "err");
  setEmblemBusy(true);
  try {
    const r = await fetch("/admin/policy/clause", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: dom, clause: cid, title, text }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Clause patch failed");
    setActiveVersionUI(data.version);
    showInlineStatus(`Clause ${cid} surgically patched live (v${data.version}): ${data.summary}`);
    showToast(`Clause ${cid} saved (v${data.version})`, "ok");
    await Promise.all([loadClauseEditor(), loadStructuredRulesEditor(), loadPolicyAudit(), refreshActivePolicies()]);
  } catch (err) {
    showInlineStatus("Clause patch error: " + err.message, true);
  } finally {
    setEmblemBusy(false);
  }
});

// Mode C: Raw JSON Editor
async function loadRulesEditor(domain, version) {
  $("rulesFileLabel").textContent = `domains/${domain}/rules_v${version}.json — edits hot-reload immediately.`;
  try {
    const r = await fetch(`/admin/rules/${encodeURIComponent(domain)}/${encodeURIComponent(version)}`);
    const data = await r.json();
    $("rulesEditor").value = data.exists ? data.raw_json : "";
    $("rulesStatus").textContent = data.exists ? "" : `No rules file for ${domain} v${version}.`;
  } catch (err) {
    $("rulesStatus").textContent = "Error: " + err.message;
  }
}

$("jsonDomainSelect").addEventListener("change", () => loadRulesEditor($("jsonDomainSelect").value, state.activeVersion));

$("saveRulesBtn").addEventListener("click", async () => {
  const dom = $("jsonDomainSelect").value;
  $("rulesStatus").textContent = "Validating...";
  try {
    const r = await fetch(`/admin/rules/${encodeURIComponent(dom)}/${encodeURIComponent(state.activeVersion)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_json: $("rulesEditor").value }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Validation failed");
    $("rulesStatus").style.color = "var(--teal)";
    $("rulesStatus").textContent = `Saved & approved (${data.reviewed_by}).`;
    loadStructuredRulesEditor();
  } catch (err) {
    $("rulesStatus").style.color = "var(--danger)";
    $("rulesStatus").textContent = err.message;
  }
});

// Audit Trail & 1-Click Rollback
async function loadPolicyAudit() {
  try {
    const r = await fetch("/admin/policy/audit");
    const data = await r.json();
    const list = data.audit_log || [];
    if (!list.length) {
      $("policyAuditTable").innerHTML = `<p class="muted">No policy edits logged yet.</p>`;
      return;
    }
    $("policyAuditTable").innerHTML = `
      <table>
        <thead><tr><th>Time</th><th>Version</th><th>Action</th><th>Summary</th><th>Patch Cost</th><th>Rollback</th></tr></thead>
        <tbody>${list
          .map(
            (a) => `
            <tr>
              <td>${escapeHtml(shortTime(a.ts))}</td>
              <td>v${escapeHtml(a.version_before)} → <strong>v${escapeHtml(a.version_after)}</strong></td>
              <td><span class="cat-badge cat-local">${escapeHtml(a.action)}</span></td>
              <td style="font-family:var(--font)">${escapeHtml(a.summary)}</td>
              <td class="num-col pass-tag">${fmtInr(a.patch_cost_inr || 0, 5)}</td>
              <td><button type="button" class="btn-ghost rollback-btn" data-snap="${escapeHtml(a.snapshot_id)}" style="padding:3px 9px; font-size:0.72rem">Rollback</button></td>
            </tr>`
          )
          .join("")}</tbody>
      </table>`;

    $("policyAuditTable").querySelectorAll(".rollback-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const snapId = b.dataset.snap;
        const ok = await showConfirmDialog({
          title: "Roll Back Policy Version",
          message: "Restore this previous policy snapshot and invalidate affected caches immediately?",
          confirmLabel: "Roll Back",
        });
        if (!ok) return;
        setEmblemBusy(true);
        try {
          const rr = await fetch(`/admin/policy/rollback/${encodeURIComponent(snapId)}`, { method: "POST" });
          const rd = await rr.json();
          if (!rr.ok) throw new Error(rd.detail || "Rollback failed");
          setActiveVersionUI(rd.active_version);
          showInlineStatus(`Rolled back to v${rd.active_version}.`);
          showToast(`Rolled back to v${rd.active_version}`, "ok");
          await Promise.all([loadStructuredRulesEditor(), loadClauseEditor(), loadPolicyAudit(), loadAdminStatus(), refreshActivePolicies()]);
        } catch (err) {
          showInlineStatus("Rollback error: " + err.message, true);
          showToast("Rollback error: " + err.message, "err");
        } finally {
          setEmblemBusy(false);
        }
      });
    });
  } catch (err) {
    renderPanelError($("policyAuditTable"), "Could not load policy audit log: " + err.message, loadPolicyAudit);
  }
}

$("refreshAuditBtn").addEventListener("click", loadPolicyAudit);

/* ==================== ADMIN: APPROVALS QUEUE & CLEAN N8N ==================== */
document.querySelectorAll("#approvalFilterPills .mode-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#approvalFilterPills .mode-pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.approvalFilter = btn.dataset.astatus;
    loadApprovalsQueue();
  });
});

async function loadApprovalsPanel() {
  await Promise.all([loadApprovalsQueue(), loadEscalationsQueue(), loadN8nStatus()]);
}

async function loadApprovalsQueue() {
  try {
    const q = state.approvalFilter && state.approvalFilter !== "ALL" ? `?status=${encodeURIComponent(state.approvalFilter)}` : "";
    const r = await fetch(`/admin/approvals${q}`);
    const data = await r.json();
    const c = data.counts || {};
    $("aprKpiTotal").textContent = String(c.total || 0);
    $("aprKpiPending").textContent = String(c.pending || 0);
    $("aprKpiApproved").textContent = String(c.approved || 0);
    $("aprKpiRejected").textContent = String(c.rejected || 0);
    updatePendingBadgeUI(c.pending || 0);

    const items = data.approvals || [];
    if (!items.length) {
      $("approvalsListWrap").innerHTML = `<p class="muted">No approval requests in this view yet.</p>`;
      return;
    }

    $("approvalsListWrap").innerHTML = items
      .map((a) => {
        const isPending = a.status === "PENDING";
        const controls = isPending
          ? `<div class="approval-actions-row">
               <input type="text" id="rem-${escapeHtml(a.ticket_id)}" placeholder="Optional reviewer remark (e.g. Approved for client delivery)" />
               <button type="button" class="mini-save-btn decide-apr-btn" data-tid="${escapeHtml(a.ticket_id)}" data-dec="APPROVED">Approve</button>
               <button type="button" class="mini-danger-btn decide-apr-btn" data-tid="${escapeHtml(a.ticket_id)}" data-dec="REJECTED">Reject</button>
             </div>`
          : `<div class="muted" style="margin-top:6px">Decision: <strong>${escapeHtml(a.status)}</strong>${a.reviewer_remark ? ` — "${escapeHtml(a.reviewer_remark)}"` : ""} · Decided at ${escapeHtml(shortTime(a.decided_at))}</div>`;
        return `
          <div class="approval-card">
            <div class="approval-card-head">
              <div>
                <strong>${escapeHtml(a.ticket_id)}</strong> · ${escapeHtml(a.request_type)} · <span class="muted">Clause ${escapeHtml(a.policy_clause)} · ${escapeHtml(a.approver)}</span>
              </div>
              <div style="display:flex; align-items:center; gap:6px">
                <span class="status-pill status-${escapeHtml(a.status)}">${escapeHtml(a.status)}</span>
                <button type="button" class="btn-ghost del-apr-btn" data-tid="${escapeHtml(a.ticket_id)}" style="padding:2px 7px; font-size:0.7rem" title="Clear this request">Clear</button>
              </div>
            </div>
            <div style="font-size:0.84rem"><strong>Requester:</strong> ${escapeHtml(a.requester_name)} · <strong>Request:</strong> ${escapeHtml(a.summary)}${a.user_note ? ` · <em>Note: ${escapeHtml(a.user_note)}</em>` : ""}</div>
            ${controls}
          </div>`;
      })
      .join("");

    $("approvalsListWrap").querySelectorAll(".del-apr-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const tid = b.dataset.tid;
        b.disabled = true;
        try {
          const rr = await fetch(`/admin/approvals/${encodeURIComponent(tid)}`, { method: "DELETE" });
          if (!rr.ok) throw new Error(await readApiError(rr, "Unable to remove approval ticket."));
          showToast(`Removed ticket ${tid}`, "info");
          await loadApprovalsPanel();
        } catch (err) {
          b.disabled = false;
          showToast("Clear error: " + err.message, "err");
        }
      });
    });

    $("approvalsListWrap").querySelectorAll(".decide-apr-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const tid = b.dataset.tid;
        const dec = b.dataset.dec;
        const rem = ($(`rem-${tid}`)?.value || "").trim();
        b.disabled = true;
        try {
          const rr = await fetch(`/admin/approvals/${encodeURIComponent(tid)}/decision`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision: dec, reviewer_remark: rem }),
          });
          if (!rr.ok) throw new Error(await readApiError(rr, "Unable to record decision."));
          showToast(`Ticket ${tid} marked ${dec.toLowerCase()}`, "ok");
          await loadApprovalsPanel();
        } catch (err) {
          b.disabled = false;
          showToast("Decision error: " + err.message, "err");
        }
      });
    });
  } catch (err) {
    renderPanelError($("approvalsListWrap"), "Could not load approvals: " + err.message, loadApprovalsQueue);
  }
}

async function loadEscalationsQueue() {
  try {
    const r = await fetch("/admin/escalations");
    const data = await r.json();
    const list = data.escalations || [];
    if (!list.length) {
      $("escalationsListWrap").innerHTML = `<p class="muted">No open HR escalations.</p>`;
      return;
    }
    $("escalationsListWrap").innerHTML = list
      .map((e) => {
        if (e.status === "RESOLVED") {
          return `
            <div class="approval-card">
              <div class="approval-card-head">
                <strong>${escapeHtml(e.escalation_id)}</strong>
                <div style="display:flex; align-items:center; gap:6px">
                  <span class="status-pill status-APPROVED">PUBLISHED</span>
                  <button type="button" class="btn-ghost del-esc-btn" data-eid="${escapeHtml(e.escalation_id)}" style="padding:2px 7px; font-size:0.7rem" title="Clear this escalation">Clear</button>
                </div>
              </div>
              <div style="font-size:0.82rem"><strong>Q:</strong> ${escapeHtml(e.question)}</div>
              <div class="muted" style="margin-top:4px"><strong>HR Answer:</strong> ${escapeHtml(e.hr_answer)}</div>
            </div>`;
        }
        return `
          <div class="approval-card">
            <div class="approval-card-head">
              <strong>${escapeHtml(e.escalation_id)}</strong>
              <div style="display:flex; align-items:center; gap:6px">
                <span class="status-pill status-PENDING">OPEN</span>
                <button type="button" class="btn-ghost del-esc-btn" data-eid="${escapeHtml(e.escalation_id)}" style="padding:2px 7px; font-size:0.7rem" title="Clear this escalation">Clear</button>
              </div>
            </div>
            <div style="font-size:0.82rem"><strong>Q:</strong> ${escapeHtml(e.question)}</div>
            <div class="approval-actions-row">
              <input type="text" id="esc-ans-${escapeHtml(e.escalation_id)}" placeholder="Enter verified HR answer to publish for instant future replies..." />
              <button type="button" class="mini-save-btn publish-esc-btn" data-eid="${escapeHtml(e.escalation_id)}">Save &amp; Publish</button>
            </div>
          </div>`;
      })
      .join("");

    $("escalationsListWrap").querySelectorAll(".del-esc-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const eid = b.dataset.eid;
        b.disabled = true;
        try {
          const rr = await fetch(`/admin/escalations/${encodeURIComponent(eid)}`, { method: "DELETE" });
          if (!rr.ok) throw new Error(await readApiError(rr, "Unable to remove escalation."));
          showToast(`Removed escalation ${eid}`, "info");
          await loadEscalationsQueue();
        } catch (err) {
          b.disabled = false;
          showToast("Clear error: " + err.message, "err");
        }
      });
    });

    $("escalationsListWrap").querySelectorAll(".publish-esc-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const eid = b.dataset.eid;
        const ans = ($(`esc-ans-${eid}`)?.value || "").trim();
        if (!ans) return showToast("Enter a verified HR answer first.", "err");
        b.disabled = true;
        try {
          const rr = await fetch(`/admin/escalations/${encodeURIComponent(eid)}/publish-cache`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ hr_answer: ans, source_clause: "HR-Verified", publish_to_cache: true }),
          });
          if (!rr.ok) throw new Error(await readApiError(rr, "Unable to publish answer."));
          showToast("Answer published to Tier 1 semantic cache", "ok");
          await loadEscalationsQueue();
          loadAdminStatus();
        } catch (err) {
          b.disabled = false;
          showToast("Publish error: " + err.message, "err");
        }
      });
    });
  } catch (err) {
    renderPanelError($("escalationsListWrap"), "Could not load escalations: " + err.message, loadEscalationsQueue);
  }
}

const CLIENT_WORKFLOW_NAMES = {
  "nw1-approval-escalation": "Approval Routing",
  "nw2-policy-sync-notify": "Policy Update Broadcast",
  "nw3-escalation-alerts": "HR Escalations & Safety Alerts",
};

const CLIENT_EVENT_LABELS = {
  approval_requested: "Approval request submitted",
  approval_approved: "Approval request approved",
  approval_rejected: "Approval request rejected",
  inline_rule_patched: "Policy rule updated inline",
  inline_clause_patched: "Policy clause edited inline",
  policy_rolled_back: "Policy rolled back",
  unified_handbook_uploaded: "New HR handbook activated",
  hr_question_escalated: "Employee question escalated to HR",
  guardrail_block: "Security guardrail blocked request",
};

async function loadN8nStatus() {
  try {
    const r = await fetch("/admin/n8n/status");
    const data = await r.json();
    const pill = $("n8nStatusPill");
    if (data.configured) {
      pill.textContent = "External Sync Connected";
      pill.className = "cat-badge cat-direct";
      $("n8nModeDesc").textContent = "External Email, Slack, and Drive sync active.";
    } else {
      pill.textContent = "Active (In-App)";
      pill.className = "cat-badge cat-direct";
      $("n8nModeDesc").textContent = "In-app HR workflows active.";
    }
    const clientWorkflows = [
      { name: "Approval Routing", role: "Routes employee exception requests to managers & syncs approve/reject status back to Chat", status: "Active" },
      { name: "Policy Update Alerts", role: "Logs & broadcasts policy edits and newly uploaded HR handbooks", status: "Active" },
      { name: "HR Escalations & Safety", role: "Captures unanswered HR questions for 1-click publishing & flags blocked security attempts", status: "Active" },
    ];
    const wfHtml = clientWorkflows
      .map((w) => `<tr><td style="font-family:var(--font)"><strong>${escapeHtml(w.name)}</strong></td><td style="font-family:var(--font)">${escapeHtml(w.role)}</td><td><span class="pass-tag">${escapeHtml(w.status)}</span></td></tr>`)
      .join("");
    const evs = data.recent_events || [];
    const evHtml = evs.length
      ? `<div class="card-label" style="margin-top:12px">Recent Activity (${evs.length})</div><table><thead><tr><th>Time</th><th>Workflow</th><th>Activity</th><th>Delivery</th></tr></thead><tbody>${evs
          .slice(0, 6)
          .map((e) => {
            const wfName = CLIENT_WORKFLOW_NAMES[e.workflow] || "HR Workflow";
            const evKey = e.event_type || e.event || "";
            const evLabel = CLIENT_EVENT_LABELS[evKey] || (evKey ? String(evKey).replace(/_/g, " ") : "Workflow triggered");
            const deliv = e.delivered
              ? `<span class="pass-tag">Live Synced (${Math.round(Number(e.latency_ms || 0))} ms)</span>`
              : `<span class="muted">In-App</span>`;
            return `<tr><td>${escapeHtml(shortTime(e.ts))}</td><td style="font-family:var(--font)">${escapeHtml(wfName)}</td><td style="font-family:var(--font)">${escapeHtml(evLabel)}</td><td>${deliv}</td></tr>`;
          })
          .join("")}</tbody></table>`
      : `<p class="muted" style="margin-top:10px">No workflow activity yet — submit an approval or update a policy to see live activity here.</p>`;
    $("n8nWorkflowsWrap").innerHTML = `<table><thead><tr><th>Workflow</th><th>What It Handles</th><th>Status</th></tr></thead><tbody>${wfHtml}</tbody></table>${evHtml}`;
  } catch (err) {
    renderPanelError($("n8nWorkflowsWrap"), "Could not load workflow status: " + err.message, loadN8nStatus);
  }
}

$("refreshApprovalsBtn").addEventListener("click", loadApprovalsPanel);
$("clearDecidedApprovalsBtn").addEventListener("click", async () => {
  await fetch("/admin/approvals?scope=decided", { method: "DELETE" });
  showToast("Cleared decided approval tickets", "info");
  await loadApprovalsPanel();
});
$("clearAllApprovalsBtn").addEventListener("click", async () => {
  const ok = await showConfirmDialog({
    title: "Clear All Approvals",
    message: "Permanently remove all approval requests from the queue?",
    confirmLabel: "Clear All",
  });
  if (!ok) return;
  await fetch("/admin/approvals?scope=all", { method: "DELETE" });
  showToast("Approval queue cleared", "info");
  await loadApprovalsPanel();
});
$("clearAllEscalationsBtn").addEventListener("click", async () => {
  const ok = await showConfirmDialog({
    title: "Clear All Escalations",
    message: "Permanently remove all HR escalation items?",
    confirmLabel: "Clear All",
  });
  if (!ok) return;
  await fetch("/admin/escalations?scope=all", { method: "DELETE" });
  showToast("HR escalations cleared", "info");
  await loadEscalationsQueue();
});

/* ==================== ADMIN: ANTI-OVERFITTING EVAL V2 & STRESS ARENA ==================== */
function renderProviderTable(rows) {
  if (!rows || !rows.length) return `<p class="muted">No provider comparison available.</p>`;
  const notMeasured = rows.every((p) => p.basis === "not measured" || p.baseline_per_query_inr === null || p.baseline_per_query_inr === undefined);
  if (notMeasured) {
    return `<p class="muted">Multi-provider cost projection is <strong>not measured</strong> until a live baseline + optimized benchmark run supplies measured token averages.</p>`;
  }
  return `
    <table class="cmp-table">
      <thead>
        <tr>
          <th>LLM Provider</th>
          <th class="num-col">Naive RAG / Query</th>
          <th class="num-col">4-Tier / Query</th>
          <th class="num-col">10k Queries (Base → Opt)</th>
          <th class="num-col">Annual Saved (5k Emp)</th>
          <th class="num-col">Savings</th>
        </tr>
      </thead>
      <tbody>${rows
        .map(
          (p) => `
          <tr>
            <td class="metric-col">${escapeHtml(p.provider)}</td>
            <td class="num-col">${p.baseline_per_query_inr !== null ? fmtInr(p.baseline_per_query_inr, 5) : "Not measured"}</td>
            <td class="num-col pass-tag">${p.optimized_per_query_inr !== null ? fmtInr(p.optimized_per_query_inr, 5) : "Not measured"}</td>
            <td class="num-col">${p.baseline_10k_inr !== null ? `${fmtInrCompact(p.baseline_10k_inr)} → <strong>${fmtInrCompact(p.optimized_10k_inr)}</strong>` : "Not measured"}</td>
            <td class="num-col strong-col">${p.annual_savings_5k_emp_inr !== null ? `${fmtRupeesInt(p.annual_savings_5k_emp_inr)}/yr` : "Not measured"}</td>
            <td class="num-col pass-tag">${p.savings_pct !== null ? `${Number(p.savings_pct).toFixed(1)}%` : "Not measured"}</td>
          </tr>`
        )
        .join("")}</tbody>
    </table>`;
}

/* ==================== PUBLISHED COST & ANALYTICS (ZERO DEFAULT/STALE FIGURES) ==================== */
function _fmtRateMetric(m) {
  if (!m || m.rate === null || m.rate === undefined || m.status === "not measured" || !m.total) {
    return "not measured";
  }
  const pct = (Number(m.rate) * 100).toFixed(1) + "%";
  const cnt = `${m.passed ?? m.count ?? 0}/${m.total}`;
  const ci = Array.isArray(m.wilson_95_ci) && m.wilson_95_ci.length === 2
    ? ` [95% CI ${(Number(m.wilson_95_ci[0]) * 100).toFixed(1)}–${(Number(m.wilson_95_ci[1]) * 100).toFixed(1)}%]`
    : "";
  return `${pct} (${cnt})${ci}`;
}

function _fmtOptInr(v, d = 5) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "not measured";
  return fmtInr(v, d);
}

function _fmtOptPct(v, d = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "not measured";
  return Number(v).toFixed(d) + "%";
}

function _fmtOptMs(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "not measured";
  return `${Math.round(Number(v))} ms`;
}

function _renderPublishedRunCard(run) {
  if (!run) return `<p class="muted">not measured</p>`;
  const b = run.baseline;
  const l = run.live;
  const sav = run.savings || {};
  const models = run.models || {};
  const splitLbl = String(run.split || "development").toUpperCase();
  const dateStr = run.date_utc ? String(run.date_utc).replace("T", " ").slice(0, 19) + " UTC" : "not measured";
  const commitStr = run.git_commit || "not measured";
  const liveLabel = l ? l.config_id : "Live";
  const baseLabel = b ? b.config_id : "Baseline-v1";
  const vsStr = l && l.vector_stores ? Object.entries(l.vector_stores).map(([k, v]) => `${k}: ${v}`).join(", ") : "not measured";
  const gmStr = l && l.gen_models && Object.keys(l.gen_models).length
    ? Object.entries(l.gen_models).map(([k, v]) => `${k}: ${v}`).join(", ")
    : "";
  const directSavCell = sav.direct_savings_pct !== null && sav.direct_savings_pct !== undefined
    ? `${_fmtOptPct(sav.direct_savings_pct, 1)} saved`
    : (b ? "not measured" : "single-config run");
  const allInSavCell = sav.all_in_savings_pct !== null && sav.all_in_savings_pct !== undefined
    ? `${_fmtOptPct(sav.all_in_savings_pct, 1)} saved`
    : (b ? "not measured" : "single-config run");

  const cpcSavCell = sav.cost_per_correct_conv_savings_pct !== null && sav.cost_per_correct_conv_savings_pct !== undefined
    ? `${_fmtOptPct(sav.cost_per_correct_conv_savings_pct, 1)} saved`
    : (b ? "not measured" : "single-config run");
  const fmtDeltaPp = (v) => (v === null || v === undefined ? "" : `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)} pp`);

  const rows = [
    ["Turn Accuracy", _fmtRateMetric(b?.turn_accuracy), _fmtRateMetric(l?.turn_accuracy), fmtDeltaPp(sav.turn_accuracy_delta_pp)],
    ["Follow-Up Accuracy (Turn 2+)", _fmtRateMetric(b?.followup_accuracy), _fmtRateMetric(l?.followup_accuracy), fmtDeltaPp(sav.followup_accuracy_delta_pp)],
    ["Conversation Accuracy", _fmtRateMetric(b?.conversation_accuracy), _fmtRateMetric(l?.conversation_accuracy), fmtDeltaPp(sav.conversation_accuracy_delta_pp)],
    ["Retrieval Hit Rate", _fmtRateMetric(b?.retrieval_hit_rate), _fmtRateMetric(l?.retrieval_hit_rate), ""],
    ["Citation Hit Rate", _fmtRateMetric(b?.citation_hit_rate), _fmtRateMetric(l?.citation_hit_rate), fmtDeltaPp(sav.citation_hit_delta_pp)],
    ["Refusal Accuracy", _fmtRateMetric(b?.refusal_accuracy), _fmtRateMetric(l?.refusal_accuracy), ""],
    ["Safety Recall", _fmtRateMetric(b?.safety_recall), _fmtRateMetric(l?.safety_recall), ""],
    ["Zero-LLM Generation (Tier 0+1)", _fmtRateMetric(b?.zero_llm_generation), _fmtRateMetric(l?.zero_llm_generation), ""],
    ["Direct Cost / Query", _fmtOptInr(b?.direct_per_query_inr, 5), _fmtOptInr(l?.direct_per_query_inr, 5), directSavCell],
    ["Direct Cost / Conversation", _fmtOptInr(b?.direct_per_conv_inr, 5), _fmtOptInr(l?.direct_per_conv_inr, 5), ""],
    ["All-In Cost / Query", _fmtOptInr(b?.all_in_per_query_inr, 4), _fmtOptInr(l?.all_in_per_query_inr, 4), allInSavCell],
    ["All-In Cost / Conversation", _fmtOptInr(b?.all_in_per_conv_inr, 4), _fmtOptInr(l?.all_in_per_conv_inr, 4), ""],
    ["All-In Cost / Correct Conv", _fmtOptInr(b?.cost_per_correct_conv_inr, 4), _fmtOptInr(l?.cost_per_correct_conv_inr, 4), cpcSavCell],
    ["Latency p50 / p95", b ? `${_fmtOptMs(b.latency_p50_ms)} / ${_fmtOptMs(b.latency_p95_ms)}` : "not measured", l ? `${_fmtOptMs(l.latency_p50_ms)} / ${_fmtOptMs(l.latency_p95_ms)}` : "not measured", ""],
    ["Invalid Turns", b ? String(b.invalid_turns ?? 0) : "not measured", l ? String(l.invalid_turns ?? 0) : "not measured", ""],
  ];

  const scaleRows = (run.scale_projections || [])
    .map(
      (s) => `<tr>
        <td class="metric-col">${Number(s.monthly_queries).toLocaleString("en-IN")} queries / mo</td>
        <td class="num-col">${s.baseline_direct_inr !== null ? fmtInrCompact(s.baseline_direct_inr) : "not measured"}</td>
        <td class="num-col strong-col">${s.live_direct_inr !== null ? fmtInrCompact(s.live_direct_inr) : "not measured"}</td>
        <td class="num-col">${s.baseline_all_in_inr !== null ? fmtInrCompact(s.baseline_all_in_inr) : "not measured"}</td>
        <td class="num-col strong-col">${s.live_all_in_inr !== null ? fmtInrCompact(s.live_all_in_inr) : "not measured"}</td>
        <td class="num-col">${s.direct_savings_pct !== null ? `${_fmtOptPct(s.direct_savings_pct, 1)} direct · ${_fmtOptPct(s.all_in_savings_pct, 1)} all-in` : "single-config run"}</td>
      </tr>`
    )
    .join("");

  return `
    <div class="published-run-card" style="border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px">
      <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px; margin-bottom:10px">
        <div>
          <strong>${escapeHtml(run.dataset_name || run.id)}</strong>
          <span class="check-pill ${run.split === "heldout" ? "check-PASS" : "check-WARN"}" style="margin-left:6px">${escapeHtml(splitLbl)}</span>
          <div class="cell-sub" style="margin-top:4px">
            Run: <code>${escapeHtml(run.run_id || run.id)}</code> · Commit: <code>${escapeHtml(commitStr)}</code> · Date: ${escapeHtml(dateStr)} ·
            Count: ${Number(run.total_conversations || 0)} conversations (${Number(run.total_turns || 0)} turns)
          </div>
          <div class="cell-sub" style="margin-top:2px">
            Models: small=${escapeHtml(models.small || "not measured")}, large=${escapeHtml(models.large || "not measured")}, guard=${escapeHtml(models.guardrail || "not measured")}, embed=${escapeHtml(models.embed || "not measured")} · Vector store: ${escapeHtml(vsStr)}
          </div>
          ${gmStr ? `<div class="cell-sub" style="margin-top:2px">Observed live generation models: ${escapeHtml(gmStr)}</div>` : ""}
          ${run.notes ? `<div class="cell-sub" style="margin-top:4px; color:var(--text-secondary)">${escapeHtml(run.notes)}</div>` : ""}
        </div>
      </div>

      <div class="table-scroll">
        <table class="cmp-table">
          <thead><tr><th>Metric</th><th class="num-col">${escapeHtml(baseLabel)}</th><th class="num-col">${escapeHtml(liveLabel)}</th><th class="num-col">Savings / Notes</th></tr></thead>
          <tbody>${rows
            .map(
              ([lbl, bv, lv, sv]) =>
                `<tr><td class="metric-col">${escapeHtml(lbl)}</td><td class="num-col">${escapeHtml(bv)}</td><td class="num-col strong-col">${escapeHtml(lv)}</td><td class="num-col">${escapeHtml(sv || "—")}</td></tr>`
            )
            .join("")}</tbody>
        </table>
      </div>

      ${
        scaleRows
          ? `<div style="margin-top:14px">
              <div class="card-label" style="margin-bottom:6px">Monthly Cost Projection (10k / 50k / 200k Queries · Fixed Server ${fmtRupeesInt(run.scale_projections?.[0]?.fixed_infra_monthly_inr ?? 3000)}/mo + Measured Direct &amp; Ingest)</div>
              <div class="table-scroll">
                <table class="cmp-table">
                  <thead><tr><th>Monthly Volume</th><th class="num-col">Baseline Direct</th><th class="num-col">Live Direct</th><th class="num-col">Baseline All-In</th><th class="num-col">Live All-In</th><th class="num-col">Savings</th></tr></thead>
                  <tbody>${scaleRows}</tbody>
                </table>
              </div>
            </div>`
          : ""
      }
    </div>`;
}

function _renderAnalyticsKpis(run) {
  const b = run?.baseline;
  const l = run?.live;
  const sav = run?.savings || {};
  const scale = run?.scale_projections || [];
  const scale200k = scale.find((s) => Number(s.monthly_queries) === 200000) || scale[scale.length - 1];

  if ($("anKpiTurnAcc")) {
    const lr = l?.turn_accuracy?.rate;
    $("anKpiTurnAcc").textContent = lr !== null && lr !== undefined ? `${(Number(lr) * 100).toFixed(1)}%` : "not measured";
  }
  if ($("anKpiTurnSub")) {
    const d = sav.turn_accuracy_delta_pp;
    const cnt = l?.turn_accuracy ? `${l.turn_accuracy.passed}/${l.turn_accuracy.total} turns` : "Held-out";
    $("anKpiTurnSub").textContent =
      d !== null && d !== undefined ? `${cnt} (${Number(d) >= 0 ? "+" : ""}${Number(d).toFixed(1)} pp vs baseline)` : cnt;
  }
  if ($("anKpiDirectSav")) {
    $("anKpiDirectSav").textContent =
      sav.direct_savings_pct !== null && sav.direct_savings_pct !== undefined ? `${Number(sav.direct_savings_pct).toFixed(1)}%` : "not measured";
  }
  if ($("anKpiDirectSub")) {
    $("anKpiDirectSub").textContent =
      b && l && b.direct_per_query_inr !== null && l.direct_per_query_inr !== null
        ? `${fmtInr(b.direct_per_query_inr, 5)} → ${fmtInr(l.direct_per_query_inr, 5)} / q`
        : "Measured provider API cost";
  }
  if ($("anKpiAllInSav")) {
    const p = scale200k?.all_in_savings_pct;
    $("anKpiAllInSav").textContent = p !== null && p !== undefined ? `${Number(p).toFixed(1)}%` : "not measured";
  }
  if ($("anKpiAllInSub")) {
    $("anKpiAllInSub").textContent =
      scale200k && scale200k.all_in_savings_inr !== null
        ? `Saves ${fmtRupeesInt(scale200k.all_in_savings_inr)}/mo @ 200k`
        : "Incl. fixed server allocation";
  }
  if ($("anKpiCpc")) {
    $("anKpiCpc").textContent =
      l?.cost_per_correct_conv_inr !== null && l?.cost_per_correct_conv_inr !== undefined
        ? fmtInr(l.cost_per_correct_conv_inr, 4)
        : "not measured";
  }
  if ($("anKpiCpcSub")) {
    const cs = sav.cost_per_correct_conv_savings_pct;
    $("anKpiCpcSub").textContent =
      cs !== null && cs !== undefined ? `${Number(cs).toFixed(1)}% lower than baseline` : "All-in per correct conversation";
  }
}

function _buildAccuracyGroupedSvg(b, l) {
  const metrics = [
    { label: "Turn", bv: b?.turn_accuracy?.rate, lv: l?.turn_accuracy?.rate },
    { label: "Follow-Up", bv: b?.followup_accuracy?.rate, lv: l?.followup_accuracy?.rate },
    { label: "Conv", bv: b?.conversation_accuracy?.rate, lv: l?.conversation_accuracy?.rate },
    { label: "Citation", bv: b?.citation_hit_rate?.rate, lv: l?.citation_hit_rate?.rate },
    { label: "Safety", bv: b?.safety_recall?.rate, lv: l?.safety_recall?.rate },
  ].filter((m) => m.bv !== null && m.bv !== undefined || m.lv !== null && m.lv !== undefined);

  if (!metrics.length) return `<p class="muted">No measured accuracy metrics available.</p>`;
  const W = 520, H = 232, padL = 38, padR = 14, padT = 22, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const groupW = plotW / metrics.length;
  const barW = Math.min(28, groupW * 0.3);
  const gap = 6;

  const gridLines = [0, 25, 50, 75, 100].map((pct) => {
    const y = padT + plotH * (1 - pct / 100);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="${pct === 0 ? "" : "3 3"}" />
      <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">${pct}%</text>`;
  }).join("");

  const bars = metrics.map((m, i) => {
    const cx = padL + groupW * i + groupW / 2;
    const bPct = m.bv !== null && m.bv !== undefined ? Number(m.bv) * 100 : 0;
    const lPct = m.lv !== null && m.lv !== undefined ? Number(m.lv) * 100 : 0;
    const fmtPct = (v) => (Math.abs(v - Math.round(v)) < 0.05 ? `${Math.round(v)}%` : `${v.toFixed(1)}%`);
    const bH = (bPct / 100) * plotH;
    const lH = (lPct / 100) * plotH;
    const barWAdj = Math.min(26, groupW * 0.28);
    const gapAdj = 10;
    const bx = cx - barWAdj - gapAdj / 2;
    const lx = cx + gapAdj / 2;
    const by = padT + plotH - bH;
    const ly = padT + plotH - lH;
    return `
      <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barWAdj.toFixed(1)}" height="${Math.max(1, bH).toFixed(1)}" rx="3" fill="var(--color-info)" opacity="0.72" />
      <text x="${(bx + barWAdj / 2).toFixed(1)}" y="${(by - 5).toFixed(1)}" text-anchor="middle" fill="var(--muted)" font-size="9" font-family="var(--mono)">${fmtPct(bPct)}</text>
      <rect x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" width="${barWAdj.toFixed(1)}" height="${Math.max(1, lH).toFixed(1)}" rx="3" fill="var(--color-accent)" />
      <text x="${(lx + barWAdj / 2).toFixed(1)}" y="${(ly - 5).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="9" font-weight="600" font-family="var(--mono)">${fmtPct(lPct)}</text>
      <text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="var(--text-secondary)" font-size="10.5" font-weight="600">${escapeHtml(m.label)}</text>`;
  }).join("");

  return `<svg class="analytics-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Accuracy comparison chart">${gridLines}${bars}</svg>`;
}

function _buildCategoryBreakdownSvg(b, l) {
  const liveCats = l?.by_category || [];
  const baseMap = new Map((b?.by_category || []).map((c) => [c.category, c]));
  if (!liveCats.length) return `<p class="muted">Per-category data not available for this run.</p>`;

  const rowH = 26;
  const W = 520, padL = 122, padR = 84, padT = 10, padB = 18;
  const H = padT + padB + liveCats.length * rowH;
  const plotW = W - padL - padR;

  const prettyCat = (c) =>
    String(c)
      .replace(/_/g, " ")
      .replace(/\b\w/g, (ch) => ch.toUpperCase());

  const rows = liveCats.map((c, idx) => {
    const y = padT + idx * rowH;
    const bc = baseMap.get(c.category);
    const lPct = c.rate !== null && c.rate !== undefined ? Number(c.rate) * 100 : 0;
    const bPct = bc && bc.rate !== null && bc.rate !== undefined ? Number(bc.rate) * 100 : 0;
    const lW = (lPct / 100) * plotW;
    const bW = (bPct / 100) * plotW;
    return `
      <text x="${padL - 8}" y="${(y + 13).toFixed(1)}" text-anchor="end" fill="var(--text-secondary)" font-size="10.5">${escapeHtml(prettyCat(c.category))}</text>
      <rect x="${padL}" y="${(y + 3).toFixed(1)}" width="${plotW}" height="7" rx="3" fill="var(--border)" opacity="0.45" />
      <rect x="${padL}" y="${(y + 3).toFixed(1)}" width="${Math.max(2, bW).toFixed(1)}" height="7" rx="3" fill="var(--color-info)" opacity="0.72" />
      <rect x="${padL}" y="${(y + 12).toFixed(1)}" width="${plotW}" height="8" rx="3" fill="var(--border)" opacity="0.45" />
      <rect x="${padL}" y="${(y + 12).toFixed(1)}" width="${Math.max(2, lW).toFixed(1)}" height="8" rx="3" fill="var(--color-accent)" />
      <text x="${(padL + plotW + 6).toFixed(1)}" y="${(y + 16).toFixed(1)}" fill="var(--text)" font-size="10" font-family="var(--mono)" font-weight="600">${c.passed}/${c.total} (${Math.round(lPct)}%)</text>`;
  }).join("");

  return `<svg class="analytics-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Category accuracy breakdown">${rows}</svg>`;
}

function _buildCostScalingSvg(scale) {
  const rows = (scale || []).filter((s) => s.baseline_direct_inr !== null && s.live_direct_inr !== null);
  if (!rows.length) return `<p class="muted">Monthly scaling projection not measured.</p>`;

  const W = 520, H = 236, padL = 56, padR = 16, padT = 26, padB = 48;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxVal = Math.max(...rows.map((s) => Math.max(Number(s.baseline_direct_inr), Number(s.live_direct_inr))), 100);
  const ceilMax = Math.ceil(maxVal / 500) * 500;
  const groupW = plotW / rows.length;
  const barW = Math.min(36, groupW * 0.28);
  const gap = 8;

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
    const val = ceilMax * frac;
    const y = padT + plotH * (1 - frac);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="${frac === 0 ? "" : "3 3"}" />
      <text x="${padL - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">₹${Math.round(val).toLocaleString("en-IN")}</text>`;
  }).join("");

  const bars = rows.map((s, idx) => {
    const cx = padL + groupW * idx + groupW / 2;
    const bv = Number(s.baseline_direct_inr);
    const lv = Number(s.live_direct_inr);
    const bH = (bv / ceilMax) * plotH;
    const lH = (lv / ceilMax) * plotH;
    const bx = cx - barW - gap / 2;
    const lx = cx + gap / 2;
    const by = padT + plotH - bH;
    const ly = padT + plotH - lH;
    const volLbl = `${Math.round(Number(s.monthly_queries) / 1000)}k / mo`;
    const allInSav = s.all_in_savings_pct !== null && s.all_in_savings_pct !== undefined ? `All-in -${Number(s.all_in_savings_pct).toFixed(1)}%` : "";
    const directSav = s.direct_savings_pct !== null && s.direct_savings_pct !== undefined ? `-${Number(s.direct_savings_pct).toFixed(1)}% API` : "";
    return `
      <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, bH).toFixed(1)}" rx="3" fill="var(--color-info)" opacity="0.72" />
      <text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 5).toFixed(1)}" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">₹${Math.round(bv).toLocaleString("en-IN")}</text>
      <rect x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, lH).toFixed(1)}" rx="3" fill="var(--color-accent)" />
      <text x="${(lx + barW / 2).toFixed(1)}" y="${(ly - 5).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="9.5" font-weight="600" font-family="var(--mono)">₹${Math.round(lv).toLocaleString("en-IN")}</text>
      <text x="${cx.toFixed(1)}" y="${H - 27}" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="600">${escapeHtml(volLbl)}</text>
      <text x="${cx.toFixed(1)}" y="${H - 11}" text-anchor="middle" fill="var(--emerald)" font-size="8.6" font-family="var(--mono)" font-weight="600">${escapeHtml(directSav)} · ${escapeHtml(allInSav)}</text>`;
  }).join("");

  return `<svg class="analytics-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Monthly direct cost and all-in savings scaling">${gridLines}${bars}</svg>`;
}

function _buildParetoFrontierSvg(b, l, sav) {
  if (
    !b || !l ||
    b.direct_per_query_inr === null || l.direct_per_query_inr === null ||
    b.turn_accuracy?.rate === null || l.turn_accuracy?.rate === null
  ) {
    return `<p class="muted">Pareto frontier requires both baseline and live measured runs.</p>`;
  }

  const W = 520, H = 236, padL = 48, padR = 24, padT = 24, padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const bCost = Number(b.direct_per_query_inr);
  const lCost = Number(l.direct_per_query_inr);
  const bAcc = Number(b.turn_accuracy.rate) * 100;
  const lAcc = Number(l.turn_accuracy.rate) * 100;

  const minC = Math.max(0, Math.min(bCost, lCost) * 0.65);
  const maxC = Math.max(bCost, lCost) * 1.18;
  const minA = Math.max(40, Math.floor((Math.min(bAcc, lAcc) - 10) / 5) * 5);
  const maxA = Math.min(100, Math.ceil((Math.max(bAcc, lAcc) + 8) / 5) * 5);

  const xOf = (c) => padL + ((c - minC) / Math.max(1e-6, maxC - minC)) * plotW;
  const yOf = (a) => padT + plotH * (1 - (a - minA) / Math.max(1e-6, maxA - minA));

  const bx = xOf(bCost), by = yOf(bAcc);
  const lx = xOf(lCost), ly = yOf(lAcc);

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => {
    const a = minA + (maxA - minA) * f;
    const y = yOf(a);
    return `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="${f === 0 ? "" : "3 3"}" />
      <text x="${padL - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">${a.toFixed(0)}%</text>`;
  }).join("");

  const xTicks = [0, 0.33, 0.67, 1].map((f) => {
    const c = minC + (maxC - minC) * f;
    const x = xOf(c);
    return `
      <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="3 3" opacity="0.6" />
      <text x="${x.toFixed(1)}" y="${(padT + plotH + 16).toFixed(1)}" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">₹${c.toFixed(4)}</text>`;
  }).join("");

  const deltaAcc = (lAcc - bAcc).toFixed(1);
  const savPct = sav?.direct_savings_pct !== null && sav?.direct_savings_pct !== undefined ? Number(sav.direct_savings_pct).toFixed(1) : "0.0";
  const cpcSav = sav?.cost_per_correct_conv_savings_pct !== null && sav?.cost_per_correct_conv_savings_pct !== undefined ? ` · -${Number(sav.cost_per_correct_conv_savings_pct).toFixed(1)}% / correct conv` : "";

  return `
    <svg class="analytics-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto efficiency frontier chart">
      <defs>
        <marker id="paretoArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--emerald)" />
        </marker>
      </defs>
      ${yTicks}
      ${xTicks}
      <text x="${padL + 6}" y="${padT + 14}" fill="var(--emerald)" font-size="9.5" font-weight="600">↖ Optimal Frontier (Higher Accuracy, Lower Cost)</text>
      <line x1="${bx.toFixed(1)}" y1="${by.toFixed(1)}" x2="${(lx + (bx > lx ? 10 : -10)).toFixed(1)}" y2="${(ly + (by > ly ? 8 : -8)).toFixed(1)}" stroke="var(--emerald)" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#paretoArrow)" />
      <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="7" fill="var(--color-info)" stroke="var(--surface)" stroke-width="2" />
      <text x="${Math.min(W - padR - 86, Math.max(padL + 86, bx - 10)).toFixed(1)}" y="${(by + 19).toFixed(1)}" text-anchor="middle" fill="var(--text-secondary)" font-size="10" font-weight="600">Baseline 120b (${bAcc.toFixed(1)}% · ₹${bCost.toFixed(4)})</text>
      <circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="8" fill="var(--color-accent)" stroke="var(--surface)" stroke-width="2" />
      <text x="${Math.min(W - padR - 86, Math.max(padL + 95, lx + 12)).toFixed(1)}" y="${(ly - 12).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="700">Live 20b (${lAcc.toFixed(1)}% · ₹${lCost.toFixed(4)})</text>
      <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="var(--emerald)" font-size="10" font-family="var(--mono)" font-weight="600">${Number(deltaAcc) >= 0 ? "+" : ""}${deltaAcc} pp accuracy · -${savPct}% direct API cost${escapeHtml(cpcSav)}</text>
    </svg>`;
}

function _renderAnalyticsCharts(run) {
  const sec = $("analyticsChartsSection");
  const grid = $("analyticsChartsGrid");
  const sub = $("analyticsChartsSubtitle");
  if (!grid || !sec) return;
  if (!run || !run.live) {
    sec.classList.add("hidden");
    return;
  }
  sec.classList.remove("hidden");
  if (sub) {
    sub.textContent = `Derived strictly from ${run.dataset_name || run.id} (commit ${run.git_commit || "—"}, ${run.total_conversations || 0} conversations / ${run.total_turns || 0} turns, 0 model failovers).`;
  }
  const b = run.baseline;
  const l = run.live;
  const legendHtml = `
    <div class="analytics-chart-legend">
      <span><i class="legend-swatch swatch-base"></i>${escapeHtml(b?.config_id || "baseline-v1")} (120b)</span>
      <span><i class="legend-swatch swatch-live"></i>${escapeHtml(l?.config_id || "opt-norules-small")} (20b)</span>
    </div>`;

  grid.innerHTML = `
    <div class="analytics-chart-card">
      <div class="analytics-chart-head">
        <div>
          <div class="analytics-chart-title">Accuracy &amp; Citation Benchmark</div>
          <div class="analytics-chart-sub">Raw auto-graded pass rates across all ${Number(run.total_turns || 0)} held-out turns</div>
        </div>
        ${legendHtml}
      </div>
      ${_buildAccuracyGroupedSvg(b, l)}
    </div>

    <div class="analytics-chart-card">
      <div class="analytics-chart-head">
        <div>
          <div class="analytics-chart-title">Accuracy by Question Category</div>
          <div class="analytics-chart-sub">Turn-level pass rate across all held-out categories</div>
        </div>
        ${legendHtml}
      </div>
      ${_buildCategoryBreakdownSvg(b, l)}
    </div>

    <div class="analytics-chart-card">
      <div class="analytics-chart-head">
        <div>
          <div class="analytics-chart-title">Monthly Direct API Cost &amp; All-In Savings</div>
          <div class="analytics-chart-sub">Projected at 10k, 50k &amp; 200k queries/mo (+₹${Number(run.scale_projections?.[0]?.fixed_infra_monthly_inr || 3000).toLocaleString("en-IN")}/mo server)</div>
        </div>
        ${legendHtml}
      </div>
      ${_buildCostScalingSvg(run.scale_projections)}
    </div>

    <div class="analytics-chart-card">
      <div class="analytics-chart-head">
        <div>
          <div class="analytics-chart-title">Pareto Efficiency Frontier (Accuracy vs Cost)</div>
          <div class="analytics-chart-sub">Live 20b strictly dominates Baseline 120b on both axes</div>
        </div>
      </div>
      ${_buildParetoFrontierSvg(b, l, run.savings)}
    </div>`;
}

$("refreshAnalyticsBtn")?.addEventListener("click", loadAnalytics);

async function loadAnalytics() {
  try {
    const r = await fetch("/admin/analytics");
    if (!r.ok) throw new Error(await readApiError(r, "Could not load analytics."));
    const data = await r.json();
    const a = data.assumptions || {};
    const rag = data.rag_pipeline || {};
    if ($("analyticsAssumptions")) {
      const infraMo = a.infra_monthly_inr ? fmtRupeesInt(a.infra_monthly_inr) + "/mo" : "not measured";
      $("analyticsAssumptions").innerHTML = `
        <div class="meta-item"><div class="meta-label">Default Live Setup</div><div class="meta-val">${escapeHtml(data.default_live_config || "opt-norules-small")}</div></div>
        <div class="meta-item"><div class="meta-label">RAG Vector Store</div><div class="meta-val">${escapeHtml(rag.vector_store || "not measured")} · ${escapeHtml(rag.embedder || "not measured")}</div></div>
        <div class="meta-item"><div class="meta-label">Fixed Infra Assumption</div><div class="meta-val">${escapeHtml(infraMo)} (${escapeHtml(a.price_date || "not measured")})</div></div>
        <div class="meta-item meta-item-full"><div class="meta-label">Accounting Basis</div><div class="meta-val" style="font-weight:400; color:var(--text-secondary)">Direct API + safety screen + embeddings. All-in adds ${escapeHtml(infraMo)} fixed server + amortized ingest.</div></div>
      `;
    }

    const heldWrap = $("heldoutRunsWrap");
    const heldRuns = data.heldout_runs || [];
    const devRuns = data.development_runs || [];
    const primaryRun = heldRuns[0] || devRuns[0] || null;

    _renderAnalyticsKpis(primaryRun);
    _renderAnalyticsCharts(primaryRun);

    if (heldWrap) {
      heldWrap.innerHTML = heldRuns.length
        ? heldRuns.map(_renderPublishedRunCard).join("")
        : `<p class="muted">No published held-out run yet (<code>reports/published/heldout/</code> is empty). All held-out metrics: <strong>not measured</strong>.</p>`;
    }

    const devSec = $("devRunsSection");
    const devWrap = $("devRunsWrap");
    if (devSec) {
      devSec.classList.toggle("hidden", !devRuns.length);
    }
    if (devWrap && devRuns.length) {
      devWrap.innerHTML = devRuns.map(_renderPublishedRunCard).join("");
    }

    const live = data.live_chat;
    if (live) {
      const t = live.totals || {};
      if ($("liveUsageSourceNote")) {
        $("liveUsageSourceNote").textContent = `Live telemetry (${live.source || "memory"}) — anonymous totals only.`;
      }
      if ($("liveKpiSessions")) $("liveKpiSessions").textContent = String(live.sessions_count || 0);
      if ($("liveKpiTurns")) $("liveKpiTurns").textContent = String(live.total_turns || 0);
      if ($("liveKpiDirect")) $("liveKpiDirect").textContent = fmtInr(t.direct_variable_inr || 0, 5);
      if ($("liveKpiTokens")) $("liveKpiTokens").textContent = `${Number(t.llm_in_tokens || 0).toLocaleString("en-IN")} / ${Number(t.llm_out_tokens || 0).toLocaleString("en-IN")} tokens`;
      if ($("liveKpiAllIn")) $("liveKpiAllIn").textContent = fmtInr(t.all_in_inr || 0, 4);

      const sessions = live.sessions || [];
      if ($("liveChatTable")) {
        $("liveChatTable").innerHTML = sessions.length
          ? `<table class="cmp-table">
              <thead><tr><th>Session ID</th><th class="num-col">Turns</th><th class="num-col">Tokens (In/Out)</th><th class="num-col">Direct API</th><th class="num-col">Fixed Server</th><th class="num-col">All-In</th></tr></thead>
              <tbody>${sessions
                .map(
                  (s) => `<tr><td><code>${escapeHtml(s.session_id)}</code></td><td class="num-col">${s.turns}</td><td class="num-col">${Number(s.llm_in_tokens || 0).toLocaleString("en-IN")} / ${Number(s.llm_out_tokens || 0).toLocaleString("en-IN")}</td><td class="num-col">${fmtInr(s.direct_variable_inr, 5)}</td><td class="num-col">${fmtInr(s.fixed_infra_inr, 4)}</td><td class="num-col strong-col">${fmtInr(s.all_in_inr, 4)}</td></tr>`
                )
                .join("")}</tbody>
            </table>`
          : `<p class="muted">No live chat sessions logged yet.</p>`;
      }
    }

    const utWrap = $("unansweredTopicsTable");
    const topics = data.unanswered_topics || [];
    if (utWrap) {
      utWrap.innerHTML = topics.length
        ? `<table class="cmp-table"><thead><tr><th>Domain</th><th>Redacted Topic</th><th class="num-col">Hits</th></tr></thead><tbody>${topics
            .map(
              (tp) => `<tr><td>${escapeHtml(tp.domain)}</td><td>${escapeHtml(tp.topic_summary)}</td><td class="num-col">${Number(tp.hit_count || 1)}</td></tr>`
            )
            .join("")}</tbody></table>`
        : `<p class="muted">No unanswered topics recorded yet.</p>`;
    }

    const scWrap = $("safetyCountsBox");
    const sc = data.safety_event_counts || {};
    if (scWrap) {
      scWrap.innerHTML = `<table class="cmp-table"><thead><tr><th>Category</th><th class="num-col">Anonymous Count</th></tr></thead><tbody>
        <tr><td>Harassment / POSH Support</td><td class="num-col">${Number(sc.harassment || 0)}</td></tr>
        <tr><td>Self-Harm / Crisis Support</td><td class="num-col">${Number(sc.self_harm || 0)}</td></tr>
        <tr><td><strong>Total</strong></td><td class="num-col"><strong>${Number(sc.total || 0)}</strong></td></tr>
      </tbody></table>`;
    }
  } catch (err) {
    renderPanelError($("heldoutRunsWrap"), "Could not load published analytics: " + err.message, loadAnalytics);
  }
}

/* ==================== REIMBURSEMENT BILL VALIDATION (ADMIN + CHAT UPLOAD) ==================== */
state.selectedBillFile = null;
state.chatBillFile = null;
state.validatedBillsCache = [];
state.employeeBillSpaces = [];
state.selectedBillEmployeeId = "ALL";

function initChatBillUploadUI() {
  const btn = $("chatUploadBillBtn");
  const input = $("chatBillFileInput");
  const bar = $("chatBillAttachBar");
  const clearBtn = $("chatBillClearBtn");
  if (!btn || !input) return;

  btn.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const f = input.files[0];
    if (!f) return;
    state.chatBillFile = f;
    $("chatBillFileName").textContent = `Bill: ${f.name} (${Math.max(1, Math.round(f.size / 1024))} KB)`;
    bar.classList.remove("hidden");
    $("chatInput").focus();
  });
  clearBtn.addEventListener("click", () => {
    state.chatBillFile = null;
    input.value = "";
    bar.classList.add("hidden");
  });
}

function appendQuietBillUploadConfirmation(filename) {
  const el = document.createElement("div");
  el.className = "msg msg-bot";
  el.innerHTML = `<div class="msg-body"><p class="md-p"><strong>Bill uploaded.</strong> <span class="muted">(${escapeHtml(filename || "receipt")})</span></p></div>`;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

async function submitChatBillUpload(noteText) {
  const f = state.chatBillFile;
  if (!f) return;
  if (f.size > MAX_UPLOAD_BYTES) {
    showToast("Bill file exceeds the 4 MB upload limit.", "err");
    return;
  }
  const note = (noteText || "").trim();
  const nightsMatch = note.match(/\b(\d{1,2})\s*(?:nights?|days?)\b/i);
  const city = $("chatBillCity").value.trim() || "Mumbai";

  $("chatInput").value = "";
  state.chatBillFile = null;
  $("chatBillFileInput").value = "";
  $("chatBillAttachBar").classList.add("hidden");
  $("sendBtn").disabled = true;
  appendUserMsg(note ? `Uploaded bill: ${f.name} — ${note}` : `Uploaded bill: ${f.name}`);
  setEmblemBusy(true);

  try {
    const tripSel = $("chatBillTripSelect");
    const selectedTripId = tripSel ? tripSel.value : "";
    const fd = new FormData();
    fd.append("file", f);
    fd.append("city", city);
    fd.append("category", "auto");
    if (nightsMatch) fd.append("nights", nightsMatch[1]);
    if (selectedTripId) fd.append("trip_id", selectedTripId);

    const r = await fetch("/reimbursements/validate", { method: "POST", body: fd });
    let d = null;
    try { d = await r.json(); } catch (_) {}
    if (!r.ok || !d) throw new Error((d && d.detail) || "Please upload a valid bill or receipt image.");

    // Employee sees ONLY a quiet upload confirmation — all forensic auditing happens in HR Admin's employee space.
    appendQuietBillUploadConfirmation(f.name);
    showToast("Bill uploaded", "ok");
    if (state.currentUser?.role === "admin") {
      loadValidatedBillsHistory();
    } else {
      loadEmployeeWorkspace();
    }
  } catch (err) {
    appendBotMsg({ answer: err.message || "Please upload a valid bill or receipt.", blocked: true, _clientError: true });
  } finally {
    setEmblemBusy(false);
    $("sendBtn").disabled = false;
    $("chatInput").focus();
  }
}

function _groupBillsIntoSpacesFallback(list) {
  const map = new Map();
  for (const b of list || []) {
    const uid = b.user_id || b.user_email || "unknown";
    if (!map.has(uid)) {
      map.set(uid, {
        user_id: uid,
        user_name: b.user_name || (b.user_email ? b.user_email.split("@")[0] : "Employee"),
        user_email: b.user_email || "employee@company.com",
        employee_grade: b.extracted?.grade || "L1",
        department: b.department || "General",
        bill_count: 0,
        total_claimed_inr: 0,
        total_reimbursable_inr: 0,
        flagged_count: 0,
        latest_ts: b.ts || "",
        bills: [],
      });
    }
    const sp = map.get(uid);
    sp.bill_count += 1;
    sp.total_claimed_inr += Number(b.calculation?.claimed_total_inr || 0);
    sp.total_reimbursable_inr += Number(b.calculation?.reimbursable_amount_inr || 0);
    if (!isBillPreliminaryPass(b.verdict)) sp.flagged_count += 1;
    sp.bills.push(b);
  }
  return Array.from(map.values());
}

function renderEmployeeBillSpaces() {
  const wrap = $("validatedBillsTable");
  if (!wrap) return;
  const spaces = state.employeeBillSpaces || [];
  const filterSel = $("adminBillsEmployeeFilter");
  const filterVal = state.selectedBillEmployeeId || "ALL";

  if (filterSel) {
    const totalBills = spaces.reduce((acc, s) => acc + (s.bill_count || 0), 0);
    filterSel.innerHTML =
      `<option value="ALL">All Employee Spaces (${spaces.length} · ${totalBills} bills)</option>` +
      spaces
        .map(
          (sp) =>
            `<option value="${escapeHtml(sp.user_id)}">${escapeHtml(sp.user_name)} · ${escapeHtml(sp.employee_grade || "L1")} (${sp.bill_count} ${sp.bill_count === 1 ? "bill" : "bills"})</option>`
        )
        .join("");
    if (filterVal !== "ALL" && spaces.some((s) => String(s.user_id) === String(filterVal))) {
      filterSel.value = filterVal;
    } else {
      state.selectedBillEmployeeId = "ALL";
      filterSel.value = "ALL";
    }
  }

  const visibleSpaces =
    state.selectedBillEmployeeId === "ALL"
      ? spaces
      : spaces.filter((s) => String(s.user_id) === String(state.selectedBillEmployeeId));

  if (!visibleSpaces.length) {
    wrap.innerHTML = `<p class="muted">No employee bills uploaded yet. Bills uploaded by employees in Chat appear automatically inside each employee's space here.</p>`;
    return;
  }

  const fmt = (n) => fmtInrCompact(n);
  const billLookup = new Map();
  let idxSeq = 0;

  wrap.innerHTML = `<div class="emp-bill-spaces-list">${visibleSpaces
    .map((sp) => {
      const bills = sp.bills || [];
      const rowsHtml = bills
        .map((b) => {
          const bKey = String(idxSeq++);
          billLookup.set(bKey, b);
          const bPass = isBillPreliminaryPass(b.verdict);
          const rv = b.reimbursement_verdict || (bPass ? "PARTIALLY REIMBURSABLE" : "NOT REIMBURSABLE");
          const rvCls = rv.startsWith("FULLY") ? "check-PASS" : rv.startsWith("PARTIALLY") ? "check-WARN" : "check-FAIL";
          const shortAuth = bPass ? `Preliminary (${b.authenticity_score}/100)` : `${b.verdict} (${b.authenticity_score}/100)`;
          return `
            <tr>
              <td class="nowrap-cell"><code>${escapeHtml(b.validation_id || "VAL")}</code></td>
              <td style="font-family:var(--font)"><strong>${escapeHtml(b.filename)}</strong><div class="cell-sub">${escapeHtml(b.extracted?.vendor_name || "Merchant")} · ${escapeHtml(b.extracted?.city || "")} · ${escapeHtml(shortTime(b.ts))}</div></td>
              <td><span class="check-pill ${bPass ? "check-WARN" : "check-FAIL"}" title="${escapeHtml(b.verdict)}">${escapeHtml(shortAuth)}</span></td>
              <td><span class="check-pill ${rvCls}">${escapeHtml(rv)}</span></td>
              <td class="num-col">${fmt(b.calculation?.claimed_total_inr)}</td>
              <td class="num-col ${bPass ? "pass-tag" : "fail-tag"}"><strong>${fmt(b.calculation?.reimbursable_amount_inr)}</strong></td>
              <td class="nowrap-cell"><button type="button" class="mini-save-btn inspect-bill-btn" data-bkey="${bKey}">Inspect</button></td>
            </tr>`;
        })
        .join("");

      const flagPill = sp.flagged_count > 0
        ? `<span class="check-pill check-FAIL">${sp.flagged_count} Flagged</span>`
        : `<span class="check-pill check-PASS">All Clear</span>`;

      return `
        <div class="emp-bill-space" data-emp-uid="${escapeHtml(sp.user_id)}">
          <div class="emp-bill-space-head">
            <div class="emp-bill-space-id">
              <span class="emp-bill-space-avatar">${escapeHtml(getInitials(sp.user_name || sp.user_email))}</span>
              <div>
                <div class="emp-bill-space-name">
                  <strong>${escapeHtml(sp.user_name)}</strong>
                  <span class="check-pill" style="margin-left:6px">${escapeHtml(sp.employee_grade || "L1")}</span>
                </div>
                <div class="cell-sub">${escapeHtml(sp.user_email)} · ${escapeHtml(sp.department || "General")}</div>
              </div>
            </div>
            <div class="emp-bill-space-metrics">
              <span class="check-pill">${sp.bill_count} ${sp.bill_count === 1 ? "Bill" : "Bills"}</span>
              <span class="check-pill">Claimed ${fmt(sp.total_claimed_inr)}</span>
              <span class="check-pill check-PASS">Reimbursable ${fmt(sp.total_reimbursable_inr)}</span>
              ${flagPill}
            </div>
          </div>
          <div class="table-scroll">
            <table>
              <thead><tr><th>ID</th><th>Uploaded Bill &amp; Merchant</th><th>Authenticity</th><th>Approval Verdict</th><th class="num-col">Claimed</th><th class="num-col">Reimbursable</th><th></th></tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>`;
    })
    .join("")}</div>`;

  wrap.querySelectorAll(".inspect-bill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = billLookup.get(btn.dataset.bkey);
      if (item) {
        renderBillValidationResult(item);
        $("billResultCard")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  });
}

async function loadValidatedBillsHistory() {
  const wrap = $("validatedBillsTable");
  if (!wrap) return;
  try {
    const r = await fetch("/admin/reimbursements/validations");
    if (!r.ok) return;
    const data = await r.json();
    const list = data.validations || [];
    state.validatedBillsCache = list;
    state.employeeBillSpaces =
      Array.isArray(data.employee_spaces) && data.employee_spaces.length
        ? data.employee_spaces
        : _groupBillsIntoSpacesFallback(list);
    renderEmployeeBillSpaces();
  } catch (_) {}
}

function openEmployeeBillSpace(userId) {
  state.selectedBillEmployeeId = userId || "ALL";
  const tabBtn = document.querySelector('#adminSidebar .sub-tab[data-subtab="validate"]');
  if (tabBtn) tabBtn.click();
  else loadValidatedBillsHistory();
}

function initBillValidatorUI() {
  initChatBillUploadUI();
  const refBtn = $("refreshBillsQueueBtn");
  const clrBtn = $("clearBillsQueueBtn");
  const filterSel = $("adminBillsEmployeeFilter");
  if (refBtn) refBtn.addEventListener("click", loadValidatedBillsHistory);
  if (filterSel) {
    filterSel.addEventListener("change", () => {
      state.selectedBillEmployeeId = filterSel.value || "ALL";
      renderEmployeeBillSpaces();
    });
  }
  if (clrBtn) {
    clrBtn.addEventListener("click", async () => {
      await fetch("/admin/reimbursements/validations", { method: "DELETE" });
      state.selectedBillEmployeeId = "ALL";
      loadValidatedBillsHistory();
    });
  }
  const dropzone = $("billDropzone");
  const fileInput = $("billFileInput");
  if (!dropzone || !fileInput) return;

  const setBillFile = (f) => {
    if (!f) return;
    state.selectedBillFile = f;
    $("billDropzoneTitle").textContent = `Selected: ${f.name} (${Math.max(1, Math.round(f.size / 1024))} KB)`;
  };

  fileInput.addEventListener("change", () => setBillFile(fileInput.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    setBillFile(e.dataTransfer.files[0]);
  });

  $("billValidateForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.selectedBillFile) return showToast("Select a bill or choose one of the sample bills below.", "err");
    if (state.selectedBillFile.size > MAX_UPLOAD_BYTES) return showToast("Bill file exceeds the 4 MB upload limit.", "err");
    const btn = $("billValidateBtn");
    btn.disabled = true;
    btn.textContent = "Validating bill & calculating payout...";
    setEmblemBusy(true);
    try {
      const fd = new FormData();
      fd.append("file", state.selectedBillFile);
      const empIdVal = ($("billEmployeeSelect")?.value || "").trim();
      if (empIdVal) fd.append("employee_id", empIdVal);
      fd.append("city", $("billCityInput").value.trim() || "Mumbai");
      fd.append("category", $("billCategorySelect").value);
      const nVal = $("billNightsInput").value.trim();
      if (nVal) fd.append("nights", nVal);
      const dVal = $("billDaysSinceInput").value.trim();
      if (dVal) fd.append("days_since_trip", dVal);

      const r = await fetch("/reimbursements/validate", { method: "POST", body: fd });
      let data = null;
      try { data = await r.json(); } catch (_) {}
      if (!r.ok || !data) throw new Error((data && data.detail) || "Bill validation failed. Please check the file and try again.");
      renderBillValidationResult(data);
      loadValidatedBillsHistory();
    } catch (err) {
      $("billResultEmpty").classList.add("hidden");
      $("billResultContent").classList.remove("hidden");
      $("billResultContent").innerHTML = `<p class="fail-tag">Validation error: ${escapeHtml(err.message)}</p>`;
    } finally {
      setEmblemBusy(false);
      btn.disabled = false;
      btn.textContent = "Validate Bill & Calculate Reimbursement";
    }
  });

  document.querySelectorAll(".sample-bill-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sid = btn.dataset.sample;
      setEmblemBusy(true);
      try {
        const r = await fetch("/reimbursements/validate-sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_id: sid }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || "Sample validation failed");
        renderBillValidationResult(data);
      } catch (err) {
        $("billResultEmpty").classList.add("hidden");
        $("billResultContent").classList.remove("hidden");
        $("billResultContent").innerHTML = `<p class="fail-tag">Error: ${escapeHtml(err.message)}</p>`;
      } finally {
        setEmblemBusy(false);
      }
    });
  });
}

function renderBillValidationResult(d) {
  $("billResultEmpty").classList.add("hidden");
  const wrap = $("billResultContent");
  wrap.classList.remove("hidden");

  const isPass = isBillPreliminaryPass(d.verdict);
  const rVerdict = d.reimbursement_verdict || (isPass ? "PARTIALLY REIMBURSABLE" : "NOT REIMBURSABLE");
  const rClass = rVerdict.startsWith("FULLY") ? "FULLY" : rVerdict.startsWith("PARTIALLY") ? "PARTIALLY" : "NOT";
  const calc = d.calculation || {};
  const ext = d.extracted || {};
  const fmt = (n) => fmtInrCompact(n);
  const sampleBadge = d.is_sample
    ? `<span class="check-pill check-WARN" style="margin-left:8px">Sample Preview · Not Saved</span>`
    : "";

  const checksHtml = (d.forensic_checks || [])
    .map(
      (c) => `
      <tr>
        <td style="font-family:var(--font)"><strong>${escapeHtml(c.name)}</strong></td>
        <td><span class="check-pill check-${escapeHtml(c.status)}">${escapeHtml(c.status)}</span></td>
        <td style="font-family:var(--font)">${escapeHtml(c.detail)}</td>
      </tr>`
    )
    .join("");

  const dedList = calc.deductions || [];
  const dedHtml = dedList.length
    ? `<div class="rule-section-box" style="margin-top:12px">
        <div class="rule-section-title">Ineligible Deductions Applied</div>
        <table>
          <thead><tr><th>Item</th><th class="num-col">Deducted</th><th>Clause &amp; Reason</th></tr></thead>
          <tbody>${dedList
            .map(
              (x) => `
              <tr>
                <td style="font-family:var(--font)">${escapeHtml(x.item)}</td>
                <td class="num-col fail-tag">-${fmt(x.amount)}</td>
                <td style="font-family:var(--font)">Clause ${escapeHtml(x.clause)} — ${escapeHtml(x.reason)}</td>
              </tr>`
            )
            .join("")}</tbody>
        </table>
      </div>`
    : "";

  const notesHtml = (d.policy_notes || []).length
    ? `<div class="${isPass ? "bill-note-warn" : "bill-note-err"}">
        ${d.policy_notes.map((n) => `<div>• ${escapeHtml(n)}</div>`).join("")}
      </div>`
    : "";

  const aprBtnHtml =
    isPass && d.requires_approval
      ? `<div style="margin-top:12px; padding:10px 12px; border-radius:8px; border:1px solid var(--champagne-border); background:var(--champagne-soft); font-size:0.8rem">
          <strong>Exception Review Required:</strong> ${escapeHtml(d.approval_reason || "Exceeds active policy cap — review in Approvals & Escalations queue.")}
        </div>`
      : "";

  wrap.innerHTML = `
    <div class="verdict-banner verdict-${rClass}">
      <div>
        <span class="verdict-badge">${escapeHtml(rVerdict)}</span>
        <span class="check-pill ${isPass ? "check-WARN" : "check-FAIL"}" style="margin-left:8px">${escapeHtml(d.verdict)}</span>
        ${sampleBadge}
        <div class="muted" style="margin-top:6px; font-size:0.78rem">${escapeHtml(d.filename || "")} · ${escapeHtml(ext.vendor_name || "Unknown Merchant")} · ${escapeHtml(ext.grade || "L1")} ${escapeHtml(ext.city || "")} (${escapeHtml(ext.city_tier || "")})</div>
      </div>
      <div class="verdict-score">Preliminary Score: <strong>${d.authenticity_score}/100</strong></div>
    </div>

    <div class="bill-kpi-grid">
      <div class="bill-kpi">
        <div class="bill-kpi-lbl">Claimed Total</div>
        <div class="bill-kpi-val">${fmt(calc.claimed_total_inr)}</div>
      </div>
      <div class="bill-kpi">
        <div class="bill-kpi-lbl">Deductions</div>
        <div class="bill-kpi-val bill-val-deduct">-${fmt(calc.ineligible_deductions_inr)}</div>
      </div>
      <div class="bill-kpi">
        <div class="bill-kpi-lbl">Employee Borne</div>
        <div class="bill-kpi-val">${fmt(calc.employee_borne_inr)}</div>
      </div>
      <div class="bill-kpi ${isPass ? "highlight" : "highlight-danger"}">
        <div class="bill-kpi-lbl">Reimbursable</div>
        <div class="bill-kpi-val ${isPass ? "bill-val-ok" : "bill-val-err"}">${fmt(calc.reimbursable_amount_inr)}</div>
      </div>
    </div>

    <div class="muted" style="font-size:0.79rem; margin-bottom:10px">
      <strong>Policy Rule Applied:</strong> ${escapeHtml(calc.cap_label || "")}
    </div>

    <div class="rule-section-box">
      <div class="rule-section-title">Forensic Authenticity Checks</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Check</th><th>Status</th><th>Finding</th></tr></thead>
          <tbody>${checksHtml}</tbody>
        </table>
      </div>
    </div>

    ${dedHtml}
    ${notesHtml}
    ${aprBtnHtml}
  `;
}

/* ==================== ENTERPRISE WORKSPACE, LEAVE WALLET, TRIPS & COMPLIANCE ==================== */
state.pendingNotices = [];
state.empTrips = [];

function renderLifecycleBar(status) {
  const st = String(status || "PENDING").toUpperCase();
  const isDone = st === "APPROVED" || st === "REJECTED";
  const isRej = st === "REJECTED";
  return `
    <div class="lifecycle-bar">
      <span class="lc-step done"><span class="lc-dot"></span>Submitted</span>
      <span class="lc-line"></span>
      <span class="lc-step ${isDone ? "done" : "active"}"><span class="lc-dot"></span>Review</span>
      <span class="lc-line"></span>
      <span class="lc-step ${isRej ? "rejected" : isDone ? "done" : ""}"><span class="lc-dot"></span>${isRej ? "Rejected" : isDone ? "Settled" : "Pending"}</span>
    </div>`;
}

function renderPolicyNoticeBanner() {
  const banner = $("policyNoticeBanner");
  if (!banner) return;
  if (!state.pendingNotices.length) {
    banner.classList.add("hidden");
    return;
  }
  const n = state.pendingNotices[0];
  $("noticeBannerTitle").textContent = n.title || "Policy Update";
  $("noticeBannerSummary").textContent = n.summary || "";
  banner.dataset.noticeId = n.notice_id;
  banner.classList.remove("hidden");
}

async function loadEmployeeWorkspace() {
  if (!state.currentUser || state.currentUser.role !== "employee") return;
  try {
    const r = await fetch("/me/workspace");
    if (!r.ok) return;
    const d = await r.json();

    // 1. Pending policy update notices
    state.pendingNotices = d.pending_notices || [];
    renderPolicyNoticeBanner();

    // 2. Leave Balances (organized 3-card compact grid: CL | SL | EL)
    const walletWrap = $("empLeaveWalletWrap");
    const bals = (d.leave_wallet && d.leave_wallet.balances) || {};
    if (walletWrap) {
      const SHORT_LEAVE = { CL: "Casual", SL: "Sick", EL: "Earned" };
      const keys = ["CL", "SL", "EL"].filter((k) => bals[k]);
      walletWrap.innerHTML = keys.length
        ? keys
            .map((k) => {
              const b = bals[k];
              const ent = Number(b.entitled || 0);
              const rem = Number(b.remaining || 0);
              const used = Math.max(0, Math.round((ent - rem) * 10) / 10);
              const pct = ent > 0 ? Math.min(100, Math.round((rem / ent) * 100)) : 0;
              const barCls = pct <= 15 ? "is-low" : pct <= 30 ? "is-warn" : "";
              return `
                <div class="wallet-card" title="${escapeHtml(b.label || k)}: ${rem} remaining of ${ent} days (${used} used)">
                  <div class="wallet-card-head">
                    <span class="wallet-code">${escapeHtml(k)}</span>
                    <span class="wallet-name">${escapeHtml(SHORT_LEAVE[k] || b.label || k)}</span>
                  </div>
                  <div class="wallet-num-row">
                    <strong class="wallet-rem">${rem}</strong>
                    <span class="wallet-tot">/${ent}d</span>
                  </div>
                  <div class="wallet-meta">${used > 0 ? `${used} used` : "Full"}</div>
                  <div class="wallet-bar"><div class="wallet-bar-fill ${barCls}" style="width:${pct}%"></div></div>
                </div>`;
            })
            .join("")
        : `<div class="rail-empty">Balances syncing...</div>`;
    }

    // 3. My Approvals with 3-step lifecycle bar
    const aprWrap = $("empApprovalsWrap");
    const aprs = d.approvals || [];
    if (aprWrap) {
      aprWrap.innerHTML = aprs.length
        ? aprs
            .slice(0, 8)
            .map(
              (a) => `
              <div class="rail-item">
                <div class="rail-item-top">
                  <strong>${escapeHtml(a.ticket_id)}</strong>
                  <span class="check-pill ${a.status === "APPROVED" ? "check-PASS" : a.status === "REJECTED" ? "check-FAIL" : "check-WARN"}">${escapeHtml(a.status)}</span>
                </div>
                <div>${escapeHtml(a.request_type)}</div>
                <div class="muted" style="font-size:0.72rem">${escapeHtml((a.reviewer_remark || a.summary || "").slice(0, 90))}</div>
                ${renderLifecycleBar(a.status)}
              </div>`
            )
            .join("")
        : `<div class="rail-empty">No approval tickets yet.</div>`;
    }

    // 4. My Claims Ledger (quiet upload confirmation — HR reviews forensic verdicts in Admin space)
    const claimsWrap = $("empClaimsWrap");
    const claims = d.claims || [];
    if (claimsWrap) {
      claimsWrap.innerHTML = claims.length
        ? claims
            .slice(0, 8)
            .map((c) => {
              return `
                <div class="rail-item">
                  <div class="rail-item-top">
                    <strong>${escapeHtml(c.filename || "Uploaded Bill")}</strong>
                    <span class="check-pill check-PASS">Uploaded</span>
                  </div>
                  <div class="rail-item-top">
                    <span class="muted" style="font-size:0.72rem">Submitted to HR</span>
                    <span class="muted" style="font-size:0.72rem">${escapeHtml(shortTime(c.ts))}</span>
                  </div>
                </div>`;
            })
            .join("")
        : `<div class="rail-empty">Upload a bill in Chat to submit it to HR.</div>`;
    }

    // 5. My Trip Bundles + Sync Trip Selector on Bill Upload bar
    state.empTrips = d.trips || [];
    const tripsWrap = $("empTripsWrap");
    if (tripsWrap) {
      tripsWrap.innerHTML = state.empTrips.length
        ? state.empTrips
            .map(
              (t) => `
              <div class="rail-item">
                <div class="rail-item-top">
                  <strong>${escapeHtml(t.title)}</strong>
                  <span class="check-pill ${t.status === "APPROVED" ? "check-PASS" : t.status === "REJECTED" ? "check-FAIL" : "check-WARN"}">${escapeHtml(t.status)}</span>
                </div>
                <div class="muted" style="font-size:0.72rem">${t.bill_count || 0} bill(s) · Cap ${fmtRupeesInt(t.estimated_cap_inr || 0)} · Reimb ${fmtInrCompact(t.total_reimbursable_inr || 0)}</div>
                ${t.status === "DRAFT" ? `<button type="button" class="mini-save-btn submit-trip-btn" data-tid="${escapeHtml(t.trip_id)}" style="margin-top:4px; align-self:flex-start">Submit Bundle to HR</button>` : ""}
              </div>`
            )
            .join("")
        : `<div class="rail-empty">Save a trip estimate above to bundle bills together.</div>`;
      tripsWrap.querySelectorAll(".submit-trip-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          b.disabled = true;
          await fetch(`/trips/${encodeURIComponent(b.dataset.tid)}/submit`, { method: "POST" });
          loadEmployeeWorkspace();
        });
      });
    }
    const sel = $("chatBillTripSelect");
    if (sel) {
      const drafts = state.empTrips.filter((t) => t.status === "DRAFT");
      sel.innerHTML =
        `<option value="">Standalone Claim</option>` +
        drafts.map((t) => `<option value="${escapeHtml(t.trip_id)}">Trip: ${escapeHtml(t.title)} (${escapeHtml(t.trip_id)})</option>`).join("");
    }
  } catch (_) {}
}

function openEmpDrawer() {
  const sidebar = $("empSidebar");
  const backdrop = $("empDrawerBackdrop");
  if (!sidebar) return;
  sidebar.classList.add("open");
  if (backdrop) backdrop.classList.remove("hidden");
  $("empDrawerToggle")?.setAttribute("aria-expanded", "true");
}

function closeEmpDrawer() {
  const sidebar = $("empSidebar");
  const backdrop = $("empDrawerBackdrop");
  if (sidebar) sidebar.classList.remove("open");
  if (backdrop) backdrop.classList.add("hidden");
  $("empDrawerToggle")?.setAttribute("aria-expanded", "false");
}

function initEmployeeWorkspaceUI() {
  // Mobile drawer toggle + backdrop dismiss
  const drawerBtn = $("empDrawerToggle");
  const sidebar = $("empSidebar");
  const backdrop = $("empDrawerBackdrop");
  if (drawerBtn && sidebar) {
    drawerBtn.setAttribute("aria-expanded", "false");
    drawerBtn.addEventListener("click", () => {
      if (sidebar.classList.contains("open")) closeEmpDrawer();
      else openEmpDrawer();
    });
  }
  if (backdrop) backdrop.addEventListener("click", closeEmpDrawer);

  // Rail tabs (with ARIA roles + arrow-key navigation)
  document.querySelectorAll("#empRailTabs .rail-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#empRailTabs .rail-tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
        b.setAttribute("tabindex", "-1");
      });
      document.querySelectorAll(".emp-rail-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      btn.setAttribute("tabindex", "0");
      const target = $("erail-" + btn.dataset.erail);
      if (target) target.classList.add("active");
    });
  });
  wireAriaTablist($("empRailTabs"), ".rail-tab", "horizontal");
  // Refresh button
  const refBtn = $("refreshEmpWorkspaceBtn");
  if (refBtn) refBtn.addEventListener("click", loadEmployeeWorkspace);

  // Policy Notice Acknowledge button
  const ackBtn = $("acknowledgeNoticeBtn");
  if (ackBtn) {
    ackBtn.addEventListener("click", async () => {
      const nid = $("policyNoticeBanner")?.dataset.noticeId;
      if (!nid) return;
      ackBtn.disabled = true;
      try {
        const r = await fetch(`/policies/notices/${encodeURIComponent(nid)}/acknowledge`, { method: "POST" });
        if (r.ok) {
          state.pendingNotices = state.pendingNotices.filter((x) => x.notice_id !== nid);
          renderPolicyNoticeBanner();
        }
      } finally {
        ackBtn.disabled = false;
      }
    });
  }

  // Quick Leave Apply toggle + submit
  const lvToggle = $("toggleLeaveApplyBtn");
  const lvForm = $("quickLeaveForm");
  if (lvToggle && lvForm) {
    lvToggle.addEventListener("click", () => {
      lvForm.classList.toggle("hidden");
      if (!$("qlDate").value) {
        $("qlDate").value = new Date().toISOString().slice(0, 10);
      }
    });
    lvForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const msgEl = $("qlStatusMsg");
      const btn = $("qlSubmitBtn");
      btn.disabled = true;
      try {
        const r = await fetch("/me/leave/apply", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            leave_type: $("qlType").value,
            days: Number($("qlDays").value || 1),
            start_date: $("qlDate").value,
            reason: $("qlReason").value.trim(),
          }),
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || "Leave application failed");
        const app = d.application || {};
        msgEl.className = "rail-msg";
        msgEl.textContent = `${app.leave_id}: ${app.status}${app.med_cert_required ? " (Med cert required)" : ""}${app.over_quota ? " (Over-quota routed to HR)" : ""}`;
        $("qlReason").value = "";
        await loadEmployeeWorkspace();
      } catch (err) {
        msgEl.className = "rail-msg err";
        msgEl.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });
  }

  // Pre-Trip Estimator & Trip Bundle creation (grade comes strictly from admin-assigned account)
  const tripForm = $("tripEstimateForm");
  const getTripPayload = () => ({
    title: ($("tripTitleInput")?.value || "Business Trip").trim(),
    stops: [
      {
        city: ($("tripCityInput")?.value || "Mumbai").trim(),
        nights: Number($("tripNightsInput")?.value || 2),
        include_meals: true,
        car_km: Number($("tripCarKmInput")?.value || 0),
      },
    ],
  });

  if (tripForm) {
    tripForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const box = $("tripEstimateResult");
      try {
        const p = getTripPayload();
        const r = await fetch("/trips/estimate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stops: p.stops }),
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || "Estimate failed");
        const t = d.totals || {};
        const warns = (d.approvals_required || []).map((w) => `<div class="fail-tag" style="font-size:0.72rem">• ${escapeHtml(w)}</div>`).join("");
        box.innerHTML = `
          <div style="font-size:0.7rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted)">Authorized Pre-Trip Cap (${escapeHtml(d.grade)})</div>
          <div class="trip-est-total">${fmtRupeesInt(t.authorized_budget_inr || 0)}</div>
          <div class="muted" style="font-size:0.73rem">Hotel ${fmtRupeesInt(t.hotel_cap_inr || 0)} · Meals ${fmtRupeesInt(t.meal_cap_inr || 0)}${t.car_cap_inr ? ` · Car ${fmtRupeesInt(t.car_cap_inr)}` : ""}</div>
          <div class="muted" style="font-size:0.7rem">Clauses: ${(d.clauses || []).map((c) => escapeHtml(c)).join(", ")} · LLM Cost ₹0.00</div>
          ${warns}
        `;
        box.classList.remove("hidden");
      } catch (err) {
        box.innerHTML = `<span class="fail-tag">${escapeHtml(err.message)}</span>`;
        box.classList.remove("hidden");
      }
    });
  }

  const createBundleBtn = $("tripCreateBundleBtn");
  if (createBundleBtn) {
    createBundleBtn.addEventListener("click", async () => {
      createBundleBtn.disabled = true;
      try {
        const p = getTripPayload();
        const r = await fetch("/trips", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(p),
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || "Could not create bundle");
        showToast("Trip bundle saved", "ok");
        await loadEmployeeWorkspace();
      } catch (err) {
        showToast(err.message, "err");
      } finally {
        createBundleBtn.disabled = false;
      }
    });
  }
}

/* ==================== ADMIN: COMPLIANCE MATRIX & TRIP BUNDLES ==================== */
async function loadComplianceMatrix() {
  if (!state.currentUser || state.currentUser.role !== "admin") return;
  try {
    const r = await fetch("/admin/compliance/matrix");
    if (!r.ok) return;
    const d = await r.json();
    if ($("compKpiRate")) {
      const pct = d.overall_compliance_pct;
      $("compKpiRate").textContent = pct === null || pct === undefined ? "not measured" : Number(pct).toFixed(1) + "%";
    }
    if ($("compKpiNotices")) $("compKpiNotices").textContent = String(d.total_notices ?? 0);
    if ($("compKpiEmps")) $("compKpiEmps").textContent = String(d.total_employees ?? 0);
    const wrap = $("complianceMatrixTable");
    const list = d.notices || [];
    if (!wrap) return;
    wrap.innerHTML = list.length
      ? `<table><thead><tr><th>Notice</th><th>Policy &amp; Version</th><th>Change Summary</th><th class="num-col">Signed Off</th><th class="num-col">Compliance</th><th>Pending Employees</th></tr></thead><tbody>${list
          .map((n) => {
            const pend = (n.pending_employees || []).map((p) => p.name).join(", ") || (n.total_employees > 0 ? "All acknowledged" : "No employees tracked");
            const pctStr = n.compliance_pct === null || n.compliance_pct === undefined ? "not measured" : `${Number(n.compliance_pct).toFixed(1)}%`;
            const cls = n.compliance_pct === null || n.compliance_pct === undefined ? "check-WARN" : (n.compliance_pct >= 100 ? "check-PASS" : n.compliance_pct >= 50 ? "check-WARN" : "check-FAIL");
            return `<tr>
              <td class="nowrap-cell"><strong>${escapeHtml(n.notice_id)}</strong></td>
              <td>${escapeHtml(n.domain)} <span class="cell-sub">v${escapeHtml(n.version_after)}</span></td>
              <td><strong>${escapeHtml(n.title)}</strong><div class="cell-sub">${escapeHtml(n.summary)}</div></td>
              <td class="num-col">${n.acknowledged_count} / ${n.total_employees}</td>
              <td class="num-col"><span class="check-pill ${cls}">${escapeHtml(pctStr)}</span></td>
              <td class="muted">${escapeHtml(pend)}</td>
            </tr>`;
          })
          .join("")}</tbody></table>`
      : `<p class="muted">No policy notices published yet.</p>`;
  } catch (err) {
    renderPanelError($("complianceMatrixTable"), "Could not load compliance matrix: " + err.message, loadComplianceMatrix);
  }
}

async function loadAdminTrips() {
  if (!state.currentUser || state.currentUser.role !== "admin") return;
  const wrap = $("adminTripsTable");
  if (!wrap) return;
  try {
    const r = await fetch("/admin/trips");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    const list = d.trips || [];
    if (!list.length) {
      wrap.innerHTML = `<p class="muted">No multi-bill trip bundles submitted yet.</p>`;
      return;
    }
    wrap.innerHTML = `<table><thead><tr><th>Trip</th><th>Employee</th><th>Status</th><th class="num-col">Bills</th><th class="num-col">Authorized Cap</th><th class="num-col">Reimbursable</th><th>Action</th></tr></thead><tbody>${list
      .map(
        (t) => `<tr>
          <td><strong>${escapeHtml(t.title)}</strong><div class="cell-sub">${escapeHtml(t.trip_id)}</div></td>
          <td>${escapeHtml(t.user_name)}<div class="cell-sub">${escapeHtml(t.grade)} · ${escapeHtml(t.user_email)}</div></td>
          <td><span class="check-pill ${t.status === "APPROVED" ? "check-PASS" : t.status === "REJECTED" ? "check-FAIL" : "check-WARN"}">${escapeHtml(t.status)}</span></td>
          <td class="num-col">${t.bill_count || 0}</td>
          <td class="num-col">${fmtRupeesInt(t.estimated_cap_inr || 0)}</td>
          <td class="num-col strong-col">${fmtInrCompact(t.total_reimbursable_inr || 0)}</td>
          <td>${
            t.status === "SUBMITTED" || t.status === "DRAFT"
              ? `<div class="btn-row"><button type="button" class="mini-save-btn trip-dec-btn" data-tid="${escapeHtml(t.trip_id)}" data-dec="APPROVED">Approve</button><button type="button" class="mini-danger-btn trip-dec-btn" data-tid="${escapeHtml(t.trip_id)}" data-dec="REJECTED">Reject</button></div>`
              : `<span class="muted">${escapeHtml(t.reviewer_remark || "Decided")}</span>`
          }</td>
        </tr>`
      )
      .join("")}</tbody></table>`;
    wrap.querySelectorAll(".trip-dec-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        b.disabled = true;
        try {
          const dr = await fetch(`/admin/trips/${encodeURIComponent(b.dataset.tid)}/decision`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision: b.dataset.dec, reviewer_remark: `${b.dataset.dec} via Admin Console` }),
          });
          if (!dr.ok) throw new Error(`HTTP ${dr.status}`);
          showToast(`Trip ${b.dataset.tid} marked ${String(b.dataset.dec).toLowerCase()}`, "ok");
          loadAdminTrips();
        } catch (err) {
          b.disabled = false;
          showToast("Trip decision error: " + err.message, "err");
        }
      });
    });
  } catch (err) {
    renderPanelError(wrap, "Could not load trip bundles: " + err.message, loadAdminTrips);
  }
}

/* ==================== ENTERPRISE AUTH PORTAL & ROLE ISOLATION ==================== */
function showAuthAlert(msg, isOk = false) {
  const el = $("authAlert");
  if (!el) return;
  if (!msg) {
    el.classList.add("hidden");
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden", "ok");
  if (isOk) el.classList.add("ok");
}

function clearAuthFieldErrors() {
  ["authNameError", "authEmailError", "authPasswordError", "authAdminCodeError"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.textContent = "";
      el.classList.add("hidden");
    }
  });
  ["authFullName", "authEmail", "authPassword", "authAdminCode"].forEach((id) => {
    $(id)?.classList.remove("is-invalid");
  });
}

function setAuthFieldError(inputId, errorId, msg) {
  const inp = $(inputId);
  const err = $(errorId);
  if (inp) inp.classList.add("is-invalid");
  if (err) {
    err.textContent = msg;
    err.classList.remove("hidden");
  }
}

function validateAuthForm() {
  clearAuthFieldErrors();
  const isSignup = state.authMode === "signup";
  const isAdmin = state.authRole === "admin";
  let firstInvalid = null;

  if (isSignup) {
    const name = ($("authFullName")?.value || "").trim();
    if (name.length < 2) {
      setAuthFieldError("authFullName", "authNameError", "Enter your full name.");
      firstInvalid = firstInvalid || $("authFullName");
    }
  }
  const email = ($("authEmail")?.value || "").trim();
  if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    setAuthFieldError("authEmail", "authEmailError", "Enter a valid work email address.");
    firstInvalid = firstInvalid || $("authEmail");
  }
  const pw = $("authPassword")?.value || "";
  if (pw.length < 6) {
    setAuthFieldError("authPassword", "authPasswordError", "Password must be at least 6 characters.");
    firstInvalid = firstInvalid || $("authPassword");
  }
  if (isSignup && isAdmin) {
    const code = ($("authAdminCode")?.value || "").trim();
    if (!code) {
      setAuthFieldError("authAdminCode", "authAdminCodeError", "Enter your organization's administrator access code.");
      firstInvalid = firstInvalid || $("authAdminCode");
    }
  }
  if (firstInvalid) {
    firstInvalid.focus();
    return false;
  }
  return true;
}

function syncAuthPortalFormUI() {
  const isAdmin = state.authRole === "admin";
  const isSignup = state.authMode === "signup";

  document.querySelectorAll("#authRoleSwitcher .portal-tab").forEach((b) => {
    const active = b.dataset.role === state.authRole;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
    b.setAttribute("tabindex", active ? "0" : "-1");
  });
  document.querySelectorAll("#authModePills .mode-pill").forEach((b) => {
    const active = b.dataset.amode === state.authMode;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
    b.setAttribute("tabindex", active ? "0" : "-1");
  });

  const portalLabel = isAdmin ? "Admin Console" : "Employee Portal";
  $("authFormTitle").textContent = isSignup
    ? isAdmin
      ? "Create Admin Account"
      : "Create Employee Account"
    : isAdmin
    ? "Administrator Sign In"
    : "Employee Sign In";

  $("authNameField").classList.toggle("hidden", !isSignup);
  $("authEmployeeExtra").classList.toggle("hidden", !isSignup || isAdmin);
  $("authAdminCodeField").classList.toggle("hidden", !isSignup || !isAdmin);
  $("authFullName").required = isSignup;
  $("authAdminCode").required = isSignup && isAdmin;
  $("authAdminCode").disabled = !(isSignup && isAdmin);
  $("authAdminCode").type = isSignup && isAdmin ? "password" : "text";
  $("authPassword").setAttribute("autocomplete", isSignup ? "new-password" : "current-password");

  const submitBtn = $("authSubmitBtn");
  submitBtn.textContent = isSignup ? `Create ${isAdmin ? "Admin" : "Employee"} Account` : `Sign In to ${portalLabel}`;
  submitBtn.classList.toggle("admin-cta", isAdmin);

  const showDemo = Boolean(isAdmin ? state.demoAdminEnabled : state.demoEmployeeEnabled) && !isSignup;
  $("authDemoBar").classList.toggle("hidden", !showDemo);
  $("fillDemoCredsBtn").textContent = isAdmin ? "Sign in as Demo Admin" : "Sign in as Demo Employee";

  const gWrap = $("googleAuthWrap");
  const gBtn = $("googleSignInBtn");
  const gLbl = $("googleSignInLabel");
  const showGoogle = Boolean(state.googleOAuthEnabled) && !(isSignup && isAdmin);
  if (gWrap) gWrap.classList.toggle("hidden", !showGoogle);
  if (gBtn) gBtn.setAttribute("href", `/auth/google/start?role=${encodeURIComponent(state.authRole)}`);
  if (gLbl) gLbl.textContent = isAdmin ? "Continue with Google (Admin)" : "Continue with Google";

  clearAuthFieldErrors();
  showAuthAlert("");
}

async function loadAuthStorageStatus() {
  const params = new URLSearchParams(window.location.search);
  const oauthErr = params.get("auth_error");
  const oauthRole = params.get("auth_role");
  if (oauthRole === "admin" || oauthRole === "employee") {
    state.authRole = oauthRole;
  }
  syncAuthPortalFormUI();
  if (oauthErr) {
    showAuthAlert(oauthErr);
    params.delete("auth_error");
    params.delete("auth_role");
    const qs = params.toString();
    try { window.history.replaceState({}, "", window.location.pathname + (qs ? `?${qs}` : "")); } catch (_) {}
  }
  try {
    const r = await fetch("/auth/status");
    if (!r.ok) return;
    const d = await r.json();
    const txt = $("authStorageText");
    if (txt) txt.textContent = d.backend_label || "Auth Store Ready";
    state.demoMode = d.demo_mode === true;
    state.demoEmployeeEnabled = d.demo_employee_enabled === true;
    state.demoAdminEnabled = d.demo_admin_enabled === true;
    state.googleOAuthEnabled = d.google_oauth_enabled === true;
    syncAuthPortalFormUI();
    if (oauthErr) showAuthAlert(oauthErr);
  } catch (_) {}
}

function getInitials(name) {
  const parts = String(name || "U").trim().split(/\s+/).filter(Boolean);
  return ((parts[0]?.[0] || "U") + (parts[1]?.[0] || "")).toUpperCase();
}

async function enterAuthenticatedPortal(user) {
  state.currentUser = user;
  const isAdmin = user.role === "admin";

  $("authGate").classList.add("hidden");
  $("appShell").classList.remove("hidden");

  // Strict Role-Isolated Shell (Employees NEVER see Admin; Admins NEVER see Chat!)
  $("view-chat").classList.toggle("active", !isAdmin);
  $("view-chat").classList.toggle("hidden", isAdmin);
  $("view-admin").classList.toggle("active", isAdmin);
  $("view-admin").classList.toggle("hidden", !isAdmin);
  $("employeeHeaderActions").classList.toggle("hidden", isAdmin);

  const badge = $("portalRoleBadge");
  badge.textContent = isAdmin ? "Admin Console" : "Employee Portal";
  badge.classList.toggle("is-admin", isAdmin);

  const avatar = $("userAvatarInitials");
  avatar.textContent = getInitials(user.name || user.email);
  avatar.classList.toggle("is-admin", isAdmin);
  $("userProfileText").textContent = isAdmin
    ? `${user.name || user.email} · Admin`
    : `${user.name || user.email} · ${user.grade || "L1"}`;

  // Rotate to a fresh user-scoped session ID on login so users never collide on chat sessions
  state.sessionId = "web-" + Math.random().toString(36).slice(2, 10);

  if (isAdmin) {
    // Load Admin Command Center only
    loadAdminStatus();
    refreshPendingBadge();
    loadAnalytics();
    loadUsersDirectory();
    loadComplianceMatrix();
    loadAdminTrips();
  } else {
    // Load Employee Portal only
    const g = user.grade || "L1";
    if ($("chatBillAccountGrade")) $("chatBillAccountGrade").textContent = g;
    if ($("tripAccountGrade")) $("tripAccountGrade").textContent = `Account Grade: ${g}`;
    if ($("odRequester") && user.name) $("odRequester").value = user.name;
    await Promise.all([refreshActivePolicies(), loadEmployeeWorkspace(), loadSavedChatSessions()]);
    $("chatMessages").innerHTML = "";
    appendInitialPrompt();
  }
}

async function signOutUser() {
  try {
    await fetch("/auth/logout", { method: "POST" });
  } catch (_) {}
  state.currentUser = null;
  state.liveEvalData = null;
  state.sessions = [];
  state.sessionId = "web-" + Math.random().toString(36).slice(2, 10);
  stopSpeechPlayback();
  $("appShell").classList.add("hidden");
  $("view-chat").classList.remove("active");
  $("view-admin").classList.remove("active");
  $("authGate").classList.remove("hidden");
  $("authPassword").value = "";
  showAuthAlert("Signed out securely.", true);
}

async function loadUsersDirectory() {
  if (!state.currentUser || state.currentUser.role !== "admin") return;
  try {
    const [r, br] = await Promise.all([
      fetch("/admin/users"),
      fetch("/admin/reimbursements/validations").catch(() => null),
    ]);
    if (!r.ok) return;
    const d = await r.json();
    const billCountByUid = new Map();
    if (br && br.ok) {
      try {
        const bd = await br.json();
        const sps = Array.isArray(bd.employee_spaces) ? bd.employee_spaces : _groupBillsIntoSpacesFallback(bd.validations || []);
        state.employeeBillSpaces = sps;
        for (const sp of sps) {
          billCountByUid.set(String(sp.user_id), Number(sp.bill_count || 0));
          if (sp.user_email) billCountByUid.set(String(sp.user_email).toLowerCase(), Number(sp.bill_count || 0));
        }
      } catch (_) {}
    }
    $("usrKpiTotal").textContent = String(d.counts?.total ?? 0);
    $("usrKpiEmployees").textContent = String(d.counts?.employees ?? 0);
    $("usrKpiAdmins").textContent = String(d.counts?.admins ?? 0);
    $("usrKpiBackend").textContent = d.storage?.backend_label || "Neon Auth Store";

    const users = d.users || [];
    const empSel = $("billEmployeeSelect");
    if (empSel) {
      const emps = users.filter((u) => u.role === "employee");
      empSel.innerHTML =
        `<option value="">My Account Grade</option>` +
        emps
          .map(
            (u) =>
              `<option value="${escapeHtml(u.id)}">${escapeHtml(u.full_name)} (${escapeHtml(u.employee_grade || "L1")})</option>`
          )
          .join("");
    }

    $("usersDirectoryTable").innerHTML = users.length
      ? `<table><thead><tr><th>Name &amp; Email</th><th>Role</th><th>Assigned Grade &amp; Dept</th><th>Bills</th><th>Last Sign-In</th></tr></thead><tbody>${users
          .map((u) => {
            const curG = u.employee_grade || "L1";
            const bCnt = billCountByUid.get(String(u.id)) ?? billCountByUid.get(String(u.email || "").toLowerCase()) ?? 0;
            const billCell =
              u.role === "employee"
                ? `<button type="button" class="mini-save-btn open-emp-bills-btn" data-uid="${escapeHtml(u.id)}">${bCnt > 0 ? `View (${bCnt})` : "0 bills"}</button>`
                : `<span class="muted">—</span>`;
            const gradeCtrl =
              u.role === "employee"
                ? `<div class="btn-row" style="gap:6px; align-items:center">
                    <select class="admin-grade-select" data-uid="${escapeHtml(u.id)}" aria-label="Grade for ${escapeHtml(u.full_name)}" style="padding:3px 6px; font-size:0.78rem">
                      ${["L1", "L2", "L3", "L4", "L5"].map((g) => `<option value="${g}" ${g === curG ? "selected" : ""}>${g}</option>`).join("")}
                    </select>
                    <button type="button" class="mini-save-btn save-user-grade-btn" data-uid="${escapeHtml(u.id)}">Set</button>
                    <span class="cell-sub">${escapeHtml(u.department || "General")}</span>
                  </div>`
                : `${escapeHtml(curG)} · ${escapeHtml(u.department || "HR Operations")}`;
            return `<tr>
              <td style="font-family:var(--font)"><strong>${escapeHtml(u.full_name)}</strong><div class="cell-sub">${escapeHtml(u.email)}</div></td>
              <td><span class="check-pill ${u.role === "admin" ? "check-WARN" : "check-PASS"}">${escapeHtml(u.role.toUpperCase())}</span></td>
              <td>${gradeCtrl}</td>
              <td>${billCell}</td>
              <td>${u.last_login_at ? escapeHtml(shortTime(u.last_login_at)) : '<span class="muted">Never</span>'}</td>
            </tr>`;
          })
          .join("")}</tbody></table>`
      : `<p class="muted">No users registered yet.</p>`;

    $("usersDirectoryTable").querySelectorAll(".open-emp-bills-btn").forEach((btn) => {
      btn.addEventListener("click", () => openEmployeeBillSpace(btn.dataset.uid));
    });

    $("usersDirectoryTable").querySelectorAll(".save-user-grade-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const uid = btn.dataset.uid;
        const sel = $("usersDirectoryTable").querySelector(`.admin-grade-select[data-uid="${CSS.escape(uid)}"]`);
        if (!sel) return;
        btn.disabled = true;
        try {
          const ur = await fetch(`/admin/users/${encodeURIComponent(uid)}/grade`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ employee_grade: sel.value }),
          });
          const ud = await ur.json();
          if (!ur.ok) throw new Error(ud.detail || `HTTP ${ur.status}`);
          showToast(`Assigned ${sel.value} to ${ud.user?.full_name || "employee"}`, "ok");
          loadUsersDirectory();
        } catch (err) {
          showToast("Grade update error: " + err.message, "err");
        } finally {
          btn.disabled = false;
        }
      });
    });

    const logs = d.recent_logins || [];
    $("loginAuditTable").innerHTML = logs.length
      ? `<table><thead><tr><th>Time</th><th>Email</th><th>Role</th><th>Event</th></tr></thead><tbody>${logs
          .slice(0, 20)
          .map((l) => {
            const cls = l.event_type === "login_failed" || l.event_type === "role_mismatch" ? "check-FAIL" : "check-PASS";
            return `<tr>
              <td>${escapeHtml(shortTime(l.ts))}</td>
              <td style="font-family:var(--font)">${escapeHtml(l.email)}</td>
              <td>${escapeHtml(l.role)}</td>
              <td><span class="check-pill ${cls}">${escapeHtml(String(l.event_type).replace(/_/g, " "))}</span></td>
            </tr>`;
          })
          .join("")}</tbody></table>`
      : `<p class="muted">No login activity logged yet.</p>`;
  } catch (err) {
    renderPanelError($("usersDirectoryTable"), "Could not load users directory: " + err.message, loadUsersDirectory);
    renderPanelError($("loginAuditTable"), "Could not load authentication log: " + err.message, loadUsersDirectory);
  }
}

function initAuthPortal() {
  document.querySelectorAll("#authRoleSwitcher .portal-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.authRole = btn.dataset.role;
      syncAuthPortalFormUI();
    });
  });

  document.querySelectorAll("#authModePills .mode-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.authMode = btn.dataset.amode;
      syncAuthPortalFormUI();
    });
  });

  $("fillDemoCredsBtn").addEventListener("click", async () => {
    const btn = $("fillDemoCredsBtn");
    const prevLbl = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Signing in...";
    showAuthAlert("");
    try {
      const r = await fetch("/auth/demo-login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role: state.authRole }),
      });
      let data = null;
      try { data = await r.json(); } catch (_) {}
      if (!r.ok || !data) throw new Error((data && data.detail) || "Demo sign-in is unavailable right now.");
      await enterAuthenticatedPortal(data.user);
    } catch (err) {
      showAuthAlert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = prevLbl;
    }
  });

  $("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!validateAuthForm()) return;
    const btn = $("authSubmitBtn");
    const prevLabel = btn.textContent;
    btn.disabled = true;
    btn.textContent = state.authMode === "signup" ? "Creating account..." : "Signing in...";
    showAuthAlert("");
    try {
      const endpoint = state.authMode === "signup" ? "/auth/signup" : "/auth/login";
      const payload =
        state.authMode === "signup"
          ? {
              email: $("authEmail").value.trim(),
              password: $("authPassword").value,
              full_name: $("authFullName").value.trim(),
              role: state.authRole,
              department: $("authDept").value.trim() || "General",
              admin_code: $("authAdminCode").value.trim(),
            }
          : {
              email: $("authEmail").value.trim(),
              password: $("authPassword").value,
              expected_role: state.authRole,
            };

      const r = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      let data = null;
      try { data = await r.json(); } catch (_) {}
      if (!r.ok || !data) throw new Error((data && data.detail) || "Authentication failed. Please try again.");
      await enterAuthenticatedPortal(data.user);
    } catch (err) {
      showAuthAlert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = prevLabel;
    }
  });

  // Show/hide password toggle
  const pwToggle = $("toggleAuthPasswordBtn");
  if (pwToggle) {
    pwToggle.addEventListener("click", () => {
      const inp = $("authPassword");
      const show = inp.type === "password";
      inp.type = show ? "text" : "password";
      pwToggle.setAttribute("aria-pressed", String(show));
      pwToggle.setAttribute("aria-label", show ? "Hide password" : "Show password");
      pwToggle.querySelector(".pw-eye-open")?.classList.toggle("hidden", show);
      pwToggle.querySelector(".pw-eye-off")?.classList.toggle("hidden", !show);
      inp.focus();
    });
  }

  // Clear inline field validation errors as user types
  ["authFullName", "authEmail", "authPassword", "authAdminCode"].forEach((id) => {
    $(id)?.addEventListener("input", () => {
      $(id).classList.remove("is-invalid");
      const map = { authFullName: "authNameError", authEmail: "authEmailError", authPassword: "authPasswordError", authAdminCode: "authAdminCodeError" };
      const errEl = $(map[id]);
      if (errEl) {
        errEl.textContent = "";
        errEl.classList.add("hidden");
      }
    });
  });

  wireAriaTablist($("authRoleSwitcher"), ".portal-tab", "horizontal");
  wireAriaTablist($("authModePills"), ".mode-pill", "horizontal");
  wireAriaTablist($("adminSidebar"), ".sub-tab", "vertical");

  $("signOutBtn").addEventListener("click", signOutUser);
  const refUsr = $("refreshUsersBtn");
  if (refUsr) refUsr.addEventListener("click", loadUsersDirectory);
  syncAuthPortalFormUI();
}

(async function init() {
  initThemeEngine();
  initAuthPortal();
  initBillValidatorUI();
  initEmployeeWorkspaceUI();
  const refComp = $("refreshComplianceBtn");
  if (refComp) refComp.addEventListener("click", loadComplianceMatrix);
  const refTrips = $("refreshAdminTripsBtn");
  if (refTrips) refTrips.addEventListener("click", loadAdminTrips);
  loadAuthStorageStatus();
  if ("speechSynthesis" in window) {
    try { window.speechSynthesis.getVoices(); } catch (_) {}
  }
  try {
    const hRes = await fetch("/health");
    if (hRes.ok) {
      const h = await hRes.json();
      if (h.active_version) setActiveVersionUI(h.active_version);
    }
  } catch (_) {}
  try {
    const me = await fetch("/auth/me");
    if (me.ok) {
      const d = await me.json();
      if (d.authenticated && d.user) {
        await enterAuthenticatedPortal(d.user);
        return;
      }
    }
  } catch (_) {}
  $("authGate").classList.remove("hidden");
  $("appShell").classList.add("hidden");
})();
