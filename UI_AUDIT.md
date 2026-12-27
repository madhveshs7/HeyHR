# HeyHR UI/UX & Front-End Audit (`UI_AUDIT.md`)

**Branch:** `ui/finals-polish`
**Phase 0 Baseline Date:** 2026-12-22
**Files Audited (Read-Only Baseline):**
- `src/hrassist/web/index.html` (984 lines)
- `src/hrassist/web/styles.css` (1,467 lines)
- `src/hrassist/web/app.js` (3,509 lines)
- Brand references scanned across entire repository (excluding `.git`, `.venv`, `uv.lock`, `reports/.judge_cache.json`)

**Live Browser Audit Target:** `http://127.0.0.1:8765` (`hrassist.cloud_app:app`)
**Baseline Viewports & Themes Captured:** `360px`, `768px`, `1024px`, `1440px`, `1920px` in **Dark** and **Light** themes (**37 screenshots** archived under `.gemini/antigravity/brain/fd07bdd7-ef89-432f-afb7-bb0e31b0ebf1/.system_generated/steps/<step>/media_0.png`; zero live LLM evals invoked).

---

## 1. Baseline Screenshot Inventory (Before Polish)

| View / State | Widths Captured | Themes | Notes |
|---|---|---|---|
| **Auth Screen (Employee Sign In)** | 360, 768, 1024, 1440, 1920 px | Dark + Light (360, 1440) | `scrollWidth === innerWidth` verified at all 5 widths; header squeeze at 360px |
| **Auth Screen (Admin Sign Up)** | 1440 px | Dark | Chrome DOM warning for 2 password fields in 1 form; no focus ring |
| **Employee Portal (Chat + Workspace Rail)** | 360, 768, 1024, 1440, 1920 px | Dark + Light (360, 1440) | Tested with deterministic Tier 0 query (`L3 Mumbai 2 nights` → `₹11,000`, `Clause 3.1`) |
| **Employee Mobile Drawer + Trip Estimator** | 360 px | Dark | Drawer toggle blocked by colliding header buttons; drawer lacks close `×` button |
| **Clause Citation Modal (`#clauseModal`)** | 360, 1440 px | Dark | Overflows right edge at 360px (`"Clos"` clipped); focus remains behind modal |
| **Raise Approval Modal (`#approvalModal`)** | 360, 1440 px | Dark | Overflows right edge at 360px; form inputs extend off-screen |
| **Admin — Unified Handbook** | 360, 768, 1024, 1440, 1920 px | Dark + Light (1440) | 4-col table forces page-level horizontal overflow at 360px |
| **Admin — Inline Policy Editor** | 360, 1440 px | Dark + Light (1440) | Full-width 550px inputs at 1440px (`.inline-num-input` missing CSS); severe 360px overflow |
| **Admin — Policy Compliance** | 1440 px | Dark | Notice IDs wrap mid-token; unpaginated repeating lists |
| **Admin — Claim Audit & Payout** | 360, 1440 px | Dark + Light (1440) | 4 right-hand Trip Bundle columns hard-clipped at 360px; orphan Category dropdown at 1440px |
| **Admin — Approvals & Escalations** | 360, 1440 px | Dark + Light (1440) | Filter pills shoot past 360px card/viewport; duplicate `GET /admin/approvals` on tab click |
| **Admin — Cost & Analytics** | 360, 1440 px | Dark + Light (1440) | `"Run 10-Probe Audit"` wraps 3–4 lines; dark text on light-mode gold CTA fails WCAG AA |
| **Admin — Live Chat Costs & Users/Auth** | 1440 px | Dark | Exposes raw env var hint `"Add NEON_DATABASE_URL..."`; `TIME` column wraps onto 2 lines |

---

## 2. Reproduction Matrix for All 10 Suspected Known Issues

| # | Known Issue | Reproduced? | Exact Evidence & Scope |
|---|---|---|---|
| **1** | **Theme flash (FOUC)** | **YES — Confirmed live** | `index.html:2` hardcodes `<html lang="en" data-theme="dark">` with **0** `<script>` tags in `<head>`. `localStorage.heyhr_theme` is only read when `app.js` executes at the bottom of `<body>` (`L982`), causing a dark-to-light paint flash on reload for light-theme users. Also does not check `prefers-color-scheme` when no choice is stored. |
| **2** | **Missing favicon / apple-touch / manifest / theme-color / OG tags** | **YES — Confirmed live** | Zero `<link rel="icon">`, `apple-touch-icon`, `manifest`, `<meta name="theme-color">`, or Open Graph tags in `index.html`. Browser requests `GET /favicon.ico` which returns `204 No Content`. |
| **3** | **`#navPendingDot` referenced in `app.js` but missing from `index.html`** | **YES — Confirmed (no crash)** | `app.js:189` reads `const navDot = $("navPendingDot"); if (navDot) ...`. Guarded against null dereference, so zero runtime `TypeError`, but no pending indicator renders on the Admin sidebar header/nav. |
| **4** | **Accessibility gaps** | **YES — Confirmed** | `0` `:focus-visible` rules in `styles.css`; `0` `prefers-reduced-motion` rules; **14 `<button>` elements without `type`** (`index.html` lines 178, 179, 180, 191, 361, 365, 369, 377, 381, 390, 394, 398, 534, 644); `0` `aria-live` regions on `#chatMessages`; no skip-to-content link; modals do not trap focus or move/restore focus on open/close (focus stayed on `Policy Clause 3.1` trigger behind `#clauseModal`); tabs lack `aria-selected`, `aria-controls`, and arrow-key navigation; Pre-Trip Estimator inputs lack `<label>` associations. |
| **5** | **Render-blocking Google Fonts (4 families)** | **YES — Confirmed** | `index.html:8-10` loads 4 Google Fonts families (`Instrument Serif`, `Inter`, `JetBrains Mono`, `Plus Jakarta Sans`) via external CDN `<link>`. Offline/restricted Wi-Fi breaks typography. |
| **6** | **Hand-edited cache-busting `?v=r5lux`** | **YES — Confirmed** | `index.html:11` (`/static/styles.css?v=r5lux`) and `index.html:982` (`/static/app.js?v=r5lux`) require manual bumps. Automate via content hash / mtime injected at serve time in `serve_index()`. |
| **7** | **`app.js` ~85 `.innerHTML` assignments** | **YES — Audited (85 exact sites)** | Most dynamic strings pass through `escapeHtml()` or `formatMarkdown()` (which calls `escapeHtml()` first). **Specific gaps found:** `L3122` interpolates `(d.clauses || []).join(", ")` unescaped; `L1201`/`L1430`/`L2079`/`L2215`/`L2255` interpolate raw backend numeric/rule fields without explicit coercion; `L2569`/`2589`/`2591`/`2797`/`2826`/`2834` embed hardcoded dark-only inline hex colors (`#fca5a5`, `#fde68a`, `#fbbf24`, `#34d399`, `#f87171`). |
| **8** | **Only 3 breakpoints (`1120/960/640`) causing overflow/clipping** | **YES — Severely reproduced** | Catastrophic collisions & horizontal page overflow reproduced at **360px** (Employee navbar, both modals, 4 Admin tabs) and **768px / 1024px** (Employee topbar wrap & badge collisions, Policy Update banner clipped behind sticky header). |
| **9** | **Dynamic IDs referenced in JS (`$()`)** | **CONFIRMED — Expected behavior** | `index.html` has `230` static IDs; `app.js` references `265` IDs and dynamically renders `65` IDs (inline rule inputs `h-L3-metro`, approval remarks `rem-...`, bill buttons, etc.). Only `navPendingDot` is genuinely missing. Dynamic forms verified working. |
| **10** | **Console cleanliness & failed-fetch handling** | **YES — Console NOT clean** | **3× `401 Unauthorized` console errors** on Auth screen and **3× `403 Forbidden` console errors** on Employee Portal because hidden Admin `<img id="imgPareto/imgVolume/imgBreakeven" src="/admin/reports/*.png">` eagerly request Admin-only URLs at parse time! Also Chrome verbose DOM warning for 2 password fields in `<form id="authForm">`; duplicate `GET /admin/approvals` calls per tab click; multiple silent `catch (_) {}` blocks with no retry UI; 15 native `alert()`/`confirm()` dialogs. |

---

## 3. Additional Visual, Usability & Brand Bugs Reproduced in Phase 0

### P0 — Critical Functional & Responsive Breakages
1. **Eager Admin Chart Image Requests (`401`/`403` Console Errors):** `index.html:727-729` hardcodes `src="/admin/reports/pareto.png"` (and `cost_vs_volume.png`, `breakeven.png`) on hidden `<img>` tags, causing 3 network failures on every unauthenticated and Employee visit, and failing to reload after Admin login without refresh. Fix: use `data-src` and populate `src` only after Admin login / eval render.
2. **Employee Topbar Collision at 360px / 768px / 1024px:** At `360px`, right-hand actions (`Raise Approval`, `Cost Race: Off`, `New Chat`, Theme, Avatar, `Sign Out`) overlap `#empDrawerToggle` and `"HeyHR"`, making the mobile workspace drawer **unclickable**. At `768px`, `"EMPLOYEE PORTAL"` collides into `"Raise Approval"` and wraps pills onto 3 lines. At `1024px`, nav items wrap onto 2 lines (~80px tall header). Also the mobile drawer lacks an internal close (`×`) button and backdrop.
3. **Policy Update Banner Sliced Behind Sticky Header:** Across `1920`, `1440`, `1024`, `768`, and `360px`, `.policy-notice-banner` gets vertically clipped by the sticky `.topbar` / container height math (`height: calc(100vh - 58px)` conflict).
4. **Modals Clip Off-Screen at 360px:** `#clauseModal` and `#approvalModal` exceed 360px viewport width, slicing the `"Close"` button (`"Clos"`) and truncating clause text and form inputs. Modals should become full-width bottom sheets at `<= 640px`.
5. **Admin Console Page-Level Horizontal Overflow at 360px:**
   - *Unified Handbook:* 4-column `Active Policies` table lacks `.table-scroll` wrapper and stretches page past 360px.
   - *Inline Policy Editor:* `.section-head` keeps mode pills (`Visual Rules | Inline Clause Text | Raw JSON`) inline beside the heading, crushing prose into a 23-line 1-word column and pushing `"Raw JSON"` outside the viewport; tables hard-clip `Hot-Patch` and `Rollback`.
   - *Approvals & Escalations:* Filter pills (`All | Pending | Approved | Rejected`) sit inline beside heading, pushing `"Rejected"` off-screen.
   - *Claim Audit & Payout:* Trip Bundle table clips its 4 rightmost columns; section header buttons crush subtitle into 10 lines.

### P1 — Missing CSS Rules, Contrast Failures & Brand / Security Hygiene
6. **~25 CSS Classes Rendered by `app.js` Have Zero CSS Rules in `styles.css`:**
   - `.inline-num-input` → causes `Casual Leave` and `Sick Leave` numeric inputs in Inline Policy Editor to stretch ~550px full-width!
   - `.status-pill`, `.status-APPROVED`, `.status-PENDING`, `.status-REJECTED` → unstyled ticket status badges.
   - `.domain-pill` → renders as plain unstyled text next to styled citation/cost pills in chat replies.
   - `.diff-pill`, `.diff-new`, `.diff-mod`, `.diff-same`, `.diff-rem` → unstyled handbook diff badges.
   - `.tt-head`, `.tt-meta`, `.tt-row`, `.tt-total`, `.tt-divider`, `.tt-foot` → unstyled KPI cost breakdown tooltip.
   - `.meta-label`, `.meta-val` → `styles.css` defines `.meta-item .k/.v` while `app.js` renders `.meta-label/.meta-val`.
   - `.cat-local`, `.cat-infra`, `.cat-zero` → unstyled cost-breakdown stage badges.
   - `.md-table-wrap`, `.md-table`, `.md-h`, `.md-hr`, `.md-list`, `.md-p`, `.vc-meta` → unstyled markdown tables/elements in assistant responses.
7. **Hardcoded Dark-Only Hex Colors in `app.js`:** `#fde68a` (1.25:1 on white), `#fca5a5` (1.9:1 on white), `#fbbf24`, `#34d399`, `#f87171` break legibility in Light theme. Replace with semantic CSS variables.
8. **Auth Screen Visual & UX Polish Defects:**
   - `360px`: `.auth-mode-row` crushes subtitle into 8 narrow lines next to `Sign In | Sign Up`.
   - `1024/1440/1920px`: `#authThemeToggleBtn` floats left-aligned when `.mobile-auth-brand` is hidden (`justify-content: space-between` with hidden first child).
   - Light theme: `.auth-metric` top border looks harsh; beige inputs lack clear border contrast; `"Local Auth Store (Add NEON_DATABASE_URL for Cloud Neon)"` leaks internal dev instructions to end users.
   - Missing password visibility toggle, inline validation feedback, and discreet backend-gated demo helper (`demo_mode` / `?demo=1`).
   - Hero footnote claims `"ISO-Ready Audit Trail"` — violates Constraint #3 (remove any unverified compliance/certification phrasing).
9. **Legacy Third-Party Brand String Spread Across 20 Files:** Must be completely removed in Phase 1 (`pyproject.toml`, `README.md`, `STUDY_GUIDE.md`, `SUCCESS.md`, `index.html`, `app.js`, `api.py`, `assistant.py`, `retrieval.py`, `ui.py`, `qa_sim.py`, `report_gen.py`, `issues_pdf.py`, `scripts/run_benchmark_v2.py`, `reports/*.md`, `reports/quality_issues.json`, `tests/test_webapp.py`, `tests/test_round3_features.py`).
10. **Inconsistent Icon Stroke Widths:** `index.html` mixes `stroke-width` values `1.7`, `1.8`, `2.4`, `3.2`. Unify UI icons to `1.75` on a `24x24` grid.
11. **Exclamation Marks & Native Dialogs:** `app.js` has 3 user-facing exclamation marks (`Hi ${firstName}!`, `Approval request submitted!`, `Rolled back ... successfully!`) and 15 native `alert()`/`confirm()` calls to replace with calm copy, toast notifications, and custom confirm dialogs.

### P2 — Component Polish & Micro-Alignment
12. Wrapping CTA buttons (`"Run 10-Probe Audit"` 3–4 lines, `"Restore v1.0"`, `"Export CSV"`, `"Clear All"` 2 lines) — add `white-space: nowrap` and better flex wrapping in `.section-head`.
13. Orphan `"Category"` dropdown on row 2 in Claim Audit; unstyled native white checkbox in BYO-Eval; orphan 5th KPI card at 2-col mobile in Cost & Analytics; `"AVG COST / QUERY (ALL-IN)"` breaks mid-word; `"Notice Period & F&F"` orphan quick-chip on row 2; depleted Sick Leave (`1/10d`) bar stays green instead of amber/crimson; Admin `Automated Workflows (n8n NW1–NW3)` exposes internal workflow IDs; `GET /admin/approvals` fires twice on tab open.

---

## 4. Baseline WCAG AA Contrast Verification (`styles.css` Before Phase 2)

Target: **≥ 4.5:1** for normal body text, **≥ 3.0:1** for large text & UI components.

| Color Pair (Theme & Role) | Foreground | Background | Baseline Ratio | Status |
|---|---|---|---|---|
| Dark — Primary text on canvas | `#eceef2` | `#090a0d` | `17.04:1` | PASS |
| Dark — Primary text on surface | `#eceef2` | `#12151c` | `15.72:1` | PASS |
| Dark — Secondary text on surface | `#b4bccb` | `#12151c` | `9.56:1` | PASS |
| Dark — Muted text on surface | `#848d9f` | `#12151c` | `5.47:1` | PASS |
| Dark — Muted text on raised | `#848d9f` | `#181c26` | `5.10:1` | PASS |
| Dark — Champagne on surface | `#c9a96e` | `#12151c` | `8.16:1` | PASS |
| Dark — Emerald on surface | `#34b388` | `#12151c` | `6.91:1` | PASS |
| Dark — Amber on surface | `#d99b38` | `#12151c` | `7.56:1` | PASS |
| Dark — Crimson on surface | `#df5b6c` | `#12151c` | `5.09:1` | PASS |
| Dark — Admin CTA ink on champagne | `#0b0c10` | `#c9a96e` | `8.73:1` | PASS |
| Light — Primary text on canvas | `#14161b` | `#f5f3ee` | `16.32:1` | PASS |
| Light — Primary text on surface | `#14161b` | `#ffffff` | `18.10:1` | PASS |
| Light — Secondary text on surface | `#3f4552` | `#ffffff` | `9.61:1` | PASS |
| Light — Muted text on surface | `#656c7a` | `#ffffff` | `5.28:1` | PASS |
| **Light — Muted text on rail** | `#656c7a` | `#ece9e1` | **`4.35:1`** | **FAIL (< 4.5:1)** |
| **Light — Champagne on surface** | `#947236` | `#ffffff` | **`4.45:1`** | **FAIL (< 4.5:1)** |
| **Light — Champagne on rail** | `#947236` | `#ece9e1` | **`3.67:1`** | **FAIL (< 4.5:1)** |
| Light — Emerald on surface | `#1c7c5c` | `#ffffff` | `5.14:1` | PASS |
| **Light — Amber on surface** | `#b46e18` | `#ffffff` | **`4.05:1`** | **FAIL (< 4.5:1)** |
| Light — Crimson on surface | `#b83244` | `#ffffff` | `5.87:1` | PASS |
| **Light — Admin CTA dark ink on bronze** | `#0b0c10` | `#947236` | **`4.39:1`** | **FAIL (< 4.5:1)** |

*(5 Light-theme token pairs fail WCAG AA in baseline and will be remediated and re-verified in Phase 2.)*

---

## 5. Phase 0 Verification Baseline
- `node --check src/hrassist/web/app.js`: **PASS** (exit 0)
- `make test-unit` (`pytest tests/test_rules_and_slots.py -v`): **9/9 PASS**
- `pytest tests/test_webapp.py -v`: **FAIL (`503 Service Unavailable` on `/health`)** — `tests/test_webapp.py` imports `hrassist.api:app`, which requires local Docker Postgres (`localhost:5432`, currently stopped); its static UI assertions (`GET /`, `/static/styles.css`, `/static/app.js`) passed before hitting `/health`. Offline web app & RBAC coverage runs via `tests/test_round3_features.py` against `hrassist.cloud_app:app`.

---

## 6. Phase 2 Design System — WCAG 2.1 AA Contrast Verification (After Token Overhaul)

Verified programmatically across **52 foreground/background pairs** (including alpha-composited `12%` soft tier/alert pills) for both Dark Obsidian (`#07090F`) and Warm Ivory Light (`#F6F4EF`) themes. **Result: 52 / 52 PASS, 0 FAIL** (all body & badge pairs `>= 4.5:1`).

### Dark Theme (`[data-theme="dark"]`)

| Role & Surface | Foreground | Background | Ratio | WCAG AA (`>= 4.5:1`) |
|---|---|---|---:|---|
| Primary text on canvas | `#EDEFF4` | `#07090F` | `17.30:1` | PASS |
| Primary text on rail | `#EDEFF4` | `#0B0E17` | `16.76:1` | PASS |
| Primary text on surface | `#EDEFF4` | `#0E121B` | `16.28:1` | PASS |
| Primary text on raised | `#EDEFF4` | `#151A26` | `15.12:1` | PASS |
| Secondary text on surface | `#B4BCCB` | `#0E121B` | `9.81:1` | PASS |
| Secondary text on rail | `#B4BCCB` | `#0B0E17` | `10.09:1` | PASS |
| Muted text on surface | `#8B93A7` | `#0E121B` | `6.09:1` | PASS |
| Muted text on rail | `#8B93A7` | `#0B0E17` | `6.27:1` | PASS |
| Muted text on raised | `#8B93A7` | `#151A26` | `5.66:1` | PASS |
| Aurum accent on surface | `#C8A45C` | `#0E121B` | `7.96:1` | PASS |
| Aurum accent on rail | `#C8A45C` | `#0B0E17` | `8.19:1` | PASS |
| Aurum CTA ink on Aurum | `#07090F` | `#C8A45C` | `8.46:1` | PASS |
| Primary CTA ink on Platinum | `#07090F` | `#EDEFF4` | `17.30:1` | PASS |
| Sapphire link/info on surface | `#5B8DEF` | `#0E121B` | `5.80:1` | PASS |
| Sapphire link/info on raised | `#5B8DEF` | `#151A26` | `5.38:1` | PASS |
| Tier 0 (Emerald) on surface / soft pill | `#34C78E` | `#0E121B` / `#132829` | `8.66:1` / `7.12:1` | PASS |
| Tier 1 (Teal) on surface / soft pill | `#2DD4BF` | `#0E121B` / `#12292F` | `10.06:1` / `8.15:1` | PASS |
| Tier 2 (Sapphire) on surface / soft pill | `#5B8DEF` | `#0E121B` / `#172134` | `5.80:1` / `4.99:1` | PASS |
| Tier 3 (Amber) on surface / soft pill | `#E8A845` | `#0E121B` / `#282420` | `9.03:1` / `7.42:1` | PASS |
| Warning Amber on rail | `#E8A845` | `#0B0E17` | `9.29:1` | PASS |
| Error Crimson on surface / soft alert | `#F07080` | `#0E121B` / `#291D27` | `6.54:1` / `5.64:1` | PASS |

### Light Theme (`[data-theme="light"]`) — All 5 Phase 0 Failures Remediated

| Role & Surface | Foreground | Background | Ratio | WCAG AA (`>= 4.5:1`) |
|---|---|---|---:|---|
| Primary text on canvas | `#12151C` | `#F6F4EF` | `16.62:1` | PASS |
| Primary text on rail | `#12151C` | `#ECE9E1` | `15.05:1` | PASS |
| Primary text on surface | `#12151C` | `#FFFFFF` | `18.26:1` | PASS |
| Primary text on raised | `#12151C` | `#FAF9F6` | `17.35:1` | PASS |
| Secondary text on surface / rail | `#3A4150` | `#FFFFFF` / `#ECE9E1` | `10.23:1` / `8.44:1` | PASS |
| Muted text on surface / rail / raised | `#545C6E` | `#FFFFFF` / `#ECE9E1` / `#FAF9F6` | `6.70:1` / `5.52:1` / `6.37:1` | PASS |
| Deeper Aurum on surface / rail | `#7C5E22` | `#FFFFFF` / `#ECE9E1` | `6.03:1` / `4.97:1` | PASS |
| Aurum CTA white ink on Aurum | `#FFFFFF` | `#7C5E22` | `6.03:1` | PASS |
| Primary CTA ink on Platinum | `#FFFFFF` | `#12151C` | `18.26:1` | PASS |
| Sapphire link/info on surface / raised | `#2457BD` | `#FFFFFF` / `#FAF9F6` | `6.62:1` / `6.29:1` | PASS |
| Tier 0 (Emerald) on surface / soft pill | `#127350` | `#FFFFFF` / `#E3EEEA` | `5.84:1` / `4.92:1` | PASS |
| Tier 1 (Teal) on surface / soft pill | `#0E6F68` | `#FFFFFF` / `#E2EEED` | `6.01:1` / `5.06:1` | PASS |
| Tier 2 (Sapphire) on surface / soft pill | `#2457BD` | `#FFFFFF` / `#E5EBF7` | `6.62:1` / `5.53:1` | PASS |
| Tier 3 (Amber) on surface / soft pill | `#92550A` | `#FFFFFF` / `#F2EBE2` | `5.96:1` / `5.04:1` | PASS |
| Warning Amber on rail | `#92550A` | `#ECE9E1` | `4.91:1` | PASS |
| Error Crimson on surface / soft alert | `#B62B3E` | `#FFFFFF` / `#F6E6E8` | `6.17:1` / `5.11:1` | PASS |

---

## 7. Phase 3 After-Polish Verification (Browser, Lighthouse & Acceptance Checklist)

### 7.1 Lighthouse Audits (Local `http://127.0.0.1:8765/`, Headless Chrome)

| Profile | Performance | Accessibility | Best Practices | CLS | Gate (`>= 95` A11y & BP) |
|---|---:|---:|---:|---:|---|
| **Desktop** | **100** | **99** | **100** | `0.029` | **PASS** |
| **Mobile** | **94** | **98** | **100** | `0.000` | **PASS** |

### 7.2 Before vs. After Remediation Summary (All 10 Known Issues + Phase 0 Findings)

| Item | Phase 0 Baseline | After Phase 1–3 Polish | Status |
|---|---|---|---|
| Legacy third-party brand string | 20 files | **0 matches** (`git grep -i`) | **RESOLVED** |
| Brand emblem, favicon, OG, manifest | Generic shield, `204` `/favicon.ico`, no OG/manifest | Original 64×64 `H` monogram, `200` `/favicon.ico`, full `web/brand/` kit + `brand/BRAND.md` | **RESOLVED** |
| Theme flash (FOUC) on light reload | Dark flash before `app.js` ran | Pre-paint `<head>` theme script; verified zero flash on reload | **RESOLVED** |
| Console errors & failed requests | `3× 401/403` eager chart errors + Chrome DOM hint | **0 errors, 0 warnings, 0 DOM hints, 51/51 requests `200 OK`** | **RESOLVED** |
| Self-hosted fonts & cache-busting | 4 Google Fonts CDN families + manual `?v=r5lux` | 3 self-hosted `.woff2` families (`120.1 KB`), automated SHA-256 `?v=<hash>` | **RESOLVED** |
| WCAG 2.1 AA contrast | 5 Light-theme failures (`3.67:1`–`4.45:1`) | **52 / 52 pairs PASS (`>= 4.5:1`)** across Dark & Light | **RESOLVED** |
| Accessibility (keyboard, ARIA, modals) | 0 `:focus-visible`, 14 buttons missing `type`, no skip link, no focus trap | Global `:focus-visible`, skip link, 0 missing `type`, ARIA arrow-key tabs, focus-trapped modals + focus restore, `aria-live` regions | **RESOLVED** |
| Responsive 360–1920 px | Topbar overlaps drawer toggle, clipped Policy Banner, clipped 360px modals, 4 Admin tabs overflow | **0 horizontal overflow** across 360/768/1024/1440/1920 px; slide-over drawer w/ backdrop + `Esc`; bottom-sheet modals; unclipped banner | **RESOLVED** |
| Missing CSS & hardcoded dark hexes | ~25 unstyled classes, 550px stretched inline inputs, 6 dark-only hexes, 15 native `alert()`/`confirm()` | All classes styled with tokens, compact `.inline-num-input`, 0 hardcoded hexes, toasts + accessible confirm modal, inline SVG charts | **RESOLVED** |
| `.innerHTML` XSS audit & microcopy | Unescaped edge interpolations, `ISO-Ready` claim, env-var leak, 3 `!` | Sanitization contract + XSS test verified, 0 fake claims, 0 `!`, 0 emojis, discreet `?demo=1` / `demo_mode` gate | **RESOLVED** |

### 7.3 Chrome Multi-Viewport Verification (35 After-Screenshots Checked)
- Checked live in Chrome across **360, 768, 1024, 1440, and 1920 px** in **Dark and Light** themes covering Auth (default hidden demo bar + `?demo=1` + validation + password toggle + light reload), Employee Portal (empty state, Tier 0 reply, semantic badges, clause modal, approval bottom-sheet modal, mobile drawer), and all 7 Admin Console tabs (Unified Handbook, Inline Policy Editor, Policy Compliance, Claim Audit, Approvals & Escalations, Cost & Analytics, Live Chat Costs inline SVG sparkline, Users & Auth Log).
- Initial Phase 3 pass surfaced 4 layout/paint defects (1024/768/360 Employee topbar width, Auth emblem dashoffset repaint, oversized 1-session Live Chat SVG, Claim Audit orphan field) — all 4 were patched and re-verified **4/4 PASS** with **0 console messages**.

### 7.4 Automated Offline Test & Static Verification
- `node --check src/hrassist/web/app.js`: **PASS (`0`)**
- `formatMarkdown()` / `escapeHtml()` XSS neutralization check: **PASS (4/4 payloads neutralized)**
- `git grep -i` legacy brand check: **0 matches**
- Offline unit suites (`tests/test_rules_and_slots.py`, `tests/test_cost_accounting.py`, `tests/test_multi_city_itinerary.py`, `tests/test_guardrails.py`): **36 passed**
- Offline Round 3 web/brand/fonts/hash/accessibility/RBAC/security tests (`tests/test_round3_features.py`, `GROQ_API_KEY=""`): **4 passed**
- `pytest tests/test_webapp.py`: Static UI asset checks (`GET /`, `"HeyHR"`, `"emblem-circle"`, `/static/styles.css`, `/static/app.js`) passed; `GET /health` returned `503` as expected with local Docker Postgres (`localhost:5432`) stopped.
