# HeyHR UI & Brand Polish Changelog

**Branch:** `ui/finals-polish`  
**Scope:** Complete enterprise visual, brand, design-system, accessibility, security, and responsive overhaul (vanilla HTML/CSS/JS — zero framework migration, zero new runtime dependencies, zero CDN scripts).

---

## Phase 1 — Brand Identity, Emblem & Legacy Brand Removal (`63c4bbe`)

- **Complete Legacy Brand Removal:** Removed all occurrences of the legacy third-party brand string across 21 repository files (UI, FastAPI handlers, prompts, reports, docs, scripts, and tests), preserving `reports/.judge_cache.json` untouched and swapping only the brand word in `src/hrassist/retrieval.py` so model behavior stays identical. Verified **0 matches** via `git grep -i`.
- **Original Geometric "H" Emblem & Brand Kit (`src/hrassist/web/brand/`):**
  - Designed an original `64 × 64` geometric monogram **"H"** formed by twin structural pillars (`x=12`, `x=40`), a crossbar sweeping into a curved conversation tail (`(48, 51)`), and a single Aurum gold answer node (`(52, 14.5)`), optically centered and pixel-grid aligned for crisp `16 px` favicon legibility and `128 px+` display presence.
  - Delivered `mark.svg`, `mark-mono.svg`, `lockup-horizontal.svg` (`Instrument Serif` *"Hey"* + `Inter Bold` *"HR"*), `favicon.svg`, multi-resolution `favicon.ico` (`16/32/48 px`), `apple-touch-icon.png` (`180×180`), `og-image.png` (`1200×630`), and `site.webmanifest` (~57 KB total).
  - Replaced legacy shield SVGs in the Auth hero (`.emblem-circle`, with a subtle one-time entrance honoring `prefers-reduced-motion`) and static topbar (`.brand-crest-sm`).
  - Wired `<link>` icons, manifest, dark/light `<meta name="theme-color">`, and Open Graph / Twitter Card metadata in `index.html`; updated `GET /favicon.ico` in `cloud_app.py` and `api.py` to serve `200 OK` (`image/x-icon`).
  - Authored [brand/BRAND.md](file:///c:/Users/Bhrugu/projects/Codered26/brand/BRAND.md) covering construction grid, clear-space rules, minimum sizes, colour surfaces, typography pairing, motion rules, and do/don't guidelines.

---

## Phase 2 — Design System Tokens, WCAG AA Palette & Self-Hosted Typography (`e1f3d99`)

- **Disciplined Token Architecture (`src/hrassist/web/styles.css`):**
  - Refined Dark Obsidian (`#07090F` canvas / `#0E121B` surface / `#151A26` raised, `#EDEFF4` / `#B4BCCB` / `#8B93A7` ink, `#C8A45C` Aurum `<= 10%`, `#5B8DEF` Sapphire links/info) and Warm Ivory Light (`#F6F4EF` canvas / `#FFFFFF` surface / `#12151C` ink, `#7C5E22` deeper Aurum gold with `#FFFFFF` CTA ink, `#2457BD` Sapphire) while preserving all existing CSS variable names as aliases.
  - Added 4/8 spacing scale (`--space-1`..`--space-12`), radii (`8/12/16`), 3 elevation levels (`--elev-1..3`), motion tokens (`120/200/320 ms`, `ease-out`), z-index scale (`--z-bg`..`--z-progress`), global `:focus-visible` Aurum focus ring, and `@media (prefers-reduced-motion: reduce)`.
  - Styled ~25 previously unstyled component classes rendered by `app.js` (`.inline-num-input`, `.status-pill`/`.status-*`, `.domain-pill`, `.diff-pill`/`.diff-*`, `.tt-*`, `.meta-label`/`.meta-val`, `.cat-local`/`.cat-infra`/`.cat-zero`, `.md-table*`, `.vc-meta`, `.bill-note-*`, `.bill-val-*`) and eliminated all 6 hardcoded dark-only hexes in `app.js`.
- **WCAG 2.1 AA Contrast Verified:** Programmatically audited **52 / 52** text, badge, CTA, and alpha-composited soft-pill color pairs across Dark and Light themes (`0` failures; all 5 Phase 0 Light-theme failures fixed).
- **Semantic 4-Tier Answer Ladder Cost Scale & INR Formatting:**
  - Applied consistent semantic tier badges (Tier 0 Emerald, Tier 1 Teal, Tier 2 Sapphire, Tier 3 Amber) across Chat meta rows, Cost Race, BYO-Eval, 10-Probe Stress Arena, and the new Cost & Analytics legend; kept warning amber and error crimson visually distinct in shape and label.
  - Migrated all INR cost/amount formatting in `app.js` to cached `Intl.NumberFormat("en-IN")` formatters paired with `font-variant-numeric: tabular-nums`.
- **Self-Hosted Fonts, Zero Theme Flash, Unified Icons & Automated Cache-Busting:**
  - Self-hosted Latin `.woff2` subsets (`Instrument Serif` regular/italic, `Inter` variable `400–700`, `JetBrains Mono` variable `400–600`, **120.1 KB total**) in `src/hrassist/web/fonts/` with `font-display: swap`; dropped `Plus Jakarta Sans` (strictly 3 families) and removed all Google Fonts CDN links.
  - Added pre-paint `<head>` theme bootstrap script (saved `heyhr_theme`, else `prefers-color-scheme`) eliminating dark-to-light theme flash on reload.
  - Unified all 14 UI inline SVG icons to `stroke-width="1.75"`, rounded caps/joins on a `24×24` grid.
  - Automated SHA-256 content-hash cache-busting (`?v=<10-hex>`) in `cloud_app.py` and `api.py` (removed manual `?v=r5lux`).

---

## Phase 3 — Screens, Components, Accessibility, Security Audit & Responsive Polish

- **Auth Screen:**
  - Replaced static marketing stats (`99.2% / 7 Policies / Zero-Leak`), unverified `"ISO-Ready"` text, and internal env-var hints (`Add NEON_DATABASE_URL`) with 3 grounded value points and clean factual storage labels (`Local Auth Store` / `Neon Postgres`).
  - Added show/hide password toggle, inline per-field validation with accessible error descriptions, submit loading states, right-aligned theme toggle, and clean 360 px stacking.
  - Gated the discreet Demo Credentials helper (`#authDemoBar`) strictly behind backend `/auth/status` (`demo_mode: true`) or `?demo=1` query parameter (hidden by default).
  - Resolved Chrome's `[DOM]` dual-password hint by dynamically toggling `#authAdminCode` type/disabled state when hidden.
- **Employee Chat & Workspace:**
  - Added a calm empty state with 4 suggested prompt cards, assistant typing skeleton shimmer (honoring `prefers-reduced-motion`), readable `70ch` message body width, compact meta rows (semantic tier pill, model, INR cost, latency, clickable Sapphire clause pills), and a tidy **Sessions** switcher in the sidebar rail.
  - Upgraded `#chatInput` to an auto-expanding textarea (`Enter` sends, `Shift+Enter` newline), added `/` to focus input and `Esc` to close modals/drawer.
  - Fixed Policy Update Banner clipping behind the sticky header across all viewports (`height: calc(100dvh - 58px)` flex layout).
  - Fixed Employee topbar overflow & overlap across `1024 px`, `768 px`, and `360 px`; added drawer backdrop dismissal and `+ Raise` action inside the mobile drawer; color-coded depleted leave wallet bars (amber `<= 30%`, crimson `<= 15%`).
- **Admin Console:**
  - Added sticky-header `.table-scroll` tables with zebra-free hover, custom styled checkboxes, `#navPendingDot` pending-approvals indicator, and non-wrapping CTA buttons.
  - Added theme-aware **inline SVG visualizations** (Answer Ladder tier distribution stacked bar, Direct Cost comparison bar chart, and Live Chat session cost sparkline) with zero external charting library.
  - Eliminated **3× eager `401`/`403` console errors** on `#imgPareto` / `#imgVolume` / `#imgBreakeven` by switching to lazy `data-src` loading with graceful error fallback.
  - Eliminated duplicate `GET /admin/approvals` requests on Approvals tab open; fixed 3-column Claim Audit grid, single-line Compliance notice IDs, and renamed `"Automated Workflows (n8n NW1–NW3)"` to `"Automated Escalation Workflows"`.
  - Replaced all **15 native `alert()` / `confirm()` dialogs** with accessible toast notifications (`#toastRegion`) and a focus-trapped custom confirmation dialog (`#confirmModal`); added inline error banners with **Retry** buttons across Admin data loaders.
- **Accessibility, Security & Microcopy:**
  - Added skip-to-content link, `type="button"` on all 14 buttons previously missing `type`, `aria-live="polite"` on `#chatMessages`/`#toastRegion`/`#authAlert`/`#inlineEditStatus`, modal focus trapping + focus restoration + `Esc` close, bottom-sheet modals on `<= 640 px`, and full ARIA `tablist`/`tab` arrow-key navigation (`Home`/`End`/Arrows).
  - Audited all `.innerHTML` assignments across `app.js`, hardened `escapeHtml` (including `'`), escaped remaining raw interpolations (`esc.escalation_id`, `m.grade`, `d.clauses`), documented the sanitization contract, and verified XSS neutralization on `formatMarkdown()`.
  - Removed all exclamation marks and emojis from user-facing UI strings.
