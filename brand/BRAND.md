# HeyHR Brand Guidelines

Calm, architectural, and verifiable. The HeyHR identity communicates deterministic enterprise governance paired with effortless conversational resolution.

---

## 1. Emblem Concept & Symbolism

The **HeyHR Monogram** is an original geometric **"H"** constructed from three restrained elements:

1. **Twin Vertical Pillars** (`x = 12`, `x = 40`) — Policy structure, compliance boundaries, and role-isolated governance.
2. **Sweeping Dialogue Crossbar** (`y = 32` curving seamlessly into `(48, 51)`) — Connects the two structural pillars and exits as a subtle conversation tail, representing the human **"Hey"** without falling back on clip-art speech bubbles or shields.
3. **Aurum Answer Node** (`cx = 52, cy = 14.5, r = 4.5`) — A single geometric spark in signature Aurum gold representing a grounded, clause-cited answer resolved at minimal cost.

---

## 2. Construction Grid (`64 × 64` Module)

All primary vector marks are authored on a strict `64 × 64` unit square (`viewBox="0 0 64 64"`), aligned to a 4-unit pixel grid so every stroke resolves cleanly at `16 × 16 px` (`4u = 1 px`):

| Element | Geometry (`64 × 64` Grid) | Stroke / Radius | Join & Cap |
|---|---|---|---|
| Left Pillar | `M 12 13 V 51` | `6.8 u` | `round` / `round` |
| Right Pillar | `M 40 13 V 40` | `6.8 u` | `round` / `round` |
| Crossbar + Tail | `M 12 32 H 30 C 36.5 32 40 35.8 40 42 C 40 46.8 43 50 48 51` | `6.8 u` | `round` / `round` |
| Answer Node | `circle(cx=52, cy=14.5)` | `r = 4.5 u` | Solid fill |
| Favicon Tile | `rect(2, 2, 60, 60, rx=14)` + mark scaled `0.8×` (`stroke-width="7.5"`) | `1.5 u` hairline | `#07090F` fill |

- **Optical Centering:** Heavy structural mass spans `x = 8.6..51.4` (center `30.0`), counterweighted by the superscript node at `x = 52` (`56.5` outer edge), placing the visual center of gravity dead-center at `(32, 32)`. Vertical bounds span `y = 9.6..54.4` (symmetric `9.6 u` top/bottom margin).

---

## 3. Clear-Space & Minimum Sizes

- **Clear-Space Rule (`1×` Unit = `25%` of mark height / `16 u` on `64 × 64` grid):** Maintain an unobstructed margin of at least `0.25 H` on all four sides of the standalone mark and horizontal lockup. No text, borders, or UI badges may intrude into this exclusion zone.
- **Horizontal Lockup Spacing:** Separation between the mark and the `"HeyHR"` wordmark is fixed at `0.25 H` (`16 u` in `lockup-horizontal.svg`).
- **Minimum Sizes:**
  - **Standalone Mark (`mark.svg` / `mark-mono.svg`):** `16 × 16 px` digital (`6 mm` print). Below `20 px`, use `favicon.svg` (which boosts stroke weight to `7.5 u` inside a high-contrast dark squircle).
  - **Horizontal Lockup (`lockup-horizontal.svg`):** `96 px` wide digital (`24 mm` print). Below `96 px`, switch to the standalone mark.

---

## 4. Wordmark & Typography Pairing

The horizontal lockup pairs two contrasting voices on a shared alphabetic baseline:

- **`Hey`** — **Instrument Serif** (`400`, subtle `-0.015em` tracking). Warm, editorial, and human.
- **`HR`** — **Inter Bold** (`700`, `+0.02em` tracking). Crisp, institutional, and unambiguous.

This editorial-serif + precision-sans pairing mirrors the product thesis: conversational simplicity backed by strict enterprise policy math.

---

## 5. Colour Usage & Surfaces

The emblem uses at most **two colours** (structural ink + Aurum accent), plus a **single-colour monochrome** variant (`mark-mono.svg`) for embossing, watermarks, low-contrast badges, and print.

| Surface Context | Structural Ink (`H`) | Aurum Accent Node | Approved File |
|---|---|---|---|
| **Dark Executive** (`#07090F` / `#0E121B`) | `#EDEFF4` | `#C8A45C` | `mark.svg` |
| **Light Ivory** (`#F6F4EF` / `#FFFFFF`) | `#12151C` | `#8A6A2B` (deeper contrast gold) | `mark.svg` (CSS `--champagne`) |
| **Mid-Grey** (`#6B7280`) | `#FFFFFF` | `#E6C77E` (or pure `#FFFFFF` mono) | `mark.svg` / `mark-mono.svg` |
| **Monochrome / Single-Ink** | `currentColor` | `currentColor` | `mark-mono.svg` |

- **Accent Restraint:** Aurum gold (`#C8A45C` dark / `#8A6A2B` light) is reserved for `<= 10%` of any screen — limited to the answer spark node, primary call-to-action, active focus ring, and key focal numbers.

---

## 6. Motion & Entrance

- **Auth Screen Only:** The hero emblem inside `.auth-showcase .emblem-circle` plays a single, restrained `560 ms` geometric stroke draw-in followed by a `280 ms` Aurum node reveal (`cubic-bezier(0.22, 1, 0.36, 1)`).
- **In-App Topbar:** Always static. Never loop, bounce, pulse, or spin the emblem.
- **Reduced Motion:** Under `@media (prefers-reduced-motion: reduce)`, all strokes and the accent node render immediately at full opacity with zero animation.

---

## 7. Asset Inventory (`src/hrassist/web/brand/`)

| File | Dimensions / Format | Purpose |
|---|---|---|
| `mark.svg` | `64 × 64` SVG (`currentColor` + `#C8A45C`) | Inline primary emblem |
| `mark-mono.svg` | `64 × 64` SVG (`currentColor` only) | Single-ink / print / disabled / badge contexts |
| `lockup-horizontal.svg` | `228 × 64` SVG | Mark + `"HeyHR"` editorial/sans wordmark |
| `favicon.svg` | `64 × 64` SVG | Modern browser tab vector favicon |
| `favicon.ico` | `16 / 32 / 48 px` ICO | Legacy browsers and `GET /favicon.ico` |
| `apple-touch-icon.png` | `180 × 180` PNG (opaque `#07090F`) | iOS / iPadOS home-screen icon |
| `og-image.png` | `1200 × 630` PNG | Open Graph & Twitter/X link previews |
| `site.webmanifest` | Web App Manifest JSON | PWA metadata & theme colour declaration |

---

## 8. Do & Don't

**Do:**
- Keep the two-colour pairing (`ink` + Aurum node) on dark, ivory, and mid-grey surfaces with clear WCAG contrast.
- Use `mark-mono.svg` whenever printing in one colour or rendering on tinted brand pills.
- Preserve exact `64 × 64` aspect ratio and `0.25 H` minimum clear space.
- Pair `"Hey"` (serif) and `"HR"` (bold sans) on a level alphabetic baseline.

**Don't:**
- Do not add drop shadows, neon glows, gradients, or 3D bevels to the monogram strokes.
- Do not place the monogram inside a generic shield, speech bubble, or chat badge outline.
- Do not rotate, skew, stretch, or re-colour the answer node with error crimson or warning amber.
- Do not animate the mark in the persistent navigation topbar or loop the auth reveal animation.
- Do not pair the HeyHR brand with unverified certification badges, third-party logos, or fabricated metrics.
