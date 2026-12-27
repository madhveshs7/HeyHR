"""Generate the 7-Policy Unified Master HR Policy Handbook PDF (v2.0) for Round 3 live upload demos.

Includes:
  - Part A: Expense Reimbursement Policy (Clauses 1.1 - 8.2)  [matches v1.0 -> UNCHANGED in diff]
  - Part B: Employee Leave Policy (Clauses L1.1 - L5.1)       [matches v1.0 -> UNCHANGED in diff]
  - Part C: Work From Home, Hybrid Work & Attendance Policy   [NEW #1: Clauses W1.1 - W1.3]
  - Part D: POSH (Prevention of Sexual Harassment) Policy     [NEW #2: Clauses P1.1 - P1.3]
  - Part E: Code of Conduct, Ethics & Moonlighting Policy     [NEW #3: Clauses C1.1 - C1.3]
  - Part F: Relocation & Domestic Transfer Policy             [NEW #6: Clauses R1.1 - R1.3]
  - Part G: Probation, Appraisal & Exit / Notice Period Policy[NEW #7: Clauses E1.1 - E1.3]
"""
from __future__ import annotations

from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
MASTER_MD = ROOT / "domains" / "handbook" / "master_policy_v1.0.md"
OUT_PDF = ROOT / "domains" / "handbook" / "Master_HR_Policy_Handbook_v2.0.pdf"

NEW_POLICIES_SECTIONS = [
    (
        "PART C: WORK FROM HOME, HYBRID WORK & ATTENDANCE POLICY",
        [
            (
                "Clause W1.1 - Hybrid Work Eligibility and Core Office Days",
                "All permanent employees who have completed probation may work from home up to 2 days per week with prior reporting manager approval. Core in-office collaboration days are Tuesday, Wednesday, and Thursday. Core working hours are 10:30 AM to 4:30 PM IST, with flexible start and end times to complete 8.5 working hours per day.",
            ),
            (
                "Clause W1.2 - Home Office Broadband and Setup Stipend",
                "Eligible hybrid and remote employees receive a monthly broadband reimbursement of Rs 1,200 per month upon submitting an ISP bill. Confirmed employees are also eligible for a one-time ergonomic home workstation allowance of Rs 8,000 once every 3 years, subject to reporting manager approval.",
            ),
            (
                "Clause W1.3 - Temporary Full Remote Work Approval",
                "Working fully remote for more than 5 consecutive working days (for example, from a hometown or another domestic city) requires prior reporting manager and Department Head approval at least 5 working days in advance. International remote work is not permitted without written HR and InfoSec sign-off.",
            ),
        ],
    ),
    (
        "PART D: POSH (PREVENTION OF SEXUAL HARASSMENT) POLICY",
        [
            (
                "Clause P1.1 - Zero-Tolerance Scope and Applicability",
                "The company maintains a strict zero-tolerance policy toward sexual harassment at the workplace in compliance with the Sexual Harassment of Women at Workplace (Prevention, Prohibition and Redressal) Act, 2013. This policy covers all employees, interns, contractors, clients, and visitors across office premises, offsite business travel, company-sponsored events, and virtual communication channels.",
            ),
            (
                "Clause P1.2 - Internal Complaints Committee (ICC) Reporting",
                "Any aggrieved person may submit a written complaint to the Internal Complaints Committee (ICC) at icc-confidential@company.com within 3 months of the date of the incident (extendable by another 3 months for documented valid reasons). Retaliation against any complainant or witness is strictly prohibited and constitutes a terminable offense.",
            ),
            (
                "Clause P1.3 - Investigation Timeline and Confidentiality",
                "The ICC acknowledges complaints within 3 working days and completes formal inquiries within 90 calendar days, submitting recommendations to management for action within 60 days. All complaint identities, proceedings, and evidence are kept strictly confidential; breach of confidentiality attracts disciplinary penalty.",
            ),
        ],
    ),
    (
        "PART E: CODE OF CONDUCT, ETHICS & MOONLIGHTING POLICY",
        [
            (
                "Clause C1.1 - Conflict of Interest and Moonlighting",
                "Full-time employees are prohibited from engaging in undisclosed dual employment, paid consulting, or moonlighting with any competing organization or during company working hours. Any external advisory role, teaching engagement, or personal business interest must be disclosed in writing and requires prior Department Head and HR approval.",
            ),
            (
                "Clause C1.2 - Anti-Bribery and Corporate Gifts Threshold",
                "Employees must never offer, solicit, or accept bribes, kickbacks, or cash equivalents from clients, vendors, or partners. Non-cash token corporate gifts (such as festive hampers or branded merchandise) up to Rs 2,500 in value may be accepted if declared to the reporting manager; gifts above Rs 2,500 must be declined or surrendered to HR.",
            ),
            (
                "Clause C1.3 - Workplace Etiquette and Dress Code",
                "Employees are expected to maintain respectful, collaborative conduct and follow a smart-casual dress code in office premises. Formal business attire is required for external client meetings, board presentations, and regulatory visits. Smoking, vaping, and alcohol possession on company premises are strictly prohibited.",
            ),
        ],
    ),
    (
        "PART F: RELOCATION & DOMESTIC TRANSFER POLICY",
        [
            (
                "Clause R1.1 - Relocation Allowance by Employee Grade",
                "Employees relocating more than 100 km for a company-initiated transfer or approved joining relocation are eligible for a one-time household packing, moving, and brokerage reimbursement against GST invoices: L1 and L2 up to Rs 35,000; L3 up to Rs 60,000; L4 up to Rs 1,00,000; and L5 up to Rs 1,50,000.",
            ),
            (
                "Clause R1.2 - Temporary Accommodation and Relocation Travel",
                "Relocating employees receive up to 14 calendar days of company-arranged or reimbursed temporary hotel accommodation (subject to standard grade hotel caps) while securing permanent housing, plus one-way economy air or AC train travel for the employee, spouse, and dependent children.",
            ),
            (
                "Clause R1.3 - Relocation Clawback and Retention Commitment",
                "All relocation claims must be submitted within 45 calendar days of joining the new location with original receipts. If an employee voluntarily resigns within 12 months of receiving relocation assistance, 100 percent of the reimbursed relocation amount is recoverable during Full and Final settlement.",
            ),
        ],
    ),
    (
        "PART G: PROBATION, PERFORMANCE APPRAISAL & EXIT POLICY",
        [
            (
                "Clause E1.1 - Probation Period and Confirmation",
                "All new permanent hires serve a 6-month probation period from their date of joining. Confirmation is subject to a formal performance review by the reporting manager at month 5. During probation, either the employee or the company may terminate employment with 15 calendar days' written notice.",
            ),
            (
                "Clause E1.2 - Performance Appraisal and Promotion Cycle",
                "Formal performance appraisals are conducted annually in April (covering April to March), supported by a mandatory developmental mid-year review in October. Employees who have completed at least 6 months of service by March 31 are eligible for annual merit increments and promotion evaluation. Underperforming employees may be placed on a structured 60-day Performance Improvement Plan (PIP).",
            ),
            (
                "Clause E1.3 - Notice Period, Buyout and Full & Final Settlement",
                "Confirmed employees must serve a 60-calendar-day notice period upon resignation. Notice period buyout or early release requires written Department Head and HR approval and is calculated at basic daily salary for unserved days. Full and Final (F&F) settlement, relieving letter, and experience letter are issued within 30 calendar days of the last working day upon completing IT asset handover and clearance.",
            ),
        ],
    ),
]


def _extract_v1_sections() -> list[tuple[str, list[tuple[str, str]]]]:
    """Parse master_policy_v1.0.md preserving exact Reimbursement & Leave clause numbers and text."""
    import re
    raw = MASTER_MD.read_text(encoding="utf-8")
    # Strip YAML frontmatter
    raw = re.sub(r"^---\r?\n.*?\r?\n---\r?\n", "", raw, flags=re.S)
    parts = re.split(r"(?m)^#\s+", raw)
    out: list[tuple[str, list[tuple[str, str]]]] = []
    for block in parts:
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        part_title = lines[0].strip()
        body = "\n".join(lines[1:])
        clauses: list[tuple[str, str]] = []
        hits = list(re.finditer(r"^##\s+([A-Za-z]?\d+\.\d+)\s+(.+)$", body, re.M))
        for i, h in enumerate(hits):
            end = hits[i + 1].start() if i + 1 < len(hits) else len(body)
            seg = body[h.end():end].strip(" \r\n\t-")
            cid = h.group(1).strip()
            title = h.group(2).strip()
            clauses.append((f"{cid} {title}", seg))
        if clauses:
            out.append((part_title, clauses))
    return out


def build_pdf():
    v1_sections = _extract_v1_sections()
    all_sections = v1_sections + NEW_POLICIES_SECTIONS

    doc = pymupdf.open()
    page_w, page_h = 595, 842  # A4
    margin_x, top_y, bottom_y = 48, 54, 790

    page = doc.new_page(width=page_w, height=page_h)
    y = top_y

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=page_w, height=page_h)
        y = top_y

    def draw_wrapped(text: str, fontsize: float = 10.0, bold: bool = False, color=(0.12, 0.14, 0.18), gap: float = 5.0):
        nonlocal y
        fontname = "hebo" if bold else "helv"
        max_w = page_w - 2 * margin_x
        for para in text.splitlines():
            p = para.strip()
            if not p:
                y += 4
                continue
            words = p.split(" ")
            line = ""
            lines_out = []
            for w in words:
                cand = f"{line} {w}".strip()
                if pymupdf.get_text_length(cand, fontname=fontname, fontsize=fontsize) <= max_w:
                    line = cand
                else:
                    if line:
                        lines_out.append(line)
                    line = w
            if line:
                lines_out.append(line)
            for ln in lines_out:
                if y + fontsize + 4 > bottom_y:
                    new_page()
                page.insert_text((margin_x, y + fontsize), ln, fontname=fontname, fontsize=fontsize, color=color)
                y += fontsize + 4.0
            y += gap * 0.5
        y += gap

    # Cover Header Banner
    page.draw_rect(pymupdf.Rect(0, 0, page_w, 108), color=(0.06, 0.11, 0.18), fill=(0.06, 0.11, 0.18))
    page.insert_text((margin_x, 46), "UNIFIED MASTER HR POLICY HANDBOOK", fontname="hebo", fontsize=19, color=(1, 1, 1))
    page.insert_text(
        (margin_x, 70),
        "Version 2.0  |  Effective FY 2026-27  |  7 Integrated Company Policies (India Operations)",
        fontname="helv",
        fontsize=10.5,
        color=(0.72, 0.90, 0.94),
    )
    page.insert_text(
        (margin_x, 90),
        "Reimbursement · Employee Leave · WFH & Hybrid · POSH · Code of Conduct & Moonlighting · Relocation · Probation & Exit",
        fontname="helv",
        fontsize=8.5,
        color=(0.82, 0.86, 0.92),
    )
    y = 128

    for part_title, clauses in all_sections:
        if y > bottom_y - 105:
            new_page()
        y += 6
        page.draw_line((margin_x, y), (page_w - margin_x, y), color=(0.08, 0.62, 0.68), width=1.2)
        y += 8
        draw_wrapped(part_title, fontsize=12.5, bold=True, color=(0.05, 0.34, 0.44), gap=6)

        for cl_head, cl_body in clauses:
            if y > bottom_y - 65:
                new_page()
            draw_wrapped(cl_head, fontsize=10.5, bold=True, color=(0.10, 0.14, 0.22), gap=2)
            draw_wrapped(cl_body, fontsize=9.8, bold=False, color=(0.18, 0.20, 0.25), gap=7)

    # Page footers
    for i, pg in enumerate(doc, 1):
        pg.insert_text(
            (margin_x, page_h - 24),
            f"Unified Master HR Policy Handbook v2.0  —  Confidential Internal HR Document",
            fontname="helv",
            fontsize=8,
            color=(0.45, 0.48, 0.54),
        )
        pg.insert_text(
            (page_w - margin_x - 48, page_h - 24),
            f"Page {i} of {len(doc)}",
            fontname="helv",
            fontsize=8,
            color=(0.45, 0.48, 0.54),
        )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_PDF))
    doc.close()
    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
