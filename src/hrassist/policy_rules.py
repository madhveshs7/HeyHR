"""Tier 0 Deterministic Rules Engine for Extended HR Policies (₹0.00 LLM).

Covers the 5 additional enterprise handbook policies alongside Reimbursement & Leave:
- `wfh` (Work From Home / Hybrid — Clauses W1.1–W1.3)
- `posh` (Workplace Conduct & POSH — Clauses P1.1–P1.3)
- `workplace_conduct` (Code of Conduct, Ethics & Moonlighting — Clauses C1.1–C1.3)
- `relocation` (Relocation & Domestic Transfer — Clauses R1.1–R1.3)
- `probation_exit` (Probation, Appraisal & Exit — Clauses E1.1–E1.3)

All caps, day limits, timelines, and contact emails are dynamically parsed from the
active policy chunks so inline clause edits or new handbook uploads hot-update Tier 0
deterministically at ₹0.00 LLM cost.
"""
from __future__ import annotations

import re
from typing import Any

from .rules import RuleMatch

EXTENDED_TIER0_DOMAINS: frozenset[str] = frozenset(
    {"wfh", "posh", "workplace_conduct", "relocation", "probation_exit"}
)
ALL_TIER0_DOMAINS: frozenset[str] = frozenset({"reimbursement", "leave", *EXTENDED_TIER0_DOMAINS})

_GRADE_RE = re.compile(r"\b(L[1-5])\b", re.I)
_AMT_RE = re.compile(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", re.I)
_DAYS_RE = re.compile(r"\b(\d{1,3})\s*(?:consecutive\s+|working\s+|calendar\s+)?days?\b", re.I)
_MONTHS_RE = re.compile(r"\b(\d{1,2})\s*months?\b", re.I)


def _fmt_inr(val: int) -> str:
    return f"Rs {val:,}"


def _parse_int(text: str, pattern: str, default: int) -> int:
    m = re.search(pattern, text, re.I)
    if not m:
        return default
    raw = m.group(1).replace(",", "").strip()
    try:
        return int(float(raw))
    except Exception:
        return default


def _parse_str(text: str, pattern: str, default: str) -> str:
    m = re.search(pattern, text, re.I)
    return m.group(1).strip() if m else default


def _clause_for(chunks: list[dict[str, Any]], keyword: str, default: str) -> str:
    kw = keyword.lower()
    for ch in chunks:
        blob = f"{ch.get('title', '')} {ch.get('text', '')}".lower()
        if kw in blob and ch.get("clause"):
            return str(ch["clause"]).strip()
    return default


def _joined(chunks: list[dict[str, Any]]) -> str:
    return "\n".join(f"{c.get('clause', '')} {c.get('title', '')}: {c.get('text', '')}" for c in chunks)


def _is_overview_query(low: str) -> bool:
    return bool(
        re.search(
            r"\b(?:polic(?:y|ies)|guidelines?|rules?|overview|summary|details|explain|what\s+is\s+(?:the|our)|tell\s+me\s+about)\b",
            low,
        )
    )


class ExtendedPolicyRulesEngine:
    """Stateless/chunk-driven Tier 0 evaluator for WFH, POSH, Code of Conduct, Relocation, and Probation/Exit."""

    @staticmethod
    def supports(domain: str) -> bool:
        return (domain or "").strip().lower() in EXTENDED_TIER0_DOMAINS

    def evaluate(
        self,
        domain: str,
        message: str,
        chunks: list[dict[str, Any]] | None = None,
        ask_type: str = "general",
        recent_turns: list[dict[str, str]] | None = None,
        default_grade: str | None = None,
    ) -> RuleMatch | None:
        dom = (domain or "").strip().lower()
        if dom not in EXTENDED_TIER0_DOMAINS:
            return None
        chs = chunks or []
        low = (message or "").strip().lower()
        if not low:
            return None
        ask = (ask_type or "general").lower()
        # Extended Tier 0 rules do not encode exception/waiver/override authority —
        # pass such questions to RAG + LLM (or grounded offline fallback) so we never borrow another clause.
        if re.search(r"\b(?:exceptions?|waivers?|waiv(?:e|ing|ed)|overrid(?:e|ing)|exempt(?:ion|s)?)\b", low):
            return None
        prev_dom_turns = [t for t in (recent_turns or [])[-4:] if t.get("domain") == dom]
        prev_blob = (
            f"{prev_dom_turns[-1].get('user', '')} {prev_dom_turns[-1].get('assistant', '')}".lower()
            if prev_dom_turns
            else ""
        )
        if dom == "wfh":
            return self._eval_wfh(low, chs, ask, prev_blob)
        if dom == "posh":
            return self._eval_posh(low, chs, ask, prev_blob)
        if dom == "workplace_conduct":
            return self._eval_conduct(low, chs, ask, prev_blob)
        if dom == "relocation":
            return self._eval_relocation(low, chs, ask, prev_blob, default_grade=default_grade)
        if dom == "probation_exit":
            return self._eval_probation_exit(low, chs, ask, prev_blob)
        return None

    # ------------------------------------------------------------------
    # 1. Work From Home / Hybrid (wfh)
    # ------------------------------------------------------------------
    def _eval_wfh(self, low: str, chunks: list[dict[str, Any]], ask: str = "general", prev_blob: str = "") -> RuleMatch | None:
        blob = _joined(chunks)
        c_elig = _clause_for(chunks, "hybrid", "W1.1")
        c_allow = _clause_for(chunks, "broadband", "W1.2")
        c_rem = _clause_for(chunks, "international", "W1.3")

        wfh_days = _parse_int(blob, r"up\s+to\s+(\d+)\s+days?\s+per\s+week", 2)
        work_hrs = _parse_str(blob, r"(\d+(?:\.\d+)?)\s+working\s+hours", "8.5")
        broadband = _parse_int(blob, r"broadband[^0-9]{0,40}(?:rs\.?|inr|₹)\s*([\d,]+)", 1200)
        workstation = _parse_int(blob, r"(?:workstation|ergonomic)[^0-9]{0,50}(?:rs\.?|inr|₹)\s*([\d,]+)", 8000)
        ws_years = _parse_int(blob, r"once\s+every\s+(\d+)\s+years?", 3)
        temp_days = _parse_int(blob, r"exceeding\s+(\d+)\s+consecutive\s+working\s+days?", 5)
        adv_days = _parse_int(blob, r"at\s+least\s+(\d+)\s+working\s+days?\s+in\s+advance", 5)

        # Over-limit approver follow-up locked to active WFH subtopic (broadband/workstation vs remote days)
        if (
            ask == "who"
            and re.search(r"\b(?:above|over|exceed\w*|beyond|more\s+than|over[- ]?limit|over[- ]?cap|goes?\s+over|upar|zyada|jyada)\b", low)
        ):
            if ("broadband" in prev_blob or "workstation" in prev_blob or "ergonomic" in prev_blob) and not any(
                k in low for k in ("remote", "consecutive", "international", "days", "week")
            ):
                return RuleMatch(
                    rule_id="WFH-ALLOW-OVER-WHO",
                    source_clause=c_allow,
                    answer=(
                        f"Home office allowances are capped at **{_fmt_inr(broadband)}/month** for broadband and **{_fmt_inr(workstation)}** "
                        f"every **{ws_years} years** for an ergonomic workstation (workstation claims require prior **reporting manager approval** — "
                        f"Clause {c_allow}). The policy does not specify an approver for amounts above those caps — contact **HR** for exception guidance."
                    ),
                )
            return RuleMatch(
                rule_id="WFH-REMOTE-OVER-WHO",
                source_clause=c_rem,
                answer=(
                    f"Temporary full remote work exceeding **{temp_days} consecutive working days** requires prior "
                    f"**reporting manager and Department Head approval** at least **{adv_days} working days** in advance "
                    f"(international remote requires written **HR and InfoSec** sign-off) (Clause {c_rem})."
                ),
            )

        m_days = _DAYS_RE.search(low)
        req_days = int(m_days.group(1)) if m_days else None

        # Specific: Broadband / Workstation / Desk / Chair / Internet
        has_bb = any(k in low for k in ("broadband", "internet", "wifi", "wi-fi", "isp"))
        has_ws = any(k in low for k in ("ergonomic", "workstation", "desk", "chair", "monitor", "setup"))
        has_wfh_ctx = any(k in low for k in ("wfh", "work from home", "home office", "hybrid", "remote", "ghar se kaam"))
        if has_bb or has_ws or (has_wfh_ctx and any(k in low for k in ("stipend", "allowance"))):
            if re.search(r"\b(?:electricity|power\s+backup|inverter|coworking|co-working|ups|laptop)\b", low):
                return None
            if ask in ("steps", "deadline") or (ask == "who" and has_bb and not has_ws):
                return None
            if has_bb and not has_ws:
                ans = (
                    f"Up to **{_fmt_inr(broadband)}/month** for broadband reimbursement against a valid monthly ISP bill "
                    f"(Clause {c_allow})."
                )
            elif has_ws and not has_bb:
                ans = (
                    f"Up to **{_fmt_inr(workstation)}** once every **{ws_years} years** for an ergonomic workstation "
                    f"(desk, ergonomic chair, or monitor stand) for confirmed employees with prior reporting manager approval "
                    f"(Clause {c_allow})."
                )
            else:
                ans = (
                    f"Up to **{_fmt_inr(broadband)}/month** for broadband (with valid ISP bill) and a one-time "
                    f"**{_fmt_inr(workstation)}** ergonomic workstation allowance once every **{ws_years} years** "
                    f"(confirmed employees, prior reporting manager approval) (Clause {c_allow})."
                )
            return RuleMatch(rule_id="WFH-ALLOW", source_clause=c_allow, answer=ans)

        # Specific: Extended temporary remote or international remote
        is_intl = any(k in low for k in ("international", "abroad", "outside india", "overseas", "another country"))
        is_temp_rem = any(k in low for k in ("full remote", "fully remote", "temporary remote", "extended temporary", "work from anywhere", "wfa")) or (req_days is not None and req_days > temp_days)
        if is_intl or is_temp_rem:
            if is_intl and not is_temp_rem:
                if ask == "who":
                    ans = (
                        f"**HR and Information Security (InfoSec)** must provide prior written sign-off for international remote work "
                        f"due to tax and data-residency compliance (Clause {c_rem})."
                    )
                elif ask == "yes_no":
                    ans = (
                        f"No, international remote work is not permitted without prior written **HR and Information Security (InfoSec) sign-off** "
                        f"due to tax and data-residency compliance (Clause {c_rem})."
                    )
                else:
                    ans = (
                        f"International remote work is not permitted without prior written **HR and Information Security (InfoSec) sign-off** "
                        f"due to tax and data-residency compliance (Clause {c_rem})."
                    )
                return RuleMatch(rule_id="WFH-REMOTE", source_clause=c_rem, answer=ans)

            if ask == "who":
                ans = (
                    f"Your **reporting manager and Department Head** must approve temporary full remote work exceeding "
                    f"**{temp_days} consecutive working days**, requested at least **{adv_days} working days** in advance (Clause {c_rem})."
                )
            elif ask == "yes_no":
                ans = (
                    f"Yes, with prior **reporting manager and Department Head approval** requested at least **{adv_days} working days** "
                    f"in advance for temporary full remote work exceeding **{temp_days} consecutive working days** (Clause {c_rem})."
                )
            else:
                extra = (
                    f" Since **{req_days} days** exceeds {temp_days} consecutive working days, prior **reporting manager and Department Head approval** "
                    f"is required at least **{adv_days} working days** in advance."
                    if (req_days is not None and req_days > temp_days)
                    else ""
                )
                ans = (
                    f"Temporary full remote work exceeding **{temp_days} consecutive working days** requires prior "
                    f"**reporting manager and Department Head approval** at least **{adv_days} working days** in advance (Clause {c_rem}).{extra}"
                )
            return RuleMatch(rule_id="WFH-REMOTE", source_clause=c_rem, answer=ans)

        # Specific: Core office days / core hours / how many days WFH / hybrid eligibility
        if any(k in low for k in ("how many days", "core office", "core hours", "tuesday", "wednesday", "thursday", "working hours", "timing", "eligib", "per week", "days a week", "days per week")):
            if any(k in low for k in ("core hours", "working hours", "timing")) and "days" not in low:
                ans = (
                    f"**10:30 AM to 4:30 PM IST** are the core collaboration hours, maintaining **{work_hrs} working hours/day** "
                    f"(core office days: **Tuesday, Wednesday, and Thursday**) (Clause {c_elig})."
                )
            elif ask == "yes_no":
                ans = (
                    f"Yes — permanent employees who have completed probation may work from home up to **{wfh_days} days/week** "
                    f"with prior reporting manager approval (Clause {c_elig}; core office days are Tuesday–Thursday)."
                )
            else:
                ans = (
                    f"Up to **{wfh_days} days/week** of work from home for permanent employees who have completed probation, "
                    f"with prior reporting manager approval (Clause {c_elig}). Core office days are **Tuesday, Wednesday, and Thursday** "
                    f"(core hours **10:30 AM–4:30 PM IST**, **{work_hrs} working hours/day**)."
                )
            return RuleMatch(rule_id="WFH-ELIG", source_clause=c_elig, answer=ans)

        # General / Overview WFH query — NEVER dump full overview for specific who/steps/yes_no/deadline questions!
        if ask in ("overview", "general") and (_is_overview_query(low) or any(k in low for k in ("wfh", "work from home", "hybrid", "remote"))):
            ans = (
                f"Here is the **Work From Home / Hybrid Policy** summary:\n"
                f"- **Hybrid Eligibility & Core Days (Clause {c_elig}):** Up to **{wfh_days} days/week** WFH after probation (with manager approval); core office days **Tue–Thu**; core hours **10:30 AM–4:30 PM IST** ({work_hrs} hrs/day).\n"
                f"- **Home Office Allowances (Clause {c_allow}):** **{_fmt_inr(broadband)}/month** broadband (with ISP bill) + one-time **{_fmt_inr(workstation)}** ergonomic workstation allowance every **{ws_years} years**.\n"
                f"- **Extended / International Remote (Clause {c_rem}):** Full remote >{temp_days} working days needs **manager + Dept Head approval** ({adv_days} working days ahead); international remote requires written **HR + InfoSec** sign-off."
            )
            return RuleMatch(rule_id="WFH-OVERVIEW", source_clause=c_elig, answer=ans)

        return None

    # ------------------------------------------------------------------
    # 2. Workplace Conduct & POSH (posh)
    # ------------------------------------------------------------------
    def _eval_posh(self, low: str, chunks: list[dict[str, Any]], ask: str = "general", prev_blob: str = "") -> RuleMatch | None:
        blob = _joined(chunks)
        c_scope = _clause_for(chunks, "zero-tolerance", "P1.1")
        c_rep = _clause_for(chunks, "icc", "P1.2")
        c_time = _clause_for(chunks, "90 calendar", "P1.3")

        icc_email = _parse_str(blob, r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", "icc-confidential@company.com")
        file_months = _parse_int(blob, r"within\s+(\d+)\s+months?\s+of\s+the\s+incident", 3)
        ext_months = _parse_int(blob, r"extendable\s+by\s+(\d+)\s+months?", 3)
        ack_days = _parse_int(blob, r"acknowledges?\s+complaints?\s+within\s+(\d+)\s+working\s+days?", 3)
        inq_days = _parse_int(blob, r"completes?\s+(?:the\s+|formal\s+)?inquir(?:y|ies)\s+within\s+(\d+)\s+calendar\s+days?", 90)
        act_days = _parse_int(blob, r"(?:implements?\s+(?:recommended\s+)?action|action)\s+within\s+(\d+)\s+days?", 60)

        # Specific: Inquiry timeline / confidentiality / SLA
        if any(k in low for k in ("timeline", "how long", "90 days", "60 days", "acknowledge", "inquiry", "investigation", "confidential")):
            ans = (
                f"**{inq_days} calendar days** to complete the formal ICC inquiry (Clause {c_time}). "
                f"The ICC acknowledges complaints within **{ack_days} working days**, management implements recommended action "
                f"within **{act_days} days**, and all proceedings remain strictly confidential."
            )
            return RuleMatch(rule_id="POSH-TIMELINE", source_clause=c_time, answer=ans)

        # Specific: How to report / ICC email / complaint window / retaliation
        if any(k in low for k in ("report", "complain", "complaint", "icc", "email", "mail", "retaliat", "window", "deadline", "where to", "how to file")):
            if ask == "who":
                ans = (
                    f"The **Internal Complaints Committee (ICC)** receives POSH complaints at **{icc_email}** "
                    f"(Clause {c_rep}; file within **{file_months} months** of the incident, extendable by {ext_months} months for valid reasons; "
                    f"retaliation is strictly prohibited and is a terminable offense)."
                )
            else:
                ans = (
                    f"Submit a written complaint to the **Internal Complaints Committee (ICC)** at **{icc_email}** "
                    f"within **{file_months} months** of the incident (extendable by **{ext_months} months** for documented valid reasons) "
                    f"(Clause {c_rep}). Retaliation against any complainant or witness is strictly prohibited and is a **terminable offense**."
                )
            return RuleMatch(rule_id="POSH-REPORT", source_clause=c_rep, answer=ans)

        # Specific: Scope / who is covered / POSH Act
        if any(k in low for k in ("scope", "covered", "intern", "contractor", "visitor", "client", "offsite", "virtual", "2013", "zero tolerance", "zero-tolerance")):
            if re.search(r"\b(?:anonymous|interim\s+relief|false\s+complaint|malicious|appeal)\b", low):
                return None
            lead = "Yes — " if ask == "yes_no" else ""
            ans = (
                f"{lead}The company enforces a **zero-tolerance policy** against sexual harassment under the **POSH Act, 2013**, "
                f"covering all **employees, interns, contractors, clients, and visitors** across office premises, offsite travel, "
                f"company events, and virtual channels (Clause {c_scope})."
            )
            return RuleMatch(rule_id="POSH-SCOPE", source_clause=c_scope, answer=ans)

        # General / Overview POSH query
        if ask in ("overview", "general") and (_is_overview_query(low) or any(k in low for k in ("posh", "harassment", "icc"))):
            ans = (
                f"Here is the **Workplace Conduct & POSH Policy** summary:\n"
                f"- **Scope (Clause {c_scope}):** Zero tolerance under the **POSH Act, 2013** across office, travel, events, and virtual channels (employees, interns, contractors, clients, visitors).\n"
                f"- **Reporting (Clause {c_rep}):** Email **{icc_email}** within **{file_months} months** (+{ext_months} months for valid reasons); retaliation is a **terminable offense**.\n"
                f"- **Timelines (Clause {c_time}):** ICC acknowledges in **{ack_days} working days**, finishes inquiry in **{inq_days} calendar days**, and management acts within **{act_days} days** under strict confidentiality."
            )
            return RuleMatch(rule_id="POSH-OVERVIEW", source_clause=c_scope, answer=ans)

        return None

    # ------------------------------------------------------------------
    # 3. Code of Conduct, Ethics & Moonlighting (workplace_conduct)
    # ------------------------------------------------------------------
    def _eval_conduct(self, low: str, chunks: list[dict[str, Any]], ask: str = "general", prev_blob: str = "") -> RuleMatch | None:
        blob = _joined(chunks)
        c_moon = _clause_for(chunks, "moonlighting", "C1.1")
        c_gift = _clause_for(chunks, "gift", "C1.2")
        c_dress = _clause_for(chunks, "dress", "C1.3")

        gift_cap = _parse_int(blob, r"gifts?\s+up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 2500)
        m_amt = _AMT_RE.search(low)
        req_amt = int(float(m_amt.group(1).replace(",", ""))) if m_amt else None

        # Specific: Moonlighting / dual employment / freelance / side business / conflict of interest
        if any(k in low for k in ("moonlight", "dual employment", "second job", "side job", "side business", "freelanc", "consulting", "advisory", "teaching", "conflict of interest", "competitor")):
            if ask in ("steps", "deadline") or re.search(r"\b(?:political|stock\s+trading|insider|open\s+source|patent)\b", low):
                return None
            if ask == "who" or any(k in low for k in ("advisory", "teaching")):
                ans = (
                    f"**Department Head and HR** prior approval (with written disclosure) is required for external advisory roles, "
                    f"teaching, or personal business interests (Clause {c_moon}). Undisclosed dual employment or competitor consulting is strictly prohibited."
                )
            elif ask == "yes_no":
                ans = (
                    f"No, undisclosed dual employment, paid consulting, or moonlighting with competitors or during working hours "
                    f"is **strictly prohibited** (Clause {c_moon}). External advisory, teaching, or personal business roles require "
                    f"written disclosure and prior **Department Head and HR approval**."
                )
            else:
                ans = (
                    f"Undisclosed dual employment, paid consulting, or moonlighting with competitors or during working hours is **strictly prohibited** "
                    f"(Clause {c_moon}). External advisory roles, teaching, or personal business interests require written disclosure and prior **Department Head and HR approval**."
                )
            return RuleMatch(rule_id="COC-MOONLIGHT", source_clause=c_moon, answer=ans)

        # Specific: Gifts / bribes / hospitality / kickbacks (including follow-ups like "What if it costs Rs 5,000 instead?" or "who approves if it goes above the limit")
        is_gift = any(k in low for k in ("gift", "bribe", "kickback", "hospitality", "vendor gift", "client gift", "token", "hamper")) or (
            "gift" in prev_blob and (req_amt is not None or ask == "who")
        )
        if is_gift:
            if ask in ("deadline", "steps"):
                return None
            if ask == "who" and re.search(r"\b(?:above|over|exceed\w*|beyond|more\s+than|goes?\s+over|upar|zyada|jyada)\b", low):
                ans = (
                    f"No one approves keeping a gift above **{_fmt_inr(gift_cap)}** — corporate gifts exceeding **{_fmt_inr(gift_cap)}** "
                    f"must be **politely declined or surrendered to HR** (gifts up to {_fmt_inr(gift_cap)} require declaration to your reporting manager) "
                    f"(Clause {c_gift})."
                )
                return RuleMatch(rule_id="COC-GIFTS-OVER-WHO", source_clause=c_gift, answer=ans)
            if req_amt is not None:
                if req_amt <= gift_cap:
                    ans = (
                        f"Yes, a non-cash token gift of **{_fmt_inr(req_amt)}** may be accepted (within the **{_fmt_inr(gift_cap)}** corporate gift limit) "
                        f"provided you declare it to your reporting manager (Clause {c_gift}). Bribes and cash equivalents are strictly prohibited."
                    )
                else:
                    ans = (
                        f"No, a gift of **{_fmt_inr(req_amt)}** exceeds the **{_fmt_inr(gift_cap)}** corporate gift cap "
                        f"and must be politely declined or surrendered to HR (Clause {c_gift})."
                    )
                return RuleMatch(rule_id="COC-GIFTS", source_clause=c_gift, answer=ans)
            if ask == "yes_no" and any(k in low for k in ("bribe", "cash", "kickback")):
                ans = (
                    f"No, bribes and cash equivalents are strictly prohibited under zero tolerance (Clause {c_gift}). "
                    f"Only non-cash token gifts up to **{_fmt_inr(gift_cap)}** may be accepted if declared to your reporting manager."
                )
                return RuleMatch(rule_id="COC-GIFTS", source_clause=c_gift, answer=ans)
            ans = (
                f"Up to **{_fmt_inr(gift_cap)}** for non-cash token gifts if declared to your reporting manager (Clause {c_gift}). "
                f"Gifts above **{_fmt_inr(gift_cap)}** must be declined or surrendered to HR, and bribes/cash equivalents are strictly prohibited."
            )
            return RuleMatch(rule_id="COC-GIFTS", source_clause=c_gift, answer=ans)

        # Specific: Dress code / smoking / vaping / alcohol on premises
        if any(k in low for k in ("dress", "attire", "smart casual", "smart-casual", "formal", "smok", "vap", "etiquette", "office premises", "alcohol on")):
            if ask == "yes_no" and any(k in low for k in ("smok", "vap", "alcohol")):
                ans = f"No, smoking, vaping, and alcohol consumption on company premises are strictly prohibited (Clause {c_dress})."
            else:
                ans = (
                    f"Smart-casual attire is permitted daily in the office, while formal attire is required for external client meetings, "
                    f"board presentations, and regulatory visits (Clause {c_dress}). Smoking, vaping, and alcohol are prohibited on premises."
                )
            return RuleMatch(rule_id="COC-DRESS", source_clause=c_dress, answer=ans)

        # General / Overview Code of Conduct query
        if ask in ("overview", "general") and (_is_overview_query(low) or any(k in low for k in ("conduct", "ethics", "code of"))):
            ans = (
                f"Here is the **Code of Conduct, Ethics & Moonlighting Policy** summary:\n"
                f"- **Moonlighting & Conflicts (Clause {c_moon}):** Undisclosed dual employment/competitor consulting prohibited; external advisory/teaching/personal business needs written disclosure + **Dept Head & HR approval**.\n"
                f"- **Anti-Bribery & Gifts (Clause {c_gift}):** Zero tolerance for bribes; non-cash gifts up to **{_fmt_inr(gift_cap)}** allowed if declared to manager; above **{_fmt_inr(gift_cap)}** must be declined or surrendered to HR.\n"
                f"- **Dress Code & Etiquette (Clause {c_dress}):** Smart-casual in office; formal for client/board/regulatory meetings; smoking, vaping, and alcohol prohibited on premises."
            )
            return RuleMatch(rule_id="COC-OVERVIEW", source_clause=c_moon, answer=ans)

        return None

    # ------------------------------------------------------------------
    # 4. Relocation & Domestic Transfer (relocation)
    # ------------------------------------------------------------------
    def _eval_relocation(
        self,
        low: str,
        chunks: list[dict[str, Any]],
        ask: str = "general",
        prev_blob: str = "",
        default_grade: str | None = None,
    ) -> RuleMatch | None:
        blob = _joined(chunks)
        c_allow = _clause_for(chunks, "packing", "R1.1")
        c_temp = _clause_for(chunks, "temporary", "R1.2")
        c_claw = _clause_for(chunks, "clawback", "R1.3")

        min_km = _parse_int(blob, r"more\s+than\s+(\d+)\s*km", 100)
        caps = {
            "L1": _parse_int(blob, r"L1\s*(?:&|and)\s*L2\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 35000),
            "L2": _parse_int(blob, r"L1\s*(?:&|and)\s*L2\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 35000),
            "L3": _parse_int(blob, r"L3\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 60000),
            "L4": _parse_int(blob, r"L4\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 100000),
            "L5": _parse_int(blob, r"L5\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 150000),
        }
        temp_days = _parse_int(blob, r"up\s+to\s+(\d+)\s+calendar\s+days?\s+of\s+temporary", 14)
        claim_days = _parse_int(blob, r"within\s+(\d+)\s+calendar\s+days?\s+of\s+joining", 45)
        claw_months = _parse_int(blob, r"within\s+(\d+)\s+months?\s+of\s+relocation", 12)

        m_grade = _GRADE_RE.search(low)
        wants_all_grades = bool(re.search(r"\b(?:all\s+grades?|each\s+grade|every\s+grade|grade\s+caps?)\b", low))
        dg = (default_grade or "").strip().upper()
        grade = (
            m_grade.group(1).upper()
            if m_grade
            else (dg if (dg in caps and not wants_all_grades) else None)
        )
        m_amt = _AMT_RE.search(low)
        req_amt = int(float(m_amt.group(1).replace(",", ""))) if m_amt else None

        # Specific: Claim deadline / clawback / resignation after transfer
        has_claw = any(k in low for k in ("clawback", "claw back", "resign", "leave after", "12 months", "recovery", "f&f"))
        has_dln = any(k in low for k in ("45 days", "deadline", "submit", "submission", "joining", "new location"))
        if has_claw or has_dln:
            if has_claw and not has_dln:
                ans = (
                    f"**{claw_months} months** — voluntary resignation within **{claw_months} months** of relocation "
                    f"triggers **100% clawback** of reimbursed relocation expenses during Full & Final settlement (Clause {c_claw})."
                )
            elif has_dln and not has_claw:
                ans = (
                    f"Within **{claim_days} calendar days** of joining the new location, supported by valid GST invoices "
                    f"(Clause {c_claw})."
                )
            else:
                ans = (
                    f"Submit relocation claims within **{claim_days} calendar days** of joining (with GST invoices); "
                    f"voluntary resignation within **{claw_months} months** triggers **100% clawback** during Full & Final settlement "
                    f"(Clause {c_claw})."
                )
            return RuleMatch(rule_id="REL-CLAWBACK", source_clause=c_claw, answer=ans)

        # Specific: Temporary accommodation / hotel / family travel
        if any(k in low for k in ("temporary", "hotel", "accommodation", "14 days", "spouse", "family", "children", "dependent", "one-way", "air travel", "train")):
            # If user asks for a monetary total/maximum for temporary stay, pass to RAG + LLM
            # because calculating 14 days x grade hotel cap requires combining Clauses R1.2 and 3.1.
            if ask == "amount" or re.search(r"\b(?:how\s+much|most|max(?:imum)?|total|amount|rupees?|rs\.?|inr|₹)\b", low):
                return None
            ans = (
                f"Up to **{temp_days} calendar days** of temporary hotel accommodation at standard grade caps, "
                f"plus one-way economy air or AC train tickets for the **employee, spouse, and dependent children** (Clause {c_temp})."
            )
            return RuleMatch(rule_id="REL-TEMP", source_clause=c_temp, answer=ans)

        # Specific: Over-limit approver follow-up locked to relocation
        if (
            ask == "who"
            and re.search(r"\b(?:above|over|exceed\w*|beyond|more\s+than|over[- ]?cap|over[- ]?limit|goes?\s+over|upar|zyada|jyada)\b", low)
        ):
            cap_note = f" (up to **{_fmt_inr(caps[grade])}** for **{grade}**)" if grade else ""
            ans = (
                f"The relocation policy sets fixed grade allowance caps{cap_note} against GST invoices (Clause {c_allow}) "
                f"and does not specify an approver for claims exceeding the relocation limit — please contact **HR** for exception guidance."
            )
            return RuleMatch(rule_id="REL-OVER-WHO", source_clause=c_allow, answer=ans)

        # Specific: Grade cap / allowance / packing / moving / brokerage / distance
        if grade or any(k in low for k in ("allowance", "cap", "limit", "packing", "moving", "brokerage", "gst", "100 km", "how much", "budget")):
            if ask in ("who", "steps") or re.search(r"\b(?:international|abroad|overseas|vehicle|car\s+transport|pet|school|visa)\b", low):
                return None
            # Never answer a yes/no eligibility question about an unspecified/unlisted moving item with a cap table
            if ask == "yes_no" and req_amt is None and not re.search(r"\b(?:gst|100\s*km|packing|brokerage)\b", low):
                return None
            if grade:
                cap = caps[grade]
                extra = ""
                if req_amt is not None:
                    if req_amt <= cap:
                        extra = f" A claim of **{_fmt_inr(req_amt)}** is **within** the {grade} relocation cap."
                    else:
                        extra = f" A claim of **{_fmt_inr(req_amt)}** **exceeds** the {grade} cap by **{_fmt_inr(req_amt - cap)}** and requires exception approval."
                ans = (
                    f"Up to **{_fmt_inr(cap)}** for grade **{grade}** relocating more than **{min_km} km** "
                    f"(covers packing, moving, and house brokerage against valid GST invoices) "
                    f"(Clause {c_allow}).{extra}"
                )
            else:
                ans = (
                    f"Relocation allowance caps (> {min_km} km, against valid GST invoices — Clause {c_allow}): "
                    f"L1 & L2 **{_fmt_inr(caps['L1'])}**, L3 **{_fmt_inr(caps['L3'])}**, L4 **{_fmt_inr(caps['L4'])}**, L5 **{_fmt_inr(caps['L5'])}**."
                )
            return RuleMatch(rule_id="REL-ALLOW", source_clause=c_allow, answer=ans)

        # General / Overview Relocation query
        if ask in ("overview", "general") and (_is_overview_query(low) or any(k in low for k in ("relocat", "transfer"))):
            ans = (
                f"Here is the **Relocation & Domestic Transfer Policy** summary:\n"
                f"- **Allowance Caps (> {min_km} km, Clause {c_allow}):** L1/L2 **{_fmt_inr(caps['L1'])}**, L3 **{_fmt_inr(caps['L3'])}**, L4 **{_fmt_inr(caps['L4'])}**, L5 **{_fmt_inr(caps['L5'])}** (packing, moving, brokerage with GST invoices).\n"
                f"- **Temporary Stay & Family Travel (Clause {c_temp}):** Up to **{temp_days} calendar days** hotel + one-way economy air/AC train for employee, spouse, and dependent children.\n"
                f"- **Deadline & Clawback (Clause {c_claw}):** Submit within **{claim_days} calendar days**; voluntary resignation within **{claw_months} months** triggers **100% clawback**."
            )
            return RuleMatch(rule_id="REL-OVERVIEW", source_clause=c_allow, answer=ans)

        return None

    # ------------------------------------------------------------------
    # 5. Probation, Appraisal & Exit (probation_exit)
    # ------------------------------------------------------------------
    def _eval_probation_exit(self, low: str, chunks: list[dict[str, Any]], ask: str = "general", prev_blob: str = "") -> RuleMatch | None:
        blob = _joined(chunks)
        c_prob = _clause_for(chunks, "probation", "E1.1")
        c_app = _clause_for(chunks, "appraisal", "E1.2")
        c_exit = _clause_for(chunks, "full and final", "E1.3")

        prob_months = _parse_int(blob, r"(\d+)-month\s+probation", 6)
        prob_rev = _parse_int(blob, r"review\s+at\s+month\s+(\d+)", 5)
        prob_notice = _parse_int(blob, r"(\d+)\s+calendar\s+days?['’]?\s+written\s+notice", 15)
        pip_days = _parse_int(blob, r"(\d+)-day\s+Performance\s+Improvement\s+Plan", 60)
        exit_notice = _parse_int(blob, r"(\d+)-calendar-day\s+notice\s+period", 60)
        fnf_days = _parse_int(blob, r"within\s+(\d+)\s+calendar\s+days?\s+of\s+the\s+last\s+working\s+day", 30)

        # Specific: Appraisal / mid-year / increment / promotion / PIP
        if any(k in low for k in ("appraisal", "performance", "increment", "promotion", "mid-year", "mid year", "october", "april", "pip", "improvement plan", "underperform")):
            if ask in ("who", "steps") or re.search(r"\b(?:rating\s+scale|bell\s+curve|bonus|variable\s+pay|appeal)\b", low):
                return None
            if any(k in low for k in ("pip", "improvement plan", "underperform")) and "appraisal" not in low:
                ans = (
                    f"A **{pip_days}-day Performance Improvement Plan (PIP)** applies to employees rated below expectations "
                    f"(Clause {c_app})."
                )
            else:
                ans = (
                    f"Annual appraisals are conducted every **April** (April–March cycle) with a mandatory **October** mid-year review "
                    f"(Clause {c_app}). Increment/promotion requires at least **{prob_months} months** of service by March 31; "
                    f"below-expectation ratings trigger a **{pip_days}-day PIP**."
                )
            return RuleMatch(rule_id="PE-APPRAISAL", source_clause=c_app, answer=ans)

        # Specific: Buyout / early release (who approves or buyout terms)
        if any(k in low for k in ("buyout", "buy out", "early release")):
            if ask == "who":
                ans = (
                    f"**Department Head and HR** written approval is required for notice period buyout or early release "
                    f"(calculated at **basic daily salary** for unserved days) (Clause {c_exit})."
                )
            elif ask == "yes_no":
                ans = (
                    f"Yes, subject to written **Department Head and HR approval** — notice period buyout is calculated at "
                    f"**basic daily salary** for unserved days (Clause {c_exit})."
                )
            else:
                ans = (
                    f"Notice period buyout or early release requires written **Department Head and HR approval**, "
                    f"calculated at **basic daily salary** for unserved days (Clause {c_exit})."
                )
            return RuleMatch(rule_id="PE-EXIT", source_clause=c_exit, answer=ans)

        # Specific: Full & Final settlement / relieving / experience letter
        has_fnf = any(k in low for k in ("full and final", "f&f", "fnf", "settlement", "relieving", "experience letter", "handover", "offboard", "last working day"))
        if has_fnf and "notice period" not in low:
            if ask in ("who", "steps") or re.search(r"\b(?:garden\s+leave|exit\s+interview|checklist|gratuity|pf\s+transfer)\b", low):
                return None
            ans = (
                f"Within **{fnf_days} calendar days** of the last working day, Full & Final settlement, relieving letter, "
                f"and experience letter are issued after IT asset handover (Clause {c_exit})."
            )
            return RuleMatch(rule_id="PE-EXIT", source_clause=c_exit, answer=ans)

        # Specific: Confirmed notice period vs probation notice
        # Also resolve contrast follow-ups ("and after confirmation?") after a notice-period turn!
        is_confirmed_notice_followup = bool(
            "notice" in prev_blob
            and "probation" not in low
            and re.search(r"\b(?:after\s+confirm\w*|once\s+confirm\w*|post[- ]?confirm\w*|when\s+confirm\w*|confirmed)\b", low)
        )
        if (
            ("notice" in low and "probation" not in low)
            or (re.search(r"\b(?:resign\w*|serve|leaving)\b", low) and "probation" not in low)
            or is_confirmed_notice_followup
        ):
            extra_fnf = f" Full & Final settlement and exit letters are issued within **{fnf_days} calendar days** of the last working day." if has_fnf else ""
            ans = (
                f"**{exit_notice} calendar days** for confirmed employees (**{prob_notice} calendar days** during probation, Clause {c_prob}) "
                f"(Clause {c_exit}). Buyout or early release requires written **Department Head and HR approval**.{extra_fnf}"
            )
            return RuleMatch(rule_id="PE-EXIT", source_clause=c_exit, answer=ans)

        # Specific: Probation period / confirmation / probation notice
        if "probation" in low or (any(k in low for k in ("confirm", "confirmation")) and not re.search(r"\b(?:resign\w*|serve|leaving|notice)\b", low)):
            if ask in ("who", "steps") or re.search(r"\b(?:exten(?:d|sion)|early\s+confirmation)\b", low):
                return None
            if "notice" in low:
                ans = (
                    f"**{prob_notice} calendar days'** written notice applies during the **{prob_months}-month** probation period "
                    f"(confirmed employees serve **{exit_notice} calendar days**, Clause {c_exit}) (Clause {c_prob})."
                )
            else:
                ans = (
                    f"**{prob_months} months** for all new hires (Clause {c_prob}), with a manager confirmation review at **month {prob_rev}** "
                    f"and **{prob_notice} calendar days'** written notice during probation."
                )
            return RuleMatch(rule_id="PE-PROBATION", source_clause=c_prob, answer=ans)

        # General / Overview Probation, Appraisal & Exit query
        if ask in ("overview", "general") and (_is_overview_query(low) or any(k in low for k in ("resign", "separation", "exit"))):
            ans = (
                f"Here is the **Probation, Performance Appraisal & Exit Policy** summary:\n"
                f"- **Probation (Clause {c_prob}):** **{prob_months} months** (review at month {prob_rev}); **{prob_notice} calendar days'** notice during probation.\n"
                f"- **Appraisals & PIP (Clause {c_app}):** Annual cycle in **April** (mid-year in **October**); {prob_months} months' service by March 31 for increment/promotion; **{pip_days}-day PIP** for underperformance.\n"
                f"- **Notice & F&F (Clause {c_exit}):** **{exit_notice}-calendar-day** notice for confirmed staff (buyout needs **Dept Head + HR** approval at basic daily salary); F&F and letters within **{fnf_days} calendar days** of last working day."
            )
            return RuleMatch(rule_id="PE-OVERVIEW", source_clause=c_prob, answer=ans)

        return None
