"""Tier 0 Deterministic Leave Policy Rules Engine + Zero-LLM Dynamic Rule Parser.

Parses structured leave entitlements, notice thresholds, medical certificate rules,
carry-forward/encashment caps, parental leave, and notice-period restrictions directly
from the active Leave Policy chunks (so inline edits & new handbook uploads hot-update
Tier 0 leave math at ₹0.00 LLM cost!).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import config
from .rules import RuleMatch


class _BaseLeaveRule(BaseModel):
    model_config = ConfigDict(extra="ignore")


class CasualLeaveRule(_BaseLeaveRule):
    days_per_year: int = 8
    advance_notice_working_days: int = 2
    carry_forward: bool = False
    encashable: bool = False
    source_clause: str = "L2.1"


class SickLeaveRule(_BaseLeaveRule):
    days_per_year: int = 10
    med_cert_after_consecutive_days: int = 2
    carry_forward: bool = False
    encashable: bool = False
    source_clause: str = "L2.2"


class EarnedLeaveRule(_BaseLeaveRule):
    days_per_year: int = 18
    accrual_per_month: float = 1.5
    approval_min_days: int = 3
    advance_notice_working_days: int = 7
    approver: str = "reporting manager"
    carry_forward_max_days: int = 15
    max_accumulated_balance: int = 45
    source_clause: str = "L3.1"


class EncashmentRule(_BaseLeaveRule):
    min_balance_threshold_days: int = 30
    max_encash_days_per_year: int = 10
    casual_sick_encashable: bool = False
    source_clause: str = "L3.2"


class ParentalLeaveRule(_BaseLeaveRule):
    maternity_weeks: int = 26
    paternity_working_days: int = 10
    paternity_window_months: int = 6
    source_clause: str = "L4.1"


class NoticePeriodLeaveRule(_BaseLeaveRule):
    planned_leave_allowed: bool = False
    emergency_approvers: str = "department head and HR"
    source_clause: str = "L5.1"


class LeaveRuleSet(BaseModel):
    model_config = ConfigDict(extra="ignore")
    domain: str = "leave"
    policy_version: str = "1.0"
    reviewed_by: str = "auto-parsed"
    casual: CasualLeaveRule = Field(default_factory=CasualLeaveRule)
    sick: SickLeaveRule = Field(default_factory=SickLeaveRule)
    earned: EarnedLeaveRule = Field(default_factory=EarnedLeaveRule)
    encashment: EncashmentRule = Field(default_factory=EncashmentRule)
    parental: ParentalLeaveRule = Field(default_factory=ParentalLeaveRule)
    notice_period: NoticePeriodLeaveRule = Field(default_factory=NoticePeriodLeaveRule)


def parse_leave_rules_from_chunks(chunks: list[dict[str, Any]], version: str = "1.0") -> LeaveRuleSet:
    """Deterministically compile LeaveRuleSet from leave policy chunks (₹0.00 LLM cost)."""
    rs = LeaveRuleSet(policy_version=str(version), reviewed_by="auto-parsed")
    for ch in chunks:
        clause = str(ch.get("clause", "")).strip()
        title = (ch.get("title") or "").lower()
        text = ch.get("text") or ""
        low = f"{title} {text}".lower()

        if "casual" in title or ("casual leave" in low and "encash" not in title):
            rs.casual.source_clause = clause or rs.casual.source_clause
            m_days = re.search(r"(?:up\s+to\s+|receive\s+|entitled\s+to\s+)?(\d+)\s+(?:working\s+)?days?\s+of\s+casual", low)
            if m_days:
                rs.casual.days_per_year = int(m_days.group(1))
            m_not = re.search(r"(\d+)\s+working\s+days?['’]?\s+advance\s+notice", low)
            if m_not:
                rs.casual.advance_notice_working_days = int(m_not.group(1))
            rs.casual.carry_forward = not bool(re.search(r"does\s+not\s+carry\s+forward|no\s+carry\s+forward", low))
            rs.casual.encashable = not bool(re.search(r"cannot\s+be\s+encashed|not\s+encashable", low))

        if "sick" in title or ("sick leave" in low and "encash" not in title):
            rs.sick.source_clause = clause or rs.sick.source_clause
            m_days = re.search(r"(\d+)\s+days?\s+of\s+(?:paid\s+)?sick\s+leave", low)
            if m_days:
                rs.sick.days_per_year = int(m_days.group(1))
            m_cert = re.search(r"(?:more\s+than|exceeding|over)\s+(\d+)\s+consecutive\s+days?", low)
            if m_cert:
                rs.sick.med_cert_after_consecutive_days = int(m_cert.group(1))
            rs.sick.carry_forward = not bool(re.search(r"does\s+not\s+carry\s+forward|no\s+carry\s+forward", low))

        if "earned" in title or "privilege" in title or ("accrue" in low and "earned" in low):
            rs.earned.source_clause = clause or rs.earned.source_clause
            m_days = re.search(r"(\d+)\s+days?\s+of\s+earned", low)
            if m_days:
                rs.earned.days_per_year = int(m_days.group(1))
                rs.earned.accrual_per_month = round(rs.earned.days_per_year / 12.0, 2)
            m_acc = re.search(r"(\d+(?:\.\d+)?)\s+days?\s+per\s+month", low)
            if m_acc:
                rs.earned.accrual_per_month = float(m_acc.group(1))
            m_req = re.search(r"(\d+)\s+or\s+more\s+days?\s+require\s+(\d+)\s+working\s+days?['’]?\s+advance\s+notice", low)
            if m_req:
                rs.earned.approval_min_days = int(m_req.group(1))
                rs.earned.advance_notice_working_days = int(m_req.group(2))
            m_cf = re.search(r"up\s+to\s+(\d+)\s+unused\s+earned\s+leave\s+days?\s+may\s+be\s+carried\s+forward", low)
            if m_cf:
                rs.earned.carry_forward_max_days = int(m_cf.group(1))
            m_max = re.search(r"maximum\s+accumulated\s+balance\s+of\s+(\d+)\s+days?", low)
            if m_max:
                rs.earned.max_accumulated_balance = int(m_max.group(1))

        if "encash" in title or "encashed" in low:
            if "encash" in title:
                rs.encashment.source_clause = clause or rs.encashment.source_clause
            m_bal = re.search(r"above\s+(\d+)\s+days?", low)
            if m_bal:
                rs.encashment.min_balance_threshold_days = int(m_bal.group(1))
            m_maxe = re.search(r"maximum\s+of\s+(\d+)\s+days?\s+per\s+year", low)
            if m_maxe:
                rs.encashment.max_encash_days_per_year = int(m_maxe.group(1))

        if "maternity" in low or "paternity" in low:
            rs.parental.source_clause = clause or rs.parental.source_clause
            m_mat = re.search(r"(\d+)\s+weeks?\s+of\s+(?:paid\s+)?maternity", low)
            if m_mat:
                rs.parental.maternity_weeks = int(m_mat.group(1))
            m_pat = re.search(r"(\d+)\s+working\s+days?\s+of\s+(?:paid\s+)?paternity", low)
            if m_pat:
                rs.parental.paternity_working_days = int(m_pat.group(1))
            m_win = re.search(r"within\s+(\d+)\s+months?", low)
            if m_win:
                rs.parental.paternity_window_months = int(m_win.group(1))

        if "notice period" in low or "resignation" in low:
            rs.notice_period.source_clause = clause or rs.notice_period.source_clause
            rs.notice_period.planned_leave_allowed = not bool(re.search(r"not\s+permitted|prohibited|cannot\s+take", low))

    return rs


DAYS_NUM_RE = re.compile(
    r"\b(\d{1,3})\s*(?:working\s+|consecutive\s+|calendar\s+|earned\s+|privilege\s+|casual\s+|sick\s+|paid\s+|unused\s+|leave\s+){0,3}(?:days?|din|dino|leaves?|chutti(?:yan)?)\b"
    r"|\bbalance\s+(?:of\s+)?(\d{1,3})\b",
    re.I,
)


class LeaveRulesEngine:
    """Deterministic Tier 0 evaluator for Employee Leave Policy queries."""

    def __init__(
        self,
        version: str = "1.0",
        rules_path: Path | None = None,
        chunks: list[dict[str, Any]] | None = None,
        rule_set: LeaveRuleSet | None = None,
    ):
        self.domain = "leave"
        self.version = str(version)
        self.rules: LeaveRuleSet | None = rule_set
        if self.rules is None:
            self.reload(version, rules_path=rules_path, chunks=chunks)

    def reload(self, version: str, rules_path: Path | None = None, chunks: list[dict[str, Any]] | None = None):
        self.version = str(version)
        path = rules_path or (config.ROOT / "domains" / "leave" / f"rules_v{self.version}.json")
        if path.exists():
            self.rules = LeaveRuleSet.model_validate_json(path.read_text(encoding="utf-8"))
            return
        if chunks:
            self.rules = parse_leave_rules_from_chunks(chunks, version=self.version)
            return
        # Fallback: parse domains/leave/policy_v1.0.md if present
        md_p = config.ROOT / "domains" / "leave" / f"policy_v{self.version}.md"
        if not md_p.exists():
            md_p = config.ROOT / "domains" / "leave" / "policy_v1.0.md"
        if md_p.exists():
            from .ingest import parse_markdown_policy
            _, parsed = parse_markdown_policy(md_p.read_text(encoding="utf-8"))
            self.rules = parse_leave_rules_from_chunks(parsed, version=self.version)
        else:
            self.rules = LeaveRuleSet(policy_version=self.version)

    def evaluate(
        self,
        message: str,
        days_hint: int | None = None,
        ask_type: str = "general",
        recent_turns: list[dict[str, str]] | None = None,
    ) -> RuleMatch | None:
        if self.rules is None:
            return None
        low = (message or "").lower()
        r = self.rules
        ask = (ask_type or "general").lower()

        m_days = DAYS_NUM_RE.search(low)
        days = int(m_days.group(1) or m_days.group(2)) if m_days else days_hint

        # Skip multi-domain cross-policy questions (e.g., "claim hotel during approved leave") so RAG handles both
        if any(w in low for w in ("hotel", "flight", "meal", "reimburse", "claim expense", "conveyance", "cab")):
            return None
        # Pass exception/waiver/override/exemption questions outside Clause L5.1 (notice-period medical emergency)
        # to RAG + LLM / offline fallback so Tier 0 never borrows an unrelated leave rule.
        if re.search(r"\b(?:exceptions?|waivers?|waiv(?:e|ing|ed)|overrid(?:e|ing)|exempt(?:ion|s)?)\b", low) and not any(
            w in low for w in ("notice", "resign", "medical", "emergency")
        ):
            return None

        # Multi-turn subtopic continuity within `leave` using the last 4 turns
        prev_leave_turns = [t for t in (recent_turns or [])[-4:] if t.get("domain") == "leave"]
        prev_leave_user = prev_leave_turns[-1].get("user", "").lower() if prev_leave_turns else ""
        prev_leave_asst = prev_leave_turns[-1].get("assistant", "").lower() if prev_leave_turns else ""
        prev_leave_blob = f"{prev_leave_user} {prev_leave_asst}".strip()
        has_carry_phrase = bool(re.search(r"\bcarry\b.{0,18}\bforward\b|\bcarri(?:ed|es)\b.{0,18}\bforward\b|\bcarry[- ]?forward\b|\bcarryover\b", low))
        has_explicit_subtopic = any(
            w in low
            for w in (
                "notice period", "resignation", "resigned", "encash", "cash out",
                "maternity", "paternity", "parental", "casual", "sick", "medical",
                "doctor", "certificate", "illness", "bimaar", "bimar", "bimari", "beemar",
                "earned", "privilege",
            )
        ) or has_carry_phrase
        # Bare-number follow-up (e.g. "and for 4?", "what if it is 42 instead", "agar 35 ho toh?") after a leave turn
        if days is None and prev_leave_blob and not has_explicit_subtopic and not re.search(r"(?:rs\.?|inr|₹)", low):
            if (
                re.match(r"^\s*(?:and|so|what\s+if|how\s+about|what\s+about|make\s+it|for|aur|agar|toh|phir|sirf)\b", low)
                or "instead" in low
                or len(low.split()) <= 6
            ):
                cleaned_l = re.sub(r"\bl[1-5]\b|\btier[- ]?[123]\b|\b(?:not|instead\s+of|forget|nahi|nhi)\s+\d+\b", " ", low)
                bare_nums = re.findall(r"\b(\d{1,3})\b", cleaned_l)
                if len(bare_nums) == 1 and 1 <= int(bare_nums[0]) <= 120:
                    days = int(bare_nums[0])
        # Follow-up carry-forward question without naming leave type ("Can I carry them forward?")
        # inherits the leave type discussed in recent turns!
        followup_carry_casual = bool(has_carry_phrase and not any(w in low for w in ("casual", "sick", "earned", "privilege")) and "casual" in prev_leave_blob and "earned" not in prev_leave_blob)
        followup_carry_sick = bool(has_carry_phrase and not any(w in low for w in ("casual", "sick", "earned", "privilege")) and "sick" in prev_leave_blob and "earned" not in prev_leave_blob)
        followup_carry_earned = bool(has_carry_phrase and not any(w in low for w in ("casual", "sick", "earned", "privilege")) and not followup_carry_casual and not followup_carry_sick)
        # Follow-up balance update ONLY after a real encashment turn (never triggered merely because a
        # casual/sick leave reply noted "cannot be encashed"!)
        prev_was_encash = bool(
            any(w in prev_leave_user for w in ("encash", "cash out", "convert leave"))
            or (
                "encash" in prev_leave_asst
                and f"clause {r.encashment.source_clause.lower()}" in prev_leave_asst
            )
        )
        followup_encash = bool(
            days is not None
            and prev_was_encash
            and not any(w in low for w in ("casual", "sick", "medical", "doctor", "certificate", "illness", "maternity", "paternity", "notice"))
            and ("earned" in low or "balance" in low or not has_explicit_subtopic)
        )
        # Short duration follow-up after a sick/casual/earned leave turn (e.g. "aur 1 din ke liye?", "and for 4?")
        followup_sick = bool(
            days is not None
            and not has_explicit_subtopic
            and ("sick" in prev_leave_blob or "medical certificate" in prev_leave_blob)
        )
        followup_casual = bool(
            days is not None
            and not has_explicit_subtopic
            and not followup_sick
            and not followup_encash
            and ("casual" in prev_leave_user or f"clause {r.casual.source_clause.lower()}" in prev_leave_asst)
        )
        followup_earned = bool(
            days is not None
            and not has_explicit_subtopic
            and not followup_sick
            and not followup_encash
            and not followup_casual
            and ("earned" in prev_leave_user or "privilege" in prev_leave_user)
        )

        # Follow-up over-limit approver question ("who approves if it goes above the limit") stays on active leave subtopic
        if (
            ask == "who"
            and not has_explicit_subtopic
            and prev_leave_blob
            and re.search(r"\b(?:above|over|exceed\w*|beyond|more\s+than|over[- ]?limit|over[- ]?quota|goes?\s+over)\b", low)
        ):
            if "casual" in prev_leave_user or (f"clause {r.casual.source_clause.lower()}" in prev_leave_asst):
                return RuleMatch(
                    rule_id="L-CASUAL-OVER-WHO",
                    source_clause=r.casual.source_clause,
                    answer=(
                        f"The leave policy caps casual leave at **{r.casual.days_per_year} days/year** (Clause {r.casual.source_clause}) "
                        f"and does not specify an approver for exceeding the casual leave limit — please check earned leave eligibility or contact **HR**."
                    ),
                )
            if "sick" in prev_leave_user or (f"clause {r.sick.source_clause.lower()}" in prev_leave_asst):
                return RuleMatch(
                    rule_id="L-SICK-OVER-WHO",
                    source_clause=r.sick.source_clause,
                    answer=(
                        f"Paid sick leave is capped at **{r.sick.days_per_year} days/year** (medical certificate required beyond "
                        f"{r.sick.med_cert_after_consecutive_days} consecutive days — Clause {r.sick.source_clause}); "
                        f"the policy does not specify an approver for exceeding {r.sick.days_per_year} sick days, so please contact **HR**."
                    ),
                )
            if "earned" in prev_leave_blob or "encash" in prev_leave_blob:
                return RuleMatch(
                    rule_id="L-EARNED-OVER-WHO",
                    source_clause=r.earned.source_clause,
                    answer=(
                        f"Earned leave requests of **{r.earned.approval_min_days}+ days** require **{r.earned.approver} approval** "
                        f"(Clause {r.earned.source_clause}), while the policy does not specify an approver for exceeding the "
                        f"carry-forward ({r.earned.carry_forward_max_days}d), accumulation ({r.earned.max_accumulated_balance}d), "
                        f"or encashment ({r.encashment.max_encash_days_per_year}d) limits — please contact **HR**."
                    ),
                )

        # 1. Notice period / resignation leave
        if any(w in low for w in ("notice period", "resignation", "resigned", "serving notice")):
            if ask in ("steps", "amount") or re.search(r"\b(?:sick\s+leave|casual\s+leave|extend|extension)\b", low):
                return None
            np = r.notice_period
            if ask == "who":
                approver_lead = np.emergency_approvers[0].upper() + np.emergency_approvers[1:] if np.emergency_approvers else "Department head and HR"
                ans = (
                    f"{approver_lead} approval is required for documented medical emergency leave during the resignation notice period "
                    f"(Clause {np.source_clause}; planned earned leave is not permitted)."
                )
            elif ask == "yes_no":
                ans = (
                    f"No, planned earned leave is **not permitted** during the resignation notice period "
                    f"(Clause {np.source_clause}). Only documented medical emergencies are allowed, "
                    f"subject to **{np.emergency_approvers} approval**."
                )
            else:
                ans = (
                    f"Planned earned leave is **not permitted** during the resignation notice period "
                    f"(Clause {np.source_clause}). Only documented medical emergencies are allowed, "
                    f"subject to **{np.emergency_approvers} approval**."
                )
            return RuleMatch(rule_id="L-NOTICE", source_clause=np.source_clause, answer=ans)

        # 2. Leave encashment (including multi-turn balance updates!)
        if any(w in low for w in ("encash", "encashment", "cash out", "convert leave")) or followup_encash:
            if ask in ("who", "steps", "deadline") or re.search(r"\b(?:tax|taxable|tds|formula|when\s+is\s+it\s+paid)\b", low):
                return None
            enc = r.encashment
            # Direct yes/no when asking if casual or sick leave can be encashed
            if any(w in low for w in ("casual", "sick")) and "earned" not in low:
                ans = (
                    f"No, casual and sick leave cannot be encashed (Clause {enc.source_clause}). "
                    f"Only earned leave balances above **{enc.min_balance_threshold_days} days** at year-end may be encashed "
                    f"(up to **{enc.max_encash_days_per_year} days/year** at basic daily salary)."
                )
                return RuleMatch(rule_id="L-ENCASH", source_clause=enc.source_clause, answer=ans)
            if days is not None:
                if days <= enc.min_balance_threshold_days:
                    lead = f"No — 0 days are eligible with a {days}-day balance" if ask == "yes_no" else f"**0 days** can be encashed with a balance of {days} days"
                    ans = (
                        f"{lead} (at or below the **{enc.min_balance_threshold_days}-day** threshold) "
                        f"(Clause {enc.source_clause}). Earned leave above {enc.min_balance_threshold_days} days at year-end "
                        f"may be encashed up to **{enc.max_encash_days_per_year} days/year**; casual and sick leave cannot be encashed."
                    )
                else:
                    eligible = min(days - enc.min_balance_threshold_days, enc.max_encash_days_per_year)
                    lead = f"Yes, up to **{eligible} days**" if ask == "yes_no" else f"Up to **{eligible} days** can be encashed"
                    ans = (
                        f"{lead} with a {days}-day earned leave balance (Clause {enc.source_clause}; "
                        f"balances above **{enc.min_balance_threshold_days} days** at year-end are encashable at basic daily salary, "
                        f"capped at **{enc.max_encash_days_per_year} days/year**)."
                    )
                return RuleMatch(rule_id="L-ENCASH", source_clause=enc.source_clause, answer=ans)
            ans = (
                f"Up to **{enc.max_encash_days_per_year} days/year** of earned leave (for balances above **{enc.min_balance_threshold_days} days** at year-end) "
                f"may be encashed at basic daily salary (Clause {enc.source_clause}). Casual and sick leave cannot be encashed."
            )
            return RuleMatch(rule_id="L-ENCASH", source_clause=enc.source_clause, answer=ans)

        # 3. Maternity / Paternity leave
        if any(w in low for w in ("maternity", "paternity", "parental", "newborn", "baby", "childbirth")):
            if ask in ("who", "steps") or re.search(r"\b(?:adopt|adoption|miscarriage|surrogacy|document|proof|certificate|third\s+child|twins)\b", low):
                return None
            # Timeframe-bound eligibility checks (e.g. "born 8 months ago, can I still take it?") -> pass to LLM
            if ask == "yes_no" and re.search(r"\b\d+\s*(?:months?|weeks?|years?)\b", low):
                return None
            par = r.parental
            if "maternity" in low and "paternity" not in low:
                ans = f"**{par.maternity_weeks} weeks** of paid maternity leave for eligible female employees per statutory guidelines (Clause {par.source_clause})."
            elif "paternity" in low and "maternity" not in low:
                ans = (
                    f"**{par.paternity_working_days} working days** of paid paternity leave for eligible male employees, "
                    f"to be availed within **{par.paternity_window_months} months** of the child's birth (Clause {par.source_clause})."
                )
            else:
                ans = (
                    f"**{par.maternity_weeks} weeks** paid maternity leave (eligible female employees) and "
                    f"**{par.paternity_working_days} working days** paid paternity leave (eligible male employees, within {par.paternity_window_months} months of birth) "
                    f"(Clause {par.source_clause})."
                )
            return RuleMatch(rule_id="L-PARENTAL", source_clause=par.source_clause, answer=ans)

        # 4. Casual leave (Clause L2.1 has NO over-quota exception clause — never invent an approver!)
        if any(w in low for w in ("casual leave", "casual", "cl ", " cl?", " cl.")) or followup_carry_casual or followup_casual:
            if ask in ("who", "steps") or re.search(r"\b(?:half[- ]?day|sandwich|weekend|holiday|probation|portal|unpaid|used|already\s+(?:took|taken|used)|left|remaining|balance)\b", low):
                return None
            c = r.casual
            cf = "carries forward" if c.carry_forward else "does not carry forward and cannot be encashed"
            if ask == "yes_no" and (has_carry_phrase or any(w in low for w in ("carry", "forward", "carryover", "encash"))):
                lead = "Yes" if c.carry_forward else "No"
                ans = (
                    f"{lead}, unused casual leave {cf} (Clause {c.source_clause}). "
                    f"Employees receive up to **{c.days_per_year} days** of casual leave per calendar year."
                )
                return RuleMatch(rule_id="L-CASUAL", source_clause=c.source_clause, answer=ans)
            extra = ""
            if days is not None and days > c.days_per_year:
                excess = days - c.days_per_year
                extra = (
                    f" A **{days}-day** request exceeds the annual casual leave limit of **{c.days_per_year} days** "
                    f"by **{excess} days**; the policy does not provide an over-quota casual leave exception "
                    f"(you may check earned leave eligibility or speak with HR)."
                )
            if ask == "yes_no" and days is not None and days > c.days_per_year:
                ans = (
                    f"No, a **{days}-day** request exceeds the annual casual leave limit of **{c.days_per_year} days** "
                    f"(Clause {c.source_clause}). The policy does not provide an over-quota casual leave exception; "
                    f"check earned leave eligibility or speak with HR."
                )
                return RuleMatch(rule_id="L-CASUAL", source_clause=c.source_clause, answer=ans)
            ans = (
                f"Up to **{c.days_per_year} days** of casual leave per calendar year (Clause {c.source_clause}). "
                f"Requests need **{c.advance_notice_working_days} working days' advance notice** "
                f"(except emergencies); unused casual leave {cf}.{extra}"
            )
            return RuleMatch(rule_id="L-CASUAL", source_clause=c.source_clause, answer=ans)

        # 5. Sick leave / medical certificate (Clause L2.2 has NO over-quota exception clause)
        if (
            re.search(r"\b(?:sick(?:\s+leave)?|medical\s+(?:certificate|leave)|doctor'?s?\s+certificate|illness|bimaar|bimar|bimari|beemar)\b", low)
            or followup_sick
            or followup_carry_sick
        ):
            if ask in ("who", "steps") or re.search(r"\b(?:hospital|family|dependent|upload|portal|unpaid|sandwich)\b", low):
                return None
            s = r.sick
            cf = "carries forward" if s.carry_forward else "does not carry forward and cannot be encashed"
            asking_cert = bool(
                any(w in low for w in ("certificate", "medical", "doctor"))
                or followup_sick
                or (ask == "yes_no" and days is not None and days <= s.days_per_year)
            )
            if ask == "yes_no" and (has_carry_phrase or any(w in low for w in ("carry", "forward", "encash", "cash in", "cash out", "paid out"))):
                lead = "Yes" if s.carry_forward else "No"
                ans = (
                    f"{lead}, unused sick leave {cf} (Clause {s.source_clause}). "
                    f"Employees receive **{s.days_per_year} days** of paid sick leave per calendar year."
                )
                return RuleMatch(rule_id="L-SICK", source_clause=s.source_clause, answer=ans)
            if asking_cert and (ask == "yes_no" or "certificate" in low or followup_sick):
                if days is not None:
                    if days > s.med_cert_after_consecutive_days:
                        ans = (
                            f"Yes, a **registered medical practitioner's certificate is required** for **{days} days** of sick leave "
                            f"(exceeding {s.med_cert_after_consecutive_days} consecutive days; annual paid sick leave limit is **{s.days_per_year} days/year**) "
                            f"(Clause {s.source_clause})."
                        )
                    else:
                        ans = (
                            f"No — no medical certificate is required for **{days} {'day' if days == 1 else 'days'}** of sick leave "
                            f"(required only beyond {s.med_cert_after_consecutive_days} consecutive days; annual paid sick leave limit is **{s.days_per_year} days/year**) "
                            f"(Clause {s.source_clause})."
                        )
                else:
                    ans = (
                        f"It depends on duration — yes if sick leave exceeds **{s.med_cert_after_consecutive_days} consecutive days**, "
                        f"otherwise no medical certificate is required (Clause {s.source_clause})."
                    )
                if days is not None and days > s.days_per_year:
                    excess = days - s.days_per_year
                    ans += (
                        f" Note: **{days} days** exceeds the annual **{s.days_per_year}-day** paid sick leave limit "
                        f"by **{excess} days**; please check with HR."
                    )
                return RuleMatch(rule_id="L-SICK", source_clause=s.source_clause, answer=ans)

            cert_note = f"Sick leave over **{s.med_cert_after_consecutive_days} consecutive days** requires a registered medical practitioner's certificate."
            if days is not None:
                if days > s.med_cert_after_consecutive_days:
                    cert_note = (
                        f"For **{days} days** of sick leave (over {s.med_cert_after_consecutive_days} consecutive days), "
                        f"a **registered medical practitioner's certificate is required**."
                    )
                else:
                    cert_note = (
                        f"For **{days} {'day' if days == 1 else 'days'}** of sick leave (within {s.med_cert_after_consecutive_days} consecutive days), "
                        f"no medical certificate is required."
                    )
            over_note = ""
            if days is not None and days > s.days_per_year:
                excess = days - s.days_per_year
                over_note = (
                    f" A **{days}-day** request exceeds the annual paid sick leave limit of **{s.days_per_year} days** "
                    f"by **{excess} days**; the policy does not specify a paid over-quota exception, so please check with HR."
                )
            ans = (
                f"**{s.days_per_year} days** of paid sick leave per calendar year (Clause {s.source_clause}). "
                f"{cert_note}{over_note} Unused sick leave {cf}."
            )
            return RuleMatch(rule_id="L-SICK", source_clause=s.source_clause, answer=ans)

        # 6. Earned / Privilege leave / carry-forward
        if any(w in low for w in ("earned leave", "privilege leave", "annual leave", "carry forward", "carry-forward", "carryover", "el ", " pl ")) or followup_carry_earned or followup_earned:
            if ask == "steps" or re.search(r"\b(?:probation|unpaid|lop|loss\s+of\s+pay|portal|sandwich)\b", low):
                return None
            e = r.earned
            if ask == "yes_no" and (has_carry_phrase or any(w in low for w in ("carry", "forward", "carryover"))):
                ans = (
                    f"Yes, up to **{e.carry_forward_max_days} unused earned leave days** may be carried forward per year "
                    f"(maximum accumulated balance **{e.max_accumulated_balance} days**) (Clause {e.source_clause})."
                )
                return RuleMatch(rule_id="L-EARNED", source_clause=e.source_clause, answer=ans)
            if ask == "who":
                approver_lead = e.approver[0].upper() + e.approver[1:] if e.approver else "Reporting manager"
                ans = (
                    f"{approver_lead} approval is required for earned leave requests of **{e.approval_min_days} or more days** "
                    f"(with {e.advance_notice_working_days} working days' advance notice) (Clause {e.source_clause})."
                )
                return RuleMatch(rule_id="L-EARNED", source_clause=e.source_clause, answer=ans)
            extra = ""
            if days is not None:
                if days > e.days_per_year:
                    extra = (
                        f" A **{days}-day** request exceeds the standard annual accrual of {e.days_per_year} days "
                        f"(check your accumulated balance up to {e.max_accumulated_balance} days or speak with HR)."
                    )
                elif days >= e.approval_min_days:
                    extra = (
                        f" A **{days}-day** earned leave request requires **{e.advance_notice_working_days} working days' advance notice** "
                        f"and **{e.approver} approval**."
                    )
                else:
                    extra = f" A {days}-day request is below the {e.approval_min_days}-day advance-notice threshold."
            ans = (
                f"**{e.days_per_year} days** of earned leave per year ({e.accrual_per_month:g} days/month) "
                f"(Clause {e.source_clause}). Requests of **{e.approval_min_days}+ days** need {e.advance_notice_working_days} working days' notice "
                f"and **{e.approver} approval**. Up to **{e.carry_forward_max_days} days** carry forward per year "
                f"(max balance **{e.max_accumulated_balance} days**).{extra}"
            )
            return RuleMatch(rule_id="L-EARNED", source_clause=e.source_clause, answer=ans)

        # 7. General leave overview ("what leave types / how many leaves do I get?")
        # Never fire for a specific uncovered leave type (e.g. sabbatical leave, bereavement leave, adoption leave)!
        _generic_leave_mods = {
            "all", "our", "the", "my", "any", "your", "their", "paid", "annual", "company",
            "employee", "employees", "total", "remaining", "unused", "more", "extra", "types",
            "many", "much", "take", "need", "get", "apply", "for", "of", "about", "what",
            "how", "this", "that", "days", "day", "working", "calendar", "consecutive",
            "casual", "sick", "earned", "privilege", "maternity", "paternity", "parental",
            "medical", "emergency", "planned", "new", "next",
        }
        named_leave_mods = [m for m in re.findall(r"\b([a-z]{3,})\s+leaves?\b", low) if m not in _generic_leave_mods]
        if named_leave_mods:
            return None
        if re.search(r"\b(?:all\s+leaves?|leave\s+(?:types|entitlements?|quota|policy|allowance)|how\s+many\s+leaves?)\b", low):
            ans = (
                f"Annual paid leave entitlements (Clauses {r.casual.source_clause}–{r.parental.source_clause}):\n"
                f"- **Casual Leave:** {r.casual.days_per_year} days/year ({r.casual.advance_notice_working_days} working days notice; no carry-forward)\n"
                f"- **Sick Leave:** {r.sick.days_per_year} days/year (medical certificate if >{r.sick.med_cert_after_consecutive_days} consecutive days)\n"
                f"- **Earned Leave:** {r.earned.days_per_year} days/year (carry forward up to {r.earned.carry_forward_max_days} days; max {r.earned.max_accumulated_balance})\n"
                f"- **Parental Leave:** {r.parental.maternity_weeks} weeks maternity / {r.parental.paternity_working_days} working days paternity"
            )
            return RuleMatch(rule_id="L-OVERVIEW", source_clause=r.casual.source_clause, answer=ans)

        return None


def save_leave_rules(rule_set: LeaveRuleSet, out_dir: Path | None = None) -> Path:
    base = out_dir or (config.ROOT / "domains" / "leave")
    base.mkdir(parents=True, exist_ok=True)
    p = base / f"rules_v{rule_set.policy_version}.json"
    p.write_text(rule_set.model_dump_json(indent=2), encoding="utf-8")
    return p
