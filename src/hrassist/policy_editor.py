"""Live Inline Policy Editor, Surgical Delta Patching, Audit Log & 1-Click Rollback (Round 3 P0 #2).

Supports BOTH editing modes right in the Admin UI without re-uploading a full PDF:
  Mode A: Structured Rule Table Editor (Reimbursement caps + Leave entitlements) at ₹0.00 LLM cost.
  Mode B: Clause-Level Inline Text Editor with surgical single-chunk re-embedding.
Every edit bumps a minor version (1.0 -> 1.0.1), invalidates only affected domain cache,
logs an audit diff, and saves a restorable snapshot for 1-click rollback.
"""
from __future__ import annotations

import copy
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .handbook import policy_label
from .leave_rules import LeaveRuleSet, parse_leave_rules_from_chunks
from .rules import (
    AdvanceRule,
    AirTravelRule,
    ConveyanceRule,
    DeadlineRule,
    EntertainmentRule,
    HotelLimitRule,
    LONG_STAY_RE,
    LongStayRule,
    MealLimitRule,
    PaymentRule,
    ReimbursementRuleSet,
    TrainCarRule,
)


def bump_minor_version(version: str) -> str:
    """1.0 -> 1.0.1, 1.0.1 -> 1.0.2, 1.1 -> 1.1.1."""
    parts = [p for p in str(version or "1.0").strip().lstrip("v").split(".") if p]
    if not parts:
        return "1.0.1"
    if len(parts) == 1:
        return f"{parts[0]}.0.1"
    if len(parts) == 2:
        return f"{parts[0]}.{parts[1]}.1"
    try:
        parts[-1] = str(int(parts[-1]) + 1)
    except ValueError:
        parts.append("1")
    return ".".join(parts)


def sync_reimbursement_chunk_from_rules(chunks: list[dict[str, Any]], rules: ReimbursementRuleSet) -> list[str]:
    """Keep matching clause text in sync after a structured Reimbursement rule edit so RAG & Tier 0 agree."""
    touched: list[str] = []
    # Rebuild Clause 3.1 hotel limits text cleanly if hotel_limits present
    by_grade: dict[str, dict[str, int]] = {}
    hotel_clause = "3.1"
    for h in rules.hotel_limits:
        by_grade.setdefault(h.grade.upper(), {})[h.city_tier] = h.limit_per_night
        hotel_clause = h.source_clause

    meal_clause = "4.1"
    meals_by_grade: dict[str, tuple[int, int]] = {}
    for m in rules.meal_limits_metro:
        meals_by_grade[m.grade.upper()] = (m.metro_daily, m.non_metro_pct)
        meal_clause = m.source_clause

    for ch in chunks:
        cid = str(ch.get("clause", ""))
        if cid == hotel_clause and by_grade:
            lines = ["Maximum reimbursable hotel tariff per night (inclusive of GST and taxes):"]
            for g in sorted(by_grade.keys()):
                caps = by_grade[g]
                lines.append(
                    f"- {g}: Metro Rs {caps.get('metro', 0):,} | Tier-2 Rs {caps.get('tier2', 0):,} | Other Rs {caps.get('other', 0):,}"
                )
            ls_days = rules.long_stay.max_consecutive_nights_without_approval if rules.long_stay else 10
            ls_apr = rules.long_stay.approver if rules.long_stay else "department head"
            lines.append(
                f"Hotel stays exceeding {ls_days} consecutive nights require prior {ls_apr} approval. "
                "Excess above the grade cap is borne by the employee."
            )
            ch["text"] = "\n".join(lines)
            touched.append(cid)
        elif cid == meal_clause and meals_by_grade:
            parts = [f"{g} Rs {vals[0]:,}" for g, vals in sorted(meals_by_grade.items())]
            pct = next(iter(meals_by_grade.values()))[1]
            ch["text"] = (
                f"Daily per-diem meal cap in Metro cities: {', '.join(parts)}. "
                f"Non-Metro (Tier-2 and Other) meal allowance is {pct}% of the Metro cap. "
                "Alcohol is never reimbursed. Complimentary meals provided by the hotel or client cannot be claimed."
            )
            touched.append(cid)
        elif rules.train_and_car and cid == rules.train_and_car.source_clause and rules.train_and_car.personal_car_per_km:
            tc = rules.train_and_car
            ch["text"] = re.sub(
                r"Rs\s*[\d,]+\s*per\s*km",
                f"Rs {tc.personal_car_per_km:,} per km",
                ch.get("text", ""),
                flags=re.I,
            )
            touched.append(cid)
        elif rules.deadlines and cid == rules.deadlines.source_clause:
            dl = rules.deadlines
            ch["text"] = (
                f"All expense claims must be submitted within {dl.standard_days} calendar days of trip completion. "
                f"Late claims between {dl.standard_days + 1} and {dl.extended_max_days or dl.standard_days * 2} days require "
                f"{dl.extended_approver} approval with written justification. "
                f"Claims older than {dl.extended_max_days or dl.standard_days * 2} days are forfeited."
            )
            touched.append(cid)
        elif rules.payment and cid == rules.payment.source_clause:
            ch["text"] = (
                f"Approved expense claims are credited to the employee's registered salary bank account "
                f"within {rules.payment.working_days} working days of final approval."
            )
            touched.append(cid)
    return touched


def sync_leave_chunk_from_rules(chunks: list[dict[str, Any]], rules: LeaveRuleSet) -> list[str]:
    """Keep Leave Policy clause text in sync after a structured Leave rule edit."""
    touched: list[str] = []
    for ch in chunks:
        cid = str(ch.get("clause", ""))
        if cid == rules.casual.source_clause:
            c = rules.casual
            cf = "carries forward to the next year" if c.carry_forward else "does not carry forward to the next year"
            enc = "can be encashed" if c.encashable else "cannot be encashed"
            ch["text"] = (
                f"Employees may take up to {c.days_per_year} days of casual leave per calendar year. "
                f"Requests require {c.advance_notice_working_days} working days' advance notice except in emergencies. "
                f"Unused casual leave {cf} and {enc}."
            )
            touched.append(cid)
        elif cid == rules.sick.source_clause:
            s = rules.sick
            cf = "carries forward" if s.carry_forward else "does not carry forward and cannot be encashed"
            ch["text"] = (
                f"Employees receive {s.days_per_year} days of paid sick leave per calendar year. "
                f"Sick leave lasting more than {s.med_cert_after_consecutive_days} consecutive days requires a registered medical practitioner's certificate. "
                f"Unused sick leave {cf}."
            )
            touched.append(cid)
        elif cid == rules.earned.source_clause:
            e = rules.earned
            ch["text"] = (
                f"Permanent employees accrue {e.days_per_year} days of earned (privilege) leave per year ({e.accrual_per_month:g} days per month). "
                f"Requests of {e.approval_min_days} or more days require {e.advance_notice_working_days} working days' advance notice and {e.approver} approval. "
                f"Up to {e.carry_forward_max_days} unused earned leave days may be carried forward into the next calendar year, with a maximum accumulated balance of {e.max_accumulated_balance} days."
            )
            touched.append(cid)
        elif cid == rules.encashment.source_clause:
            en = rules.encashment
            ch["text"] = (
                f"Earned leave balances above {en.min_balance_threshold_days} days at year-end may be encashed at basic daily salary, "
                f"up to a maximum of {en.max_encash_days_per_year} days per year. Casual and sick leave cannot be encashed."
            )
            touched.append(cid)
        elif cid == rules.parental.source_clause:
            p = rules.parental
            ch["text"] = (
                f"Eligible female employees receive {p.maternity_weeks} weeks of paid maternity leave as per statutory guidelines. "
                f"Eligible male employees receive {p.paternity_working_days} working days of paid paternity leave, "
                f"to be availed within {p.paternity_window_months} months of the child's birth."
            )
            touched.append(cid)
    return touched


class PolicyHistoryStore:
    """Stores lightweight policy snapshots & audit diffs for 1-click rollback.
    Backed by Neon Postgres (`heyhr_policy_snapshots`, `heyhr_policy_audit`) when `db_store` is attached,
    falling back seamlessly to in-memory / JSON for isolated unit tests.
    """

    def __init__(self, persist_path: Path | None = None, db_store: Any = None, *, force_db: bool = False):
        self.persist_path = persist_path
        self.db_store = db_store
        self._force_db = force_db
        self.snapshots: list[dict[str, Any]] = []
        self.audit_log: list[dict[str, Any]] = []
        self._load()

    def _use_db(self) -> bool:
        if os.environ.get("PYTEST_CURRENT_TEST") and not self._force_db:
            return False
        return self.db_store is not None and (self._force_db or self.persist_path is not None)

    def _load(self):
        if self.persist_path and self.persist_path.exists():
            try:
                data = json.loads(self.persist_path.read_text(encoding="utf-8"))
                self.snapshots = data.get("snapshots", [])[-20:]
                self.audit_log = data.get("audit_log", [])[-50:]
            except Exception:
                pass

    def _save(self):
        if self.persist_path:
            try:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                self.persist_path.write_text(
                    json.dumps({"snapshots": self.snapshots[-20:], "audit_log": self.audit_log[-50:]}, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def record_snapshot(
        self,
        *,
        domain: str,
        version_before: str,
        version_after: str,
        action: str,
        target: str,
        summary: str,
        old_value: Any,
        new_value: Any,
        state_snapshot: dict[str, Any],
        patch_cost_inr: float = 0.0,
    ) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        snap_id = f"snap-{uuid.uuid4().hex[:8]}"
        audit_id = f"aud-{uuid.uuid4().hex[:8]}"
        lbl = policy_label(domain)
        snap = {
            "snapshot_id": snap_id,
            "domain": domain,
            "version": version_before,
            "version_after": version_after,
            "action": action,
            "summary": summary,
            "ts": ts,
            "state": copy.deepcopy(state_snapshot),
        }
        entry = {
            "audit_id": audit_id,
            "snapshot_id": snap_id,
            "domain": domain,
            "label": lbl,
            "version_before": version_before,
            "version_after": version_after,
            "action": action,
            "target": target,
            "summary": summary,
            "old_value": old_value,
            "new_value": new_value,
            "patch_cost_inr": round(float(patch_cost_inr), 6),
            "ts": ts,
        }
        if self._use_db():
            self.db_store.save_policy_snapshot_and_audit(
                snapshot_id=snap_id,
                audit_id=audit_id,
                domain=domain,
                label=lbl,
                version_before=version_before,
                version_after=version_after,
                action=action,
                target=target,
                summary=summary,
                old_value=old_value,
                new_value=new_value,
                state_snapshot=state_snapshot,
                patch_cost_inr=patch_cost_inr,
                ts=ts,
            )
            return entry

        self.snapshots.append(snap)
        self.snapshots = self.snapshots[-20:]
        self.audit_log.insert(0, entry)
        self.audit_log = self.audit_log[:50]
        self._save()
        return entry

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        if self._use_db():
            return self.db_store.get_policy_snapshot(snapshot_id)
        for s in self.snapshots:
            if s["snapshot_id"] == snapshot_id:
                return copy.deepcopy(s)
        return None

    def list_audit(self, limit: int = 25) -> list[dict[str, Any]]:
        if self._use_db():
            return self.db_store.list_policy_audit(limit=limit)
        return self.audit_log[:limit]


def apply_reimbursement_rule_patch(
    rules: ReimbursementRuleSet,
    patch: dict[str, Any],
) -> tuple[ReimbursementRuleSet, dict[str, Any], dict[str, Any], str]:
    """Apply a structured field edit to ReimbursementRuleSet and return (updated, old_val, new_val, summary)."""
    updated = rules.model_copy(deep=True)
    kind = str(patch.get("kind") or "").lower()

    if kind == "hotel":
        grade = str(patch["grade"]).upper()
        tier = str(patch["city_tier"]).lower()
        new_cap = int(patch["limit_per_night"])
        old_cap = None
        for r in updated.hotel_limits:
            if r.grade.upper() == grade and r.city_tier == tier:
                old_cap = r.limit_per_night
                r.limit_per_night = new_cap
                break
        if old_cap is None:
            raise ValueError(f"No hotel rule found for grade={grade}, city_tier={tier}")
        updated.reviewed_by = "admin (inline edit)"
        return updated, {"limit_per_night": old_cap}, {"limit_per_night": new_cap}, f"{grade} {tier} hotel cap: Rs {old_cap:,} -> Rs {new_cap:,}/night"

    if kind == "meal":
        grade = str(patch["grade"]).upper()
        new_daily = int(patch["metro_daily"])
        new_pct = int(patch.get("non_metro_pct", 75))
        old_val = None
        for r in updated.meal_limits_metro:
            if r.grade.upper() == grade:
                old_val = {"metro_daily": r.metro_daily, "non_metro_pct": r.non_metro_pct}
                r.metro_daily = new_daily
                r.non_metro_pct = new_pct
                break
        if old_val is None:
            raise ValueError(f"No meal rule found for grade={grade}")
        updated.reviewed_by = "admin (inline edit)"
        return (
            updated,
            old_val,
            {"metro_daily": new_daily, "non_metro_pct": new_pct},
            f"{grade} Metro meal cap: Rs {old_val['metro_daily']:,} -> Rs {new_daily:,}/day ({new_pct}% non-metro)",
        )

    if kind == "personal_car" and updated.train_and_car:
        old_km = updated.train_and_car.personal_car_per_km
        new_km = int(patch["personal_car_per_km"])
        updated.train_and_car.personal_car_per_km = new_km
        updated.reviewed_by = "admin (inline edit)"
        return updated, {"personal_car_per_km": old_km}, {"personal_car_per_km": new_km}, f"Personal car rate: Rs {old_km} -> Rs {new_km}/km"

    if kind == "deadline" and updated.deadlines:
        old_d = updated.deadlines.standard_days
        new_d = int(patch["standard_days"])
        updated.deadlines.standard_days = new_d
        if patch.get("extended_max_days") is not None:
            updated.deadlines.extended_max_days = int(patch["extended_max_days"])
        updated.reviewed_by = "admin (inline edit)"
        return updated, {"standard_days": old_d}, {"standard_days": new_d}, f"Claim deadline: {old_d} -> {new_d} calendar days"

    if kind == "payment" and updated.payment:
        old_w = updated.payment.working_days
        new_w = int(patch["working_days"])
        updated.payment.working_days = new_w
        updated.reviewed_by = "admin (inline edit)"
        return updated, {"working_days": old_w}, {"working_days": new_w}, f"Payout SLA: {old_w} -> {new_w} working days"

    if kind == "long_stay":
        from .rules import LongStayRule
        old_n = updated.long_stay.max_consecutive_nights_without_approval if updated.long_stay else 10
        new_n = int(patch["max_consecutive_nights_without_approval"])
        approver = str(patch.get("approver") or (updated.long_stay.approver if updated.long_stay else "department head"))
        updated.long_stay = LongStayRule(
            max_consecutive_nights_without_approval=new_n,
            approver=approver,
            prior_approval=True,
            source_clause=updated.long_stay.source_clause if updated.long_stay else "3.1",
        )
        updated.reviewed_by = "admin (inline edit)"
        return updated, {"max_consecutive_nights": old_n}, {"max_consecutive_nights": new_n}, f"Long-stay approval threshold: >{old_n} -> >{new_n} consecutive nights"

    raise ValueError(f"Unsupported reimbursement patch kind: {kind}")


def apply_leave_rule_patch(
    rules: LeaveRuleSet,
    patch: dict[str, Any],
) -> tuple[LeaveRuleSet, dict[str, Any], dict[str, Any], str]:
    """Apply a structured field edit to LeaveRuleSet and return (updated, old_val, new_val, summary)."""
    updated = rules.model_copy(deep=True)
    kind = str(patch.get("kind") or "").lower()

    if kind == "casual":
        old = {"days_per_year": updated.casual.days_per_year, "advance_notice_working_days": updated.casual.advance_notice_working_days}
        if patch.get("days_per_year") is not None:
            updated.casual.days_per_year = int(patch["days_per_year"])
        if patch.get("advance_notice_working_days") is not None:
            updated.casual.advance_notice_working_days = int(patch["advance_notice_working_days"])
        new = {"days_per_year": updated.casual.days_per_year, "advance_notice_working_days": updated.casual.advance_notice_working_days}
        updated.reviewed_by = "admin (inline edit)"
        return updated, old, new, f"Casual leave: {old['days_per_year']} -> {new['days_per_year']} days/yr (notice {new['advance_notice_working_days']}d)"

    if kind == "sick":
        old = {"days_per_year": updated.sick.days_per_year, "med_cert_after_consecutive_days": updated.sick.med_cert_after_consecutive_days}
        if patch.get("days_per_year") is not None:
            updated.sick.days_per_year = int(patch["days_per_year"])
        if patch.get("med_cert_after_consecutive_days") is not None:
            updated.sick.med_cert_after_consecutive_days = int(patch["med_cert_after_consecutive_days"])
        new = {"days_per_year": updated.sick.days_per_year, "med_cert_after_consecutive_days": updated.sick.med_cert_after_consecutive_days}
        updated.reviewed_by = "admin (inline edit)"
        return updated, old, new, f"Sick leave: {old['days_per_year']} -> {new['days_per_year']} days/yr (med cert >{new['med_cert_after_consecutive_days']}d)"

    if kind == "earned":
        old = {
            "days_per_year": updated.earned.days_per_year,
            "carry_forward_max_days": updated.earned.carry_forward_max_days,
            "max_accumulated_balance": updated.earned.max_accumulated_balance,
        }
        if patch.get("days_per_year") is not None:
            updated.earned.days_per_year = int(patch["days_per_year"])
            updated.earned.accrual_per_month = round(updated.earned.days_per_year / 12.0, 2)
        if patch.get("carry_forward_max_days") is not None:
            updated.earned.carry_forward_max_days = int(patch["carry_forward_max_days"])
        if patch.get("max_accumulated_balance") is not None:
            updated.earned.max_accumulated_balance = int(patch["max_accumulated_balance"])
        new = {
            "days_per_year": updated.earned.days_per_year,
            "carry_forward_max_days": updated.earned.carry_forward_max_days,
            "max_accumulated_balance": updated.earned.max_accumulated_balance,
        }
        updated.reviewed_by = "admin (inline edit)"
        return updated, old, new, f"Earned leave: {old['days_per_year']} -> {new['days_per_year']} days/yr (carry-forward {new['carry_forward_max_days']}d, max {new['max_accumulated_balance']}d)"

    if kind == "encashment":
        old = {"min_balance_threshold_days": updated.encashment.min_balance_threshold_days, "max_encash_days_per_year": updated.encashment.max_encash_days_per_year}
        if patch.get("min_balance_threshold_days") is not None:
            updated.encashment.min_balance_threshold_days = int(patch["min_balance_threshold_days"])
        if patch.get("max_encash_days_per_year") is not None:
            updated.encashment.max_encash_days_per_year = int(patch["max_encash_days_per_year"])
        new = {"min_balance_threshold_days": updated.encashment.min_balance_threshold_days, "max_encash_days_per_year": updated.encashment.max_encash_days_per_year}
        updated.reviewed_by = "admin (inline edit)"
        return updated, old, new, f"Leave encashment: above {new['min_balance_threshold_days']}d, up to {new['max_encash_days_per_year']}d/yr"

    if kind == "parental":
        old = {"maternity_weeks": updated.parental.maternity_weeks, "paternity_working_days": updated.parental.paternity_working_days}
        if patch.get("maternity_weeks") is not None:
            updated.parental.maternity_weeks = int(patch["maternity_weeks"])
        if patch.get("paternity_working_days") is not None:
            updated.parental.paternity_working_days = int(patch["paternity_working_days"])
        new = {"maternity_weeks": updated.parental.maternity_weeks, "paternity_working_days": updated.parental.paternity_working_days}
        updated.reviewed_by = "admin (inline edit)"
        return updated, old, new, f"Parental leave: {new['maternity_weeks']}w maternity / {new['paternity_working_days']}d paternity"

    raise ValueError(f"Unsupported leave patch kind: {kind}")


def reparse_leave_rules_if_needed(chunks: list[dict[str, Any]], version: str) -> LeaveRuleSet:
    return parse_leave_rules_from_chunks(chunks, version=version)


def reparse_reimbursement_rules_from_chunks(
    chunks: list[dict[str, Any]],
    version: str,
    base_rules: ReimbursementRuleSet | None = None,
) -> ReimbursementRuleSet:
    """Deterministically reparse structured ReimbursementRuleSet values from live clause text (₹0 LLM cost).

    Called after Mode B inline clause edits (and offline unified uploads) so any numeric cap,
    meal rate, car rate, deadline, advance, conveyance, entertainment, payout, or long-stay edit
    immediately updates Tier 0 calculations.
    """
    updated = base_rules.model_copy(deep=True) if base_rules is not None else ReimbursementRuleSet()
    updated.policy_version = str(version)
    updated.reviewed_by = "admin (inline clause edit)"

    hotel_by_key: dict[tuple[str, str], HotelLimitRule] = {
        (h.grade.upper(), h.city_tier): h for h in updated.hotel_limits
    }
    meal_by_grade: dict[str, MealLimitRule] = {
        m.grade.upper(): m for m in updated.meal_limits_metro
    }

    def _to_int(s: str) -> int:
        return int(round(float(s.replace(",", "").strip())))

    for ch in chunks or []:
        cid = str(ch.get("clause", "")).strip()
        title_low = (ch.get("title") or "").lower()
        text = ch.get("text") or ""
        low = text.lower()

        # 1. Hotel limits & consecutive-night long-stay rule (Clause 3.1)
        if (
            cid == "3.1"
            or "hotel" in title_low
            or bool(re.search(r"\bmetro\s*[:\-]?\s*(?:rs\.?|inr|₹)", text, re.I))
        ) and "documentation" not in title_low:
            tier_pats = (
                ("metro", re.compile(r"\bmetro\s*[:\-]?\s*(?:rs\.?|inr|₹)\s*([\d,]+)", re.I)),
                ("tier2", re.compile(r"\btier[- ]?2\s*[:\-]?\s*(?:rs\.?|inr|₹)\s*([\d,]+)", re.I)),
                ("other", re.compile(r"\bother\s*[:\-]?\s*(?:rs\.?|inr|₹)\s*([\d,]+)", re.I)),
            )
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                found_tiers: dict[str, int] = {}
                first_tier_pos = len(line)
                for tkey, tpat in tier_pats:
                    tm = tpat.search(line)
                    if tm:
                        found_tiers[tkey] = _to_int(tm.group(1))
                        first_tier_pos = min(first_tier_pos, tm.start())
                if not found_tiers:
                    continue
                head = line[:first_tier_pos]
                grades = [g.upper() for g in re.findall(r"\b(L[1-5])\b", head, re.I)]
                for g in grades:
                    for tkey, cap_val in found_tiers.items():
                        if cap_val <= 0:
                            continue
                        key = (g, tkey)
                        if key in hotel_by_key:
                            hotel_by_key[key].limit_per_night = cap_val
                            if cid:
                                hotel_by_key[key].source_clause = cid
                        else:
                            rule = HotelLimitRule(
                                rule_id=f"R-H-{g}-{tkey.upper()}",
                                grade=g,
                                city_tier=tkey,
                                limit_per_night=cap_val,
                                source_clause=cid or "3.1",
                            )
                            updated.hotel_limits.append(rule)
                            hotel_by_key[key] = rule
            ls_m = LONG_STAY_RE.search(text)
            if ls_m:
                updated.long_stay = LongStayRule(
                    max_consecutive_nights_without_approval=int(ls_m.group(1)),
                    prior_approval=bool(ls_m.group(2)),
                    approver=re.sub(r"\s+", " ", ls_m.group(3)).strip(),
                    source_clause=cid or "3.1",
                )

        # 2. Daily meal allowance (Clause 4.1)
        if (cid == "4.1" or ("meal" in title_low and "receipt" not in title_low and "tip" not in title_low)):
            pct_m = re.search(r"(\d{1,3})\s*(?:%|percent)\s+of\s+(?:the\s+)?metro", low)
            parsed_pct = int(pct_m.group(1)) if pct_m else None
            # Supports "L1 Rs 800", "L3: Rs 1,600", and "L1 and L2 Rs 800"
            for mm in re.finditer(
                r"\b(L[1-5](?:\s*(?:and|&|,)\s*L[1-5])*)\s*[:\-]?\s*(?:rs\.?|inr|₹)\s*([\d,]+)",
                text,
                re.I,
            ):
                amt = _to_int(mm.group(2))
                if amt <= 0:
                    continue
                for g in [x.upper() for x in re.findall(r"L[1-5]", mm.group(1), re.I)]:
                    if g in meal_by_grade:
                        meal_by_grade[g].metro_daily = amt
                        if parsed_pct is not None and 0 < parsed_pct <= 100:
                            meal_by_grade[g].non_metro_pct = parsed_pct
                        if cid:
                            meal_by_grade[g].source_clause = cid
                    else:
                        mr = MealLimitRule(
                            rule_id=f"R-M-{g}",
                            grade=g,
                            metro_daily=amt,
                            non_metro_pct=parsed_pct if (parsed_pct and 0 < parsed_pct <= 100) else 75,
                            source_clause=cid or "4.1",
                        )
                        updated.meal_limits_metro.append(mr)
                        meal_by_grade[g] = mr
            if parsed_pct is not None and 0 < parsed_pct <= 100:
                for mr in updated.meal_limits_metro:
                    mr.non_metro_pct = parsed_pct

        # 3. Domestic air travel (Clause 2.1)
        if cid == "2.1" or "air travel" in title_low:
            if updated.air_travel is None:
                updated.air_travel = AirTravelRule(source_clause=cid or "2.1")
            adv_m = re.search(r"at\s+least\s+(\d+)\s+(?:calendar\s+)?days?\s+in\s+advance", low)
            if adv_m:
                updated.air_travel.advance_booking_days = int(adv_m.group(1))
            fare_m = re.search(r"fares?\s+(?:above|exceeding|over)\s+(?:rs\.?|inr|₹)\s*([\d,]+)", low)
            if fare_m:
                updated.air_travel.dept_head_threshold_inr = _to_int(fare_m.group(1))
            if cid:
                updated.air_travel.source_clause = cid

        # 4. Rail & personal car (Clause 2.2)
        if cid == "2.2" or "personal vehicle" in title_low or "per km" in low:
            km_m = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+)\s*per\s*km", low)
            if km_m:
                if updated.train_and_car is None:
                    updated.train_and_car = TrainCarRule(source_clause=cid or "2.2")
                updated.train_and_car.personal_car_per_km = _to_int(km_m.group(1))
                if cid:
                    updated.train_and_car.source_clause = cid

        # 5. Local conveyance (Clause 5.1)
        if cid == "5.1" or "conveyance" in title_low:
            if updated.conveyance is None:
                updated.conveyance = ConveyanceRule(source_clause=cid or "5.1")
            rec_m = re.search(r"receipts?[^.\n]{0,40}(?:above|exceeding|over)\s+(?:rs\.?|inr|₹)\s*([\d,]+)", low)
            if rec_m:
                updated.conveyance.receipt_required_above = _to_int(rec_m.group(1))
            cab_m = re.search(r"cab\s+rides?[^.\n]{0,40}(?:above|exceeding|over)\s+(?:rs\.?|inr|₹)\s*([\d,]+)", low)
            if cab_m:
                updated.conveyance.cab_manager_approval_above = _to_int(cab_m.group(1))
            if cid:
                updated.conveyance.source_clause = cid

        # 6. Client entertainment (Clause 6.1)
        if cid == "6.1" or "entertainment" in title_low:
            if updated.entertainment is None:
                updated.entertainment = EntertainmentRule(source_clause=cid or "6.1")
            cap_m = re.search(r"(?:up\s+to|cap\s+of)\s+(?:rs\.?|inr|₹)\s*([\d,]+)\s*per\s+person", low)
            if cap_m:
                updated.entertainment.cap_per_person = _to_int(cap_m.group(1))
            if cid:
                updated.entertainment.source_clause = cid

        # 7. Claim submission deadline (Clause 7.1)
        if cid == "7.1" or "deadline" in title_low:
            std_m = re.search(r"within\s+(\d+)\s+(?:calendar\s+)?days?", low)
            ext_m = re.search(
                r"(?:between\s+\d+\s+(?:and|to)\s+|up\s+to\s+|older\s+than\s+|after\s+\d+\s+days?\s+and\s+up\s+to\s+)(\d+)\s+(?:calendar\s+)?days?",
                low,
            )
            if not ext_m:
                ext_m = re.search(r"(?:older\s+than|after)\s+(\d+)\s+(?:calendar\s+)?days?", low)
            if std_m:
                if updated.deadlines is None:
                    updated.deadlines = DeadlineRule(standard_days=int(std_m.group(1)), source_clause=cid or "7.1")
                else:
                    updated.deadlines.standard_days = int(std_m.group(1))
                    if cid:
                        updated.deadlines.source_clause = cid
                if ext_m:
                    ext_val = int(ext_m.group(1))
                    if ext_val >= updated.deadlines.standard_days:
                        updated.deadlines.extended_max_days = ext_val

        # 8. Travel advance (Clause 7.2)
        if cid == "7.2" or "advance" in title_low:
            if updated.advance is None:
                updated.advance = AdvanceRule(source_clause=cid or "7.2")
            pct_m = re.search(r"up\s+to\s+(\d+)\s*(?:%|percent)", low)
            if pct_m:
                updated.advance.max_percent = int(pct_m.group(1))
            req_m = re.search(r"(\d+)\s+working\s+days?\s+before", low)
            if req_m:
                updated.advance.request_working_days_before = int(req_m.group(1))
            set_m = re.search(r"within\s+(\d+)\s+(?:calendar\s+)?days?\s+of\s+return", low)
            if set_m:
                updated.advance.settlement_days_after_return = int(set_m.group(1))
            if cid:
                updated.advance.source_clause = cid

        # 9. Payout timeline (Clause 8.2)
        if cid == "8.2" or "payout" in title_low or "payment timeline" in title_low:
            pay_m = re.search(r"within\s+(\d+)\s+working\s+days?", low)
            if pay_m:
                if updated.payment is None:
                    updated.payment = PaymentRule(working_days=int(pay_m.group(1)), source_clause=cid or "8.2")
                else:
                    updated.payment.working_days = int(pay_m.group(1))
                    if cid:
                        updated.payment.source_clause = cid

    return updated


def _ext_int(text: str, pattern: str, default: int) -> int:
    m = re.search(pattern, text, re.I)
    if not m:
        return default
    try:
        return int(float(m.group(1).replace(",", "").strip()))
    except Exception:
        return default


def _ext_str(text: str, pattern: str, default: str) -> str:
    m = re.search(pattern, text, re.I)
    return m.group(1).strip() if m else default


def _ext_joined(chunks: list[dict[str, Any]]) -> str:
    return "\n".join(f"{c.get('clause', '')} {c.get('title', '')}: {c.get('text', '')}" for c in chunks)


def _find_chunk(chunks: list[dict[str, Any]], keyword: str, fallback_clause: str) -> dict[str, Any] | None:
    kw = keyword.lower()
    for ch in chunks:
        if str(ch.get("clause", "")).strip().upper() == fallback_clause.upper():
            return ch
    for ch in chunks:
        if kw in f"{ch.get('title', '')} {ch.get('text', '')}".lower():
            return ch
    return chunks[0] if chunks else None


def extract_extended_policy_structured(domain: str, chunks: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Extract live structured parameters for extended policies (wfh, posh, workplace_conduct, relocation, probation_exit)."""
    dom = (domain or "").strip().lower()
    if not chunks:
        return None
    blob = _ext_joined(chunks)

    if dom == "wfh":
        return {
            "wfh_days_per_week": _ext_int(blob, r"up\s+to\s+(\d+)\s+days?\s+per\s+week", 2),
            "working_hours_per_day": _ext_str(blob, r"(\d+(?:\.\d+)?)\s+working\s+hours", "8.5"),
            "broadband_monthly_inr": _ext_int(blob, r"broadband[^0-9]{0,40}(?:rs\.?|inr|₹)\s*([\d,]+)", 1200),
            "workstation_allowance_inr": _ext_int(blob, r"(?:workstation|ergonomic)[^0-9]{0,50}(?:rs\.?|inr|₹)\s*([\d,]+)", 8000),
            "workstation_cycle_years": _ext_int(blob, r"once\s+every\s+(\d+)\s+years?", 3),
            "temp_remote_threshold_days": _ext_int(blob, r"exceeding\s+(\d+)\s+consecutive\s+working\s+days?", 5),
            "temp_remote_notice_days": _ext_int(blob, r"at\s+least\s+(\d+)\s+working\s+days?\s+in\s+advance", 5),
        }

    if dom == "posh":
        return {
            "icc_email": _ext_str(blob, r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", "icc-confidential@company.com"),
            "filing_window_months": _ext_int(blob, r"within\s+(\d+)\s+months?\s+of\s+the\s+incident", 3),
            "extension_months": _ext_int(blob, r"extendable\s+by\s+(\d+)\s+months?", 3),
            "ack_working_days": _ext_int(blob, r"acknowledges?\s+complaints?\s+within\s+(\d+)\s+working\s+days?", 3),
            "inquiry_calendar_days": _ext_int(blob, r"completes?\s+(?:the\s+)?inquiry\s+within\s+(\d+)\s+calendar\s+days?", 90),
            "action_days": _ext_int(blob, r"implements?\s+(?:recommended\s+)?action\s+within\s+(\d+)\s+days?", 60),
        }

    if dom == "workplace_conduct":
        return {
            "gift_limit_inr": _ext_int(blob, r"gifts?\s+up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 2500),
        }

    if dom == "relocation":
        return {
            "min_distance_km": _ext_int(blob, r"more\s+than\s+(\d+)\s*km", 100),
            "l1_l2_cap_inr": _ext_int(blob, r"L1\s*(?:&|and)\s*L2\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 35000),
            "l3_cap_inr": _ext_int(blob, r"L3\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 60000),
            "l4_cap_inr": _ext_int(blob, r"L4\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 100000),
            "l5_cap_inr": _ext_int(blob, r"L5\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)", 150000),
            "temp_hotel_days": _ext_int(blob, r"up\s+to\s+(\d+)\s+calendar\s+days?\s+of\s+temporary", 14),
            "claim_deadline_days": _ext_int(blob, r"within\s+(\d+)\s+calendar\s+days?\s+of\s+joining", 45),
            "clawback_months": _ext_int(blob, r"within\s+(\d+)\s+months?\s+of\s+relocation", 12),
        }

    if dom == "probation_exit":
        return {
            "probation_months": _ext_int(blob, r"(\d+)-month\s+probation", 6),
            "review_month": _ext_int(blob, r"review\s+at\s+month\s+(\d+)", 5),
            "probation_notice_days": _ext_int(blob, r"(\d+)\s+calendar\s+days?['’]?\s+written\s+notice", 15),
            "pip_days": _ext_int(blob, r"(\d+)-day\s+Performance\s+Improvement\s+Plan", 60),
            "confirmed_notice_days": _ext_int(blob, r"(\d+)-calendar-day\s+notice\s+period", 60),
            "fnf_days": _ext_int(blob, r"within\s+(\d+)\s+calendar\s+days?\s+of\s+the\s+last\s+working\s+day", 30),
        }

    return None


def apply_extended_policy_patch(
    domain: str,
    chunks: list[dict[str, Any]],
    patch: dict[str, Any],
) -> tuple[list[str], dict[str, Any], dict[str, Any], str]:
    """Apply a structured field edit to an extended policy domain by surgically updating its clause text."""
    dom = (domain or "").strip().lower()
    kind = str(patch.get("kind") or "").lower()
    cur = extract_extended_policy_structured(dom, chunks)
    if cur is None:
        raise ValueError(f"No active structured rules found for domain={dom}")

    if dom == "wfh":
        if kind == "hybrid":
            days = int(patch.get("wfh_days_per_week", cur["wfh_days_per_week"]))
            hrs = str(patch.get("working_hours_per_day", cur["working_hours_per_day"])).strip()
            ch = _find_chunk(chunks, "hybrid", "W1.1")
            if not ch:
                raise ValueError("Missing WFH hybrid clause")
            ch["text"] = (
                f"All permanent employees who have completed probation may work from home up to {days} days per week with prior "
                "reporting manager approval. Core in-office collaboration days are Tuesday, Wednesday, and Thursday. Employees working "
                f"from home must remain reachable on Slack/Teams during core hours (10:30 AM to 4:30 PM IST) and maintain {hrs} working hours per day."
            )
            return [ch["clause"]], {"wfh_days_per_week": cur["wfh_days_per_week"], "working_hours_per_day": cur["working_hours_per_day"]}, {"wfh_days_per_week": days, "working_hours_per_day": hrs}, f"WFH hybrid: {days} days/week, {hrs} working hrs/day"

        if kind == "allowances":
            bb = int(patch.get("broadband_monthly_inr", cur["broadband_monthly_inr"]))
            ws = int(patch.get("workstation_allowance_inr", cur["workstation_allowance_inr"]))
            yrs = int(patch.get("workstation_cycle_years", cur["workstation_cycle_years"]))
            ch = _find_chunk(chunks, "broadband", "W1.2")
            if not ch:
                raise ValueError("Missing WFH allowance clause")
            ch["text"] = (
                f"Confirmed employees are eligible for a monthly broadband reimbursement of up to Rs {bb:,} per month against a valid "
                f"monthly ISP bill. A one-time ergonomic home workstation allowance of up to Rs {ws:,} (desk, ergonomic chair, or monitor stand) "
                f"may be claimed once every {yrs} years with prior reporting manager approval."
            )
            return [ch["clause"]], {"broadband_monthly_inr": cur["broadband_monthly_inr"], "workstation_allowance_inr": cur["workstation_allowance_inr"]}, {"broadband_monthly_inr": bb, "workstation_allowance_inr": ws, "workstation_cycle_years": yrs}, f"WFH allowances: Broadband Rs {bb:,}/mo, Workstation Rs {ws:,} / {yrs} yrs"

        if kind == "remote":
            td = int(patch.get("temp_remote_threshold_days", cur["temp_remote_threshold_days"]))
            nd = int(patch.get("temp_remote_notice_days", cur["temp_remote_notice_days"]))
            ch = _find_chunk(chunks, "international", "W1.3")
            if not ch:
                raise ValueError("Missing WFH remote clause")
            ch["text"] = (
                f"Temporary full remote work exceeding {td} consecutive working days requires prior approval from both the reporting manager "
                f"and Department Head at least {nd} working days in advance. International remote work is not permitted without prior written "
                "HR and Information Security (InfoSec) sign-off due to tax and data-residency compliance."
            )
            return [ch["clause"]], {"temp_remote_threshold_days": cur["temp_remote_threshold_days"], "temp_remote_notice_days": cur["temp_remote_notice_days"]}, {"temp_remote_threshold_days": td, "temp_remote_notice_days": nd}, f"WFH extended remote: >{td} working days, {nd} days notice"

    if dom == "posh":
        if kind == "reporting":
            email = str(patch.get("icc_email", cur["icc_email"])).strip()
            fm = int(patch.get("filing_window_months", cur["filing_window_months"]))
            em = int(patch.get("extension_months", cur["extension_months"]))
            ch = _find_chunk(chunks, "icc", "P1.2")
            if not ch:
                raise ValueError("Missing POSH reporting clause")
            ch["text"] = (
                f"Any aggrieved person may file a written complaint directly with the Internal Complaints Committee (ICC) at {email} "
                f"within {fm} months of the incident (extendable by {em} months for documented valid reasons). "
                "Retaliation against any complainant or witness is strictly prohibited and constitutes a terminable offense."
            )
            return [ch["clause"]], {"icc_email": cur["icc_email"], "filing_window_months": cur["filing_window_months"]}, {"icc_email": email, "filing_window_months": fm, "extension_months": em}, f"POSH reporting: {email}, {fm}m (+{em}m) window"

        if kind == "timelines":
            ack = int(patch.get("ack_working_days", cur["ack_working_days"]))
            inq = int(patch.get("inquiry_calendar_days", cur["inquiry_calendar_days"]))
            act = int(patch.get("action_days", cur["action_days"]))
            ch = _find_chunk(chunks, "inquiry", "P1.3")
            if not ch:
                raise ValueError("Missing POSH timeline clause")
            ch["text"] = (
                f"The ICC acknowledges complaints within {ack} working days, completes the inquiry within {inq} calendar days, "
                f"and management implements recommended action within {act} days. All identities, proceedings, and records are strictly confidential."
            )
            return [ch["clause"]], {"ack_working_days": cur["ack_working_days"], "inquiry_calendar_days": cur["inquiry_calendar_days"], "action_days": cur["action_days"]}, {"ack_working_days": ack, "inquiry_calendar_days": inq, "action_days": act}, f"POSH timelines: ack {ack}d, inquiry {inq}d, action {act}d"

    if dom == "workplace_conduct":
        if kind == "gifts":
            cap = int(patch.get("gift_limit_inr", cur["gift_limit_inr"]))
            ch = _find_chunk(chunks, "gift", "C1.2")
            if not ch:
                raise ValueError("Missing corporate gift clause")
            ch["text"] = (
                "Employees must never offer, solicit, or accept bribes, kickbacks, or cash equivalents. "
                f"Non-cash token corporate gifts up to Rs {cap:,} in value may be accepted if declared to the reporting manager; "
                f"gifts exceeding Rs {cap:,} must be politely declined or surrendered to HR."
            )
            return [ch["clause"]], {"gift_limit_inr": cur["gift_limit_inr"]}, {"gift_limit_inr": cap}, f"Corporate gift cap: Rs {cur['gift_limit_inr']:,} -> Rs {cap:,}"

    if dom == "relocation":
        if kind == "caps":
            km = int(patch.get("min_distance_km", cur["min_distance_km"]))
            l12 = int(patch.get("l1_l2_cap_inr", cur["l1_l2_cap_inr"]))
            l3 = int(patch.get("l3_cap_inr", cur["l3_cap_inr"]))
            l4 = int(patch.get("l4_cap_inr", cur["l4_cap_inr"]))
            l5 = int(patch.get("l5_cap_inr", cur["l5_cap_inr"]))
            ch = _find_chunk(chunks, "packing", "R1.1")
            if not ch:
                raise ValueError("Missing relocation allowance clause")
            ch["text"] = (
                f"Employees relocating more than {km} km at company request or approved internal transfer are eligible for a one-time "
                f"relocation allowance covering packing, moving, and house brokerage against GST invoices: "
                f"L1 & L2 up to Rs {l12:,}, L3 up to Rs {l3:,}, L4 up to Rs {l4:,}, and L5 up to Rs {l5:,}."
            )
            return [ch["clause"]], {"l3_cap_inr": cur["l3_cap_inr"], "l4_cap_inr": cur["l4_cap_inr"], "l5_cap_inr": cur["l5_cap_inr"]}, {"min_distance_km": km, "l1_l2_cap_inr": l12, "l3_cap_inr": l3, "l4_cap_inr": l4, "l5_cap_inr": l5}, f"Relocation caps (>{km}km): L1/L2 Rs {l12:,}, L3 Rs {l3:,}, L4 Rs {l4:,}, L5 Rs {l5:,}"

        if kind == "temp_stay":
            td = int(patch.get("temp_hotel_days", cur["temp_hotel_days"]))
            ch = _find_chunk(chunks, "temporary", "R1.2")
            if not ch:
                raise ValueError("Missing temporary stay clause")
            ch["text"] = (
                f"Relocating employees receive up to {td} calendar days of temporary hotel accommodation (at standard grade caps) "
                "plus one-way economy air or AC train travel for the employee, spouse, and dependent children."
            )
            return [ch["clause"]], {"temp_hotel_days": cur["temp_hotel_days"]}, {"temp_hotel_days": td}, f"Relocation temp hotel: {cur['temp_hotel_days']} -> {td} calendar days"

        if kind == "clawback":
            cd = int(patch.get("claim_deadline_days", cur["claim_deadline_days"]))
            cm = int(patch.get("clawback_months", cur["clawback_months"]))
            ch = _find_chunk(chunks, "clawback", "R1.3")
            if not ch:
                raise ValueError("Missing relocation clawback clause")
            ch["text"] = (
                f"Relocation claims must be submitted within {cd} calendar days of joining the new location. "
                f"If an employee voluntarily resigns within {cm} months of relocation, 100% of reimbursed relocation expenses "
                "are subject to clawback during Full & Final settlement."
            )
            return [ch["clause"]], {"claim_deadline_days": cur["claim_deadline_days"], "clawback_months": cur["clawback_months"]}, {"claim_deadline_days": cd, "clawback_months": cm}, f"Relocation deadline {cd}d, clawback {cm} months"

    if dom == "probation_exit":
        if kind == "probation":
            pm = int(patch.get("probation_months", cur["probation_months"]))
            rm = int(patch.get("review_month", cur["review_month"]))
            pn = int(patch.get("probation_notice_days", cur["probation_notice_days"]))
            ch = _find_chunk(chunks, "probation", "E1.1")
            if not ch:
                raise ValueError("Missing probation clause")
            ch["text"] = (
                f"All new hires serve a {pm}-month probation period with a formal manager review at month {rm}. "
                f"During probation, either party may terminate employment with {pn} calendar days' written notice."
            )
            return [ch["clause"]], {"probation_months": cur["probation_months"], "probation_notice_days": cur["probation_notice_days"]}, {"probation_months": pm, "review_month": rm, "probation_notice_days": pn}, f"Probation: {pm}m (review m{rm}), notice {pn}d"

        if kind == "appraisal":
            pip = int(patch.get("pip_days", cur["pip_days"]))
            ch = _find_chunk(chunks, "appraisal", "E1.2")
            if not ch:
                raise ValueError("Missing appraisal clause")
            ch["text"] = (
                "Annual performance appraisals are conducted in April (covering April–March) with a mandatory mid-year review in October. "
                "Employees must complete at least 6 months of service by March 31 to be eligible for annual merit increments or promotions. "
                f"Employees rated below expectations are placed on a structured {pip}-day Performance Improvement Plan (PIP)."
            )
            return [ch["clause"]], {"pip_days": cur["pip_days"]}, {"pip_days": pip}, f"Performance PIP duration: {cur['pip_days']} -> {pip} days"

        if kind == "exit":
            cn = int(patch.get("confirmed_notice_days", cur["confirmed_notice_days"]))
            fnf = int(patch.get("fnf_days", cur["fnf_days"]))
            ch = _find_chunk(chunks, "full and final", "E1.3")
            if not ch:
                raise ValueError("Missing exit/F&F clause")
            ch["text"] = (
                f"Confirmed employees must serve a {cn}-calendar-day notice period upon resignation. "
                "Notice period buyout or early release requires written Department Head and HR approval and is calculated at basic daily salary for unserved days. "
                f"Full & Final (F&F) settlement, relieving letter, and experience letter are issued within {fnf} calendar days of the last working day after IT asset handover."
            )
            return [ch["clause"]], {"confirmed_notice_days": cur["confirmed_notice_days"], "fnf_days": cur["fnf_days"]}, {"confirmed_notice_days": cn, "fnf_days": fnf}, f"Exit notice {cn}d, F&F settlement {fnf}d"

    raise ValueError(f"Unsupported structured patch for domain={dom}, kind={kind}")


def _norm_clause_key(cid: str) -> str:
    return str(cid or "").strip().upper().lstrip("L")


def rebuild_domain_faqs(
    domain: str,
    chunks: list[dict[str, Any]],
    *,
    base_faqs: list[dict[str, Any]] | None = None,
    edited_clauses: list[str] | None = None,
    reimb_rules: ReimbursementRuleSet | None = None,
    leave_rules: LeaveRuleSet | None = None,
) -> list[dict[str, Any]]:
    """Deterministically rebuild a domain's Tier 1 FAQs after any clause-text or structured-rule edit (₹0 LLM cost).

    Guarantees ZERO stale old-policy answers survive in FAQs/cache:
      - Unedited clauses keep their existing FAQ templates.
      - Any FAQ whose `source_clause` was edited is regenerated directly from the updated rules and updated clause text.
      - Any edited clause that had no pre-existing FAQ gets a fresh FAQ entry synthesized from the live clause text.
    """
    dom = (domain or "").strip().lower()
    chunk_by_key: dict[str, dict[str, Any]] = {}
    for ch in chunks or []:
        cid = str(ch.get("clause") or "").strip()
        if cid:
            chunk_by_key[_norm_clause_key(cid)] = ch

    edited_keys = {_norm_clause_key(c) for c in (edited_clauses or []) if str(c).strip()}
    rebuilt: list[dict[str, Any]] = []
    covered_edited: set[str] = set()

    def _clean_clause_answer(ch: dict[str, Any]) -> str:
        cid = str(ch.get("clause") or "").strip()
        txt = re.sub(r"\s+", " ", str(ch.get("text") or "")).strip()
        if not txt.endswith("."):
            txt += "."
        return f"{txt} (Clause {cid})." if f"Clause {cid}" not in txt else txt

    for faq in base_faqs or []:
        item = copy.deepcopy(faq)
        src = str(item.get("source_clause") or "").strip()
        skey = _norm_clause_key(src)
        if edited_keys and skey not in edited_keys:
            rebuilt.append(item)
            continue

        ch = chunk_by_key.get(skey)
        if not ch:
            continue
        cid = str(ch.get("clause") or src).strip()
        item["source_clause"] = cid
        covered_edited.add(skey)

        cat = str(item.get("category") or "").lower()
        q_low = str(item.get("question") or "").lower()

        # Regenerate rule-backed answers cleanly so exact numbers/questions stay synced with edited clauses
        if dom == "reimbursement" and skey == "3.1" and reimb_rules and reimb_rules.long_stay and "longer" in q_low:
            ls = reimb_rules.long_stay
            item["question"] = f"Do hotel stays longer than {ls.max_consecutive_nights_without_approval} nights need special approval?"
            item["answer"] = (
                f"Yes, hotel stays longer than {ls.max_consecutive_nights_without_approval} consecutive nights "
                f"require {ls.approver} approval (Clause {cid})."
            )
        elif dom == "reimbursement" and skey == "7.1" and reimb_rules and reimb_rules.deadlines:
            dl = reimb_rules.deadlines
            ext = dl.extended_max_days or dl.standard_days * 2
            item["answer"] = (
                f"Claims must be submitted within {dl.standard_days} calendar days of trip completion; "
                f"claims between {dl.standard_days + 1} and {ext} days need {dl.extended_approver} approval, "
                f"and claims after {ext} days are not reimbursed (Clause {cid})."
            )
        elif dom == "leave" and leave_rules and skey == _norm_clause_key(leave_rules.casual.source_clause):
            c = leave_rules.casual
            cf = "carries forward" if c.carry_forward else "does not carry forward"
            item["answer"] = (
                f"Employees may take up to {c.days_per_year} days of casual leave per calendar year, "
                f"with {c.advance_notice_working_days} working days' notice except in emergencies; "
                f"unused casual leave {cf} (Clause {cid})."
            )
        elif dom == "leave" and leave_rules and skey == _norm_clause_key(leave_rules.sick.source_clause):
            s = leave_rules.sick
            item["answer"] = (
                f"A registered medical practitioner's certificate is required for sick leave lasting more than "
                f"{s.med_cert_after_consecutive_days} consecutive days (annual entitlement: {s.days_per_year} days) (Clause {cid})."
            )
        elif dom == "leave" and leave_rules and skey == _norm_clause_key(leave_rules.earned.source_clause):
            e = leave_rules.earned
            item["answer"] = (
                f"Up to {e.carry_forward_max_days} unused earned leave days may be carried forward into the next calendar year, "
                f"subject to a maximum accumulated balance of {e.max_accumulated_balance} days (Clause {cid})."
            )
        elif cat in ("alcohol", "minibar", "hotel_docs", "meal_receipt", "tips", "exceptions", "meals", "conveyance", "deadlines", "payment", "advance"):
            item["answer"] = _clean_clause_answer(ch)
        else:
            item["answer"] = _clean_clause_answer(ch)

        rebuilt.append(item)

    # Synthesize a live FAQ entry for any edited clause that had no pre-existing FAQ template
    for ekey in sorted(edited_keys - covered_edited):
        ch = chunk_by_key.get(ekey)
        if not ch:
            continue
        cid = str(ch.get("clause") or "").strip()
        title = str(ch.get("title") or f"Clause {cid}").strip()
        rebuilt.append({
            "question": f"What is the policy for {title}?",
            "grade": None,
            "category": "faq",
            "city_tier": None,
            "answer": _clean_clause_answer(ch),
            "source_clause": cid,
        })

    return rebuilt
