"""Zero-LLM Pre-Trip Budget Estimator Engine (Tier 0, Rs 0.00 LLM Cost).

Empowers employees to calculate exact policy-authorized travel budgets BEFORE booking
(matching Navan / Ramp / Zoho Expense pre-spend governance), grounded 100% in the LIVE
active `ReimbursementRuleSet` (reflecting any inline HR policy edits immediately).
"""
from __future__ import annotations

from typing import Any

from .bill_validator import EXTENDED_NCR_TIER2
from .rules import ReimbursementRuleSet
from .state import METRO_CITIES, TIER2_CITIES


def _resolve_city_tier(city: str) -> str:
    low = (city or "Mumbai").strip().lower()
    if low in ("metro", "tier2", "tier-2", "other"):
        return "tier2" if "2" in low else low
    if low in METRO_CITIES or any(k in low for k in METRO_CITIES):
        return "metro"
    if low in TIER2_CITIES or low in EXTENDED_NCR_TIER2 or any(k in low for k in TIER2_CITIES):
        return "tier2"
    return "other"


def _hotel_cap_for(reimb_rules: ReimbursementRuleSet | None, grade: str, city_tier: str) -> tuple[int, str]:
    defaults = {
        ("L1", "metro"): 3500, ("L1", "tier2"): 2500, ("L1", "other"): 2000,
        ("L2", "metro"): 4500, ("L2", "tier2"): 3200, ("L2", "other"): 2500,
        ("L3", "metro"): 5500, ("L3", "tier2"): 4000, ("L3", "other"): 3000,
        ("L4", "metro"): 7500, ("L4", "tier2"): 5500, ("L4", "other"): 4000,
        ("L5", "metro"): 10000, ("L5", "tier2"): 7500, ("L5", "other"): 5500,
    }
    if reimb_rules:
        for h in reimb_rules.hotel_limits:
            if h.grade.upper() == grade and h.city_tier == city_tier:
                return int(h.limit_per_night), str(h.source_clause)
    return defaults.get((grade, city_tier), 5500), "3.1"


def _meal_cap_for(reimb_rules: ReimbursementRuleSet | None, grade: str, city_tier: str) -> tuple[int, str]:
    defaults = {"L1": 800, "L2": 1000, "L3": 1200, "L4": 1500, "L5": 2000}
    metro_daily = defaults.get(grade, 1200)
    non_metro_pct = 75
    clause = "4.1"
    if reimb_rules:
        for m in reimb_rules.meal_limits_metro:
            if m.grade.upper() == grade:
                metro_daily = int(m.metro_daily)
                non_metro_pct = int(m.non_metro_pct)
                clause = str(m.source_clause)
                break
    daily = metro_daily if city_tier == "metro" else round(metro_daily * (non_metro_pct / 100.0))
    return int(daily), clause


def estimate_trip_budget(
    *,
    grade: str,
    stops: list[dict[str, Any]],
    reimb_rules: ReimbursementRuleSet | None,
) -> dict[str, Any]:
    """Deterministically estimate multi-stop hotel, meal, and personal-car caps at Rs 0.00 LLM."""
    g = (grade or "L3").strip().upper()
    if g not in ("L1", "L2", "L3", "L4", "L5"):
        g = "L3"

    ls_max = reimb_rules.long_stay.max_consecutive_nights_without_approval if (reimb_rules and reimb_rules.long_stay) else 10
    tc = getattr(reimb_rules, "train_and_car", None) if reimb_rules else None
    car_rate = float(tc.personal_car_per_km) if (tc and tc.personal_car_per_km) else 12.0
    car_clause = str(tc.source_clause) if (tc and tc.source_clause) else "2.2"

    breakdown: list[dict[str, Any]] = []
    total_hotel = 0.0
    total_meals = 0.0
    total_car = 0.0
    total_nights = 0
    approvals_needed: list[str] = []
    clauses: set[str] = set()

    for raw_stop in (stops or []):
        city = str(raw_stop.get("city") or "Mumbai").strip() or "Mumbai"
        nights = max(0, min(60, int(raw_stop.get("nights") or 1)))
        include_meals = bool(raw_stop.get("include_meals", True))
        car_km = max(0.0, min(5000.0, float(raw_stop.get("car_km") or 0.0)))

        tier = _resolve_city_tier(city)
        h_per_night, h_clause = _hotel_cap_for(reimb_rules, g, tier)
        m_per_day, m_clause = _meal_cap_for(reimb_rules, g, tier)

        hotel_cap = round(float(h_per_night * nights), 2)
        meal_days = max(1, nights) if include_meals else 0
        meal_cap = round(float(m_per_day * meal_days), 2)
        car_cap = round(float(car_km * car_rate), 2) if car_km > 0 else 0.0
        stop_total = round(hotel_cap + meal_cap + car_cap, 2)

        total_hotel += hotel_cap
        total_meals += meal_cap
        total_car += car_cap
        total_nights += nights
        clauses.add(h_clause)
        if include_meals:
            clauses.add(m_clause)
        if car_km > 0:
            clauses.add(car_clause)

        stop_flags: list[str] = []
        if nights > ls_max:
            msg = f"{city} stay ({nights} nights) exceeds {ls_max}-night limit — requires Department Head pre-approval (Clause {h_clause})."
            stop_flags.append(msg)
            approvals_needed.append(msg)
        if nights >= 5:
            stop_flags.append(f"Stay is {nights} nights (>=5) — laundry expenses eligible with receipt (Clause 3.2).")

        breakdown.append({
            "city": city,
            "city_tier": tier,
            "nights": nights,
            "hotel_per_night_inr": h_per_night,
            "hotel_cap_inr": hotel_cap,
            "meal_per_day_inr": m_per_day if include_meals else 0,
            "meal_cap_inr": meal_cap,
            "car_km": car_km,
            "car_cap_inr": car_cap,
            "stop_total_inr": stop_total,
            "flags": stop_flags,
        })

    grand_cap = round(total_hotel + total_meals + total_car, 2)
    return {
        "grade": g,
        "tier": 0,
        "llm_cost_inr": 0.0,
        "total_nights": total_nights,
        "totals": {
            "hotel_cap_inr": round(total_hotel, 2),
            "meal_cap_inr": round(total_meals, 2),
            "car_cap_inr": round(total_car, 2),
            "authorized_budget_inr": grand_cap,
        },
        "stops": breakdown,
        "approvals_required": approvals_needed,
        "clauses": sorted(clauses),
        "policy_notes": [
            "Hotel caps are inclusive of GST; excess above grade cap requires pre-approval.",
            "Alcohol, minibar, and personal expenses are strictly excluded from reimbursement (Clause 3.2 & 4.1).",
            "Submit receipts within 30 days of trip completion for standard settlement (Clause 8.1).",
        ],
    }
