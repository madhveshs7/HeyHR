"""Unit tests for general Tier 0 rule completeness guards (unseen multi-part & conditional examples)."""
from __future__ import annotations

from hrassist import intent
from hrassist.rules import RulesEngine
from hrassist.state import SessionState, extract_slots_regex


def _eval(q: str):
    eng = RulesEngine("reimbursement", "1.0")
    st, _ = extract_slots_regex(q, SessionState(session_id="s-t0-comp", domain="reimbursement", policy_version="1.0"))
    ask = intent.analyze_ask(q).ask_type
    return eng.evaluate(q, st, ask_type=ask)


def test_unseen_flight_duration_and_multi_part_air_questions_fall_through_to_llm():
    # Eligible grade + duration condition (unseen wording: L5, 90-minute flight / 1 hour flight) -> MUST pass to LLM
    assert _eval("I'm L5 flying for 90 minutes, can I take premium economy?") is None
    assert _eval("Can an L4 employee pick premium economy on a short 1-hour flight?") is None
    assert _eval("Is premium economy allowed for L5 on domestic routes?") is None

    # Multi-part: advance booking + fare threshold / approval / class -> MUST pass to LLM
    assert _eval("When should I book a flight ahead of time, and above what price do I need sign-off?") is None
    assert _eval("How early must I buy domestic airfare and which class does L2 get?") is None

    # Pure single-part advance booking question -> STILL answered by Tier 0!
    adv = _eval("How many days in advance must domestic air tickets be booked?")
    assert adv is not None and "7" in adv.answer and adv.source_clause == "2.1"


def test_unseen_multi_part_advance_entertainment_and_cross_topic_questions():
    # Multi-part advance: asks BOTH percentage AND settlement -> rule emits ALL parts (50%, 5 working days, 7 days)
    m_adv = _eval("What percentage of a trip can I take as an advance and by when do I settle it?")
    assert m_adv is not None
    assert "50%" in m_adv.answer and "5" in m_adv.answer and "7" in m_adv.answer

    # Pure settlement-only advance question -> STILL answered cleanly with settlement rule
    s_adv = _eval("When must I settle my travel advance after returning?")
    assert s_adv is not None and "7" in s_adv.answer

    # Unseen entertainment with guest count / per-event cap / alcohol -> MUST pass to LLM (rule lacks 10k event cap)
    assert _eval("Taking 6 guests for client dinner as L4, what is the maximum claim?") is None
    assert _eval("What is the overall per event cap for client dinners?") is None
    # Alcohol under client entertainment is explicitly covered by R-ALCOHOL citing both Clause 4.1 and 6.1
    alc_ent = _eval("Does client entertainment cover wine with a customer?")
    assert alc_ent is not None and alc_ent.rule_id == "R-ALCOHOL"
    assert "no" in alc_ent.answer.lower() and "4.1" in alc_ent.answer and "6.1" in alc_ent.answer
    # Specific dollar/rupee dinner event calculation falls through to LLM (rule lacks per-event cap)
    assert _eval("Can I claim a Rs 9,500 client dinner for 4 people as L4?") is None

    # Cross-topic hotel + invoice/GST or hotel + payout -> MUST pass to LLM
    assert _eval("L3 hotel limit in Delhi and what GST documents must I attach?") is None
    assert _eval("What is the submission deadline and how long does payout take after approval?") is None
    assert _eval("Who approves a Rs 18,000 claim and when will the money be credited?") is None
