"""Spoken-First Crisp Voice Playback Engine (Round 3 P0 #3).

Design Rule:
  NEVER blindly feed raw markdown / clause numbers / bullet tables into TTS!
  Generates a short, warm, comfortable, natural 1-2 sentence spoken version on demand
  (₹0.00 cost on normal text chats, ₹0.00 LLM cost for Tier 0 deterministic scripts,
  and cached by reply hash so repeated listens cost ₹0.00).
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import time
from typing import Any

from . import config, llm
from .meter import llm_cost

_SCRIPT_CACHE: dict[str, dict[str, Any]] = {}
_AUDIO_CACHE: dict[str, bytes] = {}

SPOKEN_SYSTEM = (
    "Rewrite the HR policy answer into a warm, natural, comfortable spoken script for an employee listening to audio. "
    "Rules: 1) Maximum 2 short sentences (under 38 words total). "
    "2) Keep every key rupee amount, day count, and approval requirement exact. "
    "3) Remove all markdown, bullets, brackets, and clause numbers like (Clause 3.1). "
    "4) Say 'rupees' instead of 'Rs' and 'Level 3' instead of 'L3'. Return ONLY the spoken sentences."
)


def _normalize_for_speech(text: str) -> str:
    """Deterministically convert dense HR policy markdown into comfortable, natural speech (₹0.00)."""
    s = (text or "").strip()
    if not s:
        return "I couldn't find an answer to read aloud."

    # Remove markdown formatting & table divider rows
    lines = []
    for ln in s.splitlines():
        t = ln.strip()
        if not t or re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", t):
            continue
        t = re.sub(r"^#{1,4}\s+", "", t)
        t = re.sub(r"^[-*•]\s+", "", t)
        t = re.sub(r"^\d+[.)]\s+", "", t)
        t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
        t = re.sub(r"\*(.+?)\*", r"\1", t)
        t = re.sub(r"`([^`]+)`", r"\1", t)
        lines.append(t)

    joined = " ".join(lines)
    # Remove noisy parenthetical citations & legal filler
    joined = re.sub(r"\(\s*(?:Policy\s+)?Clauses?\s+[A-Za-z0-9.,\s–\-&]+?\)", "", joined, flags=re.I)
    joined = re.sub(r"\(\s*actuals\s+up\s+to\s+cap\s*\)", "", joined, flags=re.I)
    joined = re.sub(r"\(\s*no\s+hotel\s+spend\s+amount[^)]*\)", "", joined, flags=re.I)
    joined = re.sub(r"\(\s*inclusive\s+of\s+GST\s+and\s+taxes\s*\)", "including taxes", joined, flags=re.I)
    joined = re.sub(r"\s*—\s*", ", ", joined)

    # Expand HR & Indian currency abbreviations smoothly for natural listening
    joined = re.sub(r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)\s*/\s*night", r"\1 rupees per night", joined, flags=re.I)
    joined = re.sub(r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)\s*/\s*day", r"\1 rupees per day", joined, flags=re.I)
    joined = re.sub(r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)\s*/\s*km", r"\1 rupees per kilometer", joined, flags=re.I)
    joined = re.sub(r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)", r"\1 rupees", joined, flags=re.I)
    joined = re.sub(r"\bL([1-5])\b", r"Level \1", joined)
    joined = re.sub(r"\b(\d+)\s*×\s*(\d[\d,]*)\s*=\s*", r"\1 times \2, which is ", joined)
    joined = re.sub(r"\bkm\b", "kilometers", joined, flags=re.I)
    joined = re.sub(r"\bGSTIN\b", "GST number", joined)
    joined = re.sub(r"\bHR\b", "H R", joined)
    joined = re.sub(r"\s+([,.;:!?])", r"\1", joined)
    joined = re.sub(r"\s+", " ", joined).strip()

    # Condense cleanly to at most 2 crisp sentences (<= ~48 words) so listening feels effortless
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", joined) if x.strip()]
    picked: list[str] = []
    word_budget = 0
    for sent in sents:
        wc = len(sent.split())
        if not picked:
            picked.append(sent)
            word_budget += wc
        elif len(picked) < 2 and word_budget + wc <= 46:
            picked.append(sent)
            word_budget += wc
        else:
            break

    out = " ".join(picked)
    if out and out[-1] not in ".!?":
        out += "."
    return out


def _special_tier0_spoken(answer: str, rule_id: str | None) -> str | None:
    """Hand-crafted ultra-natural spoken summaries for structured multi-line Tier 0 answers (₹0.00)."""
    if rule_id == "R-MULTI-HOTEL":
        tot = re.search(r"Combined max cap \((L[1-5])\):\s*up to\s*Rs\s*([\d,]+)\s*for\s*(\d+)\s*nights", answer.replace("**", ""), re.I)
        needs_apr = "requires" in answer.lower() and "approval" in answer.lower() and "no long-stay approval" not in answer.lower()
        if tot:
            g = tot.group(1).replace("L", "Level ")
            amt, nights = tot.group(2), tot.group(3)
            apr = " Since this exceeds the consecutive night limit, you'll need prior department head approval." if needs_apr else " No extra long-stay approval is needed."
            return f"For {g}, your combined hotel cap across all stops is up to {amt} rupees for {nights} nights.{apr}"
    if rule_id == "R-COMBO-STAY-MEALS":
        clean = answer.replace("**", "")
        comb = re.search(r"Combined max cap:\s*Rs\s*([\d,]+)", clean, re.I)
        hm = re.search(r"Hotel:\s*Rs\s*([\d,]+)/night", clean, re.I)
        mm = re.search(r"Meals:\s*Rs\s*([\d,]+)/day", clean, re.I)
        if comb and hm and mm:
            return f"Your hotel cap is {hm.group(1)} rupees per night and meals are {mm.group(1)} rupees per day, giving a combined cap of up to {comb.group(1)} rupees."
    if rule_id == "L-OVERVIEW":
        clean = answer.replace("**", "")
        cl = re.search(r"Casual Leave:\s*(\d+)", clean, re.I)
        sl = re.search(r"Sick Leave:\s*(\d+)", clean, re.I)
        el = re.search(r"Earned Leave:\s*(\d+)", clean, re.I)
        if cl and sl and el:
            return f"Each year, you receive {cl.group(1)} casual leaves, {sl.group(1)} paid sick leaves, and {el.group(1)} earned leaves, plus statutory parental leave."
    return None


def build_spoken_script(
    answer: str,
    *,
    tier: int = 0,
    rule_id: str | None = None,
    use_llm_polish: bool = False,
) -> dict[str, Any]:
    """Generate a concise, comfortable spoken script for an assistant response (cached by hash)."""
    key = hashlib.sha256(f"{tier}|{rule_id}|{answer}".encode("utf-8")).hexdigest()[:24]
    if key in _SCRIPT_CACHE:
        cached = dict(_SCRIPT_CACHE[key])
        cached["cached"] = True
        cached["cost_inr"] = 0.0
        return cached

    t0 = time.perf_counter()
    special = _special_tier0_spoken(answer, rule_id)
    if special:
        spoken = special
        method = "tier0_spoken_template"
        cost = 0.0
        in_tok = out_tok = 0
    else:
        spoken = _normalize_for_speech(answer)
        method = "deterministic_speech_normalizer"
        cost = 0.0
        in_tok = out_tok = 0
        # Optional compact small-LLM polish ONLY for long/complex Tier 2/3 replies when explicitly requested
        if use_llm_polish and tier >= 2 and len(answer.split()) > 45 and os.environ.get("GROQ_API_KEY"):
            try:
                model = config.resolve_model("small")
                rewritten, in_tok, out_tok = llm.complete(model, SPOKEN_SYSTEM, answer[:1200], max_tokens=110, temperature=0.1)
                if rewritten and 6 <= len(rewritten.split()) <= 55:
                    spoken = rewritten.strip().strip('"')
                    method = f"llm_spoken_condenser:{model}"
                    cost = llm_cost(model, in_tok, out_tok)
            except Exception:
                pass

    res = {
        "spoken_text": spoken,
        "word_count": len(spoken.split()),
        "method": method,
        "lang": "en-IN",
        "cached": False,
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "cost_inr": round(cost, 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "audio_base64": None,
        "audio_mime": None,
        "playback_mode": "browser_tts",
    }

    # Optional neural TTS if `edge_tts` is installed and reachable (cached by script hash; instant fallback!)
    if os.environ.get("ENABLE_NEURAL_TTS", "0") == "1":
        audio = _try_edge_tts(spoken)
        if audio:
            res["audio_base64"] = base64.b64encode(audio).decode("ascii")
            res["audio_mime"] = "audio/mpeg"
            res["playback_mode"] = "neural_audio"

    _SCRIPT_CACHE[key] = dict(res)
    return res


def _try_edge_tts(spoken_text: str) -> bytes | None:
    h = hashlib.sha256(spoken_text.encode("utf-8")).hexdigest()[:24]
    if h in _AUDIO_CACHE:
        return _AUDIO_CACHE[h]
    try:
        import asyncio
        import edge_tts

        async def _gen() -> bytes:
            comm = edge_tts.Communicate(spoken_text, voice="en-IN-NeerjaNeural", rate="+4%")
            chunks = []
            async for ch in comm.stream():
                if ch["type"] == "audio":
                    chunks.append(ch["data"])
            return b"".join(chunks)

        data = asyncio.run(_gen())
        if data:
            _AUDIO_CACHE[h] = data
            return data
    except Exception:
        return None
    return None
