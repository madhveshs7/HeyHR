"""Item 4: Ask-Type Analysis, General Typo-Tolerant Normalization, Context-Dependence Detection,
and Ask-Aware Grounded Synthesis.

Works at ₹0.00 LLM cost and uses dynamic vocabulary extracted from active policy chunks
(zero hardcoded test sentences). Shared by both cloud_app.py and assistant.py/api.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+")

# Core HR & query vocabulary (supplements dynamic tokens from active policy chunks).
_CORE_HR_VOCAB: frozenset[str] = frozenset({
    "how", "many", "much", "back", "carry", "forward", "night", "nights", "day", "days",
    "month", "months", "year", "years", "week", "weeks",
    "hotel", "stay", "lodging", "accommodation", "meal", "meals", "food", "dinner", "lunch",
    "leave", "leaves", "casual", "sick", "earned", "privilege", "maternity", "paternity", "parental",
    "encash", "encashment", "medical", "certificate", "practitioner",
    "broadband", "internet", "allowance", "ergonomic", "workstation", "hybrid", "remote", "international",
    "relocation", "transfer", "clawback", "packing", "moving", "brokerage", "temporary",
    "probation", "confirmation", "appraisal", "increment", "promotion", "notice", "period",
    "buyout", "settlement", "relieving", "experience", "resign", "resignation",
    "approve", "approves", "approval", "approver", "manager", "department", "finance",
    "documents", "document", "attached", "attach", "invoice", "receipt", "receipts", "gstin",
    "entertainment", "client", "guest", "attendee", "alcohol", "minibar", "laundry",
    "flight", "flights", "economy", "premium", "train", "personal", "conveyance", "intercity",
    "deadline", "submit", "submission", "advance", "payout", "reimburse", "reimbursed", "reimbursement",
    "moonlighting", "conduct", "corporate", "gifts", "bribery", "advisory", "teaching", "competitor",
    "posh", "harassment", "inquiry", "confidential", "retaliation", "complaint", "complaints",
    "consecutive", "separate", "working", "calendar", "eligible", "eligibility", "limit", "limits",
    # Official domestic Indian city names & recognized historical aliases (for general city typo matching)
    "mumbai", "bombay", "delhi", "bengaluru", "bangalore", "chennai", "madras",
    "kolkata", "calcutta", "hyderabad", "pune", "poona", "ahmedabad", "jaipur", "lucknow",
    "chandigarh", "kochi", "cochin", "indore", "bhopal", "patna", "bhubaneswar",
    "thiruvananthapuram", "trivandrum", "nagpur", "surat", "coimbatore", "visakhapatnam",
    "vizag", "vadodara", "baroda", "mysuru", "mysore", "mangaluru", "mangalore",
})

# Common valid English / Hinglish words that must NEVER be rewritten as typos.
_PROTECTED_WORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "done", "each", "else", "even", "ever", "for", "from", "get", "gets",
    "got", "had", "has", "have", "he", "her", "here", "him", "his", "i", "if", "im", "in",
    "into", "is", "it", "its", "just", "let", "like", "make", "may", "me", "might", "more",
    "most", "must", "my", "need", "new", "next", "no", "non", "nor", "not", "now", "of", "off",
    "ok", "okay", "old", "on", "one", "only", "or", "other", "our", "out", "over", "own",
    "paid", "past", "pay", "per", "pls", "please", "put", "right", "same", "say", "see",
    "she", "should", "since", "six", "so", "some", "sorry", "still", "such", "sure", "take",
    "tell", "ten", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "three", "till", "time", "to", "too", "trip", "trips", "two", "under",
    "up", "us", "use", "used", "very", "want", "was", "way", "we", "well", "were", "what",
    "when", "where", "which", "while", "who", "why", "will", "with", "within", "without",
    "work", "would", "yes", "yet", "you", "your",
    # Common conversational adverbs, verbs, and modifiers (must never be typo-rewritten)
    "actually", "instead", "forget", "change", "changed", "meant", "becomes", "become",
    "needed", "required", "abroad", "confirmed", "unused", "planned", "accept", "accepted",
    "exceed", "exceeds", "exceeding", "beyond", "staying", "stayed", "spending", "spent",
    "booked", "booking", "claiming", "claimed", "taking", "taken", "using", "asking",
    "trying", "during", "after", "before", "rather", "either", "neither", "whether",
    "between", "however", "because", "already", "always", "never", "usually", "normally",
    "currently", "earlier", "later", "today", "tomorrow", "yesterday", "annual", "annually",
    "monthly", "weekly", "daily", "total", "separate", "continuous", "single", "double",
    # Short domain abbreviations, common status/condition words & valid nouns (never typo-rewritten)
    "air", "auto", "bill", "bills", "bus", "cab", "cabs", "cap", "caps", "car", "city",
    "claim", "claims", "cost", "costs", "desk", "days", "el", "cl", "sl", "pl", "ev", "fnf",
    "fake", "fee", "fees", "forged", "fraud", "gift", "go", "gst", "gym", "head", "hr", "icc",
    "inr", "isp", "ist", "it", "job", "km", "kms", "late", "lead", "list", "log", "lost",
    "max", "min", "missing", "misplaced", "nda", "ngo", "ola", "own", "pan", "pet", "pip",
    "pto", "refund", "refunds", "rs", "rule", "set", "spa", "stolen", "stressed", "tax",
    "tds", "tip", "tips", "tired", "uber", "usa", "uk", "uae", "vpn", "wfa", "wfh", "wifi",
    "cancel", "canceled", "cancelled", "cancellation", "confused", "worried", "upset",
    # Hinglish function, query & common conversational words (never typo-rewritten)
    "ab", "abhi", "agar", "alag", "apna", "apne", "apni", "aur", "baad", "bacha", "bachi",
    "banega", "bas", "bata", "batado", "bataiye", "batao", "beemar", "bhai", "bhi", "bimaar",
    "bimar", "bimari", "bina", "bagair", "chahta", "chahti", "chahiye", "chaiye", "chalega",
    "chalta", "chhod", "chhodo", "chodo", "chutti", "chuttiyan", "daaru", "daru", "din",
    "dino", "ek", "fir", "gaadi", "gadi", "gaya", "gayi", "ghar", "ha", "haan", "hai",
    "hain", "hata", "hatao", "ho", "hoga", "hogi", "hota", "hoti", "hoon", "hum", "ja",
    "ji", "jyada", "ka", "kaam", "kab", "kaise", "kal", "kam", "kar", "karna", "karne",
    "karni", "karu", "karun", "kaun", "ke", "khana", "khaana", "khane", "kharch", "kharcha",
    "ki", "kiraya", "kiska", "kitna", "kitne", "kitni", "ko", "kuch", "kya", "kyu", "kyun",
    "lagatar", "lagaatar", "lagta", "lagti", "lena", "liye", "mahina", "mahine", "main",
    "mat", "mein", "mera", "mere", "meri", "mila", "milega", "milegi", "milta", "milte",
    "milti", "mujhe", "na", "nahi", "nhi", "paas", "padega", "pahle", "paisa", "paise",
    "par", "pe", "pehle", "phir", "raat", "raatein", "raaton", "raha", "rahi", "rakh",
    "rakha", "rakhna", "rupaye", "saal", "saath", "sab", "sakta", "sakti", "sakte", "se",
    "sharab", "sir", "sirf", "tak", "toh", "upar", "wapas", "wo", "woh", "ya", "yaar",
    "ye", "yeh", "zyada",
    # Non-domestic / short place abbreviations that should never be rewritten
    "blr", "goa", "london", "singapore", "dubai", "tokyo", "paris",
})


def _squeeze_repeats(word: str) -> str:
    return re.sub(r"(.)\1+", r"\1", word)


def _vowels_count(word: str) -> int:
    return sum(1 for c in word if c in "aeiou")


def _damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev2: list[int] | None = None
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, (prev2[j - 2] if prev2 else max_dist + 1) + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev1
        prev1 = curr
    return prev1[lb]


def _is_subsequence(short: str, full: str) -> bool:
    it = iter(full)
    return all(ch in it for ch in short)


def _consonants(word: str) -> str:
    return re.sub(r"[aeiou]", "", word)


def _build_dynamic_vocab(chunks_by_domain: dict[str, list[dict[str, Any]]] | None = None) -> frozenset[str]:
    if not chunks_by_domain:
        return _CORE_HR_VOCAB
    words = set(_CORE_HR_VOCAB)
    for chs in chunks_by_domain.values():
        for ch in chs:
            for tok in _WORD_TOKEN_RE.findall(f"{ch.get('title', '')} {ch.get('text', '')}".lower()):
                if len(tok) >= 4 and tok not in _PROTECTED_WORDS:
                    words.add(tok)
    return frozenset(words)


def _correct_token(tok: str, vocab: frozenset[str]) -> str:
    low = tok.lower()
    if len(low) < 2 or low in vocab or low in _PROTECTED_WORDS:
        return tok
    if re.fullmatch(r"l[1-5]", low):
        return tok
    # Never rewrite a valid English base stem or regular plural of a policy word
    # (e.g. 'settle' when 'settled' is in chunks, 'stipends' when 'stipend' is in chunks).
    if len(low) >= 5 and (
        (low.endswith("e") and (low + "d") in vocab)
        or (low + "ed") in vocab
        or (low + "s") in vocab
        or (low.endswith("s") and low[:-1] in vocab)
    ):
        return tok

    # 1. Exact squeezed-repeat match (e.g. 'hottel'->'hotel', 'kolkatta'->'kolkata', 'caasual'->'casual')
    if len(low) >= 4:
        sq_low = _squeeze_repeats(low)
        sq_hits = [w for w in vocab if len(w) >= 4 and _squeeze_repeats(w) == sq_low]
        if len(sq_hits) == 1:
            return sq_hits[0]

    # 2. General vowel-dropped / consonant-skeleton subsequence match (works for any dropped-vowel typo,
    #    both zero-vowel abbreviations and partially vowel-dropped words like 'reimbrsmnt', 'crtfct', 'clwbck')
    low_v = _vowels_count(low)
    low_cons = _consonants(low)
    if (low_v == 0 and 2 <= len(low) <= 7) or (len(low) >= 4 and len(low_cons) >= 3):
        cands: list[tuple[int, str]] = []
        for w in vocab:
            if w[0] != low[0]:
                continue
            diff = len(w) - len(low)
            if diff <= 0 or diff > 3:
                continue
            if _vowels_count(w) <= low_v:
                continue
            if not _is_subsequence(low, w):
                continue
            # Rank 0: exact consonant skeleton match (all dropped chars are vowels)
            if _consonants(w) == low_cons and (low_v == 0 or diff <= 3):
                cands.append((0, w))
            # Rank 1: 4+ char abbreviation/typo missing vowels + at most 1 consonant, matching start & end letter
            elif len(low) >= 4 and diff <= 2 and w[-1] == low[-1] and _damerau_levenshtein(low_cons, _consonants(w), max_dist=1) <= 1:
                cands.append((1, w))
        if cands:
            cands.sort(key=lambda x: (x[0], len(x[1])))
            best_rank = cands[0][0]
            top_same = [w for r, w in cands if r == best_rank]
            if len(top_same) == 1:
                return top_same[0]
            # Prefer core HR vocabulary on tie (e.g., base singular form)
            core_same = [w for w in top_same if w in _CORE_HR_VOCAB and w.endswith("s") == low.endswith("s")]
            if len(core_same) == 1:
                return core_same[0]

    # 3. Damerau-Levenshtein edit distance match (swaps, insertions, deletions, substitutions)
    if len(low) >= 4:
        best_d = 99
        best_words: list[str] = []
        for w in vocab:
            if len(w) < 4:
                continue
            # Require matching first letter or first-two-letter transposition to avoid wild matches
            same_lead = low[0] == w[0] or (low[0] == w[1] and low[1] == w[0])
            if not same_lead:
                continue
            if len(w) >= 10 and len(low) >= 8:
                max_d = 2
            elif len(w) >= 7 and len(low) >= 6 and low[:2] == w[:2]:
                max_d = 2
            else:
                max_d = 1
            if abs(len(low) - len(w)) > max_d:
                continue
            d = _damerau_levenshtein(low, w, max_dist=max_d)
            if d <= max_d and (d / max(len(low), len(w))) <= 0.25:
                if d < best_d:
                    best_d = d
                    best_words = [w]
                elif d == best_d:
                    best_words.append(w)
        if len(best_words) == 1:
            return best_words[0]
        if len(best_words) > 1:
            prefer_core = [w for w in best_words if w in _CORE_HR_VOCAB]
            pool = prefer_core or best_words
            ends_s = [w for w in pool if w.endswith("s") == low.endswith("s")]
            if len(ends_s) == 1:
                return ends_s[0]
            if len(pool) == 1:
                return pool[0]

    return tok


def normalize_typos(message: str, chunks_by_domain: dict[str, list[dict[str, Any]]] | None = None) -> str:
    """General typo-tolerant normalization against active policy vocabulary (₹0 LLM cost)."""
    if not message or not message.strip():
        return message
    vocab = _build_dynamic_vocab(chunks_by_domain)

    def _repl(m: re.Match) -> str:
        word = m.group(0)
        # Don't rewrite ALL-CAPS acronyms (GST, GSTIN, POSH, WFH, PIP, USA)
        if word.isupper() and len(word) >= 2:
            return word
        corrected = _correct_token(word, vocab)
        if corrected == word:
            return word
        if word[0].isupper():
            return corrected.capitalize()
        return corrected

    return _WORD_TOKEN_RE.sub(_repl, message)


# ---- Ask-Type & Context-Dependence Analysis ----

_WHO_RE = re.compile(
    r"^\s*(?:who\b|whose\b|which\s+(?:role|person|team|authority|committee|approver)\b)"
    r"|\b(?:who\s+(?:approves?|needs?\s+to\s+approve|signs?[- ]?off|must\s+(?:approve|sign)|handles?|can\s+approve|gives?\s+approval|should\s+i\s+(?:contact|email|report\s+to))|"
    r"whose\s+(?:approval|sign[- ]?off|permission|clearance|authori[sz]ation|sanction)|"
    r"kiska\s+approval|kis\s+ka\s+approval|kaun\s+approve|kisko\s+(?:bhejna|report|contact|mail|email)|kaun\s+(?:dega|karta|karega|dekhta))\b",
    re.I,
)

_YES_NO_RE = re.compile(
    r"^\s*(?:(?:and|so|but|also|actually|wait|well)[,\s]+)?"
    r"(?:can|could|may|do|does|did|is|are|am|will|would|should)\s+"
    r"(?!you\s+(?:tell|explain|show|list|give|calculate)\b)[a-z0-9]"
    r"|\b(?:do\s+i\s+need|does\s+it\s+need|is\s+it\s+(?:allowed|permitted|eligible|reimburs\w*|required|covered)|"
    r"are\s+\w+(?:\s+\w+)?\s+(?:allowed|permitted|eligible|reimburs\w*|claimable|required)|"
    r"can\s+(?:i|l[1-5]|employees?)\s+(?:claim|book|take|accept|work|carry|encash|submit|moonlight|use|get\s+reimburs\w*)|"
    r"can\s+[\w\s]{1,30}\s+be\s+(?:carried|encashed|claimed|reimbursed|submitted|approved|booked|used|extended)|"
    r"lagta\s+hai\s+kya|hoti\s+hai\s*\??$|hota\s+hai\s+kya|hoga\s+kya|hogi\s+kya|milega\s+kya|milta\s+hai\s+kya|"
    r"chalega\s+kya|padega\s+kya|chahiye\s+kya|allowed\s+hai\s+kya|rakh\s+sakt[aei]|claim\s+kar\s+sakt[aei]|le\s+sakt[aei]|"
    r"kya\s+(?:main|mein|hum|yeh|ye|unused|casual|sick|earned|international|alcohol|medical|hotel|cab|food|gift)\b|"
    r"eligible\s+for\s+[\w\s]+\?)\b",
    re.I,
)

_STEPS_DOCS_RE = re.compile(
    r"\b(?:what\s+(?:documents?|docs|proof|paperwork|bills?|receipts?|attachments?)\s+(?:are|is|must|need|should|do\s+i)|"
    r"which\s+(?:documents?|docs|proof)|"
    r"(?:documents?|docs|proof)\s+(?:are\s+)?(?:needed|required|must\s+be\s+attached)|"
    r"how\s+(?:do\s+i|to)\s+(?:file|submit|claim|report|apply|request|settle)|"
    r"kaunse\s+(?:documents?|bills?|receipts?|proof)|kaise\s+(?:claim|submit|file|apply|report)|"
    r"what\s+(?:are\s+the\s+)?steps?\b|where\s+(?:do\s+i|to)\s+(?:report|file|submit))\b",
    re.I,
)

_DEADLINE_RE = re.compile(
    r"\b(?:when\s+(?:is|are|do|does|must|will|should)|"
    r"by\s+when\b|"
    r"(?:last|due)\s+date\b|cut[- ]?off\b|time\s+limit\b|aakhri\s+tareekh\b|"
    r"how\s+long\s+(?:is|does|do\s+i\s+have|before|to\s+(?:submit|file|claim|settle|complete))|"
    r"how\s+many\s+days\s+(?:do\s+i\s+have\s+)?to\s+(?:submit|file|claim)|"
    r"(?:submission\s+|claim\s+|filing\s+)?deadline\b|"
    r"clawback\s+period|notice\s+period|probation\s+(?:duration|period)|"
    r"(?:payout|settlement|inquiry|f&f|fnf)\s+(?:timeline|time|days?|paid)|"
    r"within\s+how\s+many\s+(?:days?|months?|weeks?)|"
    r"kab\s+tak|kitne\s+(?:din|dino|months?|mahine|mahino)\s+(?:ka|ke|mein|ke\s+andar|tak|baad|pehle))\b",
    re.I,
)

_AMOUNT_RE = re.compile(
    r"\b(?:how\s+much|how\s+many\s+(?:days?|weeks?|nights?|months?)|"
    r"(?:hotel|meal|food|relocation|entertainment|broadband|workstation|ergonomic|gift)\s+(?:cap|limit|allowance|rate|budget)|"
    r"(?:cap|limit|allowance|rate|total)\s+(?:for|in|of)\b|"
    r"get\s+back|reimburs(?:ed|ement)\s+(?:amount|total|cap|limit)|"
    r"can\s+(?:i|we)\s+(?:get\s+back|encash|be\s+reimbursed)|"
    r"kitn[aei]\s+(?:mileg[aei]|milt[aei]|milte|wapas|cap|limit|budget|hai|hota|hoga|banega|encash|paise|rupaye|din|dino|days?|raat|raatein|nights?))\b",
    re.I,
)

_OVERVIEW_RE = re.compile(
    r"\b(?:entire\s+policy|full\s+policy|all\s+(?:your\s+|the\s+)?policies|policy\s+(?:overview|summary)|"
    r"summari[sz]e\s+(?:the\s+|our\s+)?(?:\w+\s+){0,2}policy|"
    r"tell\s+me\s+about\s+(?:the\s+|our\s+)?(?:\w+\s+){0,3}policy|"
    r"what\s+is\s+(?:the\s+|our\s+)?(?:\w+\s+){0,3}policy\s*\??$)\b",
    re.I,
)

_CONTEXT_DEPENDENCE_RE = re.compile(
    r"\b(?:that\s+(?:stay|trip|dinner|bill|claim|gift|city|hotel|flight|leave|complaint|role)|"
    r"those\s+(?:nights?|days?|stops?|trips?|bills?)|"
    r"(?:for|on|in|about)\s+(?:that|it|there|them)\b|"
    r"instead\b|actually\b|sorry,?\s+i\s+meant|no,?\s+i\s+meant|forget\s+\d+|"
    r"make\s+it\b|change\s+\w+\s+to\b|what\s+if\b|what\s+about\b|how\s+about\b|"
    r"and\s+(?:after|for|in|if|what)\b|so\s+how\s+much|get\s+back|"
    r"aur\s+(?:\d+|l[1-5]|for|agar|bina|sirf)\b|agar\b|ho\s+toh\b|uske\s+liye\b|iske\s+liye\b|"
    r"bina\s+(?:food|khana|khane|meals?)\b|hata\s*do\b)\b",
    re.I,
)


@dataclass(frozen=True)
class AskAnalysis:
    ask_type: str  # amount | yes_no | who | deadline | steps | overview | general
    context_dependent: bool
    normalized_message: str
    inherited_ask_type: bool = False


def analyze_ask(
    message: str,
    *,
    state: Any = None,
    chunks_by_domain: dict[str, list[dict[str, Any]]] | None = None,
    domain: str | None = None,
) -> AskAnalysis:
    """Determine what the user is specifically asking for (`ask_type`) and whether the turn
    depends on prior conversation context (using the last 4 turns).
    """
    norm = normalize_typos(message or "", chunks_by_domain=chunks_by_domain)
    low = norm.strip().lower()

    # Determine ask_type (ordered from most specific structural ask to general)
    ask_type = "general"
    inherited = False

    if _WHO_RE.search(low):
        ask_type = "who"
    elif _STEPS_DOCS_RE.search(low):
        ask_type = "steps"
    elif _YES_NO_RE.search(low) and not re.search(
        r"\b(?:what|who|when|where|which|how\s+much|how\s+many|how\s+long|kitna|kitne|kitni|get\s+back)\b",
        low,
    ):
        ask_type = "yes_no"
    elif _DEADLINE_RE.search(low):
        # Distinguish "how many days of casual leave per year?" (amount) from "how long is notice period?" (deadline)
        if re.search(r"\b(?:how\s+many\s+(?:casual|sick|earned|privilege|paid|maternity|paternity|leave|wfh)\b|days?\s+(?:per|a)\s+(?:year|week))\b", low):
            ask_type = "amount"
        else:
            ask_type = "deadline"
    elif _AMOUNT_RE.search(low):
        ask_type = "amount"
    elif _OVERVIEW_RE.search(low):
        ask_type = "overview"
    else:
        # Check if this is a stay/calculation statement ("I am L3 staying in Mumbai for 12 nights", "Change Pune to 4 nights")
        if re.search(r"\b(?:l[1-5])\b.*\b\d+\s*(?:nights?|days?|km)\b|\b\d+\s*(?:nights?|days?|km)\b.*\b(?:l[1-5])\b", low):
            ask_type = "amount"
        elif re.search(r"\b(?:broadband|workstation|ergonomic|relocation)\s+(?:allowance|cap|limit)\b", low):
            ask_type = "amount"

    # Multi-turn ask_type inheritance from the last 4 turns for short elliptical / conditional follow-ups
    recent_turns: list[dict[str, str]] = list(getattr(state, "recent_turns", None) or [])
    prev_turn = recent_turns[-1] if recent_turns else None
    same_domain_prev = None
    if recent_turns:
        for t in reversed(recent_turns):
            if domain is None or t.get("domain") == domain:
                same_domain_prev = t
                break

    short_followup = bool(
        re.match(
            r"^\s*(?:what\s+if|and\b|so\b|aur\b|agar\b|toh\b|phir\b|fir\b|sirf\b|bina\b|actually\b|sorry\b|no\b|nahi\b|nhi\b|forget\b|change\b|make\s+it\b|for\s+\d+|l[1-5]\b)",
            low,
        )
        or len(low.split()) <= 6
    )
    if ask_type == "general" and same_domain_prev and short_followup:
        prev_u = same_domain_prev.get("user", "")
        prev_norm = normalize_typos(prev_u, chunks_by_domain=chunks_by_domain).lower()
        if _YES_NO_RE.search(prev_norm) and not _AMOUNT_RE.search(prev_norm):
            ask_type = "yes_no"
            inherited = True
        elif _WHO_RE.search(prev_norm):
            ask_type = "who"
            inherited = True
        elif _DEADLINE_RE.search(prev_norm):
            ask_type = "deadline"
            inherited = True
        elif _AMOUNT_RE.search(prev_norm) or re.search(r"\b\d+\s*(?:nights?|days?|raat(?:ein|on)?|din|dino|km)\b", prev_norm):
            ask_type = "amount"
            inherited = True

    # Context dependence check: NEVER cache context-dependent answers!
    turn_num = int(getattr(state, "turn", 0) or 0) if state is not None else 0
    has_pending = bool(getattr(state, "pending_question", None)) if state is not None else False
    context_dependent = bool(
        has_pending
        or inherited
        or _CONTEXT_DEPENDENCE_RE.search(low)
        or (
            turn_num > 0
            and (
                len(low.split()) <= 5
                or re.match(r"^\s*(?:and|so|also|but|aur|agar|toh|phir|sirf|bina|what\s+about|how\s+about|what\s+if)\b", low)
                or (
                    getattr(state, "grade", None)
                    and not re.search(r"\bl[1-5]\b", low)
                    and getattr(state, "category", None) in ("hotel", "meals", "air", "train", "entertainment")
                )
            )
        )
    )

    return AskAnalysis(
        ask_type=ask_type,
        context_dependent=context_dependent,
        normalized_message=norm,
        inherited_ask_type=inherited,
    )


def ask_types_compatible(query_ask: str, cached_ask: str) -> bool:
    """Ensure a cached FAQ/answer is ONLY served when its ask_type matches what the user asked."""
    qa = (query_ask or "general").lower()
    ca = (cached_ask or "general").lower()
    if qa == ca:
        return True
    # Strict ask types must never cross-match a different ask type (e.g. 'who' != 'amount', 'steps' != 'yes_no')
    strict = {"who", "yes_no", "steps", "deadline", "amount", "overview"}
    if qa in strict and ca in strict:
        return False
    # If user asks a specific strict ask_type (like 'who' or 'yes_no' or 'steps'), do NOT return a generic 'general' entry
    if qa in {"who", "yes_no", "steps", "deadline"} and ca == "general":
        return False
    return True


def format_recent_turns_for_llm(recent_turns: list[dict[str, str]] | None, max_turns: int = 4) -> str:
    """Format up to the last 4 full turns for LLM context (replaces single-turn brief)."""
    turns = list(recent_turns or [])[-max_turns:]
    if not turns:
        return ""
    lines = [f"CONVERSATION HISTORY (last {len(turns)} turns):"]
    for idx, t in enumerate(turns, 1):
        dom = t.get("domain") or "hr"
        u = (t.get("user") or "").replace("\n", " ").strip()[:240]
        a = (t.get("assistant") or "").replace("\n", " ").strip()[:320]
        tag = " (MOST RECENT)" if (len(turns) > 1 and idx == len(turns)) else ""
        lines.append(f'Turn {idx} [{dom}]{tag}: User: "{u}" | Assistant: "{a}"')
    return "\n".join(lines)


def recent_domain_context_blob(recent_turns: list[dict[str, str]] | None, domain: str, max_turns: int = 4) -> str:
    """Concatenate user+assistant text from recent turns in the same domain so rules can resolve follow-up subtopics."""
    turns = [t for t in (recent_turns or [])[-max_turns:] if t.get("domain") == domain]
    if not turns:
        return ""
    return " ".join(f"{t.get('user', '')} {t.get('assistant', '')}" for t in turns).lower()


# ---- Ask-Aware Grounded Offline Synthesis (Never Pastes Raw `Per **Title** (Clause X): ...`) ----

_NEG_SENT_RE = re.compile(
    r"\b(?:non[- ]?reimburs\w*|not\s+(?:be\s+)?(?:reimburs\w*|eligible|permitted|allowed|claimable|covered|payable|included)|"
    r"never\s+(?:be\s+)?(?:reimburs\w*|allowed|permitted|covered)|"
    r"prohibited|excluded|forfeited|disallowed|ineligible|zero[- ]tolerance|"
    r"cannot\s+(?:be|claim|take|encash)|do(?:es)?\s+not\s+(?:carry|cover|apply|include|allow|permit|reimburse)|"
    r"strictly\s+prohibited|borne\s+by\s+the\s+employee)\b",
    re.I,
)
_POS_SENT_RE = re.compile(
    r"\b(?:is\s+reimburs(?:ed|able)|are\s+reimburs(?:ed|able)|may\s+(?:be\s+)?(?:claim|book|take|accept|work|encash|carry|request)|"
    r"is\s+(?:allowed|permitted|eligible|covered|required|mandatory)|are\s+(?:allowed|permitted|eligible|covered|required|mandatory)|"
    r"entitled\s+to|receive\s+\d|up\s+to\s+(?:rs\.?|inr|₹|\d))\b",
    re.I,
)
_DOC_SENT_RE = re.compile(
    r"\b(?:invoice|gstin|receipt|bill|guest\s+list|attendee|certificate|proof|trip\s+log|written|approval|email|declaration)\b",
    re.I,
)
_WHO_SENT_RE = re.compile(
    r"\b(?:reporting\s+manager|department\s+head|finance\s+head|hr|infosec|information\s+security|icc|internal\s+complaints?\s+committee|manager)\b",
    re.I,
)
_TIME_SENT_RE = re.compile(
    r"\b(?:\d+[\s\-]+(?:(?:calendar|working|consecutive)[\s\-]+)?(?:days?|weeks?|months?|years?)|april|october|march)\b",
    re.I,
)
_ABBREV_TAIL_RE = re.compile(r"\b(?:rs|mr|mrs|ms|dr|no|vs|etc|approx|e\.g|i\.e)\.$", re.I)


def _split_complete_sentences(text: str) -> list[str]:
    """Split policy chunk text into complete sentences WITHOUT breaking on PDF line wraps,
    parentheticals, decimals, clause IDs, or abbreviations like 'Rs.'.
    """
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return []

    # Step 1: Group wrapped lines into logical paragraphs / bullet items.
    # Only break on blank lines, explicit bullet markers, or standalone grade-row lines (`L1 ...: ...`, `L5: ...`).
    blocks: list[str] = []
    cur_lines: list[str] = []
    _grade_row_re = re.compile(r"^(?:[-•*]\s+)?L[1-5](?:\s*(?:&|and|,)\s*L[1-5])?\s*:", re.I)
    for ln in raw.split("\n"):
        stripped = ln.strip()
        if not stripped:
            if cur_lines:
                blocks.append(" ".join(cur_lines))
                cur_lines = []
            continue
        is_bullet = bool(re.match(r"^[-•*]\s+", stripped))
        prev_was_grade_row = bool(cur_lines and _grade_row_re.match(cur_lines[0]))
        if (is_bullet or prev_was_grade_row) and cur_lines:
            blocks.append(" ".join(cur_lines))
            cur_lines = [re.sub(r"^[-•*]\s+", "", stripped) if is_bullet else stripped]
        else:
            cur_lines.append(re.sub(r"^[-•*]\s+", "", stripped) if is_bullet else stripped)
    if cur_lines:
        blocks.append(" ".join(cur_lines))

    # Step 2: Split each logical block into complete sentences respecting parentheses & abbreviations.
    sentences: list[str] = []
    for blk in blocks:
        blk = re.sub(r"\s+", " ", blk).strip()
        if not blk:
            continue
        paren_depth = 0
        start = 0
        n = len(blk)
        i = 0
        while i < n:
            ch = blk[i]
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            elif ch in ".!?" and paren_depth == 0:
                # Never split decimals/clause numbers like 3.2 or 1.5
                prev_ch = blk[i - 1] if i > 0 else ""
                next_ch = blk[i + 1] if i + 1 < n else ""
                is_decimal = ch == "." and prev_ch.isdigit() and next_ch.isdigit()
                at_boundary = (i + 1 == n) or next_ch.isspace()
                frag = blk[start : i + 1].strip()
                is_abbrev = ch == "." and bool(_ABBREV_TAIL_RE.search(frag))
                if at_boundary and not is_decimal and not is_abbrev:
                    if frag:
                        sentences.append(frag)
                    j = i + 1
                    while j < n and blk[j].isspace():
                        j += 1
                    start = j
                    i = j
                    continue
            i += 1
        tail = blk[start:].strip()
        if tail:
            sentences.append(tail)

    return sentences


_GRADE_MENTION_RE = re.compile(r"\b(L[1-5])\b", re.I)


def _target_grade_for_query(message: str, state: Any = None) -> str | None:
    """Return the single target grade (L1-L5) for a query, or None if comparing/listing multiple grades."""
    low = (message or "").lower()
    if re.search(r"\b(?:all\s+grades?|each\s+grade|every\s+grade|compare\s+grades?|grade\s+table)\b", low):
        return None
    explicit = [g.upper() for g in _GRADE_MENTION_RE.findall(low)]
    uniq = list(dict.fromkeys(explicit))
    if len(uniq) > 1:
        return None
    if len(uniq) == 1:
        return uniq[0]
    sg = (getattr(state, "grade", None) or "").strip().upper()
    return sg if sg in ("L1", "L2", "L3", "L4", "L5") else None


_QUERY_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "done", "for", "from", "get", "gets", "got", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "may", "me", "might", "more",
    "must", "my", "need", "of", "on", "or", "our", "out", "per", "please", "policy", "policies",
    "rule", "rules", "should", "so", "some", "tell", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "to", "us", "very", "want", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    # Generic HR framing words that appear in every clause and cause false ties over specific subject nouns
    "claim", "claims", "claimed", "claiming", "reimburse", "reimbursed", "reimbursable",
    "reimbursement", "expense", "expenses", "company", "employee", "employees",
})


def synthesize_grounded_offline_answer(
    message: str,
    ask_type: str,
    hits: list[dict[str, Any]],
    *,
    state: Any = None,
) -> str:
    """Build a direct, concise, clause-cited answer from top retrieved chunks when LLM is offline.
    Never cuts a clause mid-sentence, never answers 'Yes' for non-reimbursable/excluded items,
    and NEVER returns another grade's figures when a specific grade is active.
    """
    if not hits:
        return "The active HR policy does not cover this topic. Please contact HR for guidance."

    low = (message or "").lower()
    target_grade = _target_grade_for_query(message, state=state)
    explicit_grade_in_msg = bool(_GRADE_MENTION_RE.search(low))
    grade_relevant_q = bool(
        explicit_grade_in_msg
        or re.search(r"\b(?:cap|caps|limit|limits|allowance|budget|class|tier|grade|eligible|eligibility|relocat\w*)\b", low)
    )
    q_toks = {t for t in _WORD_TOKEN_RE.findall(low) if len(t) >= 3 and t not in _QUERY_STOPWORDS}
    if target_grade and grade_relevant_q:
        q_toks.add(target_grade.lower())

    # Collect complete candidate sentences across top 2 hits
    scored_sents: list[tuple[float, int, str, str, str]] = []
    for rank, h in enumerate(hits[:2]):
        clause = str(h.get("clause") or "")
        title = str(h.get("title") or "")
        raw_text = (h.get("text") or "").strip()
        for s in _split_complete_sentences(raw_text):
            if len(s) < 12:
                continue
            s_low = s.lower()
            sent_grades = {g.upper() for g in _GRADE_MENTION_RE.findall(s_low)}
            # CRITICAL: Never select a sentence/row belonging strictly to OTHER grade(s)!
            if target_grade and sent_grades and target_grade not in sent_grades:
                continue
            s_toks = set(_WORD_TOKEN_RE.findall(s_low)) | {g.lower() for g in sent_grades}
            overlap = len(q_toks & s_toks)
            score = overlap * 2.0 - rank * 0.6
            if target_grade and grade_relevant_q and target_grade in sent_grades:
                score += 4.0
            if ask_type == "steps" and _DOC_SENT_RE.search(s_low):
                score += 3.0
            elif ask_type == "who" and _WHO_SENT_RE.search(s_low):
                score += 3.0
            elif ask_type == "deadline" and _TIME_SENT_RE.search(s_low):
                score += 3.0
            elif ask_type == "yes_no" and (_NEG_SENT_RE.search(s_low) or _POS_SENT_RE.search(s_low)):
                score += 2.0
            elif ask_type == "amount" and re.search(r"(?:rs\.?|inr|₹)\s*[\d,]+|\b\d+\s*(?:days?|weeks?|%|km)\b", s_low):
                score += 2.5
            scored_sents.append((score, overlap, s, clause, title))

    if not scored_sents:
        top = hits[0]
        clean_full = re.sub(r"\s+", " ", (top.get("text") or "").strip()).rstrip(".")
        # Avoid leaking other grades' cap rows when no matching grade sentence was found
        if target_grade:
            top_grades = {g.upper() for g in _GRADE_MENTION_RE.findall(clean_full)}
            if top_grades and target_grade not in top_grades:
                return f"I could not verify {target_grade}-specific limits in the retrieved policy excerpt. Please contact HR for confirmation."
        return f"{clean_full} (Clause {top.get('clause')})."

    scored_sents.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_score, best_overlap, best_sent, best_clause, best_title = scored_sents[0]
    if best_overlap == 0 and len(q_toks) >= 2:
        return "The active HR policy does not specifically cover this topic. Please contact HR directly for guidance."
    # Never borrow an unrelated clause when the user asks about a policy exception/waiver/override
    # and the retrieved sentence does not actually address an exception, waiver, or explicit prohibition.
    asks_exception_or_waiver = bool(
        re.search(r"\b(?:exceptions?|waivers?|waiv(?:e|ing|ed)|overrid(?:e|ing)|exempt(?:ion|s)?)\b", low)
    )
    if asks_exception_or_waiver and not re.search(
        r"\b(?:exceptions?|waivers?|waiv(?:e|ing|ed)|overrid(?:e|ing)|exempt(?:ion|s)?|"
        r"not\s+permitted|not\s+allowed|prohibited|cannot|forfeited|borne\s+by\s+the\s+employee)\b",
        best_sent,
        re.I,
    ):
        return (
            "The active HR policy does not specify who has authority or whether an exception exists "
            "for this request. Please contact HR for guidance."
        )
    best_clean = best_sent.rstrip(".")

    # Format leading phrase strictly by ask_type (NEVER guess "Yes" when negation is present or overlap is weak!)
    if ask_type == "yes_no":
        is_neg = bool(_NEG_SENT_RE.search(best_clean))
        title_neg = bool(_NEG_SENT_RE.search(best_title)) and not bool(_POS_SENT_RE.search(best_clean))
        if re.match(r"^(?:yes|no|it\s+depends)\b", best_clean, re.I):
            return f"{best_clean} (Clause {best_clause})."
        if is_neg or title_neg:
            body = best_clean[0].lower() + best_clean[1:] if len(best_clean) > 1 and not best_clean[:2].isupper() else best_clean
            return f"No — {body} (Clause {best_clause})."
        if _POS_SENT_RE.search(best_clean) and best_overlap >= 1:
            body = best_clean[0].lower() + best_clean[1:] if len(best_clean) > 1 and not best_clean[:2].isupper() else best_clean
            return f"Yes — {body} (Clause {best_clause})."
        return f"{best_clean} (Clause {best_clause})."

    if ask_type == "steps":
        if re.search(r"\b(?:document|attach|proof|receipt|invoice|guest|attendee)\b", low):
            return f"Required items: {best_clean} (Clause {best_clause})."
        return f"{best_clean} (Clause {best_clause})."

    if ask_type == "who":
        # Never slap "<Role> handles this:" onto a prohibition/declined/surrendered-to-HR rule!
        if re.search(r"\b(?:must\s+be\s+(?:politely\s+)?declined|surrendered\s+to\s+hr|prohibited|not\s+permitted|borne\s+by\s+the\s+employee)\b", best_clean, re.I):
            return f"{best_clean} (Clause {best_clause})."
        m_role = _WHO_SENT_RE.search(best_clean)
        if m_role and m_role.start() > 30:
            role_txt = m_role.group(0)
            return f"{role_txt.title()} handles this: {best_clean} (Clause {best_clause})."
        return f"{best_clean} (Clause {best_clause})."

    if ask_type == "deadline":
        m_time = _TIME_SENT_RE.search(best_clean)
        if m_time and m_time.start() > 35:
            return f"{m_time.group(0)} — {best_clean} (Clause {best_clause})."
        return f"{best_clean} (Clause {best_clause})."

    return f"{best_clean} (Clause {best_clause})."


# ---- General Policy-Coverage & Missing-Receipt Assessment ----

_LOST_BILL_RE = re.compile(
    r"\b(?:lost|missing|misplaced|destroyed|damaged|cannot\s+find|can'?t\s+find|don'?t\s+have|no\s+longer\s+have|without\s+(?:a|any|the)?)\b"
    r".{0,35}\b(?:bill|bills|receipt|receipts|invoice|invoices)\b"
    r"|\b(?:bill|bills|receipt|receipts|invoice|invoices)\b.{0,30}\b(?:lost|missing|misplaced|gone|destroyed)\b",
    re.I,
)

# General qualifying condition groups: (query_regex, policy_evidence_regex, topic_label, contact_role)
# Checked dynamically against active policy chunks — if a future policy adds coverage, the evidence regex matches
# and normal policy retrieval answers directly!
_QUALIFYING_CONDITION_CHECKS: tuple[tuple[re.Pattern, re.Pattern, str, str], ...] = (
    (
        re.compile(r"\b(?:fake|forged|forgery|fraud\w*|falsif\w*|fabricat\w*|bogus|tamper\w*|doctored)\b", re.I),
        re.compile(r"\b(?:fake|forged|forgery|fraud\w*|falsif\w*|fabricat\w*|tamper\w*|misrepresent\w*|dishonest)\b", re.I),
        "fake, forged, or fraudulent bills",
        "HR or Finance / Compliance",
    ),
    (
        re.compile(r"\b(?:cancel(?:led|ed|lation|lations|ling)?|reschedul\w*|no[\s\-]?show|unused\s+ticket|refund\w*)\b", re.I),
        re.compile(r"\b(?:cancel(?:led|ed|lation|lations|ling)?|reschedul\w*|no[\s\-]?show|unused\s+ticket|refund\w*)\b", re.I),
        "cancelled travel, cancellation fees, or ticket refunds",
        "HR or Finance",
    ),
    (
        re.compile(r"\b(?:excess\s+baggage|baggage\s+fee|luggage\s+fee|extra\s+baggage|seat\s+selection)\b", re.I),
        re.compile(r"\b(?:baggage|luggage|seat\s+selection)\b", re.I),
        "baggage or seat-selection fees",
        "HR or Finance",
    ),
    (
        re.compile(r"\b(?:speeding|traffic|parking)\s+(?:ticket|tickets|fine|fines|challan|penalty|penalties)\b", re.I),
        re.compile(r"\b(?:fines?\s+and\s+penalt\w*|traffic\s+(?:fine|ticket|penalty)|speeding|parking\s+(?:fine|ticket)|challan)\b", re.I),
        "speeding, traffic, or parking tickets and fines",
        "HR or Finance",
    ),
    (
        re.compile(r"\b(?:electricity|power\s+backup|inverter|ups\b|water\s+bill|ac\s+bill|coworking|co-working)\b", re.I),
        re.compile(r"\b(?:electricity|power\s+backup|inverter|water\s+bill|coworking|co-working)\b", re.I),
        "home electricity, utility bills, or coworking expenses",
        "HR",
    ),
    (
        re.compile(r"\b(?:gym|fitness|club|health\s+club)\s+membership\w*\b", re.I),
        re.compile(r"\b(?:gym\s+membership|fitness\s+membership|wellness\s+stipend)\b", re.I),
        "gym or fitness membership fees",
        "HR",
    ),
)

_INTL_TRAVEL_CUE_RE = re.compile(
    r"\b(?:international|overseas|abroad|foreign|forex|visa|passport|"
    r"london|singapore|dubai|tokyo|paris|new\s+york|san\s+francisco|sydney|toronto|"
    r"zurich|berlin|amsterdam|bangkok|hong\s+kong|usa|uk|uae|europe|australia|"
    r"canada|germany|france|japan|switzerland|malaysia)\b",
    re.I,
)
_WFH_REMOTE_CUE_RE = re.compile(
    r"\b(?:wfh|work\s+from\s+home|remote\s+work|work\s+remotely|working\s+remotely|hybrid)\b",
    re.I,
)
_GENERIC_LEAVE_MODIFIERS: frozenset[str] = frozenset({
    "all", "our", "the", "my", "any", "your", "their", "paid", "annual", "company",
    "employee", "employees", "total", "remaining", "unused", "more", "extra", "types",
    "many", "much", "take", "need", "get", "apply", "for", "of", "about", "what",
    "how", "this", "that", "days", "day", "working", "calendar", "consecutive",
    "casual", "sick", "earned", "privilege", "maternity", "paternity", "parental",
    "medical", "emergency", "planned", "new", "next", "during", "after", "before",
    "without", "some", "few", "half", "full", "notice", "period", "resignation",
})
_POLICY_ASK_FRAME_RE = re.compile(
    r"\b(?:can\s+(?:i|we|employees?)\s+claim|claim\b|reimburs\w*|is\s+.{1,40}\s+covered|"
    r"are\s+.{1,40}\s+covered|does\s+the\s+company\s+(?:pay|cover|reimburse)|"
    r"policy\s+(?:on|for|about)|[a-z]{3,}\s+policy\b)\b",
    re.I,
)
_COVERAGE_FRAMING_WORDS: frozenset[str] = frozenset({
    *_QUERY_STOPWORDS,
    "cover", "covered", "covers", "pay", "paid", "pays", "paying", "cost", "costs",
    "fee", "fees", "charge", "charges", "bill", "bills", "receipt", "receipts",
    "invoice", "invoices", "visit", "trip", "trips", "business", "official", "work",
    "working", "during", "outside", "inside", "home", "office", "client", "grade",
    "limit", "limits", "cap", "caps", "allowance", "allowances", "amount", "amounts",
    "total", "eligible", "eligibility", "allowed", "permitted", "under", "day", "days",
    "night", "nights", "month", "months", "year", "years", "week", "weeks", "time",
    "date", "long", "much", "many", "back", "take", "use", "using", "make", "submit",
    "submitted", "submitting", "file", "filed", "filing", "approve", "approves",
    "approval", "approved", "approver", "manager", "head", "department", "finance",
    "team", "staff", "personal", "own", "new", "old", "annual", "monthly", "daily",
    "weekly", "indian", "india", "city", "cities", "metro", "tier", "other", "standard",
    "regular", "full", "half", "extra", "less", "high", "low", "max", "min", "above",
    "below", "over", "within", "after", "before", "without", "instead", "also", "still",
    "even", "only", "really", "actually", "per", "about", "there", "here", "does",
    "salary", "payroll", "payslip", "insurance", "mediclaim", "esop", "tds", "provident",
})
_COVERED_TOPIC_ROOTS: frozenset[str] = frozenset({
    "hotel", "stay", "lodging", "accommodation", "room",
    "meal", "meals", "food", "dining", "breakfast", "lunch", "dinner",
    "cab", "cabs", "taxi", "taxis", "uber", "ola", "auto", "bus", "conveyance", "intercity",
    "flight", "flights", "airline", "airfare", "economy", "train", "rail", "car", "vehicle", "km", "kms",
    "alcohol", "liquor", "beer", "wine", "drinks", "minibar", "laundry", "spa", "gym", "movie", "tips", "tip",
    "entertainment", "guest", "attendee", "advance", "settle", "settlement", "payout", "deadline", "gst", "gstin",
    "leave", "leaves", "casual", "sick", "earned", "privilege", "maternity", "paternity", "parental",
    "encash", "encashment", "doctor", "medical", "certificate", "illness",
    "wfh", "hybrid", "remote", "broadband", "internet", "wifi", "ergonomic", "workstation", "desk", "chair", "monitor",
    "posh", "harassment", "icc", "retaliation",
    "moonlighting", "freelance", "consulting", "gift", "gifts", "bribe", "dress", "attire", "smoking", "vaping",
    "relocation", "relocate", "relocating", "transfer", "packing", "moving", "brokerage", "clawback",
    "probation", "confirmation", "appraisal", "increment", "promotion", "pip", "resign", "resignation",
    "notice", "buyout", "fnf", "relieving", "experience", "exception", "exceptions",
})


def assess_policy_coverage(
    message: str,
    domain: str,
    hits: list[dict[str, Any]],
    chunks_by_domain: dict[str, list[dict[str, Any]]] | None = None,
    *,
    state: Any = None,
) -> tuple[str, list[str], str] | None:
    """General policy-coverage guard run BEFORE offline synthesis / LLM fallback.

    1) Missing/lost bill or receipt questions: answers directly from active receipt/invoice clauses
       and tells the user who to contact for exceptions.
    2) International / foreign travel check: verifies whether reimbursement/relocation chunks cover
       international travel; if domestic-only, states so honestly instead of citing domestic clauses.
    3) Specific leave sub-type check: if user asks about '<type> leave' not present in active leave
       chunks (e.g. sabbatical, bereavement), states so honestly (adapts if HR adds that clause!).
    4) Qualifying-condition coverage check: fake bills, cancelled flights, baggage, traffic/speeding
       fines, WFH utilities, gym memberships — dynamically verified against active chunks.
    5) General absent-subject check: if a claim/policy question names specific subject noun(s) with
       ZERO presence in any active policy chunk and no covered policy topic, says not covered + HR.
    """
    low = (message or "").lower().strip()
    if not low:
        return None
    all_chunks: list[dict[str, Any]] = []
    if chunks_by_domain:
        for chs in chunks_by_domain.values():
            all_chunks.extend(chs)
    elif hits:
        all_chunks = list(hits)
    all_blob = "\n".join(f"{c.get('title', '')} {c.get('text', '')}" for c in all_chunks)

    # 1. Lost / missing bill or receipt — ground directly in live active receipt clauses!
    if _LOST_BILL_RE.search(low):
        reimb_chunks = list((chunks_by_domain or {}).get("reimbursement") or hits or [])
        cat = getattr(state, "category", None)
        wants_hotel = cat == "hotel" or bool(re.search(r"\b(?:hotel|stay|lodging|gst|gstin)\b", low))
        wants_meal = cat == "meals" or bool(re.search(r"\b(?:meal|food|dinner|lunch|breakfast)\b", low))
        wants_cab = cat == "conveyance" or bool(re.search(r"\b(?:cab|taxi|auto|uber|ola|conveyance|ride)\b", low))
        wants_reloc = domain == "relocation" or bool(re.search(r"\b(?:relocat\w*|moving|packing|brokerage)\b", low))

        bullets: list[str] = []
        clauses: list[str] = []

        def _find_chunk(pred):
            for ch in reimb_chunks:
                if pred(f"{ch.get('title', '')} {ch.get('text', '')}".lower()):
                    return ch
            return None

        if wants_reloc and chunks_by_domain and chunks_by_domain.get("relocation"):
            for ch in chunks_by_domain["relocation"]:
                if "original receipts" in (ch.get("text") or "").lower() or "gst" in (ch.get("text") or "").lower():
                    clauses.append(str(ch["clause"]))
                    bullets.append(f"**Relocation (Clause {ch['clause']}):** Valid GST invoices / original receipts are required for relocation claims.")
                    break
        else:
            if wants_hotel or not (wants_meal or wants_cab):
                ch_h = _find_chunk(lambda s: "gst tax invoice" in s and "hotel" in s)
                if ch_h:
                    clauses.append(str(ch_h["clause"]))
                    bullets.append(f"**Hotel claims (Clause {ch_h['clause']}):** An original GST tax invoice with company GSTIN is mandatory.")
            if wants_meal or not (wants_hotel or wants_cab):
                ch_m = _find_chunk(lambda s: "self-declaration" in s and "meal" in s)
                if ch_m:
                    clauses.append(str(ch_m["clause"]))
                    bullets.append(f"**Meal claims (Clause {ch_m['clause']}):** Itemized bills are required above Rs 300; self-declaration is permitted up to Rs 300/day.")
            if wants_cab or not (wants_hotel or wants_meal):
                ch_c = _find_chunk(lambda s: "receipts are required" in s and ("ride" in s or "conveyance" in s))
                if ch_c:
                    clauses.append(str(ch_c["clause"]))
                    bullets.append(f"**Local conveyance (Clause {ch_c['clause']}):** Receipts are required for single rides above Rs 200.")
            ch_nr = _find_chunk(lambda s: "without receipts" in s)
            if ch_nr:
                clauses.append(str(ch_nr["clause"]))
                bullets.append(f"**General limit (Clause {ch_nr['clause']}):** Expenses without receipts above Rs 500 are not reimbursed.")

        if bullets:
            clauses = list(dict.fromkeys(clauses))
            ans = (
                "The active reimbursement policy sets mandatory receipt rules and does not include a lost-bill waiver for required invoices:\n"
                + "\n".join(f"- {b}" for b in bullets)
                + "\nFor a lost mandatory bill (or duplicate-invoice/exception guidance), please contact **HR or Finance**."
            )
            return ans, clauses, "policy:receipt_rules"
        return (
            "The active HR policy does not state a lost-bill replacement procedure. "
            "Please contact **HR or Finance** for guidance on claiming an expense without the original bill.",
            [],
            "policy:not_covered",
        )

    # 2. International / foreign travel, hotel, or relocation outside domestic India scope
    if (
        domain != "wfh"
        and not _WFH_REMOTE_CUE_RE.search(low)
        and _INTL_TRAVEL_CUE_RE.search(low)
        and re.search(
            r"\b(?:hotel|stay|lodging|night|nights|flight|flights|airfare|travel|trip|meal|meals|per\s*diem|"
            r"relocat\w*|claim|reimburs\w*|limit|cap|expense|allowance|forex|visa|passport|bill|receipt)\b",
            low,
        )
    ):
        travel_chunks = list((chunks_by_domain or {}).get("reimbursement") or []) + list((chunks_by_domain or {}).get("relocation") or [])
        travel_blob = "\n".join(f"{c.get('title', '')} {c.get('text', '')}" for c in (travel_chunks or all_chunks))
        if not re.search(r"\b(?:international|overseas|foreign|forex)\b", travel_blob, re.I):
            scope_clauses = [
                str(c["clause"])
                for c in (chunks_by_domain or {}).get("reimbursement", [])
                if str(c.get("clause")) in ("1.2", "2.1")
            ]
            cite_note = f" (Clauses {', '.join(scope_clauses)})" if scope_clauses else ""
            ans = (
                f"The active HR policy only covers domestic travel and expenses within India{cite_note} "
                "and does not cover international travel, foreign hotel stays, or overseas expenses. "
                "Please contact **HR or Finance** directly for international travel guidance."
            )
            return ans, scope_clauses, "policy:not_covered"

    # 3. Specific leave sub-type not present in active leave chunks (e.g. sabbatical, bereavement, adoption)
    leave_mods = [m for m in re.findall(r"\b([a-z]{3,})\s+leaves?\b", low) if m not in _GENERIC_LEAVE_MODIFIERS]
    if leave_mods:
        leave_chunks = list((chunks_by_domain or {}).get("leave") or [])
        leave_blob = "\n".join(f"{c.get('title', '')} {c.get('text', '')}" for c in (leave_chunks or all_chunks))
        missing_mods = [m for m in leave_mods if not re.search(rf"\b{re.escape(m[:6] if len(m) >= 7 else m)}\w*\b", leave_blob, re.I)]
        if missing_mods:
            mod_lbl = missing_mods[0]
            ans = (
                f"The active leave policy does not cover **{mod_lbl} leave** "
                "(it currently covers casual, sick, earned, and maternity/paternity leave, Clauses L2.1–L4.1). "
                "Please contact **HR** directly for guidance."
            )
            return ans, [], "policy:not_covered"

    # 4. General qualifying-condition coverage check against active policy text
    for q_re, ev_re, topic_label, contact_role in _QUALIFYING_CONDITION_CHECKS:
        if q_re.search(low) and not ev_re.search(all_blob):
            extra = ""
            clauses: list[str] = []
            if re.search(r"\b(?:flight|flights|airfare|air\s+travel|airline)\b", low):
                for ch in (chunks_by_domain or {}).get("reimbursement", []):
                    if "air" in (ch.get("title") or "").lower() or "flight" in (ch.get("text") or "").lower():
                        clauses.append(str(ch["clause"]))
                        extra = (
                            f" (Clause {ch['clause']} only covers domestic flight class, 7-day advance booking, "
                            f"and prior Department Head approval for fares above Rs 15,000)"
                        )
                        break
            ans = (
                f"The active HR policy does not specifically cover **{topic_label}**{extra}. "
                f"Please contact **{contact_role}** directly for guidance."
            )
            return ans, clauses, "policy:not_covered"

    # 5. General absent-subject check for explicit claim/policy coverage questions (e.g. pet grooming, tuition, childcare)
    # Never trigger on timing/duration/deadline queries ("45 days ago") or short anaphoric approval/claim follow-ups
    # ("who approves a claim that size?") where no concrete external subject noun is present.
    has_duration_or_timing = bool(
        re.search(r"\b\d+\s*(?:days?|nights?|months?|weeks?|years?|hours?|km|din|dino|raat)\b|\b(?:ago|deadline|late|overdue|approve|approves|approval)\b", low)
    )
    if _POLICY_ASK_FRAME_RE.search(low) and not has_duration_or_timing:
        raw_toks = _WORD_TOKEN_RE.findall(low)
        has_covered_topic = any(t in _COVERED_TOPIC_ROOTS for t in raw_toks)
        if not has_covered_topic:
            from .state import CITY_ALIASES_BY_CANONICAL
            known_cities = {alias for aliases in CITY_ALIASES_BY_CANONICAL.values() for alias in aliases}
            subject_toks = [
                t for t in raw_toks
                if len(t) >= 3
                and t not in _COVERAGE_FRAMING_WORDS
                and t not in known_cities
                and not re.fullmatch(r"l[1-5]", t)
            ]
            if subject_toks:
                all_low = all_blob.lower()
                any_found = False
                for st in subject_toks:
                    stem = st[:5] if len(st) >= 6 else (st[:-1] if st.endswith("s") and len(st) >= 4 else st)
                    if re.search(rf"\b{re.escape(stem)}\w*\b", all_low):
                        any_found = True
                        break
                if not any_found:
                    topic_phrase = " ".join(subject_toks[:3])
                    ans = (
                        f"The active HR policy does not cover **{topic_phrase}**. "
                        "Please contact **HR or Finance** directly for guidance."
                    )
                    return ans, [], "policy:not_covered"

    return None


# ---- Code-Calculated Figures Passed to LLM & Post-Generation Amount Verifier ----

_CURRENCY_EXTRACT_RE = re.compile(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", re.I)
_BARE_USER_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{2,3})+|\d{3,7})(?![A-Za-z0-9.])"
    r"(?!\s*(?:nights?|days?|weeks?|months?|years?|hours?|mins?|minutes?|km|kms|%|percent|tier))",
    re.I,
)


def _extract_inr_ints(text: str) -> list[int]:
    out: list[int] = []
    for m in _CURRENCY_EXTRACT_RE.finditer(text or ""):
        try:
            out.append(int(round(float(m.group(1).replace(",", "")))))
        except Exception:
            continue
    return out


def _extract_user_mentioned_ints(text: str) -> list[int]:
    """Extract both currency-prefixed and bare rupee-scale numbers stated by the user (e.g. '27,000', '450', '30000')."""
    out = _extract_inr_ints(text)
    for m in _BARE_USER_NUM_RE.finditer(text or ""):
        try:
            v = int(m.group(1).replace(",", ""))
            if v >= 50:
                out.append(v)
        except Exception:
            continue
    return out


@dataclass
class VerifiedFigures:
    prompt_lines: list[str]
    allowed_inr_amounts: set[int]
    required_inr_amounts: list[int]
    fallback_summary: str = ""
    forbidden_inr_amounts: set[int] = field(default_factory=set)

    def format_for_prompt(self) -> str:
        if not self.prompt_lines:
            return ""
        body = "\n".join(f"- {ln}" for ln in self.prompt_lines)
        return (
            "CODE-CALCULATED FIGURES (authoritative figures from the active policy; "
            "when a duration, distance, headcount, or trip total is given, ALWAYS lead with the computed total first, "
            "then the applicable per-unit rate; never substitute or quote caps from other grades or other city tiers):\n"
            f"{body}"
        )


def compute_verified_figures(
    domain: str,
    state: Any,
    message: str,
    *,
    reimb_rules: Any = None,
    leave_rules: Any = None,
    chunks: list[dict[str, Any]] | None = None,
    recent_turns: list[dict[str, str]] | None = None,
    ask_type: str = "general",
) -> VerifiedFigures:
    """Deterministically compute all applicable policy limits & totals in code before invoking the LLM.
    Never authorizes or falls back to another grade's figures when a specific grade is queried.
    """
    lines: list[str] = []
    allowed: set[int] = set()
    forbidden: set[int] = set()
    required: list[int] = []
    fallback_parts: list[str] = []

    dom = (domain or "reimbursement").lower()
    low = (message or "").lower()
    ask = (ask_type or "general").lower()
    allow_amount_fallback = ask != "who"

    # Always authorize amounts explicitly stated by the user (with or without 'Rs') or present in recent user turns
    user_explicit_amts: set[int] = set(_extract_user_mentioned_ints(message))
    for t in (recent_turns or [])[-4:]:
        user_explicit_amts.update(_extract_user_mentioned_ints(t.get("user", "")))
    if getattr(state, "amount", None) is not None:
        try:
            user_explicit_amts.add(int(round(float(state.amount))))
        except Exception:
            pass
    allowed.update(user_explicit_amts)
    # Also authorize 50% advance calculation for any user-stated trip amount
    for ua in list(user_explicit_amts):
        if ua >= 1000:
            allowed.add(int(round(ua * 0.5)))

    target_grade = _target_grade_for_query(message, state=state)
    grade = target_grade
    city_tier = getattr(state, "city_tier", None)
    city_name = getattr(state, "city_name", None)
    nights = getattr(state, "nights", None)
    days = getattr(state, "days", None)
    amount = getattr(state, "amount", None)
    km = getattr(state, "km", None)
    cat = getattr(state, "category", None)
    itinerary = list(getattr(state, "itinerary", None) or [])

    # Only pull non-grade-table chunk amounts into `allowed` when a single grade is active
    grade_table_clauses = {"3.1", "4.1", "R1.1"}
    for ch in (chunks or []):
        cid = str(ch.get("clause") or "").upper()
        if target_grade and cid in grade_table_clauses:
            continue
        for amt in _extract_inr_ints(ch.get("text", "")):
            allowed.add(amt)

    if dom == "reimbursement" and reimb_rules is not None and getattr(reimb_rules, "rules", None) is not None:
        rs = reimb_rules.rules
        hotel_map = {(h.grade.upper(), h.city_tier): h for h in (rs.hotel_limits or [])}
        meal_map = {m.grade.upper(): m for m in (rs.meal_limits_metro or [])}

        # Authorize non-grade policy thresholds; authorize grade caps ONLY for target_grade (or all if no single grade)
        if target_grade:
            own_hotel_caps: set[int] = set()
            other_hotel_caps: set[int] = set()
            for h in (rs.hotel_limits or []):
                if h.grade.upper() == target_grade:
                    if not city_tier or h.city_tier == city_tier:
                        own_hotel_caps.add(int(h.limit_per_night))
                else:
                    other_hotel_caps.add(int(h.limit_per_night))
            allowed.update(own_hotel_caps)

            own_meal_caps: set[int] = set()
            other_meal_caps: set[int] = set()
            for m_rule in (rs.meal_limits_metro or []):
                md_v = int(m_rule.metro_daily)
                nm_v = int(round(m_rule.metro_daily * m_rule.non_metro_pct / 100.0))
                if m_rule.grade.upper() == target_grade:
                    own_meal_caps.update({md_v, nm_v})
                else:
                    other_meal_caps.update({md_v, nm_v})
            allowed.update(own_meal_caps)

            if cat in ("hotel", "trip_options") or re.search(r"\b(?:hotel|stay|lodging|accommodation)\b", low):
                forbidden.update(other_hotel_caps - own_hotel_caps - user_explicit_amts)
            if cat == "meals" or re.search(r"\b(?:meal|meals|food|per[- ]?diem)\b", low):
                forbidden.update(other_meal_caps - own_meal_caps - user_explicit_amts)
        else:
            for h in (rs.hotel_limits or []):
                allowed.add(int(h.limit_per_night))
            for m_rule in (rs.meal_limits_metro or []):
                allowed.add(int(m_rule.metro_daily))
                allowed.add(int(round(m_rule.metro_daily * m_rule.non_metro_pct / 100.0)))

        if rs.air_travel and rs.air_travel.dept_head_threshold_inr:
            allowed.add(int(rs.air_travel.dept_head_threshold_inr))
        if rs.train_and_car and rs.train_and_car.personal_car_per_km:
            allowed.add(int(rs.train_and_car.personal_car_per_km))
        if rs.conveyance:
            if rs.conveyance.cab_manager_approval_above:
                allowed.add(int(rs.conveyance.cab_manager_approval_above))
            if rs.conveyance.receipt_required_above:
                allowed.add(int(rs.conveyance.receipt_required_above))
        if rs.entertainment and rs.entertainment.cap_per_person:
            allowed.add(int(rs.entertainment.cap_per_person))
            allowed.add(10000)
        for band in (rs.approval_chain or []):
            if band.min_inr < 1_000_000_000:
                allowed.add(int(round(band.min_inr)))
            if band.max_inr < 1_000_000_000:
                allowed.add(int(round(band.max_inr)))

        # Multi-segment itinerary calculations
        if len(itinerary) > 1 and grade:
            comb_hotel = 0
            comb_meals = 0
            all_hotel_ok = True
            for seg in itinerary:
                if seg.city_tier and seg.nights:
                    hr = hotel_map.get((grade, seg.city_tier))
                    mr = meal_map.get(grade)
                    place = seg.city_name or seg.city_tier
                    if hr:
                        sub_h = hr.limit_per_night * seg.nights
                        comb_hotel += sub_h
                        allowed.update({hr.limit_per_night, sub_h})
                        lines.append(
                            f"{place} hotel ({grade}, {seg.city_tier}): Rs {hr.limit_per_night:,}/night × {seg.nights} = Rs {sub_h:,} (Clause {hr.source_clause})"
                        )
                    else:
                        all_hotel_ok = False
                    if mr:
                        md = mr.metro_daily if seg.city_tier == "metro" else int(round(mr.metro_daily * mr.non_metro_pct / 100.0))
                        sub_m = md * seg.nights
                        comb_meals += sub_m
                        allowed.update({md, sub_m})
                        lines.append(
                            f"{place} meals ({grade}, {seg.city_tier}): Rs {md:,}/day × {seg.nights} = Rs {sub_m:,} (Clause {mr.source_clause})"
                        )
            if all_hotel_ok and comb_hotel > 0:
                allowed.add(comb_hotel)
                lines.append(f"Combined hotel cap ({grade}): Rs {comb_hotel:,}")
                if cat == "hotel" and allow_amount_fallback:
                    required.append(comb_hotel)
                    fallback_parts.append(f"Combined hotel cap for {grade} is Rs {comb_hotel:,} (Clause 3.1).")
            if comb_meals > 0:
                allowed.add(comb_meals)
                comb_all = comb_hotel + comb_meals
                allowed.add(comb_all)
                band_note = ""
                if rs.approval_chain:
                    for band in rs.approval_chain:
                        if band.min_inr <= comb_all <= band.max_inr:
                            band_note = f" -> approval band: {band.approvers} (Clause {band.source_clause})"
                            break
                lines.append(f"Combined meals cap ({grade}): Rs {comb_meals:,}; hotel + meals combined: Rs {comb_all:,}{band_note}")
        elif grade and city_tier:
            hr = hotel_map.get((grade, city_tier))
            mr = meal_map.get(grade)
            place = city_name or city_tier
            h_tot = None
            m_tot = None
            non_stay_subtopic = bool(
                re.search(
                    r"\b(?:flight|airfare|train|cab|taxi|uber|ola|km|per\s*km|two[- ]?wheeler|motorbike|motorcycle|bike|scooter|scooty|bicycle|car|advance|entertain\w*|alcohol|laundry|minibar|tips?|receipt|deadline)\b",
                    low,
                )
            )
            explicit_hotel_cue = bool(re.search(r"\b(?:hotel|stay|lodging|accommodation|room|raat(?:ein|on)?|night(?:s)?)\b", low))
            explicit_meals_cue = bool(re.search(r"\b(?:meal|meals|food|per[- ]?diem|khana|khaana|khane)\b", low))
            wants_both = (
                (not non_stay_subtopic and cat in ("trip_options", "approval", None))
                or (ask == "who" and not non_stay_subtopic)
                or bool(re.search(r"\b(?:both|combined|together|all|full\s+trip|dono|hotel\s+and\s+(?:meal|food)|meal\w*\s+and\s+hotel)\b", low))
            )
            show_hotel = wants_both or explicit_hotel_cue or (cat == "hotel" and not non_stay_subtopic)
            show_meals = wants_both or explicit_meals_cue or (cat == "meals" and not non_stay_subtopic)
            if hr:
                allowed.add(hr.limit_per_night)
                if nights:
                    h_tot = hr.limit_per_night * nights
                    allowed.add(h_tot)
                    if amount:
                        spent = int(round(amount * nights))
                        reimb = min(spent, h_tot)
                        bears = max(0, spent - h_tot)
                        allowed.update({int(round(amount)), spent, reimb, bears})
                        if show_hotel:
                            lines.append(
                                f"Hotel ({grade}, {place}): cap Rs {hr.limit_per_night:,}/night × {nights} = Rs {h_tot:,}; "
                                f"at Rs {amount:,.0f}/night (total Rs {spent:,}), reimbursed Rs {reimb:,}, employee bears Rs {bears:,} (Clause {hr.source_clause})"
                            )
                        if cat == "hotel" and allow_amount_fallback:
                            required.extend([reimb, bears])
                            fallback_parts.append(
                                f"Rs {reimb:,} is reimbursed and you bear Rs {bears:,} (cap Rs {hr.limit_per_night:,}/night × {nights} = Rs {h_tot:,}, Clause {hr.source_clause})."
                            )
                    else:
                        if show_hotel:
                            lines.append(
                                f"Hotel cap ({grade}, {place}): Rs {hr.limit_per_night:,}/night × {nights} nights = Rs {h_tot:,} (Clause {hr.source_clause})"
                            )
                        if cat == "hotel" and allow_amount_fallback:
                            required.append(h_tot)
                            fallback_parts.append(
                                f"Hotel cap for {grade} in {place} is Rs {hr.limit_per_night:,}/night (Rs {h_tot:,} total for {nights} nights, Clause {hr.source_clause})."
                            )
                else:
                    if show_hotel:
                        lines.append(f"Hotel cap ({grade}, {place}): Rs {hr.limit_per_night:,}/night (Clause {hr.source_clause})")
                    if cat == "hotel" and allow_amount_fallback:
                        fallback_parts.append(f"Hotel cap for {grade} in {place} is Rs {hr.limit_per_night:,}/night (Clause {hr.source_clause}).")
            if mr:
                md = mr.metro_daily if city_tier == "metro" else int(round(mr.metro_daily * mr.non_metro_pct / 100.0))
                allowed.add(md)
                dur = days or nights
                if dur:
                    m_tot = md * dur
                    allowed.add(m_tot)
                    if show_meals:
                        lines.append(f"Meal cap ({grade}, {place}): Rs {md:,}/day × {dur} = Rs {m_tot:,} (Clause {mr.source_clause})")
                    if cat == "meals" and allow_amount_fallback:
                        required.append(m_tot)
                        fallback_parts.append(f"Meal allowance for {grade} in {place} is Rs {md:,}/day (Rs {m_tot:,} total for {dur} days, Clause {mr.source_clause}).")
                else:
                    if show_meals:
                        lines.append(f"Meal cap ({grade}, {place}): Rs {md:,}/day (Clause {mr.source_clause})")
            if h_tot is not None and m_tot is not None:
                combo = h_tot + m_tot
                allowed.add(combo)
                if wants_both or (show_hotel and show_meals):
                    band_note = ""
                    if rs.approval_chain:
                        for band in rs.approval_chain:
                            if band.min_inr <= combo <= band.max_inr:
                                band_note = f" -> approval band: {band.approvers} (Clause {band.source_clause})"
                                break
                    lines.append(f"Combined hotel + meals cap ({grade}, {place}): Rs {combo:,}{band_note}")
            elif ask == "who" and amount is None and rs.approval_chain:
                single_tot = h_tot if h_tot is not None else m_tot
                if single_tot is not None:
                    for band in rs.approval_chain:
                        if band.min_inr <= single_tot <= band.max_inr:
                            lines.append(f"Approval band for Rs {single_tot:,}: {band.approvers} (Clause {band.source_clause})")
                            break
        elif grade and not city_tier and not _INTL_TRAVEL_CUE_RE.search(low):
            # Grade with NO city: compute exact code figures for each city tier for ONLY this grade!
            tier_parts: list[str] = []
            h_clause = "3.1"
            for t_key, t_lbl in (("metro", "Metro"), ("tier2", "Tier-2"), ("other", "Other")):
                hr = hotel_map.get((grade, t_key))
                if hr:
                    h_clause = hr.source_clause
                    allowed.add(hr.limit_per_night)
                    if nights:
                        tot = hr.limit_per_night * nights
                        allowed.add(tot)
                        tier_parts.append(f"{t_lbl}: Rs {hr.limit_per_night:,}/night (Rs {tot:,} for {nights} nights)")
                    else:
                        tier_parts.append(f"{t_lbl}: Rs {hr.limit_per_night:,}/night")
            if tier_parts and (cat == "hotel" or re.search(r"\b(?:hotel|stay|lodging|accommodation)\b", low)):
                summary = f"Hotel limits for {grade} (inclusive of taxes, Clause {h_clause}): " + " | ".join(tier_parts) + "."
                lines.append(summary)
                # Only require all 3 city tiers on self-contained turns (never force all 3 tiers when
                # conversation history already provides a specific city!)
                if allow_amount_fallback and not recent_turns:
                    for t_key in ("metro", "tier2", "other"):
                        if (grade, t_key) in hotel_map:
                            required.append(int(hotel_map[(grade, t_key)].limit_per_night))
                    fallback_parts.append(summary)
            mr = meal_map.get(grade)
            if mr and (cat == "meals" or re.search(r"\b(?:meal|meals|food|per[- ]?diem)\b", low)):
                md_v = int(mr.metro_daily)
                nm_v = int(round(mr.metro_daily * mr.non_metro_pct / 100.0))
                allowed.update({md_v, nm_v})
                msum = (
                    f"Daily meal allowance for {grade} (Clause {mr.source_clause}): "
                    f"Metro Rs {md_v:,}/day | Non-Metro (Tier-2 & Other) Rs {nm_v:,}/day."
                )
                lines.append(msum)
                if allow_amount_fallback and not recent_turns:
                    required.extend([md_v, nm_v])
                    fallback_parts.append(msum)

        non_car_vehicle = bool(
            re.search(r"\b(?:two[- ]?wheelers?|motorcycles?|motorbikes?|bikes?|scooters?|scooty|bicycles?|cycles?)\b", low)
            and not re.search(r"\bcars?\b", low)
        )
        if km is not None and not non_car_vehicle and rs.train_and_car and rs.train_and_car.personal_car_per_km:
            rate = rs.train_and_car.personal_car_per_km
            ctot = int(round(km * rate))
            allowed.update({rate, ctot})
            lines.append(f"Personal car: Rs {rate}/km × {km:g} km = Rs {ctot:,} (Clause {rs.train_and_car.source_clause})")
            if cat == "car" and allow_amount_fallback:
                required.append(ctot)
                fallback_parts.append(f"Personal car reimbursement is Rs {ctot:,} (Rs {rate}/km × {km:g} km, Clause {rs.train_and_car.source_clause}).")

        if amount is not None and rs.approval_chain:
            for band in rs.approval_chain:
                if band.min_inr <= amount <= band.max_inr:
                    lines.append(f"Approval band for Rs {amount:,.0f}: {band.approvers} (Clause {band.source_clause})")
                    break

    elif dom == "leave" and leave_rules is not None and getattr(leave_rules, "rules", None) is not None:
        lr = leave_rules.rules
        lines.append(
            f"Leave quotas: Casual {lr.casual.days_per_year}d (Clause {lr.casual.source_clause}), "
            f"Sick {lr.sick.days_per_year}d / med cert >{lr.sick.med_cert_after_consecutive_days}d (Clause {lr.sick.source_clause}), "
            f"Earned {lr.earned.days_per_year}d/yr max balance {lr.earned.max_accumulated_balance}d (Clause {lr.earned.source_clause}), "
            f"Encashment >{lr.encashment.min_balance_threshold_days}d up to {lr.encashment.max_encash_days_per_year}d/yr (Clause {lr.encashment.source_clause})."
        )
        m_d = re.search(
            r"\b(\d{1,3})\s*(?:earned\s+leave(?:\s+days?)?|earned\s+leaves?|privilege\s+leave(?:\s+days?)?|"
            r"annual\s+leave(?:\s+days?)?|el\b|leaves?|consecutive\s+days?|working\s+days?|din\b|days?)\b"
            r"|\b(?:balance|bachi|remaining|left)\s*(?:is|of|hai)?\s*(\d{1,3})\b",
            low,
        )
        if "encash" in (low + " " + recent_domain_context_blob(recent_turns, "leave")):
            lines.append(
                f"Leave encashment eligibility (Clause {lr.encashment.source_clause}): "
                f"Only earned leave balances above {lr.encashment.min_balance_threshold_days} days at year-end may be encashed "
                f"(max {lr.encashment.max_encash_days_per_year} days/yr); casual and sick leave cannot be encashed "
                f"(always cite Clause {lr.encashment.source_clause} alongside Clauses {lr.casual.source_clause}, {lr.sick.source_clause})."
            )
            if m_d:
                d_val = int(m_d.group(1) or m_d.group(2))
                above_thresh = max(0, d_val - lr.encashment.min_balance_threshold_days)
                elig = min(above_thresh, lr.encashment.max_encash_days_per_year)
                lines.append(
                    f"Encashment calculation for {d_val} earned leave days: "
                    f"{d_val} - {lr.encashment.min_balance_threshold_days} = {above_thresh} days above threshold, "
                    f"capped at {lr.encashment.max_encash_days_per_year} days/yr -> eligible = {elig} days "
                    f"(Clause {lr.encashment.source_clause})"
                )

    elif dom == "relocation" and chunks:
        blob = " ".join(c.get("text", "") for c in chunks)
        cap_pats = {
            "L1": r"L1\s*(?:&|and)\s*L2\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)",
            "L2": r"L1\s*(?:&|and)\s*L2\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)",
            "L3": r"L3\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)",
            "L4": r"L4\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)",
            "L5": r"L5\s*up\s+to\s+(?:rs\.?|inr|₹)\s*([\d,]+)",
        }
        parsed_rel_caps: dict[str, int] = {}
        for g_k, pat in cap_pats.items():
            mc = re.search(pat, blob, re.I)
            if mc:
                parsed_rel_caps[g_k] = int(float(mc.group(1).replace(",", "")))
        if target_grade and target_grade in parsed_rel_caps:
            cap_v = parsed_rel_caps[target_grade]
            allowed.add(cap_v)
            other_rel = {v for k, v in parsed_rel_caps.items() if k != target_grade and v != cap_v}
            forbidden.update(other_rel - user_explicit_amts)
            lines.append(f"Relocation cap for {target_grade}: Rs {cap_v:,} (Clause R1.1)")
            if allow_amount_fallback:
                required.append(cap_v)
                fallback_parts.append(f"Relocation allowance cap for {target_grade} is up to Rs {cap_v:,} (Clause R1.1).")
            user_amts = _extract_inr_ints(message)
            if user_amts:
                req_v = user_amts[0]
                excess = max(0, req_v - cap_v)
                allowed.add(excess)
                lines.append(f"Claim Rs {req_v:,} vs cap Rs {cap_v:,}: excess Rs {excess:,}")

    # Authorize simple derived arithmetic (products & excesses) from policy unit caps + small integer counts
    # mentioned in current or recent user turns (e.g. N days/nights/people/trips, round-trip x2, excess over cap).
    conv_user_blob = " ".join([message] + [t.get("user", "") for t in (recent_turns or [])[-4:]])
    small_counts = {int(m) for m in re.findall(r"\b(\d{1,3})\b", conv_user_blob) if 1 <= int(m) <= 60}
    small_counts.add(2)  # round-trip / 2x multiplier
    base_units = set(allowed)
    for u in list(base_units):
        if u <= 50000:
            for k in small_counts:
                allowed.add(u * k)
    for a in list(user_explicit_amts):
        for b in list(base_units):
            if abs(a - b) > 0:
                allowed.add(abs(a - b))
        for k in small_counts:
            if a <= 50000:
                allowed.add(a * k)
                for b in list(base_units):
                    if b <= 200000 and abs(a * k - b) > 0:
                        allowed.add(abs(a * k - b))
                    if b <= 50000 and abs(a * k - b * k) > 0:
                        allowed.add(abs(a * k - b * k))

    # Never forbid an amount that was explicitly calculated for the target grade or stated by the user
    forbidden -= (allowed & user_explicit_amts)
    if target_grade:
        allowed -= forbidden

    return VerifiedFigures(
        prompt_lines=lines,
        allowed_inr_amounts=allowed,
        required_inr_amounts=list(dict.fromkeys(required)),
        fallback_summary=" ".join(fallback_parts),
        forbidden_inr_amounts=forbidden,
    )


def verify_llm_amounts(
    answer: str,
    verified: VerifiedFigures,
    hits: list[dict[str, Any]],
    message: str,
    recent_turns: list[dict[str, str]] | None = None,
) -> tuple[bool, list[int], str]:
    """Reject any LLM response that outputs another grade's figures OR any currency amount
    not matching code-calculated figures, retrieved policy clauses, or user-stated amounts.
    """
    found = _extract_inr_ints(answer)
    if not found:
        return True, [], ""

    # 1. Hard-reject figures belonging to another grade (even if present in a multi-grade policy clause!)
    if verified.forbidden_inr_amounts:
        other_grade_hits = [amt for amt in found if amt in verified.forbidden_inr_amounts]
        if other_grade_hits:
            return False, other_grade_hits, f"other_grade_amounts_rejected:{other_grade_hits}"

    authorized = set(verified.allowed_inr_amounts)
    for h in (hits or []):
        authorized.update(_extract_inr_ints(h.get("text", "")))
    authorized -= verified.forbidden_inr_amounts
    authorized.update(_extract_user_mentioned_ints(message))
    for t in (recent_turns or [])[-4:]:
        authorized.update(_extract_user_mentioned_ints(t.get("user", "")))

    bad = [amt for amt in found if amt not in authorized]
    if bad:
        return False, bad, f"unverified_llm_amounts:{bad}"

    if verified.required_inr_amounts:
        found_set = set(found)
        missing_req = [req for req in verified.required_inr_amounts if req not in found_set]
        if missing_req:
            return False, missing_req, f"missing_code_calculated_total:{missing_req}"

    return True, [], ""
