"""Unified Single-PDF Policy Engine (Round 3 P0 #1):
- Parses ONE combined HR Handbook (.pdf or .md) containing any mix of policies
  (Reimbursement, Leave, WFH, IT Assets, POSH, Relocation, or any new unseen policy).
- Automatically discovers and segments every policy domain present in the document
  (zero manual domain dropdown required!).
- Computes an instant On-the-Spot Policy Diff against the currently active handbook
  (unchanged vs. modified vs. newly added vs. removed policies & clauses).
- Runs a One-Shot Document Judge ONCE at upload time (HR validity gate, conflict/health
  score, and auto-generated verification smoke checks) with zero runtime chat overhead.
- Provides fast deterministic multi-policy query routing across all active policies.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config, llm
from .meter import llm_cost

PART_HEADER_RE = re.compile(
    r"(?m)^(?:#{1,3}\s+)?(?:PART\s+[A-Z0-9]+[:.\-\s]+|SECTION\s+[A-Z0-9]+[:.\-\s]+)?"
    r"([A-Za-z][A-Za-z0-9 &/,\-()]{2,90}"
    r"(?:Policy|Policies|Guidelines?|Standards?|Code\s+of\s+Conduct|Code\s+of\s+Ethics|Handbook|Charter|Procedure|Framework|Responsibility|Conduct|Benefits|Etiquette|Dress\s+Code|Privacy|Security)"
    r"(?:\s*\([^)]+\))?)\s*$",
    re.I,
)
ALLCAPS_SECTION_RE = re.compile(
    r"(?m)^(?:PART\s+[A-Z0-9]+[:.\-\s]+)?([A-Z][A-Z0-9 &/\-()]{5,80})$"
)
MD_CLAUSE_RE = re.compile(r"^#{2,3}\s+(?:Clause\s+|Section\s+|Article\s+)?([A-Za-z]{0,3}\d+(?:\.\d+)+)\s*[-–—:]?\s*(.+)$", re.M | re.I)
PDF_CLAUSE_RE = re.compile(r"(?m)^(?:Section\s+|Clause\s+|Article\s+)?([A-Za-z]{0,3}\d+\.\d+)\s*[-–—:]?\s*([^\n]{2,120})$")
SIMPLE_NUM_HEADING_RE = re.compile(r"(?m)^(?:#{1,3}\s+)?(?:Article\s+|Section\s+|Clause\s+)?(\d{1,2})\.\s+([A-Z][^\n]{2,90})$")
NUM_EXTRACT_RE = re.compile(r"(?:Rs\.?|INR|₹)\s*[\d,]+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:days?|nights?|weeks?|months?|hours?|%|km)\b", re.I)

ROUTE_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "company", "do", "does", "employee",
    "employees", "for", "from", "get", "have", "how", "i", "if", "in", "is", "it", "may", "me",
    "must", "my", "not", "of", "on", "or", "our", "per", "please", "policy", "policies", "rule",
    "rules", "should", "staff", "tell", "that", "the", "their", "this", "to", "us", "we", "what",
    "when", "where", "which", "who", "will", "with", "you", "your",
    "back", "much", "many", "total", "amount", "money", "limit", "limits", "cap", "caps",
    "above", "below", "over", "under", "goes", "exceed", "exceeds", "exceeding", "beyond",
    "days", "day", "year", "month", "months", "expense", "expenses", "claim", "claims",
    "allowance", "approve", "approves", "approval", "approved", "approver", "exception", "exceptions",
    "bill", "bills", "receipt", "receipts", "lost", "missing", "fake", "fraud", "cancel", "cancelled", "cancellation",
    "reimburse", "reimbursed", "reimbursement", "reimbursements",
    "instead", "excluding", "without", "skip", "minus", "only",
    # Hinglish stopwords so filler words never cause domain drift
    "agar", "aur", "baad", "bacha", "bachi", "bas", "bhai", "bhi", "bina", "chahiye", "din",
    "dino", "fir", "haan", "hai", "hain", "ho", "hoga", "hota", "hoti", "hoon", "hum", "ka",
    "kab", "kaise", "karna", "karu", "karun", "kaun", "ke", "ki", "kiska", "kitna", "kitne",
    "kitni", "ko", "kya", "liye", "main", "mat", "mein", "mera", "mere", "meri", "milega",
    "milta", "milte", "mujhe", "nahi", "nhi", "paas", "paise", "par", "pe", "pehle", "phir",
    "raat", "raatein", "sakta", "sakti", "sakte", "se", "sirf", "tak", "toh", "upar", "wapas",
    "yaar", "yeh",
})

CLAIM_CONTINUATION_RE = re.compile(
    r"\b(?:get\s+back|reimburs\w*|claim\s+back|payout|kitn[aei]\s+(?:mileg[aei]|wapas|reimburs\w*|banega|hoga|hota|paise)|"
    r"how\s*m?uch\s+(?:can|will|do|would)\s+(?:i|be)|"
    r"who\s+(?:approves?|signs?\s+off)|kaun\s+approve|kiska\s+approval|"
    r"goes?\s+(?:above|over)\s+(?:the\s+)?(?:limit|cap)|limit\s+se\s+(?:upar|zyada|jyada)|"
    r"exceeds?\s+(?:the\s+)?(?:limit|cap))\b",
    re.I,
)

# Known organizational/HR/social policy archetypes for crisp canonical naming + keyword routing.
# Any heading NOT matching these archetypes is STILL dynamically discovered as a custom policy slug!
POLICY_ARCHETYPES: dict[str, dict[str, Any]] = {
    "reimbursement": {
        "label": "Expense Reimbursement",
        "keywords": [
            "reimbursement", "hotel", "lodging", "accommodation", "meal", "per diem",
            "conveyance", "air travel", "flight", "train", "personal car", "client entertainment",
            "travel advance", "expense claim", "gstin", "minibar", "alcohol", "tips",
        ],
    },
    "leave": {
        "label": "Employee Leave",
        "keywords": [
            "casual leave", "sick leave", "earned leave", "privilege leave", "annual leave",
            "leave encashment", "carry forward", "carry-forward", "maternity", "paternity",
            "parental leave", "medical certificate", "notice period", "leave policy", "pto",
        ],
    },
    "wfh": {
        "label": "Work From Home / Hybrid",
        "keywords": [
            "work from home", "wfh", "remote work", "hybrid work", "home office",
            "broadband allowance", "internet stipend", "telecommute",
        ],
    },
    "social_media": {
        "label": "Social Media & Communications",
        "keywords": [
            "social media", "linkedin", "instagram", "twitter", "facebook", "youtube", "tiktok",
            "public post", "spokesperson", "brand representation", "online conduct", "blogging",
            "hashtags", "confidential information online", "personal account", "press",
        ],
    },
    "social_csr": {
        "label": "Social Responsibility & Volunteering",
        "keywords": [
            "corporate social responsibility", "csr", "social policy", "social responsibility",
            "volunteering", "volunteer leave", "community service", "charity", "donation matching",
            "ngo", "sustainability", "environmental", "social impact", "civic", "pro bono",
        ],
    },
    "dei": {
        "label": "Diversity, Equity & Inclusion",
        "keywords": [
            "diversity", "inclusion", "equity", "dei", "equal opportunity", "non-discrimination",
            "inclusive workplace", "accessibility", "reasonable accommodation", "belonging",
        ],
    },
    "data_privacy": {
        "label": "Data Privacy & Confidentiality",
        "keywords": [
            "data privacy", "confidentiality", "nda", "personal data", "gdpr", "dpdp",
            "information security", "data protection", "password", "phishing", "data breach",
        ],
    },
    "workplace_conduct": {
        "label": "Code of Conduct, Ethics & Moonlighting",
        "keywords": [
            "dress code", "workplace conduct", "code of ethics", "code of conduct", "conflict of interest",
            "moonlighting", "dual employment", "secondary employment", "anti-bribery", "gifts and hospitality",
            "gift limit", "smoking", "alcohol-free workplace", "office etiquette",
        ],
    },
    "probation_exit": {
        "label": "Probation, Appraisal & Exit",
        "keywords": [
            "probation", "confirmation", "performance appraisal", "appraisal cycle", "annual review",
            "mid-year review", "pip", "exit policy", "full and final", "f&f settlement", "notice buyout",
            "resignation", "handover", "offboarding", "relieving letter", "experience letter",
        ],
    },
    "it_asset": {
        "label": "IT & Equipment",
        "keywords": [
            "laptop", "it asset", "hardware", "byod", "device policy", "vpn",
            "software license", "equipment", "cybersecurity",
        ],
    },
    "posh": {
        "label": "Workplace Conduct & POSH",
        "keywords": [
            "posh", "harassment", "internal complaints committee", "icc", "code of conduct",
            "whistleblower", "grievance", "anti-harassment",
        ],
    },
    "relocation": {
        "label": "Relocation & Transfer",
        "keywords": [
            "relocation", "transfer allowance", "moving expense", "house hunting",
            "temporary housing", "shipping household",
        ],
    },
    "benefits": {
        "label": "Health & Employee Benefits",
        "keywords": [
            "health insurance", "group medical", "mediclaim", "provident fund",
            "gratuity", "wellness stipend", "learning budget", "upskilling",
        ],
    },
}

HR_VALIDITY_SIGNALS = frozenset({
    "policy", "policies", "guideline", "guidelines", "standard", "standards", "rule", "rules",
    "employee", "employees", "staff", "personnel", "team", "organization", "organisation",
    "company", "employer", "workplace", "hr", "approval", "approved", "manager", "department",
    "grade", "reimbursement", "leave", "allowance", "entitled", "entitlement", "eligible",
    "eligibility", "days", "claim", "travel", "hotel", "meal", "wfh", "remote", "hybrid",
    "salary", "conduct", "ethics", "benefits", "relocation", "laptop", "working", "compliance",
    "confidential", "confidentiality", "privacy", "social", "media", "community", "volunteer",
    "volunteering", "diversity", "inclusion", "harassment", "discrimination", "prohibited",
    "permitted", "allowed", "violation", "disciplinary", "reporting", "grievance", "responsibility",
    "scope", "purpose", "applicable", "mandatory", "stipend", "insurance", "welfare", "safety",
})


def _slugify_policy(name: str) -> str:
    clean = re.sub(
        r"\b(?:employee|company|corporate|standard|master|handbook|policy|policies|guidelines?|part\s+[a-z0-9]+|section\s+[a-z0-9]+)\b",
        "",
        (name or "").lower(),
    )
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    return clean[:32] or "general_policy"


def infer_policy_type(title: str, text: str, section_heading: str = "", fallback_name: str = "") -> str:
    """Classify ANY clause/section into a canonical policy domain or dynamically discover a custom policy slug."""
    sec_low = (section_heading or "").lower()
    title_low = (title or "").lower()
    combined = f"{sec_low} {title_low} {(text or '').lower()}"

    best_dom = None
    best_score = 0
    for dom, spec in POLICY_ARCHETYPES.items():
        score = 0
        for kw in spec["keywords"]:
            if sec_low and kw in sec_low:
                score += 8
            elif kw in title_low:
                score += 4
            elif kw in combined:
                score += 1
        if score > best_score:
            best_score = score
            best_dom = dom

    if best_dom and best_score >= 2:
        return best_dom

    # Dynamic discovery for ANY brand-new unseen policy (e.g., "Sabbatical Policy", "AI Usage Policy", "Pet Policy")
    if section_heading:
        slug = _slugify_policy(section_heading)
        if slug and slug != "general_policy":
            return slug
    if fallback_name:
        stem = Path(fallback_name).stem
        slug = _slugify_policy(stem)
        if slug and slug != "general_policy":
            return slug
    return best_dom or "general_policy"


def policy_label(domain: str) -> str:
    if domain in POLICY_ARCHETYPES:
        return POLICY_ARCHETYPES[domain]["label"]
    return domain.replace("_", " ").title()


def extract_raw_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf
            doc = pymupdf.open(path)
            raw = "\n".join(page.get_text("text") for page in doc)
            doc.close()
        except ImportError:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            raw = "\n".join(page.extract_text() or "" for page in reader.pages)
        # Strip standard PDF running page footers/headers ("Page 1 of 4", "Confidential Internal HR Document")
        cleaned_lines = [
            ln for ln in raw.splitlines()
            if not re.match(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", ln, re.I)
            and not re.match(r"^\s*Unified\s+Master\s+HR\s+Policy\s+Handbook.*Confidential.*$", ln, re.I)
        ]
        return "\n".join(cleaned_lines)
    return path.read_text(encoding="utf-8")


def parse_unified_text(full_text: str, filename: str = "handbook.md") -> dict[str, Any]:
    """Parse ONE unified HR handbook (.md or .pdf text) into domain-segmented policy chunks.

    Returns:
        {
            "meta": {...},
            "policies": {domain: [{"clause", "title", "text", "domain", "hash"}, ...]},
            "detected_domains": [...],
            "total_chunks": int,
        }
    """
    import yaml

    meta: dict[str, Any] = {}
    body = full_text
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", body, re.S)
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except Exception:
            meta = {}
        body = body[m.end():]

    # Locate top-level PART / Policy / Guidelines / ALL-CAPS PDF headers so clauses inherit their enclosing section
    part_positions: list[tuple[int, str]] = []
    seen_pos: set[int] = set()
    for pm in PART_HEADER_RE.finditer(body):
        heading = pm.group(1).strip()
        if len(heading) >= 5:
            part_positions.append((pm.start(), heading))
            seen_pos.add(pm.start())
    for am in ALLCAPS_SECTION_RE.finditer(body):
        if am.start() in seen_pos:
            continue
        heading = am.group(1).strip()
        # Only treat ALL-CAPS lines with >=2 words as section headers (avoids acronyms/table cells)
        if len(heading.split()) >= 2 and not re.match(r"^(?:CLAUSE|SECTION|TABLE|PAGE|NOTE)\b", heading):
            part_positions.append((am.start(), heading.title()))
            seen_pos.add(am.start())
    part_positions.sort(key=lambda x: x[0])

    def _enclosing_heading(pos: int) -> str:
        cur = ""
        for ppos, htxt in part_positions:
            if ppos <= pos:
                cur = htxt
            else:
                break
        return cur

    # Extract clause blocks (Markdown `## 3.1 Title`, PDF `3.1 Title` / `Clause W1.1`, or `1. Title` numbered sections)
    hits = list(MD_CLAUSE_RE.finditer(body))
    if not hits:
        hits = list(PDF_CLAUSE_RE.finditer(body))
    if not hits:
        simple_hits = list(SIMPLE_NUM_HEADING_RE.finditer(body))
        if len(simple_hits) >= 2:
            hits = simple_hits

    raw_chunks: list[dict[str, Any]] = []
    if hits:
        for i, h in enumerate(hits):
            end = hits[i + 1].start() if i + 1 < len(hits) else len(body)
            # Trim next PART header if it falls inside this chunk's trailing text
            seg_text = body[h.end():end]
            for ppos, _ in part_positions:
                if h.end() < ppos < end:
                    seg_text = body[h.end():ppos]
                    break
            seg_text = seg_text.strip(" \r\n\t-")
            if not seg_text:
                continue
            enc_head = _enclosing_heading(h.start())
            clause_id = h.group(1).strip()
            if "." not in clause_id:
                clause_id = f"{clause_id}.1"
            title = h.group(2).strip()
            dom = infer_policy_type(title, seg_text, enc_head, fallback_name=filename)
            ch_hash = hashlib.sha256(f"{clause_id}|{title}|{seg_text}".encode("utf-8")).hexdigest()[:16]
            raw_chunks.append({
                "domain": dom,
                "clause": clause_id,
                "title": title,
                "text": seg_text,
                "section_heading": enc_head,
                "hash": ch_hash,
            })
    else:
        # Unnumbered PDF/text fallback: split by blank-line paragraphs (inheriting any PART/section header above!)
        para_matches = list(re.finditer(r"(?:^|\n\s*\n)([^\n].*?(?=\n\s*\n|\Z))", body.strip(), re.S))
        idx = 0
        for pm in para_matches:
            part = pm.group(1).strip()
            if len(part) <= 30:
                continue
            # Skip standalone section header lines already captured
            if PART_HEADER_RE.fullmatch(part) or ALLCAPS_SECTION_RE.fullmatch(part):
                continue
            idx += 1
            first_line = part.splitlines()[0][:80].strip("# :-")
            enc_head = _enclosing_heading(pm.start())
            dom = infer_policy_type(first_line, part, enc_head, fallback_name=filename)
            ch_hash = hashlib.sha256(f"1.{idx}|{first_line}|{part}".encode("utf-8")).hexdigest()[:16]
            raw_chunks.append({
                "domain": dom,
                "clause": f"1.{idx}",
                "title": first_line or f"Section {idx}",
                "text": part,
                "section_heading": enc_head,
                "hash": ch_hash,
            })

    policies: dict[str, list[dict[str, Any]]] = {}
    for ch in raw_chunks:
        policies.setdefault(ch["domain"], []).append(ch)

    return {
        "meta": meta,
        "file": filename,
        "policies": policies,
        "detected_domains": sorted(policies.keys()),
        "domain_summaries": [
            {
                "domain": d,
                "label": policy_label(d),
                "chunks": len(policies[d]),
                "clauses": [c["clause"] for c in policies[d]],
            }
            for d in sorted(policies.keys())
        ],
        "total_chunks": len(raw_chunks),
    }


def parse_unified_file(path: Path) -> dict[str, Any]:
    return parse_unified_text(extract_raw_text(path), filename=path.name)


def _chunk_hash(ch: dict[str, Any]) -> str:
    norm_title = re.sub(r"\s+", " ", (ch.get("title") or "")).strip().lower()
    norm_text = re.sub(r"\s+", " ", (ch.get("text") or "")).strip()
    return hashlib.sha256(
        f"{str(ch.get('clause','')).strip().upper()}|{norm_title}|{norm_text}".encode("utf-8")
    ).hexdigest()[:16]


def diff_policy_snapshots(
    old_by_domain: dict[str, list[dict[str, Any]]],
    new_by_domain: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute an instant on-the-spot policy diff across all domains & clauses.

    Identifies:
    - new_policies: brand-new policy types newly entered in this upload
    - removed_policies: policy types present before but absent now
    - unchanged_policies: domains with 100% identical clauses (skip re-embedding!)
    - modified_policies: domains with clause-level added / modified / removed details
    """
    old_domains = set(old_by_domain.keys())
    new_domains = set(new_by_domain.keys())

    new_policies = sorted(new_domains - old_domains)
    removed_policies = sorted(old_domains - new_domains)
    common_domains = sorted(old_domains & new_domains)

    unchanged_policies: list[str] = []
    modified_policies: dict[str, dict[str, Any]] = {}

    for dom in common_domains:
        old_map = {str(c["clause"]): c for c in old_by_domain[dom]}
        new_map = {str(c["clause"]): c for c in new_by_domain[dom]}
        added_clauses = sorted(set(new_map.keys()) - set(old_map.keys()))
        removed_clauses = sorted(set(old_map.keys()) - set(new_map.keys()))
        modified_clauses = []
        unchanged_clauses = []

        for cid in sorted(set(old_map.keys()) & set(new_map.keys())):
            oc, nc = old_map[cid], new_map[cid]
            if _chunk_hash(oc) == _chunk_hash(nc):
                unchanged_clauses.append(cid)
            else:
                old_nums = NUM_EXTRACT_RE.findall(oc.get("text", ""))
                new_nums = NUM_EXTRACT_RE.findall(nc.get("text", ""))
                modified_clauses.append({
                    "clause": cid,
                    "title": nc.get("title", oc.get("title", "")),
                    "old_preview": (oc.get("text") or "")[:180],
                    "new_preview": (nc.get("text") or "")[:180],
                    "old_numbers": old_nums[:8],
                    "new_numbers": new_nums[:8],
                })

        if not added_clauses and not removed_clauses and not modified_clauses:
            unchanged_policies.append(dom)
        else:
            modified_policies[dom] = {
                "label": policy_label(dom),
                "added_clauses": added_clauses,
                "removed_clauses": removed_clauses,
                "modified_clauses": modified_clauses,
                "unchanged_clauses": unchanged_clauses,
            }

    return {
        "new_policies": [{"domain": d, "label": policy_label(d), "chunks": len(new_by_domain[d])} for d in new_policies],
        "removed_policies": [{"domain": d, "label": policy_label(d)} for d in removed_policies],
        "unchanged_policies": [{"domain": d, "label": policy_label(d), "chunks": len(new_by_domain[d])} for d in unchanged_policies],
        "modified_policies": modified_policies,
        "has_changes": bool(new_policies or removed_policies or modified_policies),
        "domains_requiring_reindex": sorted(set(new_policies) | set(modified_policies.keys())),
    }


DOC_JUDGE_SYSTEM = (
    "You are an HR policy document quality auditor. Given a summary of an uploaded document's "
    "detected policy sections, return ONLY valid JSON with keys: "
    '{"is_valid_hr_policy": true|false, "health_score": 0-100, '
    '"warnings": ["short warning"], "smoke_questions": [{"domain": "...", "question": "...", "expected_fact": "..."}]}. '
    "Generate at most 3 warnings and 2-4 crisp smoke_questions covering newly added or key rules."
)


def judge_uploaded_document(
    full_text: str,
    parsed: dict[str, Any],
    diff: dict[str, Any] | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """One-Shot Document Judge: validates and audits an uploaded policy document ONCE on upload.

    Layer 1 (₹0 Deterministic): HR relevance gate, duplicate/empty clause detection, missing
    grade/approval checks, numeric sanity checks, and deterministic smoke Q&As.
    Layer 2 (Optional single small-LLM call): semantic conflict check + verification questions
    (metered transparently as one-time ingestion cost; ₹0 added to runtime queries).
    """
    t0 = time.perf_counter()
    words = re.findall(r"[a-zA-Z]+", (full_text or "").lower())
    word_count = len(words)
    hr_hits = sum(1 for w in words if w in HR_VALIDITY_SIGNALS)
    hr_ratio = hr_hits / max(1, word_count)

    warnings: list[str] = []
    score = 100

    # Gate 1: Reject non-HR / unreadable / junk uploads
    is_valid = True
    if word_count < 25 or parsed.get("total_chunks", 0) == 0:
        is_valid = False
        score = 10
        warnings.append("Document has too little readable text (<25 words) to be a valid HR policy.")
    elif hr_hits < 3 or hr_ratio < 0.015:
        is_valid = False
        score = 20
        warnings.append("Document does not appear to be an HR policy (missing standard HR/policy terminology).")

    # Structural health checks across detected policies
    policies = parsed.get("policies") or {}
    smoke_questions: list[dict[str, str]] = []

    for dom, chs in policies.items():
        seen_clauses: set[str] = set()
        combined_dom_text = " ".join(c.get("text", "") for c in chs).lower()
        for c in chs:
            cid = str(c["clause"])
            if cid in seen_clauses:
                warnings.append(f"[{policy_label(dom)}] Duplicate clause number detected: Clause {cid}.")
                score -= 8
            seen_clauses.add(cid)
            if len((c.get("text") or "").strip()) < 20:
                warnings.append(f"[{policy_label(dom)}] Clause {cid} ({c.get('title','')}) is unusually short.")
                score -= 4

        if dom == "reimbursement":
            missing_grades = [g for g in ("l1", "l2", "l3", "l4", "l5") if not re.search(rf"\b{g}\b", combined_dom_text)]
            if missing_grades:
                warnings.append(f"[Expense Reimbursement] Grades not explicitly mentioned: {', '.join(g.upper() for g in missing_grades)}.")
                score -= 5
            if "approv" not in combined_dom_text:
                warnings.append("[Expense Reimbursement] No approval workflow or approver owner detected.")
                score -= 6
            smoke_questions.append({
                "domain": "reimbursement",
                "question": "What is the hotel limit for L3 in a Metro city?",
                "expected_fact": "Clause 3.1 hotel cap",
            })
        elif dom == "leave":
            if "approv" not in combined_dom_text and "notice" not in combined_dom_text:
                warnings.append("[Employee Leave] No leave approval or advance notice requirement detected.")
                score -= 5
            smoke_questions.append({
                "domain": "leave",
                "question": "How many days of casual leave and sick leave do employees get?",
                "expected_fact": "Casual & sick leave days",
            })
        else:
            first_c = chs[0]
            smoke_questions.append({
                "domain": dom,
                "question": f"What does the {policy_label(dom)} policy say about {first_c.get('title', 'eligibility')}?",
                "expected_fact": f"Clause {first_c.get('clause')}",
            })

    # Optional single-call LLM semantic audit (ONLY when valid and GROQ_API_KEY configured)
    llm_cost_inr = 0.0
    llm_model = None
    in_tok = 0
    out_tok = 0
    if is_valid and use_llm and os.environ.get("GROQ_API_KEY"):
        try:
            digest_lines = []
            for dom, chs in policies.items():
                digest_lines.append(f"=== POLICY: {dom} ({policy_label(dom)}) ===")
                for c in chs[:10]:
                    digest_lines.append(f"- Clause {c['clause']} ({c['title']}): {(c['text'] or '')[:170]}")
            diff_note = ""
            if diff:
                np_names = [p["domain"] for p in diff.get("new_policies", [])]
                mod_names = list((diff.get("modified_policies") or {}).keys())
                diff_note = f"\nNEW POLICIES: {np_names}\nMODIFIED POLICIES: {mod_names}"
            prompt = "\n".join(digest_lines)[:4200] + diff_note
            llm_model = config.resolve_model("small")
            raw, in_tok, out_tok = llm.complete(llm_model, DOC_JUDGE_SYSTEM, prompt, max_tokens=320, temperature=0.0)
            llm_cost_inr = llm_cost(llm_model, in_tok, out_tok)
            jm = re.search(r"\{.*\}", raw, re.S)
            if jm:
                data = json.loads(jm.group(0))
                if data.get("is_valid_hr_policy") is False:
                    is_valid = False
                    score = min(score, 25)
                if isinstance(data.get("health_score"), (int, float)):
                    score = int(round(0.5 * score + 0.5 * max(0, min(100, float(data["health_score"])))))
                for w in (data.get("warnings") or [])[:3]:
                    ws = str(w).strip()
                    if ws and ws not in warnings:
                        warnings.append(ws)
                llm_smokes = data.get("smoke_questions") or []
                if llm_smokes:
                    smoke_questions = [
                        {
                            "domain": str(sq.get("domain") or "reimbursement"),
                            "question": str(sq.get("question") or ""),
                            "expected_fact": str(sq.get("expected_fact") or ""),
                        }
                        for sq in llm_smokes[:4]
                        if sq.get("question")
                    ] or smoke_questions
        except Exception:
            pass

    score = max(0, min(100, score))
    return {
        "is_valid_hr_policy": is_valid,
        "health_score": score,
        "word_count": word_count,
        "detected_policies": [policy_label(d) for d in parsed.get("detected_domains", [])],
        "warnings": warnings,
        "smoke_questions": smoke_questions[:4],
        "judged_once": True,
        "model": llm_model or "deterministic",
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "cost_inr": round(llm_cost_inr, 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@dataclass
class PolicyRouteResult:
    domain: str
    confidence: float
    multi_domain: bool = False
    candidate_domains: list[str] | None = None


def route_query_across_policies(
    message: str,
    active_domains: list[str],
    chunks_by_domain: dict[str, list[dict[str, Any]]] | None = None,
    default_domain: str = "reimbursement",
    previous_domain: str | None = None,
) -> PolicyRouteResult:
    """Fast deterministic ₹0 policy-type router across all currently active policies.

    Supports Reimbursement, Leave, and ANY newly discovered policy in the uploaded handbook
    while keeping follow-ups locked on `previous_domain` unless a clear new topic is named.
    """
    active = [d for d in active_domains if d]
    if not active:
        return PolicyRouteResult(domain=default_domain, confidence=1.0, candidate_domains=[default_domain])
    if len(active) == 1:
        return PolicyRouteResult(domain=active[0], confidence=1.0, candidate_domains=[active[0]])

    low = (message or "").lower()
    try:
        from . import intent as _intent
        norm_msg = _intent.normalize_typos(message or "", chunks_by_domain=chunks_by_domain)
        low = norm_msg.lower()
    except Exception:
        pass
    msg_toks = {t for t in re.findall(r"[a-z0-9]+", low) if len(t) >= 3 and t not in ROUTE_STOPWORDS}

    # Pre-compute distinctive token sets per active domain so rare policy words (e.g. "linkedin", "volunteering",
    # "sabbatical", "dress", "pet") route ANY newly uploaded policy accurately with zero hardcoded keywords!
    dom_titles: dict[str, set[str]] = {}
    dom_bodies: dict[str, set[str]] = {}
    doc_freq: dict[str, int] = {}
    for dom in active:
        tset: set[str] = set()
        bset: set[str] = set()
        tset.update(w for w in re.findall(r"[a-z]{3,}", f"{dom.replace('_', ' ')} {policy_label(dom).lower()}") if w not in ROUTE_STOPWORDS)
        if chunks_by_domain and dom in chunks_by_domain:
            for ch in chunks_by_domain[dom]:
                tset.update(w for w in re.findall(r"[a-z]{3,}", (ch.get("title") or "").lower()) if w not in ROUTE_STOPWORDS)
                bset.update(w for w in re.findall(r"[a-z]{3,}", (ch.get("text") or "").lower()) if w not in ROUTE_STOPWORDS)
        dom_titles[dom] = tset
        dom_bodies[dom] = bset
        for w in (tset | bset):
            doc_freq[w] = doc_freq.get(w, 0) + 1

    prev_valid = previous_domain if (previous_domain and previous_domain in active) else None
    n_doms = max(1, len(active))
    scores: list[tuple[float, str, int]] = []

    has_leave_word = bool(re.search(r"\b(?:leave|leaves|sick|casual|earned|maternity|paternity|encash\w*|pto|chutti(?:yan)?|bimaar|bimar|bimari|beemar|vacation|carry[- ]?forward)\b", low))

    for dom in active:
        spec = POLICY_ARCHETYPES.get(dom, {})
        kws = spec.get("keywords", [])
        kw_hits = 0
        for kw in kws:
            # "notice period" belongs to leave ONLY when leave/pto is also mentioned; otherwise probation_exit!
            if dom == "leave" and kw == "notice period" and not has_leave_word:
                continue
            if kw in low:
                kw_hits += 1
        if dom == "leave" and has_leave_word:
            kw_hits += 2
        is_temp_reloc_stay = bool(re.search(r"\btemporary\s+(?:hotel|stay|accommodation|housing)\b", low))
        if dom == "reimbursement" and not is_temp_reloc_stay and re.search(r"\b(?:hotel|stay|night|nights|raat(?:ein|on)?|meal|food|khana|khaana|khane|daaru|daru|sharab|gaadi|gadi|kiraya|flight|flights|airfare|ticket|tickets|train|cab|uber|ola|km|advance|metro|tier[- ]?2|l[1-5]|alcohol|minibar|entertainment|bill|bills|receipt|receipts|invoice|invoices|gstin)\b", low):
            if not re.search(r"\b(?:relocat\w*|broadband|workstation|ergonomic|posh|moonlight\w*|probation|appraisal|buyout)\b", low):
                kw_hits += 1
        elif dom == "reimbursement" and prev_valid in (None, "reimbursement") and not is_temp_reloc_stay and re.search(r"\b(?:claim|reimburs\w*)\b", low):
            if not re.search(r"\b(?:relocat\w*|joining|new\s+location|broadband|workstation|ergonomic|posh|moonlight\w*|probation|appraisal|buyout)\b", low):
                kw_hits += 1
        if dom == "relocation" and (is_temp_reloc_stay or re.search(r"\b(?:relocat\w*|domestic\s+transfer|packing\s+and\s+moving|brokerage|clawback|new\s+location|joining\s+the\s+new)\b", low)):
            kw_hits += 3
        if dom == "wfh" and re.search(r"\b(?:wfh|work\s+from\s+home|ghar\s+se\s+kaam|hybrid\s+work|remote\s+work|broadband|ergonomic|workstation|core\s+office\s+days|work\s+remotely)\b", low):
            kw_hits += 3
        if dom == "posh" and re.search(r"\b(?:posh|sexual\s+harassment|harassment|icc|internal\s+complaints?\s+committee|retaliat\w*)\b", low):
            kw_hits += 3
        if dom == "workplace_conduct" and re.search(
            r"\b(?:moonlight\w*|dual\s+employment|code\s+of\s+conduct|corporate\s+gift|vendor\s+gift|client\s+gift|token\s+gift|"
            r"gift\s+(?:limit|costs?|worth|diya|mila|rakh)|(?:vendor|client)\b.{0,35}\bgift\w*|"
            r"\bgift\w*\b.{0,35}\b(?:vendor|client|rs\.?|inr|₹|accept|declare|bribe|rakh)|"
            r"anti[- ]?bribery|bribe|kickback|dress\s+code|vaping|advisory|teaching\s+roles?)\b",
            low,
        ):
            kw_hits += 3
        if dom == "probation_exit" and re.search(r"\b(?:probation|confirm\w*|appraisal|mid[- ]?year\s+review|pip|buyout|full\s+and\s+final|f&f|fnf|relieving\s+letter|experience\s+letter|exit\s+policy|offboard\w*)\b", low):
            kw_hits += 3
        if dom == "probation_exit" and "notice period" in low and not has_leave_word:
            kw_hits += 3

        # Rare-word lexical bonus works equally well for built-in AND completely unseen custom policies!
        chunk_bonus = 0.0
        for tok in msg_toks:
            rarity = 1.6 if doc_freq.get(tok, 1) == 1 and n_doms > 1 else 0.7
            if tok in dom_titles[dom]:
                chunk_bonus += 1.6 * rarity
            elif tok in dom_bodies[dom]:
                chunk_bonus += 0.9 * rarity
        chunk_bonus = min(8.0, chunk_bonus)

        # Gentle topic continuity bonus when the current message has real lexical overlap with previous_domain
        continuity_bonus = 2.0 if (prev_valid and dom == prev_valid and (kw_hits > 0 or chunk_bonus >= 0.9)) else 0.0

        total = kw_hits * 1.5 + chunk_bonus + continuity_bonus
        scores.append((total, dom, kw_hits))

    scores.sort(reverse=True)
    top_s, top_d, top_kw = scores[0]

    # Follow-up topic stickiness:
    # 1) "reimbursed" / "get back" with no clear new topic stays on current claim discussion (previous_domain).
    if prev_valid and CLAIM_CONTINUATION_RE.search(low):
        other_explicit = [d for (sc, d, kh) in scores if d != prev_valid and kh >= 2]
        if not other_explicit:
            return PolicyRouteResult(domain=prev_valid, confidence=0.85, candidate_domains=[prev_valid])

    # 2) No clear new topic detected -> stay on previous_domain (or default_domain when starting fresh).
    if top_s <= 0.0 or (prev_valid and top_d != prev_valid and top_kw == 0 and top_s < 2.2):
        sticky = prev_valid or (default_domain if default_domain in active else active[0])
        return PolicyRouteResult(domain=sticky, confidence=0.35 if prev_valid else 0.3, candidate_domains=[sticky])

    if len(scores) >= 2:
        sec_s, sec_d, sec_kw = scores[1]
        if sec_s >= 2.2 and top_s >= 2.2 and sec_s >= 0.65 * top_s:
            return PolicyRouteResult(
                domain=top_d,
                confidence=round(min(1.0, top_s / (top_s + sec_s)), 3),
                multi_domain=True,
                candidate_domains=[top_d, sec_d],
            )

    conf = min(1.0, 0.55 + 0.08 * top_s)
    return PolicyRouteResult(domain=top_d, confidence=round(conf, 3), candidate_domains=[top_d])


def synthesize_custom_policy_faqs(domain: str, chunks: list[dict[str, Any]], max_faqs: int = 8) -> list[dict[str, str]]:
    """Build instant zero-LLM Tier 1 FAQ cache entries for ANY newly uploaded policy domain (e.g. Social Media, CSR, WFH)."""
    faqs: list[dict[str, str]] = []
    label = policy_label(domain)
    for ch in chunks[:max_faqs]:
        title = (ch.get("title") or "").strip()
        text = (ch.get("text") or "").strip()
        cid = str(ch.get("clause") or "1.1")
        if not title or not text:
            continue
        # Compact crisp answer citing the exact clause
        concise = text if len(text) <= 280 else text[:275].rsplit(" ", 1)[0] + "..."
        faqs.append({
            "q": f"What is the {label} policy on {title}?",
            "a": f"{concise} (Clause {cid})",
            "source_clause": cid,
        })
    return faqs


def build_dynamic_quick_prompts(chunks_by_domain: dict[str, list[dict[str, Any]]]) -> list[dict[str, str]]:
    """Generate adaptive Chat Quick-Try chips matching whatever policies are currently active (always 4-5 rich options)!"""
    prompts: list[dict[str, str]] = []
    doms = sorted(chunks_by_domain.keys())
    has_reimb = "reimbursement" in chunks_by_domain
    has_leave = "leave" in chunks_by_domain
    custom_doms = [d for d in doms if d not in ("reimbursement", "leave") and chunks_by_domain.get(d)]

    if has_reimb:
        prompts.append({"label": "L3 Over-Cap Hotel (Exception)", "q": "I'm L3 staying in Mumbai at Rs 9,000 per night for 2 nights"})
    if has_leave:
        prompts.append({"label": "12 Days Casual Leave (Over Quota)", "q": "I need 12 days of casual leave this year"})
        prompts.append({"label": "Sick Leave 4 Days", "q": "I need 4 days of sick leave — do I need a medical certificate?"})

    # Automatically surface clean, crisp quick-try chips for active policies!
    crisp_presets = {
        "wfh": ("WFH & Broadband Allowance", "What is the work from home and broadband allowance policy?"),
        "posh": ("POSH Reporting & ICC", "How do I report a POSH complaint and what is the ICC email?"),
        "workplace_conduct": ("Code of Conduct & Gifts", "What is the corporate gift limit and moonlighting policy?"),
        "relocation": ("Relocation Allowance (L4)", "What is the relocation allowance cap for L4?"),
        "probation_exit": ("Notice Period & F&F", "What is the notice period and F&F timeline after confirmation?"),
    }
    for d in custom_doms:
        if d in crisp_presets and (has_reimb or has_leave or len(custom_doms) > 1):
            lbl_s, q_s = crisp_presets[d]
            prompts.append({"label": lbl_s, "q": q_s})
            continue
        chs = chunks_by_domain[d]
        lbl = policy_label(d)
        take_n = 4 if (not has_reimb and not has_leave and len(custom_doms) == 1) else 1
        for ch in chs[:take_n]:
            title = (ch.get("title") or "rules")[:26].rstrip()
            prompts.append({"label": f"{lbl}: {title}", "q": f"What does the {lbl} policy say about {ch.get('title') or lbl}?"})

    if len(prompts) < 5 and has_reimb:
        prompts.append({"label": "Multi-City L4 Hotel Cap", "q": "What is my hotel cap for L4 staying 4 nights in Pune and 3 nights in Mumbai?"})
    if len(prompts) < 5 and has_leave:
        prompts.append({"label": "Leave Encashment Math", "q": "I have 38 earned leave days at year-end. How many can I encash?"})
    if len(prompts) < 5 and has_reimb:
        prompts.append({"label": "L5 5-Night Hotel + Meals", "q": "What is the combined hotel and meal cap for L5 in Bengaluru for 5 nights?"})
        prompts.append({"label": "45-Day Late Claim Rule", "q": "Can I submit an expense claim 45 days after my business trip?"})

    return prompts[:5]
