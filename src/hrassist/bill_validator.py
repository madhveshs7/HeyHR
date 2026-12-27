"""Reimbursement Bill Validation Engine — Preliminary Forensic Audit (Preliminary, needs finance review / Ingenuine)
+ Policy-Grounded Reimbursable Amount Calculator (Hardened per REA Forensic Audit).

Works seamlessly in BOTH local Docker Postgres (`api.py`) and Vercel Serverless (`cloud_app.py`)
with zero heavy dependencies:
- Extracts bill details from PDF (PyMuPDF coordinate-grouped table rows + XMP + %%EOF check,
  with pypdf fallback), Images (Groq Vision LLM + full head/tail EXIF/XMP scan), or TXT.
- Runs 7 forensic authenticity checks:
  1. Document Tampering / Metadata (Photoshop/Canva/etc., Acrobat/LibreOffice post-edit,
     ModDate vs CreationDate delta, XMP metadata, unsigned incremental `%%EOF > 1`)
  2. Visual Authenticity Scan (Groq Vision for images)
  3. Indian GSTIN Validation (format, dummy-PAN block, official mod-36 check digit,
     state-code vs travel-city cross-check under IGST/CGST Sec 12(3))
  4. Arithmetic Integrity (line items + discounts + tax == grand total, subtotal cross-check,
     strict Rs 0.50 rounding tolerance, zero-item bypass protection)
  5. Merchant & Invoice ID completeness
  6. Invoice Date Validity (future/stale date detection)
  7. Duplicate Submission Detection (SHA-256 + invoice composite key, zero filename bypasses,
     optional persistent Neon Postgres registry)
- Calculates exact reimbursable payout using LIVE active `ReimbursementRuleSet` + live WFH cap.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from datetime import date, datetime
from typing import Any, Callable

import httpx

from .rules import ReimbursementRuleSet
from .state import METRO_CITIES, TIER2_CITIES

GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", re.I)
GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DUMMY_PAN_RE = re.compile(r"^(?:([A-Z])\1{4}|FAKE|TEST|DEMO|XXXX|ABCD)|0000|1111|9999", re.I)
INVOICE_RE = re.compile(r"(?:invoice|bill|receipt)\s*(?:no\.?|number|#|id)?\s*[:#\-]?\s*([A-Z0-9][A-Z0-9/\-]{3,24})", re.I)
DATE_ISO_RE = re.compile(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
DATE_DMY_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b")
DATE_TEXT_RE = re.compile(
    r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+(20\d{2})\b",
    re.I,
)
MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
TAMPER_TOOLS = (
    "photoshop", "canva", "gimp", "illustrator", "picsart", "ms paint", "mspaint",
    "sejda", "pdfescape", "ilovepdf", "smallpdf", "foxit editor", "nitro pdf", "inkscape",
    "figma", "snapseed", "lightroom", "paint.net",
)
POST_EDIT_TOOLS = (
    "acrobat", "libreoffice", "ghostscript", "qpdf", "pdf-xchange", "apple preview", "pdfeditor",
)
TRUSTED_INVOICE_PRODUCERS = (
    "zoho", "tally", "razorpay", "sap", "oracle", "opera", "ids next", "jasperreports",
    "itext", "reportlab", "wkhtmltopdf", "pdfkit", "makemytrip", "indigo", "uber", "swiggy", "zomato",
)
CITY_TO_GSTIN_STATE: dict[str, tuple[str, str]] = {
    "mumbai": ("27", "Maharashtra"), "bombay": ("27", "Maharashtra"), "pune": ("27", "Maharashtra"),
    "nagpur": ("27", "Maharashtra"), "thane": ("27", "Maharashtra"), "navi mumbai": ("27", "Maharashtra"),
    "bengaluru": ("29", "Karnataka"), "bangalore": ("29", "Karnataka"), "mysuru": ("29", "Karnataka"), "mangaluru": ("29", "Karnataka"),
    "delhi": ("07", "Delhi"), "new delhi": ("07", "Delhi"),
    "gurugram": ("06", "Haryana"), "gurgaon": ("06", "Haryana"), "faridabad": ("06", "Haryana"),
    "chennai": ("33", "Tamil Nadu"), "coimbatore": ("33", "Tamil Nadu"),
    "hyderabad": ("36", "Telangana"),
    "kolkata": ("19", "West Bengal"),
    "ahmedabad": ("24", "Gujarat"), "surat": ("24", "Gujarat"), "vadodara": ("24", "Gujarat"),
    "jaipur": ("08", "Rajasthan"),
    "kochi": ("32", "Kerala"), "thiruvananthapuram": ("32", "Kerala"),
    "lucknow": ("09", "Uttar Pradesh"), "noida": ("09", "Uttar Pradesh"), "ghaziabad": ("09", "Uttar Pradesh"),
    "chandigarh": ("04", "Chandigarh"),
    "indore": ("23", "Madhya Pradesh"), "bhopal": ("23", "Madhya Pradesh"),
    "bhubaneswar": ("21", "Odisha"), "patna": ("10", "Bihar"), "visakhapatnam": ("37", "Andhra Pradesh"),
    "goa": ("30", "Goa"), "panaji": ("30", "Goa"),
    "guwahati": ("18", "Assam"), "dehradun": ("05", "Uttarakhand"),
    "amritsar": ("03", "Punjab"), "ludhiana": ("03", "Punjab"),
    "ranchi": ("20", "Jharkhand"), "raipur": ("22", "Chhattisgarh"),
}
EXTENDED_NCR_TIER2 = {"gurugram", "gurgaon", "noida", "faridabad", "ghaziabad", "navi mumbai", "thane", "goa", "panaji"}
ALCOHOL_RE = re.compile(r"\b(?:alcohol|liquor|beer|wine|whisky|whiskey|vodka|rum|gin|cocktail|kingfisher|heineken|bar\s+drinks?|scotch|champagne|draught)\b", re.I)
MINIBAR_PERSONAL_RE = re.compile(r"\b(?:minibar|mini[- ]?bar|spa|massage|salon|personal\s+item|cigarette|tobacco|vape|movies?|pay[- ]?tv|gym\s+personal)\b", re.I)
LAUNDRY_RE = re.compile(r"\b(?:laundry|dry\s*clean|pressing)\b", re.I)
TIP_RE = re.compile(r"\b(?:tip|tips|gratuity|staff\s+tip)\b", re.I)
TAX_RE = re.compile(r"\b(?:gst|cgst|sgst|igst|tax|vat|service\s+tax)\b", re.I)
DISCOUNT_RE = re.compile(r"\b(?:discount|rebate|credit\s*note|less\s*:|promo|coupon|corporate\s+disc)\b", re.I)
ROUNDOFF_RE = re.compile(r"\b(?:round[- ]?off|rounding)\b", re.I)
SUBTOTAL_RE = re.compile(r"\b(?:sub[- ]?total|taxable\s+(?:amount|value)|net\s+amount)\b", re.I)
TOTAL_RE = re.compile(r"\b(?:grand\s+total|total\s+payable|net\s+payable|invoice\s+total|bill\s+total|total\s+amount|^total)\b", re.I)

# Verdict constants (passing automated checks are always preliminary pending finance review)
VERDICT_PRELIMINARY = "Preliminary, needs finance review"
VERDICT_INGENUINE = "INGENUINE"

BILL_DOC_CUE_RE = re.compile(
    r"\b(?:invoice|receipt|bill|gstin|gst|cgst|sgst|igst|tax|tariff|sub[- ]?total|grand\s+total|"
    r"total\s+(?:payable|amount|due)|amount\s+paid|fare|ticket|pnr|boarding|folio|room\s+charge|"
    r"broadband|hotel|restaurant|bistro|uber|ola|cab|airlines|rs\.?|inr)\b|₹",
    re.I,
)
NON_BILL_DOC_TYPES = {
    "random_photo", "selfie", "portrait", "meme", "landscape", "pet", "animal",
    "screenshot", "chat_screenshot", "id_card", "non_bill", "other_non_bill",
    "blank", "artwork", "wallpaper", "person", "object",
}


class NonBillDocumentError(ValueError):
    """Raised when an uploaded image or file is not a valid bill, receipt, or invoice."""


def _detect_image_format(raw_bytes: bytes) -> str | None:
    if not raw_bytes or len(raw_bytes) < 12:
        return None
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None

# In-memory duplicate registry (file hash + invoice key) & validated bills log
_SEEN_BILLS: dict[str, dict[str, Any]] = {}
_VALIDATED_BILLS: list[dict[str, Any]] = []


def _gstin_checksum_char(first14: str) -> str:
    """Compute official Indian GSTIN 15th mod-36 check character."""
    total = 0
    for idx, ch in enumerate(first14.upper()):
        val = GSTIN_ALPHABET.index(ch)
        factor = 1 if (idx % 2 == 0) else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    rem = total % 36
    code_point = (36 - rem) % 36
    return GSTIN_ALPHABET[code_point]


def list_validated_bills(limit: int = 30) -> list[dict[str, Any]]:
    return _VALIDATED_BILLS[:limit]


def clear_validated_bills() -> int:
    n = len(_VALIDATED_BILLS)
    _VALIDATED_BILLS.clear()
    _SEEN_BILLS.clear()
    return n


# Valid mod-36 GSTINs for built-in samples
_SAMPLE_HOTEL_GSTIN = "27AAACT3957G1Z" + _gstin_checksum_char("27AAACT3957G1Z")
_SAMPLE_MEAL_GSTIN = "29AABCK4821M1Z" + _gstin_checksum_char("29AABCK4821M1Z")

SAMPLE_BILLS: dict[str, dict[str, Any]] = {
    "genuine_hotel": {
        "id": "genuine_hotel",
        "label": "Sample Hotel Bill (L3 Mumbai · Over-Cap + Minibar)",
        "filename": "Taj_Mumbai_Invoice_INV-2026-8841.txt",
        "grade": "L3",
        "city": "Mumbai",
        "category": "hotel",
        "nights": 2,
        "days_since_trip": 5,
        "content": (
            "THE TAJ GATEWAY HOTEL MUMBAI\n"
            "Apollo Bunder, Colaba, Mumbai, Maharashtra 400001\n"
            f"GSTIN: {_SAMPLE_HOTEL_GSTIN}\n"
            "Invoice No: INV-2026-8841\n"
            "Invoice Date: 15-12-2026\n"
            "Guest: Employee Travel Stay (2 Nights)\n"
            "--------------------------------------------------\n"
            "Deluxe Room Tariff (2 Nights x Rs 5,500) : Rs 11,000.00\n"
            "Room Upgrade Surcharge                   : Rs 1,400.00\n"
            "In-Room Minibar Consumption              : Rs 850.00\n"
            "CGST @ 6%                                : Rs 795.00\n"
            "SGST @ 6%                                : Rs 795.00\n"
            "--------------------------------------------------\n"
            "Grand Total                              : Rs 14,840.00\n"
        ),
    },
    "genuine_meal": {
        "id": "genuine_meal",
        "label": "Sample Restaurant Bill (Alcohol + Tip Cap Check)",
        "filename": "Bistro_Bengaluru_Bill_BLR-4419.txt",
        "grade": "L3",
        "city": "Bengaluru",
        "category": "meals",
        "nights": 1,
        "days_since_trip": 3,
        "content": (
            "KORAMANGALA SPICE BISTRO\n"
            "80 Feet Road, Koramangala, Bengaluru 560034\n"
            f"GSTIN: {_SAMPLE_MEAL_GSTIN}\n"
            "Bill No: BLR-4419\n"
            "Date: 17-12-2026\n"
            "--------------------------------------------------\n"
            "Paneer Tikka & Dal Makhani               : Rs 650.00\n"
            "Butter Naan & Jeera Rice                 : Rs 300.00\n"
            "Kingfisher Ultra Beer (2 Pints)          : Rs 650.00\n"
            "Staff Tip                                : Rs 180.00\n"
            "GST @ 5%                                 : Rs 80.00\n"
            "--------------------------------------------------\n"
            "Grand Total                              : Rs 1,860.00\n"
        ),
    },
    "ingenuine_forged": {
        "id": "ingenuine_forged",
        "label": "Sample Tampered Bill (Fake GSTIN + Math Mismatch)",
        "filename": "Edited_Hotel_Receipt_Photoshop.txt",
        "grade": "L3",
        "city": "Pune",
        "category": "hotel",
        "nights": 2,
        "days_since_trip": 4,
        "simulated_producer": "Adobe Photoshop CC 2025 (Edited)",
        "content": (
            "ROYAL PALACE STAY PUNE\n"
            "GSTIN: 99FAKE0000X1Z9\n"
            "Date: 29-12-2027\n"
            "--------------------------------------------------\n"
            "Room Charges (2 Nights)                  : Rs 4,000.00\n"
            "Tax                                      : Rs 480.00\n"
            "--------------------------------------------------\n"
            "Grand Total                              : Rs 12,500.00\n"
        ),
    },
}


def _parse_amount(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s:
        return None
    is_neg = s.startswith("-") or (s.startswith("(") and s.endswith(")")) or s.upper().endswith("CR")
    cleaned = re.sub(r"[^\d.]", "", s)
    if not cleaned:
        return None
    try:
        val = round(float(cleaned), 2)
        return -val if is_neg else val
    except Exception:
        return None


def _parse_bill_date(text: str) -> date | None:
    m = DATE_ISO_RE.search(text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = DATE_DMY_RE.search(text)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return date(y, mo, d)
        except ValueError:
            try:
                return date(y, d, mo)
            except ValueError:
                pass
    m = DATE_TEXT_RE.search(text)
    if m:
        d, mon_s, y = int(m.group(1)), m.group(2).lower()[:3], int(m.group(3))
        try:
            return date(y, MONTH_MAP[mon_s], d)
        except Exception:
            pass
    return None


def _reconstruct_pdf_rows_from_words(page) -> str:
    """Reconstruct tabular 2-column corporate PDF rows by grouping PyMuPDF words on y-coordinates."""
    words = page.get_text("words") or []
    if not words:
        return page.get_text("text") or ""
    # Sort top-to-bottom, left-to-right
    words.sort(key=lambda w: (round(float(w[1]), 1), float(w[0])))
    rows: list[list[tuple[float, float, str]]] = []
    row_ys: list[float] = []
    for w in words:
        x0, y0, x1, _y1, txt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])
        placed = False
        for i in range(len(row_ys) - 1, -1, -1):
            if abs(y0 - row_ys[i]) <= 3.5:
                rows[i].append((x0, x1, txt))
                placed = True
                break
            if y0 - row_ys[i] > 12.0:
                break
        if not placed:
            row_ys.append(y0)
            rows.append([(x0, x1, txt)])

    out_lines: list[str] = []
    for r in rows:
        r.sort(key=lambda item: item[0])
        parts: list[str] = []
        prev_x1: float | None = None
        for x0, x1, txt in r:
            if prev_x1 is not None:
                gap = x0 - prev_x1
                parts.append("  " if gap > 16.0 else " ")
            parts.append(txt)
            prev_x1 = x1
        line = "".join(parts).strip()
        if line:
            out_lines.append(line)
    return "\n".join(out_lines)


def _extract_pdf_text_and_meta(raw_bytes: bytes) -> tuple[str, dict[str, str]]:
    meta: dict[str, str] = {}
    # Structural PDF forensic signals (incremental updates / digital signatures)
    eof_count = raw_bytes.count(b"%%EOF")
    if eof_count > 0:
        meta["_eof_count"] = str(eof_count)
    if b"/ByteRange" in raw_bytes and b"/Type /Sig" in raw_bytes:
        meta["_has_digital_sig"] = "true"

    try:
        import pymupdf
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        page_texts = [_reconstruct_pdf_rows_from_words(page) for page in doc]
        text = "\n".join(page_texts)
        raw_meta = doc.metadata or {}
        for k in ("producer", "creator", "creationDate", "modDate", "author"):
            if raw_meta.get(k):
                meta[k] = str(raw_meta[k])
        try:
            xmp = doc.get_xml_metadata() or ""
            if xmp:
                meta["_xmp"] = xmp[:8000]
        except Exception:
            pass
        doc.close()
        return text, meta
    except Exception:
        pass
    try:
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        raw_meta = reader.metadata or {}
        for k, key in (
            ("/Producer", "producer"),
            ("/Creator", "creator"),
            ("/Author", "author"),
            ("/CreationDate", "creationDate"),
            ("/ModDate", "modDate"),
        ):
            if raw_meta.get(k):
                meta[key] = str(raw_meta[k])
        return text, meta
    except Exception:
        return "", meta


def _extract_image_meta(raw_bytes: bytes) -> dict[str, str]:
    """Scan both head and tail (up to 2 MB) of raw image bytes for EXIF/XMP/PNG tEXt editor signatures."""
    meta: dict[str, str] = {}
    if len(raw_bytes) <= 2 * 1024 * 1024:
        blob = raw_bytes.decode("latin-1", errors="ignore").lower()
    else:
        blob = (raw_bytes[:131072] + b"\n" + raw_bytes[-131072:]).decode("latin-1", errors="ignore").lower()
    for tool in TAMPER_TOOLS:
        if tool in blob:
            meta["software"] = tool
            break
    return meta


_VISION_BILL_PROMPT = (
    "You are a forensic HR expense auditor. First determine whether this image is an actual commercial bill, "
    "receipt, tax invoice, travel ticket, or payment voucher — versus a random photo, selfie, portrait, meme, "
    "landscape, pet, chat screenshot, ID card, or blank/unrelated image.\n"
    "Return strict JSON ONLY:\n"
    '{"is_bill_or_receipt": bool, "document_type": "hotel_bill"|"restaurant_receipt"|"cab_receipt"|"flight_ticket"|'
    '"tax_invoice"|"utility_bill"|"random_photo"|"selfie"|"meme"|"screenshot"|"non_bill", '
    '"vendor_name": str|null, "invoice_number": str|null, "invoice_date": "YYYY-MM-DD"|null, '
    '"gstin": str|null, "city": str|null, "category": "hotel"|"meals"|"conveyance"|"air"|"train"|"broadband"|"other", '
    '"nights": int|null, "line_items": [{"description": str, "amount": float}], '
    '"tax_total": float, "grand_total": float, '
    '"visual_tampering_detected": bool, "visual_tampering_reason": str|null}\n'
    "Set is_bill_or_receipt=false whenever the image is NOT a bill, receipt, invoice, or travel ticket. "
    "Set visual_tampering_detected=true ONLY if there are clear signs of forgery (mismatched fonts, overlaid white boxes, edited totals, fake/placeholder receipt). Return valid JSON only."
)


def _extract_image_via_groq_vision(raw_bytes: bytes, mime: str) -> dict[str, Any] | None:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    body = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "temperature": 0.0,
        "max_tokens": 750,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VISION_BILL_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
    }
    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=35.0,
        )
        if resp.status_code != 200:
            return None
        content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        m = re.search(r"\{.*\}", content, re.S)
        if not m:
            return None
        return json.loads(m.group(0))
    except Exception:
        return None


def _extract_image_via_gemini_vision(raw_bytes: bytes, mime: str) -> dict[str, Any] | None:
    api_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    body = {
        "contents": [
            {
                "parts": [
                    {"text": _VISION_BILL_PROMPT},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 750},
    }
    for model_name in ("gemini-2.5-flash", "gemini-2.0-flash"):
        try:
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json=body,
                timeout=35.0,
            )
            if resp.status_code != 200:
                continue
            cands = resp.json().get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            content = "".join(str(p.get("text") or "") for p in parts).strip()
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                return json.loads(m.group(0))
        except Exception:
            continue
    return None


def verify_document_is_bill(
    *,
    filename: str,
    raw_bytes: bytes,
    extracted: dict[str, Any],
    extraction_method: str,
    raw_text: str = "",
) -> tuple[bool, str]:
    """Verify whether the uploaded file/image is a real bill/receipt vs. a random image or non-bill document."""
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in (filename or "") else ".txt"
    is_image = ext in (".png", ".jpg", ".jpeg", ".webp")

    grand_total = float(extracted.get("grand_total") or 0.0)
    tax_total = float(extracted.get("tax_total") or 0.0)
    items = extracted.get("line_items") or []
    inv_no = (extracted.get("invoice_number") or "").strip()
    gstin = (extracted.get("gstin") or "").strip()
    vendor = (extracted.get("vendor_name") or "").strip()
    has_bill_fields = bool(grand_total > 0 or items or inv_no or gstin or (vendor and tax_total > 0))

    if is_image:
        detected_mime = _detect_image_format(raw_bytes)
        if not detected_mime or len(raw_bytes) < 64:
            return False, "The uploaded file is not a valid image of a bill or receipt. Please upload a valid bill image (PNG, JPG, WEBP) or PDF."
        if extraction_method in ("groq_vision", "gemini_vision"):
            flag = extracted.get("is_bill_or_receipt")
            doc_type = str(extracted.get("document_type") or "").strip().lower()
            if flag is False:
                return False, "The uploaded image does not appear to be a bill, receipt, or invoice. Please upload a clear photo or scan of your bill."
            if doc_type in NON_BILL_DOC_TYPES and flag is not True:
                return False, "The uploaded image does not appear to be a bill, receipt, or invoice. Please upload a clear photo or scan of your bill."
            if flag is None and not has_bill_fields:
                return False, "Could not identify bill or receipt details in this image. Please upload a clear bill, receipt, or invoice."
            if flag is True and not has_bill_fields and doc_type in NON_BILL_DOC_TYPES:
                return False, "The uploaded image does not appear to be a bill, receipt, or invoice."
            return True, "Verified bill/receipt image."
        # Vision verification could not run — never blindly accept an unverified random image
        return (
            False,
            "Could not verify whether this image is a bill right now (image verification unavailable). Please retry or upload a PDF/text invoice.",
        )

    # PDF or TXT document check
    text_blob = (raw_text or extracted.get("raw_text_excerpt") or "").strip()
    if has_bill_fields or (text_blob and BILL_DOC_CUE_RE.search(text_blob)):
        return True, "Verified bill/receipt document."
    return False, "The uploaded file does not appear to be a bill, receipt, or invoice. Please upload a valid bill."


def _parse_text_bill(text: str) -> dict[str, Any]:
    raw_lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    # Pair adjacent description + standalone currency lines (fallback for pypdf 2-col splits)
    standalone_amt_re = re.compile(r"^[(\-]?\s*(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d{1,2})?)\s*[)]?(?:\s*CR)?$", re.I)
    lines: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        cur = raw_lines[idx]
        if idx + 1 < len(raw_lines) and standalone_amt_re.match(raw_lines[idx + 1]) and not standalone_amt_re.match(cur):
            lines.append(f"{cur}  {raw_lines[idx + 1]}")
            idx += 2
        else:
            lines.append(cur)
            idx += 1

    vendor = raw_lines[0][:80] if raw_lines else None
    inv_m = INVOICE_RE.search(text or "")
    invoice_number = inv_m.group(1).strip() if inv_m else None
    gst_m = GSTIN_RE.search(text or "")
    gstin = gst_m.group(1).strip().upper() if gst_m else None
    if not gstin:
        raw_g = re.search(r"GSTIN\s*[:#\-]?\s*([A-Z0-9\-]{6,22})", text or "", re.I)
        if raw_g:
            gstin = raw_g.group(1).strip().upper()

    bill_date = _parse_bill_date(text or "")
    nights_m = re.search(r"\b(\d+)\s*nights?\b", text or "", re.I)
    nights = int(nights_m.group(1)) if nights_m else None

    line_items: list[dict[str, Any]] = []
    discounts_total = 0.0
    round_off_total = 0.0
    has_explicit_roundoff = False
    tax_total = 0.0
    grand_total: float | None = None
    subtotal_declared: float | None = None

    # Supports: (a) colon / multi-space separated amounts including negatives & (amount)
    amt_line_re = re.compile(
        r"^(.+?)\s*(?::|\s{2,})\s*([(\-]?\s*(?:rs\.?|inr|₹)?\s*[\d,]+(?:\.\d{1,2})?\s*[)]?(?:\s*CR)?)\s*$",
        re.I,
    )
    # (b) single-space trailing explicit currency (e.g. "Room Tariff 2 Nights Rs 2,000.00")
    amt_single_space_re = re.compile(
        r"^(.+?)\s+([(\-]?\s*(?:rs\.?|inr|₹)\s*[\d,]+(?:\.\d{1,2})?\s*[)]?(?:\s*CR)?)\s*$",
        re.I,
    )
    meta_line_skip_re = re.compile(r"^(?:gstin|invoice\s*no|bill\s*no|receipt\s*no|date|invoice\s*date|guest|stay|check[- ]?in)\b", re.I)

    for ln in lines:
        if re.match(r"^[-=_*]{4,}$", ln):
            continue
        if meta_line_skip_re.match(ln):
            continue
        m = amt_line_re.match(ln) or amt_single_space_re.match(ln)
        if not m:
            continue
        desc = m.group(1).strip(" :-")
        raw_amt = m.group(2).strip()
        amt = _parse_amount(raw_amt)
        if amt is None or amt == 0:
            continue

        if TOTAL_RE.search(desc):
            grand_total = abs(amt)
        elif SUBTOTAL_RE.search(desc):
            subtotal_declared = abs(amt)
        elif ROUNDOFF_RE.search(desc):
            has_explicit_roundoff = True
            round_off_total = round(round_off_total + amt, 2)
        elif DISCOUNT_RE.search(desc) or amt < 0:
            disc_val = -abs(amt)
            discounts_total = round(discounts_total + disc_val, 2)
            line_items.append({"description": desc, "amount": disc_val, "is_discount": True})
        elif TAX_RE.search(desc):
            tax_total = round(tax_total + abs(amt), 2)
        else:
            line_items.append({"description": desc, "amount": abs(amt)})

    if grand_total is None and (line_items or tax_total):
        grand_total = round(sum(i["amount"] for i in line_items) + tax_total + round_off_total, 2)

    low = (text or "").lower()
    cat = "other"
    if any(k in low for k in ("hotel", "room tariff", "check-in", "nights", "lodging", "resort", "inn")):
        cat = "hotel"
    elif any(k in low for k in ("bistro", "restaurant", "cafe", "dining", "food", "paneer", "meal", "lunch", "dinner", "breakfast")):
        cat = "meals"
    elif any(k in low for k in ("uber", "ola", "taxi", "cab", "airport transfer", "auto")):
        cat = "conveyance"
    elif any(k in low for k in ("airlines", "indigo", "air india", "vistara", "boarding", "flight", "pnr")):
        cat = "air"
    elif any(k in low for k in ("broadband", "fibernet", "airtel xstream", "jiofiber", "isp")):
        cat = "broadband"

    return {
        "vendor_name": vendor,
        "invoice_number": invoice_number,
        "invoice_date": bill_date.isoformat() if bill_date else None,
        "gstin": gstin,
        "category": cat,
        "nights": nights,
        "line_items": line_items,
        "discounts_total": discounts_total,
        "round_off_total": round_off_total,
        "has_explicit_roundoff": has_explicit_roundoff,
        "subtotal_declared": subtotal_declared,
        "tax_total": tax_total,
        "grand_total": grand_total or 0.0,
        "raw_text_excerpt": (text or "")[:4000],
        "visual_tampering_detected": False,
        "visual_tampering_reason": None,
    }


def _validate_gstin(gstin: str | None) -> tuple[str, str]:
    """Return (status: 'PASS'|'WARN'|'FAIL', message)."""
    if not gstin:
        return "MISSING", "No GSTIN found on bill"
    g = gstin.strip().upper()
    if not GSTIN_RE.fullmatch(g):
        return "FAIL", f"Invalid Indian GSTIN format ({g})"
    state_code = int(g[:2])
    if not (1 <= state_code <= 38):
        return "FAIL", f"Invalid GSTIN state code ({g[:2]})"
    pan = g[2:12]
    if DUMMY_PAN_RE.search(pan):
        return "FAIL", f"Placeholder / fabricated PAN segment in GSTIN ({g})"
    expected_chk = _gstin_checksum_char(g[:14])
    if g[14] != expected_chk:
        return "WARN", f"GSTIN ({g}, state {g[:2]}) failed mod-36 check digit (expected '{expected_chk}') — verify GST portal"
    return "PASS", f"Valid 15-char Indian GSTIN ({g}, state code {g[:2]}, mod-36 verified)"


def _parse_pdf_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    m = re.search(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})?", str(raw))
    if not m:
        return None
    try:
        return datetime(
            int(m.group(1)), int(m.group(2)), int(m.group(3)),
            int(m.group(4)), int(m.group(5)), int(m.group(6) or 0),
        )
    except ValueError:
        return None


def validate_reimbursement_bill(
    *,
    filename: str,
    raw_bytes: bytes,
    reimb_rules: ReimbursementRuleSet | None,
    grade: str = "L3",
    city: str = "Mumbai",
    category_override: str = "auto",
    nights_override: int | None = None,
    days_since_trip: int | None = None,
    simulated_producer: str | None = None,
    check_duplicates: bool = True,
    record_bill: bool = True,
    broadband_cap_inr: float = 1200.0,
    duplicate_checker: Callable[[str, str | None, str], bool] | None = None,
    duplicate_recorder: Callable[[str, str | None, str], None] | None = None,
) -> dict[str, Any]:
    """Run full forensic authenticity audit + active-policy reimbursement calculation."""
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in (filename or "") else ".txt"
    meta: dict[str, str] = {}
    if simulated_producer:
        meta["producer"] = simulated_producer

    extracted: dict[str, Any] = {}
    extraction_method = "text_parser"
    raw_text = ""

    if ext == ".pdf":
        text, pdf_meta = _extract_pdf_text_and_meta(raw_bytes)
        raw_text = text
        meta.update(pdf_meta)
        extracted = _parse_text_bill(text)
        extraction_method = "pdf_parser"
    elif ext in (".png", ".jpg", ".jpeg", ".webp"):
        detected_mime = _detect_image_format(raw_bytes)
        mime = detected_mime or ("image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg"))
        if not detected_mime or len(raw_bytes) < 64:
            raise NonBillDocumentError(
                "The uploaded file is not a valid image of a bill or receipt. Please upload a valid bill image (PNG, JPG, WEBP) or PDF."
            )
        meta.update(_extract_image_meta(raw_bytes))
        vision = _extract_image_via_groq_vision(raw_bytes, mime)
        if vision is not None:
            extracted = vision
            extraction_method = "groq_vision"
        else:
            gem_vision = _extract_image_via_gemini_vision(raw_bytes, mime)
            if gem_vision is not None:
                extracted = gem_vision
                extraction_method = "gemini_vision"
            else:
                extracted = {
                    "is_bill_or_receipt": None,
                    "vendor_name": None,
                    "invoice_number": None,
                    "invoice_date": None,
                    "gstin": None,
                    "category": "other",
                    "nights": None,
                    "line_items": [],
                    "tax_total": 0.0,
                    "grand_total": 0.0,
                    "visual_tampering_detected": False,
                    "visual_tampering_reason": "Image OCR/Vision unavailable (check GROQ_API_KEY / GOOGLE_API_KEY).",
                }
                extraction_method = "image_meta_only"
    else:
        text = raw_bytes.decode("utf-8", errors="ignore")
        raw_text = text
        extracted = _parse_text_bill(text)
        extraction_method = "text_parser"

    is_bill_ok, bill_doc_reason = verify_document_is_bill(
        filename=filename,
        raw_bytes=raw_bytes,
        extracted=extracted,
        extraction_method=extraction_method,
        raw_text=raw_text,
    )
    if not is_bill_ok:
        raise NonBillDocumentError(bill_doc_reason)

    grade_u = (grade or "L3").strip().upper()
    if grade_u not in ("L1", "L2", "L3", "L4", "L5"):
        grade_u = "L3"

    cat = (category_override or "auto").strip().lower()
    if cat in ("", "auto"):
        cat = str(extracted.get("category") or "other").lower()

    nights = nights_override if (nights_override and nights_override > 0) else (extracted.get("nights") or 1)
    city_name = (city or extracted.get("city") or "Mumbai").strip()
    city_low = city_name.lower()
    if city_low in ("metro", "tier2", "tier-2", "other"):
        city_tier = "tier2" if "2" in city_low else city_low
    elif city_low in METRO_CITIES or any(k in city_low for k in METRO_CITIES):
        city_tier = "metro"
    elif city_low in TIER2_CITIES or city_low in EXTENDED_NCR_TIER2 or any(k in city_low for k in TIER2_CITIES):
        city_tier = "tier2"
    else:
        city_tier = "other"

    # ------------------------------------------------------------------
    # PART 1: FORENSIC AUTHENTICITY CHECKS (GENUINE vs. INGENUINE)
    # ------------------------------------------------------------------
    score = 100
    critical_fail = False
    requires_approval = False
    approval_reason: str | None = None
    policy_notes: list[str] = []
    checks: list[dict[str, Any]] = []

    # Check 1: Editing / Tampering Software Metadata + XMP + Incremental %%EOF + ModDate Delta
    meta_blob = " ".join(v for k, v in meta.items() if not k.startswith("_")).lower()
    xmp_blob = (meta.get("_xmp") or "").lower()
    combined_meta = f"{meta_blob} {xmp_blob}"
    found_tool = next((t for t in TAMPER_TOOLS if t in combined_meta), None)
    found_post_editor = next((t for t in POST_EDIT_TOOLS if t in combined_meta), None)
    found_trusted = next((t for t in TRUSTED_INVOICE_PRODUCERS if t in meta_blob), None)
    eof_count = int(meta.get("_eof_count") or "0")
    has_sig = meta.get("_has_digital_sig") == "true"

    c_dt = _parse_pdf_date(meta.get("creationDate"))
    m_dt = _parse_pdf_date(meta.get("modDate"))
    mod_diff_sec = abs((m_dt - c_dt).total_seconds()) if (c_dt and m_dt) else (
        9999.0 if (meta.get("creationDate") and meta.get("modDate") and meta["creationDate"] != meta["modDate"]) else 0.0
    )

    if found_tool:
        score -= 45
        critical_fail = True
        checks.append({
            "name": "Document Tampering / Metadata",
            "status": "FAIL",
            "detail": f"File metadata/XMP shows image or PDF editing software ({found_tool}) — high forgery risk.",
        })
    elif eof_count > 1 and not has_sig:
        score -= 35
        critical_fail = True
        requires_approval = True
        checks.append({
            "name": "Document Tampering / Metadata",
            "status": "FAIL",
            "detail": f"Unsigned PDF contains {eof_count} incremental revisions (%%EOF count={eof_count}) — post-issuance modification suspected.",
        })
    elif mod_diff_sec > 600 and found_post_editor:
        score -= 35
        critical_fail = True
        requires_approval = True
        checks.append({
            "name": "Document Tampering / Metadata",
            "status": "FAIL",
            "detail": f"PDF was modified after creation using {found_post_editor} (ModDate != CreationDate) — high post-edit tampering risk.",
        })
    elif mod_diff_sec > 600:
        score -= 22
        requires_approval = True
        checks.append({
            "name": "Document Tampering / Metadata",
            "status": "WARN",
            "detail": "PDF modification timestamp differs significantly from creation timestamp — flagged for HR verification.",
        })
    elif found_trusted:
        checks.append({
            "name": "Document Tampering / Metadata",
            "status": "PASS",
            "detail": f"Verified corporate billing engine fingerprint ({found_trusted}); single clean revision, no tampering tools detected.",
        })
    else:
        checks.append({
            "name": "Document Tampering / Metadata",
            "status": "PASS",
            "detail": "No image-editor, post-edit revision, or PDF-tampering software signatures detected.",
        })

    # Check 2: Visual Forgery Check (for images)
    if extracted.get("visual_tampering_detected"):
        score -= 50
        critical_fail = True
        checks.append({
            "name": "Visual Authenticity Scan",
            "status": "FAIL",
            "detail": extracted.get("visual_tampering_reason") or "Visual signs of edited or forged receipt detected.",
        })

    # Check 3: GSTIN Validity (Mod-36 Checksum + Dummy-PAN Block + Indian State Cross-Check)
    gstin = extracted.get("gstin")
    gst_status, gst_msg = _validate_gstin(gstin)
    if gst_status in ("PASS", "WARN") and gstin:
        exp_state = CITY_TO_GSTIN_STATE.get(city_low)
        state_mismatch = bool(exp_state and gstin.strip()[:2] != exp_state[0])
        if gst_status == "WARN":
            score -= 10
            requires_approval = True
            policy_notes.append(gst_msg)
        if state_mismatch and exp_state:
            score -= 15
            requires_approval = True
            mismatch_msg = (
                f"{gst_msg}, but city '{city_name}' uses GST state code {exp_state[0]} ({exp_state[1]}). "
                "Verify IGST/CGST place-of-supply under Sec 12(3)."
            )
            policy_notes.append(mismatch_msg)
            checks.append({"name": "GSTIN Format & State Code", "status": "WARN", "detail": mismatch_msg})
        else:
            checks.append({"name": "GSTIN Format & State Code", "status": gst_status, "detail": gst_msg})
    else:
        if gstin:
            score -= 35
            critical_fail = True
            checks.append({"name": "GSTIN Format & State Code", "status": "FAIL", "detail": f"{gst_msg} — fabricated tax ID detected."})
        elif cat == "hotel":
            score -= 25
            checks.append({"name": "GSTIN Format & State Code", "status": "FAIL", "detail": "Missing hotel GSTIN (mandatory under Clause 3.2)."})
        else:
            score -= 8
            checks.append({"name": "GSTIN Format & State Code", "status": "WARN", "detail": "No GSTIN printed on receipt."})

    # Check 4: Arithmetic Integrity (Line Items + Discounts + Tax + Round-Off == Grand Total; Zero-Item Bypass Blocked)
    items = extracted.get("line_items") or []
    tax_total = float(extracted.get("tax_total") or 0.0)
    round_off_total = float(extracted.get("round_off_total") or 0.0)
    has_explicit_roundoff = bool(extracted.get("has_explicit_roundoff"))
    subtotal_declared = extracted.get("subtotal_declared")
    grand_total = float(extracted.get("grand_total") or 0.0)
    items_sum = round(sum(float(i.get("amount") or 0.0) for i in items), 2)
    expected_total = round(items_sum + tax_total + round_off_total, 2)

    if grand_total <= 0:
        score -= 40
        critical_fail = True
        checks.append({"name": "Arithmetic Integrity", "status": "FAIL", "detail": "No valid bill total could be extracted."})
    elif not items:
        # Block empty-items bypass! Never pass arithmetic without parsed itemized charges
        score -= 35
        critical_fail = True
        requires_approval = True
        raw_txt = extracted.get("raw_text_excerpt") or ""
        extra = ""
        if ALCOHOL_RE.search(raw_txt) or MINIBAR_PERSONAL_RE.search(raw_txt):
            extra = " Unparsed text also references restricted alcohol/minibar items."
        checks.append({
            "name": "Arithmetic Integrity",
            "status": "FAIL",
            "detail": f"Grand Total (Rs {grand_total:,.2f}) present but zero itemized charges could be verified.{extra}",
        })
    elif subtotal_declared is not None and abs(items_sum - float(subtotal_declared)) > 1.0:
        sub_diff = round(float(subtotal_declared) - items_sum, 2)
        score -= 35
        critical_fail = True
        checks.append({
            "name": "Arithmetic Integrity",
            "status": "FAIL",
            "detail": f"Subtotal mismatch! Parsed line items sum to Rs {items_sum:,.2f}, but bill declares Subtotal Rs {float(subtotal_declared):,.2f} (diff Rs {sub_diff:+,.2f}).",
        })
    elif abs(expected_total - grand_total) > 2.0:
        diff = round(grand_total - expected_total, 2)
        score -= 40
        critical_fail = True
        checks.append({
            "name": "Arithmetic Integrity",
            "status": "FAIL",
            "detail": f"Math mismatch! Line items (Rs {items_sum:,.2f}) + Tax (Rs {tax_total:,.2f}) = Rs {expected_total:,.2f}, but billed Grand Total is Rs {grand_total:,.2f} (diff Rs {diff:+,.2f}).",
        })
    elif abs(expected_total - grand_total) > 0.50 and not has_explicit_roundoff:
        diff = round(grand_total - expected_total, 2)
        score -= 10
        requires_approval = True
        checks.append({
            "name": "Arithmetic Integrity",
            "status": "WARN",
            "detail": f"Unlabelled rounding variance of Rs {diff:+,.2f} between items+tax (Rs {expected_total:,.2f}) and Grand Total (Rs {grand_total:,.2f}).",
        })
    else:
        checks.append({
            "name": "Arithmetic Integrity",
            "status": "PASS",
            "detail": f"Line items (Rs {items_sum:,.2f}) + Tax (Rs {tax_total:,.2f}) match Grand Total (Rs {grand_total:,.2f}).",
        })

    # Check 5: Invoice Number & Vendor Identity
    vendor = extracted.get("vendor_name")
    inv_no = extracted.get("invoice_number")
    if vendor and inv_no:
        checks.append({"name": "Merchant & Invoice ID", "status": "PASS", "detail": f"{vendor} · Invoice #{inv_no}"})
    elif vendor and not inv_no:
        score -= 18
        checks.append({"name": "Merchant & Invoice ID", "status": "WARN", "detail": f"{vendor} — missing sequential Invoice / Receipt Number."})
    else:
        score -= 25
        checks.append({"name": "Merchant & Invoice ID", "status": "FAIL", "detail": "Missing merchant name and invoice number."})

    # Check 6: Invoice Date Sanity (Future date = forgery! Always derive days elapsed from invoice date when present)
    today = date.today()
    inv_date_str = extracted.get("invoice_date")
    computed_days_elapsed: int | None = None
    if inv_date_str:
        try:
            inv_dt = date.fromisoformat(inv_date_str)
            delta_days = (today - inv_dt).days
            if delta_days < -1:
                score -= 35
                critical_fail = True
                checks.append({
                    "name": "Invoice Date Validity",
                    "status": "FAIL",
                    "detail": f"Invoice date ({inv_date_str}) is in the future — invalid/forged bill.",
                })
            elif delta_days > 365:
                score -= 25
                computed_days_elapsed = max(0, delta_days)
                checks.append({
                    "name": "Invoice Date Validity",
                    "status": "FAIL",
                    "detail": f"Invoice date ({inv_date_str}) is over 1 year old ({delta_days} days ago).",
                })
            else:
                # Always trust the parsed invoice date over client-supplied days_since_trip
                computed_days_elapsed = max(0, delta_days)
                checks.append({"name": "Invoice Date Validity", "status": "PASS", "detail": f"Valid invoice date ({inv_date_str}; {computed_days_elapsed} day(s) elapsed)."})
        except Exception:
            score -= 10
            computed_days_elapsed = days_since_trip
            checks.append({"name": "Invoice Date Validity", "status": "WARN", "detail": f"Unrecognized date format ({inv_date_str})."})
    else:
        score -= 12
        computed_days_elapsed = days_since_trip
        checks.append({"name": "Invoice Date Validity", "status": "WARN", "detail": "No invoice date found on bill."})

    # Check 7: Duplicate Bill Fingerprint (read-only here; fingerprints are recorded ONLY if the bill is NOT rejected!)
    bill_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    inv_key = f"{(vendor or '').lower()}|{(inv_no or '').lower()}|{round(grand_total, 2)}" if inv_no else None
    is_dup = False
    if check_duplicates:
        ext_dup = False
        if duplicate_checker is not None:
            try:
                ext_dup = bool(duplicate_checker(bill_hash, inv_key, filename))
            except Exception:
                ext_dup = False
        if ext_dup or bill_hash in _SEEN_BILLS or (inv_key and inv_key in _SEEN_BILLS):
            is_dup = True
            score -= 45
            critical_fail = True
            checks.append({
                "name": "Duplicate Submission Check",
                "status": "FAIL",
                "detail": "Exact duplicate bill or invoice number was already submitted earlier.",
            })
        else:
            checks.append({"name": "Duplicate Submission Check", "status": "PASS", "detail": "Unique bill fingerprint (no prior duplicate found)."})
    else:
        checks.append({"name": "Duplicate Submission Check", "status": "PASS", "detail": "Sample audit run (duplicate registry bypassed for sample preview)."})

    score = max(0, min(100, score))
    verdict = VERDICT_PRELIMINARY if (score >= 70 and not critical_fail and not is_dup) else VERDICT_INGENUINE

    # ------------------------------------------------------------------
    # PART 2: POLICY-GROUNDED REIMBURSEMENT CALCULATION
    # ------------------------------------------------------------------
    deductions: list[dict[str, Any]] = []
    eligible_items_total = 0.0
    food_base_for_tip = 0.0
    tip_claimed = 0.0
    discounts_applied = 0.0

    for it in items:
        desc = str(it.get("description") or "Item")
        amt = round(float(it.get("amount") or 0.0), 2)
        if amt < 0 or it.get("is_discount"):
            discounts_applied = round(discounts_applied + amt, 2)
            continue
        if ALCOHOL_RE.search(desc):
            deductions.append({"item": desc, "amount": amt, "clause": "4.1", "reason": "Alcohol is never reimbursable under policy."})
        elif MINIBAR_PERSONAL_RE.search(desc):
            deductions.append({"item": desc, "amount": amt, "clause": "3.2", "reason": "Minibar, spa, and personal expenses are non-reimbursable."})
        elif LAUNDRY_RE.search(desc) and nights < 5:
            deductions.append({"item": desc, "amount": amt, "clause": "3.2", "reason": f"Laundry is only reimbursable for stays of 5+ nights (stay is {nights} nights)."})
        elif TIP_RE.search(desc):
            tip_claimed = round(tip_claimed + amt, 2)
        else:
            eligible_items_total = round(eligible_items_total + amt, 2)
            food_base_for_tip = round(food_base_for_tip + amt, 2)

    # Apply corporate/promotional discounts strictly to eligible charges (never offsetting alcohol/minibar)
    eligible_items_net = round(max(0.0, eligible_items_total + discounts_applied), 2)
    food_base_net = round(max(0.0, food_base_for_tip + discounts_applied), 2)

    # Tip cap rule (Clause 4.2: up to 10% of bill, max Rs 200)
    eligible_tip = 0.0
    if tip_claimed > 0:
        max_tip = round(min(food_base_net * 0.10, 200.0), 2) if food_base_net > 0 else min(tip_claimed, 200.0)
        eligible_tip = min(tip_claimed, max_tip)
        if tip_claimed > eligible_tip:
            deductions.append({
                "item": f"Excess Tip (claimed Rs {tip_claimed:,.2f})",
                "amount": round(tip_claimed - eligible_tip, 2),
                "clause": "4.2",
                "reason": f"Tips are capped at 10% of eligible bill (max Rs 200); allowed Rs {eligible_tip:,.2f}.",
            })

    # Proportionate tax on eligible items (only tax attributable to eligible charges)
    raw_items_net = round(sum(float(i.get("amount") or 0.0) for i in items), 2)
    if raw_items_net > 0:
        elig_ratio = min(1.0, max(0.0, (eligible_items_net + eligible_tip) / raw_items_net))
        eligible_tax = round(tax_total * elig_ratio, 2)
        if tax_total > eligible_tax:
            deductions.append({
                "item": "Tax on Ineligible Items",
                "amount": round(tax_total - eligible_tax, 2),
                "clause": "3.2",
                "reason": "Proportional GST on non-reimbursable items excluded.",
            })
        eligible_pre_cap = round(eligible_items_net + eligible_tip + eligible_tax + round_off_total, 2)
    else:
        eligible_pre_cap = round(grand_total, 2)

    # Active Policy Cap Calculation
    policy_cap: float | None = None
    cap_clause = "3.1"
    cap_label = "Actuals (within policy)"

    if cat == "hotel":
        cap_per_night = 5500
        cap_clause = "3.1"
        if reimb_rules:
            for h in reimb_rules.hotel_limits:
                if h.grade.upper() == grade_u and h.city_tier == city_tier:
                    cap_per_night = h.limit_per_night
                    cap_clause = h.source_clause
                    break
        policy_cap = round(float(cap_per_night * nights), 2)
        cap_label = f"{grade_u} {city_tier.title()} Hotel Cap: Rs {cap_per_night:,}/night x {nights} night(s) = Rs {policy_cap:,.0f} (Clause {cap_clause}, inclusive of GST)"
        ls_max = reimb_rules.long_stay.max_consecutive_nights_without_approval if (reimb_rules and reimb_rules.long_stay) else 10
        if nights > ls_max:
            requires_approval = True
            approval_reason = f"Stay of {nights} nights exceeds {ls_max} consecutive nights — requires prior Department Head approval (Clause {cap_clause})."
            policy_notes.append(approval_reason)
    elif cat == "meals":
        metro_daily = 1200
        non_metro_pct = 75
        cap_clause = "4.1"
        if reimb_rules:
            for m in reimb_rules.meal_limits_metro:
                if m.grade.upper() == grade_u:
                    metro_daily = m.metro_daily
                    non_metro_pct = m.non_metro_pct
                    cap_clause = m.source_clause
                    break
        daily_cap = metro_daily if city_tier == "metro" else round(metro_daily * (non_metro_pct / 100.0))
        policy_cap = round(float(daily_cap * nights), 2)
        cap_label = f"{grade_u} {city_tier.title()} Meal Cap: Rs {daily_cap:,}/day x {nights} day(s) = Rs {policy_cap:,.0f} (Clause {cap_clause})"
    elif cat == "broadband":
        policy_cap = round(float(broadband_cap_inr or 1200.0), 2)
        cap_clause = "W1.2"
        cap_label = f"Monthly Broadband Cap: Rs {policy_cap:,.0f}/month (Clause W1.2)"
    elif cat == "conveyance":
        cap_clause = "5.3"
        cap_label = "Local Conveyance: Reimbursed at actuals with receipt (Clause 5.3)"

    # Claim deadline rule (Clause 7.1)
    std_days = reimb_rules.deadlines.standard_days if (reimb_rules and reimb_rules.deadlines) else 30
    ext_days = (reimb_rules.deadlines.extended_max_days or 60) if (reimb_rules and reimb_rules.deadlines) else 60
    dl_clause = reimb_rules.deadlines.source_clause if (reimb_rules and reimb_rules.deadlines) else "7.1"
    dl_approver = (reimb_rules.deadlines.extended_approver if (reimb_rules and reimb_rules.deadlines and reimb_rules.deadlines.extended_approver) else "Department Head").title()
    forfeited_late = False
    if computed_days_elapsed is not None:
        if computed_days_elapsed > ext_days:
            forfeited_late = True
            policy_notes.append(f"Claim is {computed_days_elapsed} days old (> {ext_days} days max) — forfeited under Clause {dl_clause}.")
        elif computed_days_elapsed > std_days:
            requires_approval = True
            approval_reason = f"Late submission ({computed_days_elapsed} days; window {std_days + 1}–{ext_days} days) — requires {dl_approver} approval (Clause {dl_clause})."
            policy_notes.append(approval_reason)

    # Final Reimbursable Calculation
    if verdict == "INGENUINE":
        reimbursable_amount = 0.0
        policy_notes.insert(0, "Bill rated INGENUINE — auto-reimbursement blocked (Rs 0). Escalate to HR / Finance Audit.")
        cap_excess = 0.0
    elif forfeited_late:
        reimbursable_amount = 0.0
        cap_excess = 0.0
    else:
        if policy_cap is not None and eligible_pre_cap > policy_cap:
            reimbursable_amount = policy_cap
            cap_excess = round(eligible_pre_cap - policy_cap, 2)
            requires_approval = True
            if not approval_reason:
                approval_reason = f"Eligible bill (Rs {eligible_pre_cap:,.2f}) exceeds {grade_u} policy cap (Rs {policy_cap:,.2f}) by Rs {cap_excess:,.2f} (Clause {cap_clause})."
            policy_notes.append(approval_reason)
        else:
            reimbursable_amount = eligible_pre_cap
            cap_excess = 0.0

    employee_borne = round(max(0.0, grand_total - reimbursable_amount), 2)
    if verdict == "INGENUINE" or reimbursable_amount <= 0.0:
        reimbursement_verdict = "NOT REIMBURSABLE"
    elif abs(reimbursable_amount - grand_total) <= 0.5 and not deductions:
        reimbursement_verdict = "FULLY REIMBURSABLE"
    else:
        reimbursement_verdict = "PARTIALLY REIMBURSABLE"

    result = {
        "validation_id": f"VAL-{hashlib.sha256(f'{filename}:{datetime.now().isoformat()}'.encode()).hexdigest()[:6].upper()}",
        "ts": datetime.now().isoformat(timespec="seconds"),
        "verdict": verdict,
        "reimbursement_verdict": reimbursement_verdict,
        "authenticity_score": score,
        "filename": filename,
        "extraction_method": extraction_method,
        "extracted": {
            "vendor_name": vendor,
            "invoice_number": inv_no,
            "invoice_date": inv_date_str,
            "gstin": gstin,
            "category": cat,
            "grade": grade_u,
            "city": city_name,
            "city_tier": city_tier,
            "nights_or_days": nights,
            "days_since_trip": computed_days_elapsed,
            "line_items": items,
            "tax_total": tax_total,
            "grand_total": grand_total,
        },
        "forensic_checks": checks,
        "calculation": {
            "claimed_total_inr": round(grand_total, 2),
            "ineligible_deductions_inr": round(sum(d["amount"] for d in deductions), 2),
            "eligible_before_cap_inr": round(eligible_pre_cap, 2),
            "policy_cap_inr": policy_cap,
            "cap_label": cap_label,
            "cap_clause": cap_clause,
            "cap_excess_inr": cap_excess,
            "reimbursable_amount_inr": round(reimbursable_amount, 2),
            "employee_borne_inr": employee_borne,
            "deductions": deductions,
        },
        "requires_approval": requires_approval,
        "approval_reason": approval_reason,
        "policy_notes": policy_notes,
        "is_sample": not record_bill,
        "is_bill_or_receipt": True,
        "document_type": str(extracted.get("document_type") or cat),
        "bill_uploaded": bool(record_bill),
        "employee_message": "Bill uploaded.",
    }
    # Record duplicate fingerprints ONLY for non-rejected bills so a rejected bill never blocks a corrected retry!
    if (
        record_bill
        and check_duplicates
        and not is_dup
        and verdict != VERDICT_INGENUINE
        and reimbursement_verdict != "NOT REIMBURSABLE"
    ):
        _SEEN_BILLS[bill_hash] = {"filename": filename, "ts": datetime.now().isoformat()}
        if inv_key:
            _SEEN_BILLS[inv_key] = {"filename": filename, "ts": datetime.now().isoformat()}
        if duplicate_recorder is not None:
            try:
                duplicate_recorder(bill_hash, inv_key, filename)
            except Exception:
                pass

    if record_bill:
        _VALIDATED_BILLS.insert(0, result)
        del _VALIDATED_BILLS[60:]
    return result
