"""
OCR & Cross-Field Verification Module
-------------------------------------
Uses pytesseract (Tesseract OCR) to extract text, word bounding boxes,
and confidence scores. Gracefully degrades with a clear diagnostic message
if the Tesseract binary is not installed on PATH.

Supports three document types (auto-detected or user-selected):
1. Invoice: extracts subtotal, tax, total, dates, GSTIN/PAN; verifies
   arithmetic (subtotal + tax == total) and date ordering.
2. Certificate: extracts recipient name, dates, issuing text; checks
   OCR confidence drops and baseline alignment jitter on key fields.
3. Government ID: validates 12-digit Aadhaar numbers using the Verhoeff
   checksum algorithm, 10-character PAN regex + entity code, and DOB vs.
   issue-date logic.
"""

from __future__ import annotations

import re
import statistics
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytesseract
from PIL import Image
from pytesseract import Output, TesseractNotFoundError

# --- Verhoeff Algorithm Tables for Aadhaar 12-digit Checksum ---
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_validate(number_str: str) -> bool:
    """Validate a numeric string using the Verhoeff checksum algorithm."""
    digits = re.sub(r"\s+", "", number_str)
    if not digits.isdigit() or len(digits) != 12:
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def _parse_date(text: str) -> Optional[datetime]:
    """Parse common date formats found on invoices, certificates, and IDs."""
    text = text.strip()
    formats = (
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%d.%m.%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _extract_amount(text: str, patterns: List[str]) -> Optional[float]:
    """Search text for a currency amount matching any of the given regex patterns."""
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m:
            raw = m.group(1).replace(",", "").strip()
            try:
                return float(raw)
            except ValueError:
                continue
    return None


def _detect_doc_type(text: str) -> str:
    """Heuristically classify document type from OCR text."""
    lower = text.lower()
    invoice_kw = ("invoice", "subtotal", "gstin", "bill to", "tax", "amount due", "total")
    cert_kw = ("certificate", "certify", "awarded", "completion", "diploma", "hereby", "presented to")
    gov_kw = ("aadhaar", "uidai", "permanent account number", "income tax", "government of india", "dob", "date of birth")

    scores = {
        "invoice": sum(1 for kw in invoice_kw if kw in lower),
        "certificate": sum(1 for kw in cert_kw if kw in lower),
        "gov_id": sum(1 for kw in gov_kw if kw in lower),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "invoice"


def _compute_ocr_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute word confidence statistics and line baseline alignment jitter."""
    words = []
    line_baselines: Dict[Tuple[int, int, int], List[int]] = {}

    n = len(data.get("text", []))
    for i in range(n):
        word = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if not word or conf < 0:
            continue
        words.append({"text": word, "conf": conf, "top": data["top"][i], "height": data["height"][i]})
        line_key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        baseline_y = int(data["top"][i]) + int(data["height"][i])
        line_baselines.setdefault(line_key, []).append(baseline_y)

    if not words:
        return {
            "word_count": 0,
            "mean_conf": 0.0,
            "median_conf": 0.0,
            "min_conf": 0.0,
            "conf_std": 0.0,
            "low_conf_word_ratio": 0.0,
            "conf_drop_score": 0.0,
            "baseline_jitter": 0.0,
        }

    confs = [w["conf"] for w in words]
    mean_conf = float(statistics.mean(confs))
    median_conf = float(statistics.median(confs))
    min_conf = float(min(confs))
    conf_std = float(statistics.pstdev(confs)) if len(confs) > 1 else 0.0
    low_conf_count = sum(1 for c in confs if c < max(55.0, median_conf - 20.0))
    low_conf_ratio = low_conf_count / len(confs)

    # Line baseline jitter: average std dev of word bottom-y within multi-word lines
    jitters = [
        float(statistics.pstdev(ys))
        for ys in line_baselines.values()
        if len(ys) >= 3
    ]
    baseline_jitter = float(statistics.mean(jitters)) if jitters else 0.0

    # Score 0..1 capturing localized confidence drops
    drop_gap = max(0.0, median_conf - min_conf)
    conf_drop_score = min(1.0, (low_conf_ratio * 2.5) + max(0.0, (drop_gap - 25.0) / 60.0))

    return {
        "word_count": len(words),
        "mean_conf": round(mean_conf, 2),
        "median_conf": round(median_conf, 2),
        "min_conf": round(min_conf, 2),
        "conf_std": round(conf_std, 2),
        "low_conf_word_ratio": round(low_conf_ratio, 4),
        "conf_drop_score": round(conf_drop_score, 4),
        "baseline_jitter": round(baseline_jitter, 2),
    }


def _verify_invoice(text: str) -> Tuple[Dict[str, Any], List[Dict[str, str]], List[Dict[str, str]]]:
    """Extract invoice fields and verify arithmetic, dates, and GSTIN/PAN."""
    fields: Dict[str, Any] = {}
    checks: List[Dict[str, str]] = []
    flags: List[Dict[str, str]] = []

    subtotal = _extract_amount(
        text,
        [
            r"sub\s*-?\s*total\s*[:\-]?\s*(?:INR|Rs\.?|USD|\$|₹)?\s*([\d,]+\.\d{1,2}|\d[\d,]*)",
        ],
    )
    tax = _extract_amount(
        text,
        [
            r"(?:total\s+)?(?:tax|gst|vat|cgst\s*\+?\s*sgst)\s*(?:\([^)]*\))?\s*[:\-]?\s*(?:INR|Rs\.?|USD|\$|₹)?\s*([\d,]+\.\d{1,2}|\d[\d,]*)",
        ],
    )
    total = _extract_amount(
        text,
        [
            r"(?:grand\s+total|total\s+amount|amount\s+due|net\s+payable|total)\s*[:\-]?\s*(?:INR|Rs\.?|USD|\$|₹)?\s*([\d,]+\.\d{1,2}|\d[\d,]*)",
        ],
    )

    if subtotal is not None:
        fields["Subtotal"] = f"{subtotal:,.2f}"
    if tax is not None:
        fields["Tax"] = f"{tax:,.2f}"
    if total is not None:
        fields["Total"] = f"{total:,.2f}"

    # Arithmetic Verification
    if subtotal is not None and tax is not None and total is not None:
        expected_total = round(subtotal + tax, 2)
        diff = abs(expected_total - total)
        if diff <= 1.0:
            checks.append(
                {
                    "name": "Invoice Arithmetic (Subtotal + Tax == Total)",
                    "expected": f"{expected_total:,.2f}",
                    "actual": f"{total:,.2f}",
                    "status": "PASS",
                    "detail": "Extracted subtotal and tax sum accurately to the total.",
                }
            )
        else:
            checks.append(
                {
                    "name": "Invoice Arithmetic (Subtotal + Tax == Total)",
                    "expected": f"{expected_total:,.2f}",
                    "actual": f"{total:,.2f}",
                    "status": "FAIL",
                    "detail": f"Discrepancy of {diff:,.2f} between computed total ({expected_total:,.2f}) and stated total ({total:,.2f}).",
                }
            )
            flags.append(
                {
                    "category": "Cross-Field Logic",
                    "severity": "High",
                    "title": "Invoice Arithmetic Mismatch",
                    "description": (
                        f"Subtotal ({subtotal:,.2f}) + Tax ({tax:,.2f}) = {expected_total:,.2f}, "
                        f"which does not match stated Total ({total:,.2f})."
                    ),
                }
            )
    else:
        checks.append(
            {
                "name": "Invoice Arithmetic (Subtotal + Tax == Total)",
                "expected": "Subtotal, Tax, Total",
                "actual": "Partially extracted",
                "status": "WARN",
                "detail": "Could not extract all three numeric fields for full arithmetic verification.",
            }
        )

    # Date Extraction & Ordering
    inv_date_match = re.search(
        r"(?:invoice\s+date|date\s+of\s+issue|dated?)\s*[:\-]?\s*([0-9]{4}[-/][0-9]{2}[-/][0-9]{2}|[0-9]{2}[-/\.][0-9]{2}[-/\.][0-9]{4}|[0-9]{1,2}\s+[A-Za-z]{3,9}\s+[0-9]{4})",
        text,
        re.IGNORECASE,
    )
    due_date_match = re.search(
        r"(?:due\s+date|payment\s+due)\s*[:\-]?\s*([0-9]{4}[-/][0-9]{2}[-/][0-9]{2}|[0-9]{2}[-/\.][0-9]{2}[-/\.][0-9]{4}|[0-9]{1,2}\s+[A-Za-z]{3,9}\s+[0-9]{4})",
        text,
        re.IGNORECASE,
    )
    if inv_date_match:
        fields["Invoice Date"] = inv_date_match.group(1)
    if due_date_match:
        fields["Due Date"] = due_date_match.group(1)

    if inv_date_match and due_date_match:
        d_inv = _parse_date(inv_date_match.group(1))
        d_due = _parse_date(due_date_match.group(1))
        if d_inv and d_due:
            if d_inv <= d_due:
                checks.append(
                    {
                        "name": "Invoice Date Ordering",
                        "expected": "Invoice Date <= Due Date",
                        "actual": f"{inv_date_match.group(1)} <= {due_date_match.group(1)}",
                        "status": "PASS",
                        "detail": "Invoice date precedes or matches due date.",
                    }
                )
            else:
                checks.append(
                    {
                        "name": "Invoice Date Ordering",
                        "expected": "Invoice Date <= Due Date",
                        "actual": f"{inv_date_match.group(1)} > {due_date_match.group(1)}",
                        "status": "FAIL",
                        "detail": "Due date is earlier than the invoice issue date.",
                    }
                )
                flags.append(
                    {
                        "category": "Cross-Field Logic",
                        "severity": "Medium",
                        "title": "Invalid Invoice Date Sequence",
                        "description": f"Due date ({due_date_match.group(1)}) precedes Invoice date ({inv_date_match.group(1)}).",
                    }
                )

    # GSTIN & PAN Extraction
    gstin_match = re.search(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", text)
    if gstin_match:
        gstin = gstin_match.group(1)
        fields["GSTIN"] = gstin
        state_code = int(gstin[:2])
        valid_state = 1 <= state_code <= 38
        checks.append(
            {
                "name": "GSTIN Format & State Code",
                "expected": "15-char GSTIN (state 01-38)",
                "actual": gstin,
                "status": "PASS" if valid_state else "FAIL",
                "detail": "Valid 15-character GSTIN structure." if valid_state else "Invalid GSTIN state code.",
            }
        )
        if not valid_state:
            flags.append(
                {
                    "category": "Cross-Field Logic",
                    "severity": "High",
                    "title": "Invalid GSTIN State Code",
                    "description": f"GSTIN '{gstin}' has an out-of-range state code ({state_code:02d}).",
                }
            )

    pan_match = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text)
    if pan_match:
        fields["PAN"] = pan_match.group(1)

    return fields, checks, flags


def _verify_certificate(
    text: str, metrics: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[Dict[str, str]], List[Dict[str, str]]]:
    """Extract certificate fields and check OCR confidence drops & baseline jitter."""
    fields: Dict[str, Any] = {}
    checks: List[Dict[str, str]] = []
    flags: List[Dict[str, str]] = []

    name_match = re.search(
        r"(?:awarded\s+to|presented\s+to|certify\s+that|this\s+is\s+to\s+certify)\s*[:\-]?\s*\n?\s*([A-Z][A-Za-z\.\s]{2,45})",
        text,
        re.IGNORECASE,
    )
    if name_match:
        fields["Recipient Name"] = name_match.group(1).strip().split("\n")[0]

    date_match = re.search(
        r"([0-9]{4}[-/][0-9]{2}[-/][0-9]{2}|[0-9]{2}[-/\.][0-9]{2}[-/\.][0-9]{4}|[0-9]{1,2}\s+[A-Za-z]{3,9}\s+[0-9]{4})",
        text,
    )
    if date_match:
        fields["Issue Date"] = date_match.group(1)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        fields["Issuing Header"] = lines[0][:80]

    # OCR Confidence Drop Check
    drop_score = metrics["conf_drop_score"]
    if drop_score >= 0.45:
        checks.append(
            {
                "name": "OCR Word Confidence Consistency",
                "expected": "Uniform high OCR confidence",
                "actual": f"Drop score {drop_score:.2f} (min {metrics['min_conf']}%)",
                "status": "FAIL",
                "detail": "Significant OCR confidence drops detected on specific words, suggesting pasted or re-rendered text.",
            }
        )
        flags.append(
            {
                "category": "Cross-Field Logic",
                "severity": "Medium",
                "title": "Certificate OCR Confidence Drop",
                "description": (
                    f"Localized OCR confidence dropped to {metrics['min_conf']}% "
                    f"(median {metrics['median_conf']}%), often caused by font replacement."
                ),
            }
        )
    else:
        checks.append(
            {
                "name": "OCR Word Confidence Consistency",
                "expected": "Uniform high OCR confidence",
                "actual": f"Median {metrics['median_conf']}%",
                "status": "PASS",
                "detail": "OCR confidence is consistent across text fields.",
            }
        )

    # Baseline Alignment Jitter Check
    jitter = metrics["baseline_jitter"]
    if jitter > 4.5:
        checks.append(
            {
                "name": "Text Baseline Alignment",
                "expected": "Jitter <= 4.5 px",
                "actual": f"{jitter:.2f} px",
                "status": "FAIL",
                "detail": "Words on the same line exhibit vertical baseline misalignment.",
            }
        )
        flags.append(
            {
                "category": "Cross-Field Logic",
                "severity": "Medium",
                "title": "Baseline Alignment Anomaly",
                "description": f"Text line baseline jitter measured at {jitter:.2f} px, indicating possible manual text insertion.",
            }
        )
    else:
        checks.append(
            {
                "name": "Text Baseline Alignment",
                "expected": "Jitter <= 4.5 px",
                "actual": f"{jitter:.2f} px",
                "status": "PASS",
                "detail": "Text baselines are properly aligned.",
            }
        )

    return fields, checks, flags


def _verify_gov_id(text: str) -> Tuple[Dict[str, Any], List[Dict[str, str]], List[Dict[str, str]]]:
    """Validate Aadhaar (Verhoeff), PAN regex/entity code, and DOB vs. issue date."""
    fields: Dict[str, Any] = {}
    checks: List[Dict[str, str]] = []
    flags: List[Dict[str, str]] = []

    # Aadhaar 12-digit extraction + Verhoeff validation
    aadhaar_match = re.search(r"\b([2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4})\b", text)
    if aadhaar_match:
        aadhaar_raw = aadhaar_match.group(1)
        fields["Aadhaar Number"] = aadhaar_raw
        is_valid = verhoeff_validate(aadhaar_raw)
        checks.append(
            {
                "name": "Aadhaar Verhoeff Checksum",
                "expected": "Valid 12-digit Verhoeff checksum",
                "actual": aadhaar_raw,
                "status": "PASS" if is_valid else "FAIL",
                "detail": "Passed Verhoeff checksum verification." if is_valid else "Failed Verhoeff checksum — number is mathematically invalid.",
            }
        )
        if not is_valid:
            flags.append(
                {
                    "category": "Cross-Field Logic",
                    "severity": "High",
                    "title": "Invalid Aadhaar Verhoeff Checksum",
                    "description": f"Extracted Aadhaar number '{aadhaar_raw}' failed the mathematical Verhoeff checksum.",
                }
            )

    # PAN 10-char regex + 4th-char entity code
    pan_match = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text)
    if pan_match:
        pan = pan_match.group(1)
        fields["PAN Number"] = pan
        valid_entity = pan[3] in set("PCHABGJLFT")
        checks.append(
            {
                "name": "PAN Format & Entity Code",
                "expected": "AAAAA9999A (valid 4th-char code)",
                "actual": pan,
                "status": "PASS" if valid_entity else "FAIL",
                "detail": "Valid PAN structure and entity type." if valid_entity else f"Invalid 4th-character entity code '{pan[3]}'.",
            }
        )
        if not valid_entity:
            flags.append(
                {
                    "category": "Cross-Field Logic",
                    "severity": "High",
                    "title": "Invalid PAN Entity Code",
                    "description": f"PAN '{pan}' contains an invalid 4th-character taxpayer category '{pan[3]}'.",
                }
            )

    # DOB vs Issue Date logic
    dob_match = re.search(
        r"(?:DOB|Date\s+of\s+Birth|Birth)\s*[:\-]?\s*([0-9]{4}[-/][0-9]{2}[-/][0-9]{2}|[0-9]{2}[-/\.][0-9]{2}[-/\.][0-9]{4})",
        text,
        re.IGNORECASE,
    )
    issue_match = re.search(
        r"(?:Issue\s+Date|Issued\s+on|Date\s+of\s+Issue)\s*[:\-]?\s*([0-9]{4}[-/][0-9]{2}[-/][0-9]{2}|[0-9]{2}[-/\.][0-9]{2}[-/\.][0-9]{4})",
        text,
        re.IGNORECASE,
    )
    if dob_match:
        fields["Date of Birth"] = dob_match.group(1)
    if issue_match:
        fields["Issue Date"] = issue_match.group(1)

    if dob_match and issue_match:
        d_dob = _parse_date(dob_match.group(1))
        d_iss = _parse_date(issue_match.group(1))
        if d_dob and d_iss:
            age_years = (d_iss - d_dob).days / 365.25
            valid_dates = 0 <= age_years <= 120
            checks.append(
                {
                    "name": "DOB vs. Issue Date Logic",
                    "expected": "DOB < Issue Date (0-120 yrs)",
                    "actual": f"Age at issue: {age_years:.1f} yrs",
                    "status": "PASS" if valid_dates else "FAIL",
                    "detail": "Chronological DOB and issue date verified." if valid_dates else "DOB is after issue date or implies impossible age.",
                }
            )
            if not valid_dates:
                flags.append(
                    {
                        "category": "Cross-Field Logic",
                        "severity": "High",
                        "title": "Impossible DOB / Issue Date Sequence",
                        "description": f"DOB ({dob_match.group(1)}) vs Issue Date ({issue_match.group(1)}) yields invalid age ({age_years:.1f} yrs).",
                    }
                )

    if not checks:
        checks.append(
            {
                "name": "Government ID Field Extraction",
                "expected": "Aadhaar, PAN, or DOB fields",
                "actual": "None matched",
                "status": "WARN",
                "detail": "No standard Aadhaar, PAN, or DOB patterns were detected in OCR text.",
            }
        )

    return fields, checks, flags


def analyze_ocr_and_cross_fields(
    rgb_image: np.ndarray, requested_doc_type: str = "auto"
) -> Dict[str, Any]:
    """
    Run Tesseract OCR on the document image and perform type-specific
    cross-field verification. Gracefully handles missing Tesseract binary.
    """
    pil_img = Image.fromarray(rgb_image)

    try:
        pytesseract.get_tesseract_version()
        data = pytesseract.image_to_data(pil_img, output_type=Output.DICT)
        raw_text = pytesseract.image_to_string(pil_img)
    except (TesseractNotFoundError, OSError):
        fallback_type = requested_doc_type if requested_doc_type != "auto" else "invoice"
        return {
            "ocr_available": False,
            "ocr_notice": (
                "Tesseract OCR binary was not found on system PATH. "
                "Image forensics, metadata analysis, and ML scoring still completed. "
                "Install Tesseract OCR and add it to PATH to enable text & cross-field verification."
            ),
            "detected_doc_type": fallback_type,
            "raw_text": "",
            "extracted_fields": {},
            "checks": [
                {
                    "name": "OCR Engine Availability",
                    "expected": "Tesseract binary on PATH",
                    "actual": "Not installed / not on PATH",
                    "status": "INFO",
                    "detail": "OCR and cross-field checks skipped gracefully; see README for Windows Tesseract setup.",
                }
            ],
            "flags": [],
            "metrics": {
                "word_count": 0,
                "mean_conf": 0.0,
                "median_conf": 0.0,
                "min_conf": 0.0,
                "conf_std": 0.0,
                "low_conf_word_ratio": 0.0,
                "conf_drop_score": 0.0,
                "baseline_jitter": 0.0,
            },
            "cross_field_fail_count": 0,
        }

    detected_type = (
        _detect_doc_type(raw_text)
        if requested_doc_type == "auto"
        else requested_doc_type
    )
    metrics = _compute_ocr_metrics(data)

    if detected_type == "certificate":
        fields, checks, flags = _verify_certificate(raw_text, metrics)
    elif detected_type == "gov_id":
        fields, checks, flags = _verify_gov_id(raw_text)
    else:
        fields, checks, flags = _verify_invoice(raw_text)

    fail_count = sum(1 for c in checks if c["status"] == "FAIL")

    return {
        "ocr_available": True,
        "ocr_notice": "",
        "detected_doc_type": detected_type,
        "raw_text": raw_text[:4000],
        "extracted_fields": fields,
        "checks": checks,
        "flags": flags,
        "metrics": metrics,
        "cross_field_fail_count": fail_count,
    }
