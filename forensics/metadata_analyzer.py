"""
Metadata Analyzer Module
------------------------
Extracts EXIF, XMP, PNG text chunks, and PDF document metadata.
Flags known image/PDF editing software (Photoshop, Canva, GIMP, ILovePDF, etc.)
and detects creation vs. modification timestamp anomalies.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import exifread
import fitz  # PyMuPDF
import piexif
from PIL import Image

EDITING_SOFTWARE_SIGNATURES = [
    "photoshop",
    "adobe photoshop",
    "canva",
    "gimp",
    "ilovepdf",
    "smallpdf",
    "sejda",
    "pdf24",
    "illustrator",
    "coreldraw",
    "snapseed",
    "picsart",
    "lightroom",
    "affinity photo",
    "paint.net",
    "pixelmator",
    "foxit phantompdf",
    "nitro pdf",
    "inkscape",
]


def _parse_exif_datetime(value: str) -> Optional[datetime]:
    """Parse EXIF timestamps like '2026:10:01 14:22:10'."""
    if not value:
        return None
    cleaned = str(value).strip().split("+")[0].split(".")[0]
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def _parse_pdf_datetime(value: str) -> Optional[datetime]:
    """Parse PDF timestamps like 'D:20261001142210+05'30''."""
    if not value:
        return None
    match = re.search(r"D:(\d{4})(\d{2})(\d{2})(\d{2})?(\d{2})?(\d{2})?", str(value))
    if not match:
        return _parse_exif_datetime(value)
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    hour = int(match.group(4) or 0)
    minute = int(match.group(5) or 0)
    second = int(match.group(6) or 0)
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def _extract_xmp_fields(raw_bytes: bytes) -> Dict[str, str]:
    """Scan raw file bytes for embedded XMP CreatorTool / ModifyDate / CreateDate."""
    xmp: Dict[str, str] = {}
    text = raw_bytes[:262144].decode("utf-8", errors="ignore")
    patterns = {
        "XMP CreatorTool": r"<xmp:CreatorTool>([^<]+)</xmp:CreatorTool>",
        "XMP CreateDate": r"<xmp:CreateDate>([^<]+)</xmp:CreateDate>",
        "XMP ModifyDate": r"<xmp:ModifyDate>([^<]+)</xmp:ModifyDate>",
        "XMP Producer": r"<pdf:Producer>([^<]+)</pdf:Producer>",
    }
    for label, pat in patterns.items():
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            xmp[label] = m.group(1).strip()
    return xmp


def analyze_metadata(file_path: str) -> Dict[str, Any]:
    """
    Extract metadata from an image or PDF and flag editing software or
    timestamp inconsistencies.
    """
    ext = os.path.splitext(file_path)[1].lower()
    metadata_fields: Dict[str, str] = {}
    software_candidates: List[str] = []
    create_dt: Optional[datetime] = None
    modify_dt: Optional[datetime] = None

    if ext == ".pdf":
        with fitz.open(file_path) as doc:
            pdf_meta = doc.metadata or {}
            for k, v in pdf_meta.items():
                if v:
                    metadata_fields[f"PDF {k.capitalize()}"] = str(v)
            if pdf_meta.get("creator"):
                software_candidates.append(str(pdf_meta["creator"]))
            if pdf_meta.get("producer"):
                software_candidates.append(str(pdf_meta["producer"]))
            create_dt = _parse_pdf_datetime(pdf_meta.get("creationDate", ""))
            modify_dt = _parse_pdf_datetime(pdf_meta.get("modDate", ""))

            xml_xmp = doc.get_xml_metadata() or ""
            if xml_xmp:
                xmp_dict = _extract_xmp_fields(xml_xmp.encode("utf-8", errors="ignore"))
                metadata_fields.update(xmp_dict)
                for k in ("XMP CreatorTool", "XMP Producer"):
                    if k in xmp_dict:
                        software_candidates.append(xmp_dict[k])
    else:
        # Read EXIF via ExifRead
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
            f.seek(0)
            tags = exifread.process_file(f, details=False)
            for tag_name, tag_val in tags.items():
                if tag_name not in ("JPEGThumbnail", "TIFFThumbnail"):
                    metadata_fields[tag_name] = str(tag_val)

        # Also inspect piexif for reliable Software / DateTime tags on JPEGs
        if ext in (".jpg", ".jpeg"):
            try:
                exif_dict = piexif.load(file_path)
                zeroth = exif_dict.get("0th", {})
                exif_ifd = exif_dict.get("Exif", {})
                sw = zeroth.get(piexif.ImageIFD.Software)
                if sw:
                    sw_str = sw.decode("utf-8", errors="ignore").strip("\x00 ")
                    metadata_fields["EXIF Software"] = sw_str
                    software_candidates.append(sw_str)
                dt_mod = zeroth.get(piexif.ImageIFD.DateTime)
                if dt_mod:
                    dt_mod_str = dt_mod.decode("utf-8", errors="ignore").strip("\x00 ")
                    metadata_fields["EXIF ModifyDate"] = dt_mod_str
                    modify_dt = _parse_exif_datetime(dt_mod_str)
                dt_orig = exif_ifd.get(piexif.ExifIFD.DateTimeOriginal)
                if dt_orig:
                    dt_orig_str = dt_orig.decode("utf-8", errors="ignore").strip("\x00 ")
                    metadata_fields["EXIF DateTimeOriginal"] = dt_orig_str
                    create_dt = _parse_exif_datetime(dt_orig_str)
            except Exception:
                pass

        # Fallback to ExifRead parsed strings if piexif didn't populate
        if "Image Software" in metadata_fields:
            software_candidates.append(metadata_fields["Image Software"])
        if create_dt is None and "EXIF DateTimeOriginal" in metadata_fields:
            create_dt = _parse_exif_datetime(metadata_fields["EXIF DateTimeOriginal"])
        if modify_dt is None and "Image DateTime" in metadata_fields:
            modify_dt = _parse_exif_datetime(metadata_fields["Image DateTime"])

        # Check PIL PNG/Image info & XMP
        try:
            with Image.open(file_path) as img:
                for k, v in (img.info or {}).items():
                    if isinstance(v, (str, int, float)) and k != "icc_profile":
                        metadata_fields[f"ImageInfo {k}"] = str(v)[:200]
                        if k.lower() in ("software", "creator", "producer"):
                            software_candidates.append(str(v))
        except Exception:
            pass

        xmp_dict = _extract_xmp_fields(raw_bytes)
        metadata_fields.update(xmp_dict)
        for k in ("XMP CreatorTool", "XMP Producer"):
            if k in xmp_dict:
                software_candidates.append(xmp_dict[k])

    # Check editing software signatures
    matched_software: List[str] = []
    for candidate in software_candidates:
        lower = candidate.lower()
        for sig in EDITING_SOFTWARE_SIGNATURES:
            if sig in lower and candidate not in matched_software:
                matched_software.append(candidate)

    editing_software_flagged = len(matched_software) > 0

    # Check timestamp anomalies
    timestamp_anomaly = False
    timestamp_detail = ""
    if create_dt and modify_dt:
        delta_seconds = (modify_dt - create_dt).total_seconds()
        if delta_seconds < -60:
            timestamp_anomaly = True
            timestamp_detail = (
                f"Modification date ({modify_dt.isoformat()}) precedes creation date "
                f"({create_dt.isoformat()}), indicating metadata tampering."
            )
        elif delta_seconds > 3600:
            timestamp_anomaly = True
            hours = round(delta_seconds / 3600.0, 1)
            timestamp_detail = (
                f"Document was modified {hours} hours after original creation "
                f"({create_dt.isoformat()} -> {modify_dt.isoformat()})."
            )

    flags: List[Dict[str, str]] = []
    if editing_software_flagged:
        flags.append(
            {
                "category": "Metadata",
                "severity": "High",
                "title": "Editing Software Signature Detected",
                "description": (
                    "Metadata indicates the file was processed or exported using "
                    f"editing software: {', '.join(matched_software)}."
                ),
            }
        )

    if timestamp_anomaly:
        flags.append(
            {
                "category": "Metadata",
                "severity": "Medium",
                "title": "Creation vs. Modification Timestamp Mismatch",
                "description": timestamp_detail,
            }
        )

    if not metadata_fields:
        flags.append(
            {
                "category": "Metadata",
                "severity": "Low",
                "title": "Stripped or Missing Metadata",
                "description": (
                    "No EXIF, XMP, or document metadata found. Metadata stripping is "
                    "common in re-exported or screenshot-based forgeries."
                ),
            }
        )

    return {
        "metadata_fields": metadata_fields,
        "software_detected": matched_software,
        "editing_software_flagged": editing_software_flagged,
        "timestamp_anomaly": timestamp_anomaly,
        "flags": flags,
    }
