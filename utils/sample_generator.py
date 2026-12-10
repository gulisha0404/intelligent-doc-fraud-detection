"""
Synthetic Sample Generator
--------------------------
Generates two realistic synthetic test invoices in `static/samples/`:
1. `sample_authentic_invoice.jpg`: Genuine invoice with consistent compression,
   clean scanner EXIF metadata, and valid arithmetic (10,000 + 1,800 = 11,800).
2. `sample_tampered_invoice.jpg`: Forged invoice created by re-compressing,
   patching/smoothing the Total region to "49,800.00", and injecting
   Adobe Photoshop EXIF + mismatched timestamps.
"""

from __future__ import annotations

import io
import os
from typing import Dict

import piexif
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a clean TrueType font with cross-platform fallback."""
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_base_invoice(total_text: str = "11,800.00") -> Image.Image:
    """Render a clean, high-resolution synthetic invoice."""
    w, h = 1000, 1280
    img = Image.new("RGB", (w, h), (252, 252, 253))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(34, bold=True)
    f_h2 = _load_font(22, bold=True)
    f_body = _load_font(19, bold=False)
    f_bold = _load_font(19, bold=True)
    f_small = _load_font(16, bold=False)

    # Header band
    draw.rectangle([(0, 0), (w, 130)], fill=(24, 42, 78))
    draw.text((50, 32), "APEX CLOUD SOLUTIONS PVT. LTD.", fill=(255, 255, 255), font=f_title)
    draw.text((50, 82), "GSTIN: 27AABCU9603R1ZM  |  PAN: AABCU9603R", fill=(205, 220, 245), font=f_small)

    # Invoice Metadata
    draw.text((50, 165), "TAX INVOICE", fill=(24, 42, 78), font=f_h2)
    draw.text((50, 205), "Invoice No: INV-2026-0418", fill=(45, 55, 72), font=f_body)
    draw.text((50, 238), "Invoice Date: 2026-10-01", fill=(45, 55, 72), font=f_body)
    draw.text((50, 271), "Due Date: 2026-10-31", fill=(45, 55, 72), font=f_body)

    draw.text((560, 205), "Bill To: Meridian Retail Ltd.", fill=(45, 55, 72), font=f_bold)
    draw.text((560, 238), "42 MG Road, Bengaluru 560001", fill=(74, 85, 104), font=f_body)
    draw.text((560, 271), "GSTIN: 29AABCM1234F1Z5", fill=(74, 85, 104), font=f_body)

    # Table Header
    draw.rectangle([(50, 340), (950, 390)], fill=(237, 242, 247))
    draw.text((70, 355), "Description", fill=(26, 32, 44), font=f_bold)
    draw.text((560, 355), "Qty", fill=(26, 32, 44), font=f_bold)
    draw.text((680, 355), "Unit Price", fill=(26, 32, 44), font=f_bold)
    draw.text((830, 355), "Amount", fill=(26, 32, 44), font=f_bold)

    items = [
        ("Enterprise Cloud Hosting (Annual)", "1", "6,500.00", "6,500.00"),
        ("Managed Security & WAF Add-on", "1", "2,000.00", "2,000.00"),
        ("Dedicated Support SLA (24x7)", "1", "1,500.00", "1,500.00"),
    ]
    y = 415
    for desc, qty, unit, amt in items:
        draw.text((70, y), desc, fill=(45, 55, 72), font=f_body)
        draw.text((570, y), qty, fill=(45, 55, 72), font=f_body)
        draw.text((680, y), unit, fill=(45, 55, 72), font=f_body)
        draw.text((830, y), amt, fill=(45, 55, 72), font=f_body)
        draw.line([(50, y + 40), (950, y + 40)], fill=(226, 232, 240), width=1)
        y += 62

    # Summary Box
    draw.rectangle([(540, 650), (950, 845)], outline=(203, 213, 224), width=2)
    draw.text((565, 675), "Subtotal:", fill=(45, 55, 72), font=f_body)
    draw.text((810, 675), "10,000.00", fill=(45, 55, 72), font=f_body)

    draw.text((565, 720), "Tax (GST 18%):", fill=(45, 55, 72), font=f_body)
    draw.text((822, 720), "1,800.00", fill=(45, 55, 72), font=f_body)

    draw.line([(565, 765), (925, 765)], fill=(160, 174, 192), width=2)
    draw.text((565, 785), "Total:", fill=(24, 42, 78), font=f_h2)
    draw.text((800, 785), total_text, fill=(24, 42, 78), font=f_h2)

    draw.text(
        (50, 1180),
        "Authorized Signatory  |  This is a computer-generated invoice.",
        fill=(113, 128, 150),
        font=f_small,
    )
    return img


def generate_demo_samples(samples_dir: str) -> Dict[str, str]:
    """
    Create both the authentic and tampered demo invoice images in `samples_dir`
    and return their file paths.
    """
    os.makedirs(samples_dir, exist_ok=True)
    authentic_path = os.path.join(samples_dir, "sample_authentic_invoice.jpg")
    tampered_path = os.path.join(samples_dir, "sample_tampered_invoice.jpg")

    # 1. Genuine Invoice
    auth_img = _draw_base_invoice("11,800.00")
    auth_exif = piexif.dump(
        {
            "0th": {
                piexif.ImageIFD.Make: b"Canon",
                piexif.ImageIFD.Model: b"CanoScan LiDE 400",
                piexif.ImageIFD.Software: b"Canon Scan Utility 1.4",
                piexif.ImageIFD.DateTime: b"2026:10:01 10:15:00",
            },
            "Exif": {
                piexif.ExifIFD.DateTimeOriginal: b"2026:10:01 10:15:00",
            },
        }
    )
    auth_img.save(authentic_path, format="JPEG", quality=92, exif=auth_exif)

    # 2. Tampered Invoice (quality-92 base + low-quality recompressed patch over Total + Photoshop EXIF)
    tampered_img = _draw_base_invoice("11,800.00")

    # Create a tampered Total patch, compress it heavily (quality 35) to create
    # a realistic localized ELA & noise discontinuity, then paste it back.
    patch_box = (785, 775, 935, 830)
    pw, ph = patch_box[2] - patch_box[0], patch_box[3] - patch_box[1]
    patch = Image.new("RGB", (pw, ph), (252, 252, 253))
    p_draw = ImageDraw.Draw(patch)
    f_h2 = _load_font(22, bold=True)
    p_draw.text((15, 10), "49,800.00", fill=(20, 36, 72), font=f_h2)
    patch = patch.filter(ImageFilter.GaussianBlur(radius=0.6))

    p_buf = io.BytesIO()
    patch.save(p_buf, format="JPEG", quality=30)
    p_buf.seek(0)
    patch_recompressed = Image.open(p_buf).convert("RGB")
    tampered_img.paste(patch_recompressed, (patch_box[0], patch_box[1]))

    tampered_exif = piexif.dump(
        {
            "0th": {
                piexif.ImageIFD.Make: b"Canon",
                piexif.ImageIFD.Model: b"CanoScan LiDE 400",
                piexif.ImageIFD.Software: b"Adobe Photoshop 25.0 (Windows)",
                piexif.ImageIFD.DateTime: b"2026:10:02 02:45:00",
            },
            "Exif": {
                piexif.ExifIFD.DateTimeOriginal: b"2026:10:01 10:15:00",
            },
        }
    )
    tampered_img.save(tampered_path, format="JPEG", quality=92, exif=tampered_exif)

    return {"authentic": authentic_path, "tampered": tampered_path}


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = generate_demo_samples(os.path.join(base, "static", "samples"))
    print("Generated demo samples:", out)
