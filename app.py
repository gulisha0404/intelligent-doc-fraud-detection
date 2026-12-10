"""
Intelligent Document Fraud Detection System — Flask Application
--------------------------------------------------------------
Routes:
- GET  /                    : Main dashboard UI
- POST /api/analyze         : Analyze an uploaded JPG, PNG, or PDF document
- POST /api/demo/<kind>     : Generate & analyze synthetic demo document ('authentic' or 'tampered')
- GET  /api/history         : List past scans from SQLite
- GET  /api/report/<id>     : View printable HTML report or JSON (?format=json)
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from database.db import get_history, get_scan, init_db, save_scan
from forensics.anomaly_scorer import compute_fraud_score, get_or_create_model
from forensics.image_forensics import analyze_image_forensics
from forensics.metadata_analyzer import analyze_metadata
from forensics.ocr_verifier import analyze_ocr_and_cross_fields
from utils.sample_generator import generate_demo_samples

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
SAMPLES_DIR = os.path.join(BASE_DIR, "static", "samples")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit


def _ensure_directories() -> None:
    for path in (UPLOAD_DIR, OUTPUT_DIR, SAMPLES_DIR):
        os.makedirs(path, exist_ok=True)
    init_db()
    get_or_create_model()


def _run_full_pipeline(
    file_path: str, display_filename: str, requested_doc_type: str
) -> Dict[str, Any]:
    """Execute Image Forensics, Metadata, OCR, ML Scoring, and persist to SQLite."""
    run_id = uuid.uuid4().hex[:12]
    preview_rel = f"outputs/{run_id}_preview.png"
    ela_rel = f"outputs/{run_id}_ela.png"
    annotated_rel = f"outputs/{run_id}_annotated.png"

    preview_abs = os.path.join(BASE_DIR, "static", preview_rel)
    ela_abs = os.path.join(BASE_DIR, "static", ela_rel)
    annotated_abs = os.path.join(BASE_DIR, "static", annotated_rel)

    img_forensics = analyze_image_forensics(
        file_path=file_path,
        preview_out_path=preview_abs,
        ela_out_path=ela_abs,
        annotated_out_path=annotated_abs,
    )
    metadata = analyze_metadata(file_path)

    # Load preview RGB for OCR (handles both images and rasterized PDFs)
    from PIL import Image
    import numpy as np

    with Image.open(preview_abs) as im:
        rgb_for_ocr = np.array(im.convert("RGB"))

    ocr_result = analyze_ocr_and_cross_fields(rgb_for_ocr, requested_doc_type)
    scoring = compute_fraud_score(img_forensics, metadata, ocr_result)

    report: Dict[str, Any] = {
        "filename": display_filename,
        "requested_doc_type": requested_doc_type,
        "detected_doc_type": ocr_result["detected_doc_type"],
        "risk_score": scoring["risk_score"],
        "verdict": scoring["verdict"],
        "ml_anomaly_score": scoring["ml_anomaly_score"],
        "ml_is_outlier": scoring["ml_is_outlier"],
        "ml_decision_function": scoring["ml_decision_function"],
        "rule_penalty": scoring["rule_penalty"],
        "images": {
            "original": f"/static/{preview_rel}",
            "annotated": f"/static/{annotated_rel}",
            "ela": f"/static/{ela_rel}",
        },
        "image_forensics": img_forensics,
        "metadata": metadata,
        "ocr": ocr_result,
        "findings": scoring["findings"],
    }

    scan_id = save_scan(
        filename=display_filename,
        requested_doc_type=requested_doc_type,
        detected_doc_type=ocr_result["detected_doc_type"],
        risk_score=scoring["risk_score"],
        verdict=scoring["verdict"],
        original_image_path=report["images"]["original"],
        annotated_image_path=report["images"]["annotated"],
        ela_image_path=report["images"]["ela"],
        report=report,
    )
    report["scan_id"] = scan_id
    return report


@app.route("/")
def index():
    """Render the main Forensic Dashboard."""
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Analyze an uploaded JPG, PNG, or PDF document."""
    _ensure_directories()
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "No file selected."}), 400

    original_name = secure_filename(file.filename)
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify(
            {"error": f"Unsupported file type '{ext}'. Allowed: JPG, PNG, PDF."}
        ), 400

    doc_type = request.form.get("doc_type", "auto").strip().lower()
    if doc_type not in ("auto", "invoice", "certificate", "gov_id"):
        doc_type = "auto"

    saved_name = f"{uuid.uuid4().hex[:10]}_{original_name}"
    saved_path = os.path.join(UPLOAD_DIR, saved_name)
    file.save(saved_path)

    try:
        report = _run_full_pipeline(saved_path, original_name, doc_type)
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": f"Forensic analysis failed: {exc}"}), 500


@app.route("/api/demo/<sample_type>", methods=["POST"])
def api_demo(sample_type: str):
    """Generate and analyze a synthetic demo document ('authentic' or 'tampered')."""
    _ensure_directories()
    if sample_type not in ("authentic", "tampered"):
        return jsonify({"error": "Invalid demo sample type. Use 'authentic' or 'tampered'."}), 400

    samples = generate_demo_samples(SAMPLES_DIR)
    sample_path = samples[sample_type]
    display_name = os.path.basename(sample_path)

    try:
        report = _run_full_pipeline(sample_path, display_name, "invoice")
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": f"Demo analysis failed: {exc}"}), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    """Return scan history ordered newest-first."""
    _ensure_directories()
    return jsonify({"history": get_history(limit=50)}), 200


@app.route("/api/report/<int:scan_id>", methods=["GET"])
def api_report(scan_id: int):
    """Return full forensic report as JSON or printable HTML view."""
    _ensure_directories()
    record = get_scan(scan_id)
    if record is None:
        return jsonify({"error": "Scan report not found."}), 404

    if request.args.get("format") == "json" or (
        "application/json" in request.headers.get("Accept", "")
        and "text/html" not in request.headers.get("Accept", "")
    ):
        report = record["report"]
        report["scan_id"] = record["id"]
        report["created_at"] = record["created_at"]
        return jsonify(report), 200

    return render_template("report.html", record=record, report=record["report"])


if __name__ == "__main__":
    _ensure_directories()
    app.run(host="127.0.0.1", port=5000, debug=False)
