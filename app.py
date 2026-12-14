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
import re
import secrets
import uuid
from functools import wraps
from typing import Any, Dict, Optional

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from database.db import (
    create_user,
    get_history,
    get_scan,
    get_user_by_email,
    get_user_by_id,
    init_db,
    save_scan,
)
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
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


def login_required(view_func):
    """Protect HTML routes (redirect to /login) and JSON API routes (401 JSON)."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        user_id = session.get("user_id")
        user = get_user_by_id(user_id) if user_id else None
        if user is None:
            session.clear()
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped


def _ensure_directories() -> None:
    for path in (UPLOAD_DIR, OUTPUT_DIR, SAMPLES_DIR):
        os.makedirs(path, exist_ok=True)
    init_db()
    get_or_create_model()


def _run_full_pipeline(
    file_path: str,
    display_filename: str,
    requested_doc_type: str,
    user_id: Optional[int] = None,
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
        user_id=user_id,
    )
    report["scan_id"] = scan_id
    return report


@app.route("/login", methods=["GET", "POST"])
def login():
    """Render login page and authenticate existing users."""
    _ensure_directories()
    if session.get("user_id") and get_user_by_id(session["user_id"]):
        return redirect(url_for("index"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not email or not password:
            return render_template(
                "login.html",
                error="Please enter both your email address and password.",
                email=email,
            ), 400

        user = get_user_by_email(email)
        if user is None or not check_password_hash(user["password_hash"], password):
            return render_template(
                "login.html",
                error="Invalid email or password. Please try again.",
                email=email,
            ), 401

        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]
        session["user_email"] = user["email"]
        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    """Render signup page and register a new user account."""
    _ensure_directories()
    if session.get("user_id") and get_user_by_id(session["user_id"]):
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if len(full_name) < 2:
            return render_template(
                "signup.html",
                error="Please enter your full name (at least 2 characters).",
                full_name=full_name,
                email=email,
            ), 400

        if not EMAIL_REGEX.match(email):
            return render_template(
                "signup.html",
                error="Please enter a valid email address.",
                full_name=full_name,
                email=email,
            ), 400

        if len(password) < 6:
            return render_template(
                "signup.html",
                error="Password must be at least 6 characters long.",
                full_name=full_name,
                email=email,
            ), 400

        if password != confirm_password:
            return render_template(
                "signup.html",
                error="Passwords do not match.",
                full_name=full_name,
                email=email,
            ), 400

        if get_user_by_email(email) is not None:
            return render_template(
                "signup.html",
                error="An account with this email already exists. Please log in.",
                full_name=full_name,
                email=email,
            ), 409

        password_hash = generate_password_hash(password)
        user_id = create_user(full_name, email, password_hash)
        session["user_id"] = user_id
        session["user_name"] = full_name
        session["user_email"] = email
        return redirect(url_for("index"))

    return render_template("signup.html")


@app.route("/logout", methods=["GET", "POST"])
def logout():
    """Clear the user session and redirect to /login."""
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    """Render the main Forensic Dashboard."""
    return render_template(
        "index.html",
        user_name=session.get("user_name", "User"),
        user_email=session.get("user_email", ""),
    )


@app.route("/api/analyze", methods=["POST"])
@login_required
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
        report = _run_full_pipeline(
            saved_path, original_name, doc_type, user_id=session.get("user_id")
        )
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": f"Forensic analysis failed: {exc}"}), 500


@app.route("/api/demo/<sample_type>", methods=["POST"])
@login_required
def api_demo(sample_type: str):
    """Generate and analyze a synthetic demo document ('authentic' or 'tampered')."""
    _ensure_directories()
    if sample_type not in ("authentic", "tampered"):
        return jsonify({"error": "Invalid demo sample type. Use 'authentic' or 'tampered'."}), 400

    samples = generate_demo_samples(SAMPLES_DIR)
    sample_path = samples[sample_type]
    display_name = os.path.basename(sample_path)

    try:
        report = _run_full_pipeline(
            sample_path, display_name, "invoice", user_id=session.get("user_id")
        )
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": f"Demo analysis failed: {exc}"}), 500


@app.route("/api/history", methods=["GET"])
@login_required
def api_history():
    """Return scan history ordered newest-first for the current user."""
    _ensure_directories()
    return jsonify(
        {"history": get_history(limit=50, user_id=session.get("user_id"))}
    ), 200


@app.route("/api/report/<int:scan_id>", methods=["GET"])
@login_required
def api_report(scan_id: int):
    """Return full forensic report as JSON or printable HTML view."""
    _ensure_directories()
    record = get_scan(scan_id, user_id=session.get("user_id"))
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
