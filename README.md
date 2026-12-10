# Intelligent Document Fraud Detection System

A modular, production-style Flask web application that detects altered certificates, forged invoices, and inconsistent government documents using **Image Forensics (ELA & Noise Variance)**, **Metadata Inspection**, **OCR Cross-Field Verification**, and **ML Anomaly Detection (IsolationForest)**.

## Features

- **Image Forensics (`forensics/image_forensics.py`)**:
  - **Error Level Analysis (ELA)**: Re-compresses documents at JPEG quality 90, computes amplified pixel differences, generates a JET heatmap, and scores localized high-error patches.
  - **Noise Variance Analysis**: Computes block-wise Laplacian variance to detect smoothed, blurred, or erased patches on scans and PNGs.
  - **Suspect Region Overlay**: Automatically merges anomalous ELA/noise regions into ranked red bounding boxes on the original document.
  - **PDF Support**: Rasterizes PDFs via PyMuPDF (`fitz`) at 200 DPI.
- **Metadata Analyzer (`forensics/metadata_analyzer.py`)**:
  - Extracts EXIF, XMP, PNG text chunks, and PDF metadata (`ExifRead`, `piexif`, `PyMuPDF`).
  - Flags editing software signatures (Adobe Photoshop, Canva, GIMP, ILovePDF, Smallpdf, etc.) and creation vs. modification timestamp anomalies.
- **OCR & Cross-Field Verifier (`forensics/ocr_verifier.py`)**:
  - **Invoice**: Extracts Subtotal, Tax, Total, Dates, and GSTIN/PAN; verifies `Subtotal + Tax == Total` and date ordering.
  - **Certificate**: Checks word-level OCR confidence drops and horizontal baseline alignment jitter.
  - **Government ID**: Validates 12-digit Aadhaar numbers using the **Verhoeff checksum algorithm**, 10-character PAN regex/entity codes, and DOB vs. issue-date logic.
  - Gracefully degrades with a clear diagnostic banner if the Tesseract binary is not on `PATH`.
- **ML Anomaly Scorer (`forensics/anomaly_scorer.py`)**:
  - Auto-initializes a `scikit-learn` `IsolationForest` + `StandardScaler` pipeline on synthetic authentic baselines (`models/isolation_forest.joblib`) and combines it with weighted forensic penalties to output a `0–100` Risk Score, Verdict (`Authentic`, `Suspicious`, `High Risk`), and explainable findings.
- **Dashboard & Reporting (`templates/index.html`, `templates/report.html`)**:
  - Dark/light theme toggle, drag-and-drop upload, "Load Demo Sample" (Genuine vs. Tampered invoice), Chart.js Risk Gauge, side-by-side zoomed forensics viewer, SQLite scan history, and printable HTML/PDF forensic reports.

## Setup Instructions

### 1. Install Python Dependencies
Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

### 2. Install Tesseract OCR (Optional but Recommended for Text Verification)
The app runs cleanly without Tesseract (gracefully skipping OCR checks), but full text extraction and cross-field verification require the Tesseract binary:

1. Download the official Windows installer from the UB Mannheim Tesseract repository:  
   `https://github.com/UB-Mannheim/tesseract/wiki`
2. Run the installer (default path is `C:\Program Files\Tesseract-OCR`).
3. Add `C:\Program Files\Tesseract-OCR` to your Windows **System Environment Variables -> Path**.
4. Open a new terminal and verify:
   ```powershell
   tesseract --version
   ```

### 3. Run the Application

```bash
python app.py
```

Open your browser to `http://127.0.0.1:5000` and click **Load Demo Sample** to test both the Genuine Invoice and Tampered Invoice immediately.
