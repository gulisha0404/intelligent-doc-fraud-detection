"""
ML Anomaly Scorer & Explainable Risk Engine
-------------------------------------------
Combines a scikit-learn IsolationForest model (auto-trained on synthetic
baseline distributions of authentic documents if no persisted model exists)
with weighted forensic rule penalties to output:
- Overall Fraud Risk Score (0-100)
- Verdict: "Authentic", "Suspicious", or "High Risk"
- Explainable breakdown of every triggered red flag with severity (Low/Medium/High)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "isolation_forest.joblib")

FEATURE_COLUMNS = [
    "ela_mean",
    "ela_std",
    "high_error_patch_score",
    "smoothed_patch_ratio",
    "noise_anomaly_score",
    "editing_software_flag",
    "timestamp_anomaly_flag",
    "ocr_conf_drop_score",
    "cross_field_fail_count",
]


def _train_and_save_baseline_model(model_path: str = MODEL_PATH) -> Pipeline:
    """
    Generate a synthetic baseline dataset representing authentic documents
    (low localized ELA spikes, consistent noise variance, no editing software,
    consistent OCR confidence, zero cross-field failures) and fit an
    IsolationForest pipeline.
    """
    rng = np.random.default_rng(42)
    n_samples = 600

    authentic_df = pd.DataFrame(
        {
            "ela_mean": rng.normal(1.8, 0.7, n_samples).clip(0.2, 5.5),
            "ela_std": rng.normal(2.1, 0.8, n_samples).clip(0.3, 6.0),
            "high_error_patch_score": rng.beta(1.2, 12.0, n_samples).clip(0.0, 0.25),
            "smoothed_patch_ratio": rng.beta(1.1, 18.0, n_samples).clip(0.0, 0.12),
            "noise_anomaly_score": rng.beta(1.2, 10.0, n_samples).clip(0.0, 0.30),
            "editing_software_flag": np.zeros(n_samples, dtype=float),
            "timestamp_anomaly_flag": rng.binomial(1, 0.03, n_samples).astype(float),
            "ocr_conf_drop_score": rng.beta(1.2, 14.0, n_samples).clip(0.0, 0.25),
            "cross_field_fail_count": np.zeros(n_samples, dtype=float),
        }
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=150,
                    contamination=0.06,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(authentic_df[FEATURE_COLUMNS])

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    return pipeline


def get_or_create_model(model_path: str = MODEL_PATH) -> Pipeline:
    """Load the persisted IsolationForest pipeline, or initialize it if missing."""
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass
    return _train_and_save_baseline_model(model_path)


def compute_fraud_score(
    image_forensics: Dict[str, Any],
    metadata: Dict[str, Any],
    ocr_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aggregate Image Forensics, Metadata, Cross-Field OCR, and IsolationForest
    anomaly detection into a 0-100 Fraud Risk Score and explainable findings.
    """
    model = get_or_create_model()

    features = pd.DataFrame(
        [
            {
                "ela_mean": float(image_forensics.get("ela_mean", 0.0)),
                "ela_std": float(image_forensics.get("ela_std", 0.0)),
                "high_error_patch_score": float(
                    image_forensics.get("high_error_patch_score", 0.0)
                ),
                "smoothed_patch_ratio": float(
                    image_forensics.get("smoothed_patch_ratio", 0.0)
                ),
                "noise_anomaly_score": float(
                    image_forensics.get("noise_anomaly_score", 0.0)
                ),
                "editing_software_flag": 1.0
                if metadata.get("editing_software_flagged")
                else 0.0,
                "timestamp_anomaly_flag": 1.0
                if metadata.get("timestamp_anomaly")
                else 0.0,
                "ocr_conf_drop_score": float(
                    ocr_result.get("metrics", {}).get("conf_drop_score", 0.0)
                ),
                "cross_field_fail_count": float(
                    ocr_result.get("cross_field_fail_count", 0)
                ),
            }
        ]
    )[FEATURE_COLUMNS]

    # decision_function: positive = inlier (authentic), negative = outlier (anomalous)
    raw_decision = float(model.decision_function(features)[0])
    is_outlier = int(model.predict(features)[0]) == -1

    # Map decision_function (roughly [-0.35, +0.25]) to ML anomaly score 0..100
    ml_anomaly_score = round(
        float(np.clip((0.14 - raw_decision) / 0.42 * 100.0, 0.0, 100.0)), 1
    )

    # Weighted rule penalties (0..100 scale)
    rule_penalty = 0.0
    rule_penalty += float(image_forensics.get("high_error_patch_score", 0.0)) * 28.0
    rule_penalty += float(image_forensics.get("noise_anomaly_score", 0.0)) * 18.0
    if metadata.get("editing_software_flagged"):
        rule_penalty += 22.0
    if metadata.get("timestamp_anomaly"):
        rule_penalty += 12.0
    rule_penalty += min(30.0, float(ocr_result.get("cross_field_fail_count", 0)) * 24.0)
    rule_penalty += float(ocr_result.get("metrics", {}).get("conf_drop_score", 0.0)) * 12.0

    # Blend ML anomaly score (35%) and deterministic forensic penalties (65%)
    combined_score = round(
        float(np.clip(0.35 * ml_anomaly_score + 0.65 * min(100.0, rule_penalty), 0.0, 100.0)),
        1,
    )

    if combined_score >= 65.0:
        verdict = "High Risk"
    elif combined_score >= 35.0:
        verdict = "Suspicious"
    else:
        verdict = "Authentic"

    # Collect explainable findings across all 4 categories
    findings: List[Dict[str, str]] = []
    findings.extend(image_forensics.get("flags", []))
    findings.extend(metadata.get("flags", []))
    findings.extend(ocr_result.get("flags", []))

    if is_outlier or ml_anomaly_score >= 55.0:
        findings.append(
            {
                "category": "ML Anomaly Score",
                "severity": "High" if ml_anomaly_score >= 70.0 else "Medium",
                "title": "IsolationForest Statistical Outlier",
                "description": (
                    f"The multi-feature IsolationForest model flagged this document as a "
                    f"statistical outlier (ML anomaly score: {ml_anomaly_score}/100, "
                    f"decision margin: {raw_decision:+.3f})."
                ),
            }
        )
    else:
        findings.append(
            {
                "category": "ML Anomaly Score",
                "severity": "Low",
                "title": "Within Authentic Baseline Distribution",
                "description": (
                    f"IsolationForest model classifies the combined forensic feature vector "
                    f"as consistent with authentic baselines (ML anomaly score: {ml_anomaly_score}/100)."
                ),
            }
        )

    return {
        "risk_score": combined_score,
        "verdict": verdict,
        "ml_anomaly_score": ml_anomaly_score,
        "ml_is_outlier": is_outlier,
        "ml_decision_function": round(raw_decision, 4),
        "rule_penalty": round(min(100.0, rule_penalty), 1),
        "findings": findings,
    }
