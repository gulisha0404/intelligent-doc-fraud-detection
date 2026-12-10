"""
Image Forensics Module
----------------------
Implements:
1. PDF-to-image rasterization (via PyMuPDF / fitz) for PDF uploads.
2. Error Level Analysis (ELA): re-saves the image at JPEG quality 90,
   computes amplified pixel-wise absolute differences, generates a JET
   heatmap, and scores localized high-error patches.
3. Noise Variance Analysis: computes block-wise Laplacian variance to
   detect artificially smoothed, blurred, or erased regions on scans/PNGs.
4. Bounding-box overlay generator highlighting top suspicious regions.
"""

from __future__ import annotations

import io
import os
from typing import Any, Dict, List, Tuple

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image


def load_document_as_rgb(
    file_path: str, preview_out_path: str
) -> Tuple[np.ndarray, bool]:
    """
    Load an image (JPG/PNG) or first page of a PDF as an RGB numpy array.
    Saves a web-displayable PNG preview at `preview_out_path`.

    Returns:
        (rgb_array, is_pdf)
    """
    ext = os.path.splitext(file_path)[1].lower()
    os.makedirs(os.path.dirname(preview_out_path), exist_ok=True)

    if ext == ".pdf":
        with fitz.open(file_path) as doc:
            if len(doc) == 0:
                raise ValueError("Uploaded PDF has no pages.")
            page = doc[0]
            # Render at 200 DPI for crisp OCR and forensic inspection
            pix = page.get_pixmap(dpi=200, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img.save(preview_out_path, format="PNG")
            return np.array(img), True

    with Image.open(file_path) as img:
        rgb_img = img.convert("RGB")
        # Resize very large images down slightly for predictable performance
        max_dim = 2200
        if max(rgb_img.size) > max_dim:
            rgb_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb_img.save(preview_out_path, format="PNG")
        return np.array(rgb_img), False


def compute_ela(
    rgb_image: np.ndarray,
    ela_out_path: str,
    quality: int = 90,
    amplification: float = 15.0,
    block_size: int = 24,
) -> Dict[str, Any]:
    """
    Perform Error Level Analysis (ELA).

    Algorithm:
    - Re-compress the RGB image in memory as JPEG at `quality` (default 90).
    - Compute pixel-wise absolute difference |Original - Recompressed|.
    - Amplify differences by `amplification` and map to a JET color heatmap.
    - Partition the difference map into `block_size x block_size` blocks to
      detect localized high-error patches (indicative of splicing or pasted text),
      distinguishing them from uniform global compression noise.
    """
    pil_orig = Image.fromarray(rgb_image)
    buffer = io.BytesIO()
    pil_orig.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as recompressed_pil:
        recompressed = np.array(recompressed_pil.convert("RGB"))

    diff = np.abs(rgb_image.astype(np.float32) - recompressed.astype(np.float32))
    ela_gray = np.mean(diff, axis=2)

    ela_mean = float(np.mean(ela_gray))
    ela_std = float(np.std(ela_gray))
    ela_max = float(np.max(ela_gray))

    # Generate amplified heatmap image
    amplified = np.clip(ela_gray * amplification, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(amplified, cv2.COLORMAP_JET)
    os.makedirs(os.path.dirname(ela_out_path), exist_ok=True)
    cv2.imwrite(ela_out_path, heatmap_bgr)

    # Block-wise localized high-error patch detection
    h, w = ela_gray.shape
    rows = max(1, h // block_size)
    cols = max(1, w // block_size)
    block_means = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        y0, y1 = r * block_size, min(h, (r + 1) * block_size)
        for c in range(cols):
            x0, x1 = c * block_size, min(w, (c + 1) * block_size)
            block_means[r, c] = float(np.mean(ela_gray[y0:y1, x0:x1]))

    median_block = float(np.median(block_means))
    p95_block = float(np.percentile(block_means, 95))
    spike_threshold = max(ela_mean + 2.5 * ela_std, median_block * 2.6, 2.2)

    suspect_mask = block_means > spike_threshold
    suspect_block_count = int(np.sum(suspect_mask))
    total_blocks = rows * cols
    suspect_ratio = suspect_block_count / max(1, total_blocks)

    # Localized spike ratio: compares 95th percentile block error to median
    spike_ratio = p95_block / max(median_block, 0.5)
    # Score 0..1: high when a small/medium localized region spikes above background
    if suspect_block_count == 0:
        high_error_patch_score = 0.0
    else:
        localization_factor = min(1.0, suspect_ratio * 12.0)
        intensity_factor = min(1.0, max(0.0, (spike_ratio - 2.0) / 4.0))
        high_error_patch_score = round(
            float(min(1.0, 0.55 * localization_factor + 0.45 * intensity_factor)), 4
        )

    return {
        "ela_mean": round(ela_mean, 3),
        "ela_std": round(ela_std, 3),
        "ela_max": round(ela_max, 3),
        "high_error_patch_score": high_error_patch_score,
        "suspect_block_count": suspect_block_count,
        "total_blocks": total_blocks,
        "ela_block_means": block_means,
        "ela_suspect_mask": suspect_mask,
    }


def compute_noise_variance(
    rgb_image: np.ndarray,
    block_size: int = 32,
) -> Dict[str, Any]:
    """
    Perform Block-Wise Noise Variance Analysis using the Laplacian operator.

    Algorithm:
    - Convert image to grayscale.
    - Divide into `block_size x block_size` blocks.
    - Compute `Var(Laplacian(block))` for each block as a proxy for local
      high-frequency texture/noise energy.
    - Exclude uniform blank paper margins (pixel std < 2.0) when computing
      the baseline content noise median.
    - Flag content blocks whose Laplacian variance drops sharply below the
      baseline (< 18% of median) or spikes anomalously (> 5x median), which
      indicates smoothing/erasing/airbrushing or foreign pasted patches.
    """
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    rows = max(1, h // block_size)
    cols = max(1, w // block_size)

    lap_vars = np.zeros((rows, cols), dtype=np.float32)
    pixel_stds = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        y0, y1 = r * block_size, min(h, (r + 1) * block_size)
        for c in range(cols):
            x0, x1 = c * block_size, min(w, (c + 1) * block_size)
            patch = gray[y0:y1, x0:x1]
            pixel_stds[r, c] = float(np.std(patch))
            lap = cv2.Laplacian(patch, cv2.CV_64F)
            lap_vars[r, c] = float(lap.var())

    # Focus on non-blank blocks (std >= 3.0) to avoid white margins skewing stats
    active_mask = pixel_stds >= 3.0
    if np.sum(active_mask) < 4:
        active_vars = lap_vars.flatten()
    else:
        active_vars = lap_vars[active_mask]

    median_var = float(np.median(active_vars))
    mean_var = float(np.mean(active_vars))
    std_var = float(np.std(active_vars))

    # Detect smoothed/erased patches inside active or near-active regions
    low_thresh = max(1.0, median_var * 0.15)
    high_thresh = max(50.0, median_var * 5.5)

    smoothed_mask = (pixel_stds >= 1.5) & (pixel_stds < 15.0) & (lap_vars < low_thresh)
    high_noise_mask = active_mask & (lap_vars > high_thresh)
    combined_noise_mask = smoothed_mask | high_noise_mask

    active_count = max(1, int(np.sum(active_mask)))
    smoothed_ratio = float(np.sum(smoothed_mask)) / active_count
    outlier_ratio = float(np.sum(combined_noise_mask)) / active_count

    # Normalized anomaly score (0..1)
    cv_ratio = std_var / max(median_var, 1.0)
    noise_anomaly_score = round(
        float(min(1.0, outlier_ratio * 3.5 + max(0.0, (cv_ratio - 1.5) * 0.12))), 4
    )

    return {
        "noise_mean_var": round(mean_var, 2),
        "noise_std_var": round(std_var, 2),
        "noise_median_var": round(median_var, 2),
        "smoothed_patch_ratio": round(smoothed_ratio, 4),
        "noise_anomaly_score": noise_anomaly_score,
        "noise_suspect_mask": combined_noise_mask,
        "noise_block_size": block_size,
    }


def generate_suspect_overlay(
    rgb_image: np.ndarray,
    ela_result: Dict[str, Any],
    noise_result: Dict[str, Any],
    annotated_out_path: str,
    ela_block_size: int = 24,
    max_regions: int = 6,
) -> List[Dict[str, Any]]:
    """
    Merge suspicious ELA and Noise Variance regions into bounding boxes,
    draw red suspect overlays on the original image, and return region metadata.
    """
    h, w, _ = rgb_image.shape
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    # Project ELA suspect blocks onto pixel mask
    ela_mask = ela_result["ela_suspect_mask"]
    erows, ecols = ela_mask.shape
    for r in range(erows):
        for c in range(ecols):
            if ela_mask[r, c]:
                y0, y1 = r * ela_block_size, min(h, (r + 1) * ela_block_size)
                x0, x1 = c * ela_block_size, min(w, (c + 1) * ela_block_size)
                combined_mask[y0:y1, x0:x1] = 255

    # Project Noise Variance suspect blocks onto pixel mask
    noise_mask = noise_result["noise_suspect_mask"]
    nbs = noise_result["noise_block_size"]
    nrows, ncols = noise_mask.shape
    for r in range(nrows):
        for c in range(ncols):
            if noise_mask[r, c]:
                y0, y1 = r * nbs, min(h, (r + 1) * nbs)
                x0, x1 = c * nbs, min(w, (c + 1) * nbs)
                combined_mask[y0:y1, x0:x1] = 255

    # Morphological closing to merge nearby suspect blocks into coherent regions
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    merged_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        merged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    regions: List[Dict[str, Any]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        # Ignore tiny artifacts or full-page boxes (> 65% of image)
        if bw < 20 or bh < 20 or area > 0.65 * (h * w):
            continue

        # Determine dominant reason inside this box
        r0, r1 = y // ela_block_size, min(erows, (y + bh) // ela_block_size + 1)
        c0, c1 = x // ela_block_size, min(ecols, (x + bw) // ela_block_size + 1)
        ela_hits = int(np.sum(ela_mask[r0:r1, c0:c1])) if r1 > r0 and c1 > c0 else 0

        nr0, nr1 = y // nbs, min(nrows, (y + bh) // nbs + 1)
        nc0, nc1 = x // nbs, min(ncols, (x + bw) // nbs + 1)
        noise_hits = (
            int(np.sum(noise_mask[nr0:nr1, nc0:nc1])) if nr1 > nr0 and nc1 > nc0 else 0
        )

        if ela_hits > 0 and noise_hits > 0:
            reason = "ELA + Noise Anomaly"
        elif ela_hits > 0:
            reason = "ELA Compression Spike"
        else:
            reason = "Noise Variance Anomaly"

        score = float(ela_hits * 2 + noise_hits * 1.5) * (1.0 + min(area / 5000.0, 2.0))
        regions.append(
            {
                "x": int(x),
                "y": int(y),
                "w": int(bw),
                "h": int(bh),
                "reason": reason,
                "score": round(score, 2),
            }
        )

    # Keep top-ranked regions
    regions.sort(key=lambda r: r["score"], reverse=True)
    regions = regions[:max_regions]

    # Render annotated image (BGR for OpenCV)
    annotated_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    overlay = annotated_bgr.copy()

    for idx, reg in enumerate(regions, start=1):
        x, y, bw, bh = reg["x"], reg["y"], reg["w"], reg["h"]
        # Translucent red fill
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (0, 0, 235), -1)
        # Crisp red border
        cv2.rectangle(annotated_bgr, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
        label = f"#{idx} {reg['reason']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(th + 8, y)
        cv2.rectangle(
            annotated_bgr, (x, ly - th - 8), (x + tw + 10, ly), (0, 0, 210), -1
        )
        cv2.putText(
            annotated_bgr,
            label,
            (x + 5, ly - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Blend translucent fill
    cv2.addWeighted(overlay, 0.16, annotated_bgr, 0.84, 0, annotated_bgr)
    os.makedirs(os.path.dirname(annotated_out_path), exist_ok=True)
    cv2.imwrite(annotated_out_path, annotated_bgr)

    return regions


def analyze_image_forensics(
    file_path: str,
    preview_out_path: str,
    ela_out_path: str,
    annotated_out_path: str,
) -> Dict[str, Any]:
    """
    Run the complete image forensics pipeline on an uploaded JPG, PNG, or PDF.
    """
    rgb_image, is_pdf = load_document_as_rgb(file_path, preview_out_path)
    ela_result = compute_ela(rgb_image, ela_out_path)
    noise_result = compute_noise_variance(rgb_image)
    suspect_regions = generate_suspect_overlay(
        rgb_image, ela_result, noise_result, annotated_out_path
    )

    flags: List[Dict[str, str]] = []
    if ela_result["high_error_patch_score"] >= 0.55:
        flags.append(
            {
                "category": "Image Forensics",
                "severity": "High",
                "title": "Localized ELA Compression Anomaly",
                "description": (
                    f"Detected {ela_result['suspect_block_count']} localized high-error "
                    f"blocks (patch score {ela_result['high_error_patch_score']:.2f}), "
                    "strongly suggesting pasted text or spliced regions."
                ),
            }
        )
    elif ela_result["high_error_patch_score"] >= 0.25:
        flags.append(
            {
                "category": "Image Forensics",
                "severity": "Medium",
                "title": "Moderate ELA Variance Detected",
                "description": (
                    f"Detected {ela_result['suspect_block_count']} localized blocks with "
                    "elevated JPEG re-compression error relative to the document baseline."
                ),
            }
        )

    if noise_result["noise_anomaly_score"] >= 0.45:
        flags.append(
            {
                "category": "Image Forensics",
                "severity": "High" if noise_result["noise_anomaly_score"] >= 0.7 else "Medium",
                "title": "Inconsistent Noise / Smoothed Patch",
                "description": (
                    f"Block-wise Laplacian variance shows abnormal smoothing or texture "
                    f"discontinuity (noise anomaly score {noise_result['noise_anomaly_score']:.2f})."
                ),
            }
        )

    # Strip large numpy arrays before returning JSON-serializable dict
    return {
        "is_pdf": is_pdf,
        "dimensions": {"width": int(rgb_image.shape[1]), "height": int(rgb_image.shape[0])},
        "ela_mean": ela_result["ela_mean"],
        "ela_std": ela_result["ela_std"],
        "ela_max": ela_result["ela_max"],
        "high_error_patch_score": ela_result["high_error_patch_score"],
        "suspect_block_count": ela_result["suspect_block_count"],
        "noise_mean_var": noise_result["noise_mean_var"],
        "noise_std_var": noise_result["noise_std_var"],
        "smoothed_patch_ratio": noise_result["smoothed_patch_ratio"],
        "noise_anomaly_score": noise_result["noise_anomaly_score"],
        "suspect_regions": suspect_regions,
        "flags": flags,
    }
