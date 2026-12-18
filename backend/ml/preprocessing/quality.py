"""Histopathology image quality control checks."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def estimate_tissue_mask(rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask of likely tissue pixels (excluding white glass background)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Tissue typically has higher saturation than white glass or darker intensity than background
    mask = (saturation > 20) | ((gray < 215) & (value > 15))
    # Exclude very dark scanner borders/ink
    dark_border = gray < 15
    mask = mask & (~dark_border)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = mask.astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    return mask_u8 > 0


def assess_image_quality(rgb: np.ndarray, modality: str = "HE") -> dict[str, Any]:
    """Evaluate tissue coverage, sharpness, brightness, contrast, and saturation."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    tissue_mask = estimate_tissue_mask(rgb)

    tissue_fraction = float(np.mean(tissue_mask))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    mean_saturation = float(np.mean(hsv[:, :, 1]))

    warnings: list[str] = []
    if rgb.shape[0] < 128 or rgb.shape[1] < 128:
        warnings.append("Image resolution is below 128px; patch extraction may be limited.")
    if tissue_fraction < 0.15:
        warnings.append(f"Low tissue coverage ({tissue_fraction * 100:.1f}%). Mostly background detected.")
    if laplacian_var < 25.0:
        warnings.append(f"Potential blur detected (sharpness score {laplacian_var:.1f}).")
    if mean_brightness < 45.0:
        warnings.append("Image appears unusually dark.")
    elif mean_brightness > 245.0:
        warnings.append("Image appears washed out or nearly blank white.")
    if contrast_std < 12.0:
        warnings.append("Very low contrast detected.")

    if len(warnings) == 0:
        status = "pass"
    elif tissue_fraction < 0.05 or mean_brightness > 250.0:
        status = "fail"
    else:
        status = "warn"

    return {
        "modality": modality,
        "status": status,
        "resolution": [int(rgb.shape[1]), int(rgb.shape[0])],
        "tissue_coverage": round(tissue_fraction, 4),
        "sharpness_laplacian": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "mean_saturation": round(mean_saturation, 2),
        "warnings": warnings,
    }
