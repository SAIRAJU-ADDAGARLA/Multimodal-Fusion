"""Stain normalization methods (Reinhard LAB and Macenko optical-density) for H&E slides."""

from __future__ import annotations

import cv2
import numpy as np

# Standard H&E reference statistics in OpenCV LAB space (derived from representative tissue)
DEFAULT_HE_LAB_MEANS = np.array([148.6, 169.8, 118.5], dtype=np.float32)
DEFAULT_HE_LAB_STDS = np.array([34.5, 16.2, 11.8], dtype=np.float32)

# Standard Macenko reference H&E stain matrix (OD space) and max concentrations
DEFAULT_MACENKO_HER = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]], dtype=np.float64)
DEFAULT_MACENKO_MAXC = np.array([1.9705, 1.0308], dtype=np.float64)


def reinhard_normalize(
    rgb: np.ndarray,
    target_means: np.ndarray = DEFAULT_HE_LAB_MEANS,
    target_stds: np.ndarray = DEFAULT_HE_LAB_STDS,
) -> np.ndarray:
    """Reinhard color normalization in CIE LAB space."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(lab)
    for c in range(3):
        ch = lab[:, :, c]
        src_mean = float(np.mean(ch))
        src_std = float(np.std(ch))
        if src_std < 1e-5:
            out[:, :, c] = target_means[c]
        else:
            out[:, :, c] = ((ch - src_mean) / src_std) * target_stds[c] + target_means[c]
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def macenko_normalize(
    rgb: np.ndarray,
    io: float = 240.0,
    alpha: float = 1.0,
    beta: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """Macenko H&E stain normalization via SVD in optical density space.

    Returns `(normalized_rgb, applied)`. Falls back gracefully if image lacks enough tissue OD variance.
    """
    h, w, _ = rgb.shape
    img = rgb.reshape((-1, 3)).astype(np.float64)
    img = np.clip(img, 1.0, 255.0)
    od = -np.log(img / io)

    od_hat = od[~np.any(od < beta, axis=1)]
    if od_hat.shape[0] < 50:
        return rgb.copy(), False

    try:
        cov = np.cov(od_hat.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if np.any(eigvals < 0):
            return rgb.copy(), False
        proj = od_hat @ eigvecs[:, 1:3]
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        min_phi = np.percentile(phi, alpha)
        max_phi = np.percentile(phi, 100.0 - alpha)

        v_min = eigvecs[:, 1:3] @ np.array([np.cos(min_phi), np.sin(min_phi)])
        v_max = eigvecs[:, 1:3] @ np.array([np.cos(max_phi), np.sin(max_phi)])

        if v_min[0] > v_max[0]:
            he = np.array([v_min, v_max]).T
        else:
            he = np.array([v_max, v_min]).T

        y = np.reshape(od, (-1, 3)).T
        concentrations, _, _, _ = np.linalg.lstsq(he, y, rcond=None)
        max_c = np.percentile(concentrations, 99, axis=1)
        if np.any(max_c < 1e-5):
            return rgb.copy(), False

        tmp = max_c / DEFAULT_MACENKO_MAXC
        concentrations = concentrations / tmp[:, np.newaxis]

        inorm = io * np.exp(-DEFAULT_MACENKO_HER @ concentrations)
        inorm = np.clip(inorm.T, 0, 255).astype(np.uint8).reshape((h, w, 3))
        return inorm, True
    except Exception:
        return rgb.copy(), False


def normalize_stain(
    rgb: np.ndarray,
    method: str = "reinhard",
    modality: str = "HE",
) -> tuple[np.ndarray, dict[str, str | bool]]:
    """Apply stain normalization safely. IHC preserves DAB chromogen signal when requested."""
    method_l = (method or "none").lower()
    if method_l == "none":
        return rgb.copy(), {"method": "none", "applied": False, "note": "Normalization disabled."}

    # Preserve IHC brown DAB chromogen signal; avoid aggressive H&E matrix forcing on IHC
    if modality.upper() == "IHC" and method_l == "macenko":
        return rgb.copy(), {
            "method": "none",
            "applied": False,
            "note": "Skipped H&E Macenko normalization on IHC image to preserve DAB chromogen signal.",
        }

    if method_l == "macenko":
        out, applied = macenko_normalize(rgb)
        return out, {
            "method": "macenko" if applied else "reinhard_fallback",
            "applied": applied,
            "note": "Macenko SVD optical-density normalization applied."
            if applied
            else "Insufficient tissue OD variance for Macenko; kept original.",
        }

    if method_l == "reinhard":
        if modality.upper() == "IHC":
            # Mild channel preservation: keep IHC untouched so DAB stain intensity stays scientifically faithful
            return rgb.copy(), {
                "method": "none",
                "applied": False,
                "note": "Preserved original IHC chromogen intensity for quantitative biomarker inspection.",
            }
        return reinhard_normalize(rgb), {
            "method": "reinhard",
            "applied": True,
            "note": "Reinhard LAB color normalization applied to H&E image.",
        }

    return rgb.copy(), {"method": "none", "applied": False, "note": f"Unknown method '{method}'; skipped."}
