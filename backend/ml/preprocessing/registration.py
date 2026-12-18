"""Cross-modality H&E vs IHC alignment check and optional rigid/affine registration."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _to_structure_gray(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def check_and_register_pair(
    he_rgb: np.ndarray,
    ihc_rgb: np.ndarray,
    align_ihc: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate geometric alignment between H&E and IHC images.

    Never assumes images are pixel-aligned. Uses ORB keypoint matching + RANSAC affine/homography
    plus gradient phase correlation as a secondary check.
    """
    he_h, he_w = he_rgb.shape[:2]
    ihc_h, ihc_w = ihc_rgb.shape[:2]
    aspect_he = he_w / max(he_h, 1)
    aspect_ihc = ihc_w / max(ihc_h, 1)
    aspect_diff = abs(aspect_he - aspect_ihc) / max(aspect_he, 1e-6)

    work_w = 512
    work_h = max(64, int(round(work_w / max(aspect_he, 0.25))))
    work_size = (work_w, min(work_h, 512))

    he_g = _to_structure_gray(he_rgb, work_size)
    ihc_g = _to_structure_gray(ihc_rgb, work_size)

    # Edge magnitude maps are more stain-invariant than raw RGB intensities
    he_edges = cv2.Sobel(he_g, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(he_g, cv2.CV_32F, 0, 1, ksize=3) ** 2
    ihc_edges = cv2.Sobel(ihc_g, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ihc_g, cv2.CV_32F, 0, 1, ksize=3) ** 2
    he_edges_n = np.sqrt(he_edges)
    ihc_edges_n = np.sqrt(ihc_edges)

    # 1. Phase correlation on tissue edge maps
    shift, phase_response = cv2.phaseCorrelate(he_edges_n, ihc_edges_n)
    shift_x, shift_y = float(shift[0]), float(shift[1])

    # 2. ORB feature matching + RANSAC affine estimation
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(he_g, None)
    kp2, des2 = orb.detectAndCompute(ihc_g, None)

    good_matches = []
    inlier_ratio = 0.0
    rotation_deg = 0.0
    affine_matrix = None

    if des1 is not None and des2 is not None and len(des1) >= 8 and len(des2) >= 8:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = matcher.knnMatch(des1, des2, k=2)
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good_matches.append(pair[0])

        if len(good_matches) >= 6:
            src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            mat, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
            if mat is not None and inliers is not None:
                affine_matrix = mat
                inlier_ratio = float(np.mean(inliers))
                rotation_deg = float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))

    # 3. Structural correlation (gradient magnitude cosine / Pearson)
    flat1 = he_edges_n.flatten()
    flat2 = ihc_edges_n.flatten()
    denom = float(np.linalg.norm(flat1) * np.linalg.norm(flat2))
    edge_similarity = float(np.dot(flat1, flat2) / denom) if denom > 1e-8 else 0.0

    confidence = round(float(min(1.0, 0.45 * edge_similarity + 0.35 * inlier_ratio + 0.20 * max(0.0, phase_response))), 4)
    same_dimensions = (he_w == ihc_w) and (he_h == ihc_h)
    is_likely_aligned = (
        aspect_diff < 0.15
        and abs(shift_x) < 0.08 * work_size[0]
        and abs(shift_y) < 0.08 * work_size[1]
        and abs(rotation_deg) < 10.0
        and (edge_similarity > 0.35 or inlier_ratio > 0.35)
    )

    registered_ihc = ihc_rgb
    registration_applied = False
    if align_ihc and affine_matrix is not None and inlier_ratio >= 0.25:
        sx = he_w / float(work_size[0])
        sy = he_h / float(work_size[1])
        scaled_mat = affine_matrix.copy()
        scaled_mat[0, 2] *= sx
        scaled_mat[1, 2] *= sy
        # Resize IHC to H&E size before applying scaled affine transform
        ihc_resized = cv2.resize(ihc_rgb, (he_w, he_h), interpolation=cv2.INTER_LINEAR)
        registered_ihc = cv2.warpAffine(
            ihc_resized,
            scaled_mat,
            (he_w, he_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        registration_applied = True

    if is_likely_aligned:
        recommendation = "Images show consistent structural alignment; patch-level pairing is reasonable."
    elif aspect_diff >= 0.2:
        recommendation = (
            "Aspect ratios differ noticeably. Images may represent different magnifications or regions; "
            "verify pairing before interpreting cross-attention maps."
        )
    else:
        recommendation = (
            "Potential spatial offset or serial-section mismatch detected. "
            "Apply registration or treat H&E and IHC patches as slide-level (non-pixel-aligned) pairs."
        )

    report: dict[str, Any] = {
        "method": "ORB_RANSAC_plus_EdgePhaseCorrelation",
        "he_dimensions": [int(he_w), int(he_h)],
        "ihc_dimensions": [int(ihc_w), int(ihc_h)],
        "same_dimensions": same_dimensions,
        "aspect_ratio_diff": round(float(aspect_diff), 4),
        "phase_shift_px_norm": [round(shift_x, 2), round(shift_y, 2)],
        "phase_response": round(float(phase_response), 4),
        "orb_good_matches": len(good_matches),
        "ransac_inlier_ratio": round(inlier_ratio, 4),
        "estimated_rotation_deg": round(rotation_deg, 2),
        "edge_structural_similarity": round(edge_similarity, 4),
        "alignment_confidence": confidence,
        "is_likely_aligned": bool(is_likely_aligned),
        "registration_applied": registration_applied,
        "recommendation": recommendation,
    }
    return registered_ihc, report
