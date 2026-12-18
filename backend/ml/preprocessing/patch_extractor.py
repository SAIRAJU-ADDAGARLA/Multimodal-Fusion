"""Configurable patch extraction with background and low-information filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ml.preprocessing.quality import estimate_tissue_mask


def extract_patches(
    rgb: np.ndarray,
    output_dir: str | Path,
    modality: str,
    patch_size: int = 256,
    stride: int | None = None,
    tissue_threshold: float = 0.15,
    min_std: float = 8.0,
    max_patches: int = 64,
    sample_id: str | None = None,
    patient_id: str | None = None,
) -> list[dict[str, Any]]:
    """Extract informative RGB patches, save PNG files, and return structured metadata."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if patch_size < 32:
        raise ValueError("patch_size must be at least 32 pixels.")
    step = stride if stride and stride > 0 else patch_size

    h, w, _ = rgb.shape
    work_rgb = rgb
    # Pad image cleanly if smaller than a single patch
    if h < patch_size or w < patch_size:
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        work_rgb = cv2.copyMakeBorder(
            rgb, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        h, w, _ = work_rgb.shape

    tissue_mask = estimate_tissue_mask(work_rgb)
    patches_meta: list[dict[str, Any]] = []

    y_positions = list(range(0, max(1, h - patch_size + 1), step))
    x_positions = list(range(0, max(1, w - patch_size + 1), step))

    # Ensure edge strips are covered when image doesn't divide evenly
    if y_positions[-1] != h - patch_size:
        y_positions.append(h - patch_size)
    if x_positions[-1] != w - patch_size:
        x_positions.append(w - patch_size)

    candidates: list[tuple[float, int, int, float, float, np.ndarray]] = []
    for y in y_positions:
        for x in x_positions:
            patch = work_rgb[y : y + patch_size, x : x + patch_size]
            mask_patch = tissue_mask[y : y + patch_size, x : x + patch_size]
            tissue_ratio = float(np.mean(mask_patch))
            gray_std = float(np.std(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)))

            if tissue_ratio < tissue_threshold or gray_std < min_std:
                continue
            score = tissue_ratio * (1.0 + min(gray_std / 50.0, 1.0))
            candidates.append((score, x, y, tissue_ratio, gray_std, patch))

    # If filtering removed everything (e.g., very pale synthetic/test patch), keep the single most informative patch
    if not candidates:
        patch = work_rgb[0:patch_size, 0:patch_size]
        tissue_ratio = float(np.mean(tissue_mask[0:patch_size, 0:patch_size]))
        gray_std = float(np.std(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)))
        candidates.append((0.0, 0, 0, tissue_ratio, gray_std, patch))

    # Keep highest-information patches up to max_patches while preserving deterministic grid order
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_patches]
    selected.sort(key=lambda item: (item[2], item[1]))

    prefix = modality.lower()
    for idx, (_score, x, y, tissue_ratio, gray_std, patch) in enumerate(selected):
        filename = f"{prefix}_patch_{idx:04d}_x{x}_y{y}.png"
        patch_file = out_path / filename
        Image.fromarray(patch).save(patch_file)
        patches_meta.append(
            {
                "patch_id": f"{prefix}_{idx:04d}",
                "modality": modality.upper(),
                "index": idx,
                "x": int(x),
                "y": int(y),
                "width": int(patch_size),
                "height": int(patch_size),
                "tissue_ratio": round(tissue_ratio, 4),
                "intensity_std": round(gray_std, 2),
                "filename": filename,
                "path": str(patch_file),
                "sample_id": sample_id,
                "patient_id": patient_id,
            }
        )

    return patches_meta


def create_patch_montage(
    patches_meta: list[dict[str, Any]],
    output_path: str | Path,
    max_tiles: int = 12,
    tile_size: int = 160,
    cols: int = 4,
) -> Path | None:
    """Create a grid preview PNG from extracted patch metadata."""
    if not patches_meta:
        return None

    selected = patches_meta[:max_tiles]
    rows = (len(selected) + cols - 1) // cols
    canvas = np.full((rows * tile_size, cols * tile_size, 3), 245, dtype=np.uint8)

    for idx, meta in enumerate(selected):
        p = Path(meta["path"])
        if not p.is_file():
            continue
        with Image.open(p) as im:
            tile = np.asarray(im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.BILINEAR))
        r = idx // cols
        c = idx % cols
        canvas[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size] = tile

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_file)
    return out_file
