"""End-to-end preprocessing orchestrator for H&E and optional IHC histopathology images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from ml.preprocessing.image_io import load_histopathology_image
from ml.preprocessing.patch_extractor import create_patch_montage, extract_patches
from ml.preprocessing.quality import assess_image_quality
from ml.preprocessing.registration import check_and_register_pair
from ml.preprocessing.stain_norm import normalize_stain


def run_preprocessing_pipeline(
    output_dir: str | Path,
    he_path: str | Path | None = None,
    ihc_path: str | Path | None = None,
    patch_size: int = 256,
    stride: int = 256,
    stain_normalization: str = "reinhard",
    tissue_threshold: float = 0.15,
    max_patches: int = 36,
    align_ihc: bool = False,
    sample_id: str | None = None,
    patient_id: str | None = None,
) -> dict[str, Any]:
    """Run image loading, quality checks, stain normalization, registration check, and patching."""
    if not he_path and not ihc_path:
        raise ValueError("At least one image (H&E or IHC) must be provided.")

    out_root = Path(output_dir)
    processed_dir = out_root / "processed"
    patches_dir = out_root / "patches"
    processed_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)

    he_loaded = load_histopathology_image(he_path) if he_path else None
    ihc_loaded = load_histopathology_image(ihc_path) if ihc_path else None

    he_quality = None
    ihc_quality = None
    alignment_report = None
    he_norm_info = None
    ihc_norm_info = None
    he_patches: list[dict[str, Any]] = []
    ihc_patches: list[dict[str, Any]] = []
    previews: dict[str, str] = {}

    if he_loaded is not None:
        he_quality = assess_image_quality(he_loaded.array, modality="HE")
        he_norm, he_norm_info = normalize_stain(he_loaded.array, method=stain_normalization, modality="HE")

        he_orig_file = processed_dir / "he_original.png"
        he_proc_file = processed_dir / "he_processed.png"
        Image.fromarray(he_loaded.array).save(he_orig_file)
        Image.fromarray(he_norm).save(he_proc_file)
        previews["he_original"] = he_orig_file.name
        previews["he_processed"] = he_proc_file.name

        he_patches = extract_patches(
            he_norm,
            output_dir=patches_dir / "he",
            modality="HE",
            patch_size=patch_size,
            stride=stride,
            tissue_threshold=tissue_threshold,
            max_patches=max_patches,
            sample_id=sample_id,
            patient_id=patient_id,
        )
        montage = create_patch_montage(he_patches, processed_dir / "he_patch_montage.png")
        if montage is not None:
            previews["he_patch_montage"] = montage.name

    if ihc_loaded is not None:
        ihc_quality = assess_image_quality(ihc_loaded.array, modality="IHC")
        ihc_array = ihc_loaded.array

        if he_loaded is not None:
            ihc_array, alignment_report = check_and_register_pair(
                he_loaded.array, ihc_loaded.array, align_ihc=align_ihc
            )

        ihc_norm, ihc_norm_info = normalize_stain(ihc_array, method=stain_normalization, modality="IHC")

        ihc_orig_file = processed_dir / "ihc_original.png"
        ihc_proc_file = processed_dir / "ihc_processed.png"
        Image.fromarray(ihc_loaded.array).save(ihc_orig_file)
        Image.fromarray(ihc_norm).save(ihc_proc_file)
        previews["ihc_original"] = ihc_orig_file.name
        previews["ihc_processed"] = ihc_proc_file.name

        ihc_patches = extract_patches(
            ihc_norm,
            output_dir=patches_dir / "ihc",
            modality="IHC",
            patch_size=patch_size,
            stride=stride,
            tissue_threshold=tissue_threshold,
            max_patches=max_patches,
            sample_id=sample_id,
            patient_id=patient_id,
        )
        montage = create_patch_montage(ihc_patches, processed_dir / "ihc_patch_montage.png")
        if montage is not None:
            previews["ihc_patch_montage"] = montage.name

    paired_count = min(len(he_patches), len(ihc_patches)) if (he_patches and ihc_patches) else 0

    metadata = {
        "sample_id": sample_id,
        "patient_id": patient_id,
        "patch_size": patch_size,
        "stride": stride,
        "stain_normalization": stain_normalization,
        "tissue_threshold": tissue_threshold,
        "he_normalization_info": he_norm_info,
        "ihc_normalization_info": ihc_norm_info,
        "he_quality": he_quality,
        "ihc_quality": ihc_quality,
        "alignment": alignment_report,
        "he_patch_count": len(he_patches),
        "ihc_patch_count": len(ihc_patches),
        "paired_patch_count": paired_count,
        "previews": previews,
        "he_patches": he_patches,
        "ihc_patches": ihc_patches,
    }
    metadata_file = out_root / "preprocessing_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["metadata_path"] = str(metadata_file)
    return metadata
