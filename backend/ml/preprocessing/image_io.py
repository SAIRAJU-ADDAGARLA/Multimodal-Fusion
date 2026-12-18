"""Histopathology image I/O supporting PNG, JPG, TIFF, and optional WSI via OpenSlide."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SUPPORTED_STANDARD_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SUPPORTED_WSI_EXTS = {".svs", ".ndpi", ".mrxs", ".scn", ".bif", ".vms", ".vmu"}
SUPPORTED_EXTENSIONS = SUPPORTED_STANDARD_EXTS | SUPPORTED_WSI_EXTS


@dataclass
class LoadedImage:
    array: np.ndarray  # RGB uint8 HxWx3
    width: int
    height: int
    channels: int
    image_format: str
    is_wsi: bool
    original_dimensions: tuple[int, int]
    scale_factor: float = 1.0
    metadata: dict[str, Any] | None = None


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_openslide_available() -> bool:
    try:
        import openslide  # noqa: F401

        return True
    except Exception:
        return False


def is_tiatoolbox_available() -> bool:
    try:
        import tiatoolbox  # noqa: F401

        return True
    except Exception:
        return False


def load_histopathology_image(
    file_path: str | Path,
    max_dimension: int = 2048,
) -> LoadedImage:
    """Load standard images or WSI thumbnails/regions safely as RGB uint8 numpy arrays."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext in SUPPORTED_WSI_EXTS:
        if not is_openslide_available():
            raise RuntimeError(
                f"Whole-slide format '{ext}' requires OpenSlide (`openslide-python` + native OpenSlide DLLs). "
                "Upload PNG/JPG/TIFF or install OpenSlide binaries on Windows."
            )
        import openslide

        slide = openslide.OpenSlide(str(path))
        try:
            orig_w, orig_h = slide.dimensions
            thumb = slide.get_thumbnail((max_dimension, max_dimension)).convert("RGB")
            arr = np.asarray(thumb, dtype=np.uint8)
            scale = min(arr.shape[1] / max(orig_w, 1), arr.shape[0] / max(orig_h, 1))
            return LoadedImage(
                array=arr,
                width=int(arr.shape[1]),
                height=int(arr.shape[0]),
                channels=3,
                image_format=ext.lstrip(".").upper(),
                is_wsi=True,
                original_dimensions=(int(orig_w), int(orig_h)),
                scale_factor=float(scale),
                metadata={"level_count": slide.level_count, "vendor": slide.properties.get("openslide.vendor")},
            )
        finally:
            slide.close()

    # Standard PNG/JPG/BMP/TIFF path
    with Image.open(path) as img:
        orig_w, orig_h = img.size
        img_format = (img.format or ext.lstrip(".")).upper()
        rgb = img.convert("RGB")
        scale = 1.0
        if max(orig_w, orig_h) > max_dimension:
            scale = max_dimension / float(max(orig_w, orig_h))
            new_size = (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale))))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.uint8)

    return LoadedImage(
        array=arr,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        channels=int(arr.shape[2]),
        image_format=img_format,
        is_wsi=False,
        original_dimensions=(int(orig_w), int(orig_h)),
        scale_factor=float(scale),
        metadata={"downsampled": scale < 1.0},
    )


def inspect_image_header(file_path: str | Path) -> dict[str, Any]:
    """Quick metadata inspection without keeping the full image in RAM."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext in SUPPORTED_WSI_EXTS and is_openslide_available():
        import openslide

        slide = openslide.OpenSlide(str(path))
        try:
            w, h = slide.dimensions
            return {"width": int(w), "height": int(h), "channels": 3, "format": ext.lstrip(".").upper()}
        finally:
            slide.close()

    with Image.open(path) as img:
        w, h = img.size
        mode_channels = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4, "CMYK": 4}
        return {
            "width": int(w),
            "height": int(h),
            "channels": mode_channels.get(img.mode, 3),
            "format": (img.format or ext.lstrip(".")).upper(),
        }
