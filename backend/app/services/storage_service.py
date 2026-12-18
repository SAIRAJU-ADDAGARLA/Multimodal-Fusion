"""Secure local file storage helpers with strict format, size, and traversal checks."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.config import settings
from ml.preprocessing.image_io import SUPPORTED_EXTENSIONS

MAX_FILE_SIZE_MB = 150
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.png"


def get_analysis_dir(analysis_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", analysis_id):
        raise HTTPException(status_code=400, detail="Invalid analysis ID format.")
    root = (settings.data_path / "analyses" / analysis_id).resolve()
    base = (settings.data_path / "analyses").resolve()
    if not str(root).startswith(str(base)):
        raise HTTPException(status_code=400, detail="Invalid storage path.")
    root.mkdir(parents=True, exist_ok=True)
    return root


async def save_upload_file(upload: UploadFile, dest_dir: Path, modality: str) -> tuple[Path, int]:
    """Validate and stream an uploaded image to disk."""
    raw_name = upload.filename or f"{modality.lower()}.png"
    safe_name = sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}' for {modality}. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{modality.lower()}_{safe_name}"
    total = 0

    with target.open("wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_FILE_SIZE_BYTES:
                out.close()
                target.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
                )
            out.write(chunk)

    if total == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Uploaded {modality} file is empty.")

    return target, total


def resolve_safe_artifact_path(analysis_id: str, subdir: str, filename: str) -> Path:
    """Resolve an analysis artifact safely preventing directory traversal."""
    allowed_subdirs = {"raw", "processed", "patches", "xai", "patches_he", "patches_ihc"}
    if subdir not in allowed_subdirs:
        raise HTTPException(status_code=400, detail="Invalid artifact directory.")
    analysis_dir = get_analysis_dir(analysis_id)
    if subdir == "patches_he":
        base = (analysis_dir / "patches" / "he").resolve()
    elif subdir == "patches_ihc":
        base = (analysis_dir / "patches" / "ihc").resolve()
    else:
        base = (analysis_dir / subdir).resolve()

    safe_file = Path(filename).name
    target = (base / safe_file).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Requested artifact not found.")
    return target
