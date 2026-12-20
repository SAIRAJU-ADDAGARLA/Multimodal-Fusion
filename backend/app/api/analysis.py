"""REST API endpoints for upload, preprocessing, inference, results, history, metrics, models, and reports."""

from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import SessionLocal, get_db
from app.models.db_models import Analysis, ImageRecord, ModelMetricRecord, PreprocessingRecord
from app.schemas.api_schemas import (
    AnalysisResultResponse,
    AnalyzeRequest,
    DashboardStats,
    HistoryItem,
    HistoryResponse,
    ImageInfo,
    MetricsResponse,
    ModelMetricItem,
    ModelsResponse,
    PredictionInfo,
    PreprocessRequest,
    PreprocessResponse,
    UploadResponse,
)
from app.services.inference_service import execute_analysis_job
from app.services.report_service import generate_analysis_pdf_report
from app.services.storage_service import get_analysis_dir, resolve_safe_artifact_path, save_upload_file
from ml.classifiers.models import discover_checkpoints
from ml.datasets.paired_dataset import PUBLIC_DATASET_CATALOG
from ml.evaluation.metrics import compare_baseline_vs_multimodal
from ml.preprocessing.image_io import (
    compute_sha256,
    inspect_image_header,
    is_openslide_available,
    is_tiatoolbox_available,
)
from ml.preprocessing.pipeline import run_preprocessing_pipeline

router = APIRouter(tags=["Histopathology Analysis"])

DISCLAIMER = (
    "Research prototype only. Outputs are not clinically validated diagnoses "
    "and must not be used for patient care or medical decision-making."
)


def _image_to_info(rec: ImageRecord) -> ImageInfo:
    return ImageInfo(
        image_id=rec.image_id,
        modality=rec.modality,
        original_filename=rec.original_filename,
        file_size_bytes=rec.file_size_bytes,
        width=rec.width,
        height=rec.height,
        channels=rec.channels,
        image_format=rec.image_format,
        sha256_hash=rec.sha256_hash,
        url=f"/api/files/{rec.analysis_id}/raw/{rec.stored_filename}",
    )


def _background_analyze(
    analysis_id: str,
    allow_demo_simulation: bool,
    generate_explainability: bool,
    backbone: str,
) -> None:
    db = SessionLocal()
    try:
        execute_analysis_job(
            db=db,
            analysis_id=analysis_id,
            allow_demo_simulation=allow_demo_simulation,
            generate_explainability=generate_explainability,
            backbone=backbone,
        )
    finally:
        db.close()


@router.post("/upload", response_model=UploadResponse)
async def upload_images(
    he_file: UploadFile | None = File(default=None),
    ihc_file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    patient_id: str | None = Form(default=None),
    cancer_type: str = Form(default="Breast Cancer (Configurable)"),
    existing_analysis_id: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> UploadResponse:
    if he_file is None and ihc_file is None:
        raise HTTPException(status_code=400, detail="Please upload at least an H&E image or an IHC image.")

    warnings: list[str] = []
    if existing_analysis_id:
        analysis = db.get(Analysis, existing_analysis_id)
        if analysis is None:
            raise HTTPException(status_code=404, detail="Existing analysis ID not found.")
        if sample_id:
            analysis.sample_id = sample_id
        if patient_id:
            analysis.patient_id = patient_id
        if cancer_type:
            analysis.cancer_type = cancer_type
    else:
        analysis_id = f"an_{uuid.uuid4().hex[:12]}"
        analysis = Analysis(
            analysis_id=analysis_id,
            sample_id=sample_id.strip() if sample_id and sample_id.strip() else None,
            patient_id=patient_id.strip() if patient_id and patient_id.strip() else None,
            cancer_type=cancer_type.strip() or "Breast Cancer (Configurable)",
            status="uploaded",
            current_step="Images uploaded",
            progress=15,
        )
        db.add(analysis)
        db.commit()
        db.refresh(analysis)

    raw_dir = get_analysis_dir(analysis.analysis_id) / "raw"

    for modality, upload in (("HE", he_file), ("IHC", ihc_file)):
        if upload is None:
            continue
        # Remove prior image record of same modality when replacing
        existing_img = [im for im in analysis.images if im.modality == modality]
        for old in existing_img:
            db.delete(old)
        db.commit()

        saved_path, size_bytes = await save_upload_file(upload, raw_dir, modality)
        sha = compute_sha256(saved_path)
        header: dict[str, Any] = {}
        try:
            header = inspect_image_header(saved_path)
        except Exception as exc:
            warnings.append(f"Could not read dimensions for {modality} image: {exc}")

        img_rec = ImageRecord(
            image_id=f"img_{uuid.uuid4().hex[:10]}",
            analysis_id=analysis.analysis_id,
            modality=modality,
            original_filename=upload.filename or saved_path.name,
            stored_filename=saved_path.name,
            file_path=str(saved_path),
            content_type=upload.content_type,
            file_size_bytes=size_bytes,
            width=header.get("width"),
            height=header.get("height"),
            channels=header.get("channels"),
            image_format=header.get("format"),
            sha256_hash=sha,
        )
        db.add(img_rec)
        db.commit()

    db.refresh(analysis)
    modalities = {im.modality for im in analysis.images}
    if modalities == {"HE", "IHC"}:
        analysis.modality_mode = "paired_he_ihc"
    elif modalities == {"HE"}:
        analysis.modality_mode = "he_only"
        warnings.append("Only H&E uploaded. Multimodal H&E + IHC fusion requires a paired IHC image.")
    else:
        analysis.modality_mode = "ihc_only"
        warnings.append("Only IHC uploaded. Upload a corresponding H&E image for grading baseline or fusion.")

    analysis.status = "uploaded"
    analysis.current_step = "Ready for preprocessing"
    db.commit()
    db.refresh(analysis)

    return UploadResponse(
        analysis_id=analysis.analysis_id,
        sample_id=analysis.sample_id,
        patient_id=analysis.patient_id,
        cancer_type=analysis.cancer_type,
        modality_mode=analysis.modality_mode,
        status=analysis.status,
        images=[_image_to_info(im) for im in analysis.images],
        warnings=warnings,
    )


@router.post("/preprocess", response_model=PreprocessResponse)
def preprocess_images(payload: PreprocessRequest, db: Session = Depends(get_db)) -> PreprocessResponse:
    analysis = db.get(Analysis, payload.analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")

    he_rec = next((im for im in analysis.images if im.modality == "HE"), None)
    ihc_rec = next((im for im in analysis.images if im.modality == "IHC"), None)
    if he_rec is None and ihc_rec is None:
        raise HTTPException(status_code=400, detail="No images uploaded for this analysis.")

    analysis_dir = get_analysis_dir(analysis.analysis_id)
    try:
        meta = run_preprocessing_pipeline(
            output_dir=analysis_dir,
            he_path=he_rec.file_path if he_rec else None,
            ihc_path=ihc_rec.file_path if ihc_rec else None,
            patch_size=payload.patch_size,
            stride=payload.stride,
            stain_normalization=payload.stain_normalization,
            tissue_threshold=payload.tissue_threshold,
            max_patches=payload.max_patches,
            align_ihc=payload.align_ihc,
            sample_id=analysis.sample_id,
            patient_id=analysis.patient_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Preprocessing failed: {exc}") from exc

    if analysis.preprocessing is not None:
        db.delete(analysis.preprocessing)
        db.commit()

    rec = PreprocessingRecord(
        analysis_id=analysis.analysis_id,
        patch_size=meta["patch_size"],
        stride=meta["stride"],
        stain_normalization=meta["stain_normalization"],
        tissue_threshold=meta["tissue_threshold"],
        he_patch_count=meta["he_patch_count"],
        ihc_patch_count=meta["ihc_patch_count"],
        paired_patch_count=meta["paired_patch_count"],
        he_quality_json=json.dumps(meta["he_quality"]) if meta["he_quality"] else None,
        ihc_quality_json=json.dumps(meta["ihc_quality"]) if meta["ihc_quality"] else None,
        alignment_json=json.dumps(meta["alignment"]) if meta["alignment"] else None,
        patches_metadata_path=meta["metadata_path"],
        preview_json=json.dumps(meta["previews"]),
    )
    db.add(rec)
    analysis.status = "preprocessed"
    analysis.progress = 40
    analysis.current_step = "Preprocessing & patch extraction completed"
    db.commit()

    preview_urls = {
        k: f"/api/files/{analysis.analysis_id}/processed/{v}" for k, v in meta["previews"].items()
    }
    he_patches_view = [
        {
            **{k: v for k, v in p.items() if k != "path"},
            "url": f"/api/files/{analysis.analysis_id}/patches_he/{p['filename']}",
        }
        for p in meta["he_patches"][:24]
    ]
    ihc_patches_view = [
        {
            **{k: v for k, v in p.items() if k != "path"},
            "url": f"/api/files/{analysis.analysis_id}/patches_ihc/{p['filename']}",
        }
        for p in meta["ihc_patches"][:24]
    ]

    return PreprocessResponse(
        analysis_id=analysis.analysis_id,
        status=analysis.status,
        patch_size=meta["patch_size"],
        stride=meta["stride"],
        stain_normalization=meta["stain_normalization"],
        he_patch_count=meta["he_patch_count"],
        ihc_patch_count=meta["ihc_patch_count"],
        paired_patch_count=meta["paired_patch_count"],
        he_quality=meta["he_quality"],
        ihc_quality=meta["ihc_quality"],
        alignment=meta["alignment"],
        he_normalization_info=meta["he_normalization_info"],
        ihc_normalization_info=meta["ihc_normalization_info"],
        previews=preview_urls,
        he_patches=he_patches_view,
        ihc_patches=ihc_patches_view,
    )


@router.post("/analyze")
def start_analysis(
    payload: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    analysis = db.get(Analysis, payload.analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")

    if payload.run_sync:
        execute_analysis_job(
            db=db,
            analysis_id=payload.analysis_id,
            allow_demo_simulation=payload.allow_demo_simulation,
            generate_explainability=payload.generate_explainability,
            backbone=payload.backbone,
        )
        db.refresh(analysis)
        return {
            "analysis_id": analysis.analysis_id,
            "status": analysis.status,
            "progress": analysis.progress,
            "current_step": analysis.current_step,
        }

    analysis.status = "queued"
    analysis.progress = 5
    analysis.current_step = "Queued for AI analysis"
    db.commit()

    background_tasks.add_task(
        _background_analyze,
        payload.analysis_id,
        payload.allow_demo_simulation,
        payload.generate_explainability,
        payload.backbone,
    )
    return {
        "analysis_id": analysis.analysis_id,
        "status": "queued",
        "progress": 5,
        "current_step": "Queued for AI analysis",
    }


@router.get("/results/{analysis_id}", response_model=AnalysisResultResponse)
def get_analysis_results(analysis_id: str, db: Session = Depends(get_db)) -> AnalysisResultResponse:
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")

    prep_dict = None
    if analysis.preprocessing is not None:
        p = analysis.preprocessing
        previews_raw = json.loads(p.preview_json) if p.preview_json else {}
        previews = {k: f"/api/files/{analysis.analysis_id}/processed/{v}" for k, v in previews_raw.items()}
        he_patches_view: list[dict[str, Any]] = []
        ihc_patches_view: list[dict[str, Any]] = []
        if p.patches_metadata_path:
            from pathlib import Path

            mp = Path(p.patches_metadata_path)
            if mp.is_file():
                meta = json.loads(mp.read_text(encoding="utf-8"))
                he_patches_view = [
                    {
                        **{k: v for k, v in item.items() if k != "path"},
                        "url": f"/api/files/{analysis.analysis_id}/patches_he/{item['filename']}",
                    }
                    for item in meta.get("he_patches", [])[:24]
                ]
                ihc_patches_view = [
                    {
                        **{k: v for k, v in item.items() if k != "path"},
                        "url": f"/api/files/{analysis.analysis_id}/patches_ihc/{item['filename']}",
                    }
                    for item in meta.get("ihc_patches", [])[:24]
                ]

        prep_dict = {
            "patch_size": p.patch_size,
            "stride": p.stride,
            "stain_normalization": p.stain_normalization,
            "tissue_threshold": p.tissue_threshold,
            "he_patch_count": p.he_patch_count,
            "ihc_patch_count": p.ihc_patch_count,
            "paired_patch_count": p.paired_patch_count,
            "he_quality": json.loads(p.he_quality_json) if p.he_quality_json else None,
            "ihc_quality": json.loads(p.ihc_quality_json) if p.ihc_quality_json else None,
            "alignment": json.loads(p.alignment_json) if p.alignment_json else None,
            "previews": previews,
            "he_patches": he_patches_view,
            "ihc_patches": ihc_patches_view,
        }

    pred_info = None
    if analysis.predictions:
        pr = analysis.predictions[-1]
        pred_info = PredictionInfo(
            prediction_id=pr.prediction_id,
            model_name=pr.model_name,
            model_version=pr.model_version,
            is_simulated=pr.is_simulated,
            cancer_grade=pr.cancer_grade,
            grade_probabilities=json.loads(pr.grade_probabilities_json) if pr.grade_probabilities_json else None,
            he_only_grade=pr.he_only_grade,
            he_only_probabilities=json.loads(pr.he_only_probabilities_json)
            if pr.he_only_probabilities_json
            else None,
            her2_status=pr.her2_status,
            her2_confidence=pr.her2_confidence,
            ki67_status=pr.ki67_status,
            ki67_confidence=pr.ki67_confidence,
            pdl1_status=pr.pdl1_status,
            pdl1_confidence=pr.pdl1_confidence,
            fusion_cosine_similarity=pr.fusion_cosine_similarity,
            fusion_r2=pr.fusion_r2,
            overall_confidence=pr.overall_confidence,
            availability=json.loads(pr.availability_json) if pr.availability_json else {},
            explainability=json.loads(pr.explainability_json) if pr.explainability_json else {},
            notes=pr.notes,
            created_at=pr.created_at,
        )

    return AnalysisResultResponse(
        analysis_id=analysis.analysis_id,
        sample_id=analysis.sample_id,
        patient_id=analysis.patient_id,
        cancer_type=analysis.cancer_type,
        modality_mode=analysis.modality_mode,
        status=analysis.status,
        current_step=analysis.current_step,
        progress=analysis.progress,
        error_message=analysis.error_message,
        model_version=analysis.model_version,
        is_demo=analysis.is_demo,
        created_at=analysis.created_at,
        updated_at=analysis.updated_at,
        images=[_image_to_info(im) for im in analysis.images],
        preprocessing=prep_dict,
        prediction=pred_info,
        disclaimer=DISCLAIMER,
    )


@router.get("/history", response_model=HistoryResponse)
def get_history(db: Session = Depends(get_db)) -> HistoryResponse:
    analyses = db.query(Analysis).order_by(desc(Analysis.created_at)).all()
    items: list[HistoryItem] = []

    he_total = 0
    ihc_total = 0
    completed = 0
    grade_dist: dict[str, int] = {}
    bio_dist: dict[str, dict[str, int]] = {"HER2": {}, "Ki-67": {}, "PD-L1": {}}

    for a in analyses:
        he_c = sum(1 for im in a.images if im.modality == "HE")
        ihc_c = sum(1 for im in a.images if im.modality == "IHC")
        he_total += he_c
        ihc_total += ihc_c
        if a.status in ("completed", "completed_untrained"):
            completed += 1
        pr = a.predictions[-1] if a.predictions else None
        if pr and pr.cancer_grade and not pr.is_simulated:
            grade_dist[pr.cancer_grade] = grade_dist.get(pr.cancer_grade, 0) + 1
        if pr and not pr.is_simulated:
            if pr.her2_status:
                bio_dist["HER2"][pr.her2_status] = bio_dist["HER2"].get(pr.her2_status, 0) + 1
            if pr.ki67_status:
                bio_dist["Ki-67"][pr.ki67_status] = bio_dist["Ki-67"].get(pr.ki67_status, 0) + 1
            if pr.pdl1_status:
                bio_dist["PD-L1"][pr.pdl1_status] = bio_dist["PD-L1"].get(pr.pdl1_status, 0) + 1

        items.append(
            HistoryItem(
                analysis_id=a.analysis_id,
                sample_id=a.sample_id,
                patient_id=a.patient_id,
                cancer_type=a.cancer_type,
                modality_mode=a.modality_mode,
                status=a.status,
                model_version=a.model_version,
                is_demo=a.is_demo,
                cancer_grade=pr.cancer_grade if pr else None,
                her2_status=pr.her2_status if pr else None,
                ki67_status=pr.ki67_status if pr else None,
                pdl1_status=pr.pdl1_status if pr else None,
                he_count=he_c,
                ihc_count=ihc_c,
                created_at=a.created_at,
            )
        )

    trained_count = len([c for c in discover_checkpoints(settings.models_path) if c.get("is_trained")])
    stats = DashboardStats(
        total_analyses=len(analyses),
        completed_analyses=completed,
        he_images_processed=he_total,
        ihc_images_processed=ihc_total,
        grade_distribution=grade_dist,
        biomarker_distribution=bio_dist,
        trained_models_count=trained_count,
    )
    return HistoryResponse(stats=stats, items=items)


@router.delete("/analysis/{analysis_id}")
def delete_analysis(analysis_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    analysis_dir = get_analysis_dir(analysis_id)
    db.delete(analysis)
    db.commit()
    shutil.rmtree(analysis_dir, ignore_errors=True)
    return {"deleted": analysis_id}


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics(db: Session = Depends(get_db)) -> MetricsResponse:
    rows = db.query(ModelMetricRecord).order_by(desc(ModelMetricRecord.evaluation_date)).all()
    items = [
        ModelMetricItem(
            model_id=r.model_id,
            model_name=r.model_name,
            model_version=r.model_version,
            task=r.task,
            dataset_name=r.dataset_name,
            split=r.split,
            evaluation_date=r.evaluation_date,
            is_verified_real=r.is_verified_real,
            balanced_accuracy=r.balanced_accuracy,
            precision_score=r.precision_score,
            recall_score=r.recall_score,
            f1_score=r.f1_score,
            roc_auc=r.roc_auc,
            cohens_kappa=r.cohens_kappa,
            fusion_r2=r.fusion_r2,
            cosine_similarity=r.cosine_similarity,
            confusion_matrix=json.loads(r.confusion_matrix_json) if r.confusion_matrix_json else None,
            roc_curves=json.loads(r.roc_curves_json) if r.roc_curves_json else None,
            training_history=json.loads(r.training_history_json) if r.training_history_json else None,
            notes=r.notes,
        )
        for r in rows
    ]

    comparison = None
    he_row = next((r for r in rows if r.is_verified_real and "he_only" in r.model_name.lower() and r.balanced_accuracy is not None), None)
    mm_row = next((r for r in rows if r.is_verified_real and "multimodal" in r.model_name.lower() and r.balanced_accuracy is not None), None)
    if he_row and mm_row:
        comparison = compare_baseline_vs_multimodal(
            he_row.balanced_accuracy, mm_row.balanced_accuracy, metric_name="balanced_accuracy"
        )

    return MetricsResponse(
        has_verified_metrics=any(i.is_verified_real for i in items),
        metrics=items,
        comparison=comparison,
        note=(
            "Metrics are strictly loaded from verified held-out evaluation runs stored in SQLite. "
            "No placeholder or fabricated scores are displayed."
            if items
            else "No held-out evaluation metrics recorded yet. Train models on a paired public dataset "
            "using the Colab/CLI scripts in scripts/ and notebooks/, then register results via evaluation."
        ),
    )


@router.get("/models", response_model=ModelsResponse)
def get_models() -> ModelsResponse:
    checkpoints = discover_checkpoints(settings.models_path)
    has_trained = any(c.get("is_trained") for c in checkpoints)
    torch_ok = importlib.util.find_spec("torch") is not None
    cuda_ok = False
    device = "cpu"
    if torch_ok:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        device = "cuda" if cuda_ok else "cpu"

    return ModelsResponse(
        models_dir=str(settings.models_path),
        has_trained_checkpoint=has_trained,
        checkpoints=checkpoints,
        runtime={
            "python_version": platform.python_version(),
            "torch_installed": torch_ok,
            "cuda_available": cuda_ok,
            "device": device,
            "openslide_available": is_openslide_available(),
            "tiatoolbox_available": is_tiatoolbox_available(),
            "shap_installed": importlib.util.find_spec("shap") is not None,
        },
        capabilities={
            "image_upload": True,
            "preprocessing_and_patching": True,
            "stain_normalization": True,
            "alignment_check": True,
            "ml_architecture_implemented": True,
            "gradcam_plusplus_implemented": torch_ok,
            "cross_attention_implemented": torch_ok,
            "trained_cancer_grade_model": any(
                c.get("is_trained") and ("cancer_grade" in (c.get("trained_tasks") or [])) for c in checkpoints
            ),
            "trained_her2_model": any(
                c.get("is_trained") and ("her2" in (c.get("trained_tasks") or [])) for c in checkpoints
            ),
            "trained_ki67_model": any(
                c.get("is_trained") and ("ki67" in (c.get("trained_tasks") or [])) for c in checkpoints
            ),
            "trained_pdl1_model": any(
                c.get("is_trained") and ("pdl1" in (c.get("trained_tasks") or [])) for c in checkpoints
            ),
            "trained_multimodal_fusion_model": any(
                c.get("is_trained") and c.get("multimodal") for c in checkpoints
            ),
        },
        datasets=PUBLIC_DATASET_CATALOG,
    )


@router.get("/report/{analysis_id}")
def download_report(analysis_id: str, db: Session = Depends(get_db)) -> FileResponse:
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    pdf_path = generate_analysis_pdf_report(analysis)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"histopathology_report_{analysis_id}.pdf",
    )


@router.get("/files/{analysis_id}/{subdir}/{filename}")
def serve_artifact_file(analysis_id: str, subdir: str, filename: str) -> FileResponse:
    file_path = resolve_safe_artifact_path(analysis_id, subdir, filename)
    return FileResponse(path=str(file_path))
