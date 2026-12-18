"""Pydantic schemas for upload, preprocessing, analysis, results, history, metrics, and models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ImageInfo(BaseModel):
    image_id: str
    modality: str
    original_filename: str
    file_size_bytes: int
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    image_format: str | None = None
    sha256_hash: str | None = None
    url: str | None = None


class UploadResponse(BaseModel):
    analysis_id: str
    sample_id: str | None = None
    patient_id: str | None = None
    cancer_type: str
    modality_mode: str
    status: str
    images: list[ImageInfo]
    warnings: list[str] = Field(default_factory=list)


class PreprocessRequest(BaseModel):
    analysis_id: str
    patch_size: int = Field(default=256, ge=64, le=1024)
    stride: int = Field(default=256, ge=64, le=1024)
    stain_normalization: str = Field(default="reinhard")
    tissue_threshold: float = Field(default=0.15, ge=0.0, le=0.9)
    max_patches: int = Field(default=36, ge=1, le=200)
    align_ihc: bool = False


class PreprocessResponse(BaseModel):
    analysis_id: str
    status: str
    patch_size: int
    stride: int
    stain_normalization: str
    he_patch_count: int
    ihc_patch_count: int
    paired_patch_count: int
    he_quality: dict[str, Any] | None = None
    ihc_quality: dict[str, Any] | None = None
    alignment: dict[str, Any] | None = None
    he_normalization_info: dict[str, Any] | None = None
    ihc_normalization_info: dict[str, Any] | None = None
    previews: dict[str, str] = Field(default_factory=dict)
    he_patches: list[dict[str, Any]] = Field(default_factory=list)
    ihc_patches: list[dict[str, Any]] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    analysis_id: str
    run_sync: bool = False
    allow_demo_simulation: bool = False
    generate_explainability: bool = True
    backbone: str = "resnet50"


class PredictionInfo(BaseModel):
    prediction_id: str
    model_name: str
    model_version: str
    is_simulated: bool
    cancer_grade: str | None = None
    grade_probabilities: dict[str, float] | None = None
    he_only_grade: str | None = None
    he_only_probabilities: dict[str, float] | None = None
    her2_status: str | None = None
    her2_confidence: float | None = None
    ki67_status: str | None = None
    ki67_confidence: float | None = None
    pdl1_status: str | None = None
    pdl1_confidence: float | None = None
    fusion_cosine_similarity: float | None = None
    fusion_r2: float | None = None
    overall_confidence: float | None = None
    availability: dict[str, Any] = Field(default_factory=dict)
    explainability: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None
    created_at: datetime


class AnalysisResultResponse(BaseModel):
    analysis_id: str
    sample_id: str | None = None
    patient_id: str | None = None
    cancer_type: str
    modality_mode: str
    status: str
    current_step: str | None = None
    progress: int
    error_message: str | None = None
    model_version: str
    is_demo: bool
    created_at: datetime
    updated_at: datetime
    images: list[ImageInfo] = Field(default_factory=list)
    preprocessing: dict[str, Any] | None = None
    prediction: PredictionInfo | None = None
    disclaimer: str


class HistoryItem(BaseModel):
    analysis_id: str
    sample_id: str | None = None
    patient_id: str | None = None
    cancer_type: str
    modality_mode: str
    status: str
    model_version: str
    is_demo: bool
    cancer_grade: str | None = None
    her2_status: str | None = None
    ki67_status: str | None = None
    pdl1_status: str | None = None
    he_count: int
    ihc_count: int
    created_at: datetime


class DashboardStats(BaseModel):
    total_analyses: int
    completed_analyses: int
    he_images_processed: int
    ihc_images_processed: int
    grade_distribution: dict[str, int]
    biomarker_distribution: dict[str, dict[str, int]]
    trained_models_count: int


class HistoryResponse(BaseModel):
    stats: DashboardStats
    items: list[HistoryItem]


class ModelMetricItem(BaseModel):
    model_id: str
    model_name: str
    model_version: str
    task: str
    dataset_name: str
    split: str
    evaluation_date: datetime
    is_verified_real: bool
    balanced_accuracy: float | None = None
    precision_score: float | None = None
    recall_score: float | None = None
    f1_score: float | None = None
    roc_auc: float | None = None
    cohens_kappa: float | None = None
    fusion_r2: float | None = None
    cosine_similarity: float | None = None
    confusion_matrix: list[list[int]] | None = None
    roc_curves: list[dict[str, Any]] | None = None
    training_history: list[dict[str, Any]] | None = None
    notes: str | None = None


class MetricsResponse(BaseModel):
    has_verified_metrics: bool
    metrics: list[ModelMetricItem]
    comparison: dict[str, Any] | None = None
    note: str


class ModelsResponse(BaseModel):
    models_dir: str
    has_trained_checkpoint: bool
    checkpoints: list[dict[str, Any]]
    runtime: dict[str, Any]
    capabilities: dict[str, Any]
    datasets: list[dict[str, Any]]
