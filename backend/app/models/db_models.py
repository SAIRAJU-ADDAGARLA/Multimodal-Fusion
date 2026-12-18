"""SQLAlchemy ORM models for analyses, images, preprocessing, predictions, and metrics."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.connection import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Optional local user table for future authentication support."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True, unique=True)
    role: Mapped[str] = mapped_column(String(32), default="researcher")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Analysis(Base):
    """Core analysis workflow record linking uploaded slides, preprocessing, and results."""

    __tablename__ = "analyses"

    analysis_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sample_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    patient_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    cancer_type: Mapped[str] = mapped_column(String(128), default="Breast Cancer (Configurable)")
    modality_mode: Mapped[str] = mapped_column(String(32), default="unpaired_pending")
    status: Mapped[str] = mapped_column(String(32), default="uploaded", index=True)
    current_step: Mapped[str | None] = mapped_column(String(128), nullable=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), default="none-untrained")
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    images: Mapped[list["ImageRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )
    preprocessing: Mapped["PreprocessingRecord | None"] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", uselist=False
    )
    predictions: Mapped[list["PredictionRecord"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )


class ImageRecord(Base):
    """Uploaded H&E or IHC image metadata."""

    __tablename__ = "images"

    image_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.analysis_id"), index=True)
    modality: Mapped[str] = mapped_column(String(16), index=True)  # "HE" or "IHC"
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_format: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sha256_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    analysis: Mapped["Analysis"] = relationship(back_populates="images")


class PreprocessingRecord(Base):
    """Patch extraction, quality control, stain normalization, and registration summary."""

    __tablename__ = "preprocessing_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.analysis_id"), unique=True, index=True)
    patch_size: Mapped[int] = mapped_column(Integer, default=256)
    stride: Mapped[int] = mapped_column(Integer, default=256)
    stain_normalization: Mapped[str] = mapped_column(String(32), default="reinhard")
    tissue_threshold: Mapped[float] = mapped_column(Float, default=0.15)
    he_patch_count: Mapped[int] = mapped_column(Integer, default=0)
    ihc_patch_count: Mapped[int] = mapped_column(Integer, default=0)
    paired_patch_count: Mapped[int] = mapped_column(Integer, default=0)
    he_quality_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    ihc_quality_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    alignment_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    patches_metadata_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    preview_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    analysis: Mapped["Analysis"] = relationship(back_populates="preprocessing")


class PredictionRecord(Base):
    """Prediction outputs, availability flags, confidence scores, and XAI artifact refs."""

    __tablename__ = "predictions"

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.analysis_id"), index=True)
    model_name: Mapped[str] = mapped_column(String(128))
    model_version: Mapped[str] = mapped_column(String(64))
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    cancer_grade: Mapped[str | None] = mapped_column(String(64), nullable=True)
    grade_probabilities_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    he_only_grade: Mapped[str | None] = mapped_column(String(64), nullable=True)
    he_only_probabilities_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    her2_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    her2_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    ki67_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ki67_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    pdl1_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    pdl1_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    fusion_cosine_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    fusion_r2: Mapped[float | None] = mapped_column(Float, nullable=True)
    overall_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    availability_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    explainability_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    analysis: Mapped["Analysis"] = relationship(back_populates="predictions")


class ModelMetricRecord(Base):
    """Held-out evaluation metrics persisted strictly from real evaluation runs."""

    __tablename__ = "model_metrics"

    model_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(128))
    model_version: Mapped[str] = mapped_column(String(64))
    task: Mapped[str] = mapped_column(String(64), default="cancer_grading")
    dataset_name: Mapped[str] = mapped_column(String(128))
    split: Mapped[str] = mapped_column(String(32), default="test")
    evaluation_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    is_verified_real: Mapped[bool] = mapped_column(Boolean, default=False)
    balanced_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    precision_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    cohens_kappa: Mapped[float | None] = mapped_column(Float, nullable=True)
    fusion_r2: Mapped[float | None] = mapped_column(Float, nullable=True)
    cosine_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    confusion_matrix_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    roc_curves_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    training_history_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
