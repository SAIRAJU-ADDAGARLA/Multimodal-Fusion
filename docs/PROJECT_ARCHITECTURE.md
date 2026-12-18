# Project Architecture — Multimodal Histopathology AI

## 1. High-Level System Design

```text
React 18 + TypeScript + Vite Frontend (12 Pages)
        │  REST API (JSON / Multipart / PDF)
        ▼
FastAPI + Uvicorn Backend
  ├── API Layer (/api/health, /upload, /preprocess, /analyze, /results, /history, /metrics, /models, /report, /files)
  ├── Storage Layer (data/analyses/<id>/{raw,processed,patches,xai}, reports/)
  ├── Database Layer (SQLAlchemy + SQLite: analyses, images, preprocessing_records, predictions, model_metrics, users)
  └── ML Pipeline (backend/ml/)
        ├── preprocessing/      (image_io, quality, stain_norm, registration, patch_extractor, pipeline)
        ├── datasets/           (manifest verification, SHA-256 dedup, patient-level splitting, PyTorch Dataset)
        ├── feature_extraction/ (ResNet50 & ViT-B/16 patch encoders)
        ├── fusion/             (Bidirectional Cross-Attention Transformer + gated residual fusion)
        ├── classifiers/        (H&E-only baseline & Multimodal multi-task heads)
        ├── training/           (class-weighted multi-task loss, early stopping, cosine LR, checkpointing)
        ├── evaluation/         (Balanced Acc, P/R/F1, ROC-AUC, Cohen's Kappa, CM, R², cosine similarity)
        └── explainability/     (Grad-CAM++, Cross-Attention maps, SHAP / Gradient×Input attributions)
```

## 2. Deep Learning Dataflow

```text
H&E Image ─► Stain Norm ─► Patch Extraction (256×256) ─► ResNet50 Encoder ─► H&E Embeddings (B, N, D)
                                                                                    │
                                                                                    ▼
                                                                     Bidirectional Cross-Attention
                                                                     (H&E→IHC and IHC→H&E + Gate)
                                                                                    │
                                                                                    ▼
                                                                        Fused Embedding (B, D)
                                                                         ├── Cancer Grade Head
                                                                         ├── HER2 Head
                                                                         ├── Ki-67 Head
                                                                         └── PD-L1 Head
IHC Image ─► Align Check ─► Patch Extraction (256×256) ─► ResNet50 Encoder ─► IHC Embeddings (B, M, D)
```

## 3. Scientific Integrity Guarantees
- **No silent missing-modality fallback:** `MultimodalHistopathologyModel.forward` raises `ValueError` if IHC is missing.
- **No fabricated predictions:** When `models/` has no trained checkpoint, the API returns `"Model not trained — prediction unavailable"`.
- **No data leakage:** `split_manifest_by_patient` asserts disjoint `patient_id` sets across train, validation, and test splits.
- **Safe file serving:** Path-traversal protection enforced in `storage_service.py`.
