# Testing Report

## Summary
All automated backend, ML pipeline, explainability, PDF report, frontend TypeScript/build, and live endpoint probes passed.

## 1. Backend & ML Test Suite (`pytest -v`)
Command: `backend\.venv\Scripts\python.exe -m pytest -v`  
Result: **9 passed, 15 warnings (76.40s)**

| Test | Scope | Result |
| :--- | :--- | :---: |
| `tests/test_health.py::test_root_endpoint` | Root API metadata | PASS |
| `tests/test_health.py::test_health_endpoint` | SQLite, storage dirs, runtime, disclaimer | PASS |
| `tests/test_full_pipeline.py::test_quality_stain_registration_and_patching` | QC, Reinhard & Macenko normalization, ORB+RANSAC alignment, patching | PASS |
| `tests/test_full_pipeline.py::test_patient_level_split_prevents_leakage` | Disjoint `patient_id` train/val/test split | PASS |
| `tests/test_full_pipeline.py::test_pytorch_models_fusion_and_xai` | H&E baseline, Multimodal Cross-Attention, missing-IHC error, Grad-CAM++, Gradient×Input | PASS |
| `tests/test_full_pipeline.py::test_evaluation_metrics_math` | Balanced Acc, F1, ROC-AUC, Cohen's Kappa, CM, R², cosine similarity, relative improvement | PASS |
| `tests/test_full_pipeline.py::test_end_to_end_api_workflow` | Upload → Preprocess → Analyze → Results → History → `%PDF` Report → Delete | PASS |
| `tests/test_full_pipeline.py::test_checkpoint_roundtrip_and_1epoch_training` | 1-epoch `train_model` loop, checkpoint save/reload with custom `TaskConfig` & `embed_dim` | PASS |
| `tests/test_full_pipeline.py::test_api_validation_and_error_handling` | Invalid extension (`400`), unknown ID (`404`), path-traversal rejection | PASS |

## 2. Frontend Checks
- `npm run typecheck` (`tsc --noEmit`): **PASS (0 errors)**
- `npm run build` (`vite build`): **PASS (2010 modules, code-split `index` ~94.55 kB + `icons` ~23.09 kB + `charts` ~543.81 kB)**
- CLI script syntax check (`py_compile` across `scripts/*.py`): **PASS**

## 3. Live Server Endpoint Probes
- `GET /api/health` → `status=ok`, `db=True`, `torch=True`, `device=cpu`
- `GET /api/models` → `datasets=6`, `has_trained_ckpt=False`
- `GET /api/metrics` → `has_verified=False`, `count=0`
- `GET /api/history` → `total_analyses=0`
- `GET http://127.0.0.1:5173/` → `HTTP 200`

## 4. Bugs Found & Fixed During Testing
1. **Montage resizing bug:** `Image.Resampling.AREA` (OpenCV constant name) failed inside Pillow during `POST /api/preprocess` (422); fixed to `Image.Resampling.BILINEAR` in `backend/ml/preprocessing/patch_extractor.py`.
2. **Relative SQLite path bug:** `sqlite:///./data/histopathology.db` resolved relative to `backend/` instead of project root; fixed via `Settings.resolved_database_url` in `backend/app/config.py` and `backend/app/database/connection.py`.

## 5. Known Limitations / Untested Items
- No model checkpoints have been trained on real public datasets yet (local hardware is CPU-only; GPU training notebooks are ready for Google Colab).
- `openslide-python` / `tiatoolbox` / `shap` are optional extras not installed by default on Windows CPU (graceful fallback behavior is implemented and documented).
- Full browser interactive UI automation was not executed in headless Chrome; verify interactive clicks locally using `run_project.bat`.
