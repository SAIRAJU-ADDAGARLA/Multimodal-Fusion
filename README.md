# Multimodal Fusion of H&E and IHC Histopathology Images

End-to-end academic final-year Computer Science Engineering research platform for **Enhanced Cancer Grading and Biomarker Prediction (HER2, Ki-67, PD-L1)** using patch-level feature extraction and a bidirectional **Cross-Attention Transformer**.

> **Research Disclaimer:** This application is strictly for academic research and educational purposes. Predictions are **not** clinically validated diagnoses and must **not** be used for patient care or medical decision-making.

---

## Implemented Features
- **Histopathology Preprocessing Pipeline:** PNG/JPG/TIFF/WSI support (optional OpenSlide), tissue-coverage & blur QC, Reinhard/Macenko H&E stain normalization, ORB+RANSAC H&E/IHC alignment check, configurable patch extraction (default `256×256`), montage previews.
- **Modular PyTorch Deep Learning:** ResNet50 / ViT-B/16 encoders, bidirectional Cross-Attention Transformer fusion, H&E-only baseline, multi-task Cancer Grade + HER2 + Ki-67 + PD-L1 heads, patient-level leakage-free splitting, class-weighted loss, early stopping, cosine LR scheduling, checkpointing.
- **Explainable AI:** Native PyTorch Grad-CAM++, Cross-Attention heatmaps, patch importance charts, and SHAP / Gradient×Input feature attributions.
- **Full-Stack Web Application (12 Pages):** Landing, Dashboard, Image Upload, Preprocessing, AI Analysis, Cancer Grading, Biomarkers, Explainable AI, Model Evaluation, Analysis History, PDF Report Export, and Models & Settings.
- **Scientific Honesty:** No fabricated metrics, labels, or predictions. Untrained models explicitly display `"Model not trained — prediction unavailable"`.
- **Google Colab & Docker Ready:** Ready-to-run Jupyter notebooks (`notebooks/`), CLI training/evaluation scripts (`scripts/`), and `docker-compose.yml`.

## Quick Launch (Windows 11)
Double-click **[run_project.bat](run_project.bat)** (or run `.\run_project.bat` from `histopathology-ai\`).
- Frontend UI: `http://127.0.0.1:5173`
- Backend Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

## Documentation Index
- [Project Architecture](docs/PROJECT_ARCHITECTURE.md)
- [Dataset Documentation](docs/DATASET_DOCUMENTATION.md)
- [Model Documentation](docs/MODEL_DOCUMENTATION.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Installation Guide](docs/INSTALLATION_GUIDE.md)
- [Research Methodology](docs/RESEARCH_METHODOLOGY.md)
- [Testing Report](docs/TESTING_REPORT.md)

## Running Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v

cd ..\frontend
npm run typecheck
npm run build
```

## Training Models (Google Colab GPU Recommended)
1. Download a public paired dataset (e.g., **IHC4BC**, **BCI**, **MIST**, or **IGNITE** — see `docs/DATASET_DOCUMENTATION.md`).
2. Verify your CSV manifest: `python scripts/download_dataset_guide.py data/raw/manifest.csv`.
3. Open `notebooks/02_colab_training.ipynb` on Google Colab (T4 GPU) to train H&E-only baseline and Multimodal fusion models.
4. Place resulting `.pt` checkpoints into `models/` and evaluate with `scripts/evaluate_and_register.py`.

