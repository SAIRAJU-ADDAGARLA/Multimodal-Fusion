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

## Verified Held-Out Model Benchmarks (Real Public Datasets)

All models use frozen ImageNet `ResNet50_Weights.DEFAULT` trunks with trainable projection, Cross-Attention Transformer (for multimodal fusion), and class-weighted heads. Every checkpoint passed raw-image vs cached-feature equivalence with `max_abs_diff = 0.000000`.

| Model | Dataset | Task | Balanced Acc | Macro F1 | ROC-AUC | Cohen's Kappa | Fusion Cosine | R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `he_only_resnet50` (`v1.0.0`) | **BCI** | **HER2** (`0,1+,2+,3+`) | `0.5890` | `0.5859` | `0.8310` | `0.4174` | — | — |
| `multimodal_cross_attention` (`v1.0.0`) | **BCI** | **HER2** (`0,1+,2+,3+`) | **`0.7591`** | **`0.7430`** | **`0.9334`** | **`0.6325`** | `0.8235` | `0.5519` |
| `cancer_grade_he_resnet50` (`v1.0.0`) | **Agios Pavlos IDC** (Zenodo `834910`) | **Cancer Grade** (`1,2,3`) | `0.8857` | `0.8826` | `0.9690` | `0.8250` | — | — |
| `ki67_ihc_resnet50` (`v1.0.0`) | **AHIHCI Breast** (Zenodo `21487212`) | **Ki-67** (`<30%`, `≥30%`) | `0.7188` | `0.6946` | `0.9805` | `0.4375` | — | — |
| `pdl1_ihc_resnet50` (`v1.0.0`) | **IGNITE NSCLC** (Zenodo `15674785`) | **PD-L1 TPS** (`<1%`, `1–49%`, `≥50%`) | `0.6180` | `0.6144` | `0.8196` | `0.4755` | — | — |

- **Multimodal vs H&E-Only Gain (BCI HER2):** **`+17.01 pp` / `+28.88% relative`** *(≥10% target met; fusion cosine `0.8235` is below the `>0.85` target on the 1,000-pair run)*.
- **Honest Scientific Caveats:**
  - Each target uses its own verified public cohort (not a single unified patient cohort).
  - **BCI:** WSI-category HER2 labels (`Liu et al., 2022, arXiv:2204.11425`).
  - **Agios Pavlos (Grade):** public filenames lack patient IDs (stratified image-level split).
  - **AHIHCI (Ki-67):** strict patient-disjoint split, preliminary pilot cohort (`n = 11` patients).
  - **IGNITE (PD-L1):** NSCLC lung cancer cohort (not validated for breast cancer).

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

