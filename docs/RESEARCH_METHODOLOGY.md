# Research Methodology

## 1. Problem Statement
Routine H&E histopathology provides rich morphological context (nuclear pleomorphism, glandular architecture, mitotic activity) but limited direct visibility into molecular protein expression. IHC staining highlights biomarkers (HER2, Ki-67, PD-L1) at higher cost and turnaround time. This research investigates **patch-level multimodal fusion** of paired H&E and IHC representations via bidirectional cross-attention.

## 2. Scientific Controls Against Common Pitfalls
1. **Patient-Level Data Leakage Prevention:** Splitting is performed strictly by `patient_id` via `GroupShuffleSplit`, with explicit assertions guaranteeing disjoint train/val/test patient sets.
2. **Duplicate Detection:** SHA-256 checksums flag identical images across manifest entries.
3. **Registration Awareness:** H&E and IHC serial sections are never assumed pixel-aligned. `registration.py` estimates geometric alignment via edge-gradient phase correlation and ORB+RANSAC affine matching before patch pairing.
4. **Stain Preservation:** Reinhard/Macenko normalization standardizes H&E color variations while preserving IHC DAB chromogen intensities.
5. **Honest Evaluation Metrics:**
   - Objective 1: Cross-modal embedding **cosine similarity** (target > 0.85) and **R²** correlation.
   - Objective 2: **Balanced Accuracy**, macro Precision/Recall/F1, **ROC-AUC**, **Cohen's Kappa**, and Confusion Matrix comparing H&E-only vs Multimodal (target ≥ 10% relative improvement reported alongside percentage-point gain).
   - Objective 3: Grad-CAM++, Cross-Attention weights, and SHAP / Gradient×Input feature attributions — explicitly documented as model-sensitivity diagnostics, not validated biological causality.

## 3. Limitations & Ethics
- Predictions are strictly **research outputs**, not clinical diagnoses.
- Public datasets must be used strictly under their respective academic licenses (e.g., CC BY-NC-SA 4.0) with no patient re-identification attempts.
- Multi-cohort transfer (e.g., lung PD-L1 vs breast HER2) must be evaluated independently.
