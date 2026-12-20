# Dataset Documentation & Selection Analysis

> **Critical Scientific Finding:** No single public open-access histopathology dataset simultaneously supplies pixel-paired H&E + IHC images **and** Nottingham cancer grade + HER2 + Ki-67 + PD-L1 labels for the same patients. We document this honestly and support dataset-specific label spaces rather than mixing unrelated cohorts.

## 1. Public Datasets Evaluated

| Dataset | Cancer Type | Paired H&E + IHC | Scale | Available Labels | Missing Labels | License / Access |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **IHC4BC** | Breast Cancer | **Yes** | ~90,000+ patch pairs (231 WSI pairs) | HER2, Ki-67, ER, PR | PD-L1, Nottingham Grade | CC BY-NC-SA 4.0 (https://ihc4bc.github.io/) |
| **BCI** | Breast Cancer | **Yes** | ~4,870 registered pairs | HER2 (0, 1+, 2+, 3+) | Ki-67, PD-L1, Grade | BSD-3 code; academic terms for data (https://bupt-ai-cz.github.io/BCI/) |
| **MIST** | Breast Cancer | **Yes** | 22,000+ 1024×1024 pairs | Stain type (HER2, Ki-67, ER, PR) | PD-L1, Grade | See GitHub repo (https://github.com/lifangda01/AdaptiveSupervisedPatchNCE) |
| **IGNITE** | NSCLC (Lung) | **Yes** | 887 ROIs (155 patients) | PD-L1 positive cells, tissue masks | HER2, Ki-67, Breast Grade | CC BY-NC-SA 4.0 (https://github.com/DIAGNijmegen/ignite-data-toolkit) |
| **TCGA-BRCA** | Breast Cancer | No (H&E primary) | ~1,098 cases | Grade/Stage, ER, PR, HER2 | Paired IHC WSIs, routine Ki-67, PD-L1 | GDC / TCIA / cBioPortal |
| **CPTAC-BRCA** | Breast Cancer | No (H&E primary) | Proteogenomics cohort | Grade/Stage, ER/PR/HER2, proteomics | Routine paired IHC WSIs | TCIA Open Access / CC BY |

## 2. Recommended Experimental Strategy
1. **Breast Cancer Paired Fusion (Objective 1 & HER2/Ki-67):** Use **IHC4BC** or **BCI** (paired H&E + IHC).
2. **Cancer Grading H&E Baseline (Objective 2 Baseline):** Use **TCGA-BRCA** / **CPTAC-BRCA** diagnostic slides with Nottingham grade labels.
3. **PD-L1 Extension (Objective 3):** Run a separate dedicated lung cancer experiment on **IGNITE** — **never** combine lung PD-L1 slides with breast HER2 slides into fake single-patient pairs.

## 3. Manifest Format & Verification
Generate a template using:
```powershell
backend\.venv\Scripts\python.exe scripts/download_dataset_guide.py
```
Expected CSV columns: `patient_id,sample_id,he_path,ihc_path,cancer_grade,her2,ki67,pdl1`.
Run verification before training:
```powershell
backend\.venv\Scripts\python.exe scripts/download_dataset_guide.py data/raw/manifest.csv
```
## 4. Extracted Local Dataset: BCI (Verified)
- **Source:** Official academic release from CVSM Group, BUPT (`Liu et al., 2022, arXiv:2204.11425`)
- **Verified count:** `4,873` paired H&E + HER2 IHC RGB PNGs (`1024×1024`), `3,896` official train + `977` official test (`0` missing, `0` duplicate SHA-256 hashes).
- **Class distribution (`HER2`):** `0`: 240 (`train=202`, `test=38`), `1+`: 1,154 (`train=919`, `test=235`), `2+`: 2,143 (`train=1,697`, `test=446`), `3+`: 1,336 (`train=1,078`, `test=258`).
- **Important README caveat:** *"the HER2 level represents which category of WSI the image came from, not the image itself."*
- **License:** Non-commercial academic research/teaching/publications only; cite Liu et al. (2022).
- **Citation:**
  ```bibtex
  @article{liu2022bci,
    title={BCI: Breast Cancer Immunohistochemical Image Generation through Pyramid Pix2pix},
    author={Liu, Shengjie and Zhu, Chuang and Xu, Feng and Jia, Xinyu and Shi, Zhongyue and Jin, Mulan},
    journal={arXiv preprint arXiv:2204.11425},
    year={2022}
  }
  ```

## 5. Downloaded IGNITE PD-L1 Metadata & Annotations (Verified)
- **Source:** Zenodo `10.5281/zenodo.15674785` (CC BY-NC-SA 4.0, NSCLC lung cancer cohort — separate from breast cancer).
- **Downloaded locally & MD5 verified (`1a8bf1f245d1c7c7405f8f869b04cacc`, `5.74 GB`):** `data_overview.csv`, `he_label_map.json`, `annotations/annotations/`, and `images/` (`1,300` extracted files).
- **PD-L1 TPS manifest built (`data/raw/manifest_ignite_pdl1.csv`):** `264` tumor-bearing ROIs (`80` zero-tumor excluded): `Negative (<1%)`: `114`, `Low (1-49%)`: `59`, `High (>=50%)`: `91` (`train=140`, `val=43`, `test=81`, zero patient overlap).
- **Exact audited counts:**
  - Stains: `H&E`: `408`, `PDL1_E1L3N`: `341`, `PDL1_SP263`: `75`, `PDL1_22C3`: `63`
  - Tasks: `he_tissue_segmentation`: `408`, `pdl1_detection`: `344` (`train=185`, `val=61`, `test=98`), `nuclei_detection`: `135`
  - Unique patients: `82` H&E, `104` PD-L1, **`31` overlapping patients** (patient-level paired, non-pixel-aligned).
- **To download the `5.7 GB` images & train PD-L1:**
  ```powershell
  .\backend\.venv\Scripts\python.exe scripts\download_ignite_pdl1.py --download-images
  ```

## 6. Multi-Checkpoint Per-Task Routing (All 4 Targets Active)
The backend (`inference_service.py` + `/api/models`) automatically routes each task to the appropriate trained checkpoint inside `models/` based on `metadata["trained_tasks"]`:
- `cancer_grade` → `models/cancer_grade_he_resnet50_v1.0.0.pt` (trained on **Agios Pavlos IDC**, Zenodo `834910`, `CC BY 4.0`, MD5 `750a4d95c12c716a989ca7cf20418803` — active)
- `her2` → `models/multimodal_resnet50_v1.0.0.pt` (trained on **BCI**, `Liu et al., 2022` — active)
- `ki67` → `models/ki67_ihc_resnet50_v1.0.0.pt` (trained on **AHIHCI**, Zenodo `21487212`, `CC BY-NC 4.0`, MD5 `0000ba6852760fe13e3a2fedbdb932d4`, pilot `n=11` pts — active)
- `pdl1` → `models/pdl1_ihc_resnet50_v1.0.0.pt` (trained on **IGNITE NSCLC**, Zenodo `15674785`, `CC BY-NC-SA 4.0`, MD5 `1a8bf1f245d1c7c7405f8f869b04cacc` — active)
