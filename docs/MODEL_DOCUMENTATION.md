# Model Documentation

## 1. Implemented Models
1. **`HEOnlyBaselineModel`** (`backend/ml/classifiers/models.py`):
   - Backbone: ResNet50 (ImageNet transfer learning) or ViT-B/16 (`embed_dim=256`).
   - Aggregation: Attention-weighted Multiple Instance Learning (MIL) pooling over patch sequences.
   - Heads: Configurable `cancer_grade`, `her2`, `ki67`, `pdl1` MLP heads.
2. **`MultimodalHistopathologyModel`** (`backend/ml/classifiers/models.py`):
   - Dual independent encoders for H&E and IHC patches (`HistopathologyEncoder`).
   - Fusion: `MultimodalCrossAttentionFusion` — 2-layer bidirectional multi-head Cross-Attention (`num_heads=4`, residual LayerNorm, GELU FFN) followed by a learned sigmoid gate combining H&E and IHC context embeddings.
   - Returns logits, raw & fused embeddings, `he_to_ihc` & `ihc_to_he` attention weights, patch importance, and raw cross-modal cosine similarity.

## 2. Training Configuration (`backend/ml/training/trainer.py`)
- Optimizer: `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), gradient clipping `max_norm=2.0`.
- Scheduler: `CosineAnnealingLR`.
- Loss: Multi-task `CrossEntropyLoss(weight=class_weights, ignore_index=-100)` + optional cosine alignment regularization `(1 - cos_sim)`.
- Regularization & reproducibility: Early stopping (`patience=5`), deterministic seeds (`seed=42`).
- Checkpointing: Saves `state_dict`, `optimizer_state_dict`, `epoch`, `is_trained=True`, and metadata (`model_name`, `model_version`, `dataset_name`, `multimodal`, `task_config`, `val_metrics`, `alignment`).

## 3. Current Training Status (Real BCI Dataset Results)
- **Dataset used:** **BCI** (Liu et al., 2022, `arXiv:2204.11425`) — verified `4,873` paired H&E + HER2 IHC images (`0` missing, `0` duplicate SHA-256 hashes).
- **Training mode (`scripts/train_bci_fast.py`):** Frozen ImageNet `ResNet50_Weights.DEFAULT` convolutional trunk + trainable projection heads, 2-layer bidirectional `MultimodalCrossAttentionFusion`, and class-weighted `HER2` classifier head (`train=850`, `val=150`, official held-out `test=300`, keeping all rare class `0` test samples).
- **Bit-exact checkpoint verification:** Cached-feature vs raw-PNG reloaded `.pt` checkpoint max probability diff = **`0.000000`**.
- **Checkpoints saved locally (gitignored):** `models/he_only_resnet50_v1.0.0.pt`, `models/multimodal_resnet50_v1.0.0.pt` (`trained_tasks: ["her2"]`).

| Model | Task | Balanced Acc | Macro F1 | ROC-AUC (OvR) | Cohen's Kappa | Fusion Cosine | Embedding R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `he_only_resnet50` (`v1.0.0`) | HER2 (`0,1+,2+,3+`) | **`0.5890`** | **`0.5859`** | **`0.8310`** | **`0.4174`** | — | — |
| `multimodal_cross_attention` (`v1.0.0`) | HER2 (`0,1+,2+,3+`) | **`0.7591`** | **`0.7430`** | **`0.9334`** | **`0.6325`** | **`0.8235`** | **`0.5519`** |
| `cancer_grade_he_resnet50` (`v1.0.0`) | Cancer Grade (`1,2,3`) | **`0.8857`** | **`0.8826`** | **`0.9690`** | **`0.8250`** | — | — |
| `ki67_ihc_resnet50` (`v1.0.0`) | Ki-67 (`<30%`, `≥30%`) | **`0.7188`** | **`0.6946`** | **`0.9805`** | **`0.4375`** | — | — |
| `pdl1_ihc_resnet50` (`v1.0.0`) | PD-L1 TPS (`<1%`, `1–49%`, `≥50%`) | **`0.6180`** | **`0.6144`** | **`0.8196`** | **`0.4755`** | — | — |
| **Gain (BCI Multimodal vs H&E-Only)** | HER2 | **`+17.01 pp (+28.88% rel)`** | **`+15.71 pp (+26.81% rel)`** | **`+0.1024`** | **`+0.2151`** | *Target >0.85: not yet met* | — |

### Real Dataset Provenance & Honest Caveats (All 4 Targets Live!)
1. **HER2 (BCI — `Liu et al., 2022, arXiv:2204.11425`):** WSI-category labels (not individual patch labels). Cosine similarity `0.8235` is honestly below `0.85` target on the 1,000-pair run.
2. **Cancer Grade (Agios Pavlos IDC — Zenodo `834910`, `CC BY 4.0`, `Dimitropoulos et al., PLOS ONE 2017`):** `300` real breast IDC H&E images (`Grade 1`: 107, `Grade 2`: 102, `Grade 3`: 91). Public filenames are timestamps without patient IDs; **stratified image-level splitting** was used (`train=196, val=44, test=60`).
3. **Ki-67 (AHIHCI — Zenodo `21487212`, `CC BY-NC 4.0`):** `11` real breast cancer patients with MIB-1 Ki-67% JSON labels (`IKWG 30% cutoff`: `Low <30%` = 6 pts, `High >=30%` = 5 pts). Strict patient-disjoint split (`train=7 pts/112 patches`, `val=2 pts/32`, `test=2 pts/32`). **Preliminary pilot cohort (`n=11` patients)** — not clinically generalizable.
4. **PD-L1 (IGNITE — Zenodo `10.5281/zenodo.15674785`, `CC BY-NC-SA 4.0`):** Real TPS computed from `845,509` pathologist cell annotations (`264` tumor-bearing ROIs; `80` zero-tumor excluded; official patient-disjoint split `train=140, val=43, test=81`). **Separate NSCLC lung cancer cohort** — not validated for breast cancer.
5. **Bit-exact checkpoint verification:** Every single checkpoint passed raw-image vs cached-feature equivalence with **`max_abs_diff = 0.000000`**.
- **Full-dataset / end-to-end fine-tuning:** Run `scripts/train_bci_fast.py --max-train 0 --max-test 0` (all `4,873` pairs) or `notebooks/02_colab_training.ipynb` on Google Colab T4 GPU to push fusion cosine similarity above `0.85`.
