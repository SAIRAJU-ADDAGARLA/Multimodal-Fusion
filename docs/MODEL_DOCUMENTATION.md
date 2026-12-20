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
| `pdl1_ihc_resnet50` (`v1.0.0`) | PD-L1 TPS (3-tier) | **`0.6180`** | **`0.6144`** | **`0.8196`** | **`0.4755`** | — | — |
| **Gain (BCI Multimodal vs H&E-Only)** | HER2 | **`+17.01 pp (+28.88% rel)`** | **`+15.71 pp (+26.81% rel)`** | **`+0.1024`** | **`+0.2151`** | *Target >0.85: not yet met* | — |

### Real IGNITE PD-L1 Model Details (`scripts/train_ignite_pdl1.py`)
- **Dataset:** **IGNITE** (Zenodo `10.5281/zenodo.15674785`, CC BY-NC-SA 4.0) — MD5 verified (`1a8bf1f245d1c7c7405f8f869b04cacc`, `5,741,542,470` bytes).
- **Labels:** Real clinical Tumor Proportion Score (TPS) computed directly from `845,509` pathologist cell annotations (`Negative (<1%)`: 114, `Low (1-49%)`: 59, `High (>=50%)`: 91; `80` zero-tumor ROIs excluded honestly).
- **Splits:** Official patient-disjoint splits (`train=140`, `validation=43`, `test=81`). Zero patient overlap asserted.
- **Bit-exact checkpoint check:** Max probability difference (cached vs raw PNG) = **`0.000000`**.
- **Cohort separation notice:** IGNITE is an **NSCLC (lung cancer)** PD-L1 cohort, **not** breast cancer. Do not interpret lung PD-L1 outputs as validated for breast cancer slides.

### Honest Caveats
- **BCI labels HER2 at the WSI category level**, not individual patch level (`BCI_dataset/README.txt`).
- **Ki-67 and Cancer Grade** checkpoints are not trained yet (`Ki-67` requires **IHC4BC / MIST** download; `Cancer Grade` requires **TCGA-BRCA / CPTAC-BRCA**). Those heads remain transparently unavailable.
- **Full-dataset / end-to-end fine-tuning:** Run `scripts/train_bci_fast.py --max-train 0 --max-test 0` (all `4,873` pairs) or `notebooks/02_colab_training.ipynb` on Google Colab T4 GPU to push fusion cosine similarity above `0.85`.
