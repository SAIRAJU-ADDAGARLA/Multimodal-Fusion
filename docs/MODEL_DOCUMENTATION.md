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

## 3. Current Training Status
- **Architecture implemented & verified:** Yes (unit tests pass for forward/backward, Grad-CAM++, and SHAP-compatible attributions).
- **Trained on real histopathology dataset:** **No** — local machine is CPU-only and no public dataset archive has been downloaded yet. Use `notebooks/02_colab_training.ipynb` on Google Colab GPU to train real checkpoints and place them in `models/`.
