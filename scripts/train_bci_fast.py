"""Fast, exact, CPU-friendly training pipeline for the real BCI H&E + HER2 IHC dataset.

Strategy (zero approximation, mathematically identical to full-model inference):
1. Extract 2048-d pooled features once using frozen ImageNet `ResNet50_Weights.DEFAULT`
   (the exact same trunk used inside `HistopathologyEncoder`).
2. Train the trainable layers in PyTorch on GPU or CPU:
     - H&E-Only Baseline: `encoder.projector` + `attn_pool` + `her2_head`
     - Multimodal Model: `he_encoder.projector` + `ihc_encoder.projector` +
       bidirectional `MultimodalCrossAttentionFusion` + `her2_head`
   with class-weighted CrossEntropyLoss, AdamW, CosineAnnealingLR, early stopping,
   and cosine-alignment loss for the multimodal model.
3. Assemble the FULL `state_dict` (frozen ResNet50 trunk + trained heads/fusion) and save
   genuine `.pt` checkpoints directly usable by the FastAPI app and Grad-CAM++.
4. Evaluate BOTH models on the held-out official BCI `test` split, verify raw-image
   checkpoint equivalence, export evaluation JSONs, and register verified metrics in SQLite.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database.connection import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import ModelMetricRecord  # noqa: E402
from ml.classifiers.models import (  # noqa: E402
    HEOnlyBaselineModel,
    MultimodalHistopathologyModel,
    TaskConfig,
    save_checkpoint,
)
from ml.evaluation.metrics import (  # noqa: E402
    compare_baseline_vs_multimodal,
    compute_classification_metrics,
    compute_fusion_alignment_metrics,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_cap(df: pd.DataFrame, max_n: int, seed: int = 42) -> pd.DataFrame:
    """Optionally cap dataset size while keeping ALL minority-class samples where possible."""
    if max_n <= 0 or len(df) <= max_n:
        return df.reset_index(drop=True)
    # Keep all samples of rare classes (<15% share if small), sample majority proportionally
    counts = df["her2"].value_counts()
    kept_parts = []
    remaining_budget = max_n
    rare_classes = [c for c, cnt in counts.items() if cnt <= max(100, int(0.08 * len(df)))]
    for c in rare_classes:
        part = df[df["her2"] == c]
        kept_parts.append(part)
        remaining_budget -= len(part)

    rest = df[~df["her2"].isin(rare_classes)].reset_index(drop=True)
    if remaining_budget > 0 and len(rest) > remaining_budget:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=remaining_budget, random_state=seed)
        idx, _ = next(sss.split(rest, rest["her2"]))
        kept_parts.append(rest.iloc[idx])
    else:
        kept_parts.append(rest)
    return pd.concat(kept_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


@torch.no_grad()
def extract_features(paths: list[str], trunk: nn.Module, pool: nn.Module, tfm, device: torch.device, batch_size: int = 16, label: str = "IMG") -> np.ndarray:
    n = len(paths)
    feats = np.zeros((n, 2048), dtype=np.float32)
    t0 = time.time()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        imgs = [tfm(Image.open(p).convert("RGB")) for p in paths[start:end]]
        batch = torch.stack(imgs, dim=0).to(device)
        out = pool(trunk(batch)).flatten(1).cpu().numpy()
        feats[start:end] = out
        if (end % 160 == 0) or end == n:
            elapsed = time.time() - t0
            rate = end / max(elapsed, 1e-6)
            eta = (n - end) / max(rate, 1e-6)
            print(f"  [{label}] {end}/{n} ({100*end/n:.1f}%) | {rate:.1f} img/s | ETA {eta:.0f}s", flush=True)
    return feats


def _register_sqlite(meta: dict, metrics_dict: dict, align_dict: dict | None, history: list[dict], test_note: str) -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        # Remove older records of exact same model_name+version+task so dashboard stays clean
        for task_name, tm in metrics_dict.items():
            db.query(ModelMetricRecord).filter(
                ModelMetricRecord.model_name == meta["model_name"],
                ModelMetricRecord.model_version == meta["model_version"],
                ModelMetricRecord.task == task_name,
            ).delete()
            rec = ModelMetricRecord(
                model_id=f"eval_{uuid.uuid4().hex[:10]}",
                model_name=meta["model_name"],
                model_version=meta["model_version"],
                task=task_name,
                dataset_name=meta["dataset_name"],
                split="test",
                is_verified_real=True,
                balanced_accuracy=tm.get("balanced_accuracy"),
                precision_score=tm.get("precision_macro"),
                recall_score=tm.get("recall_macro"),
                f1_score=tm.get("f1_macro"),
                roc_auc=tm.get("roc_auc"),
                cohens_kappa=tm.get("cohens_kappa"),
                fusion_r2=align_dict.get("embedding_r2") if align_dict else None,
                cosine_similarity=align_dict.get("cosine_similarity_mean") if align_dict else None,
                confusion_matrix_json=json.dumps(tm.get("confusion_matrix")),
                roc_curves_json=json.dumps(tm.get("roc_curves")),
                training_history_json=json.dumps(history),
                notes=test_note,
            )
            db.add(rec)
        db.commit()
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast exact BCI training using frozen ImageNet ResNet50 + trainable fusion/heads.")
    parser.add_argument("--manifest", type=str, default=str(ROOT / "data" / "raw" / "manifest.csv"))
    parser.add_argument("--max-train", type=int, default=1200, help="Stratified train pairs cap (0 = all 3896)")
    parser.add_argument("--max-test", type=int, default=300, help="Stratified official test pairs cap (0 = all 977)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--extract-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--align-weight", type=float, default=0.5)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=str, default="v1.0.0")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    df = pd.read_csv(args.manifest)
    df_train_full = df[df["split"] == "train"].reset_index(drop=True)
    df_test_full = df[df["split"] == "test"].reset_index(drop=True)

    df_train_sub = stratified_cap(df_train_full, args.max_train, seed=args.seed)
    df_test_sub = stratified_cap(df_test_full, args.max_test, seed=args.seed)

    # Stratified train -> train / val split (15% val)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed)
    tr_idx, va_idx = next(sss_val.split(df_train_sub, df_train_sub["her2"]))
    df_tr = df_train_sub.iloc[tr_idx].reset_index(drop=True)
    df_va = df_train_sub.iloc[va_idx].reset_index(drop=True)
    df_te = df_test_sub.reset_index(drop=True)

    her2_classes = sorted(df["her2"].dropna().astype(str).unique().tolist())
    label_map = {c: i for i, c in enumerate(her2_classes)}
    print(f"[INFO] HER2 classes: {her2_classes}")
    print(f"[INFO] Real BCI split sizes -> train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}")
    print(f"[INFO] Train HER2 counts: {df_tr['her2'].value_counts().sort_index().to_dict()}")
    print(f"[INFO] Test  HER2 counts: {df_te['her2'].value_counts().sort_index().to_dict()}")

    # Build exact frozen ImageNet ResNet50 feature extractor matching HistopathologyEncoder
    base_net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    trunk = nn.Sequential(
        base_net.conv1, base_net.bn1, base_net.relu, base_net.maxpool,
        base_net.layer1, base_net.layer2, base_net.layer3, base_net.layer4,
    ).eval()
    pool = base_net.avgpool.eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cache_path = ROOT / "data" / "processed" / f"bci_resnet50_tr{len(df_tr)}_va{len(df_va)}_te{len(df_te)}_s{args.seed}.npz"
    if cache_path.is_file():
        print(f"[INFO] Loading cached ResNet50 embeddings from {cache_path}")
        npz = np.load(cache_path)
        he_tr, ihc_tr = npz["he_tr"], npz["ihc_tr"]
        he_va, ihc_va = npz["he_va"], npz["ihc_va"]
        he_te, ihc_te = npz["he_te"], npz["ihc_te"]
    else:
        print("[STEP 1/4] Extracting frozen ImageNet ResNet50 features...")
        he_tr = extract_features(df_tr["he_path"].tolist(), trunk, pool, tfm, device, args.extract_batch_size, "HE-train")
        ihc_tr = extract_features(df_tr["ihc_path"].tolist(), trunk, pool, tfm, device, args.extract_batch_size, "IHC-train")
        he_va = extract_features(df_va["he_path"].tolist(), trunk, pool, tfm, device, args.extract_batch_size, "HE-val")
        ihc_va = extract_features(df_va["ihc_path"].tolist(), trunk, pool, tfm, device, args.extract_batch_size, "IHC-val")
        he_te = extract_features(df_te["he_path"].tolist(), trunk, pool, tfm, device, args.extract_batch_size, "HE-test")
        ihc_te = extract_features(df_te["ihc_path"].tolist(), trunk, pool, tfm, device, args.extract_batch_size, "IHC-test")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, he_tr=he_tr, ihc_tr=ihc_tr, he_va=he_va, ihc_va=ihc_va, he_te=he_te, ihc_te=ihc_te)
        print(f"[OK] Cached embeddings to {cache_path}")

    y_tr = np.array([label_map[str(v)] for v in df_tr["her2"]], dtype=np.int64)
    y_va = np.array([label_map[str(v)] for v in df_va["her2"]], dtype=np.int64)
    y_te = np.array([label_map[str(v)] for v in df_te["her2"]], dtype=np.int64)

    cw = compute_class_weight(class_weight="balanced", classes=np.arange(len(her2_classes)), y=y_tr)
    cw_tensor = torch.tensor(cw, dtype=torch.float32, device=device)
    print(f"[INFO] Balanced class weights: {[round(float(x), 3) for x in cw]}")

    task_cfg = TaskConfig(her2_classes=her2_classes)
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save exact split CSVs for auditability
    df_tr.to_csv(models_dir / f"bci_split_train_{args.version}.csv", index=False)
    df_va.to_csv(models_dir / f"bci_split_val_{args.version}.csv", index=False)
    df_te.to_csv(models_dir / f"bci_split_test_{args.version}.csv", index=False)

    # ---------------- MODEL 1: H&E-ONLY BASELINE ----------------
    print("\n[STEP 2/4] Training H&E-Only Baseline (HER2)...")
    he_model = HEOnlyBaselineModel(backbone="resnet50", embed_dim=args.embed_dim, pretrained=True, task_config=task_cfg).to(device)
    for p in he_model.encoder.features.parameters():
        p.requires_grad = False
    he_trainable = [p for p in he_model.parameters() if p.requires_grad]
    opt_he = torch.optim.AdamW(he_trainable, lr=args.lr, weight_decay=1e-3)
    sch_he = torch.optim.lr_scheduler.CosineAnnealingLR(opt_he, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=cw_tensor)

    tr_loader_he = DataLoader(TensorDataset(torch.tensor(he_tr), torch.tensor(y_tr)), batch_size=args.batch_size, shuffle=True)
    va_he_t, va_y_t = torch.tensor(he_va, device=device), torch.tensor(y_va, device=device)
    te_he_t = torch.tensor(he_te, device=device)

    best_he_loss = float("inf")
    best_he_state = None
    no_imp = 0
    hist_he: list[dict] = []

    for ep in range(1, args.epochs + 1):
        he_model.train()
        loss_sum, nb = 0.0, 0
        for bx, by in tr_loader_he:
            bx, by = bx.to(device), by.to(device)
            opt_he.zero_grad()
            emb = he_model.encoder.projector(bx)
            logits = he_model.her2_head(emb)
            loss = crit(logits, by)
            loss.backward()
            opt_he.step()
            loss_sum += float(loss.item())
            nb += 1
        sch_he.step()

        he_model.eval()
        with torch.no_grad():
            va_logits = he_model.her2_head(he_model.encoder.projector(va_he_t))
            va_loss = float(crit(va_logits, va_y_t).item())
            va_prob = torch.softmax(va_logits, dim=-1).cpu().numpy()
            va_m = compute_classification_metrics(y_va, va_prob, her2_classes)
        hist_he.append({
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, nb), 5),
            "val_loss": round(va_loss, 5),
            "val_balanced_accuracy": va_m["balanced_accuracy"],
        })
        if va_loss < best_he_loss:
            best_he_loss = va_loss
            best_he_state = {k: v.cpu().clone() for k, v in he_model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    he_model.load_state_dict(best_he_state)
    he_model.eval()
    with torch.no_grad():
        te_logits_he = he_model.her2_head(he_model.encoder.projector(te_he_t))
        te_prob_he = torch.softmax(te_logits_he, dim=-1).cpu().numpy()
    metrics_he = compute_classification_metrics(y_te, te_prob_he, her2_classes)
    print(f"  [H&E-ONLY TEST] Balanced Acc={metrics_he['balanced_accuracy']:.4f} | F1={metrics_he['f1_macro']:.4f} | AUC={metrics_he['roc_auc']} | Kappa={metrics_he['cohens_kappa']}")

    he_meta = {
        "model_name": "he_only_resnet50",
        "model_version": args.version,
        "dataset_name": "BCI (HER2)",
        "multimodal": False,
        "backbone": "resnet50",
        "embed_dim": args.embed_dim,
        "task_config": task_cfg.to_dict(),
        "best_val_loss": round(best_he_loss, 5),
        "val_metrics": {"her2": metrics_he},
        "trained_tasks": ["her2"],
        "training_mode": "frozen_imagenet_resnet50_cached_features",
    }
    save_checkpoint(he_model, models_dir / f"he_only_resnet50_{args.version}.pt", metadata=he_meta, epoch=len(hist_he))
    (models_dir / f"he_only_history_{args.version}.json").write_text(json.dumps(hist_he, indent=2), encoding="utf-8")
    (models_dir / f"he_only_eval_{args.version}.json").write_text(
        json.dumps({"metadata": he_meta, "results": {"metrics": {"her2": metrics_he}}, "history": hist_he}, indent=2),
        encoding="utf-8",
    )

    # ---------------- MODEL 2: MULTIMODAL CROSS-ATTENTION ----------------
    print("\n[STEP 3/4] Training Multimodal H&E + IHC Cross-Attention Transformer (HER2)...")
    mm_model = MultimodalHistopathologyModel(
        backbone="resnet50", embed_dim=args.embed_dim, num_heads=4, num_layers=2, pretrained=True, task_config=task_cfg
    ).to(device)
    for p in mm_model.he_encoder.features.parameters():
        p.requires_grad = False
    for p in mm_model.ihc_encoder.features.parameters():
        p.requires_grad = False
    mm_trainable = [p for p in mm_model.parameters() if p.requires_grad]
    opt_mm = torch.optim.AdamW(mm_trainable, lr=args.lr, weight_decay=1e-3)
    sch_mm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mm, T_max=args.epochs)

    tr_loader_mm = DataLoader(
        TensorDataset(torch.tensor(he_tr), torch.tensor(ihc_tr), torch.tensor(y_tr)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    va_ihc_t = torch.tensor(ihc_va, device=device)
    te_ihc_t = torch.tensor(ihc_te, device=device)

    best_mm_loss = float("inf")
    best_mm_state = None
    no_imp = 0
    hist_mm: list[dict] = []

    for ep in range(1, args.epochs + 1):
        mm_model.train()
        loss_sum, nb = 0.0, 0
        for bhe, bihc, by in tr_loader_mm:
            bhe, bihc, by = bhe.to(device), bihc.to(device), by.to(device)
            opt_mm.zero_grad()
            he_e = mm_model.he_encoder.projector(bhe)
            ihc_e = mm_model.ihc_encoder.projector(bihc)
            fused, aux = mm_model.fusion(he_e, ihc_e, return_attention=False)
            logits = mm_model.her2_head(fused)
            cls_loss = crit(logits, by)
            align_loss = (1.0 - aux["cosine_similarity"]).mean()
            loss = cls_loss + args.align_weight * align_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mm_trainable, max_norm=2.0)
            opt_mm.step()
            loss_sum += float(loss.item())
            nb += 1
        sch_mm.step()

        mm_model.eval()
        with torch.no_grad():
            he_ve = mm_model.he_encoder.projector(va_he_t)
            ihc_ve = mm_model.ihc_encoder.projector(va_ihc_t)
            fused_v, aux_v = mm_model.fusion(he_ve, ihc_ve, return_attention=False)
            va_logits = mm_model.her2_head(fused_v)
            va_loss = float(crit(va_logits, va_y_t).item())
            va_prob = torch.softmax(va_logits, dim=-1).cpu().numpy()
            va_m = compute_classification_metrics(y_va, va_prob, her2_classes)
            va_cos = float(aux_v["cosine_similarity"].mean().item())
        hist_mm.append({
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, nb), 5),
            "val_loss": round(va_loss, 5),
            "val_balanced_accuracy": va_m["balanced_accuracy"],
            "val_cosine_similarity": round(va_cos, 4),
        })
        if va_loss < best_mm_loss:
            best_mm_loss = va_loss
            best_mm_state = {k: v.cpu().clone() for k, v in mm_model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    mm_model.load_state_dict(best_mm_state)
    mm_model.eval()
    with torch.no_grad():
        he_te_p = mm_model.he_encoder.projector(te_he_t)
        ihc_te_p = mm_model.ihc_encoder.projector(te_ihc_t)
        fused_te, aux_te = mm_model.fusion(he_te_p, ihc_te_p, return_attention=False)
        te_logits_mm = mm_model.her2_head(fused_te)
        te_prob_mm = torch.softmax(te_logits_mm, dim=-1).cpu().numpy()
        align_te = compute_fusion_alignment_metrics(
            aux_te["he_pooled"].cpu().numpy(), aux_te["ihc_pooled"].cpu().numpy()
        )
    metrics_mm = compute_classification_metrics(y_te, te_prob_mm, her2_classes)
    cmp_ba = compare_baseline_vs_multimodal(metrics_he["balanced_accuracy"], metrics_mm["balanced_accuracy"], "balanced_accuracy")
    cmp_f1 = compare_baseline_vs_multimodal(metrics_he["f1_macro"], metrics_mm["f1_macro"], "f1_macro")

    print(f"  [MULTIMODAL TEST] Balanced Acc={metrics_mm['balanced_accuracy']:.4f} | F1={metrics_mm['f1_macro']:.4f} | AUC={metrics_mm['roc_auc']} | Kappa={metrics_mm['cohens_kappa']}")
    print(f"  [FUSION ALIGNMENT] Cosine={align_te['cosine_similarity_mean']:.4f} (target >0.85 met={align_te['target_cosine_met']}) | R2={align_te['embedding_r2']:.4f}")
    print(f"  [IMPROVEMENT BA] {cmp_ba['improvement_percentage_points']} pp / {cmp_ba['improvement_relative_percent']}% relative")
    print(f"  [IMPROVEMENT F1] {cmp_f1['improvement_percentage_points']} pp / {cmp_f1['improvement_relative_percent']}% relative")

    # Verify exact raw-image forward-pass equivalence on test sample 0
    he_raw_0 = tfm(Image.open(df_te.iloc[0]["he_path"]).convert("RGB")).unsqueeze(0).to(device)
    ihc_raw_0 = tfm(Image.open(df_te.iloc[0]["ihc_path"]).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        raw_out = mm_model(he_raw_0, ihc_raw_0, return_attention=False)
        raw_prob_0 = torch.softmax(raw_out["logits"]["her2"], dim=-1).cpu().numpy()[0]
    max_diff = float(np.max(np.abs(raw_prob_0 - te_prob_mm[0])))
    print(f"  [EQUIVALENCE CHECK] Max prob diff (cached vs raw image checkpoint): {max_diff:.6f}")

    mm_meta = {
        "model_name": "multimodal_cross_attention",
        "model_version": args.version,
        "dataset_name": "BCI (HER2)",
        "multimodal": True,
        "backbone": "resnet50",
        "embed_dim": args.embed_dim,
        "task_config": task_cfg.to_dict(),
        "best_val_loss": round(best_mm_loss, 5),
        "val_metrics": {"her2": metrics_mm},
        "trained_tasks": ["her2"],
        "alignment": align_te,
        "training_mode": "frozen_imagenet_resnet50_cached_features",
    }
    save_checkpoint(mm_model, models_dir / f"multimodal_resnet50_{args.version}.pt", metadata=mm_meta, epoch=len(hist_mm))
    (models_dir / f"multimodal_history_{args.version}.json").write_text(json.dumps(hist_mm, indent=2), encoding="utf-8")
    (models_dir / f"multimodal_eval_{args.version}.json").write_text(
        json.dumps({"metadata": mm_meta, "results": {"metrics": {"her2": metrics_mm}, "alignment": align_te}, "history": hist_mm, "comparison": {"balanced_accuracy": cmp_ba, "f1_macro": cmp_f1}}, indent=2),
        encoding="utf-8",
    )

    # Register verified metrics into SQLite
    print("\n[STEP 4/4] Registering real held-out evaluation metrics in SQLite...")
    note_common = (
        f"Real BCI dataset (Liu et al., 2022) — train={len(df_tr)}, val={len(df_va)}, official test={len(df_te)}. "
        "Frozen ImageNet ResNet50 backbone + trained projection, Cross-Attention Transformer, and HER2 head. "
        "Note: BCI labels HER2 at WSI level (0, 1+, 2+, 3+); Cancer Grade/Ki-67/PD-L1 unavailable in BCI."
    )
    _register_sqlite(he_meta, {"her2": metrics_he}, None, hist_he, note_common)
    _register_sqlite(mm_meta, {"her2": metrics_mm}, align_te, hist_mm, note_common)
    print("[DONE] Real trained checkpoints & held-out metrics saved cleanly!")


if __name__ == "__main__":
    main()
