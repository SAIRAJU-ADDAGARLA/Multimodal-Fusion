"""Generic fast cached-ResNet50 trainer for ANY single task (ki67, pdl1, her2, or cancer_grade).

Produces genuine full-model `.pt` checkpoints with `trained_tasks: [task]` metadata so the
FastAPI app's per-task router automatically enables the newly trained biomarker or grade head
without touching other checkpoints.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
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
from ml.datasets.paired_dataset import split_manifest_by_patient  # noqa: E402
from ml.evaluation.metrics import compute_classification_metrics, compute_fusion_alignment_metrics  # noqa: E402


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_features(paths: list[str], trunk: nn.Module, pool: nn.Module, tfm, device: torch.device, batch_size: int = 16) -> np.ndarray:
    feats = np.zeros((len(paths), 2048), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        imgs = [tfm(Image.open(p).convert("RGB")) for p in paths[start:end]]
        feats[start:end] = pool(trunk(torch.stack(imgs, dim=0).to(device))).flatten(1).cpu().numpy()
    return feats


def _head_for_task(model: nn.Module, task: str) -> nn.Module:
    return getattr(model, f"{task}_head")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a dedicated per-task H&E-only or Multimodal checkpoint.")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--task", required=True, choices=["ki67", "pdl1", "her2", "cancer_grade"])
    parser.add_argument("--mode", choices=["multimodal", "he_only"], default="multimodal")
    parser.add_argument("--dataset-name", required=True, type=str)
    parser.add_argument("--version", type=str, default="v1.0.0")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--align-weight", type=float, default=0.5)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.manifest)
    df = df[df[args.task].notna() & (df[args.task].astype(str).str.strip() != "")].reset_index(drop=True)
    if args.mode == "multimodal":
        df = df[df["ihc_path"].notna() & (df["ihc_path"].astype(str).str.strip() != "")].reset_index(drop=True)
    if len(df) < 10:
        raise SystemExit(f"Not enough labeled rows for task '{args.task}' (found {len(df)}).")

    classes = sorted(df[args.task].astype(str).str.strip().unique().tolist())
    if len(classes) < 2:
        raise SystemExit(f"Need at least 2 distinct classes for '{args.task}', found {classes}.")
    label_map = {c: i for i, c in enumerate(classes)}

    df_tr, df_va, df_te = split_manifest_by_patient(df, seed=args.seed)
    print(f"[INFO] Task={args.task} | mode={args.mode} | classes={classes} | train={len(df_tr)} val={len(df_va)} test={len(df_te)}")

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

    he_tr = extract_features(df_tr["he_path"].tolist(), trunk, pool, tfm, device)
    he_va = extract_features(df_va["he_path"].tolist(), trunk, pool, tfm, device)
    he_te = extract_features(df_te["he_path"].tolist(), trunk, pool, tfm, device)
    is_mm = args.mode == "multimodal"
    if is_mm:
        ihc_tr = extract_features(df_tr["ihc_path"].tolist(), trunk, pool, tfm, device)
        ihc_va = extract_features(df_va["ihc_path"].tolist(), trunk, pool, tfm, device)
        ihc_te = extract_features(df_te["ihc_path"].tolist(), trunk, pool, tfm, device)

    y_tr = np.array([label_map[str(v).strip()] for v in df_tr[args.task]], dtype=np.int64)
    y_va = np.array([label_map[str(v).strip()] for v in df_va[args.task]], dtype=np.int64)
    y_te = np.array([label_map[str(v).strip()] for v in df_te[args.task]], dtype=np.int64)

    cw = compute_class_weight(class_weight="balanced", classes=np.arange(len(classes)), y=y_tr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    task_cfg = TaskConfig()
    setattr(task_cfg, f"{args.task}_classes", classes)

    if is_mm:
        model = MultimodalHistopathologyModel(backbone="resnet50", embed_dim=args.embed_dim, pretrained=True, task_config=task_cfg).to(device)
        for p in model.he_encoder.features.parameters():
            p.requires_grad = False
        for p in model.ihc_encoder.features.parameters():
            p.requires_grad = False
        ds_tr = TensorDataset(torch.tensor(he_tr), torch.tensor(ihc_tr), torch.tensor(y_tr))
    else:
        model = HEOnlyBaselineModel(backbone="resnet50", embed_dim=args.embed_dim, pretrained=True, task_config=task_cfg).to(device)
        for p in model.encoder.features.parameters():
            p.requires_grad = False
        ds_tr = TensorDataset(torch.tensor(he_tr), torch.tensor(y_tr))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)
    head = _head_for_task(model, args.task)

    best_loss, best_state, no_imp = float("inf"), None, 0
    history: list[dict] = []
    va_he_t, va_y_t = torch.tensor(he_va, device=device), torch.tensor(y_va, device=device)
    va_ihc_t = torch.tensor(ihc_va, device=device) if is_mm else None

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum, nb = 0.0, 0
        for batch in loader_tr:
            opt.zero_grad()
            if is_mm:
                bhe, bihc, by = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                fused, aux = model.fusion(model.he_encoder.projector(bhe), model.ihc_encoder.projector(bihc), return_attention=False)
                loss = crit(head(fused), by) + args.align_weight * (1.0 - aux["cosine_similarity"]).mean()
            else:
                bhe, by = batch[0].to(device), batch[1].to(device)
                loss = crit(head(model.encoder.projector(bhe)), by)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            nb += 1
        sch.step()

        model.eval()
        with torch.no_grad():
            if is_mm:
                fv, _ = model.fusion(model.he_encoder.projector(va_he_t), model.ihc_encoder.projector(va_ihc_t), return_attention=False)
                vl = head(fv)
            else:
                vl = head(model.encoder.projector(va_he_t))
            vloss = float(crit(vl, va_y_t).item())
            vm = compute_classification_metrics(y_va, torch.softmax(vl, dim=-1).cpu().numpy(), classes)
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(1, nb), 5), "val_loss": round(vloss, 5), "val_balanced_accuracy": vm["balanced_accuracy"]})
        if vloss < best_loss:
            best_loss, no_imp = vloss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    te_he_t = torch.tensor(he_te, device=device)
    with torch.no_grad():
        if is_mm:
            te_ihc_t = torch.tensor(ihc_te, device=device)
            fte, aux_te = model.fusion(model.he_encoder.projector(te_he_t), model.ihc_encoder.projector(te_ihc_t), return_attention=False)
            te_prob = torch.softmax(head(fte), dim=-1).cpu().numpy()
            align = compute_fusion_alignment_metrics(aux_te["he_pooled"].cpu().numpy(), aux_te["ihc_pooled"].cpu().numpy())
        else:
            te_prob = torch.softmax(head(model.encoder.projector(te_he_t)), dim=-1).cpu().numpy()
            align = None

    tm = compute_classification_metrics(y_te, te_prob, classes)
    model_name = f"{args.task}_{args.mode}_resnet50"
    ckpt_path = ROOT / "models" / f"{model_name}_{args.version}.pt"
    meta = {
        "model_name": model_name,
        "model_version": args.version,
        "dataset_name": args.dataset_name,
        "multimodal": is_mm,
        "backbone": "resnet50",
        "embed_dim": args.embed_dim,
        "trained_tasks": [args.task],
        "task_config": task_cfg.to_dict(),
        "best_val_loss": round(best_loss, 5),
        "val_metrics": {args.task: tm},
        "alignment": align,
    }
    save_checkpoint(model, ckpt_path, metadata=meta, epoch=len(history))
    print(f"[OK] Saved {ckpt_path} | Balanced Acc={tm['balanced_accuracy']} | F1={tm['f1_macro']} | AUC={tm['roc_auc']}")

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        db.add(
            ModelMetricRecord(
                model_id=f"eval_{uuid.uuid4().hex[:10]}",
                model_name=model_name,
                model_version=args.version,
                task=args.task,
                dataset_name=args.dataset_name,
                split="test",
                is_verified_real=True,
                balanced_accuracy=tm.get("balanced_accuracy"),
                precision_score=tm.get("precision_macro"),
                recall_score=tm.get("recall_macro"),
                f1_score=tm.get("f1_macro"),
                roc_auc=tm.get("roc_auc"),
                cohens_kappa=tm.get("cohens_kappa"),
                fusion_r2=align.get("embedding_r2") if align else None,
                cosine_similarity=align.get("cosine_similarity_mean") if align else None,
                confusion_matrix_json=json.dumps(tm.get("confusion_matrix")),
                roc_curves_json=json.dumps(tm.get("roc_curves")),
                training_history_json=json.dumps(history),
                notes=f"Patient-level split on {args.dataset_name} ({len(df_tr)} train / {len(df_va)} val / {len(df_te)} test).",
            )
        )
        db.commit()
    finally:
        db.close()


if __name__ == "__main__":
    main()
