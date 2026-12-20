"""Train a real NSCLC PD-L1 TPS classifier on IGNITE PD-L1 IHC ROIs (Zenodo 10.5281/zenodo.15674785).

Uses:
  - Frozen ImageNet ResNet50 feature extractor (`ihc_encoder.features`)
  - Trainable projection + PD-L1 classification head (`ihc_encoder.projector` + `pdl1_head`)
  - Official IGNITE patient-disjoint `train` / `validation` / `test` splits
  - Real pathologist cell-count TPS labels (`Negative (<1%)`, `Low (1-49%)`, `High (>=50%)`)
  - Class-weighted CrossEntropyLoss + AdamW + CosineAnnealingLR + Early Stopping
  - Saves full checkpoint `models/pdl1_ihc_resnet50_v1.0.0.pt` (`trained_tasks: ["pdl1"]`, `input_modality: "IHC"`)
  - Registers verified held-out official test metrics directly in SQLite.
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
from ml.classifiers.models import HEOnlyBaselineModel, TaskConfig, save_checkpoint  # noqa: E402
from ml.evaluation.metrics import compute_classification_metrics  # noqa: E402


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_features(paths: list[str], trunk: nn.Module, pool: nn.Module, tfm, device: torch.device, batch_size: int = 16, tag: str = "PDL1") -> np.ndarray:
    n = len(paths)
    feats = np.zeros((n, 2048), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        imgs = [tfm(Image.open(p).convert("RGB")) for p in paths[start:end]]
        feats[start:end] = pool(trunk(torch.stack(imgs, dim=0).to(device))).flatten(1).cpu().numpy()
        if (end % 64 == 0) or end == n:
            print(f"  [{tag}] {end}/{n}", flush=True)
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real PD-L1 TPS classifier on IGNITE NSCLC IHC ROIs.")
    parser.add_argument("--manifest", type=str, default=str(ROOT / "data" / "raw" / "manifest_ignite_pdl1.csv"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=str, default="v1.0.0")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.manifest)
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "validation"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)

    # Confirm zero patient overlap across official splits
    assert set(df_tr["patient_id"]).isdisjoint(set(df_te["patient_id"])), "Patient overlap train/test!"
    assert set(df_tr["patient_id"]).isdisjoint(set(df_va["patient_id"])), "Patient overlap train/val!"
    assert set(df_va["patient_id"]).isdisjoint(set(df_te["patient_id"])), "Patient overlap val/test!"

    classes = sorted(df["pdl1"].dropna().astype(str).unique().tolist())
    # Keep clinical order if 3-tier
    if set(classes) == {"Negative (<1%)", "Low (1-49%)", "High (>=50%)"}:
        classes = ["Negative (<1%)", "Low (1-49%)", "High (>=50%)"]
    lmap = {c: i for i, c in enumerate(classes)}
    print(f"[INFO] IGNITE PD-L1 classes: {classes}")
    print(f"[INFO] Official patient-disjoint splits -> train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}")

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

    cache = ROOT / "data" / "processed" / f"ignite_pdl1_resnet50_{args.version}.npz"
    if cache.is_file():
        npz = np.load(cache)
        x_tr, x_va, x_te = npz["x_tr"], npz["x_va"], npz["x_te"]
    else:
        print("[STEP 1/3] Extracting frozen ImageNet ResNet50 features from PD-L1 IHC ROIs...")
        x_tr = extract_features(df_tr["ihc_path"].tolist(), trunk, pool, tfm, device, tag="train")
        x_va = extract_features(df_va["ihc_path"].tolist(), trunk, pool, tfm, device, tag="val")
        x_te = extract_features(df_te["ihc_path"].tolist(), trunk, pool, tfm, device, tag="test")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, x_tr=x_tr, x_va=x_va, x_te=x_te)

    y_tr = np.array([lmap[str(v)] for v in df_tr["pdl1"]], dtype=np.int64)
    y_va = np.array([lmap[str(v)] for v in df_va["pdl1"]], dtype=np.int64)
    y_te = np.array([lmap[str(v)] for v in df_te["pdl1"]], dtype=np.int64)

    cw = compute_class_weight(class_weight="balanced", classes=np.arange(len(classes)), y=y_tr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    task_cfg = TaskConfig(pdl1_classes=classes)
    model = HEOnlyBaselineModel(backbone="resnet50", embed_dim=args.embed_dim, pretrained=True, task_config=task_cfg).to(device)
    for p in model.encoder.features.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=args.batch_size, shuffle=True)
    xva_t, yva_t = torch.tensor(x_va, device=device), torch.tensor(y_va, device=device)

    best_loss, best_state, no_imp = float("inf"), None, 0
    history: list[dict] = []
    print("[STEP 2/3] Training PD-L1 TPS classifier...")
    for ep in range(1, args.epochs + 1):
        model.train()
        ls, nb = 0.0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model.pdl1_head(model.encoder.projector(bx)), by)
            loss.backward()
            opt.step()
            ls += float(loss.item())
            nb += 1
        sch.step()
        model.eval()
        with torch.no_grad():
            vl = model.pdl1_head(model.encoder.projector(xva_t))
            vloss = float(crit(vl, yva_t).item())
            vm = compute_classification_metrics(y_va, torch.softmax(vl, dim=-1).cpu().numpy(), classes)
        history.append({"epoch": ep, "train_loss": round(ls / max(1, nb), 5), "val_loss": round(vloss, 5), "val_balanced_accuracy": vm["balanced_accuracy"]})
        if vloss < best_loss:
            best_loss, no_imp = vloss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_prob = torch.softmax(model.pdl1_head(model.encoder.projector(torch.tensor(x_te, device=device))), dim=-1).cpu().numpy()
    tm = compute_classification_metrics(y_te, te_prob, classes)
    print(f"[PD-L1 TEST] Balanced Acc={tm['balanced_accuracy']:.4f} | F1={tm['f1_macro']:.4f} | AUC={tm['roc_auc']} | Kappa={tm['cohens_kappa']}")

    # Equivalence check on real raw test image 0
    raw_0 = tfm(Image.open(df_te.iloc[0]["ihc_path"]).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_raw = torch.softmax(model(raw_0)["logits"]["pdl1"], dim=-1).cpu().numpy()[0]
    print(f"[EQUIVALENCE CHECK] Max prob diff: {float(np.max(np.abs(prob_raw - te_prob[0]))):.6f}")

    ckpt_path = ROOT / "models" / f"pdl1_ihc_resnet50_{args.version}.pt"
    meta = {
        "model_name": "pdl1_ihc_resnet50",
        "model_version": args.version,
        "dataset_name": "IGNITE (NSCLC PD-L1)",
        "multimodal": False,
        "input_modality": "IHC",
        "backbone": "resnet50",
        "embed_dim": args.embed_dim,
        "trained_tasks": ["pdl1"],
        "task_config": task_cfg.to_dict(),
        "best_val_loss": round(best_loss, 5),
        "val_metrics": {"pdl1": tm},
    }
    save_checkpoint(model, ckpt_path, metadata=meta, epoch=len(history))
    (ROOT / "models" / f"pdl1_eval_{args.version}.json").write_text(
        json.dumps({"metadata": meta, "results": {"metrics": {"pdl1": tm}}, "history": history}, indent=2),
        encoding="utf-8",
    )

    print("[STEP 3/3] Registering real held-out PD-L1 metrics in SQLite...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        db.query(ModelMetricRecord).filter(
            ModelMetricRecord.model_name == "pdl1_ihc_resnet50",
            ModelMetricRecord.model_version == args.version,
            ModelMetricRecord.task == "pdl1",
        ).delete()
        db.add(
            ModelMetricRecord(
                model_id=f"eval_{uuid.uuid4().hex[:10]}",
                model_name="pdl1_ihc_resnet50",
                model_version=args.version,
                task="pdl1",
                dataset_name="IGNITE (NSCLC PD-L1)",
                split="test",
                is_verified_real=True,
                balanced_accuracy=tm.get("balanced_accuracy"),
                precision_score=tm.get("precision_macro"),
                recall_score=tm.get("recall_macro"),
                f1_score=tm.get("f1_macro"),
                roc_auc=tm.get("roc_auc"),
                cohens_kappa=tm.get("cohens_kappa"),
                confusion_matrix_json=json.dumps(tm.get("confusion_matrix")),
                roc_curves_json=json.dumps(tm.get("roc_curves")),
                training_history_json=json.dumps(history),
                notes=(
                    f"Real IGNITE NSCLC PD-L1 cohort (Zenodo 15674785) — patient-disjoint official splits "
                    f"(train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}). "
                    "TPS computed directly from pathologist cell annotations. "
                    "Separate NSCLC lung cohort — not validated for breast cancer."
                ),
            )
        )
        db.commit()
    finally:
        db.close()
    print(f"[DONE] Saved {ckpt_path} and registered real metrics!")


if __name__ == "__main__":
    main()
