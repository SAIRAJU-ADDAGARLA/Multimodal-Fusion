"""Train a real Breast Cancer Grade 1-3 H&E classifier on Zenodo 834910 (Agios Pavlos IDC).

Dataset: Dimitropoulos et al., PLOS ONE 2017 (CC BY 4.0) — 300 real H&E images (Grade_1: 107,
Grade_2: 102, Grade_3: 91).
Note: Public filenames are acquisition timestamps without patient IDs; stratified split is
used and documented honestly.
"""

from __future__ import annotations

import argparse
import csv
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
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database.connection import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import ModelMetricRecord  # noqa: E402
from ml.classifiers.models import HEOnlyBaselineModel, TaskConfig, save_checkpoint  # noqa: E402
from ml.evaluation.metrics import compute_classification_metrics  # noqa: E402

CLASSES = ["Grade 1", "Grade 2", "Grade 3"]
FOLDER_MAP = {"Grade_1": "Grade 1", "Grade_2": "Grade 2", "Grade_3": "Grade 3"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def extract_features(paths: list[str], trunk: nn.Module, pool: nn.Module, tfm, device: torch.device, bs: int = 16) -> np.ndarray:
    feats = np.zeros((len(paths), 2048), dtype=np.float32)
    for s in range(0, len(paths), bs):
        e = min(s + bs, len(paths))
        imgs = [tfm(Image.open(p).convert("RGB")) for p in paths[s:e]]
        feats[s:e] = pool(trunk(torch.stack(imgs, dim=0).to(device))).flatten(1).cpu().numpy()
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real Breast Cancer Grade 1-3 H&E classifier.")
    parser.add_argument("--root", type=str, default=str(ROOT / "data" / "raw" / "AGIOS_GRADE" / "extracted"))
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
    root = Path(args.root).resolve()

    rows = []
    for folder, label in FOLDER_MAP.items():
        d = root / folder
        if not d.is_dir():
            continue
        for img in sorted(d.iterdir()):
            if img.is_file() and img.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                rows.append({"patient_id": img.stem, "sample_id": img.stem, "he_path": str(img), "cancer_grade": label})

    df = pd.DataFrame(rows)
    manifest_out = ROOT / "data" / "raw" / "manifest_agios_grade.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["patient_id", "sample_id", "he_path", "cancer_grade"])
        w.writeheader()
        w.writerows(rows)

    print(f"[INFO] Loaded {len(df)} Grade 1-3 images: {df['cancer_grade'].value_counts().sort_index().to_dict()}")
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    trval_i, te_i = next(sss1.split(df, df["cancer_grade"]))
    df_trval = df.iloc[trval_i].reset_index(drop=True)
    df_te = df.iloc[te_i].reset_index(drop=True)

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=args.seed + 1)
    tr_i, va_i = next(sss2.split(df_trval, df_trval["cancer_grade"]))
    df_tr = df_trval.iloc[tr_i].reset_index(drop=True)
    df_va = df_trval.iloc[va_i].reset_index(drop=True)
    print(f"[INFO] Stratified splits -> train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}")

    base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device).eval()
    trunk = nn.Sequential(
        base.conv1, base.bn1, base.relu, base.maxpool,
        base.layer1, base.layer2, base.layer3, base.layer4,
    ).eval()
    pool = base.avgpool.eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cache = ROOT / "data" / "processed" / f"agios_grade_resnet50_{args.version}.npz"
    if cache.is_file():
        npz = np.load(cache)
        x_tr, x_va, x_te = npz["x_tr"], npz["x_va"], npz["x_te"]
    else:
        print("[STEP 1/3] Extracting frozen ImageNet ResNet50 features...")
        x_tr = extract_features(df_tr["he_path"].tolist(), trunk, pool, tfm, device)
        x_va = extract_features(df_va["he_path"].tolist(), trunk, pool, tfm, device)
        x_te = extract_features(df_te["he_path"].tolist(), trunk, pool, tfm, device)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, x_tr=x_tr, x_va=x_va, x_te=x_te)

    lmap = {c: i for i, c in enumerate(CLASSES)}
    y_tr = np.array([lmap[v] for v in df_tr["cancer_grade"]], dtype=np.int64)
    y_va = np.array([lmap[v] for v in df_va["cancer_grade"]], dtype=np.int64)
    y_te = np.array([lmap[v] for v in df_te["cancer_grade"]], dtype=np.int64)

    cw = compute_class_weight("balanced", classes=np.arange(3), y=y_tr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    task_cfg = TaskConfig(cancer_grade_classes=CLASSES)
    model = HEOnlyBaselineModel(backbone="resnet50", embed_dim=args.embed_dim, pretrained=True, task_config=task_cfg).to(device)
    for p in model.encoder.features.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=args.batch_size, shuffle=True)
    xva_t, yva_t = torch.tensor(x_va, device=device), torch.tensor(y_va, device=device)

    best_loss, best_state, no_imp = float("inf"), None, 0
    history: list[dict] = []
    print("[STEP 2/3] Training Cancer Grade 1-3 classifier...")
    for ep in range(1, args.epochs + 1):
        model.train()
        ls, nb = 0.0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model.cancer_grade_head(model.encoder.projector(bx)), by)
            loss.backward()
            opt.step()
            ls += float(loss.item())
            nb += 1
        sch.step()
        model.eval()
        with torch.no_grad():
            vl = model.cancer_grade_head(model.encoder.projector(xva_t))
            vloss = float(crit(vl, yva_t).item())
            vm = compute_classification_metrics(y_va, torch.softmax(vl, dim=-1).cpu().numpy(), CLASSES)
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
        te_prob = torch.softmax(model.cancer_grade_head(model.encoder.projector(torch.tensor(x_te, device=device))), dim=-1).cpu().numpy()
    tm = compute_classification_metrics(y_te, te_prob, CLASSES)
    print(f"[GRADE TEST] Balanced Acc={tm['balanced_accuracy']:.4f} | F1={tm['f1_macro']:.4f} | AUC={tm['roc_auc']} | Kappa={tm['cohens_kappa']}")

    raw_0 = tfm(Image.open(df_te.iloc[0]["he_path"]).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_raw = torch.softmax(model(raw_0)["logits"]["cancer_grade"], dim=-1).cpu().numpy()[0]
    print(f"[EQUIVALENCE CHECK] Max prob diff: {float(np.max(np.abs(prob_raw - te_prob[0]))):.6f}")

    ckpt_path = ROOT / "models" / f"cancer_grade_he_resnet50_{args.version}.pt"
    meta = {
        "model_name": "cancer_grade_he_resnet50",
        "model_version": args.version,
        "dataset_name": "Agios Pavlos IDC (Grade 1-3)",
        "multimodal": False,
        "input_modality": "HE",
        "backbone": "resnet50",
        "embed_dim": args.embed_dim,
        "trained_tasks": ["cancer_grade"],
        "task_config": task_cfg.to_dict(),
        "best_val_loss": round(best_loss, 5),
        "val_metrics": {"cancer_grade": tm},
    }
    save_checkpoint(model, ckpt_path, metadata=meta, epoch=len(history))
    (ROOT / "models" / f"cancer_grade_eval_{args.version}.json").write_text(
        json.dumps({"metadata": meta, "results": {"metrics": {"cancer_grade": tm}}, "history": history}, indent=2),
        encoding="utf-8",
    )

    print("[STEP 3/3] Registering real Cancer Grade metrics in SQLite...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        db.query(ModelMetricRecord).filter(
            ModelMetricRecord.model_name == "cancer_grade_he_resnet50",
            ModelMetricRecord.model_version == args.version,
            ModelMetricRecord.task == "cancer_grade",
        ).delete()
        db.add(
            ModelMetricRecord(
                model_id=f"eval_{uuid.uuid4().hex[:10]}",
                model_name="cancer_grade_he_resnet50",
                model_version=args.version,
                task="cancer_grade",
                dataset_name="Agios Pavlos IDC (Grade 1-3)",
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
                    f"Real Agios Pavlos IDC Breast Carcinoma dataset (Zenodo 834910, CC BY 4.0) — "
                    f"train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}. "
                    "Note: public filenames lack patient IDs; stratified image-level split documented honestly."
                ),
            )
        )
        db.commit()
    finally:
        db.close()
    print(f"[DONE] Saved {ckpt_path} and registered real Cancer Grade metrics!")


if __name__ == "__main__":
    main()
