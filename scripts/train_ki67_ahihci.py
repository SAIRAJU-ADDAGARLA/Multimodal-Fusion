"""Train a real Breast Cancer Ki-67 proliferation classifier on Zenodo 21487212 (AHIHCI).

Dataset: Breast Cancer Histology and Immunohistochemistry Image Dataset (CC BY-NC 4.0)
  - 11 real breast cancer patients with 4096x3286 Ki-67 IHC images + structured JSON metadata.
  - Binary cutoff follows IKWG Breast Cancer Ki-67 Working Group convention:
      Low (<30%)  : 6 patients (15%, 15%, 18%, 19%, 20%, 22%)
      High (>=30%): 5 patients (40%, 44%, 51%, 76%, 80%)
  - Strict patient-level split (`case_id`) so ZERO patches from the same patient cross train/val/test.
  - Honest scientific caveat: Small cohort (n=11 patients) — treat metrics as preliminary pilot results.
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
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database.connection import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import ModelMetricRecord  # noqa: E402
from ml.classifiers.models import HEOnlyBaselineModel, TaskConfig, save_checkpoint  # noqa: E402
from ml.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ml.preprocessing.patch_extractor import extract_patches  # noqa: E402

CLASSES = ["Low (<30%)", "High (>=30%)"]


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
    parser = argparse.ArgumentParser(description="Train real pilot Ki-67 classifier on AHIHCI Zenodo 21487212.")
    parser.add_argument("--root", type=str, default=str(ROOT / "data" / "raw" / "AHIHCI_KI67" / "extracted"))
    parser.add_argument("--cutoff", type=float, default=30.0)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--max-patches-per-img", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=str, default="v1.0.0")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.root).resolve()
    patch_root = ROOT / "data" / "processed" / "ahihci_ki67_patches"
    patch_root.mkdir(parents=True, exist_ok=True)

    # Read case-level JSON metadata
    cases: dict[str, dict] = {}
    for jp in sorted(root.rglob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        ki = d.get("diagnostic_assessment", {}).get("Ki-67", {})
        pct = ki.get("positive_cell_percentage")
        if pct is None:
            continue
        cases[jp.stem] = {
            "patient_id": jp.stem,
            "ki67_pct": float(pct),
            "ki67_label": "High (>=30%)" if float(pct) >= args.cutoff else "Low (<30%)",
        }

    # Stratified patient-level split ensuring BOTH classes exist in train, val, and test!
    low_pts = sorted([k for k, v in cases.items() if v["ki67_label"] == "Low (<30%)"])
    high_pts = sorted([k for k, v in cases.items() if v["ki67_label"] == "High (>=30%)"])
    rng = random.Random(args.seed)
    rng.shuffle(low_pts)
    rng.shuffle(high_pts)

    # 6 low -> 4 train / 1 val / 1 test; 5 high -> 3 train / 1 val / 1 test (strictly disjoint!)
    test_pts = {low_pts[0], high_pts[0]}
    val_pts = {low_pts[1], high_pts[1]}
    train_pts = set(low_pts[2:] + high_pts[2:])
    assert train_pts.isdisjoint(val_pts) and train_pts.isdisjoint(test_pts) and val_pts.isdisjoint(test_pts)
    print(f"[INFO] Patient-disjoint split -> train={sorted(train_pts)} | val={sorted(val_pts)} | test={sorted(test_pts)}")

    rows: list[dict[str, str]] = []
    for img_p in sorted(root.rglob("*.jpg")):
        if "KI67" not in img_p.name.upper():
            continue
        cid = img_p.name.split("_")[0]
        if cid not in cases:
            continue
        split = "train" if cid in train_pts else ("validation" if cid in val_pts else "test")
        case_patch_dir = patch_root / img_p.stem
        if case_patch_dir.is_dir() and list(case_patch_dir.glob("*.png")):
            pfiles = sorted(case_patch_dir.glob("*.png"))
        else:
            rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
            pmeta = extract_patches(
                rgb,
                output_dir=case_patch_dir,
                modality="IHC",
                patch_size=args.patch_size,
                stride=args.patch_size,
                tissue_threshold=0.20,
                max_patches=args.max_patches_per_img,
                patient_id=cid,
            )
            pfiles = [Path(pm["path"]) for pm in pmeta]

        for pf in pfiles:
            rows.append(
                {
                    "patient_id": cid,
                    "sample_id": pf.stem,
                    "split": split,
                    "ihc_path": str(pf),
                    "ki67_pct": str(cases[cid]["ki67_pct"]),
                    "ki67": cases[cid]["ki67_label"],
                }
            )

    df = pd.DataFrame(rows)
    manifest_out = ROOT / "data" / "raw" / "manifest_ahihci_ki67.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["patient_id", "sample_id", "split", "ihc_path", "ki67_pct", "ki67"])
        w.writeheader()
        w.writerows(rows)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "validation"].reset_index(drop=True)
    df_te = df[df["split"] == "test"].reset_index(drop=True)
    print(f"[INFO] Patch counts -> train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}")
    print(f"[INFO] Train dist: {df_tr['ki67'].value_counts().to_dict()} | Test dist: {df_te['ki67'].value_counts().to_dict()}")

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

    print("[STEP 1/3] Extracting frozen ImageNet ResNet50 features from Ki-67 patches...")
    x_tr = extract_features(df_tr["ihc_path"].tolist(), trunk, pool, tfm, device)
    x_va = extract_features(df_va["ihc_path"].tolist(), trunk, pool, tfm, device)
    x_te = extract_features(df_te["ihc_path"].tolist(), trunk, pool, tfm, device)

    lmap = {c: i for i, c in enumerate(CLASSES)}
    y_tr = np.array([lmap[v] for v in df_tr["ki67"]], dtype=np.int64)
    y_va = np.array([lmap[v] for v in df_va["ki67"]], dtype=np.int64)
    y_te = np.array([lmap[v] for v in df_te["ki67"]], dtype=np.int64)

    cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    task_cfg = TaskConfig(ki67_classes=CLASSES)
    model = HEOnlyBaselineModel(backbone="resnet50", embed_dim=args.embed_dim, pretrained=True, task_config=task_cfg).to(device)
    for p in model.encoder.features.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=args.batch_size, shuffle=True)
    xva_t, yva_t = torch.tensor(x_va, device=device), torch.tensor(y_va, device=device)

    best_loss, best_state, no_imp = float("inf"), None, 0
    history: list[dict] = []
    print("[STEP 2/3] Training pilot Ki-67 classifier...")
    for ep in range(1, args.epochs + 1):
        model.train()
        ls, nb = 0.0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model.ki67_head(model.encoder.projector(bx)), by)
            loss.backward()
            opt.step()
            ls += float(loss.item())
            nb += 1
        sch.step()
        model.eval()
        with torch.no_grad():
            vl = model.ki67_head(model.encoder.projector(xva_t))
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
        te_prob = torch.softmax(model.ki67_head(model.encoder.projector(torch.tensor(x_te, device=device))), dim=-1).cpu().numpy()
    tm = compute_classification_metrics(y_te, te_prob, CLASSES)
    print(f"[KI-67 TEST] Balanced Acc={tm['balanced_accuracy']:.4f} | F1={tm['f1_macro']:.4f} | AUC={tm['roc_auc']} | Kappa={tm['cohens_kappa']}")

    raw_0 = tfm(Image.open(df_te.iloc[0]["ihc_path"]).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_raw = torch.softmax(model(raw_0)["logits"]["ki67"], dim=-1).cpu().numpy()[0]
    print(f"[EQUIVALENCE CHECK] Max prob diff: {float(np.max(np.abs(prob_raw - te_prob[0]))):.6f}")

    ckpt_path = ROOT / "models" / f"ki67_ihc_resnet50_{args.version}.pt"
    meta = {
        "model_name": "ki67_ihc_resnet50",
        "model_version": args.version,
        "dataset_name": "AHIHCI Breast Ki-67 (Pilot n=11 pts)",
        "multimodal": False,
        "input_modality": "IHC",
        "backbone": "resnet50",
        "embed_dim": args.embed_dim,
        "trained_tasks": ["ki67"],
        "task_config": task_cfg.to_dict(),
        "best_val_loss": round(best_loss, 5),
        "val_metrics": {"ki67": tm},
    }
    save_checkpoint(model, ckpt_path, metadata=meta, epoch=len(history))
    (ROOT / "models" / f"ki67_eval_{args.version}.json").write_text(
        json.dumps({"metadata": meta, "results": {"metrics": {"ki67": tm}}, "history": history}, indent=2),
        encoding="utf-8",
    )

    print("[STEP 3/3] Registering real pilot Ki-67 metrics in SQLite...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        db.query(ModelMetricRecord).filter(
            ModelMetricRecord.model_name == "ki67_ihc_resnet50",
            ModelMetricRecord.model_version == args.version,
            ModelMetricRecord.task == "ki67",
        ).delete()
        db.add(
            ModelMetricRecord(
                model_id=f"eval_{uuid.uuid4().hex[:10]}",
                model_name="ki67_ihc_resnet50",
                model_version=args.version,
                task="ki67",
                dataset_name="AHIHCI Breast Ki-67 (Pilot n=11 pts)",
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
                    f"Real AHIHCI Breast Cancer Ki-67 dataset (Zenodo 21487212, CC BY-NC 4.0) — "
                    f"strict patient-disjoint split (train={len(train_pts)} pts/{len(df_tr)} patches, "
                    f"val={len(val_pts)} pts/{len(df_va)} patches, test={len(test_pts)} pts/{len(df_te)} patches). "
                    "IKWG 30% cutoff (Low <30% vs High >=30%). Preliminary pilot cohort (n=11 patients)."
                ),
            )
        )
        db.commit()
    finally:
        db.close()
    print(f"[DONE] Saved {ckpt_path} and registered real pilot Ki-67 metrics!")


if __name__ == "__main__":
    main()
