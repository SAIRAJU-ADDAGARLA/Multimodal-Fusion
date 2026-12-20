"""CLI training script for both local CPU smoke tests and Google Colab GPU training.

Usage examples:
  1. Real dataset training (multimodal):
     python scripts/train_local_or_colab.py --manifest data/raw/manifest.csv --mode multimodal --epochs 20

  2. Real dataset training (H&E-only baseline):
     python scripts/train_local_or_colab.py --manifest data/raw/manifest.csv --mode he_only --epochs 20

  3. Verify pipeline wiring only (no checkpoint saved as trained medical model):
     python scripts/train_local_or_colab.py --verify-architecture
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from ml.classifiers.models import HEOnlyBaselineModel, MultimodalHistopathologyModel, TaskConfig  # noqa: E402
from ml.datasets.paired_dataset import (  # noqa: E402
    get_paired_dataset_class,
    split_manifest_by_patient,
    verify_manifest,
)
from ml.training.trainer import TrainConfig, train_model  # noqa: E402


def verify_architecture(backbone: str) -> None:
    print(f"[CHECK] Verifying PyTorch architecture wiring (backbone={backbone}, pretrained=False)...")
    task_cfg = TaskConfig()
    he = torch.randn(2, 3, 3, 224, 224)
    ihc = torch.randn(2, 3, 3, 224, 224)

    baseline = HEOnlyBaselineModel(backbone=backbone, pretrained=False, task_config=task_cfg)
    out_b = baseline(he)
    print(f"[OK] H&E-only baseline logits shape: {tuple(out_b['logits']['cancer_grade'].shape)}")

    mm = MultimodalHistopathologyModel(backbone=backbone, pretrained=False, task_config=task_cfg)
    out_m = mm(he, ihc, return_attention=True)
    print(f"[OK] Multimodal cancer_grade logits shape: {tuple(out_m['logits']['cancer_grade'].shape)}")
    print(f"[OK] Multimodal HER2 logits shape:         {tuple(out_m['logits']['her2'].shape)}")
    print(f"[OK] Multimodal Ki-67 logits shape:         {tuple(out_m['logits']['ki67'].shape)}")
    print(f"[OK] Multimodal PD-L1 logits shape:         {tuple(out_m['logits']['pdl1'].shape)}")
    print(f"[OK] Cross-attention map shape:             {tuple(out_m['attention']['he_to_ihc'].shape)}")
    print("[NOTE] Architecture check only — no weights were trained or saved.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train H&E-only or Multimodal Histopathology models.")
    parser.add_argument("--manifest", type=str, help="Path to CSV manifest with patient_id,sample_id,he_path[,ihc_path,...]")
    parser.add_argument("--mode", choices=["multimodal", "he_only"], default="multimodal")
    parser.add_argument("--backbone", choices=["resnet50", "vit_b_16"], default="resnet50")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true", help="Load ImageNet pretrained weights")
    parser.add_argument("--dataset-name", type=str, default="custom_paired_dataset")
    parser.add_argument("--version", type=str, default="v1.0.0")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "models"))
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--verify-architecture", action="store_true")
    args = parser.parse_args()

    if args.verify_architecture:
        verify_architecture(args.backbone)
        return

    if not args.manifest:
        parser.error("--manifest is required unless --verify-architecture is set.")

    report = verify_manifest(args.manifest)
    print(json.dumps(report.to_dict(), indent=2))
    if not report.valid:
        raise SystemExit("Manifest verification failed. Fix errors above before training.")
    if args.mode == "multimodal" and report.paired_rows == 0:
        raise SystemExit("Multimodal training requires paired H&E and IHC rows in the manifest.")

    df = pd.read_csv(args.manifest)
    if args.mode == "multimodal":
        df = df[df["ihc_path"].notna()].reset_index(drop=True)

    # Preserve official dataset train/test split when provided (e.g., BCI), while splitting train->val cleanly
    if "split" in df.columns and set(df["split"].dropna().astype(str).str.lower()).issuperset({"train", "test"}):
        df_train_all = df[df["split"].astype(str).str.lower() == "train"].reset_index(drop=True)
        test_df = df[df["split"].astype(str).str.lower() == "test"].reset_index(drop=True)
        train_df, val_df, extra_df = split_manifest_by_patient(df_train_all, val_size=0.15, test_size=0.01, seed=args.seed)
        train_df = pd.concat([train_df, extra_df], ignore_index=True)
        print(f"[INFO] Using official `split` column: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    else:
        train_df, val_df, test_df = split_manifest_by_patient(df, seed=args.seed)

    # Automatically build deterministic label maps from manifest string values (e.g., HER2: 0, 1+, 2+, 3+)
    label_maps: dict[str, dict[str, int]] = {}
    task_cfg = TaskConfig()
    for col, attr in (
        ("cancer_grade", "cancer_grade_classes"),
        ("her2", "her2_classes"),
        ("ki67", "ki67_classes"),
        ("pdl1", "pdl1_classes"),
    ):
        if col in df.columns:
            uniq = sorted(df[col].dropna().astype(str).str.strip().unique().tolist())
            uniq = [u for u in uniq if u != ""]
            if uniq:
                label_maps[col] = {label: i for i, label in enumerate(uniq)}
                setattr(task_cfg, attr, uniq)
                print(f"[INFO] Detected {col} classes: {uniq}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / f"{args.mode}_split_train.csv", index=False)
    val_df.to_csv(out_dir / f"{args.mode}_split_val.csv", index=False)
    test_df.to_csv(out_dir / f"{args.mode}_split_test.csv", index=False)
    (out_dir / f"{args.mode}_label_maps_{args.version}.json").write_text(json.dumps(label_maps, indent=2), encoding="utf-8")

    DatasetCls, _ = get_paired_dataset_class()
    root_dir = Path(args.manifest).parent
    is_mm = args.mode == "multimodal"

    train_ds = DatasetCls(train_df, root_dir=root_dir, augment=True, label_maps=label_maps, require_ihc=is_mm)
    val_ds = DatasetCls(val_df, root_dir=root_dir, augment=False, label_maps=label_maps, require_ihc=is_mm)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    if is_mm:
        model = MultimodalHistopathologyModel(backbone=args.backbone, pretrained=args.pretrained, task_config=task_cfg)
        ckpt_name = f"multimodal_{args.backbone}_{args.version}.pt"
    else:
        model = HEOnlyBaselineModel(backbone=args.backbone, pretrained=args.pretrained, task_config=task_cfg)
        ckpt_name = f"he_only_{args.backbone}_{args.version}.pt"

    cfg = TrainConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        checkpoint_path=str(out_dir / ckpt_name),
        history_path=str(out_dir / f"{args.mode}_history_{args.version}.json"),
        model_name=f"{args.mode}_{args.backbone}",
        model_version=args.version,
        dataset_name=args.dataset_name,
        multimodal=is_mm,
    )
    summary = train_model(model, train_loader, val_loader, cfg, resume_from=args.resume)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
