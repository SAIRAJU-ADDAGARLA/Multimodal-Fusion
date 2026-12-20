"""Evaluate a trained checkpoint on a held-out patient-level test split and store real metrics in SQLite."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database.connection import Base, SessionLocal, engine  # noqa: E402
from app.models.db_models import ModelMetricRecord  # noqa: E402
from ml.classifiers.models import HEOnlyBaselineModel, MultimodalHistopathologyModel, TaskConfig  # noqa: E402
from ml.datasets.paired_dataset import get_paired_dataset_class  # noqa: E402
from ml.training.trainer import evaluate_loader  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint on held-out test CSV.")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--test-csv", required=True, type=str)
    parser.add_argument("--history-json", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    meta = ckpt.get("metadata", {})
    is_mm = bool(meta.get("multimodal", True))
    task_cfg = TaskConfig.from_dict(meta.get("task_config"))
    backbone = str(meta.get("backbone", "resnet50"))
    embed_dim = int(meta.get("embed_dim", 256))

    if is_mm:
        model = MultimodalHistopathologyModel(
            backbone=backbone, embed_dim=embed_dim, pretrained=False, task_config=task_cfg
        ).to(device)
    else:
        model = HEOnlyBaselineModel(
            backbone=backbone, embed_dim=embed_dim, pretrained=False, task_config=task_cfg
        ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    df_test = pd.read_csv(args.test_csv)
    DatasetCls, _ = get_paired_dataset_class()
    ds = DatasetCls(df_test, root_dir=Path(args.test_csv).parent, augment=False, require_ihc=is_mm)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    results = evaluate_loader(model, loader, device=device, multimodal=is_mm)
    print(json.dumps(results, indent=2))

    # Persist real metrics into SQLite
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        history_str = None
        if args.history_json and Path(args.history_json).is_file():
            history_str = Path(args.history_json).read_text(encoding="utf-8")

        align = results.get("alignment") or {}
        for task_name, tm in results.get("metrics", {}).items():
            rec = ModelMetricRecord(
                model_id=f"eval_{uuid.uuid4().hex[:10]}",
                model_name=str(meta.get("model_name", "trained_model")),
                model_version=str(meta.get("model_version", "v1.0.0")),
                task=task_name,
                dataset_name=str(meta.get("dataset_name", "held_out_test")),
                split="test",
                is_verified_real=True,
                balanced_accuracy=tm.get("balanced_accuracy"),
                precision_score=tm.get("precision_macro"),
                recall_score=tm.get("recall_macro"),
                f1_score=tm.get("f1_macro"),
                roc_auc=tm.get("roc_auc"),
                cohens_kappa=tm.get("cohens_kappa"),
                fusion_r2=align.get("embedding_r2"),
                cosine_similarity=align.get("cosine_similarity_mean"),
                confusion_matrix_json=json.dumps(tm.get("confusion_matrix")),
                roc_curves_json=json.dumps(tm.get("roc_curves")),
                training_history_json=history_str,
                notes=f"Evaluated on {tm.get('n_samples', 0)} held-out test samples from {Path(args.test_csv).name}.",
            )
            db.add(rec)
        db.commit()
        print("[OK] Saved verified held-out evaluation metrics to SQLite.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
