"""Reproducible PyTorch training loop with early stopping, class weighting, and checkpointing."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.classifiers.models import save_checkpoint
from ml.evaluation.metrics import compute_classification_metrics, compute_fusion_alignment_metrics


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5
    primary_task: str = "cancer_grade"
    device: str = "auto"
    seed: int = 42
    checkpoint_path: str = "models/model_best.pt"
    history_path: str = "models/training_history.json"
    model_name: str = "multimodal_cross_attention"
    model_version: str = "v1.0.0"
    dataset_name: str = "unspecified"
    multimodal: bool = True
    alignment_loss_weight: float = 0.2


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    class_weights: dict[str, torch.Tensor] | None = None,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train H&E-only or Multimodal model cleanly with multi-task loss ignoring missing labels."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)

    tasks = ("cancer_grade", "her2", "ki67", "pdl1")
    criteria: dict[str, nn.CrossEntropyLoss] = {}
    for t in tasks:
        w = class_weights.get(t).to(device) if (class_weights and t in class_weights) else None
        criteria[t] = nn.CrossEntropyLoss(weight=w, ignore_index=-100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))

    start_epoch = 0
    if resume_from and Path(resume_from).is_file():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(start_epoch + 1, config.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            optimizer.zero_grad()
            he = batch["he"].to(device)
            labels = {t: batch["labels"][t].to(device) for t in tasks}

            if config.multimodal:
                ihc = batch["ihc"].to(device)
                outputs = model(he, ihc)
            else:
                outputs = model(he)

            loss = torch.tensor(0.0, device=device)
            active_tasks = 0
            for t in tasks:
                if torch.any(labels[t] != -100):
                    loss = loss + criteria[t](outputs["logits"][t], labels[t])
                    active_tasks += 1

            if config.multimodal and config.alignment_loss_weight > 0 and "cosine_similarity" in outputs:
                align_loss = (1.0 - outputs["cosine_similarity"]).mean()
                loss = loss + config.alignment_loss_weight * align_loss

            if active_tasks > 0 or (config.multimodal and config.alignment_loss_weight > 0):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                train_loss_sum += float(loss.item())
                train_batches += 1

        scheduler.step()
        train_loss = train_loss_sum / max(1, train_batches)

        # Validation
        val_stats = evaluate_loader(model, val_loader, device, criteria, tasks, config.multimodal)
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_stats["loss"], 5),
            "val_balanced_accuracy": val_stats.get("primary_balanced_accuracy"),
            "val_cosine_similarity": val_stats.get("cosine_similarity"),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(epoch_record)

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            epochs_no_improve = 0
            save_checkpoint(
                model,
                config.checkpoint_path,
                metadata={
                    "model_name": config.model_name,
                    "model_version": config.model_version,
                    "dataset_name": config.dataset_name,
                    "multimodal": config.multimodal,
                    "backbone": getattr(model, "backbone_name", "resnet50"),
                    "embed_dim": int(getattr(model, "embed_dim", 256)),
                    "task_config": model.task_config.to_dict(),
                    "best_val_loss": round(best_val_loss, 5),
                    "val_metrics": val_stats.get("metrics", {}),
                    "alignment": val_stats.get("alignment"),
                },
                optimizer=optimizer,
                epoch=epoch,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                break

    hist_path = Path(config.history_path)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "best_val_loss": round(best_val_loss, 5),
        "epochs_completed": len(history),
        "history": history,
        "checkpoint_path": str(config.checkpoint_path),
        "device": str(device),
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criteria: dict[str, nn.CrossEntropyLoss] | None = None,
    tasks: tuple[str, ...] = ("cancer_grade", "her2", "ki67", "pdl1"),
    multimodal: bool = True,
) -> dict[str, Any]:
    model.eval()
    if criteria is None:
        criteria = {t: nn.CrossEntropyLoss(ignore_index=-100) for t in tasks}

    loss_sum = 0.0
    batches = 0
    all_true: dict[str, list[int]] = {t: [] for t in tasks}
    all_prob: dict[str, list[np.ndarray]] = {t: [] for t in tasks}
    he_embs: list[np.ndarray] = []
    ihc_embs: list[np.ndarray] = []

    for batch in loader:
        he = batch["he"].to(device)
        labels = {t: batch["labels"][t].to(device) for t in tasks}
        outputs = model(he, batch["ihc"].to(device)) if multimodal else model(he)

        batch_loss = torch.tensor(0.0, device=device)
        for t in tasks:
            mask = labels[t] != -100
            if torch.any(mask):
                batch_loss = batch_loss + criteria[t](outputs["logits"][t], labels[t])
                probs = torch.softmax(outputs["logits"][t][mask], dim=-1).cpu().numpy()
                all_prob[t].extend(list(probs))
                all_true[t].extend(labels[t][mask].cpu().numpy().tolist())

        if multimodal:
            he_embs.append(outputs["embeddings"]["he_pooled"].cpu().numpy())
            ihc_embs.append(outputs["embeddings"]["ihc_pooled"].cpu().numpy())

        loss_sum += float(batch_loss.item())
        batches += 1

    metrics: dict[str, Any] = {}
    task_map = model.task_config.to_dict() if hasattr(model, "task_config") else {}
    for t in tasks:
        if all_true[t]:
            metrics[t] = compute_classification_metrics(
                all_true[t], all_prob[t], class_names=task_map.get(t)
            )

    alignment = None
    if multimodal and he_embs and ihc_embs:
        alignment = compute_fusion_alignment_metrics(np.vstack(he_embs), np.vstack(ihc_embs))

    return {
        "loss": loss_sum / max(1, batches),
        "metrics": metrics,
        "alignment": alignment,
        "cosine_similarity": alignment["cosine_similarity_mean"] if alignment else None,
        "primary_balanced_accuracy": metrics["cancer_grade"]["balanced_accuracy"]
        if "cancer_grade" in metrics
        else None,
    }
