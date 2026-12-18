"""Evaluation metrics: classification, multimodal alignment (R² & cosine), and baseline comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[list[float]],
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Calculate held-out classification metrics honestly without fabricating unavailable scores."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if yt.size == 0 or yp.shape[0] != yt.size:
        raise ValueError("y_true and y_prob must be non-empty and aligned in length.")

    y_pred = np.argmax(yp, axis=1)
    num_classes = yp.shape[1]
    names = class_names if class_names and len(class_names) == num_classes else [str(i) for i in range(num_classes)]
    labels = list(range(num_classes))

    metrics: dict[str, Any] = {
        "n_samples": int(yt.size),
        "class_names": names,
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, y_pred)), 4),
        "precision_macro": round(float(precision_score(yt, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(yt, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(yt, y_pred, average="macro", zero_division=0)), 4),
        "cohens_kappa": round(float(cohen_kappa_score(yt, y_pred)), 4) if len(np.unique(yt)) > 1 else None,
        "confusion_matrix": confusion_matrix(yt, y_pred, labels=labels).tolist(),
        "roc_auc": None,
        "roc_curves": [],
    }

    unique_classes = np.unique(yt)
    if len(unique_classes) >= 2:
        try:
            if num_classes == 2:
                metrics["roc_auc"] = round(float(roc_auc_score(yt, yp[:, 1])), 4)
                fpr, tpr, _ = roc_curve(yt, yp[:, 1])
                metrics["roc_curves"].append(
                    {
                        "class_name": names[1],
                        "points": [
                            {"fpr": round(float(a), 4), "tpr": round(float(b), 4)}
                            for a, b in zip(fpr[:: max(1, len(fpr) // 30)], tpr[:: max(1, len(tpr) // 30)])
                        ],
                    }
                )
            else:
                metrics["roc_auc"] = round(
                    float(roc_auc_score(yt, yp, multi_class="ovr", average="macro", labels=labels)), 4
                )
                for c in labels:
                    if np.sum(yt == c) == 0 or np.sum(yt != c) == 0:
                        continue
                    fpr, tpr, _ = roc_curve((yt == c).astype(int), yp[:, c])
                    step = max(1, len(fpr) // 30)
                    metrics["roc_curves"].append(
                        {
                            "class_name": names[c],
                            "points": [
                                {"fpr": round(float(a), 4), "tpr": round(float(b), 4)}
                                for a, b in zip(fpr[::step], tpr[::step])
                            ],
                        }
                    )
        except Exception:
            metrics["roc_auc"] = None

    return metrics


def compute_fusion_alignment_metrics(
    he_embeddings: np.ndarray,
    ihc_embeddings: np.ndarray,
) -> dict[str, float]:
    """Compute cross-modal embedding correlation (R²) and mean cosine similarity."""
    a = np.asarray(he_embeddings, dtype=np.float64)
    b = np.asarray(ihc_embeddings, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] == 0:
        raise ValueError("H&E and IHC embeddings must be non-empty 2D arrays of matching shape.")

    norms_a = np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    norms_b = np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    cos_vals = np.sum((a / norms_a) * (b / norms_b), axis=1)
    mean_cos = float(np.mean(cos_vals))

    # Global flattened R² between modality embeddings (variance explained across matched vectors)
    r2 = float(r2_score(a.flatten(), b.flatten())) if a.size >= 2 else 0.0
    return {
        "cosine_similarity_mean": round(mean_cos, 4),
        "cosine_similarity_std": round(float(np.std(cos_vals)), 4),
        "embedding_r2": round(r2, 4),
        "target_cosine_met": bool(mean_cos > 0.85),
    }


def compare_baseline_vs_multimodal(
    baseline_score: float,
    multimodal_score: float,
    metric_name: str = "balanced_accuracy",
) -> dict[str, Any]:
    """Compute both percentage-point and relative improvement cleanly."""
    diff_pp = (multimodal_score - baseline_score) * 100.0
    rel_pct = ((multimodal_score - baseline_score) / max(baseline_score, 1e-9)) * 100.0
    return {
        "metric": metric_name,
        "baseline_score": round(float(baseline_score), 4),
        "multimodal_score": round(float(multimodal_score), 4),
        "improvement_percentage_points": round(float(diff_pp), 2),
        "improvement_relative_percent": round(float(rel_pct), 2),
        "target_10pct_relative_met": bool(rel_pct >= 10.0),
    }
