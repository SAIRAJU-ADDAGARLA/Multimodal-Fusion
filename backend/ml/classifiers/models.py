"""Complete H&E-only baseline and Multimodal H&E + IHC classification models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ml.feature_extraction.encoders import HistopathologyEncoder
from ml.fusion.cross_attention import MultimodalCrossAttentionFusion


@dataclass
class TaskConfig:
    """Configurable label spaces matching the selected dataset (never hardcode one universal scheme)."""

    cancer_grade_classes: list[str] = field(default_factory=lambda: ["Grade 1", "Grade 2", "Grade 3"])
    her2_classes: list[str] = field(default_factory=lambda: ["Negative (0/1+)", "Equivocal (2+)", "Positive (3+)"])
    ki67_classes: list[str] = field(default_factory=lambda: ["Low", "High"])
    pdl1_classes: list[str] = field(default_factory=lambda: ["Negative", "Positive"])

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "cancer_grade": list(self.cancer_grade_classes),
            "her2": list(self.her2_classes),
            "ki67": list(self.ki67_classes),
            "pdl1": list(self.pdl1_classes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[str]] | None) -> "TaskConfig":
        if not data:
            return cls()
        defaults = cls()
        return cls(
            cancer_grade_classes=list(data.get("cancer_grade", defaults.cancer_grade_classes)),
            her2_classes=list(data.get("her2", defaults.her2_classes)),
            ki67_classes=list(data.get("ki67", defaults.ki67_classes)),
            pdl1_classes=list(data.get("pdl1", defaults.pdl1_classes)),
        )


def _make_head(embed_dim: int, num_classes: int, dropout: float = 0.2) -> nn.Module:
    return nn.Sequential(
        nn.Linear(embed_dim, embed_dim // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(embed_dim // 2, num_classes),
    )


class HEOnlyBaselineModel(nn.Module):
    """Single-modality H&E baseline model for fair comparison against multimodal fusion."""

    def __init__(
        self,
        backbone: str = "resnet50",
        embed_dim: int = 256,
        pretrained: bool = True,
        task_config: TaskConfig | None = None,
    ) -> None:
        super().__init__()
        self.task_config = task_config or TaskConfig()
        self.backbone_name = backbone.lower()
        self.embed_dim = embed_dim
        self.encoder = HistopathologyEncoder(backbone=backbone, embed_dim=embed_dim, pretrained=pretrained)
        self.attn_pool = nn.Sequential(nn.Linear(embed_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.cancer_grade_head = _make_head(embed_dim, len(self.task_config.cancer_grade_classes))
        self.her2_head = _make_head(embed_dim, len(self.task_config.her2_classes))
        self.ki67_head = _make_head(embed_dim, len(self.task_config.ki67_classes))
        self.pdl1_head = _make_head(embed_dim, len(self.task_config.pdl1_classes))

    def forward(self, he: torch.Tensor) -> dict[str, Any]:
        emb = self.encoder(he)
        if emb.dim() == 2:
            pooled = emb
            patch_weights = torch.ones((emb.shape[0], 1), device=emb.device)
        else:
            scores = self.attn_pool(emb).squeeze(-1)
            patch_weights = torch.softmax(scores, dim=-1)
            pooled = torch.sum(emb * patch_weights.unsqueeze(-1), dim=1)

        return {
            "logits": {
                "cancer_grade": self.cancer_grade_head(pooled),
                "her2": self.her2_head(pooled),
                "ki67": self.ki67_head(pooled),
                "pdl1": self.pdl1_head(pooled),
            },
            "embeddings": {"he_pooled": pooled, "fused": pooled},
            "patch_importance": patch_weights,
        }


class MultimodalHistopathologyModel(nn.Module):
    """Independent H&E + IHC ResNet50 encoders fused with Cross-Attention Transformer."""

    def __init__(
        self,
        backbone: str = "resnet50",
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        pretrained: bool = True,
        task_config: TaskConfig | None = None,
    ) -> None:
        super().__init__()
        self.task_config = task_config or TaskConfig()
        self.backbone_name = backbone.lower()
        self.embed_dim = embed_dim
        self.he_encoder = HistopathologyEncoder(backbone=backbone, embed_dim=embed_dim, pretrained=pretrained)
        self.ihc_encoder = HistopathologyEncoder(backbone=backbone, embed_dim=embed_dim, pretrained=pretrained)
        self.fusion = MultimodalCrossAttentionFusion(
            embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers
        )
        self.cancer_grade_head = _make_head(embed_dim, len(self.task_config.cancer_grade_classes))
        self.her2_head = _make_head(embed_dim, len(self.task_config.her2_classes))
        self.ki67_head = _make_head(embed_dim, len(self.task_config.ki67_classes))
        self.pdl1_head = _make_head(embed_dim, len(self.task_config.pdl1_classes))

    def forward(
        self,
        he: torch.Tensor,
        ihc: torch.Tensor | None,
        return_attention: bool = True,
    ) -> dict[str, Any]:
        # Explicit modality validation: never silently fake missing IHC as multimodal fusion
        if ihc is None:
            raise ValueError(
                "IHC tensor is required for MultimodalHistopathologyModel inference. "
                "Use HEOnlyBaselineModel explicitly when IHC is unavailable."
            )

        he_emb = self.he_encoder(he)
        ihc_emb = self.ihc_encoder(ihc)
        fused, aux = self.fusion(he_emb, ihc_emb, return_attention=return_attention)

        return {
            "logits": {
                "cancer_grade": self.cancer_grade_head(fused),
                "her2": self.her2_head(fused),
                "ki67": self.ki67_head(fused),
                "pdl1": self.pdl1_head(fused),
            },
            "embeddings": {
                "he_pooled": aux["he_pooled"],
                "ihc_pooled": aux["ihc_pooled"],
                "fused": fused,
            },
            "attention": {
                "he_to_ihc": aux["he_to_ihc_attn"],
                "ihc_to_he": aux["ihc_to_he_attn"],
                "patch_importance": aux["patch_importance"],
            },
            "cosine_similarity": aux["cosine_similarity"],
        }


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
) -> Path:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "metadata": metadata,
        "epoch": epoch,
        "is_trained": True,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = dict(ckpt.get("metadata", {}))
    meta["is_trained"] = bool(ckpt.get("is_trained", False))
    meta["epoch"] = int(ckpt.get("epoch", 0))
    return meta


def discover_checkpoints(models_dir: str | Path) -> list[dict[str, Any]]:
    """Inspect models/ directory for genuine saved `.pt`/`.pth` checkpoints."""
    root = Path(models_dir)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for f in sorted(root.glob("*.pt")) + sorted(root.glob("*.pth")):
        entry: dict[str, Any] = {
            "filename": f.name,
            "path": str(f),
            "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
            "is_trained": False,
        }
        try:
            entry.update(load_checkpoint_metadata(f))
        except Exception as exc:
            entry["error"] = f"Could not inspect checkpoint: {exc}"
        found.append(entry)
    return found
