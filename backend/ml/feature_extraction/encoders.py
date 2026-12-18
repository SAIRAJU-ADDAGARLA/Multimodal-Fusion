"""Feature encoders (ResNet50 and Vision Transformer) for H&E and IHC patches."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class HistopathologyEncoder(nn.Module):
    """Patch feature encoder supporting ResNet50 (default) and ViT-B/16 backbones."""

    def __init__(
        self,
        backbone: str = "resnet50",
        embed_dim: int = 256,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.embed_dim = embed_dim

        if self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            # Keep convolutional trunk accessible for Grad-CAM++ on layer4
            self.features = nn.Sequential(
                net.conv1,
                net.bn1,
                net.relu,
                net.maxpool,
                net.layer1,
                net.layer2,
                net.layer3,
                net.layer4,
            )
            self.target_layer = net.layer4[-1]
            self.pool = net.avgpool
        elif self.backbone_name in ("vit", "vit_b_16"):
            weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
            net = models.vit_b_16(weights=weights)
            in_features = net.heads.head.in_features
            net.heads = nn.Identity()
            self.features = net
            self.target_layer = None
            self.pool = None
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'resnet50' or 'vit_b_16'.")

        self.projector = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input patch tensor `(B, 3, H, W)` or `(B, N, 3, H, W)`."""
        if x.dim() == 5:
            b, n, c, h, w = x.shape
            x_flat = x.view(b * n, c, h, w)
            emb_flat = self._encode_single(x_flat)
            return emb_flat.view(b, n, self.embed_dim)
        if x.dim() == 4:
            return self._encode_single(x)
        raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(x.shape)}")

    def _encode_single(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        if self.pool is not None:
            feats = self.pool(feats).flatten(1)
        return self.projector(feats)
