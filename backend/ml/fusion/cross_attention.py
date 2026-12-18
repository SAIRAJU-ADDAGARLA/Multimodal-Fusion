"""Bidirectional Cross-Attention Transformer for patch-level H&E + IHC multimodal fusion."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    """Single cross-attention layer with residual connections, LayerNorm, and FFN."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, query: torch.Tensor, key_value: torch.Tensor, need_weights: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        q_n = self.norm_q(query)
        kv_n = self.norm_kv(key_value)
        attn_out, attn_weights = self.attn(
            q_n, kv_n, kv_n, need_weights=need_weights, average_attn_weights=True
        )
        x = query + attn_out
        x = x + self.ffn(self.norm_ffn(x))
        return x, attn_weights


class MultimodalCrossAttentionFusion(nn.Module):
    """Fuses sequences of H&E and IHC patch embeddings via bidirectional cross-attention.

    Returns:
      - `fused`: slide/sample-level fused embedding `(B, embed_dim)`
      - `aux`: dict containing `he_pooled`, `ihc_pooled`, `he_to_ihc_attn`, `ihc_to_he_attn`,
        `cosine_similarity`, and `patch_importance`.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.he_to_ihc_layers = nn.ModuleList(
            [CrossAttentionBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.ihc_to_he_layers = nn.ModuleList(
            [CrossAttentionBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        he_emb: torch.Tensor,
        ihc_emb: torch.Tensor,
        return_attention: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if he_emb.dim() == 2:
            he_seq = he_emb.unsqueeze(1)
        else:
            he_seq = he_emb
        if ihc_emb.dim() == 2:
            ihc_seq = ihc_emb.unsqueeze(1)
        else:
            ihc_seq = ihc_emb

        he_ctx = he_seq
        ihc_ctx = ihc_seq
        last_he_to_ihc = None
        last_ihc_to_he = None

        for he_layer, ihc_layer in zip(self.he_to_ihc_layers, self.ihc_to_he_layers):
            next_he, last_he_to_ihc = he_layer(he_ctx, ihc_ctx, need_weights=return_attention)
            next_ihc, last_ihc_to_he = ihc_layer(ihc_ctx, he_ctx, need_weights=return_attention)
            he_ctx, ihc_ctx = next_he, next_ihc

        he_pooled = he_ctx.mean(dim=1)
        ihc_pooled = ihc_ctx.mean(dim=1)

        # Gated residual fusion
        gate_w = self.gate(torch.cat([he_pooled, ihc_pooled], dim=-1))
        fused = self.output_norm(gate_w * he_pooled + (1.0 - gate_w) * ihc_pooled)

        # Alignment diagnostics between raw pooled modality embeddings
        raw_he_pooled = he_seq.mean(dim=1)
        raw_ihc_pooled = ihc_seq.mean(dim=1)
        cos_sim = F.cosine_similarity(raw_he_pooled, raw_ihc_pooled, dim=-1)

        patch_importance = None
        if last_he_to_ihc is not None:
            # Importance of each H&E patch based on cross-attention energy
            patch_importance = last_he_to_ihc.mean(dim=-1)  # (B, N_he)

        return fused, {
            "he_pooled": raw_he_pooled,
            "ihc_pooled": raw_ihc_pooled,
            "he_fused_seq": he_ctx,
            "ihc_fused_seq": ihc_ctx,
            "he_to_ihc_attn": last_he_to_ihc,
            "ihc_to_he_attn": last_ihc_to_he,
            "cosine_similarity": cos_sim,
            "patch_importance": patch_importance,
        }
