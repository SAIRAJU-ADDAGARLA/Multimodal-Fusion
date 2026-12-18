"""Explainable AI utilities: Grad-CAM++, Attention maps, and feature attribution (SHAP / Gradient×Input)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_gradcam_plusplus(
    encoder_features: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    score_fn,
) -> np.ndarray:
    """Compute genuine Grad-CAM++ heatmap `(H, W)` in [0, 1] for a CNN target layer."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        encoder_features.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        score = score_fn(inp)
        score.backward(retain_graph=False)

        if not activations or not gradients:
            return np.zeros((input_tensor.shape[-2], input_tensor.shape[-1]), dtype=np.float32)

        act = activations[0].detach()  # (1, C, h, w)
        grad = gradients[0].detach()  # (1, C, h, w)

        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)
        sum_act = act.sum(dim=(2, 3), keepdim=True)
        eps = 1e-8
        denom = 2.0 * grad_2 + sum_act * grad_3
        denom = torch.where(denom != 0.0, denom, torch.full_like(denom, eps))
        alphas = grad_2 / denom
        weights = (alphas * F.relu(grad)).sum(dim=(2, 3), keepdim=True)

        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=(input_tensor.shape[-2], input_tensor.shape[-1]), mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()


def overlay_heatmap_on_image(
    rgb: np.ndarray,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.45,
) -> Path:
    """Blend a [0, 1] float heatmap onto an RGB image using Jet colormap."""
    h, w = rgb.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(hm_resized * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1.0 - alpha, colored_rgb, alpha, 0)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended).save(out)
    return out


def save_attention_heatmap(
    attention_matrix: np.ndarray,
    output_path: str | Path,
    title: str = "Cross-Attention Weights (H&E → IHC)",
) -> Path:
    """Render a cross-attention matrix or patch importance heatmap as PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=130)
    mat = np.atleast_2d(attention_matrix.astype(np.float32))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_title(title, fontsize=10, fontweight="bold", color="#0f2942")
    ax.set_xlabel("IHC Patch / Token Index", fontsize=8)
    ax.set_ylabel("H&E Patch / Token Index", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_feature_importance_chart(
    feature_names: list[str],
    attributions: list[float],
    output_path: str | Path,
    title: str = "Feature Attribution (SHAP-compatible Summary)",
) -> Path:
    """Render top feature contributions chart as PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pairs = sorted(zip(feature_names, attributions), key=lambda x: abs(x[1]), reverse=True)[:12]
    names = [p[0] for p in reversed(pairs)]
    vals = [p[1] for p in reversed(pairs)]
    colors = ["#0d9488" if v >= 0 else "#0f2942" for v in vals]

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    ax.barh(names, vals, color=colors)
    ax.axvline(0.0, color="#64748b", linewidth=0.8)
    ax.set_title(title, fontsize=10, fontweight="bold", color="#0f2942")
    ax.set_xlabel("Contribution Score (Model Space)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def compute_shap_or_gradient_attributions(
    fused_embedding: np.ndarray,
    classifier_head: nn.Module,
    target_class: int = 0,
    background: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute SHAP explanations when `shap` is installed; otherwise Gradient × Input attribution."""
    emb = np.atleast_2d(fused_embedding.astype(np.float32))
    dim = emb.shape[1]
    feature_names = [f"Fusion_Dim_{i:03d}" for i in range(dim)]

    try:
        import shap  # noqa: F401

        bg = background if background is not None else np.zeros((1, dim), dtype=np.float32)

        def predict_fn(arr: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                t = torch.tensor(arr, dtype=torch.float32)
                logits = classifier_head(t)
                return torch.softmax(logits, dim=-1).numpy()

        explainer = shap.KernelExplainer(predict_fn, bg)
        sv = explainer.shap_values(emb, nsamples=min(64, max(32, dim)))
        if isinstance(sv, list):
            vals = np.asarray(sv[min(target_class, len(sv) - 1)][0], dtype=float)
        else:
            vals = np.asarray(sv[0, :, min(target_class, sv.shape[-1] - 1)], dtype=float) if sv.ndim == 3 else np.asarray(sv[0], dtype=float)

        order = np.argsort(np.abs(vals))[::-1][:12]
        return {
            "method": "SHAP KernelExplainer",
            "top_features": [
                {"feature": feature_names[int(i)], "score": round(float(vals[int(i)]), 5)} for i in order
            ],
            "note": "Model-space embedding attributions; not definitive biological explanations.",
        }
    except Exception:
        # Honest fallback: exact Gradient × Input attribution on the PyTorch head
        classifier_head.zero_grad(set_to_none=True)
        t = torch.tensor(emb, dtype=torch.float32, requires_grad=True)
        logits = classifier_head(t)
        target_logit = logits[0, min(target_class, logits.shape[-1] - 1)]
        target_logit.backward()
        grad = t.grad.detach().numpy()[0]
        attr = grad * emb[0]
        order = np.argsort(np.abs(attr))[::-1][:12]
        return {
            "method": "Gradient x Input (SHAP package not installed)",
            "top_features": [
                {"feature": feature_names[int(i)], "score": round(float(attr[int(i)]), 5)} for i in order
            ],
            "note": "Model-space embedding attributions; not definitive biological explanations.",
        }
