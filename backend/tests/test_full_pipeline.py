"""Comprehensive unit and API integration tests for Histopathology AI."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from ml.classifiers.models import HEOnlyBaselineModel, MultimodalHistopathologyModel, TaskConfig
from ml.datasets.paired_dataset import split_manifest_by_patient
from ml.evaluation.metrics import (
    compare_baseline_vs_multimodal,
    compute_classification_metrics,
    compute_fusion_alignment_metrics,
)
from ml.explainability.xai import compute_gradcam_plusplus, compute_shap_or_gradient_attributions
from ml.preprocessing.patch_extractor import extract_patches
from ml.preprocessing.quality import assess_image_quality
from ml.preprocessing.registration import check_and_register_pair
from ml.preprocessing.stain_norm import normalize_stain


def _make_png_bytes(seed: int = 1, mode: str = "HE", size: int = 280) -> bytes:
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (242, 238, 244), dtype=np.uint8)
    for _ in range(70):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        r = int(rng.integers(5, 16))
        if mode == "HE":
            cv2.circle(canvas, (cx, cy), r + 4, (218, 152, 188), -1)
            cv2.circle(canvas, (cx, cy), r, (108, 62, 145), -1)
        else:
            cv2.circle(canvas, (cx, cy), r + 4, (175, 198, 222), -1)
            cv2.circle(canvas, (cx, cy), r, (132, 82, 42), -1)
    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="PNG")
    return buf.getvalue()


def test_quality_stain_registration_and_patching(tmp_path: Path) -> None:
    he_arr = np.asarray(Image.open(io.BytesIO(_make_png_bytes(10, "HE", 320))))
    ihc_arr = np.asarray(Image.open(io.BytesIO(_make_png_bytes(10, "IHC", 320))))

    q_he = assess_image_quality(he_arr, "HE")
    assert q_he["tissue_coverage"] > 0.1
    assert q_he["status"] in ("pass", "warn")

    norm_reinhard, info_r = normalize_stain(he_arr, "reinhard", "HE")
    assert norm_reinhard.shape == he_arr.shape
    assert info_r["applied"] is True

    norm_macenko, info_m = normalize_stain(he_arr, "macenko", "HE")
    assert norm_macenko.shape == he_arr.shape

    _, align = check_and_register_pair(he_arr, ihc_arr, align_ihc=False)
    assert "alignment_confidence" in align
    assert "edge_structural_similarity" in align

    patches = extract_patches(norm_reinhard, tmp_path / "patches", modality="HE", patch_size=128, stride=128)
    assert len(patches) >= 1
    assert Path(patches[0]["path"]).is_file()


def test_patient_level_split_prevents_leakage() -> None:
    rows = []
    for p in range(12):
        for s in range(3):
            rows.append({"patient_id": f"PAT_{p:02d}", "sample_id": f"PAT_{p:02d}_S{s}", "he_path": "x.png"})
    df = pd.DataFrame(rows)
    tr, va, te = split_manifest_by_patient(df, val_size=0.2, test_size=0.2, seed=42)
    assert set(tr["patient_id"]).isdisjoint(set(va["patient_id"]))
    assert set(tr["patient_id"]).isdisjoint(set(te["patient_id"]))
    assert set(va["patient_id"]).isdisjoint(set(te["patient_id"]))
    assert len(tr) + len(va) + len(te) == len(df)


def test_pytorch_models_fusion_and_xai() -> None:
    task_cfg = TaskConfig()
    he = torch.randn(2, 3, 3, 128, 128)
    ihc = torch.randn(2, 3, 3, 128, 128)

    baseline = HEOnlyBaselineModel(backbone="resnet50", pretrained=False, task_config=task_cfg)
    out_b = baseline(he)
    assert out_b["logits"]["cancer_grade"].shape == (2, 3)

    mm = MultimodalHistopathologyModel(backbone="resnet50", pretrained=False, task_config=task_cfg)
    with pytest.raises(ValueError, match="IHC tensor is required"):
        mm(he, None)

    out_m = mm(he, ihc, return_attention=True)
    assert out_m["logits"]["cancer_grade"].shape == (2, 3)
    assert out_m["logits"]["her2"].shape == (2, 3)
    assert out_m["logits"]["ki67"].shape == (2, 2)
    assert out_m["logits"]["pdl1"].shape == (2, 2)
    assert out_m["attention"]["he_to_ihc"].shape == (2, 3, 3)

    # Grad-CAM++ smoke test on single patch
    mm.eval()
    cam = compute_gradcam_plusplus(
        mm.he_encoder.features,
        mm.he_encoder.target_layer,
        he[:1, 0],
        lambda x: mm.cancer_grade_head(mm.he_encoder(x)).max(),
    )
    assert cam.shape == (128, 128)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0

    # Feature attribution smoke test
    emb_np = out_m["embeddings"]["fused"][:1].detach().numpy()
    attr = compute_shap_or_gradient_attributions(emb_np, mm.cancer_grade_head, target_class=0)
    assert len(attr["top_features"]) == 12


def test_evaluation_metrics_math() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_prob = [
        [0.9, 0.05, 0.05],
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.7, 0.2],
        [0.05, 0.1, 0.85],
        [0.1, 0.2, 0.7],
    ]
    m = compute_classification_metrics(y_true, y_prob, ["G1", "G2", "G3"])
    assert m["balanced_accuracy"] == 1.0
    assert m["f1_macro"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["cohens_kappa"] == 1.0

    a = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    align = compute_fusion_alignment_metrics(a, a)
    assert align["cosine_similarity_mean"] == pytest.approx(1.0, abs=1e-4)
    assert align["embedding_r2"] == pytest.approx(1.0, abs=1e-4)
    assert align["target_cosine_met"] is True

    cmp_res = compare_baseline_vs_multimodal(0.70, 0.80)
    assert cmp_res["improvement_percentage_points"] == 10.0
    assert cmp_res["improvement_relative_percent"] == pytest.approx(14.29, abs=0.05)
    assert cmp_res["target_10pct_relative_met"] is True


def test_end_to_end_api_workflow() -> None:
    he_bytes = _make_png_bytes(42, "HE", 280)
    ihc_bytes = _make_png_bytes(42, "IHC", 280)

    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # 2. Models & metrics honest endpoints
        mods = client.get("/api/models")
        assert mods.status_code == 200
        assert len(mods.json()["datasets"]) >= 5

        met = client.get("/api/metrics")
        assert met.status_code == 200

        # 3. Upload paired H&E + IHC
        up = client.post(
            "/api/upload",
            files={
                "he_file": ("test_he.png", he_bytes, "image/png"),
                "ihc_file": ("test_ihc.png", ihc_bytes, "image/png"),
            },
            data={"sample_id": "TEST_E2E_001", "patient_id": "PAT_E2E_01"},
        )
        assert up.status_code == 200
        aid = up.json()["analysis_id"]
        assert up.json()["modality_mode"] == "paired_he_ihc"

        # 4. Preprocess
        prep = client.post(
            "/api/preprocess",
            json={
                "analysis_id": aid,
                "patch_size": 128,
                "stride": 128,
                "stain_normalization": "reinhard",
                "tissue_threshold": 0.1,
            },
        )
        assert prep.status_code == 200
        assert prep.json()["he_patch_count"] >= 1
        assert prep.json()["ihc_patch_count"] >= 1

        # 5. Analyze (sync) — strictly honest untrained handling if no checkpoint exists
        an = client.post(
            "/api/analyze",
            json={"analysis_id": aid, "run_sync": True, "generate_explainability": True},
        )
        assert an.status_code == 200

        # 6. Results
        res = client.get(f"/api/results/{aid}")
        assert res.status_code == 200
        assert res.json()["prediction"] is not None

        # 7. History contains the case
        hist = client.get("/api/history")
        assert hist.status_code == 200
        assert any(item["analysis_id"] == aid for item in hist.json()["items"])

        # 8. PDF Report downloads
        pdf = client.get(f"/api/report/{aid}")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.content[:4] == b"%PDF"

        # 9. Clean up test case from DB & storage
        d = client.delete(f"/api/analysis/{aid}")
        assert d.status_code == 200


def test_checkpoint_roundtrip_and_1epoch_training(tmp_path: Path) -> None:
    from torch.utils.data import DataLoader, TensorDataset

    from ml.classifiers.models import load_checkpoint_metadata
    from ml.training.trainer import TrainConfig, train_model

    class _DictDataset(torch.utils.data.Dataset):
        def __init__(self) -> None:
            self.he = torch.randn(4, 3, 64, 64)
            self.ihc = torch.randn(4, 3, 64, 64)

        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int):
            return {
                "he": self.he[idx],
                "ihc": self.ihc[idx],
                "labels": {
                    "cancer_grade": torch.tensor(idx % 3, dtype=torch.long),
                    "her2": torch.tensor(idx % 4, dtype=torch.long),
                    "ki67": torch.tensor(-100, dtype=torch.long),
                    "pdl1": torch.tensor(-100, dtype=torch.long),
                },
            }

    custom_cfg = TaskConfig(
        cancer_grade_classes=["G1", "G2", "G3"],
        her2_classes=["0", "1+", "2+", "3+"],
    )
    model = MultimodalHistopathologyModel(
        backbone="resnet50", embed_dim=64, num_heads=4, num_layers=1, pretrained=False, task_config=custom_cfg
    )
    ds = _DictDataset()
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    ckpt_file = tmp_path / "smoke_mm.pt"
    hist_file = tmp_path / "smoke_hist.json"

    summary = train_model(
        model,
        loader,
        loader,
        TrainConfig(
            epochs=1,
            checkpoint_path=str(ckpt_file),
            history_path=str(hist_file),
            model_name="smoke_test_mm",
            model_version="v0.0.1-test",
            dataset_name="synthetic_unit_test",
            multimodal=True,
        ),
    )
    assert summary["epochs_completed"] == 1
    assert ckpt_file.is_file()
    assert hist_file.is_file()

    meta = load_checkpoint_metadata(ckpt_file)
    assert meta["is_trained"] is True
    assert meta["backbone"] == "resnet50"
    assert meta["embed_dim"] == 64
    reloaded_cfg = TaskConfig.from_dict(meta["task_config"])
    assert reloaded_cfg.her2_classes == ["0", "1+", "2+", "3+"]

    # Ensure TensorDataset import stays clean for future checks
    _ = TensorDataset


def test_api_validation_and_error_handling() -> None:
    with TestClient(app) as client:
        # Unsupported file extension rejected
        bad = client.post(
            "/api/upload",
            files={"he_file": ("malware.exe", b"abc", "application/octet-stream")},
        )
        assert bad.status_code == 400

        # Unknown analysis ID returns 404
        assert client.get("/api/results/an_doesnotexist").status_code == 404
        assert client.get("/api/report/an_doesnotexist").status_code == 404
        assert client.post("/api/preprocess", json={"analysis_id": "an_doesnotexist"}).status_code == 404

        # Path traversal attempt rejected
        trav = client.get("/api/files/an_doesnotexist/raw/..%2F..%2F.env")
        assert trav.status_code in (400, 404)

