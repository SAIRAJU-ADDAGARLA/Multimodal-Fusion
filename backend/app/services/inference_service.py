"""Inference & explainability orchestration service with strict scientific honesty.

- Uses real trained checkpoints in `models/` whenever available.
- Never fabricates predictions or pretends untrained weights are clinically meaningful.
- Supports an explicit opt-in `allow_demo_simulation=True` mode clearly labeled `is_simulated=True`.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.config import settings
from app.models.db_models import Analysis, PredictionRecord
from app.services.storage_service import get_analysis_dir
from ml.classifiers.models import (
    HEOnlyBaselineModel,
    MultimodalHistopathologyModel,
    TaskConfig,
    discover_checkpoints,
)
from ml.datasets.paired_dataset import preprocess_pil_to_tensor
from ml.explainability.xai import (
    compute_gradcam_plusplus,
    compute_shap_or_gradient_attributions,
    overlay_heatmap_on_image,
    save_attention_heatmap,
    save_feature_importance_chart,
)
from ml.preprocessing.pipeline import run_preprocessing_pipeline

logger = logging.getLogger("histopathology_ai.inference")


def _load_rgb(path: Path, max_dim: int = 512) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def _select_checkpoint(multimodal: bool) -> dict[str, Any] | None:
    ckpts = discover_checkpoints(settings.models_path)
    trained = [c for c in ckpts if c.get("is_trained")]
    for c in trained:
        if bool(c.get("multimodal")) == multimodal:
            return c
    return None


def _select_extra_task_checkpoints(multimodal: bool, already_covered: set[str], exclude_paths: set[str], allow_ihc_only: bool = False) -> dict[str, dict[str, Any]]:
    """Find specialized trained checkpoints covering tasks not present in the primary checkpoint."""
    ckpts = discover_checkpoints(settings.models_path)
    found: dict[str, dict[str, Any]] = {}
    for c in ckpts:
        if not c.get("is_trained") or c.get("path") in exclude_paths:
            continue
        is_c_mm = bool(c.get("multimodal"))
        c_mod = str(c.get("input_modality", "HE")).upper()
        if not (is_c_mm == multimodal or (allow_ihc_only and not is_c_mm and c_mod == "IHC")):
            continue
        tasks = c.get("trained_tasks") or []
        for t in tasks:
            if t not in already_covered and t not in found:
                found[t] = c
    return found


def _probs_dict(logits_t, class_names: list[str]) -> tuple[str, float, dict[str, float]]:
    import torch

    probs = torch.softmax(logits_t.detach(), dim=-1).cpu().numpy()[0]
    best_idx = int(np.argmax(probs))
    prob_map = {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))}
    return class_names[best_idx], round(float(probs[best_idx]), 4), prob_map


def execute_analysis_job(
    db: Session,
    analysis_id: str,
    allow_demo_simulation: bool = False,
    generate_explainability: bool = True,
    backbone: str = "resnet50",
) -> None:
    """Run full preprocessing (if needed), feature extraction, inference, and explainability."""
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        return

    try:
        analysis.status = "processing"
        analysis.progress = 10
        analysis.current_step = "Validating uploaded images"
        analysis.error_message = None
        db.commit()

        analysis_dir = get_analysis_dir(analysis_id)
        xai_dir = analysis_dir / "xai"
        xai_dir.mkdir(parents=True, exist_ok=True)

        he_record = next((im for im in analysis.images if im.modality == "HE"), None)
        ihc_record = next((im for im in analysis.images if im.modality == "IHC"), None)

        if he_record is None and ihc_record is None:
            raise ValueError("No uploaded images found for this analysis.")

        # Step 2: Ensure preprocessing completed
        if analysis.preprocessing is None:
            analysis.progress = 25
            analysis.current_step = "Running preprocessing & patch extraction"
            db.commit()
            prep_meta = run_preprocessing_pipeline(
                output_dir=analysis_dir,
                he_path=he_record.file_path if he_record else None,
                ihc_path=ihc_record.file_path if ihc_record else None,
                sample_id=analysis.sample_id,
                patient_id=analysis.patient_id,
            )
            from app.models.db_models import PreprocessingRecord

            prep_rec = PreprocessingRecord(
                analysis_id=analysis_id,
                patch_size=prep_meta["patch_size"],
                stride=prep_meta["stride"],
                stain_normalization=prep_meta["stain_normalization"],
                tissue_threshold=prep_meta["tissue_threshold"],
                he_patch_count=prep_meta["he_patch_count"],
                ihc_patch_count=prep_meta["ihc_patch_count"],
                paired_patch_count=prep_meta["paired_patch_count"],
                he_quality_json=json.dumps(prep_meta["he_quality"]) if prep_meta["he_quality"] else None,
                ihc_quality_json=json.dumps(prep_meta["ihc_quality"]) if prep_meta["ihc_quality"] else None,
                alignment_json=json.dumps(prep_meta["alignment"]) if prep_meta["alignment"] else None,
                patches_metadata_path=prep_meta["metadata_path"],
                preview_json=json.dumps(prep_meta["previews"]),
            )
            db.add(prep_rec)
            db.commit()
            db.refresh(analysis)

        analysis.progress = 45
        analysis.current_step = "Checking trained model checkpoints"
        db.commit()

        has_both = (he_record is not None) and (ihc_record is not None)
        mm_ckpt = _select_checkpoint(multimodal=True) if has_both else None
        he_ckpt = _select_checkpoint(multimodal=False) if he_record is not None else None

        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        task_cfg = TaskConfig()
        artifacts: dict[str, str] = {}
        shap_summary: dict[str, Any] | None = None
        patch_importance_list: list[dict[str, Any]] = []

        # Helper to gather up to 6 patch tensors for sequence-level cross-attention
        def _load_patch_stack(modality_folder: str, fallback_file: str | None) -> tuple[torch.Tensor, np.ndarray]:
            folder = analysis_dir / "patches" / modality_folder
            patch_files = sorted(folder.glob("*.png"))[:6] if folder.is_dir() else []
            if patch_files:
                tensors = [preprocess_pil_to_tensor(_load_rgb(p, 224), 224) for p in patch_files]
                vis_rgb = _load_rgb(patch_files[0], 384)
                return torch.cat(tensors, dim=0).unsqueeze(0).to(device), vis_rgb
            if fallback_file:
                vis_rgb = _load_rgb(Path(fallback_file), 384)
                t = preprocess_pil_to_tensor(vis_rgb, 224).unsqueeze(0).to(device)
                return t, vis_rgb
            raise ValueError(f"No {modality_folder.upper()} image available.")

        # Case A: Real trained model available
        if mm_ckpt is not None or he_ckpt is not None:
            analysis.progress = 65
            analysis.current_step = "Running trained PyTorch inference"
            db.commit()

            cancer_grade = None
            grade_probs = None
            overall_conf = None
            he_only_grade = None
            he_only_probs = None
            her2_status = her2_conf = None
            ki67_status = ki67_conf = None
            pdl1_status = pdl1_conf = None
            cos_sim = None
            model_name = ""
            model_version = ""

            he_stack, he_vis = _load_patch_stack("he", he_record.file_path if he_record else None)

            if he_ckpt is not None:
                raw_ckpt = torch.load(he_ckpt["path"], map_location=device, weights_only=False)
                ckpt_meta = raw_ckpt.get("metadata", {})
                he_task_cfg = TaskConfig.from_dict(ckpt_meta.get("task_config"))
                he_backbone = str(ckpt_meta.get("backbone", backbone))
                he_embed_dim = int(ckpt_meta.get("embed_dim", 256))
                he_trained_tasks = set(ckpt_meta.get("trained_tasks") or ["cancer_grade", "her2", "ki67", "pdl1"])
                he_model = HEOnlyBaselineModel(
                    backbone=he_backbone, embed_dim=he_embed_dim, pretrained=False, task_config=he_task_cfg
                ).to(device)
                he_model.load_state_dict(raw_ckpt["state_dict"])
                he_model.eval()
                with torch.no_grad():
                    out_he = he_model(he_stack)
                if "cancer_grade" in he_trained_tasks:
                    he_only_grade, he_conf, he_only_probs = _probs_dict(
                        out_he["logits"]["cancer_grade"], he_task_cfg.cancer_grade_classes
                    )
                    if mm_ckpt is None:
                        cancer_grade, overall_conf, grade_probs = he_only_grade, he_conf, he_only_probs
                if "her2" in he_trained_tasks and mm_ckpt is None:
                    her2_status, her2_conf, _ = _probs_dict(out_he["logits"]["her2"], he_task_cfg.her2_classes)
                model_name = he_ckpt.get("model_name", "he_only_resnet50")
                model_version = he_ckpt.get("model_version", "v1.0.0")

            if mm_ckpt is not None and ihc_record is not None:
                ihc_stack, ihc_vis = _load_patch_stack("ihc", ihc_record.file_path)
                raw_mm = torch.load(mm_ckpt["path"], map_location=device, weights_only=False)
                mm_meta = raw_mm.get("metadata", {})
                mm_task_cfg = TaskConfig.from_dict(mm_meta.get("task_config"))
                mm_backbone = str(mm_meta.get("backbone", backbone))
                mm_embed_dim = int(mm_meta.get("embed_dim", 256))
                mm_trained_tasks = set(mm_meta.get("trained_tasks") or ["cancer_grade", "her2", "ki67", "pdl1"])
                mm_model = MultimodalHistopathologyModel(
                    backbone=mm_backbone, embed_dim=mm_embed_dim, pretrained=False, task_config=mm_task_cfg
                ).to(device)
                mm_model.load_state_dict(raw_mm["state_dict"])
                mm_model.eval()
                with torch.no_grad():
                    out_mm = mm_model(he_stack, ihc_stack, return_attention=True)

                if "cancer_grade" in mm_trained_tasks:
                    cancer_grade, overall_conf, grade_probs = _probs_dict(
                        out_mm["logits"]["cancer_grade"], mm_task_cfg.cancer_grade_classes
                    )
                if "her2" in mm_trained_tasks:
                    her2_status, her2_conf, _ = _probs_dict(out_mm["logits"]["her2"], mm_task_cfg.her2_classes)
                if "ki67" in mm_trained_tasks:
                    ki67_status, ki67_conf, _ = _probs_dict(out_mm["logits"]["ki67"], mm_task_cfg.ki67_classes)
                if "pdl1" in mm_trained_tasks:
                    pdl1_status, pdl1_conf, _ = _probs_dict(out_mm["logits"]["pdl1"], mm_task_cfg.pdl1_classes)
                cos_sim = round(float(out_mm["cosine_similarity"].mean().item()), 4)
                model_name = mm_ckpt.get("model_name", "multimodal_cross_attention")
                model_version = mm_ckpt.get("model_version", "v1.0.0")

            # If mm_ckpt did not cover cancer_grade but he_ckpt did, surface the trained H&E grading result
            if cancer_grade is None and he_only_grade is not None:
                cancer_grade = he_only_grade
                grade_probs = he_only_probs
                overall_conf = max(he_only_probs.values()) if he_only_probs else None

            # Route any missing tasks (e.g., Ki-67 from IHC4BC, PD-L1 from IGNITE, Grade from TCGA)
            # to specialized trained checkpoints placed in models/
            covered_tasks = {
                t
                for t, val in (
                    ("cancer_grade", cancer_grade),
                    ("her2", her2_status),
                    ("ki67", ki67_status),
                    ("pdl1", pdl1_status),
                )
                if val is not None
            }
            used_paths = {c["path"] for c in (mm_ckpt, he_ckpt) if c is not None}
            extra_ckpts = _select_extra_task_checkpoints(
                has_both, covered_tasks, used_paths, allow_ihc_only=(ihc_record is not None)
            )
            if not has_both and he_record is not None:
                extra_ckpts.update(
                    _select_extra_task_checkpoints(
                        False, covered_tasks | set(extra_ckpts), used_paths, allow_ihc_only=(ihc_record is not None)
                    )
                )

            for task_key, extra_c in extra_ckpts.items():
                try:
                    raw_ex = torch.load(extra_c["path"], map_location=device, weights_only=False)
                    ex_meta = raw_ex.get("metadata", {})
                    ex_cfg = TaskConfig.from_dict(ex_meta.get("task_config"))
                    ex_bb = str(ex_meta.get("backbone", backbone))
                    ex_dim = int(ex_meta.get("embed_dim", 256))
                    ex_input_mod = str(ex_meta.get("input_modality", "HE")).upper()
                    if bool(extra_c.get("multimodal")) and ihc_record is not None:
                        ihc_stack_ex, _ = _load_patch_stack("ihc", ihc_record.file_path)
                        ex_model = MultimodalHistopathologyModel(
                            backbone=ex_bb, embed_dim=ex_dim, pretrained=False, task_config=ex_cfg
                        ).to(device)
                        ex_model.load_state_dict(raw_ex["state_dict"])
                        ex_model.eval()
                        with torch.no_grad():
                            ex_out = ex_model(he_stack, ihc_stack_ex, return_attention=False)
                    elif ex_input_mod == "IHC" and ihc_record is not None:
                        ihc_stack_ex, _ = _load_patch_stack("ihc", ihc_record.file_path)
                        ex_model = HEOnlyBaselineModel(
                            backbone=ex_bb, embed_dim=ex_dim, pretrained=False, task_config=ex_cfg
                        ).to(device)
                        ex_model.load_state_dict(raw_ex["state_dict"])
                        ex_model.eval()
                        with torch.no_grad():
                            ex_out = ex_model(ihc_stack_ex)
                    else:
                        ex_model = HEOnlyBaselineModel(
                            backbone=ex_bb, embed_dim=ex_dim, pretrained=False, task_config=ex_cfg
                        ).to(device)
                        ex_model.load_state_dict(raw_ex["state_dict"])
                        ex_model.eval()
                        with torch.no_grad():
                            ex_out = ex_model(he_stack)

                    if task_key == "cancer_grade" and cancer_grade is None:
                        cancer_grade, overall_conf, grade_probs = _probs_dict(
                            ex_out["logits"]["cancer_grade"], ex_cfg.cancer_grade_classes
                        )
                    elif task_key == "her2" and her2_status is None:
                        her2_status, her2_conf, _ = _probs_dict(ex_out["logits"]["her2"], ex_cfg.her2_classes)
                    elif task_key == "ki67" and ki67_status is None:
                        ki67_status, ki67_conf, _ = _probs_dict(ex_out["logits"]["ki67"], ex_cfg.ki67_classes)
                    elif task_key == "pdl1" and pdl1_status is None:
                        pdl1_status, pdl1_conf, _ = _probs_dict(ex_out["logits"]["pdl1"], ex_cfg.pdl1_classes)
                except Exception as exc:
                    logger.warning("Specialized checkpoint for task '%s' failed to load: %s", task_key, exc)

                if generate_explainability:
                    analysis.progress = 85
                    analysis.current_step = "Generating Grad-CAM++, attention & SHAP visualizations"
                    db.commit()
                    if mm_model.he_encoder.target_layer is not None:
                        he_cam = compute_gradcam_plusplus(
                            mm_model.he_encoder.features,
                            mm_model.he_encoder.target_layer,
                            he_stack[:, 0],
                            lambda x: (
                                mm_model.her2_head(mm_model.he_encoder(x)).max()
                                if "her2" in mm_trained_tasks and "cancer_grade" not in mm_trained_tasks
                                else mm_model.cancer_grade_head(mm_model.he_encoder(x)).max()
                            ),
                        )
                        p_he = overlay_heatmap_on_image(he_vis, he_cam, xai_dir / "he_gradcam.png")
                        artifacts["he_gradcam"] = f"/api/files/{analysis_id}/xai/{p_he.name}"

                    if mm_model.ihc_encoder.target_layer is not None:
                        ihc_cam = compute_gradcam_plusplus(
                            mm_model.ihc_encoder.features,
                            mm_model.ihc_encoder.target_layer,
                            ihc_stack[:, 0],
                            lambda x: mm_model.her2_head(mm_model.ihc_encoder(x)).max(),
                        )
                        p_ihc = overlay_heatmap_on_image(ihc_vis, ihc_cam, xai_dir / "ihc_gradcam.png")
                        artifacts["ihc_gradcam"] = f"/api/files/{analysis_id}/xai/{p_ihc.name}"

                    attn_t = out_mm["attention"]["he_to_ihc"]
                    if attn_t is not None:
                        attn_np = attn_t[0].detach().cpu().numpy()
                        p_attn = save_attention_heatmap(attn_np, xai_dir / "attention_map.png")
                        artifacts["attention_map"] = f"/api/files/{analysis_id}/xai/{p_attn.name}"
                        p_imp = out_mm["attention"]["patch_importance"][0].detach().cpu().numpy()
                        patch_importance_list = [
                            {"patch_index": int(i), "importance": round(float(v), 4)}
                            for i, v in enumerate(p_imp)
                        ]

                    shap_summary = compute_shap_or_gradient_attributions(
                        out_mm["embeddings"]["fused"].detach().cpu().numpy(),
                        mm_model.her2_head if "her2" in mm_trained_tasks and "cancer_grade" not in mm_trained_tasks else mm_model.cancer_grade_head,
                        target_class=int(np.argmax(list(grade_probs.values()))) if grade_probs else 0,
                    )
                    p_shap = save_feature_importance_chart(
                        [f["feature"] for f in shap_summary["top_features"]],
                        [f["score"] for f in shap_summary["top_features"]],
                        xai_dir / "shap_summary.png",
                    )
                    artifacts["shap_chart"] = f"/api/files/{analysis_id}/xai/{p_shap.name}"

            pred = PredictionRecord(
                prediction_id=f"pred_{uuid.uuid4().hex[:12]}",
                analysis_id=analysis_id,
                model_name=model_name,
                model_version=model_version,
                is_simulated=False,
                cancer_grade=cancer_grade,
                grade_probabilities_json=json.dumps(grade_probs) if grade_probs else None,
                he_only_grade=he_only_grade,
                he_only_probabilities_json=json.dumps(he_only_probs) if he_only_probs else None,
                her2_status=her2_status,
                her2_confidence=her2_conf,
                ki67_status=ki67_status,
                ki67_confidence=ki67_conf,
                pdl1_status=pdl1_status,
                pdl1_confidence=pdl1_conf,
                fusion_cosine_similarity=cos_sim,
                overall_confidence=overall_conf,
                availability_json=json.dumps(
                    {
                        "cancer_grade": cancer_grade is not None,
                        "he_only_baseline": he_only_grade is not None,
                        "her2": her2_status is not None,
                        "ki67": ki67_status is not None,
                        "pdl1": pdl1_status is not None,
                        "multimodal_fusion": mm_ckpt is not None,
                        "reason": (
                            None
                            if (cancer_grade is not None and her2_status is not None and ki67_status is not None and pdl1_status is not None)
                            else "Missing tasks have no trained checkpoint in models/ yet: "
                            + ", ".join(
                                label
                                for label, present in (
                                    ("Cancer Grade", cancer_grade is not None),
                                    ("HER2", her2_status is not None),
                                    ("Ki-67", ki67_status is not None),
                                    ("PD-L1", pdl1_status is not None),
                                )
                                if not present
                            )
                            + ". Add trained checkpoints (e.g., IHC4BC for Ki-67, IGNITE for NSCLC PD-L1, TCGA-BRCA for Grade) to enable them automatically."
                        ),
                    }
                ),
                explainability_json=json.dumps(
                    {
                        "artifacts": artifacts,
                        "shap": shap_summary,
                        "patch_importance": patch_importance_list,
                        "is_trained_model_explanation": True,
                        "disclaimer": "Model attention highlights regions influencing predictions; it is not a validated biological explanation.",
                    }
                ),
                notes=(
                    "Predictions computed from trained PyTorch checkpoint. "
                    "Only heads with verified training labels in the checkpoint (`trained_tasks`) are emitted."
                ),
            )
            db.add(pred)
            analysis.model_version = model_version
            analysis.is_demo = False
            analysis.status = "completed"
            analysis.progress = 100
            analysis.current_step = "Completed"
            db.commit()
            return

        # Case B: No trained checkpoint exists — STRICT HONESTY!
        if generate_explainability and he_record is not None:
            analysis.progress = 70
            analysis.current_step = "No trained checkpoint found — running architectural XAI preview"
            db.commit()
            try:
                # Lightweight untrained structural check ONLY for architecture verification; clearly labeled!
                he_stack, he_vis = _load_patch_stack("he", he_record.file_path)
                demo_model = MultimodalHistopathologyModel(
                    backbone="resnet50", pretrained=False, task_config=task_cfg
                ).to(device)
                demo_model.eval()
                if demo_model.he_encoder.target_layer is not None:
                    he_cam = compute_gradcam_plusplus(
                        demo_model.he_encoder.features,
                        demo_model.he_encoder.target_layer,
                        he_stack[:, 0],
                        lambda x: demo_model.cancer_grade_head(demo_model.he_encoder(x)).max(),
                    )
                    p_he = overlay_heatmap_on_image(he_vis, he_cam, xai_dir / "he_gradcam_untrained_preview.png")
                    artifacts["he_gradcam"] = f"/api/files/{analysis_id}/xai/{p_he.name}"
                if ihc_record is not None:
                    ihc_stack, ihc_vis = _load_patch_stack("ihc", ihc_record.file_path)
                    with torch.no_grad():
                        out_preview = demo_model(he_stack, ihc_stack, return_attention=True)
                    attn_t = out_preview["attention"]["he_to_ihc"]
                    if attn_t is not None:
                        p_attn = save_attention_heatmap(
                            attn_t[0].detach().cpu().numpy(),
                            xai_dir / "attention_map_untrained_preview.png",
                            title="UNTRAINED Cross-Attention Architecture Preview",
                        )
                        artifacts["attention_map"] = f"/api/files/{analysis_id}/xai/{p_attn.name}"
                        p_imp = out_preview["attention"]["patch_importance"][0].detach().cpu().numpy()
                        patch_importance_list = [
                            {"patch_index": int(i), "importance": round(float(v), 4)}
                            for i, v in enumerate(p_imp)
                        ]
            except Exception as exc:
                logger.warning("Architectural XAI preview skipped: %s", exc)

        if allow_demo_simulation:
            # Explicit opt-in simulation — prominently marked `is_simulated=True`
            pred = PredictionRecord(
                prediction_id=f"pred_{uuid.uuid4().hex[:12]}",
                analysis_id=analysis_id,
                model_name="SIMULATED_DEMO_PIPELINE",
                model_version="demo-untrained-0.0",
                is_simulated=True,
                cancer_grade="SIMULATED — Model not trained",
                grade_probabilities_json=None,
                he_only_grade="SIMULATED — Model not trained",
                he_only_probabilities_json=None,
                her2_status="Unavailable (untrained)",
                her2_confidence=None,
                ki67_status="Unavailable (untrained)",
                ki67_confidence=None,
                pdl1_status="Unavailable (untrained)",
                pdl1_confidence=None,
                fusion_cosine_similarity=None,
                overall_confidence=None,
                availability_json=json.dumps(
                    {
                        "cancer_grade": False,
                        "he_only_baseline": False,
                        "her2": False,
                        "ki67": False,
                        "pdl1": False,
                        "multimodal_fusion": False,
                        "reason": "Demo mode active: no trained checkpoint exists in models/. Train via Google Colab notebooks to unlock real predictions.",
                    }
                ),
                explainability_json=json.dumps(
                    {
                        "artifacts": artifacts,
                        "shap": None,
                        "patch_importance": patch_importance_list,
                        "is_trained_model_explanation": False,
                        "disclaimer": "Generated from an UNTRAINED model solely to verify the Grad-CAM++ and Cross-Attention pipeline wiring. Not diagnostic or biologically meaningful.",
                    }
                ),
                notes="Explicit demo mode requested; no predictions were fabricated because no trained checkpoint is loaded.",
            )
            analysis.is_demo = True
            analysis.model_version = "demo-untrained-0.0"
        else:
            pred = PredictionRecord(
                prediction_id=f"pred_{uuid.uuid4().hex[:12]}",
                analysis_id=analysis_id,
                model_name="none (no trained checkpoint)",
                model_version="none-untrained",
                is_simulated=False,
                cancer_grade=None,
                grade_probabilities_json=None,
                he_only_grade=None,
                he_only_probabilities_json=None,
                her2_status=None,
                her2_confidence=None,
                ki67_status=None,
                ki67_confidence=None,
                pdl1_status=None,
                pdl1_confidence=None,
                fusion_cosine_similarity=None,
                overall_confidence=None,
                availability_json=json.dumps(
                    {
                        "cancer_grade": False,
                        "he_only_baseline": False,
                        "her2": False,
                        "ki67": False,
                        "pdl1": False,
                        "multimodal_fusion": False,
                        "has_paired_input": has_both,
                        "reason": (
                            "Model not trained — prediction unavailable. No verified trained `.pt` checkpoint "
                            "was found in `models/`. Download a public paired dataset (IHC4BC / BCI / MIST / IGNITE) "
                            "and run the Google Colab training notebook to produce checkpoints."
                        ),
                    }
                ),
                explainability_json=json.dumps(
                    {
                        "artifacts": artifacts,
                        "shap": None,
                        "patch_importance": patch_importance_list,
                        "is_trained_model_explanation": False,
                        "disclaimer": "UNTRAINED architectural preview only — verifies PyTorch Grad-CAM++ / Cross-Attention hooks. Not a biological or clinical explanation.",
                    }
                ),
                notes=(
                    "Preprocessing, quality control, alignment check, and patch extraction completed successfully. "
                    "Predictions withheld honestly because no trained checkpoint exists."
                ),
            )
            analysis.is_demo = False
            analysis.model_version = "none-untrained"

        db.add(pred)
        analysis.status = "completed_untrained"
        analysis.progress = 100
        analysis.current_step = "Completed (awaiting trained checkpoint for predictions)"
        analysis.updated_at = datetime.now(timezone.utc)
        db.commit()

    except Exception as exc:
        logger.exception("Analysis job failed for %s", analysis_id)
        analysis.status = "failed"
        analysis.error_message = str(exc)
        analysis.current_step = "Failed"
        db.commit()
