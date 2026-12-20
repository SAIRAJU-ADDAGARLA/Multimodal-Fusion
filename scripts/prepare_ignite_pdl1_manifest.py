"""Build a verified PD-L1 manifest CSV from IGNITE (Zenodo 10.5281/zenodo.15674785).

Computes ground-truth Tumor Proportion Score (TPS) directly from pathologist cell annotations
in `annotations/annotations/pdl1/pdl1/pdl1_annotations.json`:
  TPS = 100 * (pd-l1 positive tumor cells) / (positive + negative tumor cells)

ROIs with zero annotated tumor cells are excluded honestly (TPS undefined).
Official IGNITE `split` (`train`, `validation`, `test`) and `patient_id` are preserved strictly.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "IGNITE"


def _index_images(images_dir: Path) -> dict[str, Path]:
    return {p.name: p for p in images_dir.rglob("*.png") if p.is_file()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified IGNITE PD-L1 manifest CSV.")
    parser.add_argument("--ignite-root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--mode", choices=["3tier", "binary"], default="3tier")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "manifest_ignite_pdl1.csv"),
    )
    args = parser.parse_args()

    root = Path(args.ignite_root).resolve()
    overview = pd.read_csv(root / "data_overview.csv")
    ann_file = root / "annotations" / "annotations" / "pdl1" / "pdl1" / "pdl1_annotations.json"
    data = json.loads(ann_file.read_text(encoding="utf-8"))

    images_dir = root / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Extracted images folder not found: {images_dir}")
    img_index = _index_images(images_dir)

    # Map patient_id -> representative H&E ROI (when patient has both H&E and PD-L1)
    he_by_patient: dict[str, Path] = {}
    for _, r in overview[overview["stain"] == "H&E"].iterrows():
        fname = Path(str(r["image_path"])).name
        if fname in img_index:
            pid = str(r["patient_id"])
            he_by_patient.setdefault(pid, img_index[fname])

    pdl1_meta = {}
    for _, r in overview[overview["task"] == "pdl1_detection"].iterrows():
        pdl1_meta[Path(str(r["image_path"])).name] = {
            "patient_id": f"IGNITE_P{r['patient_id']}",
            "raw_pid": str(r["patient_id"]),
            "split": str(r["split"]),
            "stain": str(r["stain"]),
        }

    counts = Counter((a["image_id"], a["category_id"]) for a in data["annotations"])
    rows: list[dict[str, str]] = []
    skipped_zero_tumor = 0
    skipped_missing_img = 0
    paired_count = 0

    for img in data["images"]:
        fname = img["file_name"]
        meta = pdl1_meta.get(fname)
        if not meta:
            continue
        ihc_p = img_index.get(fname)
        if ihc_p is None:
            skipped_missing_img += 1
            continue

        neg = counts.get((img["id"], 1), 0)
        pos = counts.get((img["id"], 2), 0)
        total_tumor = neg + pos
        if total_tumor == 0:
            skipped_zero_tumor += 1
            continue

        tps = 100.0 * pos / total_tumor
        if args.mode == "binary":
            label = "Positive (>=1%)" if tps >= 1.0 else "Negative (<1%)"
        else:
            if tps < 1.0:
                label = "Negative (<1%)"
            elif tps < 50.0:
                label = "Low (1-49%)"
            else:
                label = "High (>=50%)"

        he_p = he_by_patient.get(meta["raw_pid"])
        if he_p is not None:
            paired_count += 1
        # Keep ihc-only rows valid by storing he_path empty when patient has no H&E ROI
        rows.append(
            {
                "patient_id": meta["patient_id"],
                "sample_id": Path(fname).stem,
                "split": meta["split"],
                "stain": meta["stain"],
                "he_path": str(he_p) if he_p is not None else "",
                "ihc_path": str(ihc_p),
                "pos_tumor_cells": str(pos),
                "neg_tumor_cells": str(neg),
                "tps_percent": f"{tps:.2f}",
                "cancer_grade": "",
                "her2": "",
                "ki67": "",
                "pdl1": label,
            }
        )

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patient_id", "sample_id", "split", "stain", "he_path", "ihc_path",
        "pos_tumor_cells", "neg_tumor_cells", "tps_percent",
        "cancer_grade", "her2", "ki67", "pdl1",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    dist = Counter(r["pdl1"] for r in rows)
    splits = Counter(r["split"] for r in rows)
    print(f"[OK] Wrote {len(rows)} IGNITE PD-L1 rows to {out_path}")
    print(f"[INFO] Patient-level paired (H&E + PD-L1) rows: {paired_count}")
    print(f"[INFO] Excluded zero-tumor ROIs: {skipped_zero_tumor} | Missing image files: {skipped_missing_img}")
    print(f"[INFO] PD-L1 ({args.mode}) distribution: {dict(sorted(dist.items()))}")
    print(f"[INFO] Official split counts: {dict(sorted(splits.items()))}")


if __name__ == "__main__":
    main()
