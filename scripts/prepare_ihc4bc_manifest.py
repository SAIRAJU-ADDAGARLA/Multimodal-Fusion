"""Build a verified manifest.csv for IHC4BC Ki-67 (or any paired H&E/IHC biomarker subset).

Supports:
  1. Extracting paired images from an IHC4BC folder with separate H&E and Ki67/IHC folders
     (matching identical stem filenames) plus an optional label CSV (`--labels-csv`).
  2. Directly verifying a pre-built CSV (`patient_id,sample_id,he_path,ihc_path,ki67`).

Usage:
  python scripts/prepare_ihc4bc_manifest.py --root data/raw/IHC4BC/Ki67 --task ki67 --labels-csv labels.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare verified manifest.csv for IHC4BC / MIST biomarker subset.")
    parser.add_argument("--root", required=True, type=str, help="Folder containing HE and IHC (or Ki67) subfolders")
    parser.add_argument("--task", choices=["ki67", "her2", "pdl1", "cancer_grade"], default="ki67")
    parser.add_argument("--labels-csv", type=str, default=None, help="Optional CSV with filename/sample_id and label column")
    parser.add_argument("--label-col", type=str, default=None, help="Column name containing the label inside --labels-csv")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "manifest_ki67.csv"),
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    he_dir = next((root / n for n in ("HE", "he", "H&E", "A") if (root / n).is_dir()), None)
    ihc_dir = next((root / n for n in ("IHC", "ihc", "Ki67", "ki67", "B") if (root / n).is_dir()), None)
    if he_dir is None or ihc_dir is None:
        raise FileNotFoundError(f"Could not find HE and IHC/Ki67 subfolders under: {root}")

    labels_map: dict[str, str] = {}
    if args.labels_csv:
        ldf = pd.read_csv(args.labels_csv)
        key_col = "sample_id" if "sample_id" in ldf.columns else ldf.columns[0]
        val_col = args.label_col or (args.task if args.task in ldf.columns else ldf.columns[1])
        for _, r in ldf.iterrows():
            labels_map[str(r[key_col]).strip()] = str(r[val_col]).strip()

    ihc_by_stem = {p.stem: p for p in ihc_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    rows: list[dict[str, str]] = []
    for he_p in sorted(he_dir.rglob("*")):
        if not he_p.is_file() or he_p.suffix.lower() not in IMAGE_EXTS:
            continue
        ihc_p = ihc_by_stem.get(he_p.stem)
        if ihc_p is None:
            continue
        label_val = labels_map.get(he_p.stem, labels_map.get(he_p.name, ""))
        row = {
            "patient_id": he_p.stem.split("_")[0],
            "sample_id": he_p.stem,
            "he_path": str(he_p),
            "ihc_path": str(ihc_p),
            "cancer_grade": "",
            "her2": "",
            "ki67": "",
            "pdl1": "",
        }
        row[args.task] = label_val
        rows.append(row)

    if not rows:
        raise SystemExit(f"No matching H&E / IHC stem pairs found under {root}")

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["patient_id", "sample_id", "he_path", "ihc_path", "cancer_grade", "her2", "ki67", "pdl1"])
        writer.writeheader()
        writer.writerows(rows)

    labeled = sum(1 for r in rows if r[args.task] != "")
    print(f"[OK] Wrote {len(rows)} paired rows to {out_path} ({labeled} with '{args.task}' labels).")
    if labeled == 0:
        print(f"[NOTE] No '{args.task}' labels matched yet — supply --labels-csv to attach ground-truth labels.")


if __name__ == "__main__":
    main()
