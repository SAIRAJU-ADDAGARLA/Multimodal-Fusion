"""Convert an extracted BCI dataset folder into a verified `manifest.csv`.

Supports standard BCI layouts:
  Layout A: <bci_root>/HE/{train,test}/*.png and <bci_root>/IHC/{train,test}/*.png
  Layout B: <bci_root>/A/{train,test}/*.png  and <bci_root>/B/{train,test}/*.png

Filenames follow: [ID]_[SPLIT]_[HER2_LEVEL].png  (e.g., 00001_train_3+.png)
Scientific note: BCI public filenames do not expose patient IDs, so this script preserves
the official train/test split in a `split` column and uses `sample_id` as `patient_id` placeholder
(with an explicit warning about patient-level grouping limitations).
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

FILENAME_RE = re.compile(r"^(?P<id>\d+)_(?P<split>train|test)_(?P<her2>0|1\+|2\+|3\+)\.(png|jpg|jpeg|tif|tiff)$", re.I)


def find_modality_dirs(root: Path) -> tuple[Path, Path]:
    candidates = [("HE", "IHC"), ("he", "ihc"), ("A", "B")]
    for he_name, ihc_name in candidates:
        he_dir = root / he_name
        ihc_dir = root / ihc_name
        if he_dir.is_dir() and ihc_dir.is_dir():
            return he_dir, ihc_dir
    raise FileNotFoundError(
        f"Could not find paired HE/IHC (or A/B) directories inside: {root}\n"
        "Expected e.g. BCI_dataset/HE/train/*.png and BCI_dataset/IHC/train/*.png"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build manifest.csv from extracted BCI dataset.")
    parser.add_argument("--bci-root", required=True, type=str, help="Path to extracted BCI dataset folder")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "manifest.csv"),
        help="Output manifest CSV path",
    )
    args = parser.parse_args()

    bci_root = Path(args.bci_root).resolve()
    he_root, ihc_root = find_modality_dirs(bci_root)

    rows: list[dict[str, str]] = []
    skipped = 0

    for split in ("train", "test"):
        he_split = he_root / split
        ihc_split = ihc_root / split
        if not he_split.is_dir() or not ihc_split.is_dir():
            continue

        for he_file in sorted(he_split.iterdir()):
            if not he_file.is_file():
                continue
            m = FILENAME_RE.match(he_file.name)
            if not m:
                skipped += 1
                continue
            ihc_file = ihc_split / he_file.name
            if not ihc_file.is_file():
                skipped += 1
                continue

            sample_id = f"BCI_{split}_{m.group('id')}"
            rows.append(
                {
                    "patient_id": sample_id,  # BCI does not release patient IDs publicly
                    "sample_id": sample_id,
                    "split": split,
                    "he_path": str(he_file),
                    "ihc_path": str(ihc_file),
                    "cancer_grade": "",  # BCI does not provide Nottingham cancer grade
                    "her2": m.group("her2"),
                    "ki67": "",
                    "pdl1": "",
                }
            )

    if not rows:
        raise SystemExit(
            f"No matching paired BCI images found under {bci_root}. "
            "Check that filenames follow [ID]_[train|test]_[0|1+|2+|3+].png."
        )

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["patient_id", "sample_id", "split", "he_path", "ihc_path", "cancer_grade", "her2", "ki67", "pdl1"]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    her2_counts: dict[str, int] = {}
    for r in rows:
        her2_counts[r["her2"]] = her2_counts.get(r["her2"], 0) + 1

    print(f"[OK] Wrote {len(rows)} paired BCI rows to {out_path} (skipped {skipped} unmatched/other files).")
    print(f"[INFO] HER2 label distribution: {dict(sorted(her2_counts.items()))}")
    print("[NOTE] BCI filenames lack public patient IDs; preserve the official `split` column during training/eval.")


if __name__ == "__main__":
    main()
