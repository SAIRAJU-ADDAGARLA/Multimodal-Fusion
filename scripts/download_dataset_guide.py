"""Generate a manifest CSV template and print verified public dataset download instructions."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from ml.datasets.paired_dataset import PUBLIC_DATASET_CATALOG, verify_manifest  # noqa: E402


def main() -> None:
    template_path = ROOT / "data" / "raw" / "manifest_template.csv"
    template_path.parent.mkdir(parents=True, exist_ok=True)

    if not template_path.exists():
        with template_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["patient_id", "sample_id", "he_path", "ihc_path", "cancer_grade", "her2", "ki67", "pdl1"]
            )
            writer.writerow(
                ["PATIENT_001", "SAMPLE_001", "he/sample_001.png", "ihc/sample_001.png", "", "", "", ""]
            )
        print(f"[OK] Created empty manifest template: {template_path}")
    else:
        print(f"[INFO] Manifest template already exists: {template_path}")

    print("\n=== VERIFIED PUBLIC HISTOPATHOLOGY DATASETS ===")
    for ds in PUBLIC_DATASET_CATALOG:
        print(f"\n- {ds['name']} [{ds['cancer_type']}]")
        print(f"  Paired H&E+IHC : {ds['paired_he_ihc']}")
        print(f"  Scale          : {ds['scale']}")
        print(f"  License        : {ds['license']}")
        print(f"  URL            : {ds['url']}")
        print(f"  Labels present : {', '.join(ds['labels_available'])}")
        print(f"  Labels missing : {', '.join(ds['labels_missing'])}")

    if len(sys.argv) > 1:
        print("\n=== VERIFYING PROVIDED MANIFEST ===")
        rep = verify_manifest(sys.argv[1])
        print(json.dumps(rep.to_dict(), indent=2))


if __name__ == "__main__":
    main()
