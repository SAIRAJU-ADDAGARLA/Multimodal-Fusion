"""Download official IGNITE NSCLC H&E + PD-L1 dataset files from Zenodo (DOI: 10.5281/zenodo.15674785).

License: CC BY-NC-SA 4.0 (academic non-commercial use).
Files available on Zenodo:
  - data_overview.csv   (255 KB)
  - he_label_map.json   (413 B)
  - annotations.zip     (30.5 MB)
  - images.zip          (5.7 GB) -> downloaded only when `--download-images` is passed.

Usage:
  python scripts/download_ignite_pdl1.py                   # metadata + annotations only (~31 MB)
  python scripts/download_ignite_pdl1.py --download-images # full dataset including 5.7 GB images
"""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from urllib.request import urlopen, urlretrieve

ZENODO_RECORD_ID = "15674785"
BASE_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "IGNITE"

FILES_META = ["data_overview.csv", "he_label_map.json", "annotations.zip"]
FILES_IMAGES = ["images.zip"]


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    pct = min(100.0, (block_num * block_size / total_size) * 100.0)
    mb_done = (block_num * block_size) / (1024 * 1024)
    mb_tot = total_size / (1024 * 1024)
    print(f"\r  {pct:5.1f}% ({mb_done:.1f} / {mb_tot:.1f} MB)", end="", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download IGNITE H&E + PD-L1 dataset from Zenodo.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--download-images", action="store_true", help="Also download 5.7 GB images.zip")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = FILES_META + (FILES_IMAGES if args.download_images else [])

    # Fetch exact expected file sizes from Zenodo API so partial downloads are detected & resumed
    expected_sizes: dict[str, int] = {}
    try:
        meta = json.loads(urlopen(f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}", timeout=20).read().decode("utf-8"))
        for f in meta.get("files", []):
            expected_sizes[f["key"]] = int(f["size"])
    except Exception:
        pass

    for fname in targets:
        dst = out_dir / fname
        expected = expected_sizes.get(fname)
        if dst.is_file() and expected and dst.stat().st_size == expected:
            print(f"[SKIP] Verified complete download: {dst.name} ({expected / (1024*1024):.1f} MB)")
        else:
            url = f"{BASE_URL}/{fname}?download=1"
            if dst.is_file() and expected and dst.stat().st_size < expected:
                print(f"[RESUME] {fname} ({dst.stat().st_size / (1024*1024):.1f} / {expected / (1024*1024):.1f} MB)...")
                subprocess.run(["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(dst), url], check=True)
            else:
                print(f"[DOWNLOAD] {fname} from Zenodo record {ZENODO_RECORD_ID}...")
                urlretrieve(url, dst, reporthook=_progress)
                print()
        if fname.endswith(".zip"):
            extract_dir = out_dir / fname.replace(".zip", "")
            if not extract_dir.is_dir():
                print(f"[EXTRACT] {fname}...")
                with zipfile.ZipFile(dst, "r") as zf:
                    zf.extractall(extract_dir)

    print(f"\n[OK] IGNITE files ready in: {out_dir}")
    print("[NOTE] IGNITE is an NSCLC (lung cancer) PD-L1 cohort — keep checkpoints separate from breast cancer (BCI/IHC4BC).")
    if not args.download_images:
        print("[NEXT] Re-run with `--download-images` when ready to download the 5.7 GB images.zip archive.")


if __name__ == "__main__":
    main()
