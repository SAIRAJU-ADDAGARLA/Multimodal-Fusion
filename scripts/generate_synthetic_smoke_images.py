"""Create clearly labeled synthetic tissue-like PNG fixtures for SOFTWARE TESTING ONLY.

These images are NOT real histopathology data and must NEVER be used to claim model accuracy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def generate_test_image(size: int, mode: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), (242, 238, 244), dtype=np.uint8)

    # Draw simple cell-like blobs mimicking tissue foreground vs white background
    n_cells = 180
    for _ in range(n_cells):
        cx = int(rng.integers(24, size - 24))
        cy = int(rng.integers(24, size - 24))
        r = int(rng.integers(6, 22))
        if mode == "HE":
            # Pink eosin cytoplasm + purple hematoxylin nuclei
            cv2.circle(canvas, (cx, cy), r + 6, (218, 152, 188), -1)
            cv2.circle(canvas, (cx, cy), r, (108, 62, 145), -1)
        else:
            # Blue hematoxylin counterstain + brown DAB staining blobs
            cv2.circle(canvas, (cx, cy), r + 6, (175, 198, 222), -1)
            cv2.circle(canvas, (cx, cy), r, (132, 82, 42), -1)

    noise = rng.integers(-8, 9, size=(size, size, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return canvas


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "software_test_fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    he = generate_test_image(512, "HE", seed=101)
    ihc = generate_test_image(512, "IHC", seed=101)
    Image.fromarray(he).save(out_dir / "TEST_ONLY_synthetic_he.png")
    Image.fromarray(ihc).save(out_dir / "TEST_ONLY_synthetic_ihc.png")
    print(f"[OK] Saved software-test-only synthetic fixtures to {out_dir}")


if __name__ == "__main__":
    main()
