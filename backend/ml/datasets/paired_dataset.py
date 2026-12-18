"""Paired H&E/IHC dataset loader, manifest verifier, and patient-level leakage-free splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

PUBLIC_DATASET_CATALOG: list[dict[str, Any]] = [
    {
        "id": "ihc4bc",
        "name": "IHC4BC (Immunohistochemistry for Breast Cancer)",
        "cancer_type": "Breast Cancer",
        "url": "https://ihc4bc.github.io/",
        "license": "CC BY-NC-SA 4.0",
        "access": "Public download (non-commercial academic)",
        "paired_he_ihc": True,
        "scale": "~90,000+ paired patches from 231 WSI pairs",
        "labels_available": ["HER2", "Ki-67", "ER", "PR"],
        "labels_missing": ["PD-L1", "Nottingham Cancer Grade (not directly included in patch table)"],
        "recommended_for": "Paired H&E + IHC fusion, HER2 & Ki-67 biomarker prediction",
    },
    {
        "id": "bci",
        "name": "BCI (Breast Cancer Immunohistochemical Image Generation)",
        "cancer_type": "Breast Cancer",
        "url": "https://bupt-ai-cz.github.io/BCI/",
        "license": "BSD-3-Clause (code); academic terms (data)",
        "access": "Public project portal / Grand Challenge",
        "paired_he_ihc": True,
        "scale": "~4,870 registered H&E-HER2 IHC pairs",
        "labels_available": ["HER2 (0, 1+, 2+, 3+)"],
        "labels_missing": ["Ki-67", "PD-L1", "Cancer Grade"],
        "recommended_for": "Paired H&E-to-HER2 multimodal fusion & HER2 scoring",
    },
    {
        "id": "mist",
        "name": "MIST (Multi-IHC Stain Translation)",
        "cancer_type": "Breast Cancer",
        "url": "https://github.com/lifangda01/AdaptiveSupervisedPatchNCE",
        "license": "See repository license (verify academic/non-commercial terms)",
        "access": "Public GitHub links",
        "paired_he_ihc": True,
        "scale": "22,000+ 1024x1024 paired patches (HER2, Ki-67, ER, PR)",
        "labels_available": ["Stain-type pairing (HER2, Ki-67, ER, PR)"],
        "labels_missing": ["PD-L1", "Patient-level Cancer Grade"],
        "recommended_for": "Cross-stain representation alignment & fusion pretraining",
    },
    {
        "id": "ignite",
        "name": "IGNITE Data Toolkit (NSCLC H&E + PD-L1)",
        "cancer_type": "Non-Small Cell Lung Cancer (NSCLC)",
        "url": "https://github.com/DIAGNijmegen/ignite-data-toolkit",
        "license": "CC BY-NC-SA 4.0",
        "access": "Public Zenodo / GitHub",
        "paired_he_ihc": True,
        "scale": "887 annotated ROIs from 155 patients",
        "labels_available": ["PD-L1 positive tumor cells", "Tissue compartments"],
        "labels_missing": ["HER2", "Ki-67", "Breast Nottingham Grade"],
        "recommended_for": "Dedicated PD-L1 H&E/IHC research (separate lung cancer cohort)",
    },
    {
        "id": "tcga_brca",
        "name": "TCGA-BRCA (GDC + TCIA / cBioPortal)",
        "cancer_type": "Breast Cancer",
        "url": "https://portal.gdc.cancer.gov/projects/TCGA-BRCA",
        "license": "Open-access controlled/public tiers (dbGaP for raw seq; WSIs/clinical open)",
        "access": "GDC Data Portal / TCIA / cBioPortal",
        "paired_he_ihc": False,
        "scale": "~1,098 cases (primarily H&E diagnostic WSIs + clinical tables)",
        "labels_available": ["Cancer Grade / Stage", "ER", "PR", "HER2"],
        "labels_missing": ["Paired IHC WSIs", "Routine Ki-67 column", "Routine PD-L1 score"],
        "recommended_for": "H&E-only cancer grading baseline & clinical HER2 validation",
    },
    {
        "id": "cptac_brca",
        "name": "CPTAC-BRCA (TCIA + GDC)",
        "cancer_type": "Breast Cancer",
        "url": "https://www.cancerimagingarchive.net/",
        "license": "TCIA Open Access / CC BY 3.0-4.0 (per collection)",
        "access": "Public TCIA / GDC",
        "paired_he_ihc": False,
        "scale": "Proteogenomics cohort with H&E slides & clinical metadata",
        "labels_available": ["Cancer Grade/Stage", "Proteomic markers", "ER/PR/HER2"],
        "labels_missing": ["Paired routine IHC WSI panels for all cases"],
        "recommended_for": "External validation of H&E baseline & molecular subtype research",
    },
]

REQUIRED_COLUMNS = {"patient_id", "sample_id", "he_path"}
OPTIONAL_LABEL_COLUMNS = ("cancer_grade", "her2", "ki67", "pdl1")


@dataclass
class DatasetVerificationReport:
    valid: bool
    total_rows: int
    unique_patients: int
    paired_rows: int
    missing_he_files: int
    missing_ihc_files: int
    duplicate_he_hashes: int
    label_distributions: dict[str, dict[str, int]]
    warnings: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_rows": self.total_rows,
            "unique_patients": self.unique_patients,
            "paired_rows": self.paired_rows,
            "missing_he_files": self.missing_he_files,
            "missing_ihc_files": self.missing_ihc_files,
            "duplicate_he_hashes": self.duplicate_he_hashes,
            "label_distributions": self.label_distributions,
            "warnings": self.warnings,
            "errors": self.errors,
        }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_csv: str | Path, check_hashes: bool = True) -> DatasetVerificationReport:
    """Validate dataset manifest integrity, file existence, duplicates, and label distributions."""
    csv_path = Path(manifest_csv)
    if not csv_path.is_file():
        return DatasetVerificationReport(
            valid=False,
            total_rows=0,
            unique_patients=0,
            paired_rows=0,
            missing_he_files=0,
            missing_ihc_files=0,
            duplicate_he_hashes=0,
            label_distributions={},
            warnings=[],
            errors=[f"Manifest file not found: {csv_path}"],
        )

    df = pd.read_csv(csv_path)
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        errors.append(f"Missing required columns: {sorted(missing_cols)}")
        return DatasetVerificationReport(
            valid=False,
            total_rows=len(df),
            unique_patients=0,
            paired_rows=0,
            missing_he_files=0,
            missing_ihc_files=0,
            duplicate_he_hashes=0,
            label_distributions={},
            warnings=warnings,
            errors=errors,
        )

    missing_he = 0
    missing_ihc = 0
    paired = 0
    seen_hashes: set[str] = set()
    dup_hashes = 0
    base_dir = csv_path.parent

    for _, row in df.iterrows():
        he_p = Path(str(row["he_path"]))
        if not he_p.is_absolute():
            he_p = base_dir / he_p
        if not he_p.is_file():
            missing_he += 1
        elif check_hashes:
            digest = _file_sha256(he_p)
            if digest in seen_hashes:
                dup_hashes += 1
            else:
                seen_hashes.add(digest)

        if "ihc_path" in df.columns and pd.notna(row.get("ihc_path")) and str(row["ihc_path"]).strip():
            ihc_p = Path(str(row["ihc_path"]))
            if not ihc_p.is_absolute():
                ihc_p = base_dir / ihc_p
            if not ihc_p.is_file():
                missing_ihc += 1
            elif he_p.is_file():
                paired += 1

    if missing_he > 0:
        errors.append(f"{missing_he} H&E file(s) referenced in manifest do not exist.")
    if missing_ihc > 0:
        warnings.append(f"{missing_ihc} IHC file(s) referenced in manifest do not exist.")
    if dup_hashes > 0:
        warnings.append(f"{dup_hashes} duplicate H&E file hash(es) detected — check for duplicate sample leakage.")
    if "ihc_path" not in df.columns or paired == 0:
        warnings.append("No verified paired H&E/IHC rows found. Multimodal fusion training requires paired data.")

    if "sample_id" in df.columns and df["sample_id"].duplicated().any():
        warnings.append("Duplicate sample_id values detected; ensure patient-level splitting is enforced.")

    distributions: dict[str, dict[str, int]] = {}
    for col in OPTIONAL_LABEL_COLUMNS:
        if col in df.columns:
            vc = df[col].dropna().astype(str).value_counts().to_dict()
            distributions[col] = {str(k): int(v) for k, v in vc.items()}
        else:
            warnings.append(f"Label column '{col}' is absent; head '{col}' cannot be trained on this dataset.")

    return DatasetVerificationReport(
        valid=len(errors) == 0,
        total_rows=int(len(df)),
        unique_patients=int(df["patient_id"].nunique()),
        paired_rows=int(paired),
        missing_he_files=int(missing_he),
        missing_ihc_files=int(missing_ihc),
        duplicate_he_hashes=int(dup_hashes),
        label_distributions=distributions,
        warnings=warnings,
        errors=errors,
    )


def split_manifest_by_patient(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows into train/val/test strictly grouped by `patient_id` to prevent leakage."""
    if "patient_id" not in df.columns:
        raise ValueError("Manifest must contain a 'patient_id' column for leakage-free splitting.")

    unique_patients = df["patient_id"].nunique()
    if unique_patients < 3:
        raise ValueError("At least 3 unique patients are required for train/val/test splitting.")

    groups = df["patient_id"].astype(str).values
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(df, groups=groups))
    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    adjusted_val = val_size / max(1.0 - test_size, 1e-6)
    adjusted_val = min(max(adjusted_val, 0.05), 0.5)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=adjusted_val, random_state=seed + 1)
    train_idx, val_idx = next(gss_val.split(df_trainval, groups=df_trainval["patient_id"].astype(str).values))
    df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
    df_val = df_trainval.iloc[val_idx].reset_index(drop=True)

    # Assert zero patient overlap mathematically
    p_train = set(df_train["patient_id"].astype(str))
    p_val = set(df_val["patient_id"].astype(str))
    p_test = set(df_test["patient_id"].astype(str))
    assert p_train.isdisjoint(p_val), "Patient leakage detected between train and val!"
    assert p_train.isdisjoint(p_test), "Patient leakage detected between train and test!"
    assert p_val.isdisjoint(p_test), "Patient leakage detected between val and test!"

    return df_train, df_val, df_test


def _build_torch_dataset_classes():
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms

    def default_transform(image_size: int = 224, augment: bool = False):
        ops = [transforms.Resize((image_size, image_size))]
        if augment:
            ops.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                ]
            )
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transforms.Compose(ops)

    class PairedHistopathologyDataset(Dataset):
        """Dataset yielding paired H&E and IHC tensors with optional multi-task labels."""

        def __init__(
            self,
            df: pd.DataFrame,
            root_dir: str | Path | None = None,
            image_size: int = 224,
            augment: bool = False,
            label_maps: dict[str, dict[str, int]] | None = None,
            require_ihc: bool = True,
        ) -> None:
            self.df = df.reset_index(drop=True)
            self.root_dir = Path(root_dir) if root_dir else None
            self.transform = default_transform(image_size=image_size, augment=augment)
            self.label_maps = label_maps or {}
            self.require_ihc = require_ihc

        def __len__(self) -> int:
            return len(self.df)

        def _resolve(self, p: str) -> Path:
            path = Path(p)
            if not path.is_absolute() and self.root_dir is not None:
                return self.root_dir / path
            return path

        def _encode_label(self, col: str, val: Any) -> int:
            if pd.isna(val):
                return -100
            if col in self.label_maps:
                return int(self.label_maps[col].get(str(val), -100))
            try:
                return int(val)
            except Exception:
                return -100

        def __getitem__(self, idx: int) -> dict[str, Any]:
            row = self.df.iloc[idx]
            he_img = Image.open(self._resolve(str(row["he_path"]))).convert("RGB")
            he_tensor = self.transform(he_img)

            sample: dict[str, Any] = {
                "he": he_tensor,
                "patient_id": str(row["patient_id"]),
                "sample_id": str(row["sample_id"]),
                "has_ihc": False,
                "labels": {},
            }

            if "ihc_path" in self.df.columns and pd.notna(row.get("ihc_path")) and str(row["ihc_path"]).strip():
                ihc_img = Image.open(self._resolve(str(row["ihc_path"]))).convert("RGB")
                sample["ihc"] = self.transform(ihc_img)
                sample["has_ihc"] = True
            elif self.require_ihc:
                raise ValueError(
                    f"Sample '{row['sample_id']}' is missing a paired IHC image. "
                    "Set require_ihc=False for H&E-only baseline training."
                )

            for col in OPTIONAL_LABEL_COLUMNS:
                if col in self.df.columns:
                    sample["labels"][col] = torch.tensor(self._encode_label(col, row[col]), dtype=torch.long)
                else:
                    sample["labels"][col] = torch.tensor(-100, dtype=torch.long)

            return sample

    return PairedHistopathologyDataset, default_transform


def get_paired_dataset_class():
    return _build_torch_dataset_classes()


def preprocess_pil_to_tensor(img: Image.Image | np.ndarray, image_size: int = 224):
    """Convert PIL Image or HxWx3 RGB numpy array to normalized PyTorch tensor (1, 3, H, W)."""
    from torchvision import transforms

    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return tfm(img.convert("RGB")).unsqueeze(0)
