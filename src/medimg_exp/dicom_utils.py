from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import pydicom
import SimpleITK as sitk

from .config import data_root, manifest_csv


IMPORTANT_DICOM_TAGS = [
    "StudyDescription",
    "SeriesDescription",
    "Modality",
    "Manufacturer",
    "MagneticFieldStrength",
    "SliceThickness",
    "PixelSpacing",
    "Rows",
    "Columns",
    "ImagePositionPatient",
    "ImageOrientationPatient",
]


def load_manifest() -> pd.DataFrame:
    df = pd.read_csv(manifest_csv())
    df["Number of Images"] = pd.to_numeric(df["Number of Images"], errors="coerce")
    return df


def resolve_series_path(file_location: str) -> Path:
    rel = file_location.replace("\\", "/")
    if rel.startswith("./"):
        rel = rel[2:]
    return data_root() / rel


def list_dicom_files(series_dir: Path) -> list[Path]:
    return sorted(series_dir.glob("*.dcm"))


def select_series(
    manifest: pd.DataFrame,
    subject_id: str | None = None,
    contains: str | Iterable[str] | None = None,
    modality: str = "MR",
    min_images: int = 1,
) -> pd.Series:
    df = manifest.copy()
    if modality:
        df = df[df["Modality"].fillna("").str.upper() == modality.upper()]
    if subject_id:
        df = df[df["Subject ID"] == subject_id]
    if contains:
        terms = [contains] if isinstance(contains, str) else list(contains)
        pattern = "|".join(term for term in terms if term)
        df = df[df["Series Description"].fillna("").str.contains(pattern, case=False, regex=True)]
    df = df[df["Number of Images"].fillna(0) >= min_images]
    if df.empty:
        raise ValueError(
            f"No series found for subject={subject_id!r}, contains={contains!r}, "
            f"modality={modality!r}, min_images={min_images}."
        )
    return df.sort_values(["Subject ID", "Number of Images"], ascending=[True, False]).iloc[0]


def select_first_subtraction_series(manifest: pd.DataFrame, subject_id: str | None = None) -> pd.Series:
    df = manifest.copy()
    if subject_id:
        df = df[df["Subject ID"] == subject_id]
    df = df[df["Modality"].fillna("").str.upper() == "MR"]
    df = df[df["Series Description"].fillna("").str.contains("SUB|subtraction", case=False, regex=True)]
    df = df[df["Number of Images"].fillna(0) >= 5]
    if df.empty:
        raise ValueError(f"No subtraction MR series found for subject={subject_id!r}.")
    df = df.assign(
        preferred=df["Series Description"].fillna("").str.contains("LT SUB|RT SUB", case=False, regex=True)
    )
    return df.sort_values(["preferred", "Number of Images"], ascending=[False, False]).iloc[0]


def dicom_dataset(series_dir: Path) -> pydicom.dataset.FileDataset:
    files = list_dicom_files(series_dir)
    if not files:
        raise FileNotFoundError(f"No DICOM files found in {series_dir}")
    return pydicom.dcmread(str(files[0]), stop_before_pixels=True)


def dicom_summary_text(ds: pydicom.dataset.Dataset, series_dir: Path, image_count: int) -> str:
    lines = [
        "Selected DICOM Series",
        f"DICOM files: {image_count}",
        "",
        "Metadata",
    ]
    for tag in IMPORTANT_DICOM_TAGS:
        value = getattr(ds, tag, "NA")
        lines.append(f"{tag}: {value}")
    return "\n".join(lines)


def read_dicom_series(series_dir: Path) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(series_dir))
    if series_ids:
        files = reader.GetGDCMSeriesFileNames(str(series_dir), series_ids[0])
    else:
        files = [str(path) for path in list_dicom_files(series_dir)]
    if not files:
        raise FileNotFoundError(f"No readable DICOM files found in {series_dir}")
    reader.SetFileNames(files)
    return reader.Execute()


def save_volume_pair(image: sitk.Image, output_base: Path) -> tuple[Path, Path]:
    nii_path = output_base.with_suffix(".nii.gz")
    nrrd_path = output_base.with_suffix(".nrrd")
    sitk.WriteImage(image, str(nii_path))
    sitk.WriteImage(image, str(nrrd_path))
    return nii_path, nrrd_path


def image_summary(image: sitk.Image) -> dict[str, object]:
    return {
        "size_xyz": list(image.GetSize()),
        "spacing_xyz": [float(x) for x in image.GetSpacing()],
        "origin_xyz": [float(x) for x in image.GetOrigin()],
        "direction": [float(x) for x in image.GetDirection()],
    }
