from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medimg_exp.config import ensure_dir, output_root
from medimg_exp.dicom_utils import (
    load_manifest,
    read_dicom_series,
    resolve_series_path,
    save_volume_pair,
    select_first_subtraction_series,
)
from medimg_exp.radiomics_utils import extract_radiomics, save_feature_table
from medimg_exp.segmentation import mask_to_image, save_mask_pair, segment_bright_roi
from medimg_exp.visualization import image_array, save_overlay_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 3: PyRadiomics feature extraction.")
    parser.add_argument("--image", type=Path, default=output_root() / "experiment2" / "subtraction_volume.nii.gz")
    parser.add_argument("--mask", type=Path, default=output_root() / "experiment2" / "tumor_mask.nii.gz")
    parser.add_argument("--subject-id", default=None, help="Optional record label for local feature output")
    parser.add_argument("--output-dir", type=Path, default=output_root() / "experiment3")
    parser.add_argument("--cohort-size", type=int, default=0)
    return parser.parse_args()


def extract_single(
    image_path: Path,
    mask_path: Path,
    subject_id: str | None,
    series_description: str,
) -> dict[str, object]:
    features = extract_radiomics(image_path, mask_path)
    if subject_id:
        features["Subject ID"] = subject_id
    features["Series Description"] = series_description
    return features


def process_cohort(out_dir: Path, cohort_size: int) -> pd.DataFrame:
    manifest = load_manifest()
    sub_df = manifest[
        manifest["Series Description"].fillna("").str.contains("SUB|subtraction", case=False, regex=True)
        & (manifest["Modality"].fillna("").str.upper() == "MR")
        & (pd.to_numeric(manifest["Number of Images"], errors="coerce").fillna(0) >= 5)
    ].copy()
    sub_df["preferred"] = sub_df["Series Description"].fillna("").str.contains(
        "LT SUB|RT SUB", case=False, regex=True
    )
    rows = []
    errors = []
    seen_subjects: set[str] = set()

    for _, row in sub_df.sort_values(["preferred", "Subject ID"], ascending=[False, True]).iterrows():
        subject_id = row["Subject ID"]
        if subject_id in seen_subjects:
            continue
        seen_subjects.add(subject_id)
        subject_dir = ensure_dir(out_dir / "cohort" / f"case_{len(seen_subjects):03d}")
        try:
            series_dir = resolve_series_path(row["File Location"])
            image = read_dicom_series(series_dir)
            array = image_array(image)
            image_nii, _ = save_volume_pair(image, subject_dir / "subtraction_volume")
            mask, seg_summary = segment_bright_roi(array)
            if int(mask.sum()) < 20:
                raise RuntimeError("Mask is too small for reliable feature extraction.")
            mask_image = mask_to_image(mask, image)
            mask_nii, _ = save_mask_pair(mask_image, subject_dir / "tumor_mask")
            save_overlay_png(array, mask, subject_dir / "tumor_mask_overlay.png", f"{subject_id} ROI")
            features = extract_single(image_nii, mask_nii, subject_id, row["Series Description"])
            features["mask_voxels"] = int(mask.sum())
            features["segmentation_threshold"] = seg_summary["threshold"]
            rows.append(features)
            print(f"cohort ok: {len(rows)}/{cohort_size}")
        except Exception as exc:
            errors.append({"case_index": len(seen_subjects), "error": str(exc)})
            print(f"cohort skipped: {len(seen_subjects)}: {exc}")
        if len(rows) >= cohort_size:
            break

    if errors:
        (out_dir / "cohort_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if rows:
        return save_feature_table(rows, out_dir / "cohort_radiomics_features.csv")
    raise RuntimeError("No cohort radiomics features were extracted.")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    if not args.image.exists() or not args.mask.exists():
        raise FileNotFoundError("Run scripts/experiment2_segmentation.py before Experiment 3.")

    features = extract_single(args.image, args.mask, args.subject_id, "subtraction_volume")
    save_feature_table(
        [features],
        out_dir / "radiomics_features.csv",
        out_dir / "radiomics_features.txt",
    )

    summary = {
        "experiment": 3,
        "feature_count": len(features),
    }

    if args.cohort_size > 0:
        cohort_df = process_cohort(out_dir, args.cohort_size)
        summary["cohort_features_csv"] = str(out_dir / "cohort_radiomics_features.csv")
        summary["cohort_size"] = int(len(cohort_df))

    (out_dir / "experiment3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
