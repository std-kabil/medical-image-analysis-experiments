from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medimg_exp.config import ensure_dir, output_root
from medimg_exp.dicom_utils import (
    image_summary,
    load_manifest,
    read_dicom_series,
    resolve_series_path,
    save_volume_pair,
    select_first_subtraction_series,
)
from medimg_exp.segmentation import mask_to_image, save_mask_pair, segment_bright_roi
from medimg_exp.visualization import image_array, save_mosaic_png, save_overlay_png, save_orthogonal_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 2: subtraction-image tumor segmentation.")
    parser.add_argument("--subject-id", default=None, help="Optional local manifest record filter")
    parser.add_argument("--output-dir", type=Path, default=output_root() / "experiment2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    manifest = load_manifest()
    row = select_first_subtraction_series(manifest, subject_id=args.subject_id)
    series_dir = resolve_series_path(row["File Location"])

    image = read_dicom_series(series_dir)
    array = image_array(image)
    image_nii, image_nrrd = save_volume_pair(image, out_dir / "subtraction_volume")

    mask, seg_summary = segment_bright_roi(array)
    mask_image = mask_to_image(mask, image)
    mask_nii, mask_nrrd = save_mask_pair(mask_image, out_dir / "tumor_mask")

    save_mosaic_png(array, out_dir / "subtraction_mosaic.png", row["Series Description"])
    save_orthogonal_png(array, out_dir / "subtraction_orthogonal_view.png", "Subtraction volume")
    save_overlay_png(array, mask, out_dir / "tumor_mask_overlay.png", "Automated tumor ROI")

    label_stats = sitk.LabelShapeStatisticsImageFilter()
    label_stats.Execute(mask_image)
    if label_stats.HasLabel(1):
        seg_summary["physical_size_mm3"] = float(label_stats.GetPhysicalSize(1))
        seg_summary["bounding_box"] = list(label_stats.GetBoundingBox(1))

    summary = {
        "experiment": 2,
        "image_summary": image_summary(image),
        "segmentation": seg_summary,
    }
    (out_dir / "experiment2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
