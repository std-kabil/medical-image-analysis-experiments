from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medimg_exp.config import ensure_dir, output_root
from medimg_exp.dicom_utils import (
    dicom_dataset,
    dicom_summary_text,
    image_summary,
    list_dicom_files,
    load_manifest,
    read_dicom_series,
    resolve_series_path,
    save_volume_pair,
    select_series,
)
from medimg_exp.visualization import (
    image_array,
    save_mosaic_png,
    save_orthogonal_png,
    save_slice_png,
    save_text_screenshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: DICOM visualization and conversion.")
    parser.add_argument("--subject-id", default=None, help="Optional local manifest record filter")
    parser.add_argument("--series-contains", default="T1 Axial post fat sat")
    parser.add_argument("--output-dir", type=Path, default=output_root() / "experiment1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    manifest = load_manifest()

    try:
        row = select_series(
            manifest,
            subject_id=args.subject_id,
            contains=args.series_contains,
            min_images=10,
        )
    except ValueError:
        row = select_series(
            manifest,
            subject_id=args.subject_id,
            contains=["T1 Sagittal post", "T1 post", "post fat sat"],
            min_images=10,
        )

    series_dir = resolve_series_path(row["File Location"])
    dicom_files = list_dicom_files(series_dir)
    ds = dicom_dataset(series_dir)
    summary_text = dicom_summary_text(ds, series_dir, len(dicom_files))
    metadata_txt = out_dir / "dicom_metadata.txt"
    metadata_txt.write_text(summary_text, encoding="utf-8")
    save_text_screenshot(summary_text, out_dir / "dicom_metadata_screenshot.png")

    image = read_dicom_series(series_dir)
    array = image_array(image)
    nii_path, nrrd_path = save_volume_pair(image, out_dir / "selected_series_volume")

    save_slice_png(array, out_dir / "middle_slice.png", row["Series Description"])
    save_mosaic_png(array, out_dir / "dicom_slice_mosaic.png", row["Series Description"])
    save_orthogonal_png(array, out_dir / "volume_orthogonal_view.png", "3D volume orthogonal view")

    summary = {
        "experiment": 1,
        "dicom_file_count": len(dicom_files),
        "image_summary": image_summary(image),
    }
    (out_dir / "experiment1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
