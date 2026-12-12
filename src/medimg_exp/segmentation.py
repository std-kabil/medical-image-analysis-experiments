from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage import filters, measure, morphology

from .visualization import robust_normalize


def segment_bright_roi(array: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    norm = robust_normalize(array)
    smooth = ndi.gaussian_filter(norm, sigma=(0.4, 1.0, 1.0))
    finite = smooth[np.isfinite(smooth)]
    otsu = float(filters.threshold_otsu(finite)) if finite.size else 0.5
    pct = float(np.percentile(finite, 98.5)) if finite.size else 0.75
    threshold = max(otsu, pct)
    candidate = smooth >= threshold

    min_size = max(20, int(candidate.size * 0.00002))
    candidate = morphology.remove_small_objects(candidate, max_size=min_size)
    candidate = ndi.binary_closing(candidate, iterations=1)
    candidate = ndi.binary_opening(candidate, iterations=1)

    labels = measure.label(candidate)
    props = measure.regionprops(labels, intensity_image=smooth)
    max_reasonable = candidate.size * 0.15
    selected_label = 0
    selected_score = -np.inf

    z_dim, y_dim, x_dim = smooth.shape
    for prop in props:
        if prop.area < min_size or prop.area > max_reasonable:
            continue
        bbox = prop.bbox
        z_span = bbox[3] - bbox[0]
        y_span = bbox[4] - bbox[1]
        x_span = bbox[5] - bbox[2]
        bbox_volume = max(1, z_span * y_span * x_span)
        fill_ratio = float(prop.area / bbox_volume)
        _, centroid_y, centroid_x = prop.centroid
        edge_distance = min(centroid_x, x_dim - centroid_x, centroid_y, y_dim - centroid_y)
        edge_penalty = 0.65 if edge_distance < 0.04 * max(y_dim, x_dim) else 1.0
        body_wall_penalty = 0.55 if centroid_y > 0.72 * y_dim else 1.0
        intensity_mean = float(prop.intensity_mean if hasattr(prop, "intensity_mean") else prop.mean_intensity)
        score = intensity_mean * np.sqrt(prop.area) * (fill_ratio ** 0.25) * edge_penalty * body_wall_penalty
        if score > selected_score:
            selected_score = score
            selected_label = int(prop.label)

    if selected_label == 0:
        fallback_threshold = float(np.percentile(finite, 99.3)) if finite.size else threshold
        candidate = smooth >= fallback_threshold
        candidate = morphology.remove_small_objects(candidate, max_size=min_size)
        labels = measure.label(candidate)
        props = measure.regionprops(labels, intensity_image=smooth)
        if props:
            selected_label = int(
                max(
                    props,
                    key=lambda p: float(p.intensity_mean if hasattr(p, "intensity_mean") else p.mean_intensity)
                    * p.area,
                ).label
            )
        threshold = fallback_threshold

    mask = labels == selected_label
    if mask.any():
        for z in range(mask.shape[0]):
            mask[z] = ndi.binary_fill_holes(mask[z])
        mask = ndi.binary_closing(mask, iterations=1)

    summary = {
        "threshold": threshold,
        "candidate_components": len(props),
        "selected_label": selected_label,
        "mask_voxels": int(mask.sum()),
        "mask_fraction": float(mask.mean()),
    }
    return mask.astype(np.uint8), summary


def mask_to_image(mask: np.ndarray, reference_image: sitk.Image) -> sitk.Image:
    mask_image = sitk.GetImageFromArray(mask.astype(np.uint8))
    mask_image.CopyInformation(reference_image)
    return mask_image


def save_mask_pair(mask_image: sitk.Image, output_base: Path) -> tuple[Path, Path]:
    nii_path = output_base.with_suffix(".nii.gz")
    nrrd_path = output_base.with_suffix(".nrrd")
    sitk.WriteImage(mask_image, str(nii_path))
    sitk.WriteImage(mask_image, str(nrrd_path))
    return nii_path, nrrd_path
