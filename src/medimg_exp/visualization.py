from __future__ import annotations

from math import ceil
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


def image_array(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(image).astype(np.float32)


def robust_normalize(array: np.ndarray, low: float = 1, high: float = 99) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    lo, hi = np.percentile(arr[np.isfinite(arr)], [low, high])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def save_text_screenshot(text: str, output_path: Path, title: str = "DICOM Metadata") -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped_lines: list[str] = []
    for line in text.splitlines():
        wrapped_lines.extend(textwrap.wrap(line, width=112) or [""])
    fig_height = max(6, min(16, 0.25 * len(wrapped_lines) + 1.5))
    fig, ax = plt.subplots(figsize=(12, fig_height), dpi=160)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=12)
    ax.text(
        0,
        0.98,
        "\n".join(wrapped_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.5,
        transform=ax.transAxes,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_slice_png(array: np.ndarray, output_path: Path, title: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    z = array.shape[0] // 2
    img = robust_normalize(array[z])
    fig, ax = plt.subplots(figsize=(7, 7), dpi=160)
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{title} - middle slice z={z}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_mosaic_png(array: np.ndarray, output_path: Path, title: str, max_slices: int = 16) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    depth = array.shape[0]
    slice_indices = np.linspace(0, depth - 1, min(max_slices, depth), dtype=int)
    cols = 4
    rows = ceil(len(slice_indices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for ax, z in zip(axes, slice_indices):
        ax.imshow(robust_normalize(array[z]), cmap="gray")
        ax.set_title(f"z={z}", fontsize=9)
        ax.axis("off")
    for ax in axes[len(slice_indices) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_orthogonal_png(array: np.ndarray, output_path: Path, title: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    z, y, x = (dim // 2 for dim in array.shape)
    views = [
        ("Axial", array[z, :, :]),
        ("Coronal", array[:, y, :]),
        ("Sagittal", array[:, :, x]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), dpi=160)
    for ax, (name, view) in zip(axes, views):
        ax.imshow(robust_normalize(view), cmap="gray", aspect="auto")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_overlay_png(array: np.ndarray, mask: np.ndarray, output_path: Path, title: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if mask.any():
        z_counts = mask.reshape(mask.shape[0], -1).sum(axis=1)
        z = int(np.argmax(z_counts))
    else:
        z = array.shape[0] // 2
    base = robust_normalize(array[z])
    overlay = np.ma.masked_where(mask[z] == 0, mask[z])
    fig, ax = plt.subplots(figsize=(7, 7), dpi=160)
    ax.imshow(base, cmap="gray")
    ax.imshow(overlay, cmap="autumn", alpha=0.45)
    ax.set_title(f"{title} - z={z}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
