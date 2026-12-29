"""Render axial BraTS NIfTIs in memory for NeuroQA."""

import numpy as np
import SimpleITK as sitk
from PIL import Image


def read_volume(path):
    # SimpleITK returns (z, y, x), the ordering used by UniBrain3D.
    volume = sitk.GetArrayFromImage(sitk.ReadImage(str(path), sitk.sitkFloat32))
    if volume.ndim != 3 or not np.isfinite(volume).all() or volume.max() <= 0:
        raise ValueError(f"Expected a finite 3D scan with foreground in {path}")
    return volume


def as_video(volume, max_frames=121):
    """UniBrain3D volume window and Lance validation sampling, returned as THWC."""
    positive = volume > 0
    values = volume[positive]
    lo, hi = np.percentile(values, [0, 99.5]).astype(np.float32)
    frames = np.zeros(volume.shape, dtype=np.uint8)
    frames[positive] = np.clip(np.rint((values - lo) / max(hi - lo, 1e-6) * 255), 1, 255)

    # Lance takes a centered window at nominal 24 fps, samples at 12 fps
    # and aligns the length to 4k + 1 for the temporal downsampling layers.
    depth = min(len(frames), 2 * max_frames)
    start = (len(frames) - depth) // 2
    count = max(1, (round((depth + 0.1) / 2) - 1) // 4 * 4 + 1)
    sampled = frames[start : start + 2 * count : 2]
    return np.repeat(sampled[..., None], 3, axis=-1)


def as_images(volume, n_slices=16):
    """BrainTRACE save_multi_slice_contiguous, without intermediate PNGs."""
    images = []
    for i in range(n_slices):
        index = round(i * (len(volume) - 1) / max(n_slices - 1, 1))
        plane = volume[index].astype(np.float64)
        positive = plane[plane > 0]
        lo, hi = np.percentile(positive, [0, 99.5]) if positive.size else (plane.min(), plane.max())
        pixels = np.clip((plane - lo) / max(hi - lo, 1e-6), 0, 1)
        # rot90 on nibabel's (x, y) plane equals flipud on SimpleITK's (y, x).
        image = Image.fromarray((np.flipud(pixels) * 255).astype(np.uint8))
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        images.append(image.convert("RGB"))
    return images
