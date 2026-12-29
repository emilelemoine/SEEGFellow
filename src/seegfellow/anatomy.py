"""Brain regions: their names, which one a point is in, and the surface of each hemisphere."""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from seegfellow.scans import InvalidScan
from seegfellow.surface import save_surface, surface_of
from seegfellow.volume import Volume

BACKGROUND = 0
HEMISPHERE_LABELS = {
    "lh": (2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26, 28, *range(1001, 1036)),
    "rh": (41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, *range(2001, 2036)),
}
SURFACE_BLUR_VOXELS = 0.7
MIN_NAMED_SHARE = 0.9  # of the labelled voxels; a few of aseg have no name in SynthSeg
NOT_LABELS = (
    "This file does not hold brain regions with FreeSurfer's label numbers. "
    "Choose a segmentation such as aseg, aparc+aseg or the output of SynthSeg."
)


@cache
def region_names() -> dict[int, str]:
    """FreeSurfer's name for each label number of SynthSeg."""
    text = files("seegfellow").joinpath("region_names.json").read_text(encoding="utf-8")
    return {int(label): name for label, name in json.loads(text).items()}


def label_points(points: np.ndarray, segmentation: Volume) -> list[str]:
    """The region at each world position (N, 3): that of the nearest voxel."""
    names = region_names()
    voxels = np.rint(segmentation.to_voxel(points)).astype(int)
    is_inside = np.all((voxels >= 0) & (voxels < segmentation.data.shape), axis=1)
    labels = np.full(len(voxels), BACKGROUND)
    labels[is_inside] = segmentation.data[tuple(voxels[is_inside].T)]
    return [names.get(label, f"label {label}") for label in labels.tolist()]


def hemisphere_surfaces(segmentation: Volume, out_dir: Path) -> dict[str, Path]:
    """Write the outside of each hemisphere, in the segmentation's world."""
    paths = {}
    for side, labels in HEMISPHERE_LABELS.items():
        mask = Volume(np.isin(segmentation.data, labels), segmentation.affine)
        paths[side] = out_dir / f"{side}.gii"
        save_surface(*surface_of(mask, SURFACE_BLUR_VOXELS), paths[side])
    return paths


def as_segmentation(volume: Volume) -> Volume:
    """The volume with whole label numbers; raises `InvalidScan` unless they are FreeSurfer's."""
    labels = np.rint(volume.data).astype(np.int32)
    is_brain = labels != BACKGROUND
    is_named = np.isin(labels, list(region_names())) & is_brain
    has_both_sides = all(np.isin(labels, side).any() for side in HEMISPHERE_LABELS.values())
    is_whole = np.array_equal(labels, volume.data)
    if not (is_whole and has_both_sides and is_named.sum() >= MIN_NAMED_SHARE * is_brain.sum()):
        raise InvalidScan(NOT_LABELS)
    return Volume(labels, volume.affine)
