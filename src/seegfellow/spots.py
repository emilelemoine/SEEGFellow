"""Contact-like blobs of metal in a whole CT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

from seegfellow.model import PlacementParams
from seegfellow.volume import Volume

CROP_MARGIN_MM = 5.0
HEAD_MIN_HU = -300.0
DEPTH_GRID_MM = 2.0
AIR_HU = -1024.0


@dataclass(frozen=True)
class Spot:
    position: np.ndarray  # (3,) world mm, sub-voxel
    peak_hu: float


def find_spots(ct: Volume, params: PlacementParams) -> list[Spot]:
    """Every blob of metal, with no electrode model. Used to find and fit shafts."""
    voxel = ct.voxel_size()
    box = _metal_box(ct.data >= params.metal_hu, np.ceil(CROP_MARGIN_MM / voxel).astype(int))
    if box is None:
        return []
    raw = ct.data[box].astype(np.float32)
    smooth = ndimage.gaussian_filter(raw, params.spot_sigma_mm / voxel)

    is_peak = (smooth == ndimage.maximum_filter(smooth, size=3)) & (raw >= params.metal_hu)
    peaks = np.argwhere(is_peak)
    ball = _ball_offsets(voxel, params.spot_min_separation_mm)
    around = np.clip(peaks[:, None, :] + ball, 0, np.array(raw.shape) - 1)
    values = smooth[tuple(peaks.T)]
    is_highest = values >= smooth[tuple(np.moveaxis(around, -1, 0))].max(axis=1)
    peaks, around, values = peaks[is_highest], around[is_highest], values[is_highest]

    keep = _without_ties(peaks * voxel, values, params.spot_min_separation_mm)
    around = around[keep]
    hu = raw[tuple(np.moveaxis(around, -1, 0))].astype(np.float64)
    # The small constant keeps the centroid defined for a peak of exactly metal_hu.
    weights = np.maximum(hu - params.metal_hu, 0) + 1e-6
    centroids = np.einsum("nb,nbc->nc", weights, around) / weights.sum(axis=1, keepdims=True)
    voxels = centroids + [s.start for s in box]
    world = voxels @ ct.affine[:3, :3].T + ct.affine[:3, 3]
    return [Spot(p, float(h)) for p, h in zip(world, hu.max(axis=1), strict=True)]


def head_mask(ct: Volume) -> Volume:
    """What belongs to the head, on a 2 mm grid."""
    step = DEPTH_GRID_MM / ct.voxel_size()
    shape = tuple(int(n) for n in np.floor((np.array(ct.data.shape) - 1) / step) + 1)
    coarse = ndimage.affine_transform(
        ct.data, step, output_shape=shape, output=np.float32, order=1, cval=AIR_HU
    )
    labels = np.zeros(shape, dtype=np.int32)
    ndimage.label(coarse > HEAD_MIN_HU, output=labels)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # the background
    head = ndimage.binary_fill_holes(labels == sizes.argmax())
    return Volume(np.asarray(head), ct.affine @ np.diag([*step, 1.0]))


def head_depth(ct: Volume) -> Volume:
    """Distance in mm from each place in the head to the head surface, 0 outside it."""
    head = head_mask(ct)
    depth = ndimage.distance_transform_edt(head.data, sampling=DEPTH_GRID_MM)
    return Volume(np.asarray(depth), head.affine)


def _metal_box(metal: np.ndarray, margin: np.ndarray) -> tuple[slice, ...] | None:
    box = []
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        filled = np.flatnonzero(metal.any(axis=others))
        if len(filled) == 0:
            return None
        box.append(slice(max(filled[0] - margin[axis], 0), filled[-1] + margin[axis] + 1))
    return tuple(box)


def _ball_offsets(voxel: np.ndarray, radius_mm: float) -> np.ndarray:
    reach = np.floor(radius_mm / voxel).astype(int)
    offsets = np.stack(np.meshgrid(*(np.arange(-r, r + 1) for r in reach), indexing="ij"), -1)
    offsets = offsets.reshape(-1, 3)
    return offsets[np.linalg.norm(offsets * voxel, axis=1) <= radius_mm]


def _without_ties(positions: np.ndarray, values: np.ndarray, separation_mm: float) -> np.ndarray:
    """Indices left after dropping equal maxima that are too close, as inside large metal."""
    dropped = np.zeros(len(positions), dtype=bool)
    neighbours = KDTree(positions).query_ball_point(positions, separation_mm)
    for i in np.argsort(-values, kind="stable"):
        if not dropped[i]:
            dropped[neighbours[i]] = True
            dropped[i] = False
    return np.flatnonzero(~dropped)
