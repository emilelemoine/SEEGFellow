"""Surfaces of masks, for the 3D views."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from nibabel.gifti.gifti import GiftiDataArray, GiftiImage
from nibabel.loadsave import save
from scipy import ndimage
from skimage.measure import marching_cubes

from seegfellow.volume import Volume

EDGE = 0.5  # of a blurred mask


class NoSurface(ValueError):
    """The mask is empty, or too small to be left after the blur."""


def surface_of(mask: Volume, blur_voxels: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices in the mask's world and triangles that face outward."""
    # The border closes the surface where the mask is cut off by the edge of the scan.
    padded = np.pad(mask.data.astype(np.float32), 1)
    smooth = ndimage.gaussian_filter(padded, blur_voxels)
    if smooth.max() <= EDGE:
        raise NoSurface("There is nothing to make a surface of.")
    voxels, triangles, _, _ = marching_cubes(smooth, EDGE)
    vertices = (voxels - 1) @ mask.affine[:3, :3].T + mask.affine[:3, 3]
    # marching_cubes turns its triangles inward; a mirrored affine turns them out again.
    is_mirrored = np.linalg.det(mask.affine[:3, :3]) < 0
    return vertices, triangles if is_mirrored else triangles[:, ::-1]


def save_surface(vertices: np.ndarray, triangles: np.ndarray, path: Path) -> None:
    """Write a GIFTI file, whole or not at all."""
    arrays = [
        GiftiDataArray(vertices.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
        GiftiDataArray(triangles.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE"),
    ]
    partial = path.with_name(f".{path.name}")
    save(GiftiImage(darrays=arrays), partial)
    partial.replace(path)
