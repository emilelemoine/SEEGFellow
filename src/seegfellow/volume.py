"""Scans as arrays indexed [i, j, k] with an affine to world millimetres."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nibabel.loadsave import load, save
from nibabel.nifti1 import Nifti1Image
from nibabel.spatialimages import SpatialImage
from scipy import ndimage

SCANNER_FRAME = 1  # NIfTI code for "scanner anatomical" coordinates


@dataclass(frozen=True)
class Volume:
    data: np.ndarray  # 3-D, indexed [i, j, k]
    affine: np.ndarray  # 4x4 float64, voxel (i, j, k) -> world mm

    def voxel_size(self) -> np.ndarray:
        """Edge lengths of a voxel in mm, (3,)."""
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    def with_world(self, to_world: np.ndarray) -> Volume:
        """The same data, with `to_world` applied after the current affine."""
        return Volume(self.data, np.asarray(to_world, dtype=np.float64) @ self.affine)

    def to_voxel(self, points: np.ndarray) -> np.ndarray:
        """World positions (N, 3) in mm to fractional voxel indices (N, 3)."""
        inverse = np.linalg.inv(self.affine)
        return np.asarray(points) @ inverse[:3, :3].T + inverse[:3, 3]

    def sample(self, points: np.ndarray, fill: float) -> np.ndarray:
        """Linear interpolation at world positions (N, 3); `fill` outside the grid."""
        return ndimage.map_coordinates(
            self.data,
            self.to_voxel(points).T,
            output=np.float64,  # the default is the input's type, which truncates integers
            order=1,
            mode="constant",
            cval=fill,
        )


def load_volume(path: Path, dtype: type | None = None) -> Volume:
    """Read a NIfTI file as it is stored. `dtype=None` keeps the file's scaled type."""
    image = load(path)
    if not isinstance(image, SpatialImage):
        raise ValueError(f"{Path(path).name} is not an image volume")
    data = np.asanyarray(image.dataobj, dtype=dtype)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3-D image, got shape {data.shape}")
    return Volume(data, np.asarray(image.affine, dtype=np.float64))


def save_volume(volume: Volume, path: Path) -> None:
    """Write NIfTI-1 with the affine as both sform and qform."""
    image = Nifti1Image(volume.data, volume.affine)
    image.set_sform(volume.affine, code=SCANNER_FRAME)
    image.set_qform(volume.affine, code=SCANNER_FRAME)
    save(image, path)
