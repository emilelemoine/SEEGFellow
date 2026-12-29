"""Brings a NIfTI file or a DICOM folder into a case, and refuses scans that would mislead."""

from __future__ import annotations

import zlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from nibabel.filebasedimages import ImageFileError

from seegfellow.volume import Volume, load_volume, save_volume

IMAGE_POSITION = "0020|0032"
IMAGE_ORIENTATION = "0020|0037"
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])  # DICOM and SimpleITK use LPS

MAX_TILT_DEG = 0.1
STEP_TOLERANCE = 0.01  # of the median step between slices

AIR_BELOW_HU = -800.0
MIN_AIR_SHARE = 0.02
MIN_METAL_HU = 1500.0

UNREADABLE = "This file could not be read as a NIfTI scan."
UNREADABLE_DICOM = "The DICOM files in this folder could not be read as one scan."
NOT_3D = "This file does not hold a single 3-D image."
NO_POSITIONS = (
    "This series does not say where its slices are. "
    "Convert it with dcm2niix first, then open the converted file."
)
TILTED = (
    "This scan was acquired with a tilted gantry. "
    "Convert it with dcm2niix first, then open the corrected file."
)
MISSING_SLICES = "This series is missing slices."
UNEVEN_SLICES = "The slices of this series are not evenly spaced."
NOT_A_CT = (
    "This does not look like a post-implant CT in Hounsfield units (no air, or no metal). "
    "A defacing tool may have altered it."
)


class InvalidScan(ValueError):
    """A scan that cannot be used. The message is shown to the user as written."""


def import_scan(source: Path, dest: Path) -> Volume:
    """Write `source`, a NIfTI file or a folder of DICOM files, to `dest` as it is."""
    volume = _read_dicom(source) if source.is_dir() else _read_nifti(source)
    axes = volume.affine[:3, :3] / volume.voxel_size()
    tilts = [
        _degrees_from_right_angle(axes[:, a], axes[:, b]) for a, b in combinations(range(3), 2)
    ]
    if not max(tilts) <= MAX_TILT_DEG:
        raise InvalidScan(TILTED)
    save_volume(volume, dest)
    return volume


def check_ct(volume: Volume) -> None:
    """Raise `InvalidScan` unless the volume has the air and the metal of a post-implant CT."""
    air_share = np.count_nonzero(volume.data < AIR_BELOW_HU) / volume.data.size
    if air_share < MIN_AIR_SHARE or volume.data.max() < MIN_METAL_HU:
        raise InvalidScan(NOT_A_CT)


def _read_nifti(source: Path) -> Volume:
    try:
        return load_volume(source)
    except (ImageFileError, OSError, EOFError, zlib.error) as error:
        raise InvalidScan(UNREADABLE) from error
    except ValueError as error:
        raise InvalidScan(NOT_3D) from error


def _read_dicom(folder: Path) -> Volume:
    reader = sitk.ImageSeriesReader()
    series = defaultdict(list)
    for directory in [folder, *(path for path in folder.rglob("*") if path.is_dir())]:
        for series_id in reader.GetGDCMSeriesIDs(str(directory)):
            series[series_id] += reader.GetGDCMSeriesFileNames(str(directory), series_id)
    if len(series) != 1:
        raise InvalidScan(f"This folder holds {len(series)} series. Choose a folder with one.")

    reader.SetFileNames(_in_slice_order(next(iter(series.values()))))
    try:
        image = reader.Execute()
    except RuntimeError as error:
        raise InvalidScan(UNREADABLE_DICOM) from error
    affine = np.eye(4)
    affine[:3, :3] = np.reshape(image.GetDirection(), (3, 3)) * image.GetSpacing()
    affine[:3, 3] = image.GetOrigin()
    return Volume(sitk.GetArrayFromImage(image).transpose(), LPS_TO_RAS @ affine)


def _in_slice_order(files: list[str]) -> list[str]:
    """The files sorted along the slice normal, once their positions are known to be regular."""
    positions, orientations = zip(*(_slice_geometry(file) for file in files), strict=True)
    positions = np.array(positions)
    normal = np.cross(orientations[0][:3], orientations[0][3:])
    order = np.argsort(positions @ normal)
    if len(order) > 1:
        _check_steps(np.diff(positions[order], axis=0), normal)
    return [files[i] for i in order]


def _slice_geometry(file: str) -> tuple[np.ndarray, np.ndarray]:
    reader = sitk.ImageFileReader()
    reader.SetFileName(file)
    reader.ReadImageInformation()
    if not (reader.HasMetaDataKey(IMAGE_POSITION) and reader.HasMetaDataKey(IMAGE_ORIENTATION)):
        raise InvalidScan(NO_POSITIONS)
    position, orientation = (
        np.array([float(value) for value in reader.GetMetaData(key).split("\\")])
        for key in (IMAGE_POSITION, IMAGE_ORIENTATION)
    )
    return position, orientation


def _check_steps(steps: np.ndarray, normal: np.ndarray) -> None:
    along = steps @ normal
    sideways = np.linalg.norm(steps - along[:, None] * normal, axis=1)
    if np.any(sideways > np.tan(np.radians(MAX_TILT_DEG)) * along):
        raise InvalidScan(TILTED)
    in_steps = along / np.median(along)
    whole = np.round(in_steps)
    is_whole = np.abs(in_steps - whole) <= STEP_TOLERANCE * whole
    if np.any(is_whole & (whole >= 2)):
        raise InvalidScan(MISSING_SLICES)
    if not np.all(is_whole & (whole == 1)):
        raise InvalidScan(UNEVEN_SLICES)


def _degrees_from_right_angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arcsin(abs(np.dot(a, b)))))
