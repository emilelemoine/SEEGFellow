"""Scans that would give wrong positions are refused at the door."""

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial.transform import Rotation

from seegfellow.phantom import PhantomElectrode, make_phantom
from seegfellow.registration import register_rigid
from seegfellow.scans import MISSING_SLICES, InvalidScan, check_ct, import_scan
from seegfellow.volume import Volume, save_volume


def write_dicom_series(folder: Path, image: sitk.Image) -> list[Path]:
    """One file per slice, in slice order."""
    folder.mkdir()
    direction = np.reshape(image.GetDirection(), (3, 3))
    orientation = "\\".join(str(value) for value in direction[:, :2].T.ravel())
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    files = []
    for k in range(image.GetSize()[2]):
        position = image.TransformIndexToPhysicalPoint((0, 0, k))
        piece = image[:, :, k]
        piece.SetMetaData("0008|0060", "CT")
        piece.SetMetaData("0008|0018", f"1.2.3.4.{k + 1}")
        piece.SetMetaData("0020|000e", "1.2.3.4")
        piece.SetMetaData("0020|0032", "\\".join(str(value) for value in position))
        piece.SetMetaData("0020|0037", orientation)
        files.append(folder / f"{k:03d}.dcm")
        writer.SetFileName(str(files[-1]))
        writer.Execute(piece)
    return files


def test_ct_without_air_is_refused():
    electrode = PhantomElectrode((5.0, -12.0, 2.0), (1.0, -0.1, 0.1), n_contacts=6)
    ct = make_phantom([electrode], head=True).ct
    check_ct(ct)

    with pytest.raises(InvalidScan):
        check_ct(Volume(np.abs(ct.data), ct.affine))


def test_sheared_affine_is_refused(tmp_path):
    affine = np.eye(4)
    affine[1, 2] = np.tan(np.radians(10.0))
    save_volume(Volume(np.zeros((8, 8, 8), np.int16), affine), tmp_path / "sheared.nii.gz")

    with pytest.raises(InvalidScan, match="tilted gantry"):
        import_scan(tmp_path / "sheared.nii.gz", tmp_path / "out.nii.gz")


def test_dicom_series_with_a_missing_slice_is_refused(tmp_path):
    values = np.arange(9 * 7 * 5, dtype=np.int16).reshape(9, 7, 5)  # slices, rows, columns
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((0.5, 0.6, 1.5))
    image.SetOrigin((-10.0, 20.0, 30.0))
    turn = sitk.Euler3DTransform((0.0, 0.0, 0.0), 0.2, -0.1, 0.3)
    image.SetDirection(turn.GetMatrix())
    files = write_dicom_series(tmp_path / "series", image)

    imported = import_scan(tmp_path / "series", tmp_path / "whole.nii.gz")

    np.testing.assert_array_equal(imported.data, values.transpose())
    for index in [(0, 0, 0), (4, 6, 8)]:
        left, posterior, superior = image.TransformIndexToPhysicalPoint(index)
        world = imported.affine @ [*index, 1.0]
        np.testing.assert_allclose(world[:3], [-left, -posterior, superior], atol=1e-3)

    files[4].unlink()
    with pytest.raises(InvalidScan, match=MISSING_SLICES):
        import_scan(tmp_path / "series", tmp_path / "gap.nii.gz")


def test_registration_recovers_a_known_move(tmp_path):
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -63.0
    noise = np.random.default_rng(0).standard_normal((64, 64, 64))
    smooth = ndimage.gaussian_filter(noise, 4.0).astype(np.float32)
    move = np.eye(4)
    move[:3, :3] = Rotation.from_rotvec(np.radians(5.0) * np.array([0.6, 0.0, 0.8])).as_matrix()
    move[:3, 3] = 6.0 * np.array([2.0, -1.0, 2.0]) / 3.0
    save_volume(Volume(smooth, affine), tmp_path / "fixed.nii.gz")
    save_volume(Volume(smooth, move @ affine), tmp_path / "moving.nii.gz")

    found = register_rigid(tmp_path / "fixed.nii.gz", tmp_path / "moving.nii.gz")

    directions = np.vstack([np.eye(3), -np.eye(3)])
    points = np.column_stack([50.0 * directions, np.ones(6)])
    error = points @ (found - np.linalg.inv(move)).T
    assert np.linalg.norm(error[:, :3], axis=1).max() < 1.0
