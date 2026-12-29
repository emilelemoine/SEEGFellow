"""Volume geometry and NIfTI round trip."""

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from seegfellow.volume import Volume, save_volume


def oblique_affine() -> np.ndarray:
    affine = np.eye(4)
    rotation = Rotation.from_euler("xyz", (10.0, -15.0, 20.0), degrees=True).as_matrix()
    affine[:3, :3] = rotation @ np.diag((0.5, 0.7, 1.1))
    affine[:3, 3] = (-12.0, 30.0, 7.5)
    return affine


def test_sample_reads_the_voxel_the_affine_points_at():
    volume = Volume(np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6), oblique_affine())
    inside = np.argwhere(np.ones((2, 3, 4))) + 1
    world = inside @ volume.affine[:3, :3].T + volume.affine[:3, 3]

    sampled = volume.sample(world, fill=-1.0)

    np.testing.assert_allclose(sampled, volume.data[tuple(inside.T)], atol=1e-6)


def test_saved_volume_has_equal_sform_and_qform(tmp_path):
    affine = oblique_affine()
    path = tmp_path / "scan.nii.gz"

    save_volume(Volume(np.zeros((4, 5, 6), dtype=np.int16), affine), path)

    saved = nib.load(path)
    np.testing.assert_allclose(saved.get_sform(), affine, atol=1e-5)
    np.testing.assert_allclose(saved.get_qform(), affine, atol=1e-5)
