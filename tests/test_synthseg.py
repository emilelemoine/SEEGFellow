"""Brain regions are looked up, and their surfaces written, in world millimetres."""

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from seegfellow.anatomy import hemisphere_surfaces, label_points
from seegfellow.volume import Volume

OBLIQUE = np.eye(4)
OBLIQUE[:3, :3] = Rotation.from_euler("xyz", (20.0, -15.0, 30.0), degrees=True).as_matrix() * (
    -1.0,
    1.2,
    0.9,
)
OBLIQUE[:3, 3] = (30.0, -20.0, 10.0)


def world_of(voxel) -> np.ndarray:
    return OBLIQUE[:3, :3] @ voxel + OBLIQUE[:3, 3]


def test_points_are_looked_up_through_the_segmentation_affine():
    labels = np.zeros((9, 10, 11), np.int32)
    labels[2, 5, 7] = 17
    labels[7, 5, 2] = 1030
    labels[4, 4, 4] = 999
    voxels = [(2, 5, 7), (7, 5, 2), (4, 4, 4), (0, 0, 0), (2, 5, 40)]

    names = label_points(np.array([world_of(v) for v in voxels]), Volume(labels, OBLIQUE))

    assert names == [
        "left hippocampus",
        "ctx-lh-superiortemporal",
        "label 999",
        "background",
        "background",
    ]


def test_surface_vertices_are_in_world_mm(tmp_path):
    centres = {"lh": np.array((12, 20, 18)), "rh": np.array((30, 22, 16))}
    grid = np.stack(np.indices((42, 42, 36)), axis=-1)
    labels = np.zeros(grid.shape[:3], np.int32)
    labels[np.linalg.norm(grid - centres["lh"], axis=-1) < 8] = 1030
    labels[np.linalg.norm(grid - centres["rh"], axis=-1) < 8] = 42

    paths = hemisphere_surfaces(Volume(labels, OBLIQUE), tmp_path)

    for side, centre in centres.items():
        vertices = nib.load(paths[side]).agg_data("pointset")
        assert np.linalg.norm(vertices.mean(axis=0) - world_of(centre)) < 1.0
