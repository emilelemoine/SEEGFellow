"""Brain regions are looked up, and their surfaces written, in world millimetres."""

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from seegfellow import server
from seegfellow.anatomy import hemisphere_surfaces, label_points
from seegfellow.jobs import JobError
from seegfellow.synthseg import labels_from_posteriors, prepare
from seegfellow.volume import Volume, save_volume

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


def test_a_t1_without_a_brain_is_refused_in_plain_words(tmp_path, monkeypatch):
    empty = Volume(np.zeros((12, 12, 12), np.int32), np.eye(4))
    save_volume(empty, tmp_path / "t1.nii.gz")
    monkeypatch.setattr(server, "segment", lambda *_: empty)

    with pytest.raises(JobError) as failure:
        server.run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out", tmp_path, lambda *_: None)

    assert failure.value.code == "invalid_scan"


def test_labels_return_on_the_input_grid():
    left_inferior_anterior = np.array(
        [[-1.0, 0, 0, 40], [0, 0, 1.0, -30], [0, -1.0, 0, 50], [0, 0, 0, 1]]
    )
    regions = np.zeros((41, 52, 37), np.int32)
    regions[5:30, 8:40, 4:33] = 42
    regions[9:20, 12:31, 9:17] = 17
    labels = np.where(regions == 42, 2035, regions)
    labels[5:18][regions[5:18] == 42] = 1030
    tables = {"segmentation": [0, 17, 42], "parcellation": [0, 1030, 2035]}
    grey = Volume(np.random.default_rng(0).random(labels.shape), left_inferior_anterior)

    prepared = prepare(grey)
    seg_post = prepared.to_network(np.equal.outer(regions, tables["segmentation"]).astype("f4"))
    parc_post = prepared.to_network(np.equal.outer(labels, tables["parcellation"]).astype("f4"))
    result = labels_from_posteriors(seg_post, parc_post, prepared, tables)

    assert prepared.image.shape == (1, 128, 128, 128, 1)
    np.testing.assert_array_equal(prepared.from_network(seg_post)[..., 1] > 0, regions == 17)
    np.testing.assert_array_equal(result, labels)
