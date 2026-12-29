"""Surfaces lie where their mask is, and face outward."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from seegfellow.surface import surface_of
from seegfellow.volume import Volume

RADIUS_MM = 20.0


@pytest.mark.parametrize("mirror", [1.0, -1.0])
def test_surface_of_a_ball_is_that_ball_in_world_mm(mirror):
    affine = np.eye(4)
    turn = Rotation.from_euler("xyz", (20, -15, 30), degrees=True).as_matrix()
    affine[:3, :3] = turn @ np.diag([2.0 * mirror, 1.5, 2.5])
    affine[:3, 3] = (12.0, -30.0, 7.0)
    voxels = np.moveaxis(np.indices((41, 41, 41)), 0, -1).reshape(-1, 3)
    centre = affine[:3, :3] @ (18.0, 21.0, 20.0) + affine[:3, 3]
    world = voxels @ affine[:3, :3].T + affine[:3, 3]
    inside = np.linalg.norm(world - centre, axis=1) < RADIUS_MM

    vertices, triangles = surface_of(Volume(inside.reshape(41, 41, 41), affine), 1.0)

    np.testing.assert_allclose(np.linalg.norm(vertices - centre, axis=1), RADIUS_MM, atol=1.5)
    a, b, c = (vertices[triangles[:, i]] - centre for i in range(3))
    volume = np.sum(np.cross(a, b) * c) / 6  # negative when the triangles face inward
    assert volume == pytest.approx(4 / 3 * np.pi * RADIUS_MM**3, rel=0.1)
