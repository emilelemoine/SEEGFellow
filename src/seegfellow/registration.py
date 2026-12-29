"""Rigid alignment of one scan to another."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import suppress
from itertools import product
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from seegfellow.scans import LPS_TO_RAS

CT_MINIMUM_HU = -500.0  # a scan with values below this is a CT
SOFT_TISSUE_HU = (-200.0, 500.0)
HISTOGRAM_BINS = 50
SAMPLED_SHARE = 0.1
SEED = 1  # 0 would mean the time of day
SHRINK_FACTORS = (4, 2, 1)
SMOOTHING_MM = (2.0, 1.0, 0.0)
LEARNING_RATE_MM = 1.0
MIN_STEP_MM = 0.001
ITERATIONS = 200
STEP_RELAXATION = 0.7
GRADIENT_TOLERANCE = 1e-8  # the default stops far from the best place

# Starting places tried when none is given: two scans of one head can be far apart.
SEARCH_COARSE_MM = 8.0
SEARCH_FINE_MM = 4.0
SEARCH_NODS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
SEARCH_BACK_MM = (-20.0, 0.0, 20.0)
SEARCH_UP_MM = (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0)
SEARCH_KEPT = 5
SEARCH_SHARE = 0.5
SEARCH_PROGRESS = 0.3
ROTATION_TOLERANCE = 1e-4
MESSAGE = "Aligning the scan to the T1"


def register_rigid(
    fixed: Path,
    moving: Path,
    initial: np.ndarray | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """The 4x4 rigid matrix from the moving scan's world to the fixed scan's, RAS mm."""
    fixed_image = sitk.ReadImage(str(fixed), sitk.sitkFloat32)
    moving_image = _without_metal(sitk.ReadImage(str(moving), sitk.sitkFloat32))
    report = progress or (lambda fraction, message: None)
    report(0.0, MESSAGE)
    if initial is None:
        transform = _search(fixed_image, moving_image)
    else:
        transform = _to_transform(initial, _centre(fixed_image))
    report(SEARCH_PROGRESS, MESSAGE)

    method = _descent(SAMPLED_SHARE)
    method.SetShrinkFactorsPerLevel(SHRINK_FACTORS)
    method.SetSmoothingSigmasPerLevel(SMOOTHING_MM)
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(transform, inPlace=True)

    def report_iteration() -> None:
        levels = method.GetCurrentLevel() + method.GetOptimizerIteration() / ITERATIONS
        share = min(levels / len(SHRINK_FACTORS), 1.0)
        report(SEARCH_PROGRESS + (1.0 - SEARCH_PROGRESS) * share, MESSAGE)

    method.AddCommand(sitk.sitkIterationEvent, report_iteration)
    method.Execute(fixed_image, moving_image)
    return _to_matrix(transform)


def _descent(sampled_share: float) -> sitk.ImageRegistrationMethod:
    method = _metric()
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(sampled_share, SEED)
    method.SetOptimizerAsRegularStepGradientDescent(
        LEARNING_RATE_MM, MIN_STEP_MM, ITERATIONS, STEP_RELAXATION, GRADIENT_TOLERANCE
    )
    method.SetOptimizerScalesFromPhysicalShift()
    return method


def _metric() -> sitk.ImageRegistrationMethod:
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(HISTOGRAM_BINS)
    method.SetInterpolator(sitk.sitkLinear)
    return method


def _search(fixed: sitk.Image, moving: sitk.Image) -> sitk.Euler3DTransform:
    """The best of many starting places, compared on small copies of the scans."""
    small_moving = _coarser(moving, SEARCH_FINE_MM)
    coarse, fine = _coarser(fixed, SEARCH_COARSE_MM), _coarser(fixed, SEARCH_FINE_MM)
    starts = sorted(
        _starting_places(coarse, small_moving), key=lambda t: _mismatch(coarse, small_moving, t)
    )[:SEARCH_KEPT]
    for transform in starts:
        method = _descent(SEARCH_SHARE)
        method.SetInitialTransform(transform, inPlace=True)
        with suppress(RuntimeError):  # it has left the other scan; the rest may not
            method.Execute(fine, small_moving)
    return min(starts, key=lambda t: _mismatch(fine, small_moving, t))


def _starting_places(fixed: sitk.Image, moving: sitk.Image) -> list[sitk.Euler3DTransform]:
    """Centres of mass, then of the grids, on each other; nodded and shifted."""
    kinds = sitk.CenteredTransformInitializerFilter
    places = []
    for kind, nod, back, up in product(
        (kinds.MOMENTS, kinds.GEOMETRY), SEARCH_NODS_DEG, SEARCH_BACK_MM, SEARCH_UP_MM
    ):
        transform = sitk.Euler3DTransform(
            sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(), kind)
        )
        transform.SetRotation(math.radians(nod), 0.0, 0.0)
        x, y, z = transform.GetTranslation()
        transform.SetTranslation((x, y + back, z + up))
        places.append(transform)
    return places


def _mismatch(fixed: sitk.Image, moving: sitk.Image, transform: sitk.Euler3DTransform) -> float:
    method = _metric()
    method.SetInitialTransform(transform)
    try:
        return method.MetricEvaluate(fixed, moving)
    except RuntimeError:  # the scans do not overlap there
        return math.inf


def _coarser(image: sitk.Image, voxel_mm: float) -> sitk.Image:
    factors = [max(1, round(voxel_mm / size)) for size in image.GetSpacing()]
    return sitk.Shrink(sitk.SmoothingRecursiveGaussian(image, [voxel_mm / 2] * 3), factors)


def _without_metal(image: sitk.Image) -> sitk.Image:
    """A CT cut down to soft tissue, with air at 0 so that it has no weight; others as they are."""
    extremes = sitk.MinimumMaximumImageFilter()
    extremes.Execute(image)
    if extremes.GetMinimum() >= CT_MINIMUM_HU:
        return image
    low, high = SOFT_TISSUE_HU
    return sitk.Clamp(image, sitk.sitkFloat32, low, high) - low


def _centre(image: sitk.Image) -> np.ndarray:
    middle = [(size - 1) / 2 for size in image.GetSize()]
    return np.array(image.TransformContinuousIndexToPhysicalPoint(middle))


def _to_transform(matrix: np.ndarray, centre: np.ndarray) -> sitk.Euler3DTransform:
    """The transform from fixed to moving points, LPS, that turns about `centre`."""
    inverse = LPS_TO_RAS @ np.linalg.inv(matrix) @ LPS_TO_RAS
    rotation, shift = inverse[:3, :3], inverse[:3, 3]
    transform = sitk.Euler3DTransform()
    transform.SetCenter(centre.tolist())
    transform.SetMatrix(rotation.ravel().tolist(), ROTATION_TOLERANCE)
    transform.SetTranslation((rotation @ centre + shift - centre).tolist())
    return transform


def _to_matrix(transform: sitk.Euler3DTransform) -> np.ndarray:
    fixed_to_moving = np.eye(4)
    fixed_to_moving[:3, :3] = np.reshape(transform.GetMatrix(), (3, 3))
    fixed_to_moving[:3, 3] = transform.TransformPoint((0.0, 0.0, 0.0))
    return LPS_TO_RAS @ np.linalg.inv(fixed_to_moving) @ LPS_TO_RAS
