"""A scan resampled into a block that runs straight along an electrode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seegfellow.path import Path3D
from seegfellow.volume import Volume


@dataclass(frozen=True)
class StraightBlock:
    data: np.ndarray  # int16, shape (ns, nu, nv), C order
    mm_per_px: float
    s0_mm: float  # arc length of data[0]; negative = before the path start
    half_width_mm: float


def straighten(
    volume: Volume,
    path: Path3D,
    s_start_mm: float,
    s_end_mm: float,
    half_width_mm: float = 8.0,
    mm_per_px: float = 0.2,
    fill: float = -1024.0,
) -> StraightBlock:
    """`data[a, b, c]` is the scan at arc length `a`, `b` along u and `c` along v, in pixels.

    The first pixel is at `s_start_mm` along the path and `-half_width_mm` along u and v.
    """
    s = s_start_mm + mm_per_px * np.arange(round((s_end_mm - s_start_mm) / mm_per_px) + 1)
    across = mm_per_px * np.arange(round(2 * half_width_mm / mm_per_px) + 1) - half_width_mm
    u, v = path.frame(s)
    points = (
        path.point(s)[:, None, None]
        + across[None, :, None, None] * u[:, None, None]
        + across[None, None, :, None] * v[:, None, None]
    )
    values = volume.sample(points.reshape(-1, 3), fill=fill).reshape(points.shape[:3])
    limits = np.iinfo(np.int16)
    data = np.clip(np.rint(values), limits.min, limits.max).astype(np.int16)
    return StraightBlock(data, mm_per_px, s_start_mm, half_width_mm)
