"""Centre lines of electrodes, addressed by arc length from the deep end."""

from __future__ import annotations

import numpy as np

MIN_POINTS_FOR_CURVE = 5


class Path3D:
    """A polyline that continues in a straight line beyond both ends."""

    def __init__(self, points: np.ndarray):
        points = np.asarray(points, dtype=np.float64)
        steps = np.diff(points, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        if len(points) < 2 or np.any(lengths == 0):
            raise ValueError("a path needs at least 2 points, each different from the last")
        self.points = points
        self._tangents = steps / lengths[:, None]
        self._starts = np.concatenate(([0.0], np.cumsum(lengths)))
        self.length_mm = float(self._starts[-1])
        self._u = self._transport_frame()

    def point(self, s: float | np.ndarray) -> np.ndarray:
        """Position at arc length `s` in mm from the first point."""
        i = self._segment(s)
        return self.points[i] + (np.asarray(s) - self._starts[i])[..., None] * self._tangents[i]

    def tangent(self, s: float | np.ndarray) -> np.ndarray:
        """Unit direction, deep to entry."""
        return self._tangents[self._segment(s)]

    def frame(self, s: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors u and v across the path that do not spin along it."""
        i = self._segment(s)
        return self._u[i], np.cross(self._tangents[i], self._u[i])

    def project(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Arc length and distance of the nearest place on the extended line, for (N, 3)."""
        x = np.asarray(x, dtype=np.float64)
        offsets = x[:, None, :] - self.points[None, :-1, :]
        along = np.einsum("nsc,sc->ns", offsets, self._tangents)
        low = np.zeros(len(self._tangents))
        high = np.diff(self._starts)
        low[0], high[-1] = -np.inf, np.inf
        along = np.clip(along, low, high)
        across = offsets - along[..., None] * self._tangents
        squared = np.einsum("nsc,nsc->ns", across, across)
        rows, best = np.arange(len(x)), np.argmin(squared, axis=1)
        return self._starts[best] + along[rows, best], np.sqrt(squared[rows, best])

    def distance(self, x: np.ndarray, past_entry_mm: float = 0.0) -> np.ndarray:
        """Distance of (N, 3) points from the path, continued only `past_entry_mm` at its end."""
        s, across = self.project(x)
        return np.hypot(across, s - np.clip(s, 0.0, self.length_mm + past_entry_mm))

    def _segment(self, s: float | np.ndarray) -> np.ndarray:
        last = len(self._tangents) - 1
        return np.clip(np.searchsorted(self._starts, s, side="right") - 1, 0, last)

    def _transport_frame(self) -> np.ndarray:
        first = self._tangents[0]
        u = np.cross(first, np.eye(3)[np.argmin(np.abs(first))])
        frame = []
        for tangent in self._tangents:
            u = u - np.dot(u, tangent) * tangent
            u = u / np.linalg.norm(u)
            frame.append(u)
        return np.array(frame)


def fit_path(points: np.ndarray, weights: np.ndarray | None = None, step_mm: float = 1.0) -> Path3D:
    """Smooth path through points given in order from deep to entry."""
    points = np.asarray(points, dtype=np.float64)
    centre = points.mean(axis=0)
    axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    if np.dot(points[-1] - points[0], axis) < 0:
        axis = -axis
    along = (points - centre) @ axis
    degree = 2 if len(points) >= MIN_POINTS_FOR_CURVE else 1
    coefficients = np.polyfit(along, points, degree, w=weights)

    span = along.max() - along.min()
    samples = np.linspace(along.min(), along.max(), max(int(np.ceil(span / step_mm)), 1) + 1)
    return Path3D(np.vander(samples, degree + 1) @ coefficients)
