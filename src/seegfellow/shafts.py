"""Which spots belong to which electrode, and the centre line through them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from seegfellow.model import PlacementParams
from seegfellow.path import Path3D, fit_path
from seegfellow.spots import Spot

MAX_ROUNDS = 10
MIN_SPOTS_TO_FIT = 3
NO_OWNER = -1


@dataclass(frozen=True)
class Seed:
    target: np.ndarray  # (3,) near the deepest contact
    entry: np.ndarray  # (3,) near where the electrode enters the skull
    origin: Literal["auto", "clicks"]


@dataclass
class Shaft:
    seed: Seed
    path: Path3D
    spot_indices: list[int]


def resolve_shafts(
    spots: list[Spot],
    seeds: list[Seed],
    params: PlacementParams,
    fixed: Sequence[Path3D] = (),
) -> list[Shaft]:
    """Assign spots to all shafts together, refitting until no spot changes owner.

    `fixed` paths take spots but are neither refitted nor returned.
    """
    positions = _positions(spots)
    lines = [Path3D(np.stack((seed.target, seed.entry))) for seed in seeds]
    paths = list(lines)
    owned: list[np.ndarray] = [np.empty(0, dtype=int) for _ in seeds]
    owner = np.full(len(spots), NO_OWNER)
    for round_index in range(MAX_ROUNDS):
        still_narrowing = round_index < len(params.capture_radii_mm)
        radius = params.capture_radii_mm[round_index] if still_narrowing else params.shaft_radius_mm
        previous = owner
        owner = _nearest_path(positions, [*paths, *fixed], radius, params)
        if not still_narrowing and np.array_equal(owner, previous):
            break
        for i, line in enumerate(lines):
            members = np.flatnonzero(owner == i)
            owned[i] = members[np.argsort(paths[i].project(positions[members])[0])]
            enough = len(members) >= MIN_SPOTS_TO_FIT
            paths[i] = fit_path(positions[owned[i]]) if enough else line
    return [
        Shaft(seed, path, indices.tolist())
        for seed, path, indices in zip(seeds, paths, owned, strict=True)
    ]


def _positions(spots: Sequence[Spot]) -> np.ndarray:
    return np.array([spot.position for spot in spots]).reshape(-1, 3)


def _nearest_path(
    positions: np.ndarray, paths: Sequence[Path3D], radius_mm: float, params: PlacementParams
) -> np.ndarray:
    """Index of the nearest path that can own each spot, or NO_OWNER."""
    if not paths:
        return np.full(len(positions), NO_OWNER)
    distances = np.empty((len(paths), len(positions)))
    for row, path in zip(distances, paths, strict=True):
        s, across = path.project(positions)
        in_reach = (s >= -params.tip_extension_mm) & (
            s <= path.length_mm + params.entry_extension_mm
        )
        row[:] = np.where(in_reach & (across <= radius_mm), across, np.inf)
    nearest = np.argmin(distances, axis=0)
    has_owner = np.isfinite(distances.min(axis=0))
    return np.where(has_owner, nearest, NO_OWNER)
