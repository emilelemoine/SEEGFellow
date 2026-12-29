"""Which spots belong to which electrode, and the centre line through them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

from seegfellow.model import PlacementParams
from seegfellow.path import Path3D, fit_path
from seegfellow.spots import DEPTH_GRID_MM, Spot
from seegfellow.volume import Volume

MAX_ROUNDS = 10
MIN_SPOTS_TO_FIT = 3
NO_OWNER = -1
MIN_PAIR_MM = 2.0
CHAIN_RADIUS_MM = 1.0
FACING_GAP_RATIO = 1.5  # times the median gap of a row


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
    for i in _return_tips(positions, owned):
        paths[i] = fit_path(positions[owned[i]])
    return [
        Shaft(seed, path, indices.tolist())
        for seed, path, indices in zip(seeds, paths, owned, strict=True)
    ]


def _return_tips(positions: np.ndarray, owned: list[np.ndarray]) -> set[int]:
    """Move a deepest spot to the shaft whose row it continues; returns the shafts changed.

    A shaft that points at the tip of another takes its first contact, because without that
    spot the other path ends one contact short of it.
    """
    changed: set[int] = set()
    for i, row in enumerate(owned):
        if len(row) <= MIN_SPOTS_TO_FIT:
            continue
        tip = positions[row[0]]
        misfits = [
            float(np.linalg.norm(tip - _next_deeper(positions[row[1:] if j == i else other])))
            if len(other) >= MIN_SPOTS_TO_FIT
            else np.inf
            for j, other in enumerate(owned)
        ]
        best = int(np.argmin(misfits))
        if best == i or misfits[best] > CHAIN_RADIUS_MM:
            continue
        owned[i], owned[best] = row[1:], np.concatenate((row[:1], owned[best]))
        changed |= {i, best}
    return changed


def _next_deeper(row: np.ndarray) -> np.ndarray:
    """Where a row of positions, deepest first, would have one more contact."""
    return row[0] + (row[0] - row[2]) / 2


def propose_seeds(spots: list[Spot], depth: Volume, params: PlacementParams) -> list[Seed]:
    """One seed per row of spots that reaches deep into the head."""
    positions = _positions(spots)
    depths = depth.sample(positions, fill=0.0)
    taken = np.zeros(len(spots), dtype=bool)
    seeds = []
    for chain in _straight_chains(positions, depths, params):
        if 2 * np.count_nonzero(taken[chain]) > len(chain):
            continue
        taken[chain] = True
        ends = positions[[chain[0], chain[-1]]]
        end_depths = depths[[chain[0], chain[-1]]]
        if depths[chain].max() < params.min_depth_mm:
            continue
        deep = int(np.argmax(end_depths))
        seed = Seed(target=ends[deep], entry=ends[1 - deep], origin="auto")
        seeds.append(seed)
        taken[_spots_along_curve(spots, positions, depths, seed, chain, params)] = True
    return seeds


def unowned_spots(spots: list[Spot], paths: Sequence[Path3D], params: PlacementParams) -> list[int]:
    """Indices of the spots that lie on no electrode."""
    positions = _positions(spots)
    unowned = np.ones(len(spots), dtype=bool)
    for path in paths:
        unowned &= path.distance(positions, params.entry_extension_mm) > params.unowned_radius_mm
    return np.flatnonzero(unowned).tolist()


def _straight_chains(
    positions: np.ndarray, depths: np.ndarray, params: PlacementParams
) -> list[np.ndarray]:
    """Rows of spots on a line, each sorted along it; most spots first, then straightest."""
    if len(positions) < params.min_chain_spots:
        return []
    tree = KDTree(positions)
    pairs = tree.query_pairs(params.max_chain_gap_mm, output_type="ndarray")
    chains: dict[bytes, tuple[int, float, np.ndarray]] = {}
    for a, b in pairs:
        direction = positions[b] - positions[a]
        pair_mm = np.linalg.norm(direction)
        if pair_mm < MIN_PAIR_MM:
            continue
        offsets = positions - positions[a]
        along = offsets @ (direction / pair_mm)
        across_squared = np.einsum("nc,nc->n", offsets, offsets) - along**2
        members = np.flatnonzero(across_squared <= CHAIN_RADIUS_MM**2)
        members = members[np.argsort(along[members])]
        breaks = np.flatnonzero(np.diff(along[members]) > params.max_chain_gap_mm) + 1
        row = next(run for run in np.split(members, breaks) if a in run)
        chain = _one_side_of_midline(row, a, along, depths)
        span = along[chain[-1]] - along[chain[0]]
        if len(chain) < params.min_chain_spots or span < params.min_span_mm:
            continue
        key = np.sort(chain).tobytes()
        spread = float(across_squared[chain].mean())
        if key not in chains or spread < chains[key][1]:
            chains[key] = (len(chain), spread, chain)
    ranked = sorted(chains.values(), key=lambda entry: (-entry[0], entry[1]))
    return [chain for _, _, chain in ranked]


def _spots_along_curve(
    spots: list[Spot],
    positions: np.ndarray,
    depths: np.ndarray,
    seed: Seed,
    chain: np.ndarray,
    params: PlacementParams,
) -> np.ndarray:
    """All spots of a seed's electrode. A straight row covers only part of a bent one."""
    (shaft,) = resolve_shafts(spots, [seed], params)
    along, _ = shaft.path.project(positions)
    row = np.array(shaft.spot_indices, dtype=int)
    return _one_side_of_midline(row, chain[len(chain) // 2], along, depths)


def _one_side_of_midline(
    row: np.ndarray, member: int, along: np.ndarray, depths: np.ndarray
) -> np.ndarray:
    """The part of a row that holds `member`, when two electrodes face each other in it.

    Such a row has a wide gap beside its deepest spot and gets shallower both ways from it.
    """
    if len(row) < MIN_SPOTS_TO_FIT:
        return row
    gaps = np.diff(along[row])
    row_depths = depths[row]
    beside_deepest = np.maximum(row_depths[:-1], row_depths[1:]) >= row_depths.max() - DEPTH_GRID_MM
    gap = int(np.argmax(np.where(beside_deepest, gaps, 0)))
    is_facing = (
        gaps[gap] > FACING_GAP_RATIO * np.median(gaps)
        and row_depths[0] < row_depths[gap] - DEPTH_GRID_MM
        and row_depths[-1] < row_depths[gap + 1] - DEPTH_GRID_MM
    )
    if not is_facing:
        return row
    first, second = row[: gap + 1], row[gap + 1 :]
    return first if member in first else second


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
        # Beyond an end, the distance is to the end itself, so that of two electrodes in line
        # with each other each keeps its own spots.
        row[:] = np.where(in_reach & (across <= radius_mm), path.distance(positions), np.inf)
    nearest = np.argmin(distances, axis=0)
    has_owner = np.isfinite(distances.min(axis=0))
    return np.where(has_owner, nearest, NO_OWNER)
