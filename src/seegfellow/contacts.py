"""Contacts measured in the CT along each shaft, then numbered."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import find_peaks

from seegfellow.model import Contact, Electrode, PlacementParams, Point
from seegfellow.path import Path3D
from seegfellow.shafts import Seed, resolve_shafts
from seegfellow.spots import Spot
from seegfellow.volume import Volume

AIR_HU = -1024.0
INNER_RING_MM = 0.5
BOLT_REACH_MM = 4.0
BOLT_RADIUS_STEP_MM = 0.25
BOLT_DIRECTIONS = 12  # even, so that every direction has an opposite one
PATH_MARGIN_MM = 5.0  # path kept before contact 1, and past the last contact without a bolt
PATH_STEP_MM = 1.0
MIN_DIP_SHARE = 0.1  # of the peak; interpolation alone ripples an unclipped contact by about 5 %


@dataclass(frozen=True)
class Lobe:
    s_mm: float  # centre, arc length along the path
    length_mm: float
    kind: Literal["contact", "merged"]
    position: np.ndarray  # (3,) centre of the metal


@dataclass(frozen=True)
class Numbering:
    s_mm: np.ndarray  # (K,) all contacts, measured and estimated, deep -> entry
    numbers: np.ndarray  # (K,) int
    estimated: np.ndarray  # (K,) bool
    spacing_mm: float | None
    flags: list[str]


def measure_lobes(
    ct: Volume, path: Path3D, others: Sequence[Path3D], params: PlacementParams
) -> tuple[list[Lobe], float | None]:
    """Lobes of metal along one shaft, and the arc length where its bolt starts."""
    s = np.arange(
        -params.tip_extension_mm,
        path.length_mm + params.entry_extension_mm,
        params.profile_step_mm,
    )
    near = [o for o in others if o.distance(path.point(s)).min() <= 2 * BOLT_REACH_MM]
    disk = _disk_offsets(params.profile_radius_mm)
    hu = _sample_across(ct, path, near, s, disk)
    spans = _lobe_spans(s, hu.max(axis=1), params)
    bolt_start = _bolt_start(ct, path, near, s, params)
    if bolt_start is not None:
        spans = [span for span in spans if sum(span) / 2 < bolt_start]

    lengths = np.array([end - start for start, end in spans])
    single = lengths[lengths < params.long_lobe_mm]
    longest_contact = params.long_lobe_mm
    if len(single):
        longest_contact = min(longest_contact, params.merged_length_ratio * np.median(single))
    centres = np.array([(start + end) / 2 for start, end in spans])
    positions = _metal_centres(ct, path, near, centres, disk, params)
    lobes = [
        Lobe(float(c), float(n), "merged" if n >= longest_contact else "contact", p)
        for c, n, p in zip(centres, lengths, positions, strict=True)
    ]
    return lobes, bolt_start


def number_contacts(
    lobes: Sequence[Lobe],
    spacing_hint_mm: float | None,
    count_hint: int | None,
    params: PlacementParams,
) -> Numbering:
    """Number lobes 1, 2, 3 from the deep end."""
    s = np.array([lobe.s_mm for lobe in lobes])
    return Numbering(s, np.arange(1, len(s) + 1), np.zeros(len(s), dtype=bool), None, [])


def place_electrodes(
    ct: Volume,
    spots: list[Spot],
    seeds: list[Seed],
    params: PlacementParams = PlacementParams(),  # noqa: B008 - frozen
    fixed: Sequence[Path3D] = (),
    hints: Sequence[tuple[int | None, float | None]] | None = None,
) -> list[Electrode]:
    """One electrode per seed, measured in the CT. `hints[i]` is (count, spacing) for seed i.

    `fixed` paths are electrodes that already exist; their metal is left alone.
    """
    shafts = resolve_shafts(spots, seeds, params, fixed)
    electrodes = []
    for i, shaft in enumerate(shafts):
        others = [other.path for j, other in enumerate(shafts) if j != i] + list(fixed)
        count_hint, spacing_hint = hints[i] if hints else (None, None)
        lobes, bolt_start = measure_lobes(ct, shaft.path, others, params)
        numbering = number_contacts(lobes, spacing_hint, count_hint, params)
        electrodes.append(
            Electrode(
                id="",
                name="",
                origin=shaft.seed.origin,
                target=_as_point(shaft.seed.target),
                entry=_as_point(shaft.seed.entry),
                path=_electrode_path(shaft.path, shaft.seed, numbering, bolt_start),
                contacts=_contacts(shaft.path, lobes, numbering),
                spacing_mm=numbering.spacing_mm,
                count_hint=count_hint,
                spacing_hint_mm=spacing_hint,
                flags=numbering.flags,
            )
        )
    return electrodes


def _contacts(path: Path3D, lobes: Sequence[Lobe], numbering: Numbering) -> list[Contact]:
    measured = iter([lobe.position for lobe in lobes if lobe.kind == "contact"])
    contacts = []
    for s, number, estimated in zip(
        numbering.s_mm, numbering.numbers, numbering.estimated, strict=True
    ):
        position = path.point(s) if estimated else next(measured)
        source = "estimated" if estimated else "measured"
        contacts.append(Contact(int(number), _as_point(position), source))
    return contacts


def _electrode_path(
    path: Path3D, seed: Seed, numbering: Numbering, bolt_start: float | None
) -> list[Point]:
    if len(numbering.s_mm) == 0:
        return [_as_point(seed.target), _as_point(seed.entry)]
    start = numbering.s_mm[0] - PATH_MARGIN_MM
    end = numbering.s_mm[-1] + PATH_MARGIN_MM if bolt_start is None else bolt_start
    steps = np.append(np.arange(start, end, PATH_STEP_MM), end)
    return [_as_point(p) for p in path.point(steps)]


def _as_point(position: np.ndarray) -> Point:
    x, y, z = (float(value) for value in position)
    return x, y, z


def _disk_offsets(radius_mm: float) -> np.ndarray:
    """Centre, 6 points at the inner ring and 12 at `radius_mm`, as (19, 2) offsets in u, v."""
    return np.concatenate(
        ([(0.0, 0.0)], INNER_RING_MM * _directions(6), radius_mm * _directions(12))
    )


def _directions(count: int) -> np.ndarray:
    angles = np.arange(count) * 2 * np.pi / count
    return np.stack((np.cos(angles), np.sin(angles)), axis=1)


def _sample_across(
    ct: Volume, path: Path3D, others: Sequence[Path3D], s: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """HU at `offsets` in the plane across the path, (len(s), len(offsets)).

    A point nearer to one of `others` than to this path reads as air.
    """
    u, v = path.frame(s)
    points = path.point(s)[:, None] + offsets[:, :1] * u[:, None] + offsets[:, 1:] * v[:, None]
    flat = points.reshape(-1, 3)
    hu = ct.sample(flat, fill=AIR_HU)
    own_distance = np.tile(np.linalg.norm(offsets, axis=1), len(s))
    for other in others:
        hu[other.distance(flat) < own_distance] = AIR_HU
    return hu.reshape(len(s), len(offsets))


def _lobe_spans(
    s: np.ndarray, profile: np.ndarray, params: PlacementParams
) -> list[tuple[float, float]]:
    """Start and end of every lobe of metal in a profile."""
    peaks, _ = find_peaks(profile, height=params.metal_hu, prominence=params.min_prominence_hu)
    groups = _group_peaks(profile, peaks, params.min_prominence_hu)
    if not groups:
        return []
    bounds = [0, *(last for _, last in groups[:-1])], [*(f for f, _ in groups[1:]), len(s) - 1]
    spans = []
    for (first, last), before, after in zip(groups, *bounds, strict=True):
        valley = max(profile[before : first + 1].min(), profile[last : after + 1].min())
        level = (profile[first : last + 1].max() + valley) / 2
        start = _crossing(s, profile, first, -1, level)
        spans.append((start, _crossing(s, profile, last, 1, level)))
    return spans


def _group_peaks(profile: np.ndarray, peaks: np.ndarray, min_depth: float) -> list[tuple[int, int]]:
    """Join neighbouring peaks with only a shallow dip between them, as (first, last).

    `find_peaks` gives two equal peaks their full prominence however shallow the dip
    between them, and in a clipped CT every peak is equal.
    """
    groups: list[tuple[int, int]] = []
    for peak in peaks.tolist():
        if groups:
            first, last = groups[-1]
            top = min(profile[first : last + 1].max(), profile[peak])
            dip = top - profile[last : peak + 1].min()
            if dip < max(min_depth, MIN_DIP_SHARE * top):
                groups[-1] = (first, peak)
                continue
        groups.append((peak, peak))
    return groups


def _crossing(s: np.ndarray, profile: np.ndarray, start: int, step: int, level: float) -> float:
    """Arc length where the profile first falls below `level`, going outward from `start`."""
    i = start
    while profile[i] >= level:
        i += step
    inner = i - step
    share = (profile[inner] - level) / (profile[inner] - profile[i])
    return float(s[inner] + share * (s[i] - s[inner]))


def _metal_centres(
    ct: Volume,
    path: Path3D,
    others: Sequence[Path3D],
    s: np.ndarray,
    disk: np.ndarray,
    params: PlacementParams,
) -> np.ndarray:
    """Path points moved sideways onto the centroid of the metal around them."""
    weights = np.maximum(_sample_across(ct, path, others, s, disk) - params.metal_hu / 2, 0)
    total = weights.sum(axis=1, keepdims=True)
    offset = np.divide(weights @ disk, total, out=np.zeros((len(s), 2)), where=total > 0)
    u, v = path.frame(s)
    return path.point(s) + offset[:, :1] * u + offset[:, 1:] * v


def _bolt_start(
    ct: Volume, path: Path3D, others: Sequence[Path3D], s: np.ndarray, params: PlacementParams
) -> float | None:
    """First arc length from which wide metal goes on for the length of a bolt."""
    radii = np.arange(BOLT_RADIUS_STEP_MM, BOLT_REACH_MM + BOLT_RADIUS_STEP_MM, BOLT_RADIUS_STEP_MM)
    offsets = (radii[:, None, None] * _directions(BOLT_DIRECTIONS)).reshape(-1, 2)
    metal = _sample_across(ct, path, others, s, offsets) >= params.metal_hu
    reach = (metal.reshape(len(s), len(radii), BOLT_DIRECTIONS) * radii[:, None]).max(axis=1)
    half = BOLT_DIRECTIONS // 2
    widths = np.median(reach[:, :half] + reach[:, half:], axis=1)

    steps_needed = int(np.ceil(params.bolt_min_length_mm / params.profile_step_mm))
    wide = np.concatenate(([0], np.cumsum(widths >= params.bolt_min_diameter_mm)))
    starts = np.flatnonzero(wide[steps_needed:] - wide[:-steps_needed] == steps_needed)
    return float(s[starts[0]]) if len(starts) else None
