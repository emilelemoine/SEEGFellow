"""Contacts measured in the CT along each shaft, then numbered."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median_low
from typing import Literal

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from seegfellow.model import (
    FLAG_COUNT,
    FLAG_FEW,
    FLAG_GAP,
    FLAG_MERGED,
    FLAG_NEAR,
    FLAG_UNEVEN,
    MIN_CONTACTS,
    Contact,
    Electrode,
    PlacementParams,
    Point,
)
from seegfellow.path import Path3D
from seegfellow.shafts import Seed, propose_seeds, resolve_shafts
from seegfellow.spots import Spot, find_spots, head_depth
from seegfellow.volume import Volume

AIR_HU = -1024.0
INNER_RING_MM = 0.5
NEIGHBOUR_REACH_MM = 8.0  # paths farther away than this own none of the sampled points
BACKGROUND_RADIUS_MM = 3.0  # past the metal of an electrode, inside bone when it crosses bone
PEAK_REACH_MM = 0.5  # metal this near along the path belongs to a peak of the profile
PATH_MARGIN_MM = 5.0  # path kept before contact 1, and past the last contact without a bolt
PATH_STEP_MM = 1.0
ROUNDING_MM = 1e-6
MIN_GAPS_FOR_SPACING = 2
SINGLE_GAP_RATIO = 1.5  # gaps within this ratio of each other are the same spacing
MIN_GROUPS = 3  # two groups have one wide gap, which can as well be a missed contact
MIN_GROUP_CONTACTS = 4
MIN_DIP_SHARE = 0.1  # of the peak; interpolation alone ripples solid metal by up to 7 %
SHARED_TIP_BRIGHTNESS = 0.8  # of a typical contact; metal passing beside the tip gives up to 0.6
TYPICAL_CONTACTS = 4  # the deepest ones, which are far from the bolt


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
    """Lobes of metal along one shaft, and the arc length where its bolt starts.

    Contacts are looked for in the mean brightness around the path. The brightest point across
    the path does not show them: in a clipped CT the metal between contacts can equal it.
    """
    s = np.arange(
        -params.tip_extension_mm,
        path.length_mm + params.entry_extension_mm,
        params.profile_step_mm,
    )
    near = [o for o in others if o.distance(path.point(s)).min() <= NEIGHBOUR_REACH_MM]
    disk = _disk_offsets(params.profile_radius_mm)
    around = _Surroundings.measure(ct, path, near, s, params)
    spans, bolt_start = _contact_spans(s, around, params)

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
    """Number lobes from the deep end, estimating contacts the CT does not show separately.

    The hints change numbers and flags, never a measured position. Wide gaps are part of the
    electrode, and hold no contact, when the typed count is already there or the contacts
    come in equal groups.
    """
    spacing = spacing_hint_mm if spacing_hint_mm is not None else _estimate_spacing(lobes)
    s, estimated = _split_merged(lobes, spacing)
    flags = {FLAG_MERGED} if any(lobe.kind == "merged" for lobe in lobes) else set()

    has_built_in_gaps = len(s) == count_hint or _is_in_equal_groups(s, spacing)

    placed = [(s[0], 1, estimated[0])] if s else []
    for current, is_estimated in zip(s[1:], estimated[1:], strict=True):
        previous, number, _ = placed[-1]
        steps, is_whole = _whole_steps(current - previous, spacing, params)
        if steps > 1 and has_built_in_gaps:
            steps, is_whole = 1, False
        if not is_whole:
            flags.add(FLAG_UNEVEN)
        if steps > 1:
            flags.add(FLAG_GAP)
        for k in range(1, steps):
            between = previous + k * (current - previous) / steps
            placed.append((between, number + k, True))
        placed.append((current, number + steps, is_estimated))

    highest = placed[-1][1] if placed else 0
    if count_hint is not None and count_hint != highest:
        flags.add(FLAG_COUNT)
    if len(placed) < MIN_CONTACTS:
        flags.add(FLAG_FEW)
    return Numbering(
        s_mm=np.array([p[0] for p in placed], dtype=np.float64),
        numbers=np.array([p[1] for p in placed], dtype=int),
        estimated=np.array([p[2] for p in placed], dtype=bool),
        spacing_mm=spacing,
        flags=sorted(flags),
    )


def propose_electrodes(
    ct: Volume,
    params: PlacementParams = PlacementParams(),  # noqa: B008 - frozen
    progress: Callable[[float, str], None] | None = None,
) -> tuple[list[Electrode], list[Spot]]:
    """Every electrode found in the CT with no seed given, and all metal spots."""
    report = progress or (lambda fraction, message: None)
    spots = find_spots(ct, params)
    report(0.1, "Finding electrodes")
    depth = head_depth(ct)
    report(0.3, "Finding electrodes")
    seeds = propose_seeds(spots, depth, params)
    report(0.5, "Measuring contacts")
    electrodes = place_electrodes(ct, spots, seeds, params)
    report(1.0, "Electrodes found")
    return electrodes, spots


def _estimate_spacing(lobes: Sequence[Lobe]) -> float | None:
    """The usual gap. The smallest can be an exception, such as a tip contact set closer."""
    gaps = [
        after.s_mm - before.s_mm
        for before, after in pairwise(lobes)
        if before.kind == after.kind == "contact"
    ]
    if len(gaps) < MIN_GAPS_FOR_SPACING:
        return None
    usual = median_low(gaps)
    return float(np.median([gap for gap in gaps if _is_same_spacing(gap, usual)]))


def _is_same_spacing(gap: float, other: float) -> bool:
    return max(gap, other) <= SINGLE_GAP_RATIO * min(gap, other)


def _is_in_equal_groups(s: Sequence[float], spacing: float | None) -> bool:
    """Whether equal wide gaps cut the contacts into groups of one size, as 6 - 6 - 6."""
    if spacing is None:
        return False
    gaps = np.diff(s)
    wide = np.flatnonzero(gaps > SINGLE_GAP_RATIO * spacing)
    if len(wide) < MIN_GROUPS - 1 or np.ptp(gaps[wide]) > spacing / 2:
        return False
    sizes = np.diff(np.concatenate(([0], wide + 1, [len(s)])))
    return sizes[0] >= MIN_GROUP_CONTACTS and bool(np.all(sizes == sizes[0]))


def _split_merged(lobes: Sequence[Lobe], spacing: float | None) -> tuple[list[float], list[bool]]:
    """Centres of all contacts, with each merged lobe replaced by the contacts it holds."""
    single = [lobe.length_mm for lobe in lobes if lobe.kind == "contact"]
    centres: list[float] = []
    estimated: list[bool] = []
    for lobe in lobes:
        count = 1
        if lobe.kind == "merged" and spacing is not None:
            contact_length = float(np.median(single)) if single else spacing / 2
            count = max(round((lobe.length_mm - contact_length) / spacing) + 1, 1)
        for k in range(count):
            centres.append(lobe.s_mm + (k - (count - 1) / 2) * (spacing or 0.0))
            estimated.append(lobe.kind == "merged")
    return centres, estimated


def _whole_steps(gap: float, spacing: float | None, params: PlacementParams) -> tuple[int, bool]:
    """How many contact numbers a gap spans, and whether it is a whole number of spacings."""
    if spacing is None:
        return 1, True
    steps = round(gap / spacing)
    if steps >= 1 and abs(gap / spacing - steps) <= params.whole_gap_tolerance:
        return steps, True
    return 1, False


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
        if lobes and lobes[-1].length_mm >= params.long_lobe_mm:
            lobes = lobes[:-1]  # a lead or wire, not contacts
        tip = _shared_tip(ct, shaft.path, lobes, params)
        tip_distance = _distance_to_nearest(others, tip.position[None]) if tip else np.inf
        # Another electrode running through the place of a contact can itself be that metal.
        is_tip_unclear = tip_distance < params.profile_radius_mm
        if tip and not is_tip_unclear:
            lobes = [tip, *lobes]
        numbering = number_contacts(lobes, spacing_hint, count_hint, params)
        contacts = _contacts(shaft.path, lobes, numbering)
        flags = set(numbering.flags)
        if is_tip_unclear or _is_near_other(contacts, others, params):
            flags.add(FLAG_NEAR)
        electrodes.append(
            Electrode(
                id="",
                name="",
                origin=shaft.seed.origin,
                target=_as_point(shaft.seed.target),
                entry=_as_point(shaft.seed.entry),
                path=_electrode_path(shaft.path, shaft.seed, numbering, bolt_start),
                contacts=contacts,
                spacing_mm=numbering.spacing_mm,
                count_hint=count_hint,
                spacing_hint_mm=spacing_hint,
                flags=sorted(flags),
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


def _is_near_other(
    contacts: Sequence[Contact], others: Sequence[Path3D], params: PlacementParams
) -> bool:
    if not contacts:
        return False
    positions = np.array([contact.position for contact in contacts])
    return _distance_to_nearest(others, positions) <= params.near_other_mm


def _distance_to_nearest(paths: Sequence[Path3D], positions: np.ndarray) -> float:
    return min((float(path.distance(positions).min()) for path in paths), default=np.inf)


def _shared_tip(
    ct: Volume, path: Path3D, lobes: Sequence[Lobe], params: PlacementParams
) -> Lobe | None:
    """Metal as bright as a contact one spacing deeper than the first lobe.

    Where contact 1 touches another electrode, the two make one blob, which can go to the
    other. It is returned as `merged`, so that its position counts as estimated.
    """
    spacing = _estimate_spacing(lobes)
    if spacing is None:
        return None
    reach = params.whole_gap_tolerance * spacing
    tip_mm = lobes[0].s_mm - spacing
    around_tip = np.arange(tip_mm - reach, tip_mm + reach, params.profile_step_mm)
    s = np.concatenate((around_tip, [lobe.s_mm for lobe in lobes]))
    ring = params.profile_radius_mm * _directions(12)
    brightness = _sample_across(ct, path, [], s, ring).clip(min=0).mean(axis=1)
    at_tip, at_lobes = np.split(brightness, [len(around_tip)])
    if at_tip.max() < SHARED_TIP_BRIGHTNESS * np.median(at_lobes):
        return None
    length = float(np.median([lobe.length_mm for lobe in lobes]))
    return Lobe(tip_mm, length, "merged", path.point(tip_mm))


def _electrode_path(
    path: Path3D, seed: Seed, numbering: Numbering, bolt_start: float | None
) -> list[Point]:
    if len(numbering.s_mm) == 0:
        return [_as_point(seed.target), _as_point(seed.entry)]
    start = numbering.s_mm[0] - PATH_MARGIN_MM
    end = numbering.s_mm[-1] + PATH_MARGIN_MM if bolt_start is None else bolt_start
    steps = np.arange(start, end, PATH_STEP_MM)
    steps = np.append(steps[steps < end - ROUNDING_MM], end)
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

    A point nearer to one of `others` than to this path is NaN. Neither path counts
    beyond its own ends, so metal past this tip can belong to an electrode in line with it.
    """
    u, v = path.frame(s)
    points = path.point(s)[:, None] + offsets[:, :1] * u[:, None] + offsets[:, 1:] * v[:, None]
    flat = points.reshape(-1, 3)
    hu = ct.sample(flat, fill=AIR_HU)
    own_distance = path.distance(flat) if others else None
    for other in others:
        hu[other.distance(flat) < own_distance] = np.nan
    return hu.reshape(len(s), len(offsets))


@dataclass(frozen=True)
class _Surroundings:
    """Brightness in HU around each step along a path, without the points nearer to others."""

    peak: np.ndarray  # brightest point within the profile radius
    inner: np.ndarray  # mean on the circle at the profile radius
    outer: np.ndarray  # mean on the circle at the ring radius
    background: np.ndarray  # median beside the electrode

    @classmethod
    def measure(
        cls,
        ct: Volume,
        path: Path3D,
        others: Sequence[Path3D],
        s: np.ndarray,
        params: PlacementParams,
    ) -> _Surroundings:
        disk = _sample_across(ct, path, others, s, _disk_offsets(params.profile_radius_mm))
        radii = params.profile_radius_mm, params.ring_radius_mm, BACKGROUND_RADIUS_MM
        inner, outer, beside = (
            _sample_across(ct, path, others, s, r * _directions(12)).clip(min=0) for r in radii
        )
        return cls(
            peak=np.nan_to_num(disk, nan=AIR_HU).max(axis=1),
            inner=_over_own_points(np.nanmean, inner),
            outer=_over_own_points(np.nanmean, outer),
            background=_over_own_points(np.nanmedian, beside),
        )


def _over_own_points(statistic: Callable[..., np.ndarray], hu: np.ndarray) -> np.ndarray:
    """A statistic of each row without its NaNs; 0 where every point belongs to others."""
    is_empty = np.isnan(hu).all(axis=1, keepdims=True)
    return statistic(np.where(is_empty, 0.0, hu), axis=1)


@dataclass(frozen=True)
class _Peak:
    """A lobe of a profile, as sample indices."""

    top: int
    before: int  # lowest sample between this lobe and the one before
    after: int
    span: tuple[float, float]  # mm


def _contact_spans(
    s: np.ndarray, around: _Surroundings, params: PlacementParams
) -> tuple[list[tuple[float, float]], float | None]:
    """Start and end of every contact or run of merged contacts, and where the bolt starts."""
    profile = around.inner
    reach = round(PEAK_REACH_MM / params.profile_step_mm)
    is_metal = ndimage.maximum_filter1d(around.peak, 2 * reach + 1) >= params.metal_hu
    contrast = around.inner - around.background
    lobes = [
        lobe
        for lobe in _lobes(s, profile, is_metal, params)
        # Bone around the electrode makes a peak too, but one where the metal stands out less.
        if contrast[lobe.top] > max(contrast[lobe.before], contrast[lobe.after])
    ]
    if not lobes:
        return [], None

    contact_ring = np.median([around.outer[lobe.top] for lobe in lobes[:TYPICAL_CONTACTS]])
    bolt_start = _bolt_start(s, around, float(contact_ring), params)
    if bolt_start is not None:
        lobes = [lobe for lobe in lobes if s[lobe.top] < bolt_start]
    if not lobes:
        return [], bolt_start

    # Uneven brightness of the lead past the last contact makes peaks that are far too dim.
    peaks = [profile[lobe.top] for lobe in lobes]
    valleys = [max(profile[lobe.before], profile[lobe.after]) for lobe in lobes]
    dimmest = (np.median(peaks) + np.median(valleys)) / 2
    return [lobe.span for lobe in lobes if profile[lobe.top] >= dimmest], bolt_start


def _lobes(
    s: np.ndarray, profile: np.ndarray, is_metal: np.ndarray, params: PlacementParams
) -> list[_Peak]:
    peaks, _ = find_peaks(profile, prominence=params.min_prominence_hu)
    groups = _group_peaks(profile, peaks[is_metal[peaks]], params.min_prominence_hu)
    if not groups:
        return []
    bounds = [0, *(last for _, last in groups[:-1])], [*(f for f, _ in groups[1:]), len(s) - 1]
    lobes = []
    for (first, last), start, end in zip(groups, *bounds, strict=True):
        before = start + int(np.argmin(profile[start : first + 1]))
        after = last + int(np.argmin(profile[last : end + 1]))
        top = first + int(np.argmax(profile[first : last + 1]))
        level = (profile[top] + max(profile[before], profile[after])) / 2
        above = first + np.flatnonzero(profile[first : last + 1] >= level)
        left = _crossing(s, profile, above[0], -1, level)
        lobes.append(_Peak(top, before, after, (left, _crossing(s, profile, above[-1], 1, level))))
    return lobes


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
    hu = np.nan_to_num(_sample_across(ct, path, others, s, disk), nan=AIR_HU)
    weights = np.maximum(hu - params.metal_hu / 2, 0)
    total = weights.sum(axis=1, keepdims=True)
    offset = np.divide(weights @ disk, total, out=np.zeros((len(s), 2)), where=total > 0)
    u, v = path.frame(s)
    return path.point(s) + offset[:, :1] * u + offset[:, 1:] * v


def _bolt_start(
    s: np.ndarray, around: _Surroundings, contact_ring_hu: float, params: PlacementParams
) -> float | None:
    """First arc length from which metal thicker than a contact goes on for a bolt's length."""
    is_thick = (around.inner >= params.metal_hu) & (
        around.outer >= params.bolt_brightness_ratio * contact_ring_hu
    )
    steps_needed = int(np.ceil(params.bolt_min_length_mm / params.profile_step_mm))
    thick = np.concatenate(([0], np.cumsum(is_thick)))
    starts = np.flatnonzero(thick[steps_needed:] - thick[:-steps_needed] == steps_needed)
    return float(s[starts[0]]) if len(starts) else None
