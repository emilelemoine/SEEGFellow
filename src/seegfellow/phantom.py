"""Synthetic CTs with known contact positions, for the tests and the demo case."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from seegfellow.case import CaseStore, Scan
from seegfellow.robot import SECTION
from seegfellow.volume import Volume, save_volume

AIR_HU = -1024.0
TISSUE_HU = 40.0
BONE_HU = 1000.0
HEAD_SEMI_AXES_MM = np.array((24.0, 29.0, 22.0))
SKULL_MM = 4.0
INNER_BALLS = (((8.0, -5.0, 4.0), 6.0, 10.0), ((-10.0, 9.0, -6.0), 4.0, 70.0))  # centre, radius, HU
CAP_DIAMETER_MM = 4.0
CAP_OFFSET_MM = 4.0
WIRE_DIAMETER_MM = 1.0
WIRE_POINTS = 60
SUBSAMPLES = 5  # per voxel edge, for the share of a voxel that is metal

T1_SHAPE = (96, 96, 96)
T1_VOXEL_MM = (1.0, 1.0, 1.0)
T1_BLUR_MM = 0.6
T1_NOISE = 3.0
CT_HU = (AIR_HU, 10.0, TISSUE_HU, 70.0, BONE_HU)  # every value of the head, and next its T1 one
T1_GREY = (0.0, 60.0, 110.0, 160.0, 30.0)
T1_HEAD_TURN_DEG = 8.0
T1_HEAD_TURN_AXIS = np.array((1.0, 2.0, 2.0)) / 3.0
T1_HEAD_MOVE_MM = (8.0, -6.0, 10.0)
CORTEX_MM = 4.0
LEFT_LABELS = (2, 3)  # inner part, outer part
RIGHT_LABELS = (41, 42)


@dataclass(frozen=True)
class PhantomElectrode:
    target: tuple[float, float, float]  # centre of contact 1, world mm
    direction: tuple[float, float, float]  # deep -> entry, any length
    n_contacts: int
    spacing_mm: float = 3.5
    contact_length_mm: float = 2.0
    diameter_mm: float = 0.8
    bend_mm: float = 0.0  # sideways sag at mid-length of a circular arc
    missing: tuple[int, ...] = ()  # contact numbers with no metal
    merged: tuple[int, ...] = ()  # n: the gap between n and n+1 is filled with metal
    extra_gap: tuple[tuple[int, float], ...] = ()  # (n, mm): add mm between n and n+1
    bolt_mm: float = 0.0  # length of a thick rod past the last contact
    bolt_diameter_mm: float = 4.0
    bolt_offset_mm: float = 5.0  # from the last contact's centre to the rod
    cap_mm: float = 0.0  # length of a separate, thicker piece past the bolt
    core_share: float = 0.0  # metal density of a core from contact 1 to the bolt, 1 = solid

    def arc_positions(self) -> np.ndarray:
        """Arc length of every contact centre from contact 1, (n_contacts,)."""
        gaps = np.full(self.n_contacts - 1, self.spacing_mm)
        for number, extra_mm in self.extra_gap:
            gaps[number - 1] += extra_mm
        return np.concatenate(([0.0], np.cumsum(gaps)))

    def point(self, s: float) -> np.ndarray:
        """World position at arc length `s` from contact 1."""
        along = np.asarray(self.direction) / np.linalg.norm(self.direction)
        if self.bend_mm == 0:
            return np.asarray(self.target) + s * along
        side = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
        side /= np.linalg.norm(side)
        length = self.arc_positions()[-1]
        radius = length**2 / (8 * self.bend_mm)
        half_angle = length / (2 * radius)
        angle = s / radius - half_angle
        forward = radius * (np.sin(angle) + np.sin(half_angle))
        sideways = radius * (np.cos(angle) - np.cos(half_angle))
        return np.asarray(self.target) + forward * along + sideways * side


@dataclass(frozen=True)
class Phantom:
    ct: Volume
    truth: list[np.ndarray]  # per electrode (n_contacts, 3); row n-1 is contact n


@dataclass(frozen=True)
class Scenario:
    electrodes: tuple[PhantomElectrode, ...]
    phantom_args: dict = field(default_factory=dict)  # keyword arguments for make_phantom
    hints: tuple[tuple[int | None, float | None], ...] | None = None  # (count, spacing)
    seed_offset_mm: float = 2.0  # how far the test moves each seed end off the truth


def make_phantom(
    electrodes: Sequence[PhantomElectrode],
    shape: tuple[int, int, int] = (160, 160, 160),
    voxel_mm: tuple[float, float, float] = (0.45, 0.45, 0.5),
    rotation_deg: tuple[float, float, float] = (10.0, -15.0, 20.0),
    head: bool = False,
    wire: bool = False,
    metal_hu: float = 30000.0,
    blur_sigma_mm: float = 0.45,
    noise_hu: float = 20.0,
    clip_hu: float | None = 3071.0,
    seed: int = 0,
) -> Phantom:
    """Draw the electrodes, then blur, add noise and clip as a CT scanner would.

    The world origin is the centre of the volume and the grid is oblique to the world.
    """
    affine = _centred_affine(shape, voxel_mm, rotation_deg)
    metal = np.zeros(shape, dtype=np.float32)
    for electrode in electrodes:
        _draw_electrode(metal, affine, electrode)
    if wire:
        _draw_wire(metal, affine)

    image = _head(shape, affine) if head else np.full(shape, TISSUE_HU, dtype=np.float32)
    image += metal * (metal_hu - image)
    image = ndimage.gaussian_filter(image, blur_sigma_mm / np.asarray(voxel_mm))
    image += np.random.default_rng(seed).normal(0.0, noise_hu, shape).astype(np.float32)
    np.clip(image, AIR_HU, clip_hu, out=image)

    truth = [np.array([e.point(s) for s in e.arc_positions()]) for e in electrodes]
    return Phantom(Volume(image, affine), truth)


def _centred_affine(shape, voxel_mm, rotation_deg) -> np.ndarray:
    affine = np.eye(4)
    rotation = Rotation.from_euler("xyz", rotation_deg, degrees=True).as_matrix()
    affine[:3, :3] = rotation @ np.diag(voxel_mm)
    affine[:3, 3] = -affine[:3, :3] @ ((np.asarray(shape) - 1) / 2)
    return affine


def _head(shape, affine) -> np.ndarray:
    world = _world_grid(shape, affine)
    image = np.full(shape, AIR_HU, dtype=np.float32)
    image[_in_ellipsoid(world, HEAD_SEMI_AXES_MM + SKULL_MM)] = BONE_HU
    image[_in_ellipsoid(world, HEAD_SEMI_AXES_MM)] = TISSUE_HU
    for centre, radius, hu in INNER_BALLS:
        image[_in_ellipsoid(world, (radius,) * 3, centre)] = hu
    return image


def _world_grid(shape, affine) -> list[np.ndarray]:
    """The world x, y and z of every voxel."""
    index = np.indices(shape, dtype=np.float32, sparse=True)
    return [sum(affine[r, c] * index[c] for c in range(3)) + affine[r, 3] for r in range(3)]


def _in_ellipsoid(world, semi_axes, centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    squared = [((world[r] - centre[r]) / semi_axes[r]) ** 2 for r in range(3)]
    return np.less_equal(squared[0] + squared[1] + squared[2], 1.0)


def _draw_electrode(metal: np.ndarray, affine: np.ndarray, electrode: PhantomElectrode) -> None:
    arc = electrode.arc_positions()
    half = electrode.contact_length_mm / 2
    radius = electrode.diameter_mm / 2
    for number, s in enumerate(arc, start=1):
        if number not in electrode.missing:
            _draw_rod(metal, affine, electrode.point(s - half), electrode.point(s + half), radius)
    for number in electrode.merged:
        ends = electrode.point(arc[number - 1]), electrode.point(arc[number])
        _draw_rod(metal, affine, *ends, radius)
    bolt_start = arc[-1] + electrode.bolt_offset_mm
    if electrode.bolt_mm > 0:
        ends = electrode.point(bolt_start), electrode.point(bolt_start + electrode.bolt_mm)
        _draw_rod(metal, affine, *ends, electrode.bolt_diameter_mm / 2)
    if electrode.cap_mm > 0:
        cap_start = bolt_start + electrode.bolt_mm + CAP_OFFSET_MM
        ends = electrode.point(cap_start), electrode.point(cap_start + electrode.cap_mm)
        _draw_rod(metal, affine, *ends, CAP_DIAMETER_MM / 2)
    if electrode.core_share > 0:
        ends = electrode.point(0.0), electrode.point(bolt_start)
        _draw_rod(metal, affine, *ends, radius, electrode.core_share)


def _draw_wire(metal: np.ndarray, affine: np.ndarray) -> None:
    """A curve over the top of the head, lying on its surface."""
    radius = WIRE_DIAMETER_MM / 2
    semi_axes = HEAD_SEMI_AXES_MM + SKULL_MM + radius
    angle = np.linspace(np.radians(30), np.radians(150), WIRE_POINTS)
    tilt = 0.4 * np.sin(2 * angle)
    unit = np.stack((np.cos(angle), np.sin(angle) * np.sin(tilt), np.sin(angle) * np.cos(tilt)), 1)
    points = unit * semi_axes
    for start, end in zip(points[:-1], points[1:], strict=True):
        overlap = radius * (end - start) / np.linalg.norm(end - start)
        _draw_rod(metal, affine, start - overlap, end + overlap, radius)


def _draw_rod(
    metal, affine, start: np.ndarray, end: np.ndarray, radius: float, density: float = 1.0
) -> None:
    """Raise `metal` to the share of each voxel that lies inside a cylinder, times `density`."""
    inverse = np.linalg.inv(affine)
    ends = np.stack((start, end)) @ inverse[:3, :3].T + inverse[:3, 3]
    margin = radius * np.linalg.norm(inverse[:3, :3], axis=1) + 1
    low = np.maximum(np.floor(ends.min(0) - margin), 0).astype(int)
    high = np.minimum(np.ceil(ends.max(0) + margin) + 1, metal.shape).astype(int)
    if np.any(high <= low):
        return

    size = high - low
    fine = [low[a] - 0.5 + (np.arange(size[a] * SUBSAMPLES) + 0.5) / SUBSAMPLES for a in range(3)]
    grid = np.stack(np.meshgrid(*fine, indexing="ij"), axis=-1)
    offset = grid @ affine[:3, :3].T + affine[:3, 3] - start
    length = np.linalg.norm(end - start)
    axis = (end - start) / length
    along = offset @ axis
    across_squared = np.sum(offset**2, axis=-1) - along**2
    inside = (along >= 0) & (along <= length) & (across_squared <= radius**2)
    blocks = inside.reshape(size[0], SUBSAMPLES, size[1], SUBSAMPLES, size[2], SUBSAMPLES)
    region = tuple(slice(lo, hi) for lo, hi in zip(low, high, strict=True))
    metal[region] = np.maximum(metal[region], density * blocks.mean(axis=(1, 3, 5)))


STRAIGHT = PhantomElectrode(target=(-14.0, 9.0, -8.0), direction=(1.0, -0.5, 0.4), n_contacts=10)
BENT = PhantomElectrode(
    target=(-24.0, 18.0, 0.0), direction=(0.8, -0.6, 0.0), n_contacts=18, bend_mm=2.0
)
# As in the first real case: the metal between contacts is as bright as the contacts once
# clipped, and the bolt is hardly thicker than a contact.
SOLID_CORE = replace(
    STRAIGHT,
    target=(-24.0, 14.0, -12.0),
    core_share=0.3,
    bolt_mm=10.0,
    bolt_diameter_mm=2.4,
    bolt_offset_mm=9.0,
    cap_mm=3.0,
)
# A tip contact set closer, then every gap twice as wide.
CLOSE_TIP = replace(
    STRAIGHT,
    target=(-20.0, 10.0, -8.0),
    n_contacts=9,
    spacing_mm=3.0,
    extra_gap=tuple((n, 3.0) for n in range(2, 9)),
)
WIDER_OUTSIDE = replace(CLOSE_TIP, extra_gap=tuple((n, 3.0) for n in range(5, 9)))
GROUPS_OF_6 = replace(  # each gap between groups has the width of three spacings
    STRAIGHT, target=(-30.0, 15.0, -12.0), n_contacts=18, extra_gap=((6, 7.0), (12, 7.0))
)
LONG_VOLUME = {"shape": (200, 200, 200)}
BLOOMING = {"metal_hu": 60000.0, "blur_sigma_mm": 0.6}


def _crossing_pair() -> tuple[PhantomElectrode, PhantomElectrode]:
    """Two shafts at 60 degrees whose axes meet midway between contacts 5 and 6 of each."""
    to_meeting_point = 4.5 * STRAIGHT.spacing_mm
    directions = [(np.cos(a), np.sin(a), 0.0) for a in np.radians((30, -30))]
    first, second = (
        PhantomElectrode(
            target=(-to_meeting_point * d[0], -to_meeting_point * d[1], 0.0),
            direction=d,
            n_contacts=10,
        )
        for d in directions
    )
    return first, second


def _touching_pair(
    passing_mm: float, has_contact: bool = True
) -> tuple[PhantomElectrode, PhantomElectrode]:
    """An electrode, and one passing beside its contact 1, or one spacing past its tip."""
    tip_mm = -3.5 if has_contact else 0.0
    return (
        PhantomElectrode((tip_mm, 0.0, 0.0), (1.0, 0.0, 0.0), n_contacts=8),
        PhantomElectrode((-3.5, -14.0, passing_mm), (0.0, 1.0, 0.0), n_contacts=9),
    )


SCENARIOS: dict[str, Scenario] = {
    "straight": Scenario((STRAIGHT,)),
    "bent": Scenario((BENT,)),
    "not_clipped": Scenario((STRAIGHT,), {"clip_hu": None}),
    "spacing_5mm": Scenario((replace(STRAIGHT, n_contacts=8, spacing_mm=5.0),)),
    "high_valleys": Scenario((STRAIGHT,), {"metal_hu": 60000.0, "blur_sigma_mm": 0.8}),
    "missing_5": Scenario((replace(STRAIGHT, missing=(5,)),)),
    "merged_3_4": Scenario((replace(STRAIGHT, merged=(3,)),)),
    "merged_in_pairs": Scenario((replace(STRAIGHT, n_contacts=8, merged=(1, 3, 5, 7)),)),
    "extra_gap_after_6": Scenario((replace(STRAIGHT, extra_gap=((6, 5.5),)),)),
    "close_tip": Scenario((CLOSE_TIP,)),
    "close_tip_missing_5": Scenario((replace(CLOSE_TIP, missing=(5,)),)),
    "wider_outside": Scenario((WIDER_OUTSIDE,)),
    "groups_of_6": Scenario((GROUPS_OF_6,), LONG_VOLUME),
    "typed_count_10": Scenario((replace(STRAIGHT, n_contacts=8),), hints=((10, None),)),
    "crossing": Scenario(_crossing_pair()),
    "parallel": Scenario(
        (
            PhantomElectrode((-15.0, 0.0, 0.0), (1.0, 0.0, 0.0), n_contacts=10),
            PhantomElectrode((-15.0, 2.0, 0.0), (1.0, 0.0, 0.0), n_contacts=10),
        ),
        seed_offset_mm=0.5,
    ),
    "facing": Scenario(
        (
            PhantomElectrode((3.5, 0.0, 0.0), (1.0, 0.0, 0.0), n_contacts=8),
            PhantomElectrode((-3.5, 0.0, 0.0), (-1.0, 0.0, 0.0), n_contacts=8),
        )
    ),
    "solid_core": Scenario((SOLID_CORE,), BLOOMING),
    "touching_bolt": Scenario((replace(SOLID_CORE, bolt_offset_mm=2.5),), BLOOMING),
    "touching_tip": Scenario(_touching_pair(passing_mm=1.2), BLOOMING),
    "passing_tip": Scenario(_touching_pair(passing_mm=1.2, has_contact=False), BLOOMING),
    "crossed_tip": Scenario(_touching_pair(passing_mm=0.9), BLOOMING),
    "two_spacings": Scenario(
        (
            PhantomElectrode((-15.0, -8.0, 0.0), (1.0, 0.1, 0.0), n_contacts=10),
            PhantomElectrode((-15.0, 8.0, 0.0), (1.0, -0.1, 0.2), n_contacts=7, spacing_mm=5.0),
        )
    ),
}

# The second and fourth electrodes face each other across the midline, nearly in line.
HEAD_ELECTRODES = (
    PhantomElectrode((5.0, -12.0, 2.0), (1.0, -0.1, 0.1), n_contacts=6, bolt_mm=8.0),
    PhantomElectrode((5.0, 10.0, -3.0), (1.0, 0.1, 0.0), n_contacts=6, bolt_mm=8.0),
    PhantomElectrode((-5.0, -9.0, 4.0), (-1.0, -0.2, 0.15), n_contacts=6, bolt_mm=8.0),
    PhantomElectrode((-5.0, 12.0, -4.0), (-1.0, 0.15, -0.1), n_contacts=6, bolt_mm=8.0),
)
HEAD_PLAN_NAMES = ("P^Back-Mid", "J^Front-Mid", "P'^Back-Mid", "J'^Front-Mid")
PLAN_PAST_SKULL_MM = 12.0  # how far a planned entry lies beyond the last contact


def make_phantom_case(folder: Path) -> None:
    """A case with a CT and a T1 of one head, not aligned to each other, and no electrodes.

    Beside the folder go labels of the brain on the T1 grid, in `<folder name>-labels.nii.gz`,
    and a robot's plan of the electrodes, in `<folder name>.ros`.
    """
    store = CaseStore.create(folder, folder.name)
    t1, labels = _t1_and_labels()
    ct = make_phantom(HEAD_ELECTRODES, head=True, wire=True).ct
    for scan, volume in (
        (Scan.unaligned("t1", "T1", "t1"), t1),
        (Scan.unaligned("ct", "CT", "ct"), ct),
    ):
        whole = Volume(np.rint(volume.data).astype(np.int16), volume.affine)
        save_volume(whole, folder / scan.file)
        store.data.scans.append(scan)
    store.save()
    save_volume(labels, folder.with_name(f"{folder.name}-labels.nii.gz"))
    write_plan(folder.with_name(f"{folder.name}.ros"), HEAD_ELECTRODES, HEAD_PLAN_NAMES)


def write_plan(file: Path, electrodes: Sequence[PhantomElectrode], names: Sequence[str]) -> None:
    """A `.ros` file with the electrodes in the space of the T1, as the robot's planning has it."""
    matrix = head_to_t1()
    lines = ["[BEGIN]", SECTION, str(len(electrodes))]
    for name, electrode in zip(names, electrodes, strict=True):
        length = electrode.arc_positions()[-1] + PLAN_PAST_SKULL_MM
        ends = (matrix[:3, :3] @ electrode.point(s) + matrix[:3, 3] for s in (length, 0.0))
        entry, target = (f"1 {-r:.6f} {-a:.6f} {s:.6f}" for r, a, s in ends)
        lines += [f"{name} 0 255 {entry} {target} 200.000000 6.000000", "[ELLIPS]", "0"]
    lines += ["[MARKER]", "0", "[END]"]
    file.write_text("\r\n".join(lines) + "\r\n", encoding="ascii", newline="")


def head_to_t1() -> np.ndarray:
    """The 4x4 matrix from the head, which is also the CT's space, to the T1's world."""
    matrix = np.eye(4)
    turn = np.radians(T1_HEAD_TURN_DEG) * T1_HEAD_TURN_AXIS
    matrix[:3, :3] = Rotation.from_rotvec(turn).as_matrix()
    matrix[:3, 3] = T1_HEAD_MOVE_MM
    return matrix


def _t1_and_labels() -> tuple[Volume, Volume]:
    affine = _centred_affine(T1_SHAPE, T1_VOXEL_MM, (0.0, 0.0, 0.0))
    voxel_to_head = np.linalg.inv(head_to_t1()) @ affine

    image = np.interp(_head(T1_SHAPE, voxel_to_head), CT_HU, T1_GREY)
    image = ndimage.gaussian_filter(image, T1_BLUR_MM)
    image += np.random.default_rng(0).normal(0.0, T1_NOISE, T1_SHAPE)

    world = _world_grid(T1_SHAPE, voxel_to_head)
    is_brain = _in_ellipsoid(world, HEAD_SEMI_AXES_MM)
    is_inner = _in_ellipsoid(world, HEAD_SEMI_AXES_MM - CORTEX_MM)
    is_left = world[0] < 0
    labels = np.zeros(T1_SHAPE, dtype=np.uint8)
    for side, (inner, outer) in ((is_left, LEFT_LABELS), (~is_left, RIGHT_LABELS)):
        labels[side & is_brain] = outer
        labels[side & is_inner] = inner
    return Volume(np.maximum(image, 0.0), affine), Volume(labels, affine)
