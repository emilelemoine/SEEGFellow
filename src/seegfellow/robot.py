"""Reads the plan of a ROSA robot, and names the electrodes in the CT by it.

The plan may be off by some millimetres and may hold electrodes that were never placed. So all
of it is laid on the electrodes at once, and a pair that stays far apart gives no name.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from seegfellow.model import Electrode, PlannedElectrode, Point

SECTION = "[TRAJECTORY]"
ENCODING = "latin-1"  # reads any byte; only the names could hold more than ASCII
_POINT = r"\s+".join([r"(-?\d+(?:\.\d+)?)"] * 3)
# Name, two whole numbers (the second is a colour), then each end after a flag.
TRAJECTORY = re.compile(rf"^(\S.*?)\s+\d+\s+\d+\s+\d\s+{_POINT}\s+\d\s+{_POINT}\s", re.MULTILINE)
NAME_END = "^"  # what follows it in a name says where the electrode goes

MATCH_MM = 10.0  # a plan further than this from an electrode does not name it
FIRST_MATCH_MM = 40.0  # while the plan is not yet in place
MATCH_SHRINK = 0.7  # of that distance, from round to round
MAX_ROUNDS = 40
SHORTEST_PLAN_MM = 1.0  # keeps an electrode planned without a direction from dividing by 0
MIN_PAIRS = 3
MIN_PAIR_SHARE = (
    0.7  # of the plan or of the electrodes, whichever are fewer; a mirrored plan has less
)
START_TILTS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)  # about the axis from ear to ear
START_TURNS_DEG = (-15.0, 0.0, 15.0)  # about each of the other two

UNREADABLE = "This file could not be read as a ROSA robot plan."
NO_TRAJECTORIES = "This robot plan holds no electrodes."


class InvalidPlan(ValueError):
    """A plan that cannot be used. The message is shown to the user as written."""


def read_plan(source: Path) -> list[PlannedElectrode]:
    """The electrodes in a `.ros` file, and nothing else of what it holds."""
    try:
        text = source.read_text(encoding=ENCODING)
    except OSError as error:
        raise InvalidPlan(UNREADABLE) from error
    _, found, section = text.partition(SECTION)
    declared = re.match(r"\s*(\d+)\s", section)
    if not found or not declared:
        raise InvalidPlan(UNREADABLE)

    count = int(declared[1])
    if count == 0:
        raise InvalidPlan(NO_TRAJECTORIES)
    plan = [
        PlannedElectrode(_short_name(name), entry=_in_ras(ends[:3]), target=_in_ras(ends[3:]))
        for name, *ends in TRAJECTORY.findall(section)
    ]
    if len(plan) != count:
        raise InvalidPlan(f"Only {len(plan)} of the {count} electrodes in this plan could be read.")
    return plan


def with_plan_names(
    electrodes: Sequence[Electrode], plan: Sequence[PlannedElectrode]
) -> list[Electrode]:
    """The electrodes with their names in the plan. A name that the user typed stays.

    A plan that does not fit changes no name.
    """
    matches = match_plan(electrodes, plan)
    if not matches:
        return list(electrodes)
    named = []
    for index, electrode in enumerate(electrodes):
        planned = plan[matches[index]].name if index in matches else ""
        is_typed = electrode.name not in ("", electrode.planned_name)
        name = electrode.name if is_typed else planned
        named.append(replace(electrode, name=name, planned_name=planned))
    return named


def match_plan(electrodes: Sequence[Electrode], plan: Sequence[PlannedElectrode]) -> dict[int, int]:
    """Which planned electrode each electrode is, by index. Empty when the plan does not fit."""
    needed = max(MIN_PAIRS, MIN_PAIR_SHARE * min(len(electrodes), len(plan)))
    if min(len(electrodes), len(plan)) < needed:
        return {}
    measured = np.array([_measured_ends(electrode) for electrode in electrodes])
    planned = np.array([(planned.target, planned.entry) for planned in plan])
    fits = [_fit(planned, measured, start) for start in _start_rotations()]
    distances = min(fits, key=lambda each: _assign(each)[1])
    pairs, _ = _assign(distances)
    return pairs if len(pairs) >= needed else {}


def _short_name(name: str) -> str:
    return name.partition(NAME_END)[0].strip() or name


def _in_ras(point: Sequence[str]) -> Point:
    left, posterior, superior = (float(value) for value in point)
    return -left, -posterior, superior


def _measured_ends(electrode: Electrode) -> tuple[Point, Point]:
    """The deep and the outer end of the part seen in the CT."""
    if len(electrode.contacts) < 2:
        return electrode.target, electrode.entry
    return electrode.contacts[0].position, electrode.contacts[-1].position


def _start_rotations() -> list[np.ndarray]:
    angles = product(START_TILTS_DEG, START_TURNS_DEG, START_TURNS_DEG)
    return [Rotation.from_euler("xyz", each, degrees=True).as_matrix() for each in angles]


def _fit(planned: np.ndarray, measured: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Lay the plan on the electrodes, and give the distance of every pair, (planned, measured).

    Both hold the deep and the outer end of each electrode, (N, 2, 3).
    """
    deep, outer = planned[:, 0], planned[:, 1]
    planned_lengths = np.linalg.norm(outer - deep, axis=1, keepdims=True)
    along = (outer - deep) / np.maximum(planned_lengths, SHORTEST_PLAN_MM)
    lengths = np.linalg.norm(measured[:, 1] - measured[:, 0], axis=1)
    # A plan runs on to the robot's side, so its outer end is put where each electrode's is.
    ends = np.stack(
        np.broadcast_arrays(deep[:, None], deep[:, None] + along[:, None] * lengths[:, None]),
        axis=2,
    )

    shift = measured[:, 0].mean(axis=0) - rotation @ deep.mean(axis=0)
    limit, previous = FIRST_MATCH_MM, None
    for _ in range(MAX_ROUNDS):
        distances = _pair_distances(ends @ rotation.T + shift, measured)
        pairs, _ = _assign(distances, limit)
        if len(pairs) < MIN_PAIRS or (limit == MATCH_MM and pairs == previous):
            break
        of_measured, of_plan = np.array(list(pairs.items())).T
        moved = ends[of_plan, of_measured].reshape(-1, 3)
        rotation, shift = _rigid(moved, measured[of_measured].reshape(-1, 3))
        previous, limit = pairs, max(MATCH_MM, limit * MATCH_SHRINK)
    return _pair_distances(ends @ rotation.T + shift, measured)


def _pair_distances(ends: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """The root mean square over both ends, (planned, measured)."""
    return np.sqrt(np.mean(np.sum((ends - measured) ** 2, axis=-1), axis=-1))


def _assign(distances: np.ndarray, limit: float = MATCH_MM) -> tuple[dict[int, int], float]:
    """The best pairs within `limit`, as measured -> planned, and what they cost in all."""
    capped = np.minimum(distances, limit)
    rows, columns = linear_sum_assignment(capped)
    is_near = distances[rows, columns] < limit
    pairs = dict(zip(columns[is_near].tolist(), rows[is_near].tolist(), strict=True))
    return pairs, float(capped[rows, columns].sum())


def _rigid(points: np.ndarray, onto: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and the shift that lay `points` on `onto` with the least squared error."""
    middle, onto_middle = points.mean(axis=0), onto.mean(axis=0)
    u, _, vt = np.linalg.svd((points - middle).T @ (onto - onto_middle))
    handedness = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ handedness @ u.T
    return rotation, onto_middle - rotation @ middle
