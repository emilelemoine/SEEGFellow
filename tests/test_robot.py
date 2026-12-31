"""A robot's plan is read whole or refused, and names only the electrodes that it fits."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from seegfellow.model import Contact, Electrode, PlannedElectrode
from seegfellow.phantom import HEAD_ELECTRODES, HEAD_PLAN_NAMES, write_plan
from seegfellow.robot import InvalidPlan, match_plan, read_plan, with_plan_names

LINE = "J'^Front Mid 0 255 1 10.5 -20.25 30.0 1 -1.5 -22.0 12 200.000000 6.000000"
N_ELECTRODES = 12
OFF_MM = 2.0  # how far each end of a plan is from where the electrode went


def ros(tmp_path, *lines: str):
    file = tmp_path / "plan.ros"
    file.write_text("\r\n".join(["[BEGIN]", *lines, "[MARKER]", "0"]), newline="")
    return file


def test_a_plan_is_read_with_short_names_and_in_ras(tmp_path):
    plan = read_plan(ros(tmp_path, "[TRAJECTORY]", "1", LINE, "[ELLIPS]", "0"))

    assert plan == [PlannedElectrode("J'", entry=(-10.5, 20.25, 30.0), target=(1.5, 22.0, 12.0))]


@pytest.mark.parametrize(
    "lines", [(), ("[TRAJECTORY]", "0"), ("[TRAJECTORY]", "2", LINE, "Q' 0 255 1 46.5")]
)
def test_a_plan_that_is_not_whole_is_refused(tmp_path, lines):
    with pytest.raises(InvalidPlan):
        read_plan(ros(tmp_path, *lines))


@pytest.fixture
def implant() -> tuple[list[Electrode], list[PlannedElectrode]]:
    """Electrodes as measured, and their plan in a space of its own, some way off."""
    rng = np.random.default_rng(3)
    turn = Rotation.from_euler("xyz", (22.0, -6.0, 9.0), degrees=True)
    electrodes, plan = [], []
    for index in range(N_ELECTRODES):
        side = 1 if index % 2 else -1
        deep = np.array([side * rng.uniform(5, 30), rng.uniform(-50, 50), rng.uniform(-30, 40)])
        along = np.array([side, *rng.uniform(-0.6, 0.6, 2)])
        along /= np.linalg.norm(along)
        contacts = [
            Contact(n + 1, tuple((deep + 3.5 * n * along).tolist()), "measured") for n in range(10)
        ]
        ends = contacts[0].position, contacts[-1].position
        electrodes.append(Electrode(f"e{index}", "", "auto", *ends, [], contacts, 3.5))
        off = rng.normal(size=(2, 3))
        off *= OFF_MM / np.linalg.norm(off, axis=1, keepdims=True)
        target, entry = turn.apply(np.array([deep, deep + 45 * along]) + off) + (90.0, 40.0, -120.0)
        plan.append(PlannedElectrode(f"P{index}", tuple(entry), tuple(target)))
    return electrodes, plan


def test_electrodes_are_named_whatever_their_order_and_one_placed_elsewhere_is_not(implant):
    electrodes, plan = implant
    moved = replace(plan[4], target=tuple(np.add(plan[4].target, (0.0, 25.0, 0.0))))
    changed = [*plan[:4], moved, *plan[5:]][::-1]

    named = with_plan_names(electrodes[1:], changed)

    expected = ["" if e.id == "e4" else f"P{e.id[1:]}" for e in electrodes[1:]]
    assert [e.planned_name for e in named] == expected
    assert [e.name for e in named] == expected


def test_a_typed_name_stays_beside_the_planned_one(implant):
    electrodes, plan = implant
    typed = replace(electrodes[0], name="LA")

    named = with_plan_names([typed, *electrodes[1:]], plan)[0]

    assert (named.name, named.planned_name) == ("LA", "P0")


def test_names_stay_when_too_few_electrodes_are_left_to_fit_the_plan(implant):
    electrodes, plan = implant
    left = with_plan_names(electrodes, plan)[:2]

    assert with_plan_names(left, plan) == left


def test_the_plan_of_another_head_names_nothing(implant):
    electrodes, plan = implant
    rng = np.random.default_rng(5)
    other = [
        replace(
            planned,
            target=tuple(rng.uniform(-50, 50, 3).tolist()),
            entry=tuple(rng.uniform(-50, 50, 3).tolist()),
        )
        for planned in plan
    ]

    assert match_plan(electrodes, other) == {}


def test_the_plan_of_the_demo_case_is_one_that_can_be_read(tmp_path):
    file = tmp_path / "demo.ros"
    write_plan(file, HEAD_ELECTRODES, HEAD_PLAN_NAMES)

    assert [planned.name for planned in read_plan(file)] == ["P", "J", "P'", "J'"]
