"""Electrodes are found without seeds, and shown along a straight line."""

import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from seegfellow.contacts import place_electrodes, propose_electrodes
from seegfellow.model import PlacementParams
from seegfellow.path import Path3D
from seegfellow.phantom import SCENARIOS, Phantom, PhantomElectrode, make_phantom
from seegfellow.review_sheet import run_case, write_electrode_sheet
from seegfellow.shafts import Seed
from seegfellow.spots import find_spots
from seegfellow.straighten import straighten
from seegfellow.volume import save_volume

PARAMS = PlacementParams()


def head_phantom() -> Phantom:
    """The second and fourth electrodes face each other across the midline, nearly in line."""
    electrodes = [
        PhantomElectrode((5.0, -12.0, 2.0), (1.0, -0.1, 0.1), n_contacts=6, bolt_mm=8.0),
        PhantomElectrode((5.0, 10.0, -3.0), (1.0, 0.1, 0.0), n_contacts=6, bolt_mm=8.0),
        PhantomElectrode((-5.0, -9.0, 4.0), (-1.0, -0.2, 0.15), n_contacts=6, bolt_mm=8.0),
        PhantomElectrode((-5.0, 12.0, -4.0), (-1.0, 0.15, -0.1), n_contacts=6, bolt_mm=8.0),
    ]
    return make_phantom(electrodes, head=True, wire=True)


def test_each_phantom_electrode_is_proposed_once():
    phantom = head_phantom()

    electrodes, _ = propose_electrodes(phantom.ct, PARAMS)

    assert [len(e.contacts) for e in electrodes] == [len(truth) for truth in phantom.truth]
    assert not any(electrode.flags for electrode in electrodes)
    found = np.array([electrode.contacts[0].position for electrode in electrodes])
    true = np.array([truth[0] for truth in phantom.truth])
    distances = np.linalg.norm(found[:, None] - true[None], axis=2)
    assert distances[linear_sum_assignment(distances)].max() <= 1.0


def test_facing_electrodes_in_line_are_both_proposed():
    facing = [
        PhantomElectrode((side * 3.5, 0.0, 0.0), (side, 0.0, 0.0), n_contacts=6, bolt_mm=8.0)
        for side in (1.0, -1.0)
    ]

    electrodes, _ = propose_electrodes(make_phantom(facing, head=True).ct, PARAMS)

    assert [len(electrode.contacts) for electrode in electrodes] == [6, 6]


def test_bent_electrode_is_proposed_once():
    bent = PhantomElectrode((-10.0, 0.0, 0.0), (1.0, 0.1, 0.1), n_contacts=10, bend_mm=3.0)
    phantom = make_phantom([bent], head=True)

    electrodes, _ = propose_electrodes(phantom.ct, PARAMS)

    assert [len(electrode.contacts) for electrode in electrodes] == [bent.n_contacts]


def test_contact_in_line_with_another_electrode_stays_in_its_own_row():
    # The longer electrode points at contact 1 of the other, a little off its axis.
    longer = PhantomElectrode((3.6, 0.6, 0.0), (1.0, 0.0, 0.0), n_contacts=7)
    other = PhantomElectrode((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), n_contacts=6)

    electrodes, _ = propose_electrodes(make_phantom([longer, other], head=True).ct, PARAMS)

    assert [len(electrode.contacts) for electrode in electrodes] == [7, 6]


def test_electrode_with_a_shallow_tip_is_proposed():
    # Across the head: the tip is as near to the far surface as to the middle.
    across = PhantomElectrode((-17.0, 0.0, 0.0), (1.0, 0.0, 0.0), n_contacts=8, bolt_mm=8.0)

    electrodes, _ = propose_electrodes(make_phantom([across], head=True).ct, PARAMS)

    assert [len(electrode.contacts) for electrode in electrodes] == [across.n_contacts]


def test_skull_around_the_lead_is_not_a_contact():
    crossing_skull = PhantomElectrode(
        (-5.0, 0.0, 0.0), (1.0, 0.1, 0.0), 7, bolt_mm=6.0, bolt_offset_mm=13.0, core_share=0.3
    )
    phantom = make_phantom([crossing_skull], head=True)

    electrodes, _ = propose_electrodes(phantom.ct, PARAMS)

    assert [len(electrode.contacts) for electrode in electrodes] == [7]


def test_electrode_without_separate_contacts_is_kept_with_a_warning(tmp_path):
    fused = PhantomElectrode((-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 8, merged=tuple(range(1, 8)))
    phantom = make_phantom([fused], head=True)

    electrodes, _ = propose_electrodes(phantom.ct, PARAMS)

    assert [bool(electrode.flags) for electrode in electrodes] == [True]
    write_electrode_sheet(phantom.ct, electrodes[0], "01", tmp_path / "sheet.png")
    assert (tmp_path / "sheet.png").exists()


def test_straight_block_keeps_contacts_on_the_centre_line():
    phantom = make_phantom(SCENARIOS["bent"].electrodes)
    (truth,) = phantom.truth
    seed = Seed(truth[0], truth[-1], "clicks")
    (electrode,) = place_electrodes(phantom.ct, find_spots(phantom.ct, PARAMS), [seed], PARAMS)
    path = Path3D(np.array(electrode.path))

    block = straighten(phantom.ct, path, s_start_mm=-10.0, s_end_mm=path.length_mm + 10.0)

    s, _ = path.project(truth)
    offsets = truth - path.point(s)
    across = np.stack([np.sum(offsets * axis, axis=1) for axis in path.frame(s)], axis=1)
    assert np.abs(across).max() < 0.5
    mm = np.column_stack((s - block.s0_mm, across + block.half_width_mm))
    at_contacts = block.data[tuple(np.rint(mm / block.mm_per_px).astype(int).T)]
    assert at_contacts.min() >= PARAMS.metal_hu


def test_run_case_writes_one_sheet_per_electrode(tmp_path):
    save_volume(head_phantom().ct, tmp_path / "ct.nii.gz")

    run = run_case(tmp_path)

    electrodes = json.loads((run / "run.json").read_text())["electrodes"]
    assert electrodes
    sheets = {f"electrode-{label}.png" for label in electrodes}
    assert {path.name for path in run.iterdir()} == sheets | {"overview.png", "run.json"}
