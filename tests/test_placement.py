"""Contacts are measured on the metal and numbered from the deep end."""

import numpy as np
import pytest

from seegfellow.contacts import _lobes, place_electrodes
from seegfellow.model import (
    FLAG_COUNT,
    FLAG_GAP,
    FLAG_MERGED,
    FLAG_UNEVEN,
    Electrode,
    PlacementParams,
)
from seegfellow.phantom import SCENARIOS, Phantom, make_phantom
from seegfellow.shafts import Seed
from seegfellow.spots import find_spots

CLIP_HU = 3071.0
PARAMS = PlacementParams()


def build(name: str) -> Phantom:
    scenario = SCENARIOS[name]
    return make_phantom(scenario.electrodes, **scenario.phantom_args)


def place(name: str, hints=None) -> tuple[list[Electrode], list[np.ndarray]]:
    """Place a scenario's electrodes from seeds moved off the truth in random directions."""
    scenario, phantom = SCENARIOS[name], build(name)
    rng = np.random.default_rng(0)

    def moved(point: np.ndarray) -> np.ndarray:
        direction = rng.normal(size=3)
        return point + scenario.seed_offset_mm * direction / np.linalg.norm(direction)

    seeds = [Seed(moved(truth[0]), moved(truth[-1]), "clicks") for truth in phantom.truth]
    spots = find_spots(phantom.ct, PARAMS)
    hints = hints or scenario.hints
    return place_electrodes(phantom.ct, spots, seeds, PARAMS, hints=hints), phantom.truth


def positions(electrode: Electrode) -> np.ndarray:
    return np.array([contact.position for contact in electrode.contacts])


def numbers(electrode: Electrode) -> list[int]:
    return [contact.number for contact in electrode.contacts]


def sources(electrode: Electrode) -> dict[int, str]:
    return {contact.number: contact.source for contact in electrode.contacts}


def has_true_numbers(electrode: Electrode, truth: np.ndarray) -> bool:
    if numbers(electrode) != list(range(1, len(truth) + 1)):
        return False
    distances = np.linalg.norm(positions(electrode)[:, None] - truth[None], axis=2)
    return distances.argmin(axis=1).tolist() == list(range(len(truth)))


def test_phantom_truth_lies_on_metal():
    clipped, unclipped = build("straight"), build("not_clipped")

    at_truth = clipped.ct.sample(clipped.truth[0], fill=0.0)
    np.testing.assert_allclose(at_truth, CLIP_HU, rtol=0, atol=1e-6)
    assert np.all(unclipped.ct.sample(unclipped.truth[0], fill=0.0) > CLIP_HU)


@pytest.mark.parametrize(
    "name",
    [
        "straight",
        "bent",
        "not_clipped",
        "spacing_5mm",
        "high_valleys",
        "solid_core",
        "touching_bolt",
    ],
)
def test_contacts_within_half_mm_of_truth(name):
    (electrode,), (truth,) = place(name)

    assert numbers(electrode) == list(range(1, len(truth) + 1))
    distances = np.linalg.norm(positions(electrode) - truth, axis=1)
    assert distances.max() <= 0.5, f"contact {distances.argmax() + 1} is off the metal"


def test_missing_contact_keeps_later_numbers():
    (electrode,), (truth,) = place("missing_5")

    sixth = next(c for c in electrode.contacts if c.number == 6)
    assert np.linalg.norm(sixth.position - truth[5]) <= 0.5
    assert sources(electrode)[5] == "estimated"
    assert FLAG_GAP in electrode.flags


def test_merged_contacts_are_estimated_and_flagged():
    (electrode,), (truth,) = place("merged_3_4")

    assert has_true_numbers(electrode, truth)
    estimated = [n for n, source in sources(electrode).items() if source == "estimated"]
    assert estimated == [3, 4]
    assert FLAG_MERGED in electrode.flags


def test_gap_that_is_not_whole_is_flagged_not_filled():
    (electrode,), _ = place("extra_gap_after_6")

    assert "estimated" not in sources(electrode).values()
    assert FLAG_UNEVEN in electrode.flags


@pytest.mark.parametrize("name", ["close_tip", "groups_of_6"])
def test_gaps_built_into_an_electrode_are_not_filled(name):
    (electrode,), (truth,) = place(name)

    assert has_true_numbers(electrode, truth)
    assert "estimated" not in sources(electrode).values()
    assert FLAG_UNEVEN in electrode.flags


def test_missing_contact_is_estimated_behind_a_close_tip():
    (electrode,), (truth,) = place("close_tip_missing_5")

    assert has_true_numbers(electrode, truth)
    assert [n for n, source in sources(electrode).items() if source == "estimated"] == [5]


def test_typed_count_that_the_ct_shows_leaves_gaps_empty():
    (free,), (truth,) = place("wider_outside")
    (typed,), _ = place("wider_outside", hints=[(len(truth), None)])

    assert FLAG_GAP in free.flags
    assert has_true_numbers(typed, truth)
    assert "estimated" not in sources(typed).values()


def test_typed_count_does_not_empty_the_place_of_a_missing_contact():
    (electrode,), (truth,) = place("missing_5", hints=[(10, None)])

    assert has_true_numbers(electrode, truth)
    assert sources(electrode)[5] == "estimated"


def test_typed_count_is_reported_not_forced():
    (electrode,), (truth,) = place("typed_count_10")

    assert len(electrode.contacts) == len(truth)
    assert FLAG_COUNT in electrode.flags


def test_hints_do_not_move_measured_contacts():
    (free,), _ = place("straight")
    (hinted,), _ = place("straight", hints=[(None, 5.0)])

    np.testing.assert_array_equal(positions(hinted), positions(free))


@pytest.mark.parametrize("name", ["crossing", "parallel"])
def test_two_electrodes_share_no_contact(name):
    electrodes, truths = place(name)

    first, second = (positions(electrode) for electrode in electrodes)
    assert np.linalg.norm(first[:, None] - second[None], axis=2).min() > 1.0
    for electrode, truth in zip(electrodes, truths, strict=True):
        assert has_true_numbers(electrode, truth) or electrode.flags


def test_facing_electrodes_do_not_count_each_other():
    for electrode, truth in zip(*place("facing"), strict=True):
        assert has_true_numbers(electrode, truth)


@pytest.mark.parametrize("name", ["solid_core", "touching_bolt"])
def test_leaving_out_the_bolt_is_no_warning(name):
    (electrode,), _ = place(name)

    assert electrode.flags == []


def test_lobe_with_a_lower_shoulder_has_ends_around_its_metal():
    # An unclipped contact: a 6000 HU shoulder, a dip too shallow to split it, then the peak.
    profile = np.array([4500, 4500, 5200, 6000, 5500, 8000, 8000, 4600, 4500], dtype=float)

    (lobe,) = _lobes(np.arange(len(profile)), profile, profile >= PARAMS.metal_hu, PARAMS)

    assert 4 < lobe.span[0] < 5 and 6 < lobe.span[1] < 7


def test_spacing_is_estimated_per_electrode():
    electrodes, _ = place("two_spacings")

    true_spacings = [e.spacing_mm for e in SCENARIOS["two_spacings"].electrodes]
    np.testing.assert_allclose([e.spacing_mm for e in electrodes], true_spacings, atol=0.1)


def test_contact_next_to_a_passing_electrode_keeps_its_number():
    (touching, _), (truth, _) = place("touching_tip")
    (passed_by, _), (passed_truth, _) = place("passing_tip")

    assert has_true_numbers(touching, truth)
    assert touching.flags
    assert has_true_numbers(passed_by, passed_truth)


KNOWN_SILENT = {"merged_in_pairs": "every lobe is merged alike, so none stands out"}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason=KNOWN_SILENT[name]))
        if name in KNOWN_SILENT
        else name
        for name in SCENARIOS
    ],
)
def test_no_wrong_number_without_a_flag(name):
    for electrode, truth in zip(*place(name), strict=True):
        assert has_true_numbers(electrode, truth) or electrode.flags, "silent wrong numbering"
