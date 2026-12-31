"""Corrections by hand change what they should and nothing else."""

from dataclasses import replace

import numpy as np
import pytest

from seegfellow.case import CaseStore
from seegfellow.compare import compare_case
from seegfellow.contacts import place_electrodes, propose_electrodes
from seegfellow.edits import (
    EditError,
    add_contact,
    delete_contact,
    merge_refit,
    move_contact,
    set_location,
    shift_numbers,
    slide,
    space_evenly,
)
from seegfellow.model import Contact, Electrode, PlacementParams
from seegfellow.order import side_of
from seegfellow.phantom import SCENARIOS, make_phantom, make_phantom_case
from seegfellow.shafts import Seed
from seegfellow.spots import find_spots
from seegfellow.volume import load_volume


def electrode(numbers: list[int]) -> Electrode:
    """Contact n lies at x = 4 n mm on a straight path, 0.3 mm to the side."""
    return Electrode(
        id="e1",
        name="",
        origin="clicks",
        target=(0.0, 0.0, 0.0),
        entry=(40.0, 0.0, 0.0),
        path=[(float(x), 0.0, 0.0) for x in range(41)],
        contacts=[Contact(n, (4.0 * n, 0.3, 0.0), "measured") for n in numbers],
        spacing_mm=4.0,
    )


def numbers_by_x(e: Electrode) -> dict[float, int]:
    return {contact.position[0]: contact.number for contact in e.contacts}


@pytest.fixture(scope="module")
def measure():
    """Measures the `straight` phantom electrode afresh at each call."""
    phantom = make_phantom(SCENARIOS["straight"].electrodes)
    spots = find_spots(phantom.ct, PlacementParams())
    seed = Seed(phantom.truth[0][0], phantom.truth[0][-1], "clicks")
    return lambda: place_electrodes(phantom.ct, spots, [seed])[0]


def test_delete_closes_the_numbering():
    edited = delete_contact(electrode([1, 2, 3, 4]), 2)

    assert numbers_by_x(edited) == {4.0: 1, 12.0: 2, 16.0: 3}


def test_move_changes_one_contact_only():
    before = electrode([1, 2, 3])

    after = move_contact(before, 2, (8.5, 1.0, 0.0))

    assert after.contacts[1] == Contact(2, (8.5, 1.0, 0.0), "manual")
    assert replace(after, contacts=[]) == replace(before, contacts=[])
    assert [after.contacts[0], after.contacts[2]] == [before.contacts[0], before.contacts[2]]


@pytest.mark.parametrize("found", [[], [1, 2]])
def test_even_contacts_run_from_end_to_end_and_carry_a_warning(found):
    spaced = space_evenly(electrode(found), 11)

    assert numbers_by_x(spaced) == {4.0 * n: n + 1 for n in range(11)}
    assert {contact.source for contact in spaced.contacts} == {"estimated"}
    assert spaced.spacing_mm == 4.0
    assert spaced.flags == ["evenly_spaced"]


@pytest.mark.parametrize(("numbers", "count"), [([1, 2, 3, 4], 8), ([], 1)])
def test_even_contacts_replace_no_measured_electrode_and_are_two_or_more(numbers, count):
    with pytest.raises(EditError):
        space_evenly(electrode(numbers), count)


def test_slide_keeps_distances_between_contacts(measure):
    before = measure()

    after = slide(before, 2.0)

    old, new = (np.array([c.position for c in e.contacts]) for e in (before, after))
    np.testing.assert_allclose(np.linalg.norm(new - old, axis=1), 2.0, atol=0.02)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(new, axis=0), axis=1),
        np.linalg.norm(np.diff(old, axis=0), axis=1),
        atol=0.02,
    )


def test_add_takes_a_free_number_before_shifting():
    with_hole = electrode([1, 2, 3, 4, 6, 7])

    filled = add_contact(with_hole, (20.0, 0.0, 0.0))
    squeezed = add_contact(with_hole, (10.0, 0.0, 0.0))

    assert numbers_by_x(filled) == {**numbers_by_x(with_hole), 20.0: 5}
    assert numbers_by_x(squeezed) == {4.0: 1, 8.0: 2, 10.0: 3, 12.0: 4, 16.0: 5, 24.0: 7, 28.0: 8}


def test_refit_keeps_a_hand_moved_contact(measure):
    first = measure()
    by_hand = tuple(np.add(first.contacts[2].position, (0.0, 0.0, 1.0)).tolist())

    refitted = merge_refit(move_contact(first, 3, by_hand), measure(), keep_manual=True)

    assert refitted.contacts[2] == Contact(3, by_hand, "manual")
    assert [contact.source for contact in refitted.contacts].count("manual") == 1


def test_refit_keeps_a_contact_added_where_nothing_was_measured(measure):
    first = measure()
    deepest, second = (np.array(contact.position) for contact in first.contacts[:2])
    beyond_tip = tuple((2 * deepest - second).tolist())

    refitted = merge_refit(add_contact(first, beyond_tip), measure(), keep_manual=True)

    assert refitted.contacts[0] == Contact(1, beyond_tip, "manual")
    assert [c.number for c in refitted.contacts] == list(range(1, len(first.contacts) + 2))


@pytest.mark.parametrize("keep_manual", [True, False])
def test_refit_leaves_a_typed_location_at_its_place(measure, keep_manual):
    first = measure()
    typed = set_location(first, 3, " amygdala ")
    missing_tip = delete_contact(typed, 1)

    refitted = merge_refit(missing_tip, measure(), keep_manual)

    assert [c.location for c in missing_tip.contacts[:3]] == ["", "amygdala", ""]
    assert [c.location for c in refitted.contacts[:4]] == ["", "", "amygdala", ""]


@pytest.mark.parametrize(
    ("entry", "target", "side"),
    [(5.0, -35.0, "left"), (-60.0, 4.0, "left"), (-5.0, 35.0, "right"), (60.0, -4.0, "right")],
)
def test_an_electrode_across_the_middle_is_on_the_side_it_reaches_furthest(entry, target, side):
    crossing = replace(electrode([1]), entry=(entry, 0.0, 0.0), target=(target, 0.0, 0.0))

    assert side_of(crossing, middle=0.0) == side


def test_shifted_numbers_survive_refit(measure):
    shifted = shift_numbers(measure(), 1)

    fresh = shift_numbers(measure(), shifted.number_offset)
    refitted = merge_refit(shifted, fresh, keep_manual=True)

    assert refitted.contacts[0].number == 2
    assert refitted.number_offset == 1


def test_compare_reports_a_shift_by_one_as_renumbered(tmp_path):
    make_phantom_case(tmp_path / "demo")
    store = CaseStore.open(tmp_path / "demo")
    ct = load_volume(store.folder / store.scan("ct").file, np.float32)
    found = [replace(e, reviewed=True) for e in propose_electrodes(ct)[0]]
    store.data.electrodes = [shift_numbers(found[0], 1), *found[1:]]
    store.save()

    comparison = compare_case(store.folder)

    assert comparison.renumbered == 1
    assert comparison.same_numbering == len(found) - 1
    assert comparison.max_mm < 0.01
