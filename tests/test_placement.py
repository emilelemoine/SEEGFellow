"""Contacts are measured on the metal and numbered from the deep end."""

import numpy as np
import pytest

from seegfellow.contacts import place_electrodes
from seegfellow.model import Electrode, PlacementParams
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


def test_phantom_truth_lies_on_metal():
    clipped, unclipped = build("straight"), build("not_clipped")

    at_truth = clipped.ct.sample(clipped.truth[0], fill=0.0)
    np.testing.assert_allclose(at_truth, CLIP_HU, rtol=0, atol=1e-6)
    assert np.all(unclipped.ct.sample(unclipped.truth[0], fill=0.0) > CLIP_HU)


@pytest.mark.parametrize("name", ["straight", "bent", "not_clipped", "spacing_5mm", "high_valleys"])
def test_contacts_within_half_mm_of_truth(name):
    (electrode,), (truth,) = place(name)

    assert numbers(electrode) == list(range(1, len(truth) + 1))
    distances = np.linalg.norm(positions(electrode) - truth, axis=1)
    assert distances.max() <= 0.5, f"contact {distances.argmax() + 1} is off the metal"
