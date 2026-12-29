"""Contacts are measured on the metal and numbered from the deep end."""

import numpy as np

from seegfellow.phantom import SCENARIOS, Phantom, make_phantom

CLIP_HU = 3071.0


def build(name: str) -> Phantom:
    scenario = SCENARIOS[name]
    return make_phantom(scenario.electrodes, **scenario.phantom_args)


def test_phantom_truth_lies_on_metal():
    clipped, unclipped = build("straight"), build("not_clipped")

    at_truth = clipped.ct.sample(clipped.truth[0], fill=0.0)
    np.testing.assert_allclose(at_truth, CLIP_HU, rtol=0, atol=1e-6)
    assert np.all(unclipped.ct.sample(unclipped.truth[0], fill=0.0) > CLIP_HU)
