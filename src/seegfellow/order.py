"""The order of the electrodes: the left ones, then the right ones, each from front to back.

The user may drag an electrode elsewhere, so a new one is put in without moving the others.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from seegfellow.model import SIDES, Electrode, Side
from seegfellow.spots import head_mask
from seegfellow.volume import Volume

RIGHT, ANTERIOR = 0, 1  # axes of a point


def head_middle(ct: Volume) -> float:
    """The R coordinate, in mm, that has half of the head on either side."""
    head = head_mask(ct)
    to_right = head.affine[RIGHT]
    return float(np.median(np.argwhere(head.data) @ to_right[:3] + to_right[3]))


def side_of(electrode: Electrode, middle: float) -> Side:
    """By the end further from the middle: the other may lie near it, or past it."""
    offsets = [end[RIGHT] - middle for end in (electrode.entry, electrode.target)]
    return "left" if max(offsets, key=abs) < 0 else "right"


def with_electrode(
    electrodes: Sequence[Electrode], new: Electrode, middle: float
) -> list[Electrode]:
    """Put `new` in front of the first electrode of its side whose deep end is further back."""
    side = side_of(new, middle)
    peers = [e for e in electrodes if e.side == side]
    is_behind = [e.target[ANTERIOR] < new.target[ANTERIOR] for e in peers]
    return put(electrodes, new, side, is_behind.index(True) if any(is_behind) else len(peers))


def put(
    electrodes: Sequence[Electrode], electrode: Electrode, side: Side, index: int
) -> list[Electrode]:
    """Put `electrode` at place `index` among the others of `side`, taking it from its old place."""
    others = [e for e in electrodes if e.id != electrode.id]
    lists = {each: [e for e in others if e.side == each] for each in SIDES}
    lists[side].insert(index, replace(electrode, side=side))
    return [e for each in SIDES for e in lists[each]]
