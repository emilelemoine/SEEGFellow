"""Compares a fresh run of the finder with the electrodes the user accepted."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from seegfellow.case import CaseStore
from seegfellow.contacts import propose_electrodes
from seegfellow.model import Electrode, PlacementParams
from seegfellow.volume import load_volume

SAME_CONTACT_MM = 1.5
MIN_SHARED = 0.5  # of the contacts of the reference electrode


@dataclass(frozen=True)
class CaseComparison:
    reference_electrodes: int  # reviewed electrodes saved in the case
    found: int  # matched by a fresh run
    same_numbering: int  # matched, and every paired contact has the same number
    renumbered: int  # matched, some paired contact has another number
    renumbered_silent: int  # of those, fresh electrode had no flag
    missed: int  # reference electrode with no match
    extra: int  # fresh electrode matching no reference electrode
    contacts: int  # paired contacts
    median_mm: float  # nan when no contacts were paired
    max_mm: float


@dataclass(frozen=True)
class _Pairing:
    fresh: Electrode
    distances: np.ndarray  # of the paired contacts, mm
    is_renumbered: bool


def compare_case(
    folder: Path,
    params: PlacementParams = PlacementParams(),  # noqa: B008 - frozen
) -> CaseComparison:
    """Find the electrodes of a case again and compare them with its reviewed ones."""
    store = CaseStore.open(folder)
    scan = store.scan("ct")
    ct = load_volume(folder / scan.file, np.float32).with_world(np.array(scan.to_t1))
    fresh, _ = propose_electrodes(ct, params)

    reference = [electrode for electrode in store.data.electrodes if electrode.reviewed]
    matches = [match for e in reference if (match := _match(e, fresh)) is not None]
    renumbered = [match for match in matches if match.is_renumbered]
    matched = {id(match.fresh) for match in matches}
    distances = np.concatenate([np.empty(0), *(match.distances for match in matches)])
    return CaseComparison(
        reference_electrodes=len(reference),
        found=len(matches),
        same_numbering=len(matches) - len(renumbered),
        renumbered=len(renumbered),
        renumbered_silent=sum(not match.fresh.flags for match in renumbered),
        missed=len(reference) - len(matches),
        extra=sum(id(electrode) not in matched for electrode in fresh),
        contacts=len(distances),
        median_mm=float(np.median(distances)) if len(distances) else np.nan,
        max_mm=float(distances.max()) if len(distances) else np.nan,
    )


def case_line(position: int, c: CaseComparison) -> str:
    """One case in words. It is named by its position, never by its folder."""
    return (
        f"case {position}: reference {c.reference_electrodes}  found {c.found}  "
        f"same numbering {c.same_numbering}  "
        f"renumbered {c.renumbered} (silent {c.renumbered_silent})  "
        f"missed {c.missed}  extra {c.extra}  contacts {c.contacts}  "
        f"median {_mm(c.median_mm)}  max {_mm(c.max_mm)}"
    )


def total_line(comparisons: Sequence[CaseComparison]) -> str:
    return (
        f"total: cases {len(comparisons)}  "
        f"reference {sum(c.reference_electrodes for c in comparisons)}  "
        f"renumbered {sum(c.renumbered for c in comparisons)} "
        f"(silent {sum(c.renumbered_silent for c in comparisons)})  "
        f"missed {sum(c.missed for c in comparisons)}"
    )


def _match(reference: Electrode, fresh: Sequence[Electrode]) -> _Pairing | None:
    """The fresh electrode that shares the most contacts, if it shares enough of them."""
    pairings = [_pair(reference, electrode) for electrode in fresh if electrode.contacts]
    best = max(pairings, key=lambda pairing: len(pairing.distances), default=None)
    if best is None or len(best.distances) < max(MIN_SHARED * len(reference.contacts), 1):
        return None
    return best


def _pair(reference: Electrode, fresh: Electrode) -> _Pairing:
    positions = np.array([contact.position for contact in fresh.contacts])
    distances = []
    is_renumbered = False
    for contact in reference.contacts:
        apart = np.linalg.norm(positions - contact.position, axis=1)
        nearest = int(np.argmin(apart))
        if apart[nearest] <= SAME_CONTACT_MM:
            distances.append(apart[nearest])
            is_renumbered |= fresh.contacts[nearest].number != contact.number
    return _Pairing(fresh, np.array(distances), is_renumbered)


def _mm(distance: float) -> str:
    return "-" if np.isnan(distance) else f"{distance:.2f} mm"
