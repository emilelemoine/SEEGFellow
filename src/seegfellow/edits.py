"""Corrections by hand, as pure functions on an electrode."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from seegfellow.model import FLAG_COUNT, FLAG_EVEN, MIN_CONTACTS, Contact, Electrode, Point
from seegfellow.path import Path3D

DEFAULT_SPACING_MM = 3.5
MIN_EVEN_CONTACTS = 2  # one at each end


class EditError(ValueError):
    """An edit that cannot be made. The message is shown to the user as written."""


def move_contact(e: Electrode, number: int, position: Sequence[float]) -> Electrode:
    """Put one contact somewhere else."""
    index = _index_of(e, number)
    contacts = list(e.contacts)
    contacts[index] = replace(contacts[index], position=_as_point(position), source="manual")
    return replace(e, contacts=contacts)


def set_location(e: Electrode, number: int, location: str) -> Electrode:
    """Say in the user's words where one contact is."""
    index = _index_of(e, number)
    contacts = list(e.contacts)
    contacts[index] = replace(contacts[index], location=location.strip())
    return replace(e, contacts=contacts)


def add_contact(e: Electrode, position: Sequence[float]) -> Electrode:
    """Insert a contact in order along the path, in a free number if there is one."""
    path = _path(e)
    s_new = path.project(np.array([position]))[0][0]
    place = int(np.count_nonzero(path.project(_positions(e))[0] < s_new)) if e.contacts else 0
    inner, outer = e.contacts[:place], e.contacts[place:]

    if inner:
        number = inner[-1].number + 1
    elif outer:
        number = max(outer[0].number - 1, 1)
    else:
        number = 1
    is_taken = bool(outer) and outer[0].number == number
    if is_taken:
        outer = [replace(contact, number=contact.number + 1) for contact in outer]
    return replace(e, contacts=[*inner, Contact(number, _as_point(position), "manual"), *outer])


def delete_contact(e: Electrode, number: int) -> Electrode:
    """Remove a contact and close the numbering."""
    index = _index_of(e, number)
    outer = [replace(contact, number=contact.number - 1) for contact in e.contacts[index + 1 :]]
    return replace(e, contacts=[*e.contacts[:index], *outer])


def slide(e: Electrode, delta_mm: float) -> Electrode:
    """Move every contact along the path, outward when positive, keeping its sideways offset."""
    if not e.contacts:
        return e
    path, positions = _path(e), _positions(e)
    s, _ = path.project(positions)
    offsets = np.einsum("nac,nc->na", _axes(path, s), positions - path.point(s))
    slid = path.point(s + delta_mm) + np.einsum("nac,na->nc", _axes(path, s + delta_mm), offsets)
    contacts = [
        replace(contact, position=_as_point(position), source="manual")
        for contact, position in zip(e.contacts, slid, strict=True)
    ]
    return replace(e, contacts=contacts)


def shift_numbers(e: Electrode, delta: int) -> Electrode:
    """Add `delta` to every number, and remember it for the next refit."""
    if any(contact.number + delta < 1 for contact in e.contacts):
        raise EditError("Contact numbers cannot go below 1.")
    contacts = [replace(contact, number=contact.number + delta) for contact in e.contacts]
    return replace(e, contacts=contacts, number_offset=e.number_offset + delta)


def space_evenly(e: Electrode, count: int) -> Electrode:
    """Put `count` contacts from one end to the other, for an electrode that the CT does not show.

    They take the place of the few that were found, which can be bone on the way.
    """
    if len(e.contacts) >= MIN_CONTACTS:
        raise EditError("The CT shows the contacts of this electrode.")
    if count < MIN_EVEN_CONTACTS:
        raise EditError(f"An electrode needs at least {MIN_EVEN_CONTACTS} contacts.")
    places = np.linspace(e.target, e.entry, count)
    return replace(
        e,
        path=[e.target, e.entry],
        contacts=[Contact(n, _as_point(p), "estimated") for n, p in enumerate(places, start=1)],
        spacing_mm=float(np.linalg.norm(places[1] - places[0])),
        count_hint=count,
        number_offset=0,
        flags=[FLAG_EVEN],
    )


def merge_refit(old: Electrode, new: Electrode, keep_manual: bool) -> Electrode:
    """`new`, a fresh measurement numbered with `old.number_offset`, as the next state of `old`.

    With `keep_manual`, contacts placed by hand stay where they are and take the new numbers.
    A typed location goes to the contact now nearest to where it was typed.
    """
    merged = replace(
        new,
        id=old.id,
        name=old.name,
        side=old.side,
        count_hint=old.count_hint,
        spacing_hint_mm=old.spacing_hint_mm,
        number_offset=old.number_offset,
        touched=old.touched,
        planned_name=old.planned_name,
        reviewed=False,
    )
    reach = (new.spacing_mm or DEFAULT_SPACING_MM) / 2
    if not keep_manual:
        return _with_locations(merged, old, reach)

    unmatched = []
    for manual in (contact for contact in old.contacts if contact.source == "manual"):
        free = [contact for contact in merged.contacts if contact.source != "manual"]
        distances = [np.linalg.norm(np.subtract(c.position, manual.position)) for c in free]
        if free and min(distances) <= reach:
            nearest = free[int(np.argmin(distances))]
            merged = move_contact(merged, nearest.number, manual.position)
        else:
            unmatched.append(manual)
    for manual in unmatched:
        merged = add_contact(merged, manual.position)
    return _with_locations(merged, old, reach)


def with_count_flag(e: Electrode) -> Electrode:
    """Set or clear `count_mismatch` from the typed count and the highest number."""
    highest = max((contact.number for contact in e.contacts), default=0)
    flags = set(e.flags) - {FLAG_COUNT}
    if e.count_hint is not None and e.count_hint != highest:
        flags.add(FLAG_COUNT)
    return replace(e, flags=sorted(flags))


def _with_locations(e: Electrode, old: Electrode, reach: float) -> Electrode:
    """`e` with the typed locations of `old`, each on the nearest contact within `reach`."""
    for contact in (contact for contact in old.contacts if contact.location):
        distances = [
            float(np.linalg.norm(np.subtract(c.position, contact.position))) for c in e.contacts
        ]
        if distances and min(distances) <= reach:
            nearest = e.contacts[int(np.argmin(distances))]
            e = set_location(e, nearest.number, contact.location)
    return e


def _index_of(e: Electrode, number: int) -> int:
    for index, contact in enumerate(e.contacts):
        if contact.number == number:
            return index
    raise EditError(f"This electrode has no contact {number}.")


def _path(e: Electrode) -> Path3D:
    return Path3D(np.array(e.path))


def _positions(e: Electrode) -> np.ndarray:
    return np.array([contact.position for contact in e.contacts])


def _axes(path: Path3D, s: np.ndarray) -> np.ndarray:
    """The u, v and tangent directions at each arc length, (N, 3, 3)."""
    return np.stack([*path.frame(s), path.tangent(s)], axis=1)


def _as_point(position: Sequence[float] | np.ndarray) -> Point:
    x, y, z = (float(value) for value in position)
    return x, y, z
