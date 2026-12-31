"""Electrodes, contacts, warning flags and placement parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

FLAG_GAP = "gap"  # one or more contacts estimated inside a whole-number gap
FLAG_MERGED = "merged"  # contacts estimated inside one long blob of metal
FLAG_UNEVEN = "uneven_spacing"  # a gap that is not a whole number of spacings
FLAG_COUNT = "count_mismatch"  # typed count differs from what the CT shows
FLAG_FEW = "few_contacts"  # fewer than MIN_CONTACTS, or none
FLAG_EVEN = "evenly_spaced"  # not seen in the CT; all are spaced between the two ends
FLAG_NEAR = "near_other"  # another electrode passes within 2 mm of a contact

MIN_CONTACTS = 4

Point = tuple[float, float, float]
Side = Literal["left", "right"]
SIDES: tuple[Side, ...] = ("left", "right")  # in the order of the list


@dataclass(frozen=True)
class PlacementParams:
    metal_hu: float = 2000.0
    spot_sigma_mm: float = 0.6
    spot_min_separation_mm: float = 1.2
    shaft_radius_mm: float = 1.5
    capture_radii_mm: tuple[float, float] = (4.0, 2.5)  # first two rounds of resolve_shafts
    min_chain_spots: int = 4
    max_chain_gap_mm: float = 12.0
    min_span_mm: float = 10.0
    min_depth_mm: float = 15.0  # of the deepest spot of a row
    profile_step_mm: float = 0.1
    profile_radius_mm: float = 1.0
    ring_radius_mm: float = 1.5  # where contacts differ most from the metal between them
    min_prominence_hu: float = 60.0
    tip_extension_mm: float = 10.0
    entry_extension_mm: float = 15.0
    merged_length_ratio: float = 1.6
    long_lobe_mm: float = 8.0  # a lobe this long is never a single contact
    bolt_min_length_mm: float = 4.0
    bolt_brightness_ratio: float = 1.5  # to a contact, at ring_radius_mm
    unowned_radius_mm: float = 2.0
    whole_gap_tolerance: float = 0.2  # |gap/spacing - round(gap/spacing)| <= this is a whole gap
    near_other_mm: float = 2.0


@dataclass(frozen=True)
class PlannedElectrode:
    name: str
    entry: Point  # mm, R-A-S axes, in the plan's own space
    target: Point

    @classmethod
    def from_json(cls, data: dict) -> PlannedElectrode:
        return cls(data["name"], tuple(data["entry"]), tuple(data["target"]))


@dataclass
class Contact:
    number: int  # 1 = deepest
    position: Point  # mm
    source: Literal["measured", "estimated", "manual"]
    region: str = ""  # found by the app; "" until a segmentation exists
    location: str = ""  # typed by the user


@dataclass
class Electrode:
    id: str  # "e1", "e2", ...; never reused in a case
    name: str  # "" until the user names it
    origin: Literal["auto", "clicks"]
    target: Point  # deep-end seed point
    entry: Point  # entry-end seed point
    path: list[Point]  # centre line, 1 mm steps, deep -> entry
    contacts: list[Contact]  # sorted by number
    spacing_mm: float | None  # estimated from the CT, per electrode
    count_hint: int | None = None  # typed by the user, optional
    spacing_hint_mm: float | None = None  # typed by the user, optional
    flags: list[str] = field(default_factory=list)
    reviewed: bool = False
    number_offset: int = 0  # added to every number
    side: Side | None = None  # of the head; None until it is put in the list
    touched: bool = False  # true once any electrode or contact method changed it
    planned_name: str = ""  # in the robot's plan; "" when the plan does not hold it

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> Electrode:
        contacts = [Contact(**{**c, "position": tuple(c["position"])}) for c in data["contacts"]]
        points = {
            "target": tuple(data["target"]),
            "entry": tuple(data["entry"]),
            "path": [tuple(p) for p in data["path"]],
        }
        return cls(**{**data, **points, "contacts": contacts})
