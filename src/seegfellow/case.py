"""A case on disk: a folder of scans and one `case.json`, written at every change."""

from __future__ import annotations

import copy
import json
import os
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np

from seegfellow.model import Electrode, PlannedElectrode, Point

SCHEMA_VERSION = 4
NO_PLAN_SCHEMA = 3  # there were no robot plans
NO_SIDES_SCHEMA = 2  # electrodes had no side, and their order meant nothing
T1_SPACE_SCHEMA = 1  # the T1 was the fixed scan, and electrodes were in its space
READABLE_SCHEMAS = (T1_SPACE_SCHEMA, NO_SIDES_SCHEMA, NO_PLAN_SCHEMA, SCHEMA_VERSION)
CASE_FILE = "case.json"
UNDO_DEPTH = 50


class CaseError(Exception):
    """A case that cannot be made, read or used. The message is shown to the user."""


class NotFound(CaseError):
    """There is no such case, scan or electrode."""


@dataclass
class Scan:
    id: str  # "t1", "ct", then "s1", "s2", ...
    name: str  # shown in the UI
    kind: Literal["t1", "ct", "other"]
    file: str  # relative path, "scans/<id>.nii.gz"
    to_ct: list[list[float]]  # 4x4, scan world -> CT space; identity for the CT
    alignment: Literal["identity", "auto", "manual"]
    alignment_checked: bool  # always true for the CT

    @classmethod
    def unaligned(cls, scan_id: str, name: str, kind: Literal["t1", "ct", "other"]) -> Scan:
        return cls(
            id=scan_id,
            name=name,
            kind=kind,
            file=f"scans/{scan_id}.nii.gz",
            to_ct=np.eye(4).tolist(),
            alignment="identity",
            alignment_checked=kind == "ct",
        )


@dataclass
class CaseData:
    schema: int
    name: str
    scans: list[Scan] = field(default_factory=list)
    electrodes: list[Electrode] = field(default_factory=list)
    segmentation: dict | None = None  # {"file": ..., "source": "synthseg" | "imported"}
    surfaces: dict | None = None  # {"lh": "derived/lh.gii", "rh": "derived/rh.gii"}
    next_electrode: int = 1  # next number for an electrode id
    next_scan: int = 1  # next number for an added scan id; ids are never reused
    proposed: bool = False  # true once an electrodes.propose job has finished
    plan: list[PlannedElectrode] = field(default_factory=list)  # of the robot, if one was read

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> CaseData:
        scans = [Scan(**scan) for scan in data["scans"]]
        electrodes = [Electrode.from_json(electrode) for electrode in data["electrodes"]]
        plan = [PlannedElectrode.from_json(planned) for planned in data.get("plan", [])]
        return cls(**{**data, "scans": scans, "electrodes": electrodes, "plan": plan})


@dataclass(frozen=True)
class _Checkpoint:
    electrodes: list[Electrode]
    plan: list[PlannedElectrode]


class CaseStore:
    """The open case, and the undo history of its electrodes and their plan."""

    def __init__(self, folder: Path, data: CaseData):
        self.folder = folder
        self.data = data
        self._undo: deque[_Checkpoint] = deque(maxlen=UNDO_DEPTH)
        self._redo: list[_Checkpoint] = []

    @classmethod
    def create(cls, folder: Path, name: str) -> CaseStore:
        """A new case without scans, in a folder that is new or empty."""
        require_free(folder)
        (folder / "scans").mkdir(parents=True)
        store = cls(folder, CaseData(SCHEMA_VERSION, name))
        store.save()
        return store

    @classmethod
    def open(cls, folder: Path) -> CaseStore:
        try:
            data = json.loads((folder / CASE_FILE).read_text(encoding="utf-8"))
        except (FileNotFoundError, NotADirectoryError) as error:
            raise NotFound("This folder does not hold a case.") from error
        except (OSError, ValueError) as error:
            raise CaseError("The case file could not be read.") from error
        schema = data.get("schema") if isinstance(data, dict) else None
        if schema not in READABLE_SCHEMAS:
            raise CaseError("This case was made with another version of the app.")
        try:
            if schema == T1_SPACE_SCHEMA:
                data = _in_ct_space(data)
            return cls(folder, CaseData.from_json({**data, "schema": SCHEMA_VERSION}))
        except (KeyError, TypeError) as error:
            raise CaseError("The case file is damaged.") from error

    def save(self) -> None:
        """Replace `case.json` in one step, so a crash never leaves half a file."""
        temporary = self.folder / f"{CASE_FILE}.tmp"
        temporary.write_text(json.dumps(self.data.to_json(), indent=1), encoding="utf-8")
        os.replace(temporary, self.folder / CASE_FILE)

    def scan(self, scan_id: str) -> Scan:
        found = next((scan for scan in self.data.scans if scan.id == scan_id), None)
        if found is None:
            raise NotFound(f"This case has no scan {scan_id!r}.")
        return found

    def electrode(self, electrode_id: str) -> Electrode:
        found = next((e for e in self.data.electrodes if e.id == electrode_id), None)
        if found is None:
            raise NotFound("This electrode no longer exists.")
        return found

    def checkpoint(self) -> None:
        """Remember the electrodes and the plan as they are. Call before changing them."""
        self._undo.append(copy.deepcopy(self._current()))
        self._redo.clear()

    def undo(self) -> bool:
        """Go back to the last checkpoint. False when there is none."""
        if not self._undo:
            return False
        self._redo.append(self._current())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        """Take back the last undo. False when there is none."""
        if not self._redo:
            return False
        self._undo.append(self._current())
        self._restore(self._redo.pop())
        return True

    def _current(self) -> _Checkpoint:
        return _Checkpoint(self.data.electrodes, self.data.plan)

    def _restore(self, checkpoint: _Checkpoint) -> None:
        self.data.electrodes, self.data.plan = checkpoint.electrodes, checkpoint.plan


def require_free(folder: Path) -> None:
    """Raise `CaseError` unless a new case can be written to `folder`."""
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise CaseError(f"{folder.name} already exists and is not empty. Choose another name.")


def _in_ct_space(data: dict) -> dict:
    """A case of `T1_SPACE_SCHEMA` with the CT fixed in place of the T1."""
    ct = next(scan for scan in data["scans"] if scan["kind"] == "ct")
    t1_to_ct = np.linalg.inv(ct["to_t1"])
    scans = []
    for old in data["scans"]:
        scan = {key: value for key, value in old.items() if key != "to_t1"}
        scan["to_ct"] = (t1_to_ct @ old["to_t1"]).tolist()
        if scan["kind"] == "ct":
            fixed = Scan.unaligned(scan["id"], scan["name"], "ct")
            scan = {**asdict(fixed), "file": scan["file"]}
        elif scan["kind"] == "t1":  # how well these two fit was noted on the CT
            scan["alignment"] = ct["alignment"]
            scan["alignment_checked"] = ct["alignment_checked"]
        scans.append(scan)
    electrodes = [
        _moved(Electrode.from_json(electrode), t1_to_ct).to_json()
        for electrode in data["electrodes"]
    ]
    return {**data, "scans": scans, "electrodes": electrodes}


def _moved(electrode: Electrode, matrix: np.ndarray) -> Electrode:
    """The electrode with every point taken through a 4x4 matrix."""

    def move(point: Point) -> Point:
        x, y, z = (matrix[:3, :3] @ point + matrix[:3, 3]).tolist()
        return x, y, z

    return replace(
        electrode,
        target=move(electrode.target),
        entry=move(electrode.entry),
        path=[move(point) for point in electrode.path],
        contacts=[replace(c, position=move(c.position)) for c in electrode.contacts],
    )
