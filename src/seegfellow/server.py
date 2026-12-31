"""The engine's side of the link with the app: one JSON object per line."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import platform
import shutil
import sys
import tempfile
import threading
import traceback
import uuid
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np

from seegfellow import __version__
from seegfellow.anatomy import as_segmentation, hemisphere_surfaces, label_points
from seegfellow.case import CaseError, CaseStore, NotFound, Scan, require_free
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
    with_count_flag,
)
from seegfellow.export import write_viewer
from seegfellow.jobs import JobError, JobRunner
from seegfellow.model import FLAG_COUNT, SIDES, Electrode, PlacementParams, Side
from seegfellow.order import head_middle, put, with_electrode
from seegfellow.path import Path3D
from seegfellow.registration import register_rigid
from seegfellow.robot import InvalidPlan, match_plan, read_plan, with_plan_names
from seegfellow.scans import InvalidScan, check_ct, import_scan
from seegfellow.shafts import Seed
from seegfellow.spots import Spot, find_spots, head_mask
from seegfellow.straighten import StraightBlock, straighten
from seegfellow.surface import NoSurface, save_surface, surface_of
from seegfellow.synthseg import find_models, segment, usable_threads
from seegfellow.volume import Volume, load_volume, save_volume

PROTOCOL_VERSION = 1
STDIN_FD = 0
STDOUT_FD = 1
STDERR_FD = 2
WINDOWS_STD_HANDLES = {STDIN_FD: -10, STDOUT_FD: -11}
SAME_PLACE_MM = 1.5  # a proposal this near to an existing electrode repeats it
USER_FIELDS = {"name", "count_hint", "spacing_hint_mm", "reviewed"}
BLOCKS_FOLDER = "derived/blocks"
HEAD_FILE = "derived/head.gii"
SEGMENTATION_FILE = "anatomy/segmentation.nii.gz"
SURFACE_FILES = {"lh": "derived/lh.gii", "rh": "derived/rh.gii"}
HEAD_BLUR_VOXELS = 1.0
PACKAGES = ("numpy", "scipy", "nibabel", "SimpleITK", "onnxruntime", "skimage")
NO_MODELS = "The brain region models were not found. Choose the folder that holds them."
NOT_MODELS = (
    "This folder does not hold the brain region models. "
    "Choose the one with the folder synthseg and its .onnx files."
)
PLAN_MISFIT = (
    "This plan does not fit the electrodes in the CT. Check that it is the plan of this patient."
)
NO_VIEWER = "The viewer is not in this copy of the app."
EXPORT_UNALIGNED = "Align the T1 to the CT first. Its contacts would be in the wrong place."
NO_BRAIN = "No brain was found in the T1. Check that the right scan was chosen as the T1."
BLOCK_MARGIN_MM = 10.0  # shown before the start of the path and past its end
BLOCK_FRAME_MM = 1.0
WIDE_HALF_WIDTH_MM = 16.0  # enough of the T1 to tell the gyri around a contact
WIDE_MM_PER_PX = 0.5
T1_BRIGHT_PERCENTILE = 99.5  # shown at T1_BRIGHT in the block, whatever the scanner's scale
T1_BRIGHT = 4000.0


def claim_protocol_stream() -> TextIO:
    """The original stdout; everything else written to stdout goes to stderr from now on."""
    out = os.fdopen(os.dup(STDOUT_FD), "w", encoding="utf-8", newline="\n")
    _redirect(STDOUT_FD, STDERR_FD)
    sys.stdout = sys.stderr
    return out


def claim_request_stream() -> TextIO:
    """The original stdin; anything else that reads stdin finds it empty from now on.

    On Windows a job's process hangs at its start if its stdin is a pipe that the engine waits on.
    """
    requests = os.fdopen(os.dup(STDIN_FD), encoding="utf-8", errors="replace")
    empty = os.open(os.devnull, os.O_RDONLY)
    _redirect(STDIN_FD, empty)
    os.close(empty)
    return requests


def _redirect(descriptor: int, source: int) -> None:
    """Point a standard stream at `source`, for this process and for the jobs it starts."""
    os.dup2(source, descriptor)
    if sys.platform == "win32":  # jobs get the handle, which dup2 does not set in a packed program
        import ctypes
        import msvcrt

        handle = ctypes.c_void_p(msvcrt.get_osfhandle(descriptor))
        ctypes.windll.kernel32.SetStdHandle(WINDOWS_STD_HANDLES[descriptor], handle)


@dataclass
class _OpenCase:
    store: CaseStore
    ct: Volume | None = None  # once it has been read
    spots: list[Spot] | None = None  # metal in the CT, once it has been looked for
    # In CT space, once they have been read. The T1 is scaled for the along-electrode view.
    t1: Volume | None = None
    segmentation: Volume | None = None


class Server:
    """Answers requests about the one open case."""

    def __init__(self, models: Sequence[Path], out: TextIO, viewer: Path | None = None):
        self._models = list(models)  # folders to look in, the first one first
        self._viewer = viewer  # the page that an exported case is put in
        self._out = out
        self._out_lock = threading.Lock()
        self._lock = threading.RLock()  # held while the case is read or changed
        self._open_case: _OpenCase | None = None
        self.jobs = JobRunner(self._write, self._lock)
        self._methods: dict[str, Callable[..., Any]] = {
            "ping": self._ping,
            "diagnose": self._diagnose,
            "models.use": self._models_use,
            "case.create": self._case_create,
            "case.open": self._case_open,
            "case.close": self._case_close,
            "case.export": self._case_export,
            "job.cancel": self._job_cancel,
            "scan.add": self._scan_add,
            "scan.align": self._scan_align,
            "scan.set_matrix": self._scan_set_matrix,
            "scan.accept_alignment": self._scan_accept_alignment,
            "scan.remove": self._scan_remove,
            "electrodes.propose": self._electrodes_propose,
            "plan.import": self._plan_import,
            "electrode.add": self._electrode_add,
            "electrode.update": self._electrode_update,
            "electrode.refit": self._electrode_refit,
            "electrode.realign": self._electrode_realign,
            "electrode.space_evenly": self._electrode_space_evenly,
            "electrode.move": self._electrode_move,
            "electrode.delete": self._electrode_delete,
            "electrode.slide": self._electrode_slide,
            "electrode.shift_numbers": self._electrode_shift_numbers,
            "electrode.block": self._electrode_block,
            "head.surface": self._head_surface,
            "contact.move": self._contact_move,
            "contact.set_location": self._contact_set_location,
            "contact.add": self._contact_add,
            "contact.delete": self._contact_delete,
            "segmentation.import": self._segmentation_import,
            "segmentation.run": self._segmentation_run,
            "undo": self._undo,
            "redo": self._redo,
        }

    def handle(self, request: dict) -> dict:
        """The reply to one request. Never raises."""
        request_id = request.get("id") if isinstance(request, dict) else None
        try:
            with self._lock:
                return {"id": request_id, "result": self._call(request)}
        except JobError as error:
            return {"id": request_id, "error": error.to_json()}
        except CaseError as error:
            code = "not_found" if isinstance(error, NotFound) else "bad_request"
            return {"id": request_id, "error": JobError(code, str(error)).to_json()}
        except EditError as error:
            return {"id": request_id, "error": JobError("bad_request", str(error)).to_json()}
        except Exception as error:
            traceback.print_exc()
            message = f"Unexpected problem in the engine: {error}"
            return {"id": request_id, "error": JobError("internal", message).to_json()}

    def serve(self, lines: Iterable[str]) -> None:
        """Answer every line until the input ends, then cancel the jobs that are left."""
        try:
            for line in lines:
                self._answer(line)
        finally:
            self.jobs.shutdown()

    def _answer(self, line: str) -> None:
        try:
            request = json.loads(line)
        except ValueError:
            error = JobError("bad_request", "The engine got a line that is not JSON.")
            self._write({"id": None, "error": error.to_json()})
            return
        with self._lock:  # so that no job event overtakes an older reply
            self._write(self.handle(request))

    def _write(self, message: dict) -> None:
        with self._out_lock:
            self._out.write(json.dumps(message) + "\n")
            self._out.flush()

    def _call(self, request: dict) -> Any:
        if not isinstance(request, dict):
            raise JobError("bad_request", "A request must be a JSON object.")
        name = request.get("method")
        method = self._methods.get(name) if isinstance(name, str) else None
        if method is None:
            raise JobError("bad_request", f"The engine has no method {name!r}.")
        params = request.get("params") or {}
        try:
            inspect.signature(method).bind(**params)
        except TypeError as error:
            raise JobError("bad_request", f"Wrong parameters for {name}: {error}.") from error
        return method(**params)

    def _ping(self) -> dict:
        return {"engine_version": __version__, "protocol": PROTOCOL_VERSION}

    def _diagnose(self) -> dict:
        """What the engine finds on this computer. Names no case and no file."""
        return {
            "engine_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: _package_version(name) for name in PACKAGES},
            "models_found": self._synthseg_dir() is not None,
            "temp_writable": _is_temp_writable(),
        }

    def _models_use(self, folder: str) -> dict:
        """Look for the models in this folder first, from now on."""
        chosen = Path(folder)
        if find_models(chosen) is None:
            raise JobError("no_models", NOT_MODELS)
        self._models.insert(0, chosen)
        return {}

    def _synthseg_dir(self) -> Path | None:
        """Looked up at each use: a network drive may come and go."""
        return next(filter(None, map(find_models, self._models)), None)

    def _case_create(
        self, folder: str, name: str, t1: str, ct: str, ros: str | None = None
    ) -> dict:
        case_folder = Path(folder)
        require_free(case_folder)
        self.jobs.cancel_all()
        partial = case_folder.with_name(f".{case_folder.name}-{uuid.uuid4().hex}")

        def on_done(_: dict) -> dict:
            if case_folder.exists():
                case_folder.rmdir()  # empty; Windows does not rename onto a folder
            partial.rename(case_folder)
            self._open_case = _OpenCase(CaseStore.open(case_folder))
            return self._case_json()

        job = self.jobs.submit(
            "create",
            import_case,
            prepare=lambda: (partial, name, Path(t1), Path(ct), Path(ros) if ros else None),
            on_done=on_done,
            cleanup=lambda: shutil.rmtree(partial, ignore_errors=True),
        )
        return {"job": job}

    def _case_open(self, folder: str) -> dict:
        self.jobs.cancel_all()
        store = CaseStore.open(Path(folder))
        self._open_case = _OpenCase(store)
        self._give_sides()
        surfaces = store.data.surfaces or {}
        if not all((store.folder / file).exists() for file in surfaces.values()):
            self._submit_surfaces()
        return self._case_json()

    def _case_close(self) -> dict:
        self.jobs.cancel_all()
        self._open_case = None
        return {}

    def _case_export(self, path: str) -> dict:
        """Queue writing the case, without its CT, as a page to look at in a browser."""
        store = self._case().store
        viewer = self._viewer
        if viewer is None or not viewer.exists():
            raise JobError("no_viewer", NO_VIEWER)
        if store.scan("t1").alignment == "identity":
            raise JobError("bad_request", EXPORT_UNALIGNED)
        out = Path(path)
        partial = out.with_name(f".{uuid.uuid4().hex}.html")

        def prepare() -> tuple:
            data = store.data
            head = None if data.surfaces else self._head_surface()["head"]
            scans = [asdict(scan) for scan in data.scans if scan.kind != "ct"]
            case = {
                "name": data.name,
                "exported": date.today().isoformat(),
                "scans": scans,
                "surfaces": data.surfaces,
                "head": head,
                **self._electrodes_json(),
            }
            surfaces = [head] if head else list((data.surfaces or {}).values())
            files = [*(scan["file"] for scan in scans), *surfaces]
            return viewer, partial, store.folder, case, files

        def on_done(_: dict) -> dict:
            try:
                partial.replace(out)
            except OSError as error:
                raise _export_error(error) from error
            return {"path": str(out)}

        job = self._submit_for_case(
            "export",
            export_viewer,
            prepare,
            on_done,
            cleanup=lambda: partial.unlink(missing_ok=True),
        )
        return {"job": job}

    def _job_cancel(self, job: str) -> dict:
        self.jobs.cancel(job)  # a job that has just ended is no error
        return {}

    def _submit_for_case(
        self,
        name: str,
        target: Callable[..., dict],
        prepare: Callable[[], tuple],
        on_done: Callable[[dict], dict],
        cleanup: Callable[[], None] | None = None,
    ) -> str:
        """Queue a job on the open case. It fails if a new case has taken its place by then."""
        case = self._case()

        def prepare_if_open() -> tuple:
            if self._open_case is not case:
                raise JobError("no_case", "Another case was opened before this could start.")
            return prepare()

        return self.jobs.submit(name, target, prepare_if_open, on_done, cleanup)

    def _scan_add(self, path: str, name: str) -> dict:
        store = self._case().store
        partial = store.folder / "scans" / f".{uuid.uuid4().hex}.nii.gz"

        def on_done(result: dict) -> dict:
            scan = Scan.unaligned(f"s{store.data.next_scan}", name, "other")
            to_ct = np.array(store.scan("t1").to_ct) @ result["to_t1"]
            scan.to_ct, scan.alignment = to_ct.tolist(), "auto"
            store.data.next_scan += 1
            partial.rename(store.folder / scan.file)
            store.data.scans.append(scan)
            store.save()
            return asdict(scan)

        job = self._submit_for_case(
            "add_scan",
            add_scan,
            prepare=lambda: (Path(path), partial, store.folder / store.scan("t1").file),
            on_done=on_done,
            cleanup=lambda: partial.unlink(missing_ok=True),
        )
        return {"job": job}

    def _scan_align(self, scan_id: str, from_current: bool) -> dict:
        """Queue finding the scan's place: the T1 on the CT, any other scan on the T1.

        Two MRIs of one head are easier to match than an MRI and a CT.
        """
        store = self._movable_scan(scan_id)[0]

        def prepare() -> tuple:
            scan, t1 = self._movable_scan(scan_id)[1], store.scan("t1")
            partner = store.scan("ct") if scan.kind == "t1" else scan
            initial = np.linalg.inv(t1.to_ct) @ partner.to_ct if from_current else None
            return store.folder / t1.file, store.folder / partner.file, initial, scan.to_ct

        def on_done(result: dict) -> dict:
            scan = self._movable_scan(scan_id)[1]
            if scan.to_ct != result["used"]:
                raise JobError("stale", "The scan was moved while aligning. Run it again.")
            to_t1 = np.array(result["to_t1"])
            is_t1 = scan.kind == "t1"
            to_ct = np.linalg.inv(to_t1) if is_t1 else np.array(store.scan("t1").to_ct) @ to_t1
            return self._place_scan(scan, to_ct.tolist(), "auto")

        return {"job": self._submit_for_case("align", align_scan, prepare, on_done)}

    def _scan_set_matrix(self, scan_id: str, to_ct: list[list[float]]) -> dict:
        return self._place_scan(self._movable_scan(scan_id)[1], to_ct, "manual")

    def _scan_accept_alignment(self, scan_id: str) -> dict:
        store, scan = self._movable_scan(scan_id)
        scan.alignment_checked = True
        store.save()
        return asdict(scan)

    def _scan_remove(self, scan_id: str) -> dict:
        store = self._case().store
        scan = store.scan(scan_id)
        if scan.kind != "other":
            raise JobError("bad_request", "The T1 and the CT cannot be removed from a case.")
        (store.folder / scan.file).unlink(missing_ok=True)  # first: if it fails, the scan stays
        store.data.scans.remove(scan)
        store.save()
        return {}

    def _movable_scan(self, scan_id: str) -> tuple[CaseStore, Scan]:
        """A scan other than the CT, whose space is that of the case."""
        store = self._case().store
        scan = next((scan for scan in store.data.scans if scan.id == scan_id), None)
        if scan is None:
            raise JobError("not_found", "This scan is no longer in the case.")
        if scan.kind == "ct":
            raise JobError("bad_request", "The CT stays where it is. Other scans move to it.")
        return store, scan

    def _place_scan(
        self, scan: Scan, to_ct: list[list[float]], alignment: Literal["auto", "manual"]
    ) -> dict:
        """Give a scan its matrix. The scans aligned to the T1, and its regions, move with it."""
        case = self._case()
        change = np.array(to_ct) @ np.linalg.inv(scan.to_ct)
        scan.to_ct, scan.alignment, scan.alignment_checked = to_ct, alignment, False
        if scan.kind == "t1":
            for other in case.store.data.scans:
                if other.kind == "other":
                    other.to_ct = (change @ other.to_ct).tolist()
            case.t1 = case.t1 and case.t1.with_world(change)
            case.segmentation = case.segmentation and case.segmentation.with_world(change)
            self._refresh_regions()
        case.store.save()
        scans = [asdict(each) for each in case.store.data.scans]
        return {"scan_id": scan.id, "scans": scans, **self._electrodes_json()}

    def _electrodes_propose(self) -> dict:
        def prepare() -> tuple:
            store = self._case().store
            return (store.folder / store.scan("ct").file,)

        self._case()
        return {"job": self.jobs.submit("propose", find_electrodes, prepare, self._take_proposals)}

    def _take_proposals(self, result: dict) -> dict:
        case = self._case()
        data = case.store.data
        proposals = [Electrode.from_json(electrode) for electrode in result["electrodes"]]
        spots = [Spot(np.array(spot["position"]), spot["peak_hu"]) for spot in result["spots"]]

        kept = [e for e in data.electrodes if e.origin != "auto" or e.touched]
        new = [e for e in proposals if not any(_is_same_place(e, other) for other in kept)]
        case.store.checkpoint()
        data.electrodes = kept
        for electrode in new:
            electrode.id = f"e{data.next_electrode}"
            data.next_electrode += 1
            data.electrodes = with_electrode(data.electrodes, electrode, result["head_middle"])
        data.electrodes = with_plan_names(data.electrodes, data.plan)
        data.proposed = True
        case.spots = spots
        self._refresh_regions()
        case.store.save()
        return self._electrodes_json()

    def _plan_import(self, path: str) -> dict:
        """Name the electrodes by a robot plan, and keep the plan for those found later."""
        store = self._case().store
        try:
            plan = read_plan(Path(path))
        except InvalidPlan as error:
            raise JobError("bad_request", str(error)) from error
        if store.data.electrodes and not match_plan(store.data.electrodes, plan):
            raise JobError("bad_request", PLAN_MISFIT)
        store.checkpoint()
        store.data.plan = plan
        store.data.electrodes = with_plan_names(store.data.electrodes, plan)
        store.save()
        return self._plan_json()

    def _electrode_add(self, target: list[float], entry: list[float], name: str = "") -> dict:
        _require_apart(target, entry)
        store = self._case().store
        data = store.data
        seed = Seed(np.array(target), np.array(entry), "clicks")
        electrode = self._measure(seed, data.electrodes, (None, None))
        electrode.id = f"e{data.next_electrode}"
        electrode.name = name
        electrode.touched = True
        store.checkpoint()
        data.next_electrode += 1
        data.electrodes = with_electrode(data.electrodes, electrode, head_middle(self._ct()))
        data.electrodes = with_plan_names(data.electrodes, data.plan)
        self._refresh_regions()
        store.save()
        return {"added": electrode.id, **self._electrodes_json()}

    def _electrode_update(self, id: str, **changes: Any) -> dict:
        if unknown := changes.keys() - USER_FIELDS:
            raise JobError("bad_request", f"An electrode has no field {sorted(unknown)} to set.")
        for hint in ("count_hint", "spacing_hint_mm"):
            if changes.get(hint) is not None and changes[hint] <= 0:
                raise JobError(
                    "bad_request", "The number of contacts and the spacing must be above 0."
                )
        old = self._case().store.electrode(id)
        new = replace(old, **changes)
        if new.count_hint != old.count_hint:
            new = self._with_typed_count(new)
        if new.spacing_hint_mm != old.spacing_hint_mm:
            new = self._refitted(new, keep_manual=True)
        return self._save_electrode(new)

    def _electrode_refit(self, id: str, keep_manual: bool) -> dict:
        old = self._case().store.electrode(id)
        return self._save_electrode(self._refitted(old, keep_manual))

    def _electrode_realign(self, id: str, target: list[float], entry: list[float]) -> dict:
        """Measure an electrode again between two other ends, and see what the plan calls it now."""
        _require_apart(target, entry)
        store = self._case().store
        data = store.data
        old = replace(
            store.electrode(id),
            target=tuple(target),
            entry=tuple(entry),
            origin="clicks",
            number_offset=0,  # it made up for contacts that the old ends had missed
            touched=True,
        )
        new = self._refitted(old, keep_manual=False)
        store.checkpoint()
        electrodes = [new if e.id == id else e for e in data.electrodes]
        data.electrodes = with_plan_names(electrodes, data.plan)
        self._refresh_regions()
        store.save()
        return self._electrodes_json()

    def _electrode_space_evenly(self, id: str, count: int) -> dict:
        return self._save_electrode(space_evenly(self._case().store.electrode(id), count))

    def _electrode_move(self, id: str, side: Side, index: int) -> dict:
        """Put an electrode at place `index` among the others of a side of the list."""
        if side not in SIDES:
            raise JobError("bad_request", f"There is no side {side!r}.")
        store = self._case().store
        electrode = replace(store.electrode(id), touched=True)
        store.checkpoint()
        store.data.electrodes = put(store.data.electrodes, electrode, side, index)
        store.save()
        return self._electrodes_json()

    def _electrode_delete(self, id: str) -> dict:
        store = self._case().store
        gone = store.electrode(id)
        store.checkpoint()
        store.data.electrodes.remove(gone)
        store.save()
        return {}

    def _electrode_slide(self, id: str, delta_mm: float) -> dict:
        return self._save_electrode(slide(self._case().store.electrode(id), delta_mm))

    def _electrode_shift_numbers(self, id: str, delta: int) -> dict:
        return self._save_electrode(shift_numbers(self._case().store.electrode(id), delta))

    def _contact_move(self, id: str, number: int, position: list[float]) -> dict:
        return self._save_electrode(
            move_contact(self._case().store.electrode(id), number, position)
        )

    def _contact_set_location(self, id: str, number: int, location: str) -> dict:
        return self._save_electrode(
            set_location(self._case().store.electrode(id), number, location)
        )

    def _contact_add(self, id: str, position: list[float]) -> dict:
        return self._save_electrode(add_contact(self._case().store.electrode(id), position))

    def _contact_delete(self, id: str, number: int) -> dict:
        return self._save_electrode(delete_contact(self._case().store.electrode(id), number))

    def _undo(self) -> dict:
        self._case().store.undo()
        return self._save_restored()

    def _redo(self) -> dict:
        self._case().store.redo()
        return self._save_restored()

    def _electrode_block(self, id: str) -> dict:
        """Straighten the scans along the electrode into new files, and delete its older ones."""
        store = self._case().store
        path = Path3D(np.array(store.electrode(id).path))
        start, end = -BLOCK_MARGIN_MM, path.length_mm + BLOCK_MARGIN_MM
        block = straighten(self._ct(), path, start, end)
        is_aligned = store.scan("t1").alignment != "identity"

        folder = store.folder / BLOCKS_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        older = list(folder.glob(f"{id}-*.i16"))
        serial = max((int(file.stem.split("-")[1]) for file in older), default=0) + 1

        def write(name: str, straightened: StraightBlock) -> str:
            file = f"{BLOCKS_FOLDER}/{id}-{serial}-{name}.i16"
            straightened.data.astype("<i2").tofile(store.folder / file)
            return file

        ct_file = write("ct", block)
        wide = None
        if is_aligned:
            size = {"half_width_mm": WIDE_HALF_WIDTH_MM, "mm_per_px": WIDE_MM_PER_PX}
            wide_t1 = straighten(self._t1(), path, start, end, fill=0.0, **size)
            wide_ct = straighten(self._ct(), path, start, end, **size)
            wide = {
                "t1": write("wide-t1", wide_t1),
                "ct": write("wide-ct", wide_ct),
                "shape": list(wide_t1.data.shape),
                "mm_per_px": wide_t1.mm_per_px,
                "s0_mm": wide_t1.s0_mm,
                "half_width_mm": wide_t1.half_width_mm,
            }
        for file in older:
            with suppress(PermissionError):  # Windows: the app still reads it; the next call tries
                file.unlink()

        frame_s = start + BLOCK_FRAME_MM * np.arange(np.ceil((end - start) / BLOCK_FRAME_MM) + 1)
        points, (u, v) = path.point(frame_s), path.frame(frame_s)
        return {
            "ct": ct_file,
            "wide": wide,
            "shape": list(block.data.shape),
            "mm_per_px": block.mm_per_px,
            "s0_mm": block.s0_mm,
            "half_width_mm": block.half_width_mm,
            "frames": [
                {"s_mm": float(s), "p": points[i].tolist(), "u": u[i].tolist(), "v": v[i].tolist()}
                for i, s in enumerate(frame_s)
            ],
        }

    def _head_surface(self) -> dict:
        """Write the outside of the head in the CT."""
        path = self._case().store.folder / HEAD_FILE
        path.parent.mkdir(exist_ok=True)
        save_surface(*surface_of(head_mask(self._ct()), HEAD_BLUR_VOXELS), path)
        return {"head": HEAD_FILE}

    def _segmentation_import(self, path: str) -> dict:
        job = self._submit_segmentation("import_regions", import_segmentation, Path(path))
        return {"job": job}

    def _segmentation_run(self) -> dict:
        store = self._case().store
        models = self._synthseg_dir()
        if models is None:
            raise JobError("no_models", NO_MODELS)
        t1 = store.folder / store.scan("t1").file
        job = self._submit_segmentation("regions", run_synthseg, t1, models)
        return {"job": job}

    def _submit_segmentation(
        self, name: str, target: Callable[..., dict], source: Path, *args: Any
    ) -> str:
        """Queue `target(source, folder, *args)`, which leaves a segmentation and its surfaces."""
        store = self._case().store
        partial = store.folder / f".{uuid.uuid4().hex}"

        def on_done(result: dict) -> dict:
            files = {"segmentation": SEGMENTATION_FILE, **SURFACE_FILES}
            for file in files.values():
                (store.folder / file).parent.mkdir(exist_ok=True)
                (partial / Path(file).name).replace(store.folder / file)
            store.data.segmentation = {"file": SEGMENTATION_FILE, "source": result["source"]}
            store.data.surfaces = dict(SURFACE_FILES)
            self._case().segmentation = None
            self._refresh_regions()
            store.save()
            return self._anatomy_json()

        return self._submit_for_case(
            name,
            target,
            prepare=lambda: (source, partial, *args),
            on_done=on_done,
            cleanup=lambda: shutil.rmtree(partial, ignore_errors=True),
        )

    def _submit_surfaces(self) -> None:
        """Queue making the surfaces again; someone has deleted `derived/`."""
        folder = self._case().store.folder
        self._submit_for_case(
            "surfaces",
            make_surfaces,
            prepare=lambda: (folder / SEGMENTATION_FILE, folder / Path(SURFACE_FILES["lh"]).parent),
            on_done=lambda _: self._anatomy_json(),
        )

    def _measure(
        self, seed: Seed, others: Sequence[Electrode], hints: tuple[int | None, float | None]
    ) -> Electrode:
        """Place one electrode in the CT, leaving the metal of the others alone."""
        case, ct = self._case(), self._ct()
        if case.spots is None:
            case.spots = find_spots(ct, PlacementParams())
        fixed = [Path3D(np.array(other.path)) for other in others]
        return place_electrodes(ct, case.spots, [seed], fixed=fixed, hints=[hints])[0]

    def _refitted(self, old: Electrode, keep_manual: bool) -> Electrode:
        others = [e for e in self._case().store.data.electrodes if e.id != old.id]
        seed = Seed(np.array(old.target), np.array(old.entry), old.origin)
        fresh = self._measure(seed, others, (old.count_hint, old.spacing_hint_mm))
        fresh = shift_numbers(fresh, old.number_offset)
        return with_count_flag(merge_refit(old, fresh, keep_manual))

    def _with_typed_count(self, electrode: Electrode) -> Electrode:
        """Measured again if that gives the typed count; if not, no contact changes."""
        flagged = with_count_flag(electrode)
        if FLAG_COUNT not in flagged.flags:
            return flagged
        refitted = self._refitted(electrode, keep_manual=True)
        return flagged if FLAG_COUNT in refitted.flags else refitted

    def _save_electrode(self, electrode: Electrode) -> dict:
        """Put a changed electrode in the case."""
        store = self._case().store
        store.checkpoint()
        electrode = replace(electrode, touched=True)
        ids = [e.id for e in store.data.electrodes]
        store.data.electrodes[ids.index(electrode.id)] = electrode
        self._refresh_regions()
        store.save()
        return electrode.to_json()

    def _give_sides(self) -> None:
        """Order the electrodes of a case made before they had sides. Takes reading the CT."""
        store = self._case().store
        old = store.data.electrodes
        if all(electrode.side for electrode in old):
            return
        middle = head_middle(self._ct())
        store.data.electrodes = []
        for electrode in old:
            store.data.electrodes = with_electrode(store.data.electrodes, electrode, middle)
        store.save()

    def _save_restored(self) -> dict:
        self._refresh_regions()
        self._case().store.save()
        return self._plan_json()

    def _ct(self) -> Volume:
        case = self._case()
        if case.ct is None:
            scan = case.store.scan("ct")
            case.ct = load_volume(case.store.folder / scan.file, np.float32)
        return case.ct

    def _t1(self) -> Volume:
        case = self._case()
        if case.t1 is None:
            scan = case.store.scan("t1")
            t1 = load_volume(case.store.folder / scan.file, np.float32)
            bright = np.percentile(t1.data, T1_BRIGHT_PERCENTILE)
            scaled = Volume(t1.data * (T1_BRIGHT / bright), t1.affine)
            case.t1 = scaled.with_world(np.array(scan.to_ct))
        return case.t1

    def _refresh_regions(self) -> None:
        """Name the region of every contact, once there are regions and the T1 is in place."""
        case = self._case()
        data = case.store.data
        t1 = case.store.scan("t1")
        is_aligned = t1.alignment != "identity"
        if data.segmentation is not None and case.segmentation is None:
            segmentation = load_volume(case.store.folder / SEGMENTATION_FILE)
            case.segmentation = segmentation.with_world(np.array(t1.to_ct))
        for contacts in (electrode.contacts for electrode in data.electrodes):
            regions = [""] * len(contacts)
            if contacts and case.segmentation is not None and is_aligned:
                points = np.array([contact.position for contact in contacts])
                regions = label_points(points, case.segmentation)
            for contact, region in zip(contacts, regions, strict=True):
                contact.region = region

    def _case(self) -> _OpenCase:
        if self._open_case is None:
            raise JobError("no_case", "No case is open.")
        return self._open_case

    def _case_json(self) -> dict:
        store = self._case().store
        return {**store.data.to_json(), "folder": str(store.folder)}

    def _anatomy_json(self) -> dict:
        data = self._case().store.data
        return {
            "segmentation": data.segmentation,
            "surfaces": data.surfaces,
            **self._electrodes_json(),
        }

    def _plan_json(self) -> dict:
        plan = [asdict(planned) for planned in self._case().store.data.plan]
        return {"plan": plan, **self._electrodes_json()}

    def _electrodes_json(self) -> dict:
        return {"electrodes": [e.to_json() for e in self._case().store.data.electrodes]}


def _package_version(name: str) -> str:
    try:
        return importlib.import_module(name).__version__
    except ImportError:
        return "missing"


def _is_temp_writable() -> bool:
    try:
        with tempfile.TemporaryFile() as file:
            file.write(b"x")
    except OSError:
        return False
    return True


def _require_apart(target: list[float], entry: list[float]) -> None:
    if target == entry:
        raise JobError("bad_request", "The two ends of an electrode must be apart.")


def _is_same_place(proposal: Electrode, other: Electrode) -> bool:
    """Whether at least half of the proposal lies on the other electrode."""
    points = np.array([contact.position for contact in proposal.contacts] or proposal.path)
    distances = Path3D(np.array(other.path)).distance(points)
    for contact in other.contacts:
        distances = np.minimum(distances, np.linalg.norm(points - contact.position, axis=1))
    return bool(np.mean(distances <= SAME_PLACE_MM) >= 0.5)


def import_case(
    folder: Path,
    name: str,
    t1: Path,
    ct: Path,
    ros: Path | None,
    progress: Callable[[float, str], None],
) -> dict:
    """Job: write a new case with its two scans, and the electrodes of a robot plan."""
    store = CaseStore.create(folder, name)
    if ros:
        try:
            store.data.plan = read_plan(ros)
        except InvalidPlan as error:
            raise JobError("invalid_plan", str(error), field="ros") from error
    sources = (
        (0.0, t1, Scan.unaligned("t1", "T1", "t1")),
        (0.3, ct, Scan.unaligned("ct", "CT", "ct")),
    )
    for fraction, source, scan in sources:
        progress(fraction, f"Importing the {scan.name}")
        try:
            volume = import_scan(source, folder / scan.file)
            if scan.kind == "ct":
                check_ct(volume)
        except InvalidScan as error:
            raise JobError("invalid_scan", str(error), field=scan.id) from error
        store.data.scans.append(scan)
    store.save()
    return {}


def export_viewer(
    template: Path,
    out: Path,
    folder: Path,
    case: dict,
    files: list[str],
    progress: Callable[[float, str], None],
) -> dict:
    """Job: write a case as a page to look at in a browser."""
    try:
        write_viewer(template, out, folder, case, files, progress)
    except OSError as error:
        raise _export_error(error) from error
    return {}


def _export_error(error: OSError) -> JobError:
    return JobError("not_written", f"The viewer could not be written: {error.strerror or error}.")


def add_scan(source: Path, dest: Path, t1: Path, progress: Callable[[float, str], None]) -> dict:
    """Job: copy one more scan and align it to the T1."""
    progress(0.0, "Importing the scan")
    try:
        import_scan(source, dest)
    except InvalidScan as error:
        raise JobError("invalid_scan", str(error)) from error
    return {"to_t1": register_rigid(t1, dest, progress=progress).tolist()}


def align_scan(
    t1: Path,
    scan: Path,
    initial: np.ndarray | None,
    used: list[list[float]],
    progress: Callable[[float, str], None],
) -> dict:
    """Job: the matrix that lays the scan on the T1. `used` is handed back as it is."""
    return {"to_t1": register_rigid(t1, scan, initial, progress).tolist(), "used": used}


def import_segmentation(source: Path, folder: Path, progress: Callable[[float, str], None]) -> dict:
    """Job: copy a segmentation made elsewhere, and make the brain surfaces from it."""
    progress(0.0, "Importing the brain regions")
    folder.mkdir()
    file = folder / Path(SEGMENTATION_FILE).name
    try:
        segmentation = as_segmentation(import_scan(source, file))
    except InvalidScan as error:
        raise JobError("invalid_scan", str(error)) from error
    save_volume(segmentation, file)
    make_surfaces(file, folder, progress)
    return {"source": "imported"}


def run_synthseg(
    t1: Path, folder: Path, models: Path, progress: Callable[[float, str], None]
) -> dict:
    """Job: find the brain regions of the T1, and make the brain surfaces from them."""
    folder.mkdir()
    file = folder / Path(SEGMENTATION_FILE).name
    save_volume(segment(load_volume(t1), models, usable_threads(), progress), file)
    try:
        make_surfaces(file, folder, progress)
    except NoSurface as error:
        raise JobError("invalid_scan", NO_BRAIN) from error
    return {"source": "synthseg"}


def make_surfaces(segmentation: Path, folder: Path, progress: Callable[[float, str], None]) -> dict:
    """Job: the surface of each hemisphere of a segmentation."""
    progress(0.95, "Making the brain surfaces")
    folder.mkdir(exist_ok=True)
    hemisphere_surfaces(load_volume(segmentation), folder)
    return {}


def find_electrodes(ct_file: Path, progress: Callable[[float, str], None]) -> dict:
    """Job: every electrode and metal spot in the CT."""
    progress(0.0, "Reading the CT")
    ct = load_volume(ct_file, np.float32)
    electrodes, spots = propose_electrodes(ct, progress=progress)
    return {
        "electrodes": [electrode.to_json() for electrode in electrodes],
        "spots": [{"position": s.position.tolist(), "peak_hu": float(s.peak_hu)} for s in spots],
        "head_middle": head_middle(ct),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Serve requests from stdin until it closes."""
    out = claim_protocol_stream()
    parser = argparse.ArgumentParser(prog="seegfellow-engine", description=__doc__)
    parser.add_argument(
        "--models",
        type=Path,
        action="append",
        default=[],
        help="folder that holds the brain region models; when given again, a second place to look",
    )
    parser.add_argument("--viewer", type=Path, help="page that an exported case is put in")
    args = parser.parse_args(argv)
    Server(args.models, out, args.viewer).serve(claim_request_stream())
    return 0
