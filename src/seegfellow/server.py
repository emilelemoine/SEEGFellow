"""The engine's side of the link with the app: one JSON object per line."""

from __future__ import annotations

import argparse
import inspect
import io
import json
import os
import shutil
import sys
import threading
import traceback
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from seegfellow import __version__
from seegfellow.case import CaseError, CaseStore, NotFound, Scan, moved, require_free
from seegfellow.contacts import propose_electrodes
from seegfellow.jobs import JobError, JobRunner
from seegfellow.model import Electrode
from seegfellow.path import Path3D
from seegfellow.scans import InvalidScan, check_ct, import_scan
from seegfellow.spots import Spot
from seegfellow.volume import load_volume

PROTOCOL_VERSION = 1
STDOUT_FD = 1
STDERR_FD = 2
SAME_PLACE_MM = 1.5  # a proposal this near to an existing electrode repeats it


def claim_protocol_stream() -> TextIO:
    """The original stdout; everything else written to stdout goes to stderr from now on."""
    out = os.fdopen(os.dup(STDOUT_FD), "w", encoding="utf-8", newline="\n")
    os.dup2(STDERR_FD, STDOUT_FD)
    sys.stdout = sys.stderr
    return out


@dataclass
class _OpenCase:
    store: CaseStore
    spots: list[Spot] | None = None  # metal in the CT, in T1 space, once it has been looked for


class Server:
    """Answers requests about the one open case."""

    def __init__(self, models_dir: Path | None, out: TextIO):
        self._models_dir = models_dir
        self._out = out
        self._out_lock = threading.Lock()
        self._lock = threading.RLock()  # held while the case is read or changed
        self._open_case: _OpenCase | None = None
        self.jobs = JobRunner(self._write, self._lock)
        self._methods: dict[str, Callable[..., Any]] = {
            "ping": self._ping,
            "case.create": self._case_create,
            "case.open": self._case_open,
            "case.close": self._case_close,
            "job.cancel": self._job_cancel,
            "electrodes.propose": self._electrodes_propose,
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
        except Exception as error:
            traceback.print_exc()
            message = f"Unexpected problem in the engine: {error}"
            return {"id": request_id, "error": JobError("internal", message).to_json()}

    def serve(self, lines: Iterable[str]) -> None:
        """Answer every line until the input ends, then cancel the jobs that are left."""
        for line in lines:
            try:
                request = json.loads(line)
            except ValueError:
                error = JobError("bad_request", "The engine got a line that is not JSON.")
                self._write({"id": None, "error": error.to_json()})
                continue
            self._write(self.handle(request))
        self.jobs.shutdown()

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

    def _case_create(self, folder: str, name: str, t1: str, ct: str) -> dict:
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
            prepare=lambda: (partial, name, Path(t1), Path(ct)),
            on_done=on_done,
            cleanup=lambda: shutil.rmtree(partial, ignore_errors=True),
        )
        return {"job": job}

    def _case_open(self, folder: str) -> dict:
        self.jobs.cancel_all()
        self._open_case = _OpenCase(CaseStore.open(Path(folder)))
        return self._case_json()

    def _case_close(self) -> dict:
        self.jobs.cancel_all()
        self._open_case = None
        return {}

    def _job_cancel(self, job: str) -> dict:
        self.jobs.cancel(job)  # a job that has just ended is no error
        return {}

    def _electrodes_propose(self) -> dict:
        def prepare() -> tuple:
            store = self._case().store
            ct = store.scan("ct")
            return store.folder / ct.file, ct.to_t1

        self._case()
        return {"job": self.jobs.submit("propose", find_electrodes, prepare, self._take_proposals)}

    def _take_proposals(self, result: dict) -> dict:
        case = self._case()
        data = case.store.data
        proposals = [Electrode.from_json(electrode) for electrode in result["electrodes"]]
        spots = [Spot(np.array(spot["position"]), spot["peak_hu"]) for spot in result["spots"]]
        used, current = np.array(result["to_t1"]), np.array(case.store.scan("ct").to_t1)
        if not np.array_equal(used, current):
            change = current @ np.linalg.inv(used)
            proposals = [moved(electrode, change) for electrode in proposals]
            spots = [
                Spot(change[:3, :3] @ spot.position + change[:3, 3], spot.peak_hu) for spot in spots
            ]

        kept = [e for e in data.electrodes if e.origin != "auto" or e.touched]
        new = [e for e in proposals if not any(_is_same_place(e, other) for other in kept)]
        case.store.checkpoint()
        for electrode in new:
            electrode.id = f"e{data.next_electrode}"
            data.next_electrode += 1
        data.electrodes = kept + new
        data.proposed = True
        case.spots = spots
        self._refresh_regions()
        case.store.save()
        return self._electrodes_json()

    def _refresh_regions(self) -> None:
        """Name the region of every contact. There is no segmentation to read them from yet."""
        for electrode in self._case().store.data.electrodes:
            for contact in electrode.contacts:
                contact.region = ""

    def _case(self) -> _OpenCase:
        if self._open_case is None:
            raise JobError("no_case", "No case is open.")
        return self._open_case

    def _case_json(self) -> dict:
        store = self._case().store
        return {**store.data.to_json(), "folder": str(store.folder)}

    def _electrodes_json(self) -> dict:
        return {"electrodes": [e.to_json() for e in self._case().store.data.electrodes]}


def _is_same_place(proposal: Electrode, other: Electrode) -> bool:
    """Whether at least half of the proposal lies on the other electrode."""
    points = np.array([contact.position for contact in proposal.contacts] or proposal.path)
    distances = Path3D(np.array(other.path)).distance(points)
    for contact in other.contacts:
        distances = np.minimum(distances, np.linalg.norm(points - contact.position, axis=1))
    return bool(np.mean(distances <= SAME_PLACE_MM) >= 0.5)


def import_case(
    folder: Path, name: str, t1: Path, ct: Path, progress: Callable[[float, str], None]
) -> dict:
    """Job: write a new case with its two scans."""
    store = CaseStore.create(folder, name)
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


def find_electrodes(
    ct_file: Path, to_t1: list[list[float]], progress: Callable[[float, str], None]
) -> dict:
    """Job: every electrode and metal spot in the CT, in T1 space, with the matrix used."""
    progress(0.0, "Reading the CT")
    ct = load_volume(ct_file, np.float32).with_world(np.array(to_t1))
    electrodes, spots = propose_electrodes(ct, progress=progress)
    return {
        "electrodes": [electrode.to_json() for electrode in electrodes],
        "spots": [{"position": s.position.tolist(), "peak_hu": float(s.peak_hu)} for s in spots],
        "to_t1": to_t1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Serve requests from stdin until it closes."""
    out = claim_protocol_stream()
    parser = argparse.ArgumentParser(prog="seegfellow-engine", description=__doc__)
    parser.add_argument("--models", type=Path, help="folder that holds the SynthSeg models")
    args = parser.parse_args(argv)
    lines = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    Server(args.models, out).serve(lines)
    return 0
