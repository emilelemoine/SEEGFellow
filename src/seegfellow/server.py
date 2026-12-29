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
from pathlib import Path
from typing import Any, TextIO

from seegfellow import __version__
from seegfellow.case import CaseError, CaseStore, NotFound, Scan, require_free
from seegfellow.jobs import JobError, JobRunner
from seegfellow.scans import InvalidScan, check_ct, import_scan

PROTOCOL_VERSION = 1
STDOUT_FD = 1
STDERR_FD = 2


def claim_protocol_stream() -> TextIO:
    """The original stdout; everything else written to stdout goes to stderr from now on."""
    out = os.fdopen(os.dup(STDOUT_FD), "w", encoding="utf-8", newline="\n")
    os.dup2(STDERR_FD, STDOUT_FD)
    sys.stdout = sys.stderr
    return out


class Server:
    """Answers requests about the one open case."""

    def __init__(self, models_dir: Path | None, out: TextIO):
        self._models_dir = models_dir
        self._out = out
        self._out_lock = threading.Lock()
        self._lock = threading.RLock()  # held while the case is read or changed
        self._store: CaseStore | None = None
        self.jobs = JobRunner(self._write, self._lock)
        self._methods: dict[str, Callable[..., Any]] = {
            "ping": self._ping,
            "case.create": self._case_create,
            "case.open": self._case_open,
            "case.close": self._case_close,
            "job.cancel": self._job_cancel,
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
            self._store = CaseStore.open(case_folder)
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
        self._store = CaseStore.open(Path(folder))
        return self._case_json()

    def _case_close(self) -> dict:
        self.jobs.cancel_all()
        self._store = None
        return {}

    def _job_cancel(self, job: str) -> dict:
        self.jobs.cancel(job)  # a job that has just ended is no error
        return {}

    def _open_store(self) -> CaseStore:
        if self._store is None:
            raise JobError("no_case", "No case is open.")
        return self._store

    def _case_json(self) -> dict:
        store = self._open_store()
        return {**store.data.to_json(), "folder": str(store.folder)}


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


def main(argv: Sequence[str] | None = None) -> int:
    """Serve requests from stdin until it closes."""
    out = claim_protocol_stream()
    parser = argparse.ArgumentParser(prog="seegfellow-engine", description=__doc__)
    parser.add_argument("--models", type=Path, help="folder that holds the SynthSeg models")
    args = parser.parse_args(argv)
    lines = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    Server(args.models, out).serve(lines)
    return 0
