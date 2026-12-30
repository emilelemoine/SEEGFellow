"""Long jobs, each in its own process, one at a time."""

from __future__ import annotations

import multiprocessing
import threading
import traceback
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.context import SpawnProcess
from typing import Any

SPAWN = multiprocessing.get_context("spawn")
STOPPED_EARLY = "The job stopped before it was finished. The computer may be out of memory."


class JobError(Exception):
    """A failure whose message is shown to the user as written, in a reply or a job event."""

    def __init__(self, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def to_json(self) -> dict:
        error = {"code": self.code, "message": self.message}
        return error if self.field is None else {**error, "field": self.field}


@dataclass
class _Job:
    id: str
    name: str
    target: Callable[..., dict]
    prepare: Callable[[], tuple]
    on_done: Callable[[dict], dict]
    cleanup: Callable[[], None] | None
    process: SpawnProcess | None = None  # set once the job runs
    is_cancelled: bool = False


class JobRunner:
    """Runs jobs first in, first out, and reports each change of state through `emit`.

    `lock` guards the case. `prepare`, `on_done` and `cleanup` are called while it is held.
    """

    def __init__(self, emit: Callable[[dict], None], lock: threading.RLock):
        self._emit = emit
        self._changed = threading.Condition(lock)  # waiting on it lets go of the lock
        self._jobs: list[_Job] = []  # the first one runs
        self._submitted = 0
        self._is_closed = False
        threading.Thread(target=self._work, name="jobs", daemon=True).start()

    def submit(
        self,
        name: str,
        target: Callable[..., dict],
        prepare: Callable[[], tuple],
        on_done: Callable[[dict], dict],
        cleanup: Callable[[], None] | None = None,
    ) -> str:
        """Queue `target(*prepare(), progress)`, a module-level function, and return the job id.

        `prepare` is called when the job starts. `on_done` takes the target's result, changes
        the case and returns the result to report. `cleanup` runs last, however the job ends.
        """
        with self._changed:
            self._submitted += 1
            job = _Job(f"j{self._submitted}", name, target, prepare, on_done, cleanup)
            self._jobs.append(job)
            self._report(job, "queued")
            self._changed.notify_all()
            return job.id

    def cancel(self, job_id: str) -> bool:
        """Stop a running job or drop a queued one. False when the job has already ended."""
        with self._changed:
            job = next((job for job in self._jobs if job.id == job_id), None)
            if job is None:
                return False
            job.is_cancelled = True
            if job.process is None:
                self._end(job, "cancelled")
            else:
                job.process.terminate()  # the job thread sees the process end, and reports it
            return True

    def cancel_all(self) -> None:
        """Cancel every job and return when none is left."""
        with self._changed:
            for job in list(self._jobs):
                self.cancel(job.id)
            self._changed.wait_for(lambda: not self._jobs)

    def shutdown(self) -> None:
        self.cancel_all()
        with self._changed:
            self._is_closed = True
            self._changed.notify_all()

    def _work(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._jobs or self._is_closed)
                if not self._jobs:
                    return
                job = self._jobs[0]
                try:
                    messages = self._start(job)
                except Exception as error:
                    self._end(job, "failed", error=_as_job_error(error).to_json())
                    continue
            self._report(job, "running", fraction=0.0, message="")
            state, value = self._follow(job, messages)
            with self._changed:
                self._finish(job, state, value)

    def _start(self, job: _Job) -> Connection:
        receiver, sender = SPAWN.Pipe(duplex=False)
        process = SPAWN.Process(
            target=_run_target, args=(job.target, job.prepare(), sender), daemon=True
        )
        process.start()
        sender.close()  # so that reading ends when the process does
        job.process = process
        return receiver

    def _follow(self, job: _Job, messages: Connection) -> tuple[str, Any]:
        """Pass on progress until the process ends, and return its last message."""
        assert job.process is not None
        last = ("failed", JobError("internal", STOPPED_EARLY).to_json())
        with messages:
            while True:
                # On Windows the pipe stays open if the process ends before it took its end.
                wait([messages, job.process.sentinel])
                try:
                    if not messages.poll():
                        break
                    state, value = messages.recv()
                except (EOFError, OSError):
                    break
                if state != "running":
                    last = (state, value)
                    break
                if not job.is_cancelled:
                    self._report(job, "running", **value)
        job.process.join()
        return last

    def _finish(self, job: _Job, state: str, value: Any) -> None:
        if job.is_cancelled:
            self._end(job, "cancelled")
            return
        if state == "failed":
            self._end(job, "failed", error=value)
            return
        try:
            result = job.on_done(value)
        except Exception as error:
            self._end(job, "failed", error=_as_job_error(error).to_json())
            return
        self._end(job, "done", result=result)

    def _end(self, job: _Job, state: str, **details: Any) -> None:
        self._report(job, state, **details)
        try:
            if job.cleanup is not None:
                job.cleanup()
        except Exception as error:
            _log(error)
        self._jobs.remove(job)
        self._changed.notify_all()

    def _report(self, job: _Job, state: str, **details: Any) -> None:
        event = {"event": "job", "job": job.id, "name": job.name, "state": state, **details}
        try:
            self._emit(event)
        except Exception as error:  # the app is gone; the job must still end and clean up
            _log(error)


def _run_target(target: Callable[..., dict], args: tuple, messages: Connection) -> None:
    """Runs in the job's own process."""

    def progress(fraction: float, message: str) -> None:
        messages.send(("running", {"fraction": fraction, "message": message}))

    try:
        result = target(*args, progress)
    except Exception as error:
        messages.send(("failed", _as_job_error(error).to_json()))
    else:
        messages.send(("done", result))


def _log(error: Exception) -> None:
    """Print a traceback, unless the app is gone and has closed the stream it goes to."""
    with suppress(OSError):
        traceback.print_exception(error)


def _as_job_error(error: Exception) -> JobError:
    if isinstance(error, JobError):
        return error
    _log(error)
    return JobError("internal", f"Unexpected problem in the engine: {error}")
