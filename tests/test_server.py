"""The engine answers requests, runs jobs and keeps the case on disk."""

import io
import json
import os
import queue
import shutil
import sys
import threading
import time
from itertools import groupby

import numpy as np
import pytest

from seegfellow.jobs import JobRunner
from seegfellow.phantom import make_phantom_case
from seegfellow.server import Server, claim_protocol_stream

JOB_SECONDS = 0.2
LONG_JOB_SECONDS = 60.0
WAIT_SECONDS = 30.0


class Wire(queue.Queue):
    """Stands in for the protocol stream and keeps each message."""

    def write(self, line: str) -> None:
        self.put(json.loads(line))

    def flush(self) -> None:
        pass


@pytest.fixture
def wire() -> Wire:
    return Wire()


@pytest.fixture
def server(wire):
    server = Server(None, wire)
    yield server
    server.jobs.shutdown()


@pytest.fixture(scope="session")
def demo_case(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cases") / "demo"
    make_phantom_case(folder)
    return folder


@pytest.fixture
def case_folder(demo_case, tmp_path):
    """A copy of the demo case that the test may change."""
    return shutil.copytree(demo_case, tmp_path / "demo")


def nap(seconds: float, progress) -> dict:
    """A job that sleeps in short steps."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        progress(0.5, "Sleeping")
        time.sleep(0.02)
    return {"slept": seconds}


def events_until(events: queue.Queue, job: str, state: str) -> list[dict]:
    """Every event up to the one that puts `job` in `state`."""
    seen = []
    while not seen or (seen[-1]["job"], seen[-1]["state"]) != (job, state):
        seen.append(events.get(timeout=WAIT_SECONDS))
        assert state == "failed" or seen[-1]["state"] != "failed", seen[-1]
    return seen


def call(server: Server, method: str, **params):
    """The result of one request, which must succeed, as the app would read it."""
    reply = json.loads(json.dumps(server.handle({"id": 1, "method": method, "params": params})))
    assert "error" not in reply, reply
    return reply["result"]


def propose(server: Server, wire: Wire) -> list[dict]:
    job = call(server, "electrodes.propose")["job"]
    return events_until(wire, job, "done")[-1]["result"]["electrodes"]


def positions(electrode: dict) -> np.ndarray:
    return np.array([contact["position"] for contact in electrode["contacts"]])


def test_reply_carries_the_request_id_and_errors_do_not_stop_the_loop():
    out = io.StringIO()

    Server(None, out).serve(
        ["not json\n", '{"id": 1, "method": "no.such"}\n', '{"id": 2, "method": "ping"}\n']
    )

    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [None, 1, 2]
    assert [reply["error"]["code"] for reply in replies[:2]] == ["bad_request"] * 2
    assert replies[2]["result"]["protocol"] == 1


def test_writes_to_descriptor_1_do_not_reach_the_protocol_stream(capfd, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)  # put back after the test
    descriptor_1 = os.dup(1)
    try:
        with claim_protocol_stream() as stream:
            os.write(1, b"from a library\n")
            print("from python")
            stream.write("protocol line\n")
    finally:
        os.dup2(descriptor_1, 1)
        os.close(descriptor_1)

    captured = capfd.readouterr()
    assert captured.out == "protocol line\n"
    assert "from a library" in captured.err
    assert "from python" in captured.err


def test_case_reopens_identical(demo_case, tmp_path, server, wire):
    scans = {scan: str(demo_case / "scans" / f"{scan}.nii.gz") for scan in ("t1", "ct")}

    job = call(server, "case.create", folder=str(tmp_path / "made"), name="Made", **scans)["job"]
    created = events_until(wire, job, "done")[-1]["result"]
    call(server, "case.close")

    assert [scan["id"] for scan in created["scans"]] == ["t1", "ct"]
    assert call(server, "case.open", folder=str(tmp_path / "made")) == created
    assert [path.name for path in tmp_path.iterdir()] == ["made"]


def test_cancelled_job_leaves_the_case_unchanged(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    case_file = case_folder / "case.json"
    before = case_file.read_bytes()
    calls = []

    job = server.jobs.submit(
        "nap",
        nap,
        prepare=lambda: (LONG_JOB_SECONDS,),
        on_done=lambda result: calls.append("on_done") or result,
        cleanup=lambda: calls.append("cleanup"),
    )
    events_until(wire, job, "running")
    call(server, "job.cancel", job=job)
    events_until(wire, job, "cancelled")
    call(server, "case.close")  # waits for the job to be gone

    assert calls == ["cleanup"]
    assert case_file.read_bytes() == before


def test_jobs_run_one_at_a_time_in_order():
    events = queue.Queue()
    runner = JobRunner(events.put, threading.RLock())

    jobs = [runner.submit("nap", nap, lambda: (JOB_SECONDS,), dict) for _ in range(3)]
    seen = events_until(events, jobs[-1], "done")
    runner.shutdown()

    assert [event["job"] for event in seen if event["state"] == "done"] == jobs
    active = [event["job"] for event in seen if event["state"] != "queued"]
    assert [job for job, _ in groupby(active)] == jobs


def test_job_arguments_are_built_when_it_starts():
    events = queue.Queue()
    runner = JobRunner(events.put, threading.RLock())
    stored = {"seconds": 0.0}

    runner.submit(
        "first", nap, lambda: (JOB_SECONDS,), lambda result: stored.update(seconds=0.1) or {}
    )
    second = runner.submit("second", nap, lambda: (stored["seconds"],), dict)
    result = events_until(events, second, "done")[-1]["result"]
    runner.shutdown()

    assert result == {"slept": 0.1}


def test_propose_keeps_touched_electrodes(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    first = propose(server, wire)
    store = server._case().store
    store.electrode(first[1]["id"]).name = "LA"
    store.electrode(first[1]["id"]).touched = True
    named = {**first[1], "name": "LA", "touched": True}

    second = propose(server, wire)

    assert len(second) == len(first) == 4
    assert [e for e in second if e["id"] == named["id"]] == [named]
    others = np.vstack([positions(e) for e in second if e["id"] != named["id"]])
    assert np.linalg.norm(others[:, None] - positions(named), axis=2).min() > 1.5
