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

import nibabel as nib
import numpy as np
import pytest

from seegfellow.jobs import JobRunner
from seegfellow.path import Path3D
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


def test_job_ends_and_cleans_up_when_the_app_is_gone():
    def broken_stream(event: dict) -> None:
        raise BrokenPipeError

    runner = JobRunner(broken_stream, threading.RLock())
    is_cleaned = threading.Event()

    runner.submit("nap", nap, lambda: (0.0,), dict, cleanup=is_cleaned.set)

    assert is_cleaned.wait(WAIT_SECONDS)
    runner.shutdown()


def test_propose_keeps_touched_electrodes(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    first = propose(server, wire)
    named = call(server, "electrode.update", id=first[1]["id"], name="LA")

    second = propose(server, wire)

    assert len(second) == len(first) == 4
    assert [e for e in second if e["id"] == named["id"]] == [named]
    others = np.vstack([positions(e) for e in second if e["id"] != named["id"]])
    assert np.linalg.norm(others[:, None] - positions(named), axis=2).min() > 1.5


EDITS = [
    ("electrode.update", {"name": "LA"}),
    ("electrode.update", {"count_hint": 9}),
    ("electrode.update", {"spacing_hint_mm": 5.0}),
    ("electrode.slide", {"delta_mm": 1.0}),
    ("electrode.shift_numbers", {"delta": 1}),
    ("contact.move", {"number": 2, "position": [0.0, 1.0, 2.0]}),
    ("contact.add", {"position": [0.0, 1.0, 2.0]}),
    ("contact.delete", {"number": 2}),
    ("electrode.refit", {"keep_manual": False}),
    ("electrode.delete", {}),
]


def test_undo_restores_electrodes_exactly(case_folder, server, wire):
    def saved() -> list[dict]:
        return json.loads((case_folder / "case.json").read_text(encoding="utf-8"))["electrodes"]

    call(server, "case.open", folder=str(case_folder))
    electrode = propose(server, wire)[0]["id"]
    edits = [(method, {"id": electrode, **params}) for method, params in EDITS]
    edits.append(("electrode.add", {"target": [0.0, 0.0, -5.0], "entry": [0.0, 0.0, 15.0]}))

    for method, params in edits:
        before = saved()
        call(server, method, **params)
        after = saved()

        assert after != before, method
        assert call(server, "undo")["electrodes"] == saved() == before, method
        assert call(server, "redo")["electrodes"] == saved() == after, method
        call(server, "undo")


def test_refit_request_keeps_shifted_numbers(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    electrode = propose(server, wire)[0]["id"]
    shifted = call(server, "electrode.shift_numbers", id=electrode, delta=1)

    refitted = call(server, "electrode.refit", id=electrode, keep_manual=True)

    numbers = [contact["number"] for contact in refitted["contacts"]]
    assert numbers == [contact["number"] for contact in shifted["contacts"]]
    assert numbers[0] == 2


def test_added_electrode_takes_no_metal_from_an_existing_one(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    beside = positions(propose(server, wire)[0]) + (0.0, 0.0, 2.0)

    added = call(server, "electrode.add", target=beside[0].tolist(), entry=beside[-1].tolist())

    assert added["contacts"] == []


def test_block_frames_map_back_to_positions(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    found = propose(server, wire)[0]
    aside = np.add(found["contacts"][2]["position"], (0.0, 1.5, 3.0)).tolist()
    electrode = call(server, "contact.move", id=found["id"], number=3, position=aside)

    call(server, "electrode.block", id=found["id"])
    block = call(server, "electrode.block", id=found["id"])

    contacts, path = positions(electrode), Path3D(np.array(electrode["path"]))
    s, _ = path.project(contacts)
    u, v = (np.sum((contacts - path.point(s)) * axis, axis=1) for axis in path.frame(s))
    frame_s = [frame["s_mm"] for frame in block["frames"]]
    assert frame_s[0] == block["s0_mm"]
    assert frame_s[-1] >= block["s0_mm"] + (block["shape"][0] - 1) * block["mm_per_px"]
    p_s, u_s, v_s = (
        np.column_stack([np.interp(s, frame_s, axis) for axis in zip(*values, strict=True)])
        for values in ([frame[key] for frame in block["frames"]] for key in ("p", "u", "v"))
    )
    np.testing.assert_allclose(p_s + u[:, None] * u_s + v[:, None] * v_s, contacts, atol=0.05)

    assert [file.name for file in (case_folder / "derived/blocks").iterdir()] == [
        block["ct"].rpartition("/")[2]
    ]
    values = np.fromfile(case_folder / block["ct"], "<i2").reshape(block["shape"])
    in_mm = np.column_stack(
        [s - block["s0_mm"], u + block["half_width_mm"], v + block["half_width_mm"]]
    )
    at_contacts = values[tuple(np.rint(in_mm / block["mm_per_px"]).astype(int).T)]
    assert (at_contacts > 2000).tolist() == [True, True, False, True, True, True]


def test_head_surface_surrounds_every_contact(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    contacts = np.vstack([positions(electrode) for electrode in propose(server, wire)])

    head = nib.load(case_folder / call(server, "head.surface")["head"])

    vertices = head.agg_data("pointset")
    assert np.all(contacts > vertices.min(axis=0))
    assert np.all(contacts < vertices.max(axis=0))
