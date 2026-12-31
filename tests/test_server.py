"""The engine answers requests, runs jobs and keeps the case on disk."""

import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from itertools import groupby

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from seegfellow.export import DATA_MARK
from seegfellow.jobs import SPAWN, JobRunner
from seegfellow.path import Path3D
from seegfellow.phantom import HEAD_ELECTRODES, head_to_t1, make_phantom_case
from seegfellow.server import Server, claim_protocol_stream, claim_request_stream
from seegfellow.synthseg import NETWORK_FILES, TABLES_FILE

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
    server = Server([], wire)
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
    shutil.copy(demo_case.with_name("demo-labels.nii.gz"), tmp_path / "labels.nii.gz")
    shutil.copy(demo_case.with_name("demo.ros"), tmp_path / "demo.ros")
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

    Server([], out).serve(
        [
            "not json\n",
            '{"id": 1, "method": "no.such"}\n',
            '{"id": 2, "method": "ping"}\n',
            '{"id": 3, "method": "diagnose"}\n',
        ]
    )

    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [None, 1, 2, 3]
    assert [reply["error"]["code"] for reply in replies[:2]] == ["bad_request"] * 2
    assert replies[2]["result"]["protocol"] == 1
    assert replies[3]["result"]["temp_writable"] is True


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


def test_requests_are_read_from_a_descriptor_that_jobs_do_not_share():
    descriptor_0 = os.dup(0)
    reader, writer = os.pipe()
    try:
        os.dup2(reader, 0)
        with claim_request_stream() as requests:
            os.write(writer, b"request\n")

            assert os.read(0, 1) == b""
            assert requests.readline() == "request\n"
    finally:
        os.dup2(descriptor_0, 0)
        for descriptor in (descriptor_0, reader, writer):
            os.close(descriptor)


def test_case_reopens_identical(demo_case, tmp_path, server, wire):
    scans = {scan: str(demo_case / "scans" / f"{scan}.nii.gz") for scan in ("t1", "ct")}

    job = call(server, "case.create", folder=str(tmp_path / "made"), name="Made", **scans)["job"]
    created = events_until(wire, job, "done")[-1]["result"]
    call(server, "case.close")

    assert [scan["id"] for scan in created["scans"]] == ["t1", "ct"]
    assert call(server, "case.open", folder=str(tmp_path / "made")) == created
    assert [path.name for path in tmp_path.iterdir()] == ["made"]


def planned_names(electrodes: list[dict]) -> list[str]:
    """What the plan of the demo case calls each electrode, by where its deepest contact is."""
    deep_ends = np.array([electrode.target for electrode in HEAD_ELECTRODES])
    nearest = [np.argmin(np.linalg.norm(deep_ends - positions(e)[0], axis=1)) for e in electrodes]
    return [("P", "J", "P'", "J'")[index] for index in nearest]


def test_a_new_case_takes_the_names_of_its_robot_plan(demo_case, tmp_path, server, wire):
    sources = {scan: str(demo_case / "scans" / f"{scan}.nii.gz") for scan in ("t1", "ct")}
    sources["ros"] = str(demo_case.with_name("demo.ros"))
    folder = tmp_path / "made"

    job = call(server, "case.create", folder=str(folder), name="Made", **sources)["job"]
    events_until(wire, job, "done")
    found = propose(server, wire)

    assert [e["name"] for e in found] == planned_names(found)
    first = found[0]
    call(server, "electrode.delete", id=first["id"])
    ends = {end: first[end] for end in ("target", "entry")}
    added = call(server, "electrode.add", **ends)
    assert [e["name"] for e in added["electrodes"]] == planned_names(added["electrodes"])
    again = call(server, "case.open", folder=str(folder))
    assert again["electrodes"] == added["electrodes"]
    assert len(again["plan"]) == 4


def test_a_file_that_is_no_plan_makes_no_case(demo_case, tmp_path, server, wire):
    sources = {scan: str(demo_case / "scans" / f"{scan}.nii.gz") for scan in ("t1", "ct")}
    folder = tmp_path / "made"

    params = {"folder": str(folder), "name": "Made", **sources, "ros": sources["ct"]}
    job = call(server, "case.create", **params)["job"]

    assert events_until(wire, job, "failed")[-1]["error"]["field"] == "ros"
    call(server, "case.close")  # waits for the job to be gone
    assert list(tmp_path.iterdir()) == []


def test_an_imported_plan_keeps_typed_names_and_is_undone_whole(case_folder, server, wire):
    opened = call(server, "case.open", folder=str(case_folder))
    typed = call(server, "electrode.update", id=propose(server, wire)[0]["id"], name="LA")
    before = call(server, "undo") and call(server, "redo")

    imported = call(server, "plan.import", path=str(case_folder.with_name("demo.ros")))

    expected = planned_names(imported["electrodes"])
    assert [e["planned_name"] for e in imported["electrodes"]] == expected
    assert [e["name"] for e in imported["electrodes"]] == ["LA", *expected[1:]]
    assert typed["planned_name"] == "" and opened["plan"] == []
    assert call(server, "undo") == before
    assert call(server, "redo") == imported


def test_a_plan_that_does_not_fit_changes_nothing(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    propose(server, wire)
    file = case_folder.with_name("demo.ros")
    lines = file.read_text().splitlines()
    kept = [line for line in lines if not line.startswith(("P^", "J^"))]
    kept[kept.index("4")] = "2"
    file.write_text("\n".join(kept))
    before = (case_folder / "case.json").read_bytes()

    reply = server.handle({"id": 1, "method": "plan.import", "params": {"path": str(file)}})

    assert "does not fit" in reply["error"]["message"]
    assert (case_folder / "case.json").read_bytes() == before


def test_an_export_leaves_out_the_ct_the_plan_and_the_folder(case_folder, tmp_path, wire):
    viewer, out = tmp_path / "viewer.html", tmp_path / "out.html"
    viewer.write_text(DATA_MARK)
    server = Server([], wire, viewer)
    call(server, "case.open", folder=str(case_folder))
    call(server, "plan.import", path=str(case_folder.with_name("demo.ros")))
    request = {"id": 1, "method": "case.export", "params": {"path": str(out)}}

    assert "Align the T1" in server.handle(request)["error"]["message"]
    to_ct = head_to_t1().tolist()
    call(server, "scan.set_matrix", scan_id="t1", to_ct=to_ct)
    events_until(wire, call(server, "case.export", path=str(out))["job"], "done")
    call(server, "case.close")  # waits for the job to be gone
    server.jobs.shutdown()

    page = out.read_text()
    case = json.loads(re.findall(r"<script[^>]*>(.*?)</script>", page)[0])
    assert [(scan["id"], scan["to_ct"]) for scan in case["scans"]] == [("t1", to_ct)]
    assert re.findall(r'data-file="([^"]*)"', page) == ["scans/t1.nii.gz", "derived/head.gii"]
    assert case.keys() == {"name", "exported", "scans", "surfaces", "head", "electrodes"}
    assert str(tmp_path) not in page
    assert not list(tmp_path.glob(".*"))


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


def test_a_job_cancelled_while_its_pipe_stays_open_still_ends(monkeypatch):
    make_pipe = SPAWN.Pipe

    def pipe_left_open(duplex: bool) -> tuple:  # as on Windows, until the job's process takes it
        receiver, sender = make_pipe(duplex)
        monkeypatch.setattr(sender, "close", lambda: None)
        return receiver, sender

    monkeypatch.setattr(SPAWN, "Pipe", pipe_left_open)
    events = queue.Queue()
    runner = JobRunner(events.put, threading.RLock())

    job = runner.submit("nap", nap, lambda: (LONG_JOB_SECONDS,), dict)
    events_until(events, job, "running")
    runner.cancel(job)

    events_until(events, job, "cancelled")
    runner.shutdown()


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


def test_the_engine_exits_when_the_app_is_gone_during_a_job(case_folder):
    pipes = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.PIPE)
    engine = subprocess.Popen([sys.executable, "-m", "seegfellow"], text=True, **pipes)
    try:
        for method, params in (
            ("case.open", {"folder": str(case_folder)}),
            ("electrodes.propose", {}),
        ):
            request = {"id": 1, "method": method, "params": params}
            engine.stdin.write(json.dumps(request) + "\n")
        engine.stdin.flush()
        while '"running"' not in engine.stdout.readline():
            pass

        for pipe in (engine.stdout, engine.stderr, engine.stdin):
            pipe.close()

        engine.wait(WAIT_SECONDS)
    finally:
        engine.kill()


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
    ("contact.set_location", {"number": 2, "location": "amygdala"}),
    ("contact.add", {"position": [0.0, 1.0, 2.0]}),
    ("contact.delete", {"number": 2}),
    ("electrode.refit", {"keep_manual": False}),
    ("electrode.realign", {"target": [0.0, 0.0, -5.0], "entry": [0.0, 0.0, 15.0]}),
    ("electrode.move", {"side": "right", "index": 0}),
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


def test_a_typed_count_measures_again_only_if_that_gives_the_count(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    electrode = propose(server, wire)[0]
    id, count = electrode["id"], len(electrode["contacts"])
    halved = electrode["spacing_mm"] / 2
    filled = call(server, "electrode.update", id=id, spacing_hint_mm=halved)
    assert len(filled["contacts"]) == 2 * count - 1

    other = call(server, "electrode.update", id=id, count_hint=count + 1)
    assert other["contacts"] == filled["contacts"]
    assert "count_mismatch" in other["flags"]

    true = call(server, "electrode.update", id=id, count_hint=count)
    np.testing.assert_allclose(positions(true), positions(electrode))
    assert "count_mismatch" not in true["flags"]


def test_added_electrode_takes_no_metal_from_an_existing_one(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    existing = next(e for e in propose(server, wire) if e["id"] == "e1")
    beside = positions(existing) + (0.0, 0.0, 2.0)

    added = call(server, "electrode.add", target=beside[0].tolist(), entry=beside[-1].tolist())

    new = next(e for e in added["electrodes"] if e["id"] == added["added"])
    assert new["contacts"] == []


def test_a_realigned_electrode_keeps_what_was_typed_and_takes_its_planned_name(
    case_folder, server, wire
):
    call(server, "case.open", folder=str(case_folder))
    right = propose(server, wire)
    call(server, "plan.import", path=str(case_folder.with_name("demo.ros")))
    first, typed = right[0], right[1]
    call(server, "electrode.update", id=typed["id"], name="LA", spacing_hint_mm=4.0)
    ends = {}
    for electrode in (first, typed):
        ends[electrode["id"]] = positions(electrode)[[0, -1]].tolist()
        away = {"target": [0.0, 0.0, -5.0], "entry": [0.0, 0.0, 15.0]}
        call(server, "electrode.realign", id=electrode["id"], **away)
        call(server, "electrode.shift_numbers", id=electrode["id"], delta=1)

    for electrode, (target, entry) in ends.items():
        realigned = call(server, "electrode.realign", id=electrode, target=target, entry=entry)

    after = {e["id"]: e for e in realigned["electrodes"]}
    names = dict(zip((e["id"] for e in right), planned_names(right), strict=True))
    assert [e["id"] for e in realigned["electrodes"]] == [e["id"] for e in right]
    assert (after[first["id"]]["name"], after[typed["id"]]["name"]) == (names[first["id"]], "LA")
    assert after[typed["id"]]["planned_name"] == names[typed["id"]]
    assert after[typed["id"]]["spacing_hint_mm"] == 4.0
    for electrode in (first, typed):
        contacts = after[electrode["id"]]["contacts"]
        assert [c["number"] for c in contacts] == [c["number"] for c in electrode["contacts"]]
        np.testing.assert_allclose(
            positions(after[electrode["id"]]), positions(electrode), atol=0.2
        )


def test_an_electrode_added_where_no_metal_is_can_be_filled_evenly(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    ends = {"target": [0.0, 0.0, -5.0], "entry": [0.0, 0.0, 15.0]}

    added = call(server, "electrode.add", **ends, name="X")
    new = next(e for e in added["electrodes"] if e["id"] == added["added"])
    filled = call(server, "electrode.space_evenly", id=new["id"], count=5)

    assert new["name"] == "X"
    assert len(new["contacts"]) < 4
    assert positions(filled)[:, 2].tolist() == [-5.0, 0.0, 5.0, 10.0, 15.0]


def sides_and_depths(electrodes: list[dict]) -> list[tuple[str, float]]:
    """The side and the A coordinate of the deep end of each electrode, in the list's order."""
    return [(e["side"], e["target"][1]) for e in electrodes]


def test_electrodes_go_left_then_right_and_front_to_back(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    found = propose(server, wire)

    in_order = sorted(sides_and_depths(found), key=lambda each: (each[0], -each[1]))
    assert sides_and_depths(found) == in_order
    assert [e["side"] for e in found] == ["left", "left", "right", "right"]
    assert all((e["entry"][0] < 0) == (e["side"] == "left") for e in found)

    file = case_folder / "case.json"
    call(server, "case.close")
    old = json.loads(file.read_text())
    old["schema"] = 2
    old["electrodes"].reverse()
    for electrode in old["electrodes"]:
        del electrode["side"]
    file.write_text(json.dumps(old))
    assert call(server, "case.open", folder=str(case_folder))["electrodes"] == found


def test_an_electrode_stays_where_it_was_dragged(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    a, b, c, d = (electrode["id"] for electrode in propose(server, wire))

    call(server, "electrode.move", id=a, side="left", index=1)
    moved = call(server, "electrode.move", id=c, side="left", index=0)["electrodes"]
    assert [e["id"] for e in moved] == [c, b, a, d]
    assert [e["side"] for e in moved] == ["left", "left", "left", "right"]

    call(server, "electrode.update", id=c, name="LA")
    call(server, "electrode.refit", id=c, keep_manual=True)
    reopened = call(server, "case.open", folder=str(case_folder))["electrodes"]
    assert [e["id"] for e in reopened] == [c, b, a, d]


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


BRAIN_NAMES = {
    2: "left cerebral white matter",
    3: "left cerebral cortex",
    41: "right cerebral white matter",
    42: "right cerebral cortex",
}
TURN = np.array(
    [[0.8, -0.6, 0.0, 5.0], [0.6, 0.8, 0.0, -3.0], [0.0, 0.0, 1.0, 12.0], [0.0, 0.0, 0.0, 1.0]]
)
SHIFT = np.array(
    [[1.0, 0.0, 0.0, -7.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 0.0, 1.0]]
)


def through(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def test_moving_the_t1_leaves_the_electrodes_and_the_ct_cannot_move(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    before = propose(server, wire)

    placed = call(server, "scan.set_matrix", scan_id="t1", to_ct=TURN.tolist())

    assert placed["electrodes"] == before
    assert placed["scan_id"] == "t1"
    params = {"scan_id": "ct", "to_ct": TURN.tolist()}
    reply = server.handle({"id": 1, "method": "scan.set_matrix", "params": params})
    assert reply["error"]["code"] == "bad_request"


def test_the_t1_is_laid_on_the_ct(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))

    job = call(server, "scan.align", scan_id="t1", from_current=False)["job"]
    t1, ct = events_until(wire, job, "done")[-1]["result"]["scans"]

    # The head is close to round, so its centre is well placed but its turn is not.
    centre_in_t1 = head_to_t1()[:3, 3]
    np.testing.assert_allclose(through(np.array(t1["to_ct"]), centre_in_t1), 0.0, atol=0.3)
    assert (t1["alignment"], t1["alignment_checked"]) == ("auto", False)
    assert ct["to_ct"] == np.eye(4).tolist()

    job = call(server, "scan.align", scan_id="t1", from_current=True)["job"]
    again = events_until(wire, job, "done")[-1]["result"]["scans"][0]
    np.testing.assert_allclose(through(np.array(again["to_ct"]), centre_in_t1), 0.0, atol=0.3)


def test_a_case_with_the_t1_fixed_is_opened_with_the_ct_fixed(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    found = propose(server, wire)
    call(server, "case.close")
    file = case_folder / "case.json"
    old = json.loads(file.read_text())
    old["schema"] = 1
    t1, ct = old["scans"]
    other = {**t1, "id": "s1", "name": "FLAIR", "kind": "other", "file": "scans/s1.nii.gz"}
    old["scans"].append(other)
    for scan, matrix in ((t1, np.eye(4)), (ct, TURN), (other, SHIFT)):
        del scan["to_ct"]
        scan["to_t1"] = matrix.tolist()
    t1.update(alignment="identity", alignment_checked=True)
    ct.update(alignment="manual", alignment_checked=True)
    other.update(alignment="auto", alignment_checked=False)
    for electrode in old["electrodes"]:
        electrode["path"] = through(TURN, np.array(electrode["path"])).tolist()
        for end in ("target", "entry"):
            electrode[end] = through(TURN, np.array(electrode[end])).tolist()
        for contact in electrode["contacts"]:
            contact["position"] = through(TURN, np.array(contact["position"])).tolist()
    file.write_text(json.dumps(old))

    opened = call(server, "case.open", folder=str(case_folder))

    for before, after in zip(found, opened["electrodes"], strict=True):
        np.testing.assert_allclose(positions(after), positions(before), atol=1e-6)
        np.testing.assert_allclose(after["path"], before["path"], atol=1e-6)
    t1, ct, other = opened["scans"]
    np.testing.assert_allclose(t1["to_ct"], np.linalg.inv(TURN), atol=1e-9)
    np.testing.assert_allclose(other["to_ct"], np.linalg.inv(TURN) @ SHIFT, atol=1e-9)
    assert ct["to_ct"] == np.eye(4).tolist()
    checked = [(scan["alignment"], scan["alignment_checked"]) for scan in opened["scans"]]
    assert checked == [("manual", True), ("identity", True), ("auto", False)]


def test_align_result_is_discarded_if_the_scan_moved(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    job = call(server, "scan.align", scan_id="t1", from_current=False)["job"]
    events_until(wire, job, "running")
    call(server, "scan.set_matrix", scan_id="t1", to_ct=TURN.tolist())

    failed = events_until(wire, job, "failed")[-1]

    assert failed["error"]["code"] == "stale"
    t1 = call(server, "case.open", folder=str(case_folder))["scans"][0]
    assert t1["to_ct"] == TURN.tolist()


def test_a_job_queued_before_a_new_case_does_not_touch_it(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    scans = {scan: str(case_folder / "scans" / f"{scan}.nii.gz") for scan in ("t1", "ct")}
    call(server, "case.create", folder=str(case_folder.parent / "new"), name="New", **scans)

    job = call(server, "scan.align", scan_id="t1", from_current=False)["job"]

    assert events_until(wire, job, "failed")[-1]["error"]["code"] == "no_case"


def test_added_scan_is_laid_on_the_t1_moves_with_it_and_can_be_removed(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    call(server, "scan.set_matrix", scan_id="t1", to_ct=TURN.tolist())
    t1 = nib.load(case_folder / "scans/t1.nii.gz")
    elsewhere = case_folder.parent / "elsewhere.nii.gz"
    nib.save(nib.Nifti1Image(np.asarray(t1.dataobj), SHIFT @ t1.affine), elsewhere)

    job = call(server, "scan.add", path=str(elsewhere), name="Again")["job"]
    added = events_until(wire, job, "done")[-1]["result"]

    assert (added["id"], added["alignment"], added["alignment_checked"]) == ("s1", "auto", False)
    np.testing.assert_allclose(added["to_ct"], TURN @ np.linalg.inv(SHIFT), atol=0.1)
    placed = call(server, "scan.set_matrix", scan_id="t1", to_ct=np.eye(4).tolist())
    to_t1 = np.linalg.inv(TURN) @ added["to_ct"]
    np.testing.assert_allclose(placed["scans"][2]["to_ct"], to_t1, atol=1e-6)
    call(server, "scan.remove", scan_id="s1")
    assert [scan["id"] for scan in call(server, "case.open", folder=str(case_folder))["scans"]] == [
        "t1",
        "ct",
    ]
    assert sorted(f.name for f in (case_folder / "scans").iterdir()) == ["ct.nii.gz", "t1.nii.gz"]


def test_wide_block_shows_the_t1_and_the_ct_at_the_contacts(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    electrode = propose(server, wire)[0]
    assert call(server, "electrode.block", id=electrode["id"])["wide"] is None
    call(server, "scan.set_matrix", scan_id="t1", to_ct=SHIFT.tolist())

    block = call(server, "electrode.block", id=electrode["id"])

    wide = block["wide"]
    values = np.fromfile(case_folder / wide["t1"], "<i2").reshape(wide["shape"])
    middle = round(wide["half_width_mm"] / wide["mm_per_px"])
    points = np.array([frame["p"] for frame in block["frames"]])
    rows = np.rint(np.arange(len(points)) / wide["mm_per_px"]).astype(int)
    t1 = nib.load(case_folder / "scans/t1.nii.gz")
    data = np.asarray(t1.dataobj, dtype=float)
    voxels = nib.affines.apply_affine(np.linalg.inv(SHIFT @ t1.affine), points)
    expected = ndimage.map_coordinates(data, voxels.T, order=1) * 4000 / np.percentile(data, 99.5)
    np.testing.assert_allclose(values[rows, middle, middle], expected, atol=1.0)

    s, _ = Path3D(np.array(electrode["path"])).project(positions(electrode))
    at_contacts = np.rint((s - wide["s0_mm"]) / wide["mm_per_px"]).astype(int)
    ct_values = np.fromfile(case_folder / wide["ct"], "<i2").reshape(wide["shape"])
    assert (ct_values[at_contacts, middle, middle] > 2000).all()


def test_imported_regions_name_contacts_once_the_t1_is_aligned(case_folder, server, wire):
    def regions(electrodes: list[dict]) -> set[str]:
        return {contact["region"] for e in electrodes for contact in e["contacts"]}

    call(server, "case.open", folder=str(case_folder))
    propose(server, wire)
    labels = nib.load(case_folder.parent / "labels.nii.gz")

    job = call(server, "segmentation.import", path=labels.get_filename())["job"]
    imported = events_until(wire, job, "done")[-1]["result"]
    assert regions(imported["electrodes"]) == {""}
    aligned = call(server, "scan.set_matrix", scan_id="t1", to_ct=SHIFT.tolist())["electrodes"]

    assert regions(aligned) <= set(BRAIN_NAMES.values()) | {"background"}
    contact = next(e for e in aligned if e["id"] == "e1")["contacts"][0]
    voxel = nib.affines.apply_affine(np.linalg.inv(SHIFT @ labels.affine), contact["position"])
    label = int(np.asarray(labels.dataobj)[tuple(np.rint(voxel).astype(int))])
    assert contact["region"] == BRAIN_NAMES[label]

    shutil.rmtree(case_folder / "derived")
    call(server, "case.open", folder=str(case_folder))
    events_until(wire, "j3", "done")
    assert all((case_folder / file).exists() for file in imported["surfaces"].values())


def test_a_scan_is_refused_as_a_segmentation(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))

    t1 = str(case_folder / "scans/t1.nii.gz")
    job = call(server, "segmentation.import", path=t1)["job"]

    assert events_until(wire, job, "failed")[-1]["error"]["code"] == "invalid_scan"
    call(server, "case.close")
    assert sorted(path.name for path in case_folder.iterdir()) == ["case.json", "scans"]


def test_regions_without_models_are_refused_and_no_job_is_queued(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))

    reply = server.handle({"id": 1, "method": "segmentation.run"})

    assert reply["error"]["code"] == "no_models"
    assert wire.empty()


@pytest.mark.parametrize("place", [".", "synthseg"])
def test_models_are_found_in_the_chosen_folder_or_its_synthseg_folder(tmp_path, server, place):
    folder = tmp_path / place
    folder.mkdir(exist_ok=True)
    for name in (*NETWORK_FILES, TABLES_FILE):
        (folder / name).touch()
    assert not call(server, "diagnose")["models_found"]

    call(server, "models.use", folder=str(tmp_path))

    assert call(server, "diagnose")["models_found"]


def test_a_folder_without_models_is_refused_and_the_one_before_stays(tmp_path, wire):
    models, other = tmp_path / "models", tmp_path / "other"
    for folder in (models, other):
        folder.mkdir()
    for name in (*NETWORK_FILES, TABLES_FILE):
        (models / name).touch()
    server = Server([tmp_path / "drive that is away", models], wire)

    reply = server.handle({"id": 1, "method": "models.use", "params": {"folder": str(other)}})

    assert reply["error"]["code"] == "no_models"
    assert call(server, "diagnose")["models_found"]


def test_head_surface_surrounds_every_contact(case_folder, server, wire):
    call(server, "case.open", folder=str(case_folder))
    contacts = np.vstack([positions(electrode) for electrode in propose(server, wire)])

    head = nib.load(case_folder / call(server, "head.surface")["head"])

    vertices = head.agg_data("pointset")
    assert np.all(contacts > vertices.min(axis=0))
    assert np.all(contacts < vertices.max(axis=0))
