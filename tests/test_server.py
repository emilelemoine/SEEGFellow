"""The engine answers requests, runs jobs and keeps the case on disk."""

import io
import json
import os
import sys

from seegfellow.phantom import make_phantom_case
from seegfellow.server import Server, claim_protocol_stream


def call(server: Server, method: str, **params):
    """The result of one request, which must succeed."""
    reply = server.handle({"id": 1, "method": method, "params": params})
    assert "error" not in reply, reply
    return reply["result"]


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


def test_case_reopens_identical(tmp_path):
    make_phantom_case(tmp_path / "demo")
    server = Server(None, io.StringIO())

    first = call(server, "case.open", folder=str(tmp_path / "demo"))
    call(server, "case.close")

    assert [scan["id"] for scan in first["scans"]] == ["t1", "ct"]
    assert call(server, "case.open", folder=str(tmp_path / "demo")) == first
