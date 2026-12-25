# SPDX-License-Identifier: Apache-2.0
"""The check server's staggered pair of requests (``test/e2e/deepseek_v4_stagger.py``): no
server of the model, no GPU. ``shape`` is tried on timelines made here, ``staggered``
against a small server on this host that streams tokens the way SGLang's ``/generate``
does."""

import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def st():
    path = Path(__file__).resolve().parents[1] / "e2e/deepseek_v4_stagger.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_stagger", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _timeline(first, second, sent):
    """Tokens so far at whole seconds: the first request's, the second's."""
    return {"first": list(first), "second": list(second), "second_sent": sent}


# the first request decodes 20 tokens alone, the second arrives at second 4.5, the first
# ends at 9 (40 tokens), the second goes on to 60 tokens at second 16
FIRST = [(t, 4 * t) for t in range(1, 10)] + [(9.5, 40)]
SECOND = [(t, 5 * (t - 5)) for t in range(6, 17)] + [(16.5, 60)]


def test_a_staggered_pair_has_the_shape(st):
    t = _timeline(FIRST, SECOND, 4.5)
    assert st.facts(t) == {
        "first_before_second": 16,
        "first": 40,
        "second_when_first_ended": 20,
        "second": 60,
        "second_sent_before_first_ended": True,
        # the second request's chunks after the first one's last: a chunk a step
        "second_steps_after_first_ended": 8,
    }
    assert [t for t, _ in SECOND if t > FIRST[-1][0]] == [
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        16.5,
    ]
    assert st.shape(t, 16, 40) == []
    # each side of the shape is asked for by itself
    assert st.shape(t, 17, 40) == [
        "the first request had 16 tokens when the second was sent (need 17)"
    ]
    assert st.shape(t, 16, 41) == [
        "the second request decoded 40 tokens after the first ended (need 41)"
    ]


def test_a_pair_that_is_not_staggered_is_refused_for_its_reason(st):
    # the second request sent after the first ended: two requests one after the other
    late = _timeline(FIRST, [(t + 10, n) for t, n in SECOND], 10.0)
    assert st.shape(late, 16, 40) == [
        "the second request was sent after the first ended"
    ]
    # sent in time, but its first token comes after the first request's last
    slow = _timeline(FIRST, [(t + 5, n) for t, n in SECOND], 4.5)
    assert st.shape(slow, 16, 40) == [
        "the second request had 0 tokens when the first ended (need 2): no decode step "
        "of two requests"
    ]
    # its prefill's token alone before the first request's last: no decode step yet
    prefilled = _timeline(FIRST, [(9, 1)] + [(t + 5, n + 1) for t, n in SECOND], 4.5)
    assert st.shape(prefilled, 16, 40) == [
        "the second request had 1 tokens when the first ended (need 2): no decode step "
        "of two requests"
    ]
    # and one decode step of the two is the shape
    stepped = _timeline(
        FIRST, [(8, 1), (9, 2)] + [(t + 5, n + 2) for t, n in SECOND], 4.5
    )
    assert st.shape(stepped, 16, 40) == []
    # the second request ends before the first: it never decodes alone
    short = _timeline(FIRST, [(6, 5), (7, 10), (8, 15)], 4.5)
    assert st.shape(short, 16, 1) == [
        "the second request decoded 0 tokens after the first ended (need 1)"
    ]
    # a first request that gave nothing
    assert st.shape(_timeline([], SECOND, 4.5), 1, 1)[:2] == [
        "the first request had 0 tokens when the second was sent (need 1)",
        "the second request was sent after the first ended",
    ]


def _lines(steps, ranks=8, layers=4, skip=()):
    """A check server's parsed lines of ``steps`` steps: one a layer a rank a step."""
    return [
        {"rank": rank, "layer": layer}
        for _ in range(steps)
        for rank in range(ranks)
        for layer in range(layers)
        if (rank, layer) not in skip
    ]


def test_the_steps_after_the_first_request_ended_have_their_check_lines(st):
    # 21 chunks after the first request ended: 21 decode steps, of which the first may
    # be the last step of two requests and the next one's lines may be written before
    # the log is marked -- 19 lines a layer a rank at the least
    assert st.SLACK == 2
    assert st.checked_alone(_lines(19), 21, range(4), 8) == []
    assert st.checked_alone(_lines(60), 21, range(4), 8) == []
    # the launches declined the second request's steps together: no check line
    assert st.checked_alone([], 21, range(4), 8) == [
        "after the first request ended 32 (rank, layer) wrote fewer than 19 check lines "
        "(the fewest: 0, rank 0, layer 0): the launches did not take the second "
        "request's steps of one request, or the steps were not checked"
    ]
    # ... or one of them
    assert st.checked_alone(_lines(18), 21, range(4), 8) != []
    # one layer on one rank without its lines
    assert st.checked_alone(_lines(19, skip={(5, 2)}), 21, range(4), 8) == [
        "after the first request ended 1 (rank, layer) wrote fewer than 19 check lines "
        "(the fewest: 0, rank 5, layer 2): the launches did not take the second "
        "request's steps of one request, or the steps were not checked"
    ]
    # a layer that has to write and is not in the log at all
    assert st.checked_alone(_lines(19), 21, range(5), 8) != []
    # a short tail: one line is asked for at the least
    assert st.checked_alone(_lines(1), 2, range(4), 8) == []
    assert st.checked_alone([], 0, range(4), 8) != []


def test_a_chunk_that_does_not_count_its_tokens_is_one_more(st):
    assert st._tokens({"meta_info": {"completion_tokens": 7}}, 3) == 7
    assert st._tokens({"meta_info": {}}, 3) == 4
    assert st._tokens({"text": "x"}, 0) == 1
    assert st._tokens({"meta_info": {"completion_tokens": True}}, 3) == 4


class _Stream(BaseHTTPRequestHandler):
    """``/generate`` of a server that streams ``max_new_tokens`` tokens, 3 a chunk."""

    seen = []  # (the request's input ids, when it arrived)
    FAILS = [7, 7]  # the input ids of a request this server fails after 6 tokens

    def do_POST(self):  # noqa: N802 (http.server's name)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((body["input_ids"], time.monotonic()))
        assert body["stream"] is True and self.path == "/generate"
        assert body["sampling_params"]["temperature"] == 0.0
        assert body["sampling_params"]["ignore_eos"] is True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        total = body["sampling_params"]["max_new_tokens"]
        for n in range(3, total + 1, 3):
            chunk = {"text": "", "meta_info": {"completion_tokens": n}}
            if body["input_ids"] == self.FAILS and n > 6:
                # (as SGLang writes a request it failed: an error event, then the end)
                chunk = {"error": {"message": "made up", "code": 400}}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            if "error" in chunk:
                break
            time.sleep(0.02)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):  # (quiet)
        pass


@pytest.fixture
def server():
    _Stream.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Stream)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_the_second_request_is_sent_once_the_first_has_its_tokens(st, server):
    pytest.importorskip("requests")
    ended = []
    timeline = st.staggered(
        server,
        ([1, 2], 30),
        ([3, 4], 60),
        alone=9,
        timeout=30,
        first_ended=lambda: ended.append(time.monotonic()),
    )
    # the first request's end is marked once: after its last token, before the second's
    assert len(ended) == 1
    assert timeline["first"][-1][0] <= ended[0] <= timeline["second"][-1][0]
    # both requests were sent as the server's own would be, the first one first
    assert [ids for ids, _ in _Stream.seen] == [[1, 2], [3, 4]]
    f = st.facts(timeline)
    assert f["first"] == 30 and f["second"] == 60
    assert 9 <= f["first_before_second"] < 30 and f["second_sent_before_first_ended"]
    assert st.TOGETHER <= f["second_when_first_ended"] < 60
    # the second request's chunks after the first one's last are its steps since
    assert f["second_steps_after_first_ended"] == sum(
        1 for t, _ in timeline["second"] if t > timeline["first"][-1][0]
    )
    assert 1 <= f["second_steps_after_first_ended"] < len(timeline["second"])
    assert st.shape(timeline, 9, 9) == []
    assert [n for _, n in timeline["first"]] == list(range(3, 31, 3))


def test_a_request_that_fails_is_raised(st, server):
    pytest.importorskip("requests")
    with pytest.raises(RuntimeError, match="the first request: "):
        st.staggered("http://127.0.0.1:9", ([1], 3), ([2], 3), alone=1, timeout=5)
    # and one the server failed while it streamed: its error event is no token
    with pytest.raises(
        RuntimeError, match="the second request: RuntimeError: the server's error event"
    ):
        st.staggered(server, ([1, 2], 30), (_Stream.FAILS, 60), alone=9, timeout=30)
