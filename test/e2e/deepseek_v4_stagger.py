# SPDX-License-Identifier: Apache-2.0
"""Two requests whose arrivals are staggered, for the check server's test.

The span launches serve steps of one request. A step of two runs SGLang's own layers,
which write that step's cache rows and compress state. So a request that arrives while
another one decodes spends its first steps on SGLang's two-request path, and once the
other request ends its next step is the launches' -- on another request slot than the
first request's, with cache rows and half-filled compress blocks the launches did not
write. The check server compares that step, like every other, with the layer's own
forward.

``staggered`` sends the two requests that way and returns when each token arrived;
``shape`` says what of that timeline is not the shape meant, and ``checked_alone``
what of the server's check lines after the first request ended is not the second
request's steps taken by the launches: a step the launches decline together writes no
check line, and the timeline alone would not show it. A decode step of a request is
one streamed chunk (SGLang streams a chunk a step), so the chunks the second request
got after the first ended count its steps of one request.
"""

from __future__ import annotations

import json
import threading
import time


def _tokens(chunk: dict, seen: int) -> int:
    """The request's tokens so far, by a streamed chunk (SGLang's ``meta_info``; a chunk
    that does not say counts as one more)."""
    n = (chunk.get("meta_info") or {}).get("completion_tokens")
    return n if isinstance(n, int) and not isinstance(n, bool) else seen + 1


def staggered(
    url: str,
    first,
    second,
    *,
    alone: int,
    post=None,
    timeout=3600,
    first_ended=None,
) -> dict:
    """``first`` and ``second``: (input ids, new tokens). The first request is sent, the
    second once the first has ``alone`` tokens, both streamed and greedy. Returns
    ``{"first": [(time, tokens so far), ...], "second": [...], "second_sent": time}``
    (one clock); raises what a request raised. ``first_ended``: called once, when the
    first request's stream has ended (where the caller marks the server's log)."""
    if post is None:
        import requests

        post = requests.post
    arrived = {"first": [], "second": []}
    reached, failed = threading.Event(), []

    def run(name, input_ids, new_tokens, mark):
        try:
            with post(
                url + "/generate",
                json={
                    "input_ids": input_ids,
                    "sampling_params": {
                        "temperature": 0.0,
                        "max_new_tokens": new_tokens,
                        "ignore_eos": True,
                    },
                    "stream": True,
                },
                stream=True,
                timeout=timeout,
            ) as r:
                r.raise_for_status()
                seen = 0
                # (a line as it arrives: the default would hold short chunks back, and
                # the times with them)
                for raw in r.iter_lines(chunk_size=1):
                    line = raw.decode() if isinstance(raw, bytes) else raw
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    chunk = json.loads(body)
                    if "error" in chunk:  # (SGLang's event for a request it failed)
                        raise RuntimeError(
                            f"the server's error event: {chunk['error']}"
                        )
                    seen = _tokens(chunk, seen)
                    arrived[name].append((time.monotonic(), seen))
                    if mark is not None and seen >= mark:
                        reached.set()
            if name == "first" and first_ended is not None:
                first_ended()
        except Exception as e:  # noqa: BLE001 (said by the caller's thread)
            failed.append(f"the {name} request: {type(e).__name__}: {e}")
        finally:
            if mark is not None:
                reached.set()  # a first request that ended short: do not wait on it

    a = threading.Thread(target=run, args=("first", *first, alone), daemon=True)
    a.start()
    reached.wait(timeout)
    sent = time.monotonic()
    b = threading.Thread(target=run, args=("second", *second, None), daemon=True)
    b.start()
    a.join(timeout)
    b.join(timeout)
    if failed or a.is_alive() or b.is_alive():
        raise RuntimeError("; ".join(failed) or "a request did not end")
    return {"first": arrived["first"], "second": arrived["second"], "second_sent": sent}


def facts(timeline: dict) -> dict:
    """The timeline in tokens: the first request's when the second was sent and in all,
    the second's when the first ended and in all; and the chunks -- decode steps --
    the second request got after the first ended."""
    first, second, sent = timeline["first"], timeline["second"], timeline["second_sent"]
    end = first[-1][0] if first else sent
    return {
        "first_before_second": max((n for t, n in first if t <= sent), default=0),
        "first": first[-1][1] if first else 0,
        "second_when_first_ended": max((n for t, n in second if t <= end), default=0),
        "second": second[-1][1] if second else 0,
        "second_sent_before_first_ended": bool(first) and sent < end,
        "second_steps_after_first_ended": sum(1 for t, _ in second if t > end),
    }


# the second request's tokens when the first ends, at least: its prefill gives one, so a
# second one is a decode step's, taken while the first request still decoded
TOGETHER = 2


def shape(timeline: dict, alone_first: int, alone_second: int) -> list[str]:
    """What of the timeline is not the staggered shape ([]: it is): the first request
    decodes ``alone_first`` tokens by itself, the second arrives while the first still
    decodes and has ``TOGETHER`` tokens before the first ends (a decode step of two
    requests), and decodes ``alone_second`` tokens after it (steps of one request
    again)."""
    f = facts(timeline)
    bad = []
    if f["first_before_second"] < alone_first:
        bad.append(
            f"the first request had {f['first_before_second']} tokens when the second "
            f"was sent (need {alone_first})"
        )
    if not f["second_sent_before_first_ended"]:
        bad.append("the second request was sent after the first ended")
    elif f["second_when_first_ended"] < TOGETHER:
        bad.append(
            f"the second request had {f['second_when_first_ended']} tokens when the "
            f"first ended (need {TOGETHER}): no decode step of two requests"
        )
    after = f["second"] - f["second_when_first_ended"]
    if after < alone_second:
        bad.append(
            f"the second request decoded {after} tokens after the first ended "
            f"(need {alone_second})"
        )
    return bad


# of the second request's chunks after the first ended, the ones that may have no check
# line of a (rank, layer) in the log written after the first request's stream ended: the
# chunk of the last step of two requests (it can arrive after the first request's last
# one), and the first step of one request (its first layers' lines can be written
# before the log is marked)
SLACK = 2


def checked_alone(lines, steps: int, layers, ranks: int) -> list[str]:
    """What of the check lines written after the first request ended is not the second
    request's steps of one request, taken by the launches and checked ([]: they are).
    ``lines``: the server's check lines of the log written after the first request's
    stream ended (``deepseek_v4_check_log.parse``); ``steps``: the chunks the second
    request got after it (``facts``: a chunk a decode step); ``layers``, ``ranks``:
    who has to write. Every layer on every rank writes a line a checked step: at
    least ``steps - SLACK`` lines a layer a rank."""
    need = max(steps - SLACK, 1)
    per = {}
    for line in lines:
        key = (line["rank"], line["layer"])
        per[key] = per.get(key, 0) + 1
    short = sorted(
        (per.get((rank, layer), 0), rank, layer)
        for rank in range(ranks)
        for layer in layers
        if per.get((rank, layer), 0) < need
    )
    if not short:
        return []
    n, rank, layer = short[0]
    return [
        f"after the first request ended {len(short)} (rank, layer) wrote fewer than "
        f"{need} check lines (the fewest: {n}, rank {rank}, layer {layer}): the "
        f"launches did not take the second request's steps of one request, or the "
        f"steps were not checked"
    ]
