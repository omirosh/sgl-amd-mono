# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/report.py: which of a nightly's failures the last one did not have."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
from report import new_failures  # noqa: E402

A, B = "test.e2e.test_x.TestX::test_a", "test.e2e.test_x.TestX::test_b"


def check(name, state, detail="", failed=None, ran=(A, B), rc=1):
    """One night's result with one check."""
    tests = {name: {"failed_msgs": failed, "ran": ran, "rc": rc}} if failed else {}
    return {"checks": {name: {"state": state, "detail": detail}}, "tests": tests}


def nights(*results):
    """Each night's rows, as (new, earlier), and the last report's text."""
    kept, seen = {}, []
    for n, r in enumerate(results):
        jobs = [("glm53", {"mode": "nightly", **r}, "")]
        lines, kept = new_failures(jobs, kept, f"12-0{n}", f"run/{n}", "nightly")
        text = "\n".join(lines)
        rows = [[*x.split(" | ")[1:]] for x in lines if x.startswith("| `")]
        new = [r for r in rows if len(r) == 2]
        seen.append((new, [r for r in rows if len(r) == 3]))
    return [(len(new), len(old)) for new, old in seen], text


def test_a_failure_is_new_once():
    seen, text = nights(
        check("server-tests", "fail", failed={A: "KL 0.071 over 0.06"}),
        check("server-tests", "fail", failed={A: "KL 1.2e-1 over 0.06"}),
        check("server-tests", "fail", failed={A: "KL 0.1 over 0.06", B: "no line"}),
        check("server-tests", "fail", failed={A: "KL 0.1 over 0.06", B: "no line"}),
    )
    assert seen == [(1, 0), (0, 1), (1, 1), (0, 2)]
    # each with the night it began
    assert "test_a`: `KL 0.1 over 0.06` | [12-00](run/0)" in text
    assert "test_b`: `no line` | [12-02](run/2)" in text


def test_another_error_or_a_failure_that_returns_is_new():
    seen, _ = nights(
        check("server-startup", "fail", "ImportError: a_name"),
        check("server-startup", "fail", "ImportError: b_name"),
        check("server-startup", "pass"),
        check("server-startup", "fail", "ImportError: b_name"),
    )
    assert seen == [(1, 0), (1, 0), (0, 0), (1, 0)]


def test_one_more_name_at_the_end_of_a_long_error_is_new():
    names = " ".join(f"srt/layers/attention/backend.py: a_long_name_{c}" for c in A)
    seen, _ = nights(
        check("unit-tests", "fail", failed={A: names[:900]}),
        check("unit-tests", "fail", failed={A: names[:900] + " srt/x.py: one_more"}),
    )
    assert seen == [(1, 0), (1, 0)]


def test_each_error_has_a_row_of_its_own():
    fails = {A: "x_x 1", B: "x_x 2", "test.unit.test_y::test_c": "y_y"}
    seen, text = nights(check("unit-tests", "fail", failed=fails))
    assert seen == [(2, 0)] and "2 cases" in text and "test_c`: `y_y`" in text


def test_what_did_not_run_keeps_what_it_had():
    fails = check("server-tests", "fail", failed={A: "x_x", B: "y_y"})
    seen, _ = nights(
        fails,
        {"error": "the job ended before its checks finished"},
        check("server-tests", "not_run"),
        check("server-tests", "warn", "not run: no checkpoint"),
        check("server-tests", "fail", failed={A: "x_x"}, ran=[A]),
        fails,
    )
    assert seen == [(2, 0), (1, 0), (0, 0), (0, 0), (0, 1), (0, 2)]


def test_pytest_that_did_not_finish_is_a_failure_of_its_own():
    seen, text = nights(
        check("server-tests", "fail", failed={A: "x_x"}),
        check("server-tests", "fail", failed={A: "x_x"}, ran=[A], rc=3),
    )
    assert seen[1] == (1, 1) and "pytest exited 3" in text


def test_the_nightly_and_the_weekly_word_a_gsm8k_loss_alike():
    loss = "9 lost / 2 gained, p=0.03 < 0.05: significant loss"
    ref = "(off: the monokernel-off reference of 2026-12-12)"
    seen, _ = nights(
        check("server-accuracy", "fail", f"gsm8k: off 0.97 → on 0.95 {ref}; {loss}"),
        check(
            "server-accuracy", "fail", f"gsm8k: off 0.97 → on 0.95; {loss} · gpqa: x"
        ),
    )
    assert seen == [(1, 0), (0, 1)]
