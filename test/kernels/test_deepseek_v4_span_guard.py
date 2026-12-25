"""A fault on one rank stops every rank's DeepSeek-V4-Pro span launch (RFC #43949 section 8),
not only its own GPU's.

An injected fault (``SGLANG_AMD_MONO_FAULT_INJECT``) stalls rank 1's launch at a wait; at the
deadline rank 1 stops and flags its peers, so each rank must stop within one more deadline
without finishing the run, and no token of the step can be sent. The launches, at TP8: the
cross-layer launch (a layer's back half and the next layer's front half in one launch) at its
first wait on another workgroup and at the hand-off between the two layers, and the ``post``
span alone. The harness spawns and waits for each rank itself: a torchrun-style launcher tears
the group down when a rank dies, which would hide whether each rank stopped on its own.

The injected site waits with ``common.sync._spin``'s deadline path (the wait a fault-injection
build puts at the site, in place of the one a served build has there): what this test holds is
that a rank whose wait runs out of time stops and flags every peer, and that every peer then
stops. It does not exercise the deadline of the served build's own wait at that site."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

TP = 8
CHECKS = Path(__file__).with_name("deepseek_v4")
LAUNCHES = 12  # a clean run's launches; more than the latest injected `after`
DEADLINE_S = 6.0  # the worker's short wait deadline (check_span_guard.SHORT_DEADLINE_S)
# host slack over one deadline for a peer to see the flag and tear down
STOP_MARGIN_S = 15.0
WRONG_SITE = 4  # check_span_guard.py's exit code: the injected site is another wait
# the injected sites (a kernel's guard sites are numbered in trace order; the worker checks
# that the site is the wait named here): the launch's first wait on another workgroup (wo_b
# waits for wo_a's rows), and the cross-layer hand-off (the next layer's front A waits for
# the boundary output the down tasks write)
FIRST = (1, "wob:wait o")
HANDOFF = (23, "n_fronta:wait A.x")


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _no_launch() -> str:
    """Why this tree has no cross-layer launch ('' when it has): a glue whose span key cannot
    ask for it (a tree before the form)."""
    from sgl_amd_mono.deepseek_v4 import layer_launch as ll

    if "next_pre" not in ll.SpanKey.__dataclass_fields__:
        return (
            "no cross-layer launch in this tree (the glue's span key has no next_pre)"
        )
    return ""


@unittest.skipIf(_gfx950_gpus() < TP, f"needs {TP} gfx950 GPUs")
class TestMonoDeepseekV4SpanGuard(CustomTestCase):
    def _spawn(self, launch, variant, site, after, hard_timeout):
        """Spawn one worker a rank and wait for each on its own; return per-rank dicts of the
        stop time in seconds from the spawn (absent for a rank killed at the hang limit), the
        return code and the completed launches. ``site``: (guard site, the wait it must be),
        or None for a clean run."""
        if launch == "cross":
            why = _no_launch()
            if why:
                self.skipTest(why)
        progress = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, progress, ignore_errors=True)
        procs = {}
        for r in range(TP):
            env = {**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
            env.pop("SGLANG_AMD_MONO_FAULT_INJECT", None)
            expect = []
            if site is not None:
                # rank:site:after -- rank 1 stalls
                env["SGLANG_AMD_MONO_FAULT_INJECT"] = f"1:{site[0]}:{after}"
                expect = ["--expect", site[1]]
            procs[r] = subprocess.Popen(
                [sys.executable, str(CHECKS / "check_span_guard.py"),
                 "--launch", launch, "--variant", variant,
                 "--rank", str(r), "--world-size", str(TP),
                 "--init-file", str(progress / "init"), "--launches", str(LAUNCHES),
                 "--progress-dir", str(progress), *expect],
                env=env,
            )  # fmt: skip
        t0 = time.monotonic()
        stop = {}
        while len(stop) < TP and time.monotonic() - t0 < hard_timeout:
            for r, p in procs.items():
                if r not in stop and p.poll() is not None:
                    stop[r] = time.monotonic() - t0
            time.sleep(0.1)
        # the hang limit only: a rank that never stopped is killed
        for r, p in procs.items():
            if r not in stop:
                p.kill()
                p.wait()
        done = {}
        for r in range(TP):
            f = progress / f"rank{r}.log"
            done[r] = sum(1 for _ in open(f)) if f.exists() else 0
        rc = {r: procs[r].returncode for r in range(TP)}
        return stop, rc, done

    def _assert_fault(self, stop, rc, done, after, tag):
        self.assertFalse(
            any(c == WRONG_SITE for c in rc.values()),
            f"{tag}: the injected site is not the wait this test names (see the "
            "workers' output; the sites are in Built.sites)",
        )
        self.assertEqual(
            set(stop),
            set(range(TP)),
            f"{tag}: a rank hung {sorted(set(range(TP)) - set(stop))}",
        )
        for r in range(TP):
            self.assertGreaterEqual(
                done[r], after, f"{tag}: rank {r} ran {done[r]} < {after}"
            )
            self.assertLess(
                done[r], LAUNCHES, f"{tag}: rank {r} finished all {done[r]}"
            )
            self.assertNotEqual(rc[r], 0, f"{tag}: rank {r} exited 0")
        bound = stop[1] + DEADLINE_S + STOP_MARGIN_S  # the faulted rank is rank 1
        for r in range(TP):
            self.assertLessEqual(
                stop[r],
                bound,
                f"{tag}: rank {r} stopped at {stop[r]:.1f}s > {bound:.1f}s",
            )

    def test_clean_run_finishes_every_rank(self):
        # satisfied cross-rank waits: no fault, every rank finishes every launch and exits 0
        stop, rc, done = self._spawn("cross", "128", None, 0, hard_timeout=900)
        self.assertEqual(set(stop), set(range(TP)), "a rank hung on the clean run")
        for r in range(TP):
            self.assertEqual(rc[r], 0, f"rank {r} clean exit {rc[r]}")
            self.assertEqual(done[r], LAUNCHES, f"rank {r} did {done[r]} launches")

    def test_fault_stops_every_rank_of_the_cross_layer_launch(self):
        # an early and a late fault at the launch's first wait, on a next-HCA and a next-CSA
        # kernel
        for variant, after in (("128", 3), ("4h", 6)):
            stop, rc, done = self._spawn("cross", variant, FIRST, after, 420)
            self._assert_fault(stop, rc, done, after, f"cross/{variant}/first/{after}")

    def test_fault_at_the_cross_layer_hand_off_stops_every_rank(self):
        # the stalled rank has sent its partial sums by then: its peers finish that launch
        # and stop in the next one, on its flag
        for variant, after in (("128", 3), ("4h", 6)):
            stop, rc, done = self._spawn("cross", variant, HANDOFF, after, 420)
            self._assert_fault(
                stop, rc, done, after, f"cross/{variant}/hand-off/{after}"
            )

    def test_fault_stops_every_rank_of_post(self):
        stop, rc, done = self._spawn("post", "128", FIRST, 3, 420)
        self._assert_fault(stop, rc, done, 3, "post/first/3")


if __name__ == "__main__":
    unittest.main()
