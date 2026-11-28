"""Qwen3.8 MoE with --enable-amd-monokernel on MI355X, TP8, across the switch
points: decode steps of 1 to 8 rows run K1 and K2, of 12 and 16 rows the split
GDN launch and layer_block in graph 16, with and without the fused shared expert
(scored again by the normal prefill path), and requests join and leave a running
batch that steps past 8 rows and back (a short GSM8K run, for gross failures);
NEXTN verify steps of 4 rows run K1v and K2, of 8 rows K1v and layer_block, of 16
rows layer_block and of 32 rows the wide launches (with the fused shared expert,
layer_block runs at 2, 3, 5 to 8 and 16 rows), and the NEXTN draft's steps of 1
to 8 rows K2 as its layer's tail (draft.py); the tokens of covered steps
scored again by the normal prefill path (KL consistency); each covered layer
against SGLang's layer (check mode, with the split GDN launch and layer_block at
16 rows, and at 32 rows the wide launches with the GDN front in a decode step:
its conv and SSM state rows checked too), with the MXFP4 GDN projections of
sgl-project/sglang#43839, with SGLang's bf16 shared expert and with the fused
shared expert of sgl-project/sglang#41899 (layer_block at 3 and 8 rows in both);
the NEXTN verify steps of 4 and 8 rows with and without the fused shared expert
(K1v's core rows, conv windows and ReplaySSM ring records against SGLang's
verify), and the draft's K2 in the same servers; and a fault on one rank that
stops the server before any token of the failed step is sent."""

import json
import math
import os
import re
import resource
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests
from qwen38_a95b_mxfp4_server import ARGS, ENV, MODEL, NEXTN
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_helper as assert_logprobs_match,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

LAUNCH_TIMEOUT = 3600
# For gross failures: the normal path scores about 0.95 or more (thinking on)
GSM8K_BOUND = 0.90
# Decode against prefill, one batch of prompts at a time (every decode step covered)
KL_BOUND = 0.06


def _launch(extra_env=None, extra_args=(), log=None):
    env = {**os.environ, **ENV, **(extra_env or {})}
    return popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=ARGS + ["--enable-amd-monokernel", *extra_args],
        env=env,
        return_stdout_stderr=log,
    )


def _gsm8k(num_threads):
    return run_sgl_eval(
        SimpleNamespace(
            base_url=DEFAULT_URL_FOR_TEST,
            model=MODEL,
            eval_name="gsm8k",
            num_examples=200,
            num_threads=num_threads,
            max_tokens=32768,
            temperature=1.0,
            top_p=0.95,
            seed=42,
            sgl_eval_thinking=True,
        )
    )


def _match_prefill(batches):
    # one graph per batch (ignore_eos keeps its rows)
    for rows in batches:
        requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache").raise_for_status()
        assert_logprobs_match(
            DEFAULT_URL_FOR_TEST,
            {MODEL: {"kl_div": KL_BOUND}},
            MODEL,
            max_samples=rows,
            max_new_tokens=512,
            trust_remote_code=True,
        )


class TestMonokernelDecode(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.err = cls.enterClassContext(
            tempfile.NamedTemporaryFile("w+", suffix=".err")
        )
        cls.out = cls.enterClassContext(
            tempfile.NamedTemporaryFile("w+", suffix=".out")
        )
        cls.process = _launch(
            extra_args=["--watchdog-timeout", "600"], log=(cls.out, cls.err)
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def test_gsm8k_past_the_largest_width(self):
        # 12 requests at a time: the batch steps past 8 rows as it fills (graph 16,
        # the split GDN launch and layer_block), and back as it drains
        metrics = _gsm8k(12)
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)

    def test_covered_steps_match_prefill(self):
        # graphs 2, 4 and 8, pad rows at 3 and 7
        _match_prefill((2, 3, 7, 8))

    def test_split_steps_match_prefill(self):
        # graph 16 runs the split GDN launch and layer_block with the bf16 shared
        # expert, pad rows at 12
        log = Path(self.err.name).read_text() + Path(self.out.name).read_text()
        self.assertIn("layer_block, 2 split and", log)
        _match_prefill((12, 16))


class TestMonokernelDecodeFse(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.err = cls.enterClassContext(
            tempfile.NamedTemporaryFile("w+", suffix=".err")
        )
        cls.out = cls.enterClassContext(
            tempfile.NamedTemporaryFile("w+", suffix=".out")
        )
        cls.process = _launch(
            extra_args=[
                "--enforce-shared-experts-fusion",
                "--watchdog-timeout",
                "600",
            ],
            log=(cls.out, cls.err),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def test_split_steps_match_prefill(self):
        # the server shares its log files' offsets: read them through new handles
        log = Path(self.err.name).read_text() + Path(self.out.name).read_text()
        self.assertIn("layer_block, 2 split and", log)
        # graph 16 runs the split GDN launch and layer_block, pad rows at 12
        _match_prefill((12, 16))


class TestMonokernelVerify(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.err = cls.enterClassContext(
            tempfile.NamedTemporaryFile("w+", suffix=".err")
        )
        cls.out = cls.enterClassContext(
            tempfile.NamedTemporaryFile("w+", suffix=".out")
        )
        cls.process = _launch(
            extra_args=[
                *NEXTN,
                "--enforce-shared-experts-fusion",
                "--watchdog-timeout",
                "600",
            ],
            log=(cls.out, cls.err),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def test_gsm8k_past_the_largest_width(self):
        # 8 requests at a time: verify steps of 4 to 32 rows, K1v at 4 and 8,
        # K2 at 4, layer_block at 8 and 16, the wide launches at 32
        metrics = _gsm8k(8)
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)
        log = Path(self.err.name).read_text() + Path(self.out.name).read_text()
        self.assertIn("K1 (K1v, 4 draft tokens)", log)
        # the draft's captured graphs: draft extend and draft decode steps
        self.assertIn("fused shared expert on), routed by the spec's wrapper", log)
        self.assertIn("fc split over 8 ranks", log)
        for key in ("('DRAFT_EXTEND_V2', 1, 4)", "('DECODE', 8, 8)"):
            self.assertIn(f"monokernel qwen38_a95b_mxfp4 MTP draft runs {key}", log)


class TestMonokernelCheck(CustomTestCase):
    def test_each_covered_layer_within_its_numerics(self):
        # SGLang quantizes the GDN projections to MXFP4 by default
        # (sgl-project/sglang#43839), so K1 runs qq and K2 oq; 16 rows run
        # layer_block and 32 rows the wide launches with the bf16 shared expert
        log = self._check(["--max-running-requests", "32"])
        self.assertRegex(log, r"Online MXFP4 GDN in_proj_qkvz,out_proj: [1-9]")
        self.assertIn("2 split and 5 wide launches", log)

    def test_each_covered_layer_with_the_fused_shared_expert(self):
        # sgl-project/sglang#41899 quantizes the BF16 shared expert and fuses it as
        # routed expert 512, so K2 runs fse; without the fusion SGLang only warns
        log = self._check(
            ["--enforce-shared-experts-fusion", "--max-running-requests", "32"]
        )
        self.assertIn("Quantizing the BF16 shared expert to MXFP4 while loading", log)
        # K2 at 1 and 4 rows, layer_block at LAYER_WIDTHS and 16 (bf16 and MXFP4
        # o_proj); one in_proj_qkvz format: a split launch for layer 0 and one for
        # the others; the decode step's GDN fronts: the first layer and a GDN layer
        # before a GDN layer (both quantize their closing rows for that
        # in_proj_qkvz), a GDN layer before an attention layer, an attention layer
        # before a GDN layer, and the last layer
        self.assertIn("16 K1, 4 K2, 14 layer_block, 2 split and 5 wide launches", log)

    def test_verify_steps_on_the_replayssm_ring(self):
        # NEXTN verify steps of 1 and 2 requests (4 and 8 rows): K1v on SGLang's
        # ReplaySSM ring, then K2 at 4 rows and layer_block at 8 (checked as k2)
        log = self._check(NEXTN, verify=True)
        self.assertIn("K1 (K1v, 4 draft tokens)", log)

    def test_verify_steps_on_the_replayssm_ring_with_the_fused_shared_expert(self):
        # K1v, then K2 at 4 rows and layer_block at 8 (checked as k2)
        log = self._check([*NEXTN, "--enforce-shared-experts-fusion"], verify=True)
        self.assertIn("K1 (K1v, 4 draft tokens)", log)

    def _check(self, extra_args=(), verify=False):
        # SGLANG_AMD_MONO_CHECK (eager) runs SGLang's layer next to each launch;
        # 1, 3 and 8 rows run widths 1, 3 and 8, 16 rows the split launch
        # (checked as k1) and layer_block (checked as k2), and 32 rows the wide
        # launches; 3 and 8 rows run layer_block too (LAYER_WIDTHS, LAYER_WIDTHS_F0);
        # with `verify` (NEXTN), 1 and 2 requests run verify steps of 4 and 8 rows,
        # and the draft's K2 runs draft extend steps of 4 and 8 rows and draft
        # decode steps of 1 and 2 (draft.py; the draft runs eagerly too)
        widths = (1, 2) if verify else (1, 3, 8, 16, 32)
        para = "The river valley archive lists the flood height of every year. "
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            process = _launch(
                extra_env={"SGLANG_AMD_MONO_CHECK": "1"},
                # ARGS' --cuda-graph-config wins over --disable-cuda-graph
                extra_args=[
                    "--cuda-graph-config",
                    '{"decode":{"backend":"disabled"}}',
                    *extra_args,
                ],
                log=(out, err),
            )
            try:
                for n in widths:
                    r = requests.post(
                        DEFAULT_URL_FOR_TEST + "/generate",
                        json={
                            "text": [f"Record {i}. " + para * 2 for i in range(n)],
                            "sampling_params": {"max_new_tokens": 4, "temperature": 0},
                        },
                        timeout=600,
                    )
                    r.raise_for_status()
            finally:
                terminate_and_kill_process_tree(process)
            err.seek(0)
            out.seek(0)
            log = err.read() + out.read()
        checks = re.findall(
            r"monokernel check layer \d+ \((k1v|k1|k2|wide|fc), (\d+) rows\): (.*)",
            log,
        )
        values = {}
        for _, _, fields in checks:
            for name, v in re.findall(r"(\S+)=(\S+)", fields):
                values.setdefault(name, []).append(float(v))
        for name, vs in sorted(values.items()):
            print(f"{name}: min {min(vs):.6g} max {max(vs):.6g} ({len(vs)} checks)")
        seen = {(kind, int(rows)) for kind, rows, _ in checks}
        if verify:
            want = {(kind, rows) for kind in ("k1v", "k2") for rows in (4, 8)}
            # 1 and 2 rows: the draft decode steps only; the draft's split fc
            want |= {("k2", 1), ("k2", 2)} | {("fc", rows) for rows in (1, 2, 4, 8)}
            for key in ("('DRAFT_EXTEND_V2', 2, 8)", "('DECODE', 2, 2)"):
                self.assertIn(f"qwen38_a95b_mxfp4 MTP draft runs {key}", log)
        else:
            want = {(kind, rows) for kind in ("k1", "k2") for rows in (1, 3, 8)}
            want |= {("k1", 16), ("k2", 16), ("wide", 32)}
        self.assertTrue(want <= seen, seen)
        violations = re.findall(r"monokernel check violation: .*", log)
        self.assertEqual(violations, [], "\n".join(violations[:20]))
        # a bf16 tie at the 10th logit routes a row elsewhere: SGLang's logits of the
        # two picks are a few bf16 steps apart (2 at most in 529 rows), and a router
        # bug is further. K2 reads SGLang's residual, so few rows; the wide launches
        # make their own (within one step), so more (6% of 8832 rows)
        routes = re.findall(
            r"monokernel check route (k2|wide) (.*: k2 only \[.*\] (\[.*\]), "
            r"sglang only \[.*\] (\[.*\]))",
            log,
        )
        for kind, per in (("k2", 100), ("wide", 10)):
            rows = sum(int(n) for k, n, _ in checks if k == kind)
            lines = [line for k, line, _, _ in routes if k == kind]
            print(f"{kind} rows routed elsewhere: {len(lines)} of {rows}")
            self.assertLessEqual(len(lines), rows // per, "\n".join(lines[:20]))
        for _, line, got, ref in routes:
            a, b = max(json.loads(got)), min(json.loads(ref))
            step = 2.0 ** (math.frexp(max(abs(a), abs(b)))[1] - 8)
            self.assertLessEqual(abs(a - b), 4 * step, line)
        return log


class TestMonokernelFault(CustomTestCase):
    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        # past the warmup (100 steps), rank 1 stalls at its first wait; at the
        # deadline (half the watchdog) it stops, and its peers stop on its flag
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            # a GPU fault aborts each rank; with core dumps on, the ranks stay
            # alive for minutes while they dump
            hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
            resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
            process = _launch(
                extra_env={"SGLANG_AMD_MONO_FAULT_INJECT": "1:1:100"},
                extra_args=["--watchdog-timeout", "20"],
                log=(out, err),
            )
            try:
                texts = []

                def generate():
                    r = requests.post(
                        DEFAULT_URL_FOR_TEST + "/generate",
                        json={
                            "text": ["Write a long essay about lighthouses."] * 2,
                            "sampling_params": {
                                "max_new_tokens": 1024,
                                "temperature": 0,
                                "ignore_eos": True,
                            },
                        },
                        timeout=300,
                    )
                    if r.status_code == 200:
                        texts.extend(item.get("text") for item in r.json())

                try:
                    generate()
                except requests.RequestException:
                    pass
                self.assertFalse(
                    any(texts), "a failed step's tokens reached the client"
                )
                deadline = time.time() + 300
                while process.poll() is None and time.time() < deadline:
                    time.sleep(2)
                self.assertIsNotNone(process.poll(), "the server kept running")
                err.seek(0)
                out.seek(0)
                log = err.read() + out.read()
                # a launch never runs on after a failed wait: it stops with a store
                # to the null page, so the only faults are at address 0x0
                faults = re.findall(r"faulting addr: (0x[0-9a-fA-F]+), kernel", log)
                self.assertTrue(faults, log[-2000:])
                self.assertEqual(set(faults) - {"0x0"}, set(), faults)
            finally:
                terminate_and_kill_process_tree(process)


if __name__ == "__main__":
    unittest.main()
