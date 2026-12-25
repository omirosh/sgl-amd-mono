"""The DeepSeek-V4-Pro span launches (a span of a layer in one launch: the glue's
``layer_launch`` / ``span_host`` over the template's assembler and the group modules' groups) against
SGLang's ops, on made-up, non-zero steps of one request (no served model is needed):

- ``pre`` (boundary A, front A / B, the compressor with its block tails), on one GPU
  (``deepseek_v4/check_span.py``): on an HCA and a CSA layer, every output and pool row of a step
  against SGLang's fused mHC boundary and the stages' ``attn_front`` / ``attn_comp`` launches fed
  the span's own boundary output, then a graph replay on other steps, bit for bit against eager;
- ``post`` (wo_a, wo_b, boundary B, the router, the experts and the two sums over the ranks), under
  torchrun at TP8 (``deepseek_v4/check_span_post.py``): on a layer routed by the gate and one
  routed by the token id, each before an HCA and a CSA layer, the launch's boundary B against
  SGLang's fused mHC boundary, its route against SGLang's rule, and the MoE's output and the
  residual streams the layer hands on against ``aiter.fused_moe`` on SGLang's boundary's rows,
  within the spec's ``layer.x_out`` bounds, then a graph replay on other steps, bit for bit
  against eager.

The same checks without a GPU (``--dry``) build, prepare and bind the span on CPU. A tree that
cannot build the span (no assembler, a module's groups or binders missing) skips with the reason:
the glue keeps those layers on SGLang's own forward."""

import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

TP = 8
CHECKS = Path(__file__).with_name("deepseek_v4")
NO_SPAN = 3  # the checks' exit code for a tree without the span


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _check(test, *args: str, check: str = "check_span.py") -> None:
    cmd = [sys.executable, str(CHECKS / check), *args]
    result = subprocess.run(cmd, timeout=1800, capture_output=True, text=True)
    sys.stdout.write(result.stdout[-20000:])
    sys.stderr.write(result.stderr[-5000:])
    if result.returncode == NO_SPAN:
        test.skipTest(
            result.stdout.strip().splitlines()[-1] if result.stdout else "no span"
        )
    test.assertEqual(result.returncode, 0, f"{check} " + " ".join(args))


def _no_post() -> str:
    """Why this tree has no ``post`` span to check ('' when it has). Asked in this process, as
    a rank's exit code does not come back through torchrun."""
    from sgl_amd_mono.deepseek_v4 import layer_launch as ll

    key = ll.SpanKey(batch=1, preset="post", ratio=128, hash_route=False, tp=TP)
    try:
        ll.host_build(key)
    except NotImplementedError as e:
        return f"post: no span in this tree ({e})"
    return ""


class TestMonoDeepseekV4SpanBinding(CustomTestCase):
    def test_pre_builds_and_binds_without_a_gpu(self):
        # what the span is handed and binds, through the glue's own build path
        _check(self, "--dry", "--trials", "3")

    def test_post_builds_and_binds_without_a_gpu(self):
        # the same of post, and its own comparisons on routes and tuples made by the rule
        # (they must pass) and on changed ones (they must fail)
        _check(self, "--dry", "--trials", "3", check="check_span_post.py")


@unittest.skipIf(_gfx950_gpus() < 1, "needs a gfx950 GPU")
class TestMonoDeepseekV4SpanKernels(CustomTestCase):
    def test_pre(self):
        _check(self, "--trials", "3", "--replays", "30")


@unittest.skipIf(_gfx950_gpus() < TP, f"needs {TP} gfx950 GPUs")
class TestMonoDeepseekV4PostSpanKernels(CustomTestCase):
    def test_post(self):
        # the four kernels, three steps each, against the chain of SGLang's ops; then each
        # kernel in a graph, replayed on the other steps
        why = _no_post()
        if why:
            self.skipTest(why)
        args = ["--trials", "3", "--replays", "30"]
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            f"--master-port={29720 + TP}",
            str(CHECKS / "check_span_post.py"),
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, "check_span_post " + " ".join(args))


if __name__ == "__main__":
    unittest.main()
