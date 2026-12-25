"""The DeepSeek-V4-Pro gfx950 FFN launches against SGLang's ops (RFC #43949), each
check under torchrun at TP8 (``deepseek_v4/check_*.py``):

- the ``ffn_experts`` launch against SGLang's experts at one request a step, each
  rank's partial sum against the spec's bound, then a graph replay on other rows,
  bit for bit against eager. The steps are made by the check; with
  ``DEEPSEEK_V4_FFN_CASES`` set, steps captured from a served model are checked
  too (``deepseek_v4/check_ffn.py`` names their layout);
- the draft's FFN launches (a draft stage's router, experts and TP8 sum at 6 rows,
  built and called as the draft's stages do, ``deepseek_v4/check_draft_ffn.py``):
  the route against SGLang's rule, the summed output against SGLang's experts on
  that route within the draft spec's bound and the same on every rank, then a
  graph replay on other steps, bit for bit against eager. The route check itself
  runs without a GPU too (``--dry``), on routes it must pass and must fail."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

TP = 8
CASES = os.environ.get("DEEPSEEK_V4_FFN_CASES")


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


CHECKS = Path(__file__).with_name("deepseek_v4")


def _kernel_rows() -> str:
    """The step rows the experts' kernel is built for: one request's."""
    from sgl_amd_mono.deepseek_v4.gfx950.entry import BATCHES, TOKENS

    return ",".join(str(b * TOKENS) for b in BATCHES)


@unittest.skipIf(_gfx950_gpus() < TP, f"needs {TP} gfx950 GPUs")
class TestMonoDeepseekV4Kernels(CustomTestCase):
    def _check(self, module: str, *args: str, cases: str = "") -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            f"--master-port={29600 + TP}",
            str(CHECKS / f"{module}.py"),
            *args,
        ]
        # the check makes its own steps unless it is pointed at captured ones
        env = {**os.environ, "DEEPSEEK_V4_FFN_CASES": cases}
        result = subprocess.run(cmd, timeout=1800, env=env)
        self.assertEqual(result.returncode, 0, f"{module} at TP{TP}")

    def test_ffn_experts(self):
        self._check("check_ffn", "--replays", "200", "--rows", _kernel_rows())

    @unittest.skipIf(not CASES, "needs captured steps (DEEPSEEK_V4_FFN_CASES)")
    def test_ffn_experts_on_captured_steps(self):
        self._check(
            "check_ffn",
            "--replays",
            "100",
            "--rows",
            _kernel_rows(),
            cases=CASES,
        )

    def test_draft_ffn(self):
        self._check("check_draft_ffn", "--replays", "100")


class TestMonoDeepseekV4DraftRouteCheck(CustomTestCase):
    def test_the_route_check_sees_a_changed_route_without_a_gpu(self):
        cmd = [sys.executable, str(CHECKS / "check_draft_ffn.py"), "--dry"]
        result = subprocess.run(cmd, timeout=600)
        self.assertEqual(result.returncode, 0, "check_draft_ffn --dry")


if __name__ == "__main__":
    unittest.main()
