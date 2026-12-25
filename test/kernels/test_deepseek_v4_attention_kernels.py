"""The DeepSeek-V4-Pro gfx950 attention stage launches against a plain-torch reference and
SGLang's own compress (RFC #43949), each check on one GPU (``deepseek_v4/check_attn_*.py``):
``attn_front`` (steps 1-4: the query and the step's KV rows), ``attn_comp`` (the compressor's
and the indexer's projections with the step's state rows; with the compressors' block tails,
the compressed rows it stores as well) and ``attn_back`` (wo_a and wo_b: a rank's partial
sum): the launches whose bodies the span launches run. Each launch's outputs within the bounds of
``deepseek_v4/attn_ref.py``, the rows it stores and nothing else changed in the pools (the
block tails byte for byte SGLang's), then a graph replay on other steps, bit for bit against
eager. The layers and steps are made by the checks (random tensors in SGLang's loaded
layouts, plans in SGLang's formats): no served model is needed.

With them, on one GPU as well, the in-graph attention metadata of a verify step and of
a draft step in one launch (``deepseek_v4/check_verify_meta.py``): every tensor bit for
bit SGLang's own build and a plain-torch build of the same layout, then both models'
steps routed as on a server -- the first-call agreement, a graph that has to capture
the launch, and its replay on other steps against SGLang's eager build."""

import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


CHECKS = Path(__file__).with_name("deepseek_v4")


@unittest.skipIf(_gfx950_gpus() < 1, "needs a gfx950 GPU")
class TestMonoDeepseekV4AttentionKernels(CustomTestCase):
    def _check(self, module: str, *args: str) -> None:
        cmd = [sys.executable, str(CHECKS / f"{module}.py"), *args]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, module)

    def test_attn_front(self):
        # one request a step: the width the stages are cut in at
        self._check("check_attn_front", "--widths", "7")

    def test_attn_comp(self):
        # the launch without the block tails
        self._check("check_attn_comp", "--widths", "7")

    def test_attn_comp_block_tails(self):
        # the default set's build: both compressors' tails
        self._check("check_attn_comp", "--widths", "7", "--tails", "attn,idx")

    def test_attn_back(self):
        self._check("check_attn_back", "--widths", "7")

    def test_verify_metadata(self):
        # the verify and the draft steps' metadata launch; --quick: four contexts a
        # flavor (a few tokens, the 128 and the 4 boundaries, a long one)
        self._check("check_verify_meta", "--quick")


if __name__ == "__main__":
    unittest.main()
