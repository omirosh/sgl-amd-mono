"""The DeepSeek-V4-Pro cross-layer launch (a layer's back half and the next layer's front half
in one launch: a ``post`` launch that runs the next layer's ``pre``) against the two span launches it replaces,
under torchrun at TP8 (``deepseek_v4/check_cross_layer.py``): for each of the launch's four kernels (this
layer routed by the gate or by the token id, the next layer HCA or CSA) every output of both
halves and every pool of the next layer byte for byte against ``post`` then ``pre`` on the same
step, the outputs made from sums over the ranks the same on every rank, then a graph replay on
other steps, bit for bit against eager; and the same comparison on the kernel package's
negative control (the launch built without its wait for the next layer's boundary output),
which it must fail. The layers and the steps are made by the check: no served model is needed.
The same check without a GPU (``--dry``) builds, prepares and binds the three launches on CPU.
A tree before the cross-layer form (a glue whose span key has no ``next_pre``) skips with the
reason; a tree whose glue asks for the launch and whose template does not build it fails."""

import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

TP = 8
CHECKS = Path(__file__).with_name("deepseek_v4")
NO_SPAN = 3  # check_cross_layer.py's exit code for a tree without the launch


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _no_launch() -> str:
    """Why this tree has no cross-layer launch to check ('' when it has): a glue whose span key
    cannot ask for it (a tree before the form). Asked in this process, as a rank's exit code
    does not come back through torchrun."""
    from sgl_amd_mono.deepseek_v4 import layer_launch as ll

    if "next_pre" not in ll.SpanKey.__dataclass_fields__:
        return (
            "no cross-layer launch in this tree (the glue's span key has no next_pre)"
        )
    return ""


class TestMonoDeepseekV4CrossLayerBinding(CustomTestCase):
    def test_builds_and_binds_without_a_gpu(self):
        # what the three launches are handed and bind, through the glue's own build path
        cmd = [
            sys.executable,
            str(CHECKS / "check_cross_layer.py"),
            "--dry",
            "--trials",
            "3",
        ]
        result = subprocess.run(cmd, timeout=1800, capture_output=True, text=True)
        sys.stdout.write(result.stdout[-20000:])
        sys.stderr.write(result.stderr[-5000:])
        if result.returncode == NO_SPAN:
            self.skipTest(
                result.stdout.strip().splitlines()[-1] if result.stdout else "no launch"
            )
        self.assertEqual(result.returncode, 0, "check_cross_layer --dry")


@unittest.skipIf(_gfx950_gpus() < TP, f"needs {TP} gfx950 GPUs")
class TestMonoDeepseekV4CrossLayerKernels(CustomTestCase):
    def _check(self, *args: str) -> None:
        why = _no_launch()
        if why:
            self.skipTest(why)
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            f"--master-port={29700 + TP}",
            str(CHECKS / "check_cross_layer.py"),
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, "check_cross_layer " + " ".join(args))

    def test_against_the_two_launches(self):
        # the four kernels, three steps each: every output and pool, byte for byte; then
        # each kernel in a graph, replayed on the other steps
        self._check("--trials", "3", "--replays", "40")

    def test_the_comparison_sees_a_launch_that_does_not_wait(self):
        # the negative control: the same comparison must fail on a launch built without
        # its wait for the next layer's boundary output
        self._check("--trials", "3", "--replays", "40", "--neg", "nowait")


if __name__ == "__main__":
    unittest.main()
