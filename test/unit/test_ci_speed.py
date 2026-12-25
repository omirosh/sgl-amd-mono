# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/report.py: the verdict of server-speed, on results of past PR tests."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
from report import speed_result  # noqa: E402


def verdict(model, conc, base, new):
    """The verdict of one concurrency; each side is (median TPOT, median ITL), in ms."""
    keys = "median_tpot_ms", "median_itl_ms"
    perf = {"base": base, "on": new}
    perf = {side: {str(conc): dict(zip(keys, v))} for side, v in perf.items()}
    return speed_result(model, {"mode": "pr", "concurrency": [conc], "perf": perf})[0]


@pytest.mark.parametrize(
    "model, conc, base, new, expected",
    [
        # PRs 341 and 216, which did not touch the model
        ("qwen38_flash_next", 1, (1.492, 1.318), (1.720, 1.321), "warn"),
        ("deepseek_v41", 8, (2.482, 1.627), (2.546, 1.626), "pass"),
        # PR 133's gain, undone
        ("glm53", 8, (10.236, 7.565), (10.733, 8.055), "fail"),
        # the same step time, but the median token's step accepted 3 and not 4
        ("qwen38_flash_next", 8, (6.050, 1.300), (6.100, 1.733), "warn"),
        # some steps slower, not the median one
        ("deepseek_v41", 8, (2.482, 1.627), (2.660, 1.627), "fail"),
        # a concurrency the launches do not cover
        ("deepseek_v41", 16, (2.482, 1.627), (2.660, 1.700), "warn"),
        ("deepseek_v41", 8, (2.482, 1.627), (2.482, None), "warn"),
    ],
)
def test_server_speed(model, conc, base, new, expected):
    assert verdict(model, conc, base, new) == expected
