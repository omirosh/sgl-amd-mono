# SPDX-License-Identifier: Apache-2.0
"""test/e2e/prefill_match.py: each prompt has a limit of its own, and the batch a bound."""

import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))
try:
    import prefill_match
except Exception as e:  # what sglang.test.test_utils imports, or its look for GPUs
    pytest.skip(f"sglang.test does not import: {e!r}", allow_module_level=True)

utils = prefill_match.kl_test_utils
NAN = float("nan")
# every fourth prompt is noisy: a healthy batch of 8 has a mean of 0.07
LIMITS = (0.15, 0.15, 0.15, 0.4) * 2
HEALTHY = (0.01, 0.01, 0.01, 0.25) * 2


def judge(kls, limits=LIMITS, compared=None):
    """Judge a batch whose prompts have about these KLs, bound 0.06, low bound 0.02."""

    def helper(url, thresholds, model, max_samples):
        # a prompt's KL is the mean of e^r - 1 - r over its log-ratios r: r^2 / 2, about
        scored = [[(2 * kl) ** 0.5, -((2 * kl) ** 0.5)] for kl in kls][:compared]
        if scored:
            utils.compare_kl_divergence(scored, [[0, 0]] * len(scored), {}, model, "t")

    with mock.patch.object(utils, "test_input_output_logprobs_match_helper", helper):
        prefill_match.assert_matches_prefill("m", 0.06, len(kls), limits, 0.02)


def test_a_healthy_batch_passes():
    judge(HEALTHY)
    judge(HEALTHY[:3])
    judge([0.05] * 4, limits=())
    with pytest.raises(AssertionError, match="avg_kl_div"):
        judge(HEALTHY, limits=())  # as a mean alone would have it


@pytest.mark.parametrize(
    "kls, limits, error",
    [
        ((0.01, 0.23, *HEALTHY[2:]), LIMITS, "on prompt 1 of 8"),  # a broken row
        ((*HEALTHY[:7], 0.5), LIMITS, "on prompt 7 of 8"),  # and of a noisy prompt
        ((*HEALTHY[:7], NAN), LIMITS, "on prompt 7 of 8"),
        ([kl + 0.02 for kl in HEALTHY], LIMITS, "avg_kl_div"),  # a loss on every row
        ((0.07, 0.07), LIMITS, "avg_kl_div"),  # too few rows for the lowest 60%
        ((0.02, NAN, 0.02), (), "avg_kl_div"),
        ((0.07,) * 4, (), "avg_kl_div"),
    ],
)
def test_a_break_fails(kls, limits, error):
    with pytest.raises(AssertionError, match=error):
        judge(kls, limits)


@pytest.mark.parametrize("compared", [0, 3])
def test_prompts_that_were_not_compared_fail(compared):
    with pytest.raises(AssertionError, match=f"{compared} of 4 prompts"):
        judge([0.02] * 4, compared=compared)
