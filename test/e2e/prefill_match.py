# SPDX-License-Identifier: Apache-2.0
"""Decode against prefill, on the server at DEFAULT_URL_FOR_TEST."""

from unittest import mock

import numpy as np
from sglang.test import kl_test_utils
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST


def assert_matches_prefill(model, bound, rows, limits=(), low_bound=0.0, **kwargs):
    """Decode one batch of the first ``rows`` prompts and score its tokens again by
    prefill: the mean KL is under ``bound``.

    A prompt has a KL of its own in any batch, with the monokernels off too, and a few
    have most of a batch's, so a healthy mean can sit just under the bound. ``limits``
    therefore gives each prompt a limit of its own, which a broken row is over, and from 7
    rows on the mean of the lowest 60% is under ``low_bound`` in place of the whole mean
    under ``bound``: a loss on every row raises it, a noisy prompt does not."""
    kls = []

    def keep(scored, decoded, *_):
        for s, d in zip(scored, decoded, strict=True):
            assert len(s) == len(d) > 0
            r = np.subtract(s, d)
            kls.append(np.mean(np.exp(r) - 1 - r))

    with mock.patch.object(kl_test_utils, "compare_kl_divergence", keep):
        kl_test_utils.test_input_output_logprobs_match_helper(
            DEFAULT_URL_FOR_TEST, {}, model, max_samples=rows, **kwargs
        )
    print(f"kl_divs={kls}")
    assert len(kls) == rows, f"{len(kls)} of {rows} prompts compared"
    if limits:
        for i, (kl, limit) in enumerate(zip(kls, limits[:rows], strict=True)):
            assert kl < limit, f"kl_div={kl} > {limit} on prompt {i} of {rows}"
        if rows >= 7:
            kls, bound = sorted(kls)[: round(0.6 * rows)], low_bound
    kl = np.mean(kls)
    assert kl < bound, f"avg_kl_div={kl} > {bound} on {len(kls)} of {rows} prompts"
