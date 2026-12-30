# SPDX-License-Identifier: Apache-2.0
"""SGLang forwards reproduced in the Ergo layer launch and runner.

Pinned by normalized AST digest (comments, docstrings, and formatting are
ignored; no SGLang runtime module is imported). Review the relevant SGLang
change before updating any digest. In particular, DSpark reads the post-layer
residuals, not the normalized attention inputs.
"""

import ast_drift
import pytest

MODEL_FILE = "srt/models/ergo.py"

PINNED = {
    ("ErgoModel", "forward"): "7953c3f7546d2264",
    ("ErgoForCausalLM", "forward"): "234801e6d1e583a6",
    ("ErgoBlock", "forward"): "b1a5417bf9bd81be",
    ("ErgoAttention", "forward"): "5ff855064db26673",
    ("ErgoMoEFeedForward", "forward"): "617c938ad584a447",
    ("ErgoMoEFeedForward", "_routed_experts"): "8541ad1966edcffa",
}


@pytest.mark.parametrize(("cls", "method"), sorted(PINNED))
def test_served_forward(cls, method):
    digest = ast_drift.ast_digest(MODEL_FILE, f"{cls}.{method}")
    assert digest == PINNED[cls, method], (
        f"{cls}.{method} changed to {digest}. Review the ErgoRunner forward, "
        "the layer stages and the attention cache contract before repinning."
    )
