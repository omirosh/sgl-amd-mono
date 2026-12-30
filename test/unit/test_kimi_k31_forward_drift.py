# SPDX-License-Identifier: Apache-2.0
"""The Kimi-K3.1 forward that kimi_k31 reproduces for a routed step, pinned by
normalized AST digest (comments, docstrings, and formatting are ignored; no
SGLang runtime module is imported).

``wide.Wide.backbone`` reproduces the backbone, and ``Wide._tail_front`` a DSA
layer's forward up to its MoE's TP partials; the outer forwards are Kimi-K3's
``_Built``, pinned in test_kimi_k3_forward_drift.py. The layer forward's MegaMoE
and CP-shard MLP branches and the causal-LM forward's CP branch are not taken by
a routed verify step (no MoE a2a backend, CP only on context-parallel extends),
nor are its dense DWDP hooks or the sequence-parallel branches (PD prefill and
extends only).
"""

import ast_drift
import pytest

MODEL_FILE = "srt/models/kimi_k3.py"

PINNED = {
    ("KimiK3LinearModel", "forward"): ("441c152a54fac27c", "wide.Wide.backbone"),
    # SGLang #54827, #57134, and #54663: only DWDP hooks changed, which a routed
    # verify step does not run
    ("KimiK3DecoderLayer", "forward"): (
        "02b18cdf51e587c3",
        "wide.Wide._tail_front / _dsa_step",
    ),
}


@pytest.mark.parametrize(
    ("cls", "method"), sorted(PINNED), ids=lambda p: p if isinstance(p, str) else str(p)
)
def test_the_served_forward_has_not_drifted(cls, method):
    want, mirror = PINNED[cls, method]
    got = ast_drift.ast_digest(MODEL_FILE, f"{cls}.{method}")
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). sgl_amd_mono/kimi_k31's "
        f"{mirror} reproduces it: read the diff, update {mirror} if a routed "
        f"verify step is affected, then put {got} here."
    )
