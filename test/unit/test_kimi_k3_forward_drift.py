# SPDX-License-Identifier: Apache-2.0
"""The Kimi-K3 forward this plugin reproduces, pinned by normalized AST digest.

``_Built`` replaces the whole model forward for a routed step. So
``_backbone``, ``_layer`` and ``_pre_o_proj`` are a copy of what SGLang's own
forward does. ``SGLANG_READS`` catches a rename. It cannot catch a changed
branch. A changed branch here gives wrong tokens on routed steps and right
tokens everywhere else, which is the hardest kind of bug to find.

Digests hash the parsed AST with comments, docstrings, and formatting stripped
(no SGLang runtime module is imported). When a digest fails: read the SGLang
function next to the plugin function named below, update ``_Built`` if a routed
step is affected, then put the new digest here in the same commit. Never update
a digest without reading the diff.
"""

import ast_drift
import pytest

MODEL_FILE = "srt/models/kimi_k3.py"

# (class, method) -> normalized AST sha256 prefix, and what in
# sgl_amd_mono/kimi_k3/spec.py reproduces it
PINNED = {
    ("KimiK3ForConditionalGeneration", "forward"): (
        "a503e8051aafbe6f",
        "_Built.forward",
    ),
    # SGLang a841149815: the multimodal sequence-parallel gather also needs
    # pp world size 1 and embeds; routed steps never take that branch
    ("KimiK3LinearForCausalLM", "forward"): (
        "4b57088bfa0a9b8a",
        "_Built.language_forward",
    ),
    ("KimiK3LinearModel", "forward"): (
        "441c152a54fac27c",
        "_Built._backbone",
    ),
    # SGLang #54827, #57134, and #54663 changed only DWDP hooks; _Built._layer
    # does not reproduce them
    ("KimiK3DecoderLayer", "forward"): (
        "02b18cdf51e587c3",
        "_Built._layer",
    ),
    # SGLang #56850 and #54663 changed only sequence-parallel / DWDP hooks
    ("KimiK3DecoderLayer", "_run_self_attn"): (
        "1aa50bc9b1dd8d0d",
        "_Built._pre_o_proj",
    ),
    # SGLang #53323 (NPU prefetch) and #48371 (mlp-sync idle skip, refused by spec)
    ("KimiK3DecoderLayer", "_attend"): (
        "1c18ba0451839920",
        "_Built._pre_o_proj",
    ),
}


@pytest.mark.parametrize(
    ("cls", "method"), sorted(PINNED), ids=lambda p: p if isinstance(p, str) else str(p)
)
def test_the_reproduced_forward_has_not_drifted(cls, method):
    want, mirror = PINNED[cls, method]
    got = ast_drift.ast_digest(MODEL_FILE, f"{cls}.{method}")
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). "
        f"sgl_amd_mono/kimi_k3/spec.py's {mirror} reproduces it: read the diff, "
        f"update {mirror} if a routed decode or verify step is affected, then put "
        f"{got} here in the same commit."
    )
