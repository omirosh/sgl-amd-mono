# SPDX-License-Identifier: Apache-2.0
"""Normalized-AST drift digests must ignore formatting while catching real code edits."""

from __future__ import annotations

import ast_drift
import pytest


def test_ignores_comments_docstrings_and_formatting():
    """Comment, docstring, and formatting edits must not break pinned forward digests."""
    base = (
        "class M:\n"
        "    def forward(self, x, y=1):\n"
        '        """Original docstring."""\n'
        "        def inner():\n"
        '            """Inner docstring."""\n'
        "            return x\n"
        "        # original comment\n"
        "        return inner() + y\n"
    )
    reformatted = (
        "class M:\n"
        "    def forward(\n"
        "        self,\n"
        "        x,\n"
        "        y=1,\n"
        "    ):\n"
        '        """Updated docstring with more words."""\n'
        "        def inner():\n"
        '            """Changed inner docstring."""\n'
        "            return x\n"
        "\n"
        "        # completely different comment\n"
        "        return (inner() + y)\n"
    )
    assert (
        ast_drift.definitions_from_source(base)["M.forward"]
        == ast_drift.definitions_from_source(reformatted)["M.forward"]
    )


def test_detects_real_code_changes_and_non_docstring_literals():
    """Operator, default, branch, and non-docstring expression changes must shift the digest."""
    base = "class M:\n    def forward(self, x, y=1):\n        return x + y\n"
    changed_op = "class M:\n    def forward(self, x, y=1):\n        return x - y\n"
    changed_default = "class M:\n    def forward(self, x, y=2):\n        return x + y\n"
    changed_branch = (
        "class M:\n"
        "    def forward(self, x, y=1):\n"
        "        if x:\n"
        "            return x + y\n"
        "        return y\n"
    )
    added_expr = (
        "class M:\n"
        "    def forward(self, x, y=1):\n"
        "        z = x + y\n"
        '        "non-docstring literal"\n'
        "        return z\n"
    )
    base_digest = ast_drift.definitions_from_source(base)["M.forward"]
    for mutated in (changed_op, changed_default, changed_branch, added_expr):
        assert ast_drift.definitions_from_source(mutated)["M.forward"] != base_digest


def test_rejects_ambiguous_duplicate_definition_names(tmp_path):
    """Pinning a method with duplicate definitions must raise rather than silently picking one."""
    source = (
        "class M:\n"
        "    def forward(self, x):\n"
        "        return x\n"
        "    def forward(self, x):\n"
        "        return x + 1\n"
    )
    target = tmp_path / "srt/models/m.py"
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="multiple definitions"):
        ast_drift.ast_digest("srt/models/m.py", "M.forward", root=tmp_path)
