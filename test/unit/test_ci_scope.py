# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/scope.py: the models a PR that changes the spec registry runs."""

import difflib
import hashlib
import sys
from pathlib import Path

import pytest

import sgl_amd_mono

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import scope  # noqa: E402

BEFORE = '''"""Specs — by architecture."""
SPECS = {
    ("ErgoForCausalLM", None): "sgl_amd_mono.ergo.spec:SPEC",
    # one entry over two lines
    (
        "Qwen3_5MoeForCausalLM",
        None,
    ): "sgl_amd_mono.qwen38_a95b_mxfp4.spec:SPEC",
}
IMPLEMENTATIONS: dict = {
    "tlx": {("ErgoForCausalLM", None): "sgl_amd_mono.ergo.tlx:SPEC"},
}
'''


def scope_of(tmp_path, after, **change):
    """The scope of a PR whose only change turns the registry into ``after``."""
    diff = difflib.unified_diff(BEFORE.split("\n"), after.split("\n"), lineterm="")
    patch, data = list(diff)[2:], after.encode()
    file = {
        "filename": scope.REGISTRY,
        "sha": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
        "changes": sum(line[0] in "+-" for line in patch),
        "patch": "\n".join(patch),
    }
    (tmp_path / scope.REGISTRY).parent.mkdir()
    (tmp_path / scope.REGISTRY).write_bytes(data)
    return scope.models_for([{**file, **change}], tmp_path)


def with_entry(arch, path="sgl_amd_mono.new.spec:SPEC"):
    return BEFORE.replace(
        "SPECS = {\n", f'SPECS = {{\n    ("{arch}", "x"): "{path}",\n'
    )


@pytest.mark.parametrize(
    "after, expected",
    [
        (with_entry("NewForCausalLM"), set()),
        (with_entry("DeepseekV4ForCausalLMDSpark"), {"deepseek_v41"}),
        # Kimi-K3.1's draft is one Muse-Spark registers
        (with_entry("DFlash2DraftModel"), {"kimi_k31", "muse_spark"}),
        (with_entry("NewForCausalLM", "sgl_amd_mono.ergo.new:SPEC"), {"ergo"}),
        (BEFORE.replace("ergo.spec", "ergo.new"), {"ergo"}),
        (BEFORE.replace("ergo.tlx", "ergo.new"), {"ergo"}),
    ],
)
def test_an_entry_runs_the_models_that_use_it(tmp_path, after, expected):
    assert set(scope_of(tmp_path, after)) == (expected or {"common"})


@pytest.mark.parametrize(
    "extra, change",
    [
        ("X = 1\n", {}),  # more than an entry
        ("", {"patch": None}),  # a large diff
        ("", {"changes": 99}),
        ("", {"sha": "0" * 40}),  # the PR's next push
    ],
)
def test_anything_else_runs_every_model(tmp_path, extra, change):
    models = scope_of(tmp_path, with_entry("NewForCausalLM") + extra, **change)
    assert set(models) == {*scope.PR_MODELS, "common"}


def test_a_model_left_out_of_the_pr_test_is_named(tmp_path):
    models = scope_of(tmp_path, BEFORE.replace("qwen38_a95b_mxfp4", "new"))
    assert models["common"][0].startswith("qwen38_a95b_mxfp4 not in the PR test")


def test_the_registry_reads_as_its_two_tables():
    specs, _ = scope.registry_entries((ROOT / scope.REGISTRY).read_text())
    tables = {"": sgl_amd_mono.SPECS, **sgl_amd_mono.IMPLEMENTATIONS}
    assert specs == {
        (n, *key): path for n, t in tables.items() for key, path in t.items()
    }
    for key, m in scope.MODELS.items():
        assert m["archs"][0] in {arch for _, arch, _ in specs}, key
