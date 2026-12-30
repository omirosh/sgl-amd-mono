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


def scope_of(tmp_path, after, *, run_speed=False, run_all=False, **change):
    """The scope of a PR whose only change turns the registry into ``after``."""
    diff = difflib.unified_diff(BEFORE.split("\n"), after.split("\n"), lineterm="")
    patch, data = list(diff)[2:], after.encode()
    file = {
        "filename": scope.REGISTRY,
        "sha": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
        "changes": sum(line[0] in "+-" for line in patch),
        "patch": "\n".join(patch),
    }
    (tmp_path / scope.REGISTRY).parent.mkdir(exist_ok=True)
    (tmp_path / scope.REGISTRY).write_bytes(data)
    return scope.models_for(
        [{**file, **change}], tmp_path, run_speed=run_speed, run_all=run_all
    )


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
def test_anything_else_runs_canaries_by_default_and_all_with_flag(
    tmp_path, extra, change
):
    models = scope_of(tmp_path, with_entry("NewForCausalLM") + extra, **change)
    assert set(models) == {*scope.CANARY_MODELS, "common"}
    all_models = scope_of(
        tmp_path, with_entry("NewForCausalLM") + extra, run_all=True, **change
    )
    assert set(all_models) == {*scope.PR_MODELS, "common"}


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


@pytest.mark.parametrize(
    "path, expected",
    [
        ("test/unit/test_ergo_forward_drift.py", None),
        ("test/unit/test_kimi_k31_spec.py", None),
        ("test/kernels/test_ergo_kernels.py", "ergo"),
        ("test/kernels/glm53/time_layers.py", "glm53"),
        ("test/e2e/test_ergo_server.py", "ergo"),
        ("sgl_amd_mono/ergo/spec.py", "ergo"),
    ],
)
def test_package_of_excludes_unit_tests(path, expected):
    assert scope.package_of(path) == expected


def test_unit_test_only_pr_runs_common_only(tmp_path):
    files = [
        {"filename": "test/unit/test_ergo_forward_drift.py"},
        {"filename": "test/unit/test_kimi_k31_forward_drift.py"},
    ]
    models = scope.models_for(files, tmp_path)
    assert set(models) == {"common"}
    assert models["common"] == ("only unit tests changed", False, False)


def test_gpu_test_only_pr_still_runs_its_model(tmp_path):
    files = [{"filename": "test/kernels/test_ergo_kernels.py"}]
    models = scope.models_for(files, tmp_path)
    assert set(models) == {"ergo"}
    assert models["ergo"][1:] == (False, False)


def test_shared_path_uses_canary_gate_and_keeps_touched_model(tmp_path):
    files = [
        {"filename": "sgl_amd_mono/common/cache.py"},
        {"filename": "sgl_amd_mono/ergo/spec.py"},
    ]
    models = scope.models_for(files, tmp_path, run_speed=False, run_all=False)
    assert set(models) == {*scope.CANARY_MODELS, "ergo", "common"}
    # Explicitly touched model keeps server-accuracy; canaries skip it.
    assert models["ergo"][1:] == (False, True)
    for k in scope.CANARY_MODELS:
        assert models[k][1:] == (False, False)

    all_models = scope.models_for(files, tmp_path, run_speed=True, run_all=True)
    assert set(all_models) == {*scope.PR_MODELS, "common"}
    assert all_models["ergo"][1:] == (True, True)
    assert all_models["deepseek_v41"][1:] == (True, False)


def test_shared_path_plus_unit_test_runs_only_canaries(tmp_path):
    files = [
        {"filename": "sgl_amd_mono/common/cache.py"},
        {"filename": "test/unit/test_ergo_forward_drift.py"},
    ]
    models = scope.models_for(files, tmp_path, run_speed=False, run_all=False)
    assert set(models) == {*scope.CANARY_MODELS, "common"}


def test_broad_refactor_over_max_packages_uses_canary_subset(tmp_path):
    # Four non-canary packages -> deterministic 2-model subset by default.
    files = [
        {"filename": "sgl_amd_mono/ergo/spec.py"},
        {"filename": "sgl_amd_mono/kimi_k31/spec.py"},
        {"filename": "sgl_amd_mono/minimax_m31/spec.py"},
        {"filename": "sgl_amd_mono/muse_spark/spec.py"},
    ]
    models = scope.models_for(files, tmp_path, run_speed=False, run_all=False)
    assert set(models) == {"common", "ergo", "kimi_k31"}
    assert models["ergo"][1:] == (False, False)

    # When canaries are among the touched packages, prefer them.
    files_with_canaries = [
        *files,
        {"filename": "sgl_amd_mono/deepseek_v41/spec.py"},
        {"filename": "sgl_amd_mono/glm53/spec.py"},
    ]
    models_c = scope.models_for(files_with_canaries, tmp_path)
    assert set(models_c) == {"common", *scope.CANARY_MODELS}

    # run_all expands to all touched PR models.
    all_touched = scope.models_for(files, tmp_path, run_all=True)
    assert set(all_touched) == {
        "common",
        "ergo",
        "kimi_k31",
        "minimax_m31",
        "muse_spark",
    }


def test_server_speed_gated_on_perf_title_or_flag(tmp_path):
    files = [{"filename": "sgl_amd_mono/ergo/spec.py"}]
    no_speed = scope.models_for(files, tmp_path, run_speed=False)
    assert no_speed["ergo"][1:] == (False, True)
    assert "server-speed" not in scope.checks_for("ergo", "pr", *no_speed["ergo"][1:])

    with_speed = scope.models_for(files, tmp_path, run_speed=True)
    assert with_speed["ergo"][1:] == (True, True)
    assert "server-speed" in scope.checks_for("ergo", "pr", *with_speed["ergo"][1:])


def test_nightly_includes_one_sided_server_speed():
    assert "server-speed" in scope.checks_for("deepseek_v41", "nightly")
    assert "server-speed" not in scope.checks_for("common", "nightly")
