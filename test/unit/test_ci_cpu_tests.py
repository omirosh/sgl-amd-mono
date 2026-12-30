# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/cpu_tests.py: targeted merge-base re-runs for unit-tests (CPU)."""

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import cpu_tests


def _touch(root: Path, *rels: str) -> None:
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# test\n")


def test_base_targets_maps_functions_classes_and_collection_errors(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    _touch(
        pr,
        "test/unit/test_a.py",
        "test/unit/test_b.py",
        "test/unit/test_c.py",
        "test/unit/test_new.py",
    )
    _touch(base, "test/unit/test_a.py", "test/unit/test_b.py", "test/unit/test_c.py")

    targets = cpu_tests.base_targets_for(
        pr,
        base,
        [
            "test.unit.test_a::test_fn[x]",
            "test.unit.test_b.TestSuite::test_method",
            "test/unit/test_c.py",
            "test.unit.test_new::test_added",
        ],
    )
    assert targets == [
        "test/unit/test_a.py",
        "test/unit/test_b.py",
        "test/unit/test_c.py",
    ]


def test_base_targets_empty_when_only_new_files_fail(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    _touch(pr, "test/unit/test_brand_new.py")
    base.mkdir()

    assert (
        cpu_tests.base_targets_for(pr, base, ["test.unit.test_brand_new::test_one"])
        == []
    )


def test_base_targets_falls_back_to_full_suite_for_unmappable_id(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    _touch(pr, "test/unit/test_a.py")
    _touch(base, "test/unit/test_a.py")

    assert cpu_tests.base_targets_for(
        pr, base, ["test.unit.test_a::test_ok", "unknown.plugin::error"]
    ) == ["test/unit"]


def test_main_skips_base_when_only_gpu_failures(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        return {
            "rc": 1,
            "passed": 100,
            "failed": 1,
            "skipped": 0,
            "failed_msgs": {"test.unit.test_gpu::test_x": "No module named 'aiter'"},
            "gpu_only": {"test.unit.test_gpu::test_x"},
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 0
    assert calls == [(pr, None)]


def test_main_reruns_only_failing_files_on_base(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    _touch(pr, "test/unit/test_known.py", "test/unit/test_new.py")
    _touch(base, "test/unit/test_known.py")

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        if src == pr:
            return {
                "rc": 1,
                "passed": 100,
                "failed": 2,
                "skipped": 0,
                "failed_msgs": {
                    "test.unit.test_known::test_old": "AssertionError: boom",
                    "test.unit.test_new::test_added": "AssertionError: new",
                },
                "gpu_only": set(),
            }
        return {
            "rc": 1,
            "passed": 10,
            "failed": 1,
            "skipped": 0,
            "failed_msgs": {
                "test.unit.test_known::test_old": "AssertionError: boom",
            },
            "gpu_only": set(),
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 1
    assert calls == [(pr, None), (base, ["test/unit/test_known.py"])]


def test_main_passes_when_targeted_base_matches_all_failures(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    _touch(pr, "test/unit/test_known.py")
    _touch(base, "test/unit/test_known.py")

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        return {
            "rc": 1,
            "passed": 50,
            "failed": 1,
            "skipped": 0,
            "failed_msgs": {"test.unit.test_known::test_old": "AssertionError: boom"},
            "gpu_only": set(),
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 0
    assert calls == [(pr, None), (base, ["test/unit/test_known.py"])]


def test_main_skips_base_when_pr_aborted(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        return {
            "rc": 3,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "failed_msgs": {},
            "gpu_only": set(),
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 1
    assert calls == [(pr, None)]
