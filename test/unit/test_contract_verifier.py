# SPDX-License-Identifier: Apache-2.0
"""Contract verifier must catch broken SGLang imports, fallbacks, and class-attribute drift."""

from __future__ import annotations

from pathlib import Path

import test_contract


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_auto_verifies_imports_without_sglang_reads_and_ignores_locals(tmp_path):
    """Direct imports must resolve against module-level exports, never function locals."""
    sglang_root = tmp_path / "sglang"
    _write(
        sglang_root,
        "srt/mod.py",
        "EXPORTED = 1\ndef helper():\n    local_only = 2\n    return local_only\n",
    )
    _write(sglang_root, "srt/sub/__init__.py", "")
    _write(sglang_root, "srt/sub/leaf.py", "def f(): pass\n")

    plugin = _write(
        tmp_path,
        "plugin.py",
        "from sglang.srt.mod import EXPORTED, helper, local_only, missing\n"
        "from sglang.srt.sub import leaf\n"
        "import sglang.srt.ghost\n",
    )
    errors = test_contract.check_sglang_imports(plugin, root=sglang_root)
    joined = "\n".join(errors)
    assert len(errors) == 3
    assert "EXPORTED" not in joined
    assert "helper" not in joined
    assert "leaf" not in joined
    assert "local_only" in joined
    assert "missing" in joined
    assert "sglang.srt.ghost" in joined


def test_handles_version_fallback_try_except_nested_fallbacks_and_lazy_exports(
    tmp_path,
):
    """Version-fallback try/except blocks (including nested ones) pass when any branch resolves."""
    sglang_root = tmp_path / "sglang"
    _write(
        sglang_root,
        "old/spec.py",
        '_LAZY_EXPORTS = {"Spec": (".impl", "Spec")}\ndef __getattr__(name): ...\n',
    )

    plugin_ok = _write(
        tmp_path,
        "ok.py",
        "try:\n"
        "    from sglang.new.spec import Spec\n"
        "except ModuleNotFoundError:\n"
        "    from sglang.old.spec import Spec\n",
    )
    assert test_contract.check_sglang_imports(plugin_ok, root=sglang_root) == []

    plugin_nested = _write(
        tmp_path,
        "nested.py",
        "try:\n"
        "    from sglang.v3.spec import Spec\n"
        "except ImportError:\n"
        "    try:\n"
        "        from sglang.v2.spec import Spec\n"
        "    except ImportError:\n"
        "        from sglang.old.spec import Spec\n",
    )
    assert test_contract.check_sglang_imports(plugin_nested, root=sglang_root) == []

    plugin_bad = _write(
        tmp_path,
        "bad.py",
        "try:\n"
        "    from sglang.new.spec import Ghost\n"
        "except ModuleNotFoundError:\n"
        "    from sglang.old.spec import Ghost\n",
    )
    errors = test_contract.check_sglang_imports(plugin_bad, root=sglang_root)
    assert len(errors) == 1
    assert "all import branches failed" in errors[0]


def test_try_blocks_without_fallback_imports_and_sibling_clauses_are_still_checked(
    tmp_path,
):
    """except ImportError without fallback imports and try else/finally/other handlers must not hide broken imports."""
    sglang_root = tmp_path / "sglang"
    _write(sglang_root, "srt/ok.py", "X = 1\n")

    plugin = _write(
        tmp_path,
        "traps.py",
        "def probe():\n"
        "    try:\n"
        "        from sglang.srt.ok import MISSING_PROBE\n"
        "    except ImportError:\n"
        "        return\n"
        "\n"
        "try:\n"
        "    from sglang.srt.ok import X\n"
        "except ImportError:\n"
        "    from sglang.srt.ok import X\n"
        "except RuntimeError:\n"
        "    from sglang.srt.ghost_handler import H\n"
        "else:\n"
        "    from sglang.srt.ghost_else import E\n"
        "finally:\n"
        "    from sglang.srt.ghost_finally import F\n",
    )
    errors = test_contract.check_sglang_imports(plugin, root=sglang_root)
    joined = "\n".join(errors)
    assert len(errors) == 4, errors
    assert "MISSING_PROBE" in joined
    assert "ghost_handler" in joined
    assert "ghost_else" in joined
    assert "ghost_finally" in joined


def test_class_scoped_attribute_pin_handles_tuple_unpacking_and_catches_wrong_owner(
    tmp_path,
):
    """Class.attr pins must see tuple-unpacked self attributes and reject attributes on another class."""
    sglang_root = tmp_path / "sglang"
    _write(
        sglang_root,
        "srt/logits.py",
        "class Other:\n"
        "    vocab_size: int = 10\n"
        "class LogitsProcessor:\n"
        "    def __init__(self):\n"
        "        self.temperature, self.top_p = 1.0, 0.9\n",
    )
    plugin = _write(
        tmp_path,
        "reads.py",
        'SGLANG_READS = {"srt/logits.py": ("LogitsProcessor.temperature", "LogitsProcessor.top_p", "LogitsProcessor.vocab_size")}\n',
    )
    missing = test_contract.check_declared_reads(plugin, root=sglang_root)
    assert missing == ["srt/logits.py: LogitsProcessor.vocab_size"]
