# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/lint/check_env_vars.py and scripts/lint/check_repo_hygiene.py."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    path = REPO_ROOT / "scripts" / "lint" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_env_vars = _load("check_env_vars")
check_repo_hygiene = _load("check_repo_hygiene")


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestCheckEnvVars(unittest.TestCase):
    def _run(self, files: dict[str, str], baseline: dict) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, content in files.items():
                _write(root, rel, content)
            base_path = _write(root, "baseline.json", json.dumps(baseline))
            return check_env_vars.check_against_baseline(
                pkg_dir=root / "sgl_amd_mono",
                repo_root=root,
                baseline_path=base_path,
            )

    def test_allows_shared_hooks_and_rejects_new_env_reads(self):
        errors = self._run(
            {
                "sgl_amd_mono/foo/spec.py": (
                    "import os\n"
                    'ok = os.environ.get("SGLANG_AMD_MONO_CHECK") == "1"\n'
                    'bad1 = os.environ.get("SGLANG_DISABLE_FOO")\n'
                    'bad2 = os.getenv("SGLANG_AMD_MONO_NEW_KNOB")\n'
                    'bad3 = "SGL_LEGACY" in os.environ\n'
                ),
            },
            {"reads": {}, "writes": {}},
        )
        self.assertEqual(len(errors), 3)
        joined = "\n".join(errors)
        self.assertNotIn("SGLANG_AMD_MONO_CHECK", joined)
        self.assertIn("SGLANG_DISABLE_FOO", joined)
        self.assertIn("SGLANG_AMD_MONO_NEW_KNOB", joined)
        self.assertIn("SGL_LEGACY", joined)

    def test_rejects_runtime_env_mutations_including_envs_set(self):
        errors = self._run(
            {
                "sgl_amd_mono/foo/settings.py": (
                    "import os\n"
                    'os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"] = "NONE"\n'
                    'os.environ.setdefault("SGLANG_FOO", "1")\n'
                    "envs.SGLANG_USE_AITER.set(True)\n"
                    "for var, val in ((envs.SGLANG_SPEC_TP_SYNC, 'rng'),):\n"
                    "    var.set(val)\n"
                ),
            },
            {"reads": {}, "writes": {}},
        )
        self.assertEqual(len(errors), 4)
        joined = "\n".join(errors)
        self.assertIn("ROCM_QUICK_REDUCE_QUANTIZATION", joined)
        self.assertIn("SGLANG_FOO", joined)
        self.assertIn("envs.SGLANG_USE_AITER", joined)
        self.assertIn("envs.SGLANG_SPEC_TP_SYNC", joined)

    def test_detects_from_os_import_aliases_and_constant_keys(self):
        errors = self._run(
            {
                "sgl_amd_mono/foo/bar.py": (
                    "from os import environ as env, getenv\n"
                    'FLAG = "SGLANG_AMD_MONO_SECRET_TOGGLE"\n'
                    "x = env.get(FLAG)\n"
                    'y = getenv("SGLANG_BAR")\n'
                ),
            },
            {"reads": {}, "writes": {}},
        )
        self.assertEqual(len(errors), 2)
        joined = "\n".join(errors)
        self.assertIn("SGLANG_AMD_MONO_SECRET_TOGGLE", joined)
        self.assertIn("SGLANG_BAR", joined)

    def test_baseline_ratchet_permits_legacy_and_rejects_stale_entries(self):
        src = {
            "sgl_amd_mono/foo/bar.py": 'import os\nx = os.environ.get("SGLANG_AMD_MONO_OLD")\n'
        }
        self.assertEqual(
            self._run(
                src,
                {
                    "reads": {"sgl_amd_mono/foo/bar.py": ["SGLANG_AMD_MONO_OLD"]},
                    "writes": {},
                },
            ),
            [],
        )
        stale = self._run(
            {"sgl_amd_mono/foo/bar.py": "x = 1\n"},
            {
                "reads": {"sgl_amd_mono/foo/bar.py": ["SGLANG_AMD_MONO_OLD"]},
                "writes": {},
            },
        )
        self.assertEqual(len(stale), 1)
        self.assertIn("STALE BASELINE", stale[0])

    def test_repo_passes_env_var_policy(self):
        self.assertEqual(check_env_vars.check_against_baseline(), [])


class TestCheckRepoHygiene(unittest.TestCase):
    def _run(
        self,
        files: dict[str, str],
        *,
        pyproject: str = '[project]\nname = "sgl-amd-mono"\ndependencies = []\n',
        baseline: dict | None = None,
    ) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, content in files.items():
                _write(root, rel, content)
            pp = _write(root, "pyproject.toml", pyproject)
            base_path = _write(root, "baseline.json", json.dumps(baseline or {}))
            return check_repo_hygiene.check_against_baseline(
                pkg_dir=root / "sgl_amd_mono",
                repo_root=root,
                pyproject_path=pp,
                baseline_path=base_path,
            )

    def test_rejects_pyproject_dependencies(self):
        errors = self._run(
            {"sgl_amd_mono/a.py": "# SPDX-License-Identifier: Apache-2.0\nx = 1\n"},
            pyproject='[project]\nname = "sgl-amd-mono"\ndependencies = ["flydsl>=0.5.0"]\n',
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("PYPROJECT_DEPS", errors[0])

    def test_rejects_cross_isa_imports_and_substring_isa(self):
        errors = self._run(
            {
                "sgl_amd_mono/m/gfx950/k.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    "from sgl_amd_mono.common.arch import GFX1250\n"
                    'bad = "gfx95" in isa\n'
                ),
                "sgl_amd_mono/m/gfx1250/k.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    "import sgl_amd_mono.m.gfx950.k\n"
                ),
            }
        )
        joined = "\n".join(errors)
        self.assertIn("NEW ISA_ISOLATION sgl_amd_mono/m/gfx950/k.py", joined)
        self.assertIn("NEW ISA_ISOLATION sgl_amd_mono/m/gfx1250/k.py", joined)
        self.assertIn("NEW SUBSTRING_ISA sgl_amd_mono/m/gfx950/k.py", joined)

    def test_rejects_silent_except_dead_docstring_and_missing_spdx(self):
        errors = self._run(
            {
                "sgl_amd_mono/m/a.py": (
                    "class Foo:\n"
                    '    """Doc 1."""\n'
                    '    """Dead duplicate doc."""\n'
                    "    def bar(self):\n"
                    "        try:\n"
                    "            return 1\n"
                    "        except Exception:\n"
                    "            return None\n"
                ),
            }
        )
        joined = "\n".join(errors)
        self.assertIn("NEW MISSING_SPDX", joined)
        self.assertIn("NEW DEAD_STRING_STMT", joined)
        self.assertIn("NEW SILENT_BROAD_EXCEPT", joined)

    def test_allows_normal_docstring_and_attr_docstring_and_flags_stale_baseline(self):
        clean = {
            "sgl_amd_mono/m/ok.py": (
                "# SPDX-License-Identifier: Apache-2.0\n"
                '"""Module doc."""\n'
                "class Ok:\n"
                '    """Class doc."""\n'
                "    x: int = 1\n"
                '    """Attribute doc."""\n'
            )
        }
        self.assertEqual(self._run(clean), [])
        stale = self._run(clean, baseline={"missing_spdx": {"sgl_amd_mono/m/ok.py": 1}})
        self.assertEqual(len(stale), 1)
        self.assertIn("STALE BASELINE", stale[0])

    def test_rejects_non_empty_subpackage_init_and_allows_root_init(self):
        errors = self._run(
            {
                "sgl_amd_mono/__init__.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    '"""Root plugin entrypoint."""\n'
                    "SPECS = {}\n"
                ),
                "sgl_amd_mono/ok/__init__.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    '"""Clean subpackage docstring."""\n'
                ),
                "sgl_amd_mono/bad/__init__.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    '"""Subpackage with constants."""\n'
                    "HF_CONFIG = {}\n"
                ),
                "sgl_amd_mono/bad_import/__init__.py": (
                    "# SPDX-License-Identifier: Apache-2.0\nfrom . import helper\n"
                ),
            }
        )
        self.assertEqual(len(errors), 2)
        joined = "\n".join(errors)
        self.assertNotIn("sgl_amd_mono/__init__.py", joined)
        self.assertNotIn("sgl_amd_mono/ok/__init__.py", joined)
        self.assertIn("NEW NON_EMPTY_INIT sgl_amd_mono/bad/__init__.py", joined)
        self.assertIn("NEW NON_EMPTY_INIT sgl_amd_mono/bad_import/__init__.py", joined)

    def test_rejects_heavy_config_imports_and_flydsl_kernels_outside_isa(self):
        errors = self._run(
            {
                "sgl_amd_mono/m/config.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    "import torch\n"
                    "HF_CONFIG = {}\n"
                ),
                "sgl_amd_mono/m/k.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    "import flydsl.compiler as flyc\n"
                    "@flyc.kernel(name='bad')\n"
                    "def bad_kernel():\n"
                    "    pass\n"
                ),
                "sgl_amd_mono/m/gfx950/config.py": (
                    "# SPDX-License-Identifier: Apache-2.0\nHIDDEN = 4096\n"
                ),
                "sgl_amd_mono/m/gfx950/k.py": (
                    "# SPDX-License-Identifier: Apache-2.0\n"
                    "import flydsl.compiler as flyc\n"
                    "@flyc.kernel(name='ok')\n"
                    "def ok_kernel():\n"
                    "    pass\n"
                ),
            }
        )
        self.assertEqual(len(errors), 2)
        joined = "\n".join(errors)
        self.assertIn("NEW HEAVY_CONFIG_IMPORT sgl_amd_mono/m/config.py", joined)
        self.assertIn("NEW FLYDSL_KERNEL_OUTSIDE_ISA sgl_amd_mono/m/k.py", joined)
        self.assertNotIn("sgl_amd_mono/m/gfx950/", joined)

    def test_repo_passes_hygiene_check(self):
        self.assertEqual(check_repo_hygiene.check_against_baseline(), [])


if __name__ == "__main__":
    unittest.main()
