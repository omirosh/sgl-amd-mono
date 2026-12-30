# SPDX-License-Identifier: Apache-2.0
"""Self-tests for Tier 2 static contract checking (ty + ServerArgsView)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PYPROJECT = REPO / "pyproject.toml"


def _sglang_python_root() -> Path:
    import sglang

    return Path(sglang.__file__).resolve().parent.parent


def test_ty_src_include_paths_exist() -> None:
    cfg = tomllib.loads(PYPROJECT.read_text())
    includes = cfg.get("tool", {}).get("ty", {}).get("src", {}).get("include", [])
    assert includes, "pyproject.toml must declare [tool.ty.src].include"
    missing = [rel for rel in includes if not (REPO / rel).exists()]
    assert not missing, f"[tool.ty.src].include has missing paths: {missing}"


def test_ty_catches_sglang_contract_breaks(tmp_path: Path) -> None:
    ty = shutil.which("ty")
    if ty is None:
        pytest.skip("ty is not installed in this environment")

    probe = tmp_path / "broken_contract.py"
    probe.write_text(
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "from sglang.kernels.plugin_kernels.amd.spec import Feature, register\n"
        "from sglang.srt.environ import envs\n"
        "if TYPE_CHECKING:\n"
        "    from sgl_amd_mono.common.sglang_types import ServerArgsView\n\n"
        "def check(cfg: ServerArgsView) -> None:\n"
        "    _ok = cfg.tp_size\n"
        "    _bad_arg = cfg.nonexistent_sglang_server_arg\n"
        "    _bad_env = envs.SGLANG_NONEXISTENT_CONTRACT_VAR.get()\n"
        "    _bad_feat = Feature.NONEXISTENT_CONTRACT_FEATURE\n"
        "    register(backend='amd', architecture='X', path='m:S', bad_kwarg=1)\n"
    )
    res = subprocess.run(
        [
            ty,
            "check",
            "--python",
            sys.executable,
            "--extra-search-path",
            str(REPO),
            "--extra-search-path",
            str(_sglang_python_root()),
            str(probe),
        ],
        capture_output=True,
        text=True,
    )
    out = res.stdout + "\n" + res.stderr
    assert res.returncode != 0, f"ty failed to catch synthetic contract breaks:\n{out}"
    for expected in (
        "nonexistent_sglang_server_arg",
        "SGLANG_NONEXISTENT_CONTRACT_VAR",
        "NONEXISTENT_CONTRACT_FEATURE",
        "bad_kwarg",
    ):
        assert expected in out, f"ty missed synthetic break {expected!r}:\n{out}"
