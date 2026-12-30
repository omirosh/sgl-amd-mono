#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-commit lint enforcing sgl-amd-mono packaging, layout, ISA, and code hygiene.

Rules live in ``check_pyproject`` / ``scan_file`` (see ``_RULE_HELP``). Legacy
violations are pinned in ``scripts/lint/hygiene_baseline.json`` as a shrink-only
ratchet: new violations fail lint, and stale entries must be removed.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "sgl_amd_mono"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
BASELINE_PATH = Path(__file__).resolve().with_name("hygiene_baseline.json")

EXCLUDED_PREFIXES = ("sgl_amd_mono/muse_spark/muse_tlx/kernels/",)
SUBSTRING_ISA_LITERALS = frozenset({"gfx95", "gfx12", "gfx94", "gfx90"})
HEAVY_CONFIG_IMPORTS = frozenset({"torch", "flydsl", "aiter", "triton", "sglang"})
ISA_DIRS = frozenset({"gfx950", "gfx1250"})


def _is_excluded(rel: str) -> bool:
    return any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES)


def _iter_python_files(pkg_dir: Path, repo_root: Path) -> list[tuple[str, Path]]:
    files = []
    for path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(repo_root).as_posix()
        if _is_excluded(rel):
            continue
        files.append((rel, path))
    return files


def check_pyproject(pyproject_path: Path = PYPROJECT_PATH) -> list[str]:
    """Ensure ``[project].dependencies`` in ``pyproject.toml`` is empty."""
    text = pyproject_path.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        deps = data.get("project", {}).get("dependencies", [])
    else:  # pragma: no cover - Python 3.10 fallback
        match = re.search(r"(?ms)^\[project\].*?^dependencies\s*=\s*(\[[^\]]*\])", text)
        deps = ast.literal_eval(match.group(1)) if match else []
    if deps:
        return [
            f"PYPROJECT_DEPS {pyproject_path.name}: dependencies={deps!r} must be [] "
            "(torch, aiter, and flydsl come from SGLang's ROCm image; see AGENTS.md)"
        ]
    return []


def _is_silent_body(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, ast.Pass):
        return True
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    ):
        return True
    if isinstance(stmt, ast.Return) and (
        stmt.value is None
        or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
    ):
        return True
    return False


def scan_file(source: str, rel: str) -> dict[str, list[int]]:
    """Return ``rule -> [linenos]`` for a single source file."""
    findings: dict[str, list[int]] = defaultdict(list)

    first_lines = source.splitlines()[:3]
    if not any("SPDX-License-Identifier:" in ln for ln in first_lines):
        findings["missing_spdx"].append(1)

    tree = ast.parse(source, filename=rel)
    parts = Path(rel).parts

    if Path(rel).name == "__init__.py" and rel != "sgl_amd_mono/__init__.py":
        for idx, stmt in enumerate(tree.body):
            is_docstring = (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
            if not is_docstring:
                findings["non_empty_init"].append(stmt.lineno)
                break

    if Path(rel).name == "config.py":
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(
                    alias.name.split(".")[0] in HEAVY_CONFIG_IMPORTS
                    for alias in node.names
                ):
                    findings["heavy_config_import"].append(node.lineno)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in HEAVY_CONFIG_IMPORTS:
                    findings["heavy_config_import"].append(node.lineno)

    in_isa_or_common = (len(parts) >= 2 and parts[1] == "common") or bool(
        ISA_DIRS & set(parts)
    )
    if not in_isa_or_common:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    target = (
                        decorator.func if isinstance(decorator, ast.Call) else decorator
                    )
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "kernel"
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "flyc"
                    ):
                        findings["flydsl_kernel_outside_isa"].append(node.lineno)

    if "gfx950" in parts or "gfx1250" in parts:
        other_dir = "gfx1250" if "gfx950" in parts else "gfx950"
        other_const = "GFX1250" if "gfx950" in parts else "GFX950"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if other_dir in mod.split(".") or any(
                    a.name == other_const or other_dir in a.name.split(".")
                    for a in node.names
                ):
                    findings["isa_isolation"].append(node.lineno)
            elif isinstance(node, ast.Import):
                if any(other_dir in a.name.split(".") for a in node.names):
                    findings["isa_isolation"].append(node.lineno)

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in SUBSTRING_ISA_LITERALS
        ):
            findings["substring_isa"].append(node.lineno)
        elif isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in ("Exception", "BaseException")
            )
            if is_broad and _is_silent_body(node.body):
                findings["silent_broad_except"].append(node.lineno)
        elif isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            for idx, stmt in enumerate(node.body):
                if (
                    idx > 0
                    and isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                    and not isinstance(node.body[idx - 1], (ast.Assign, ast.AnnAssign))
                ):
                    findings["dead_string_stmt"].append(stmt.lineno)

    return findings


def scan_repo(
    pkg_dir: Path = PKG_DIR, repo_root: Path = REPO_ROOT
) -> dict[str, dict[str, list[int]]]:
    """Return ``rule -> {rel_path: [linenos]}`` across ``pkg_dir``."""
    results: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for rel, path in _iter_python_files(pkg_dir, repo_root):
        for rule, linenos in scan_file(path.read_text(encoding="utf-8"), rel).items():
            if linenos:
                results[rule][rel] = sorted(set(linenos))
    return results


_RULE_HELP = {
    "missing_spdx": "add `# SPDX-License-Identifier: Apache-2.0` at the top of the file",
    "isa_isolation": "do not import gfx1250/GFX1250 from gfx950/ or vice versa (AGENTS.md)",
    "substring_isa": "use exact ISA checks (`== 'gfx950'`, `== 'gfx1250'`), not substrings",
    "silent_broad_except": "do not swallow errors in broad `except Exception: pass/return None`",
    "dead_string_stmt": "remove duplicate docstring or stray string-literal statement",
    "non_empty_init": (
        "keep non-root `__init__.py` SPDX + docstring only; put constants/helpers "
        "in `config.py` or a submodule"
    ),
    "heavy_config_import": (
        "keep `config.py` pure Python (no torch/flydsl/aiter/triton/sglang imports)"
    ),
    "flydsl_kernel_outside_isa": (
        "place `@flyc.kernel` definitions under `<model>/<isa>/` (`gfx950/` or `gfx1250/`)"
    ),
}


def check_against_baseline(
    pkg_dir: Path = PKG_DIR,
    repo_root: Path = REPO_ROOT,
    pyproject_path: Path = PYPROJECT_PATH,
    baseline_path: Path = BASELINE_PATH,
) -> list[str]:
    """Run all checks and compare file-level debt against ``baseline_path``."""
    errors = check_pyproject(pyproject_path)
    baseline: dict[str, dict[str, int]] = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )
    found = scan_repo(pkg_dir, repo_root)

    for rule, file_map in sorted(found.items()):
        allowed_counts = baseline.get(rule, {})
        help_msg = _RULE_HELP[rule]
        for rel, linenos in sorted(file_map.items()):
            budget = allowed_counts.get(rel, 0)
            if len(linenos) > budget:
                lines = ",".join(str(n) for n in linenos)
                errors.append(
                    f"NEW {rule.upper()} {rel}:{lines} "
                    f"(found {len(linenos)}, baseline allows {budget}; {help_msg})"
                )

    for rule, allowed_counts in sorted(baseline.items()):
        current_map = found.get(rule, {})
        for rel, budget in sorted(allowed_counts.items()):
            actual = len(current_map.get(rel, ()))
            if actual < budget:
                errors.append(
                    f"STALE BASELINE ({rule}) {rel}: baseline={budget}, actual={actual} "
                    f"(shrink or remove in {baseline_path.name})"
                )

    return errors


def dump_baseline(
    pkg_dir: Path = PKG_DIR, repo_root: Path = REPO_ROOT
) -> dict[str, dict[str, int]]:
    found = scan_repo(pkg_dir, repo_root)
    return {
        rule: {rel: len(lines) for rel, lines in sorted(file_map.items())}
        for rule, file_map in sorted(found.items())
    }


def main(argv: list[str]) -> int:
    if argv == ["--dump-baseline"]:
        print(json.dumps(dump_baseline(), indent=2, sort_keys=True))
        return 0
    if argv:
        print(f"Usage: {Path(__file__).name} [--dump-baseline]", file=sys.stderr)
        return 2

    errors = check_against_baseline()
    if errors:
        print("Repository hygiene check failed:")
        for err in errors:
            print(f"  {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
