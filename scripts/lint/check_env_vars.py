#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-commit lint: enforce sgl-amd-mono's minimal environment-variable policy.

Rules (AGENTS.md & SGLang code-cleanup standards):
1. Do not add new environment variables, kill switches (``SGLANG_DISABLE_*``),
   SKU-specific toggles, or raw ``os.environ`` / ``os.getenv`` reads of
   ``SGLANG_*`` / ``SGL_*`` settings. Decide dispatch from exact ISA, shape,
   and layout, or read SGLang settings through ``sglang.srt.environ.envs`` /
   spec ``Requirements``.
2. Do not mutate ``os.environ`` (``os.environ[k] = ...``, ``setdefault``,
   ``pop``, ``update``, ``clear``) or call ``envs.<NAME>.set(...)`` at runtime
   or import time outside approved helpers in ``common/``.
3. Only the shared hooks in ``ALLOWED_SHARED_READS`` may be read freely across
   ``sgl_amd_mono/``. Existing legacy debt is pinned in
   ``scripts/lint/env_vars_baseline.json`` as a shrink-only ratchet: new sites
   fail lint, and stale entries must be removed when cleaned up.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "sgl_amd_mono"
BASELINE_PATH = Path(__file__).resolve().with_name("env_vars_baseline.json")

# Vendored TLX kernels follow upstream layout (same exclude as .pre-commit-config.yaml).
EXCLUDED_PREFIXES = ("sgl_amd_mono/muse_spark/muse_tlx/kernels/",)

# Approved shared hooks (AGENTS.md): readable across the package without a baseline entry.
ALLOWED_SHARED_READS = frozenset(
    {
        "SGLANG_AMD_MONO_CHECK",
        "SGLANG_AMD_MONO_FAULT_INJECT",
        "SGLANG_AMD_MONO_TIMELINE",
        "SGLANG_AMD_MONO_ROCM_LLVM",
        "FLYDSL_RUNTIME_CACHE_DIR",
    }
)

# Approved common/ runtime env mutations (toolchain/cache/compile-only wrappers).
ALLOWED_COMMON_WRITES: dict[str, frozenset[str]] = {
    "sgl_amd_mono/common/arch.py": frozenset({"LLVM_GFX1250_ANY_XNACK_CODEGEN"}),
    "sgl_amd_mono/common/cache.py": frozenset({"FLYDSL_RUNTIME_CACHE_DIR"}),
    "sgl_amd_mono/common/hip_ext.py": frozenset({"PYTORCH_ROCM_ARCH"}),
    "sgl_amd_mono/common/precompile.py": frozenset({"COMPILE_ONLY"}),
    "sgl_amd_mono/common/rocm_codegen.py": frozenset({"FLYDSL_COMPILE_LLVM_DIR"}),
}

_ENVIRON_MUTATORS = frozenset({"setdefault", "pop", "update", "clear", "popitem"})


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


def _is_os_environ(node: ast.AST, environ_aliases: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in environ_aliases:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _resolve_key(node: ast.AST | None, str_consts: dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in str_consts:
        return str_consts[node.id]
    return "<dynamic>"


def _collect_string_constants(tree: ast.Module) -> dict[str, str]:
    consts: dict[str, str] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            consts[stmt.targets[0].id] = stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            consts[stmt.target.id] = stmt.value.value
    return consts


def _collect_import_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Track ``from os import environ`` and ``from os import getenv`` aliases."""
    environ_aliases: set[str] = set()
    getenv_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "environ":
                    environ_aliases.add(bound)
                elif alias.name == "getenv":
                    getenv_aliases.add(bound)
    return environ_aliases, getenv_aliases


def scan_source(
    source: str, rel: str
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Return ``(reads, writes)`` as lists of ``(lineno, var_name)``."""
    tree = ast.parse(source, filename=rel)
    str_consts = _collect_string_constants(tree)
    environ_aliases, getenv_aliases = _collect_import_aliases(tree)

    reads: list[tuple[int, str]] = []
    writes: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _is_os_environ(
            node.value, environ_aliases
        ):
            key = _resolve_key(node.slice, str_consts)
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                writes.append((node.lineno, key))
            else:
                reads.append((node.lineno, key))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and _is_os_environ(
                func.value, environ_aliases
            ):
                key = (
                    _resolve_key(node.args[0], str_consts) if node.args else "<dynamic>"
                )
                if func.attr in _ENVIRON_MUTATORS:
                    writes.append((node.lineno, key))
                elif func.attr == "get":
                    reads.append((node.lineno, key))
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
            ) or (isinstance(func, ast.Name) and func.id in getenv_aliases):
                key = (
                    _resolve_key(node.args[0], str_consts) if node.args else "<dynamic>"
                )
                reads.append((node.lineno, key))
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "set"
                and isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "envs"
            ):
                writes.append((node.lineno, f"envs.{func.value.attr}"))
        elif isinstance(node, ast.For):
            # Catch loops like ``for f, v in ((envs.SGLANG_X, True),): f.set(v)``.
            loop_vars = {t.id for t in ast.walk(node.target) if isinstance(t, ast.Name)}
            calls_set = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "set"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in loop_vars
                for stmt in node.body
                for sub in ast.walk(stmt)
            )
            if calls_set:
                for sub in ast.walk(node.iter):
                    if (
                        isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "envs"
                    ):
                        writes.append((sub.lineno, f"envs.{sub.attr}"))
        elif isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and _is_os_environ(
                    comp, environ_aliases
                ):
                    reads.append((node.lineno, _resolve_key(node.left, str_consts)))

    return reads, writes


def scan_repo(
    pkg_dir: Path = PKG_DIR, repo_root: Path = REPO_ROOT
) -> tuple[dict[str, dict[str, list[int]]], dict[str, dict[str, list[int]]]]:
    """Scan ``pkg_dir`` for non-approved env reads and writes.

    Returns ``(reads, writes)`` where each maps ``rel_path -> {var_name: [linenos]}``.
    """
    reads: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    writes: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for rel, path in _iter_python_files(pkg_dir, repo_root):
        file_reads, file_writes = scan_source(path.read_text(encoding="utf-8"), rel)
        for lineno, var in file_reads:
            if var in ALLOWED_SHARED_READS:
                continue
            reads[rel][var].append(lineno)
        allowed_w = ALLOWED_COMMON_WRITES.get(rel, frozenset())
        for lineno, var in file_writes:
            if var in allowed_w:
                continue
            writes[rel][var].append(lineno)

    return reads, writes


def check_against_baseline(
    pkg_dir: Path = PKG_DIR,
    repo_root: Path = REPO_ROOT,
    baseline_path: Path = BASELINE_PATH,
) -> list[str]:
    """Compare current repo findings against ``baseline_path`` and return error lines."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_reads: dict[str, list[str]] = baseline.get("reads", {})
    base_writes: dict[str, list[str]] = baseline.get("writes", {})

    found_reads, found_writes = scan_repo(pkg_dir, repo_root)
    errors: list[str] = []

    for rel, var_map in sorted(found_reads.items()):
        allowed = set(base_reads.get(rel, ()))
        for var, linenos in sorted(var_map.items()):
            if var not in allowed:
                lines = ",".join(str(n) for n in sorted(set(linenos)))
                errors.append(
                    f"NEW ENV READ  {rel}:{lines} -> {var!r} "
                    "(do not add new env switches or raw os.environ SGLANG_* reads; "
                    "see AGENTS.md#environment-variables)"
                )

    for rel, var_map in sorted(found_writes.items()):
        allowed = set(base_writes.get(rel, ()))
        for var, linenos in sorted(var_map.items()):
            if var not in allowed:
                lines = ",".join(str(n) for n in sorted(set(linenos)))
                errors.append(
                    f"NEW ENV WRITE {rel}:{lines} -> {var!r} "
                    "(do not mutate os.environ or envs.* at runtime/import time; "
                    "see AGENTS.md#environment-variables)"
                )

    for kind, base_map, found_map in (
        ("reads", base_reads, found_reads),
        ("writes", base_writes, found_writes),
    ):
        for rel, vars_list in sorted(base_map.items()):
            current = set(found_map.get(rel, ()))
            for var in vars_list:
                if var not in current:
                    errors.append(
                        f"STALE BASELINE ({kind}) {rel} -> {var!r} "
                        f"(remove from {baseline_path.name} now that it is cleaned up)"
                    )

    return errors


def dump_baseline(
    pkg_dir: Path = PKG_DIR, repo_root: Path = REPO_ROOT
) -> dict[str, dict[str, list[str]]]:
    found_reads, found_writes = scan_repo(pkg_dir, repo_root)
    return {
        "reads": {rel: sorted(var_map) for rel, var_map in sorted(found_reads.items())},
        "writes": {
            rel: sorted(var_map) for rel, var_map in sorted(found_writes.items())
        },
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
        print("Environment-variable policy check failed:")
        for err in errors:
            print(f"  {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
