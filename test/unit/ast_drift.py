# SPDX-License-Identifier: Apache-2.0
"""Normalized-AST source digests for SGLang forward-drift tests.

Hashes each function or method AST with docstrings, comments, formatting, and
line numbers stripped using a serializer that produces identical output across
Python 3.10-3.14 without importing SGLang runtime modules.
"""

from __future__ import annotations

import ast
import hashlib
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path


def _sglang_root() -> Path:
    spec = find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("sglang is not installed")
    return Path(spec.origin).resolve().parent


def _strip_docstrings(node: ast.AST) -> ast.AST:
    for scope in ast.walk(node):
        if isinstance(
            scope, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                scope.body
                and isinstance(scope.body[0], ast.Expr)
                and isinstance(scope.body[0].value, ast.Constant)
                and isinstance(scope.body[0].value.value, str)
            ):
                scope.body = scope.body[1:]
    return node


def _serialize(node: object) -> str:
    # Omit None/[] explicitly so Python 3.13+'s ast.dump(show_empty=False) does not shift hashes.
    if isinstance(node, ast.AST):
        parts = [
            f"{field}={_serialize(value)}"
            for field, value in ast.iter_fields(node)
            if value is not None and value != []
        ]
        return f"{type(node).__name__}({', '.join(parts)})"
    if isinstance(node, list):
        return "[" + ", ".join(_serialize(item) for item in node) + "]"
    return repr(node)


def _parse_definitions(source: str) -> tuple[dict[str, str], frozenset[str]]:
    digests: dict[str, str] = {}
    duplicates: set[str] = set()
    for node in ast.parse(source).body:
        members = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for member in members:
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                full_name = prefix + member.name
                if full_name in digests:
                    duplicates.add(full_name)
                    continue
                serialized = _serialize(_strip_docstrings(member))
                digests[full_name] = hashlib.sha256(
                    serialized.encode("utf-8")
                ).hexdigest()[:16]
    return digests, frozenset(duplicates)


def definitions_from_source(source: str) -> dict[str, str]:
    """Return ``{name: digest}`` for every top-level function and class method."""
    digests, _ = _parse_definitions(source)
    return digests


@lru_cache(maxsize=None)
def _file_definitions(root: Path, file: str) -> tuple[dict[str, str], frozenset[str]]:
    return _parse_definitions((root / file).read_text(encoding="utf-8"))


def ast_digest(file: str, name: str, *, root: Path | None = None) -> str:
    """Normalized-AST SHA-256 prefix (16 hex chars) of ``name`` in ``sglang/<file>``."""
    digests, duplicates = _file_definitions(
        _sglang_root() if root is None else root, file
    )
    if name in duplicates:
        raise ValueError(f"{file} has multiple definitions named {name!r}")
    if name not in digests:
        raise KeyError(f"{file} has no definition {name!r}")
    return digests[name]
