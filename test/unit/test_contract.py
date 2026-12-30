# SPDX-License-Identifier: Apache-2.0
"""Verify every SGLang import and SGLANG_READS contract on CPU without importing SGLang.

Runs two static AST checks against the installed SGLang source tree:
``test_every_sglang_import_resolves`` checks direct ``sglang.*`` imports against
SGLang's module tree and module-level exports (including ``try/except
ImportError`` version fallbacks); ``test_sglang_provides_what_the_plugin_reads``
checks explicit ``SGLANG_READS`` entries (``C.attr``, ``f(p)``, ``C.f(p)``,
``"x"``, and ``"new.py|old.py"`` paths).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import pytest

import sgl_amd_mono

# Inspect SGLang's source without importing SGLang and its runtime dependencies.
ROOT = Path(find_spec("sglang").origin).resolve().parent
PACKAGE = Path(sgl_amd_mono.__file__).resolve().parent

_LAZY_EXPORT_MAPS = frozenset({"_LAZY_EXPORTS", "_LAZY_IMPORTS", "_EXPORTS"})


@lru_cache(maxsize=None)
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _iter_assign_targets(target: ast.expr) -> Iterator[ast.expr]:
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _iter_assign_targets(element)
    elif isinstance(target, ast.Starred):
        yield from _iter_assign_targets(target.value)
    else:
        yield target


def _files(pattern: str, root: Path = ROOT) -> list[Path]:
    """Return the first existing file alternative named by a ``SGLANG_READS`` key."""
    for alternative in pattern.split("|"):
        files = sorted(root.glob(alternative))
        if files:
            return files
    return []


def _resolve_module_file(module_name: str, root: Path = ROOT) -> Path | None:
    """Resolve ``sglang[.a.b]`` to ``<root>/a/b.py`` or ``<root>/a/b/__init__.py``."""
    if module_name != "sglang" and not module_name.startswith("sglang."):
        return None
    subpath = (
        module_name[len("sglang.") :].replace(".", "/")
        if module_name.startswith("sglang.")
        else ""
    )
    candidates = (
        (root / f"{subpath}.py", root / subpath / "__init__.py")
        if subpath
        else (root / "__init__.py",)
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=None)
def _module_exports(path: Path) -> tuple[frozenset[str], bool]:
    """Return module-level exported names of ``path`` and whether exports are dynamic.

    Collects module-scope definitions, assignments, imports, ``__all__``, and
    explicit lazy-export maps without descending into function locals.
    """
    tree = _tree(path)
    names: set[str] = set()
    has_star = False
    has_getattr = False
    has_lazy_map = False

    def collect_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal has_star, has_getattr, has_lazy_map
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                    has_getattr = True
                    for child in ast.walk(node):
                        if isinstance(child, ast.Constant) and isinstance(
                            child.value, str
                        ):
                            names.add(child.value)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for raw_target in targets:
                    for target in _iter_assign_targets(raw_target):
                        if isinstance(target, ast.Name):
                            names.add(target.id)
                            if (
                                target.id in _LAZY_EXPORT_MAPS or target.id == "__all__"
                            ) and node.value is not None:
                                if target.id in _LAZY_EXPORT_MAPS:
                                    has_lazy_map = True
                                for child in ast.walk(node.value):
                                    if isinstance(child, ast.Constant) and isinstance(
                                        child.value, str
                                    ):
                                        names.add(child.value)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    names.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        has_star = True
                    else:
                        names.add(alias.asname or alias.name)
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For)):
                for attr in ("body", "orelse", "finalbody"):
                    branch_stmts = getattr(node, attr, None)
                    if isinstance(branch_stmts, list):
                        collect_stmts(branch_stmts)
                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        collect_stmts(handler.body)

    collect_stmts(tree.body)
    # __getattr__ without an explicit lazy-export map resolves names dynamically.
    is_dynamic = has_star or (has_getattr and not has_lazy_map)
    return frozenset(names), is_dynamic


def _is_import_error_handler(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name):
        return handler.type.id in ("ImportError", "ModuleNotFoundError")
    if isinstance(handler.type, ast.Tuple):
        return any(
            isinstance(element, ast.Name)
            and element.id in ("ImportError", "ModuleNotFoundError")
            for element in handler.type.elts
        )
    return False


def _sglang_import_nodes(stmts: list[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    found: list[ast.Import | ast.ImportFrom] = []
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Import) and any(
                alias.name == "sglang" or alias.name.startswith("sglang.")
                for alias in node.names
            ):
                found.append(node)
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and (
                    node.module == "sglang" or (node.module or "").startswith("sglang.")
                )
            ):
                found.append(node)
    return found


def _check_import_node(node: ast.Import | ast.ImportFrom, root: Path) -> list[str]:
    errors: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "sglang" or alias.name.startswith("sglang."):
                if _resolve_module_file(alias.name, root) is None:
                    errors.append(f"missing module {alias.name!r}")
    elif (
        isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module is not None
        and (node.module == "sglang" or node.module.startswith("sglang."))
    ):
        module_name = node.module
        module_file = _resolve_module_file(module_name, root)
        if module_file is None:
            return [f"missing module {module_name!r}"]
        exports, is_dynamic = _module_exports(module_file)
        for alias in node.names:
            if alias.name == "*":
                continue
            if _resolve_module_file(f"{module_name}.{alias.name}", root) is not None:
                continue
            if alias.name not in exports and not is_dynamic:
                errors.append(f"{module_name} does not export {alias.name!r}")
    return errors


def check_sglang_imports(path: Path, root: Path = ROOT) -> list[str]:
    """Verify every ``sglang`` import in ``path`` resolves under ``root``."""
    tree = _tree(path)

    def walk_stmts(stmts: list[ast.stmt]) -> list[str]:
        errors: list[str] = []
        for node in stmts:
            if isinstance(node, ast.Try):
                import_handlers = [
                    handler
                    for handler in node.handlers
                    if _is_import_error_handler(handler)
                ]
                other_handlers = [
                    handler
                    for handler in node.handlers
                    if not _is_import_error_handler(handler)
                ]
                fallback_handlers = [
                    handler
                    for handler in import_handlers
                    if _sglang_import_nodes(handler.body)
                ]
                if fallback_handlers and _sglang_import_nodes(node.body):
                    try_errors = walk_stmts(node.body)
                    if try_errors:
                        fallback_errors = [
                            walk_stmts(handler.body) for handler in fallback_handlers
                        ]
                        if all(fallback_errors):
                            errors.append(
                                f"line {node.lineno}: all import branches failed "
                                f"(try: {try_errors}; fallback: {fallback_errors})"
                            )
                    for handler in import_handlers:
                        if handler not in fallback_handlers:
                            errors.extend(walk_stmts(handler.body))
                else:
                    errors.extend(walk_stmts(node.body))
                    for handler in import_handlers:
                        errors.extend(walk_stmts(handler.body))
                for handler in other_handlers:
                    errors.extend(walk_stmts(handler.body))
                errors.extend(walk_stmts(node.orelse))
                errors.extend(walk_stmts(node.finalbody))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for err in _check_import_node(node, root):
                    errors.append(f"line {node.lineno}: {err}")
            else:
                for attr in ("body", "orelse", "finalbody"):
                    branch_stmts = getattr(node, attr, None)
                    if isinstance(branch_stmts, list):
                        errors.extend(walk_stmts(branch_stmts))
        return errors

    return walk_stmts(tree.body)


@lru_cache(maxsize=None)
def _provided(path: Path) -> frozenset[str]:
    """Return every symbol, class-scoped ``C.attr``, param ``f(p)``/``C.f(p)``,
    and string literal ``"x"`` provided by ``path``."""
    names: set[str] = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if not isinstance(node, ast.ClassDef):
                params = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                names.update(f"{node.name}({param.arg})" for param in params)
            else:
                cls_name = node.name
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(f"{cls_name}.{member.name}")
                        params = (
                            member.args.posonlyargs
                            + member.args.args
                            + member.args.kwonlyargs
                        )
                        names.update(
                            f"{cls_name}.{member.name}({param.arg})" for param in params
                        )
                        for child in ast.walk(member):
                            if isinstance(
                                child, (ast.Assign, ast.AnnAssign, ast.AugAssign)
                            ):
                                targets = (
                                    child.targets
                                    if isinstance(child, ast.Assign)
                                    else [child.target]
                                )
                                for raw_target in targets:
                                    for target in _iter_assign_targets(raw_target):
                                        if (
                                            isinstance(target, ast.Attribute)
                                            and isinstance(target.value, ast.Name)
                                            and target.value.id in ("self", "cls")
                                        ):
                                            names.add(f"{cls_name}.{target.attr}")
                    elif isinstance(member, (ast.Assign, ast.AnnAssign)):
                        targets = (
                            member.targets
                            if isinstance(member, ast.Assign)
                            else [member.target]
                        )
                        for raw_target in targets:
                            for target in _iter_assign_targets(raw_target):
                                if isinstance(target, ast.Name):
                                    names.add(f"{cls_name}.{target.id}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for raw_target in targets:
                for child in ast.walk(raw_target):
                    if isinstance(child, ast.Name):
                        names.add(child.id)
                    elif isinstance(child, ast.Attribute):
                        names.add(child.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(
                (alias.asname or alias.name).split(".")[0] for alias in node.names
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(f'"{node.value}"')
    return frozenset(names)


def _declared(path: Path) -> dict:
    """Return the module's ``SGLANG_READS`` dict, or ``{}`` without one."""
    for node in _tree(path).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SGLANG_READS"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def check_declared_reads(path: Path, root: Path = ROOT) -> list[str]:
    """Verify every entry in ``path``'s ``SGLANG_READS`` exists under ``root``."""
    missing: list[str] = []
    for pattern, names in _declared(path).items():
        files = _files(pattern, root)
        if not files:
            missing.append(f"no file matches {pattern}")
            continue
        provided = frozenset().union(*map(_provided, files))
        missing.extend(f"{pattern}: {name}" for name in names if name not in provided)
    return missing


def _iter_package_files() -> list[Path]:
    return [
        path
        for path in sorted(PACKAGE.rglob("*.py"))
        if "__pycache__" not in path.parts
    ]


IMPORTERS = [
    path for path in _iter_package_files() if _sglang_import_nodes(_tree(path).body)
]
READERS = [path for path in _iter_package_files() if _declared(path)]


def _id(path: Path) -> str:
    return str(path.relative_to(PACKAGE.parent))


@pytest.mark.parametrize("path", IMPORTERS, ids=_id)
def test_every_sglang_import_resolves(path: Path):
    errors = check_sglang_imports(path)
    assert not errors, (
        f"SGLang import contract failed for {_id(path)}:\n  " + "\n  ".join(errors)
    )


@pytest.mark.parametrize("path", READERS, ids=_id)
def test_sglang_provides_what_the_plugin_reads(path: Path):
    missing = check_declared_reads(path)
    assert not missing, (
        f"SGLang no longer provides what {_id(path)} reads; repair it and its "
        "SGLANG_READS:\n  " + "\n  ".join(missing)
    )
