# SPDX-License-Identifier: Apache-2.0
"""AST guard verifying SGLang's ROCm MLA prepare handles non-DSA ``_mono_pre``."""

from __future__ import annotations

import ast
import functools
import inspect
import logging
import textwrap

import torch

logger = logging.getLogger(__name__)

SGLANG_READS = {
    "srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": (
        "forward_absorb_rocm_prepare",
        '"_mono_pre"',
    ),
    "srt/models/deepseek_v2.py": (
        "indexer",
        "q_lora_rank",
        "use_dsa",
    ),
}

_MLA_SKIP_LOGGED: set[object] = set()


def _is_self_attr(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == attr
    )


def _is_indexer_presence_check(node: ast.AST) -> bool:
    if _is_self_attr(node, "indexer"):
        return True
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], (ast.Is, ast.IsNot))
        and _is_self_attr(node.left, "indexer")
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    )


def _test_guards_indexer(test: ast.AST, *, has_indexer_attr: bool) -> bool:
    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.And):
            return any(
                _test_guards_indexer(value, has_indexer_attr=has_indexer_attr)
                for value in test.values
            )
        return all(
            _test_guards_indexer(value, has_indexer_attr=has_indexer_attr)
            for value in test.values
        )
    if _is_self_attr(test, "use_dsa"):
        return True
    if not has_indexer_attr:
        return False
    if _is_self_attr(test, "indexer"):
        return True
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and _is_self_attr(test.left, "indexer")
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


def _test_is_safe(test: ast.AST, *, guarded: bool, has_indexer_attr: bool) -> bool:
    if guarded:
        return True
    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.And):
            cur_guarded = guarded
            for value in test.values:
                if not _test_is_safe(
                    value,
                    guarded=cur_guarded,
                    has_indexer_attr=has_indexer_attr,
                ):
                    return False
                if _test_guards_indexer(value, has_indexer_attr=has_indexer_attr):
                    cur_guarded = True
            return True
        return all(
            _test_is_safe(value, guarded=guarded, has_indexer_attr=has_indexer_attr)
            for value in test.values
        )
    if has_indexer_attr and _is_indexer_presence_check(test):
        return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _test_is_safe(
            test.operand, guarded=guarded, has_indexer_attr=has_indexer_attr
        )
    return not any(_is_indexer_ref(sub) for sub in ast.walk(test))


def _is_indexer_ref(node: ast.AST) -> bool:
    return _is_self_attr(node, "indexer") or (
        isinstance(node, ast.Constant) and node.value == "indexer"
    )


def _is_pre_present_atom(node: ast.AST, pre_names: set[str]) -> bool:
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.IsNot)
        and isinstance(node.left, ast.Name)
        and node.left.id in pre_names
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    )


def _is_q_lora_rank_present(node: ast.AST) -> bool:
    if _is_self_attr(node, "q_lora_rank"):
        return True
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.IsNot)
        and _is_self_attr(node.left, "q_lora_rank")
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    )


def _tests_pre_present(test: ast.AST, pre_names: set[str]) -> bool:
    if isinstance(test, ast.BoolOp):
        return any(_tests_pre_present(value, pre_names) for value in test.values)
    return _is_pre_present_atom(test, pre_names)


def _outer_pre_test_is_safe(test: ast.AST, pre_names: set[str]) -> bool:
    if isinstance(test, ast.BoolOp):
        if not isinstance(test.op, ast.And):
            return False
        return all(_outer_pre_test_is_safe(value, pre_names) for value in test.values)
    return _is_pre_present_atom(test, pre_names) or _is_q_lora_rank_present(test)


def _is_unconditional_mono_pre_read(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and _is_self_attr(node.func.value, "__dict__")
        and len(node.args) in (1, 2)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "_mono_pre"
        and (
            len(node.args) == 1
            or (isinstance(node.args[1], ast.Constant) and node.args[1].value is None)
        )
    )


def _rebinds_any(node: ast.AST, names: set[str]) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Name)
            and isinstance(sub.ctx, (ast.Store, ast.Del))
            and sub.id in names
        ):
            return True
        if isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name in names:
            return True
        if isinstance(sub, ast.MatchMapping) and sub.rest in names:
            return True
        if isinstance(sub, ast.ExceptHandler) and sub.name in names:
            return True
        if (
            isinstance(sub, ast.alias)
            and (sub.asname or sub.name.split(".")[0]) in names
        ):
            return True
        if (
            isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and sub.name in names
        ):
            return True
    return False


_FORBIDDEN_META = frozenset(
    {
        "getattr",
        "hasattr",
        "setattr",
        "delattr",
        "vars",
        "exec",
        "eval",
        "globals",
        "locals",
        "builtins",
        "__builtins__",
    }
)
_GUARD_ATTRS = frozenset({"use_dsa", "indexer", "q_lora_rank", "_mono_pre"})


def _aliases_self(node: ast.AST, *, allow_call_arg: bool) -> bool:
    for parent in ast.walk(node):
        for child in ast.iter_child_nodes(parent):
            if not (isinstance(child, ast.Name) and child.id == "self"):
                continue
            if isinstance(parent, ast.Attribute) and parent.value is child:
                continue
            if (
                allow_call_arg
                and isinstance(parent, ast.Call)
                and isinstance(parent.func, ast.Name)
                and child in parent.args
            ):
                continue
            if (
                allow_call_arg
                and isinstance(parent, ast.keyword)
                and parent.value is child
            ):
                # Verified by _mutates_self_or_handoff rejecting any non-Name call with keyword self.
                continue
            return True
    return False


def _uses_pre_unsafely(node: ast.AST, pre_names: set[str]) -> bool:
    call_funcs = {sub.func for sub in ast.walk(node) if isinstance(sub, ast.Call)}
    for parent in ast.walk(node):
        for child in ast.iter_child_nodes(parent):
            if not (isinstance(child, ast.Name) and child.id in pre_names):
                continue
            if (
                isinstance(parent, ast.Subscript)
                and parent.value is child
                and isinstance(parent.ctx, ast.Load)
            ):
                continue
            if (
                isinstance(parent, ast.Attribute)
                and parent.value is child
                and parent.attr == "get"
                and isinstance(parent.ctx, ast.Load)
                and parent in call_funcs
            ):
                continue
            if (
                isinstance(parent, ast.Compare)
                and parent.left is child
                and len(parent.ops) == 1
                and isinstance(parent.ops[0], (ast.Is, ast.IsNot))
                and isinstance(parent.comparators[0], ast.Constant)
                and parent.comparators[0].value is None
            ):
                continue
            return True
    return False


def _mutates_self_or_handoff(
    node: ast.AST, *, allow_self_call_arg: bool, pre_names: set[str]
) -> bool:
    if _aliases_self(node, allow_call_arg=allow_self_call_arg):
        return True
    if pre_names and _uses_pre_unsafely(node, pre_names):
        return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.Lambda):
            return True
        if (
            allow_self_call_arg
            and isinstance(sub, ast.Call)
            and not isinstance(sub.func, ast.Name)
            and any(
                isinstance(kw.value, ast.Name) and kw.value.id == "self"
                for kw in sub.keywords
            )
        ):
            return True
        if _is_self_attr(sub, "_mono_pre"):
            return True
        if isinstance(sub, ast.Constant) and sub.value == "_mono_pre":
            return True
        if isinstance(sub, ast.Name) and sub.id in _FORBIDDEN_META:
            return True
        if isinstance(sub, ast.Attribute) and (
            sub.attr in _FORBIDDEN_META
            or (sub.attr.startswith("__") and sub.attr.endswith("__"))
        ):
            return True
        if isinstance(sub, ast.ImportFrom) and (
            sub.module in _FORBIDDEN_META
            or any(
                part in _FORBIDDEN_META
                for alias in sub.names
                for part in (alias.name, alias.asname or "")
            )
        ):
            return True
        if isinstance(sub, ast.Import) and any(
            alias.name.split(".")[0] in _FORBIDDEN_META
            or (alias.asname or "") in _FORBIDDEN_META
            for alias in sub.names
        ):
            return True
        if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            if sub.attr in _GUARD_ATTRS or (
                isinstance(sub.value, ast.Name) and sub.value.id == "self"
            ):
                return True
    return False


def _node_guards_self_indexer(
    node: ast.AST, *, guarded: bool, has_indexer_attr: bool
) -> bool:
    if isinstance(node, ast.If):
        if not _test_is_safe(
            node.test, guarded=guarded, has_indexer_attr=has_indexer_attr
        ):
            return False
        body_guarded = guarded or _test_guards_indexer(
            node.test, has_indexer_attr=has_indexer_attr
        )
        return all(
            _node_guards_self_indexer(
                stmt, guarded=body_guarded, has_indexer_attr=has_indexer_attr
            )
            for stmt in node.body
        ) and all(
            _node_guards_self_indexer(
                stmt, guarded=guarded, has_indexer_attr=has_indexer_attr
            )
            for stmt in node.orelse
        )
    if not guarded and _is_indexer_ref(node):
        return False
    return all(
        _node_guards_self_indexer(
            child, guarded=guarded, has_indexer_attr=has_indexer_attr
        )
        for child in ast.iter_child_nodes(node)
    )


# Scope: inspects direct self.indexer references along fn's top-level _mono_pre
# path only (does not trace helper methods); mismatches keep SGLang's path.
@functools.lru_cache(maxsize=32)
def _fn_guards_mono_pre_non_dsa_cached(fn, *, has_indexer_attr: bool = False) -> bool:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return False
    if not tree.body or not isinstance(
        tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        return False
    fn_def = tree.body[0]
    pos_args = fn_def.args.posonlyargs + fn_def.args.args
    if not pos_args or pos_args[0].arg != "self":
        return False
    pre_names: set[str] = set()
    found_branch = False
    for stmt in fn_def.body:
        if _rebinds_any(stmt, {"self"}):
            return False
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and _is_unconditional_mono_pre_read(stmt.value)
        ):
            if pre_names:
                return False
            pre_names.add(stmt.targets[0].id)
            continue
        if pre_names and _rebinds_any(stmt, pre_names):
            return False
        if (
            pre_names
            and isinstance(stmt, ast.If)
            and _tests_pre_present(stmt.test, pre_names)
        ):
            if found_branch:
                return False
            found_branch = True
            # Restrict the outer _mono_pre test to pre / q_lora_rank checks so
            # non-DSA layers cannot skip the handoff and fall through to orelse.
            if not _outer_pre_test_is_safe(stmt.test, pre_names):
                return False
            if any(
                _mutates_self_or_handoff(
                    inner, allow_self_call_arg=False, pre_names=pre_names
                )
                for inner in stmt.body
            ):
                return False
            if not all(
                _node_guards_self_indexer(
                    inner,
                    guarded=False,
                    has_indexer_attr=has_indexer_attr,
                )
                for inner in stmt.body
            ):
                return False
        else:
            if _mutates_self_or_handoff(
                stmt, allow_self_call_arg=found_branch, pre_names=pre_names
            ):
                return False
            if found_branch and any(_is_indexer_ref(sub) for sub in ast.walk(stmt)):
                return False
            if not _node_guards_self_indexer(
                stmt, guarded=False, has_indexer_attr=has_indexer_attr
            ):
                return False
    return found_branch


def fn_guards_mono_pre_non_dsa(fn, *, has_indexer_attr: bool = False) -> bool:
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__"):
        return False
    return _fn_guards_mono_pre_non_dsa_cached(fn, has_indexer_attr=has_indexer_attr)


def _resolve_mla_prepare(attn):
    fn = getattr(attn, "forward_absorb_rocm_prepare", None)
    if fn is None:
        return None
    return getattr(fn, "__func__", fn)


def log_mla_skip_once(*, key: object, msg: str) -> None:
    if key in _MLA_SKIP_LOGGED:
        return
    _MLA_SKIP_LOGGED.add(key)
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_rank() != 0
    ):
        return
    logger.info(msg)


def mono_pre_supports_non_dsa(attn) -> bool:
    fn = _resolve_mla_prepare(attn)
    if fn is not None and fn_guards_mono_pre_non_dsa(
        fn, has_indexer_attr=hasattr(attn, "indexer")
    ):
        return True
    log_key = fn if inspect.isfunction(fn) else type(fn)
    log_mla_skip_once(
        key=("non_dsa_guard", log_key),
        msg=(
            "monokernel: skipping non-DSA MLA front: SGLang forward_absorb_rocm_prepare "
            "does not guard non-DSA _mono_pre against self.indexer (needs sglang#53130)"
        ),
    )
    return False
