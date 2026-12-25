# SPDX-License-Identifier: Apache-2.0
"""The span hosts of one request a step for the glue (``layer_launch.host_build``): the template's assembler
(``assembler.build_span``) with the groups and binders the group modules register
(``span_host.SpanHost``). A span whose groups or binders are not all here raises
NotImplementedError, and its layers keep SGLang's forward (the build log says which).

A group module may export ``fit(groups) -> groups``: the needs of its groups matched to the
producers that run in one launch (a need on a group outside the span dropped -- its data comes
from an earlier launch --, a need on an upstream group inside it added). The span's group list
goes through every group module's ``fit`` in ``GROUP_MODULES`` order before the assembler places it, the
family layout's variants likewise (``pre_boundary.fit``, ``post_groups.fit``)."""

from __future__ import annotations

from sgl_amd_mono.deepseek_v4 import span_host

# the group modules: each ``register()``s its groups (span_plan.register) and its binders
# (span_host.register_binder)
GROUP_MODULES = (
    "pre_boundary",
    "pre_front",
    "pre_compressor",
    "post_groups",
    # binders for post's groups that post's module does not register (post's own win)
    "post_binders",
)
_REGISTERED: list = []
# this template also builds the cross-layer launch (a ``post`` key with ``next_pre``: the layer's post and the next
# layer's pre in one launch, ``cross_layer_host.py``); the glue asks only a template that says so. Every such launch
# carries the cross-rank variant check in the launch itself (the group ``cross_layer_groups.VARIANT``): no key and no
# environment variable builds one without it.
NEXT_PRE = True


def _register() -> None:
    span_host.register_groups(__package__, GROUP_MODULES, _REGISTERED)


def build(key):
    if getattr(key, "next_pre", False):
        from . import cross_layer_host

        return cross_layer_host.build(key)
    layer, LA, LR = span_host.assembler_of(__package__)
    lo, hi = key.span
    for seg in ("index", "attn"):
        if lo <= LA.SEG[seg] <= hi:
            # SGLang's indexer and sparse attention run between a layer's pre and post launches
            raise NotImplementedError(
                f"the t1 template has no launch over the {seg} segment ({key.preset})"
            )
    _register()
    return span_host.SpanHost(key, build_span=fitted(layer, LA), LA=LA, LR=LR)


def fitted(layer, LA):
    """``layer.build_span`` with the registered modules' ``fit`` (span_host.fitted)."""
    return span_host.fitted(layer, LA, span_host.group_fits(__package__, _REGISTERED))
