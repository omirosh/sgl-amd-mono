# SPDX-License-Identifier: Apache-2.0
"""The host of the cross-layer launch at one request a step, for the glue (``layer_launch.host_build``):
``build(key)`` for a span key that says ``next_pre`` (and ``next_ratio``: the next layer's compress ratio, 4 | 128)
-- layer N's ``post`` and layer N + 1's ``pre`` in one launch (``cross_layer_groups.py``), behind
``span_host.SpanHost`` as every other span: built at construction, attached once a process (its own family:
``cross_layer_groups.CROSS_SPAN``), prepared once a layer, run once a step.

``prepare(state, meta)``: the layer's state as for its ``post``, plus the next layer's attention half under
``next.`` and ``meta["next"]``; ``run(preset, handle, ins, pools)``: the ``post``'s ``ins`` plus the next layer's
step inputs and pools under ``next.``; it returns the ``post``'s outputs and the next layer's ``pre`` outputs under
``next.`` (``cross_layer_binders.py``).
"""

from sgl_amd_mono.deepseek_v4 import span_host

from . import cross_layer_binders as XB
from . import cross_layer_groups as XL
from . import layer_host as LH


class _XKey:
    """A span key as ``SpanHost`` and the binders read it, with the cross-layer family's span."""

    span = XL.CROSS_SPAN

    def __init__(self, key):
        self._key = key

    def __getattr__(self, name):
        return getattr(self._key, name)

    def __repr__(self):
        return f"XKey({self._key!r})"


def cross_key(key) -> XL.CrossKey:
    """The launch's build key of a span key (this layer's routing, the next layer's compress ratio)."""
    nxt = int(getattr(key, "next_ratio", 0) or 0)
    if not getattr(key, "next_pre", False) or nxt not in (4, 128):
        raise NotImplementedError(
            f"the cross-layer launch needs next_pre and next_ratio = 4 | 128 (the next layer's compress ratio), got {nxt}"
        )
    if int(key.batch) != 1 or int(getattr(key, "tokens", 7)) != 7:
        raise NotImplementedError(
            "the cross-layer launch is built for batch 1 (7 rows)"
        )
    if getattr(key, "first", False):
        raise NotImplementedError("the cross-layer launch takes a post key")
    return XL.CrossKey(
        batch=1,
        tokens=7,
        tp=int(getattr(key, "tp", 8)),
        hash_route=bool(key.hash_route),
        next_ratio=nxt,
    )


def build(key):
    layer, LA, LR = span_host.assembler_of(__package__)
    LH._register()
    xkey = cross_key(key)

    def build_span(key1, span, timeline=False):
        return XL.build_cross(xkey, timeline=timeline)

    return span_host.SpanHost(
        _XKey(key), build_span=build_span, LA=LA, LR=LR, binders=XB.binders()
    )
