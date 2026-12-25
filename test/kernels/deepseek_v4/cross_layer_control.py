# SPDX-License-Identifier: Apache-2.0
"""The negative control of the cross-layer launch's check (``check_cross_layer.py --neg nowait``):
the launch built without the one wait that crosses the layers -- the next layer's front groups do
not wait for boundary A's output, which this layer's down tasks write. The comparison against the
two launches it stands in for must fail on it; a comparison that passes cannot see that error.

A test's build: the package builds and serves no such launch, and no key asks for one. The groups
come from the package's own group makers, with boundary A's writer left outside the launch as the
next layer's groups see it; the family is the control's own, never the served launches' state."""

import dataclasses

from sgl_amd_mono.deepseek_v4 import span_host
from sgl_amd_mono.deepseek_v4.gfx950.t1 import assembler
from sgl_amd_mono.deepseek_v4.gfx950.t1 import cross_layer_binders as XB
from sgl_amd_mono.deepseek_v4.gfx950.t1 import cross_layer_groups as XL
from sgl_amd_mono.deepseek_v4.gfx950.t1 import cross_layer_host as XH
from sgl_amd_mono.deepseek_v4.gfx950.t1 import layer_host as LH
from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

NAME = "nowait"
# a family of its own, by the span its hosts name it by: one short of the served launches'
SPAN = (XL.CROSS_SPAN[0], XL.CROSS_SPAN[1] - 1)
_BUILT: dict = {}


def groups(key) -> list:
    """``cross_layer_groups.cross_groups`` with the hand-off of A.x left out: its give has no
    reader, and the next layer's groups keep boundary A's writer under a name outside the launch
    (their optional needs on it are dropped: no wait for A.x)."""
    post = XL._span_groups(XL.post_key(key), "post@1")
    nkey = XL.next_key(key)
    pre = XL._span_groups(nkey, (LA.SEG["frontA"], LA.SPANS["pre@1"][1]))
    names = tuple(g.name for g in pre)
    out = []
    for g in post:
        if g.name == "down":
            g = XL._x_down_a(g)
            gives = tuple(
                dataclasses.replace(gv, readers=()) if gv.name == "A.x" else gv
                for gv in g.gives
            )
            g = dataclasses.replace(g, gives=gives)
        out.append(g)
    out.append(XL.variant_group())
    return out + [XL._next_group(g, names, nkey, "bnda") for g in pre]


def family_layout(key) -> dict:
    """The control family's layout from its four variants' groups, as
    ``cross_layer_groups.cross_family_layout`` lays the served family out."""
    lists = [groups(k) for k in XL.cross_family_keys(key)]
    allg = [g for gs in lists for g in gs]
    once = {}
    for g in allg:
        if g.name not in once or g.peer_bytes > once[g.name].peer_bytes:
            once[g.name] = g
    return {
        "peer": LA.peer_table(list(once.values())),
        "persist": LA.persist_table(allg),
        "scratch": LA.scratch_table(allg),
    }


def build(key, timeline: bool = False):
    """The control's launch for ``key`` (a ``CrossKey``), one a key and timeline flag a process."""
    k = (key, bool(timeline))
    if k not in _BUILT:
        gs = groups(key)
        _BUILT[k] = assembler.assemble(
            gs,
            key,
            XL.cross_placement(gs),
            family=XL.cross_family(SPAN),
            timeline=timeline,
            tp=key.tp,
            rows=key.rows,
            layout=family_layout(key),
            stem="post_pre_" + NAME,
        )
    return _BUILT[k]


class _Key(XH._XKey):
    span = SPAN


def host(key):
    """The control's host for a glue key that asks for the cross-layer launch, as
    ``cross_layer_host.build`` makes the served launch's: the same binders, its own family."""
    _, plan, runtime = span_host.assembler_of(XH.__package__)
    LH._register()
    xkey = XH.cross_key(key)

    def build_span(key1, span, timeline=False):
        return build(xkey, timeline=timeline)

    return span_host.SpanHost(
        _Key(key), build_span=build_span, LA=plan, LR=runtime, binders=XB.binders()
    )
