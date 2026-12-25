# SPDX-License-Identifier: Apache-2.0
"""Batch 1's cross-layer launch: layer N's back half (post@1) and layer N + 1's front half (pre@1) in ONE resident
launch (a span key that says ``next_pre``).

    order  60 woa .. 100 down           layer N:     wo_a, wo_b + TP8 sum + boundary B, router, up / gate,
                                                     down + TP8 sum + layer N + 1's boundary A
    order 105 sig                       the cross-rank variant check (one task)
    order 120 n_fronta .. 136 n_frontc  layer N + 1: front A / B, the compressor (its state rows and block tails),
                                                     CSA: front B's step 4 -- pre@1's groups from front A on,
                                                     orders + 100

Every group body is one the ``pre`` and ``post`` launches run: nothing of the arithmetic, its order, the
pool rows or the waits inside a segment changes. What the launch adds is the one dependency that crosses the layers:
the next layer's boundary A reads this layer's FFN sum (written by ``down``) and boundary B's residual / post / comb
(written by ``wob``). That boundary runs in the down tasks: ``down`` is post's down + next boundary A group (its
key's ``next_a``) -- a slice task sums its tile (TP8), keeps the sum in LDS and runs boundary A's slice stage on it;
the row tasks 224 .. 230 run its row stage. No done mark and no reload between the FFN's sum and the boundary. The
only change to the group: its four A.* outputs are stored at device scope (``KM.st`` swapped at trace time, as
pre's boundary A swaps it), since the front groups read A.x in this launch. The next layer's groups are pre@1's from
front A on (the group list of its skip-boundary-A build); they wait for A.x on ``down``'s row tasks as they wait on
boundary A's row tasks in pre@1.

The next layer's groups keep their factories' bodies behind an adapter (``_next_ctx``): in the launch their names
and shared arguments carry the prefix ``n_`` (so that this layer's ``wob`` does not take ``bnda`` for its own layer's
boundary A, and ``ares`` / ``apost`` / ``acomb`` name one tensor each); the bodies see their own names, arguments and
key (the next layer's: its compress ratio).

Placement: resident rotation, chained bases, and the next layer's first group on ``down``'s base: every next-layer
group (256 tasks each) has that base, so the task-u-on-one-CTA relations inside pre@1 (the carries, the weight
stashes, the finishers on the pad CTAs) hold, and the tasks 224 .. 230 of the front groups sit on the CTAs of
boundary A's row tasks.

The launch is its own family (``CROSS_SPAN``: one epoch, scratch and peer buffer for its four variants: this layer's
routing x the next layer's compress ratio); the kernels of ``pre@1`` / ``post@1`` are not touched.

The ranks must launch the same variant at the same launch of the family (the glue pairs the layers rank by rank);
ranks that disagree would sum partials of different layers, silently. ``sig`` (order 105, one task on a CTA that has
no down task) is the assembler's cross-rank variant check as a group: thread 0 stores (variant id, launch tag) into this
rank's slot of every rank's signature region (the group's own peer region, system scope); threads 0 .. tp-1 wait,
under the guard, for their slot of this rank's region to carry the launch's tag and stop the launch on every rank
where the id differs.
"""

import dataclasses
import hashlib
from dataclasses import dataclass

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common import guard as _guard
from sgl_amd_mono.common import sync as _sync
from sgl_amd_mono.common.ops import CM_SYS, load_ptr64, rsrc, sfresh64
from sgl_amd_mono.common.plan import kernel_sources

from ..stages.compat import traced
from . import post_ffn as PF
from . import (  # noqa: F401  (this layer's groups and the down + boundary A group)
    post_groups as KF,
)
from . import pre_boundary as PM
from . import (  # noqa: F401  (the next layer's groups: in this module's source digest)
    pre_compressor as PC,
)
from . import pre_front as PFR  # noqa: F401
from . import span_plan as LA
from . import span_runtime as LR

SOURCES = kernel_sources(__name__)

NP = "n_"  # the next layer's groups and shared arguments in the launch
SHIFT = 100  # their orders: pre@1's 10 .. 39 behind post@1's 60 .. 109
# The family's name and the hosts' span: (60, 135). The launch's orders end at 139 (pre@1's 39 + SHIFT); the name
# stops 4 short of that because the serving logs and their checks know this launch -- the one with the variant
# check -- as "span60_135".
CROSS_SPAN = (LA.SPANS["post@1"][0], LA.SPANS["pre@1"][1] + SHIFT - 4)
VARIANT = "variant"
VARIANT_ORDER = LA.SEG["down"] + 5
VARIANT_BYTES = 256  # a parity half's signature region: tp (id, tag) pairs


@dataclass(frozen=True)
class CrossKey:
    """The cross-layer launch's compile-time constants."""

    batch: int = 1
    tokens: int = 7
    tp: int = 8
    hash_route: bool = False  # this layer routes by the token id (layers 0-2)
    next_ratio: int = 128  # the next layer's compress ratio: 4 (CSA) | 128 (HCA)

    @property
    def rows(self) -> int:
        return self.batch * self.tokens

    def tag(self) -> str:
        return f"b{self.batch}_h{int(self.hash_route)}_n{self.next_ratio}"


def cross_family(span=CROSS_SPAN) -> str:
    """A family's name, by the span its hosts name it by."""
    return f"span{span[0]}_{span[1]}"


def post_key(key) -> LA.BuildKey:
    """The key this layer's post groups are made for (their factory reads the rows and ``next_a``: post's
    down + next boundary A group)."""
    return LA.BuildKey(
        batch=key.batch,
        tokens=key.tokens,
        tp=key.tp,
        ratio=128,
        hash_route=bool(key.hash_route),
        next_a=True,
    )


def next_key(key) -> LA.BuildKey:
    """The next layer's key: what its groups' factories and bodies read (the compress ratio; never the first layer)."""
    return LA.BuildKey(
        batch=key.batch,
        tokens=key.tokens,
        tp=key.tp,
        ratio=int(key.next_ratio),
        hash_route=False,
        first=False,
    )


def cross_family_keys(key) -> list:
    """The four builds that share the family's state."""
    return [
        dataclasses.replace(key, hash_route=h, next_ratio=r)
        for r in (128, 4)
        for h in (False, True)
    ]


def _span_groups(key, span):
    """A span's groups as the ``pre`` and ``post`` launches build them: the registered factories, then every module's ``fit``."""
    from sgl_amd_mono.deepseek_v4 import span_host

    from . import layer_host as LH

    LH._register()
    gs = LA.groups_for(key, span)
    for fit in span_host.group_fits(LH.__package__, LH._REGISTERED):
        gs = fit(gs)
    return gs


# ---------------------------------------------------------------- this layer: down + the next boundary A
# the next layer's A.* out of post's down + boundary A group: its arguments -> the launch's shared ones
DOWN_A_OUT = {
    "nres": NP + "ares",
    "nx": NP + "ax",
    "npost": NP + "apost",
    "ncomb": NP + "acomb",
}


def _xdown_a_body(body, amap):
    """Post's ``down_a_gbody`` as it is, its four boundary outputs stored at device scope (``KM.st`` swapped as
    pre's ``bnda_body`` swaps it: the front groups read A.x in this launch)."""

    def run(c, u):
        prev = PM.swap_st(PM._st_dev)
        try:
            body(dict(c, a={amap[k]: v for k, v in c["a"].items()}), u)
        finally:
            PM.swap_st(prev)

    return run


def _x_down_a(g):
    """``down`` with the next boundary A in it: the A.* it writes under the next layer's shared names, A.x a
    hand-off to the front groups."""
    args, amap = [], {}
    for a in g.args:
        new = (
            LA.Arg(DOWN_A_OUT[a.name], a.ty, shared=True) if a.name in DOWN_A_OUT else a
        )
        amap[new.name] = a.name
        args.append(new)
    assert set(DOWN_A_OUT.values()) <= set(amap), [a.name for a in g.args]
    gives = g.gives + (
        LA.Give(
            "A.x",
            "buffer",
            arg=NP + "ax",
            readers=(NP + "fronta", NP + "compp"),
        ),
    )
    return dataclasses.replace(
        g,
        args=tuple(args),
        body=_xdown_a_body(g.body, amap),
        gives=gives,
        module=__name__,
    )


# ---------------------------------------------------------------- the cross-rank variant check
def variant_id(c) -> int:
    """Trace time: the id the ranks compare (a signed 32-bit hash): the build key, this module's sources (every
    module the launch's bodies come from is imported here), the launch's groups and scratch layout, and the
    timeline build."""
    rt = c["rt"]
    what = (
        repr(c["key"]),
        SOURCES,
        sorted(rt["n"].items()),
        sorted((k, tuple(v)) for k, v in rt["scratch"].items()),
        c.get("tl") is not None,
    )
    v = int(hashlib.sha256(repr(what).encode()).hexdigest()[:8], 16)
    return v - (1 << 32) if v >= (1 << 31) else v


@traced
def variant_check(c):
    """``variant_check`` on the CTA that runs it. Slot [rank] of the peer region ``c["peer_off"]`` in this
    parity's half: (id, tag), stored by that rank into every rank's region; a lane leaves the poll when its own slot
    carries this launch's tag (a tag is never 0 and never an older launch's)."""
    tid, tg, tp = c["tid"], c["tag"], c["tp"]
    kid = variant_id(c)
    # bound before the traced branches (a local object used inside one would become branch state)
    site = _guard.current().next_site()
    fail = _guard.current().fail
    reg = fx.Int64(c["par"]) * fx.Int64(c["half"]) + fx.Int64(c["peer_off"])
    if tid == 0:
        # the ranks' bases from an opaque copy of the table's address (not merged with the launch's own loads of
        # them), every base loaded before the first store
        tbl = sfresh64(c["peers"])
        bases = [load_ptr64(tbl, p) for p in range_constexpr(tp)]
        pair = fx.Vector.from_elements([fx.Int32(kid), tg], fx.Int32)
        for p in range_constexpr(tp):
            bo.buffer_store(
                pair, rsrc(bases[p] + reg), c["rank"] * 2, cache_modifier=CM_SYS
            )
    if tid < tp:
        r = rsrc(sfresh64(c["sym"]) + reg)
        w = tid * 2

        def load_all():
            return fx.Vector(
                bo.buffer_load(r, w, vec_width=2, dtype=T.i32, cache_modifier=CM_SYS)
            )

        v = _sync._spin(load_all, lambda x: x[1] != tg)
        if v[0] != fx.Int32(kid):
            fail(site)


@traced
def variant_gbody(c, u):
    """The variant check: the one task of the group ``sig``."""
    variant_check(c)


def variant_group():
    return LA.Group(
        name=VARIANT,
        order=VARIANT_ORDER,
        n_cta=1,
        lds=None,
        args=(),
        body=variant_gbody,
        peer_bytes=VARIANT_BYTES,
        peer_init="zero",
        module=__name__,
    )


# ---------------------------------------------------------------- the next layer's groups behind an adapter
def _launch_name(n, names, alias):
    """A next-layer body's name of a group -> the group's name in the launch. ``alias``: the group that writes
    boundary A's output. In this launch that is ``down``, whose tasks 224 .. 230 are boundary A's row tasks as in
    ``bnda``; under any other alias ``bnda`` keeps its name, a group outside the launch (the bodies' optional needs
    on it are then dropped, as in a ``pre`` built from front A on)."""
    if n in names:
        return NP + n
    return "down" if (n == "bnda" and alias == "down") else n


class _NextMarks:
    """``rt["marks"]`` by the next layer's own group names."""

    def __init__(self, marks, names, alias):
        self._marks, self._names, self._alias = marks, names, alias

    def __getitem__(self, src):
        return self._marks[_launch_name(src, self._names, self._alias)]


def _next_ctx(c, names, amap, nkey, alias):
    """The launch's context of a next-layer group as the group's own body reads it: its factory's group names (the
    launch's groups of the next layer only), argument names and key."""
    rt = c["rt"]

    def own(n):
        if alias == "down" and n == "down":
            return "bnda"
        return n[len(NP) :] if n.startswith(NP) and n[len(NP) :] in names else None

    grp = rt["group"]
    needs = tuple(
        dataclasses.replace(n, src=own(n.src), implied_by=own(n.implied_by) or "")
        for n in grp.needs
        if own(n.src)
    )
    rt2 = dict(
        rt,
        group=dataclasses.replace(grp, needs=needs),
        n={
            o: rt["n"][_launch_name(o, names, alias)]
            for o in names + (("bnda",) if alias == "down" else ())
            if _launch_name(o, names, alias) in rt["n"]
        },
        marks=_NextMarks(rt["marks"], names, alias),
        dropped=tuple(o for o in map(own, rt.get("dropped", ())) if o),
        implied=tuple(o for o in map(own, rt.get("implied", ())) if o),
    )
    return dict(c, a={amap[k]: v for k, v in c["a"].items()}, rt=rt2, key=nkey)


def _waited_fix(c, names, alias):
    """The runtime notes the producers a body waited on by the names the body used: add the launch's names (the
    assembler checks every declared need against them)."""
    tr = LR.current_trace()
    if tr is None:
        return
    w = tr.waited.get(c["rt"]["group"].name)
    if w:
        w.update(
            _launch_name(s, names, alias) for s in list(w) if s in names or s == "bnda"
        )


def _next_body(body, names, amap, nkey, alias):
    def run(c, u):
        body(_next_ctx(c, names, amap, nkey, alias), u)
        _waited_fix(c, names, alias)

    return run


ARG_MAPS: dict = {}  # the launch's group -> {its factory's argument name: the launch's}: the binders translate by it


def _next_group(g, names, nkey, alias):
    """A next-layer group for the launch: name and shared arguments prefixed, order shifted, its needs / readers /
    carries renamed with it, the body behind the adapter."""
    name = NP + g.name
    args, amap = [], {}
    for a in g.args:
        new = LA.Arg(NP + a.name, a.ty, shared=True) if a.shared else a
        amap[new.name] = a.name
        args.append(new)
    ARG_MAPS.setdefault(name, {}).update({old: new for new, old in amap.items()})

    def ren(n):
        return _launch_name(n, names, alias)

    needs = tuple(
        dataclasses.replace(
            n, src=ren(n.src), implied_by=ren(n.implied_by) if n.implied_by else ""
        )
        for n in g.needs
    )
    gives = tuple(
        dataclasses.replace(gv, readers=tuple(NP + r for r in gv.readers))
        for gv in g.gives
    )
    carry = tuple(
        dataclasses.replace(
            cr, writer=NP + cr.writer, readers=tuple(NP + r for r in cr.readers)
        )
        for cr in g.carry
    )
    body = _next_body(g.body, names, amap, nkey, alias)
    return dataclasses.replace(
        g,
        name=name,
        order=g.order + SHIFT,
        args=tuple(args),
        body=body,
        needs=needs,
        gives=gives,
        carry=carry,
        module=__name__,
    )


def cross_groups(key) -> list:
    """The launch's groups for ``key`` (``CrossKey``): this layer's post@1 with the next boundary A in the down tasks
    (post's down + boundary A group), the variant check, then the next layer's pre@1 from front A on."""
    post = _span_groups(post_key(key), "post@1")
    nkey = next_key(key)
    pre = _span_groups(nkey, (LA.SEG["frontA"], LA.SPANS["pre@1"][1]))
    names = tuple(g.name for g in pre)
    out = [_x_down_a(g) if g.name == "down" else g for g in post]
    out.append(variant_group())
    # the next layer's groups know boundary A's writer as this layer's ``down``
    return out + [_next_group(g, names, nkey, "down") for g in pre]


def cross_placement(groups) -> LA.Placement:
    """Resident rotation, chained bases, the next layer's first group on ``down``'s base: every next-layer group
    (256 tasks each) has that base -- one CTA a task index through them, as in pre@1, and their tasks 224 .. 230 on
    boundary A's row CTAs. The variant check on the CTA of base + 231: no down task there (224 tiles + 7 rows), and
    nothing of the front waits on that CTA's tasks sooner than on any other's."""
    chain = LA.make_plan(groups, LA.Placement(), sizes=False)
    first = min((g for g in groups if g.name.startswith(NP)), key=lambda g: g.order)
    base = {
        first.name: chain.base["down"],
        VARIANT: (chain.base["down"] + PF.DOWN_TASKS + _rows_of(groups)) % LA.BLOCKS,
    }
    return LA.Placement(base=base)


def _rows_of(groups) -> int:
    """The rows of the launch (boundary A's row tasks follow its 224 slices): wob's tasks beyond its slices."""
    from . import post_attention as PB

    return next(g for g in groups if g.name == "wob").n_cta - PB.TAIL_SLICES


def cross_family_layout(key) -> dict:
    """The family's layout from its four variants' groups: one scratch table (marks and regions by name) and one
    peer table. The peer table takes each group once (``LA.family_layout`` lays a region out for every variant's
    copy of a group: four times the bytes, to no use)."""
    lists = [cross_groups(k) for k in cross_family_keys(key)]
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


_BUILT: dict = {}


def build_cross(key, timeline=False):
    """The launch for ``key`` (one a key and timeline flag a process), laid out with the family's four variants."""
    from . import assembler as L

    k = (key, bool(timeline))
    if k not in _BUILT:
        gs = cross_groups(key)
        _BUILT[k] = L.assemble(
            gs,
            key,
            cross_placement(gs),
            family=cross_family(),
            timeline=timeline,
            tp=key.tp,
            rows=key.rows,
            layout=cross_family_layout(key),
            stem="post_pre",  # a layer's post and the next layer's pre
        )
    return _BUILT[k]
