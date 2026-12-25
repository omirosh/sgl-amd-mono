# SPDX-License-Identifier: Apache-2.0
"""The post span's groups for the span assembler (``span_plan.py``): the back half of a batch-1 layer.

    order 60  woa     256 tasks       wo_a -> o (buffer "o", CM_DEV)
    order 70  wob     224 + S, resident  wo_b of o, the attention's TP8 sum (peer region, the sentinel protocol),
                                      boundary B -> B.residual / B.x / B.post / B.comb
    order 80  router  168 + S         gate GEMV (waits B.x) -> partial logits (mbox) -> top-k / hash -> route table
    order 90  ug      256             x (waits B.x) as MXFP8, the route table (mbox), gate / up, SwiGLU -> mid
    order 100 down    224             waits ug (mid); the route table; down; the FFN's TP8 sum (peer region, the
                                      sentinel protocol) -> out

The bodies are ``post_attention.py`` / ``post_ffn.py`` (the stage launches' functions, gate 1: each compiles to the
stage kernel bit for bit in its own frame); here they get the runtime's ``c`` (``layer.py``: ep, tag, the
args, the LDS view, the scratch buffers, the peer buffer and this group's region offset).

In-launch producers of an earlier segment (layer@1): the bodies look at the launch's groups (``c["rt"]["n"]``) at
trace time. With ``attn`` in the launch, woa waits on it (the first poll goes out ahead of the wo_a rows) and loads
xq / xs with CM_DEV; with ``bnda`` in the launch, wob waits on it directly (A.residual / A.post / A.comb, CM_DEV
loads; the contract: a reader needs its writer directly). Their ``Need``s must then be declared: ``fit(groups)``
(the launch's whole group list -> the same list with post's groups' needs on the producers that are in it) or
``groups(key, upstream=("attn", "bnda"))``. Without them (post@1) the inputs are the previous launch's (plain
loads, as the stage launches).

Shared arguments (one kernel parameter for several groups): ``bx`` (B.x: wob writes, router / ug read), ``bres``
``bpost`` ``bcomb`` (B.residual / B.post / B.comb: wob writes, down_a reads), ``xq`` ``xs`` (the attention's MXFP8
output: woa reads), ``ares`` ``apost`` ``acomb`` (A.residual / A.post / A.comb: wob reads). Pre's groups can
declare the same names (``pre_boundary.SHARED``) to drop the duplicate parameters.
"""

import contextlib

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import sync as _sync
from sgl_amd_mono.common.ops import CM_DEV, rsrc
from sgl_amd_mono.common.plan import kernel_sources

from ..stages import allreduce as A
from ..stages import mhc_boundary_ar as MA
from ..stages import mhc_boundary_kernel as KM
from ..stages.compat import traced
from . import experts as EX
from . import experts_early_exit as KE
from . import post_attention as PB
from . import post_ffn as PF
from . import span_plan as LA
from . import span_runtime as LR

SOURCES = kernel_sources(__name__)

SMAX_FFN = (
    EX.AG_SMAX
)  # the FFN sum's region: laid out for up to 9 rows (the stage launch's _ArState)


def _rows(key):
    return int(getattr(key, "rows", 7) or 7) if key is not None else 7


def _struct(cname, flds):
    import flydsl.expr as fx

    ann = {n: fx.Array[ty, words, 16] for n, ty, words in flds}
    return fx.struct(type(cname, (), {"__annotations__": ann}))


# ---------------------------------------------------------------- bodies (the runtime's c -> the group's context)
@traced
def woa_gbody(c, u):
    a = c["a"]
    kc = PB.woa_ctx(
        c["S"],
        c["tid"],
        u,
        c["lds"],
        dict(xq=a["xq"], xs=a["xs"], woa=a["w"], woa_s=a["ws"], o=LR.buf(c, "o")),
        CM_DEV,
    )
    if const_expr("attn" in c["rt"]["n"]):
        # xq / xs written by the attention group of this launch: wait on its marks (first poll ahead of the wo_a
        # rows), then device-coherent loads
        PB.woa_body_after(
            kc,
            u,
            lambda: wait_issue_all(c, "attn", u),
            lambda h: wait_done_all(c, h, "xq"),
            CM_DEV,
        )
    else:
        PB.woa_body(kc, u)


def _peer_buf(c):
    return (c["sym"], c["peers"], c["rank"], c["tp"], c["half"])


# ---------------------------------------------------------------- an early first poll that stays early
# The assembler's LR.wait_issue / wait_done used to poll in one wave (``if tid // 64 == poll_wave``): the first
# poll's loads were used only inside that branch, so LLVM sank them into it -- behind the weight loads the body
# issues in between (in woa's ISA: the wo_a rows at 11270-11311,
# the first poll at 11326). Here every wave polls (the first poll's words feed every wave's loop, nothing to sink
# into) and a scheduling barrier keeps the loads ahead of what follows; LR.wait does the same now. Same marks, tag,
# CM_DEV loads and guard site as LR.wait; the offsets come from ``c["rt"]["marks"]`` (the assembler counts that
# as waited on).
def _mark_specs(c, srcs, u):
    rt = c["rt"]
    out = []
    for src in srcs:
        nds = [n for n in rt["group"].needs if n.src == src]
        if not nds:
            raise KeyError(f"group {rt['group'].name} declared no need on {src!r}")
        n_src = rt["n"][src]
        lo, hi = LA.need_range(nds[0], u, n_src)
        k = -(-LA.need_span(nds[0], n_src, rt["group"].n_cta) // 64)
        out.append((rt["marks"][src], lo, hi, k))
    return out


def _marks_load(c, specs):
    lane = c["tid"] % 64
    ws = []
    for base, lo, hi, k in specs:
        for j in range_constexpr(k):
            i = lo + lane + 64 * j
            off = (i < hi).select(base + i, fx.Int32(_sync.MASK_OOB // 4))
            ws.append(
                fx.Int32(
                    bo.buffer_load(
                        rsrc(c["scratch"], _sync.MASK_OOB),
                        off,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
            )
    return fx.Vector.from_elements(ws, fx.Int32)


def _marks_pending(c, specs, v):
    lane = c["tid"] % 64
    bad, e = None, 0
    for _b, lo, hi, k in specs:
        for j in range_constexpr(k):
            i = lo + lane + 64 * j
            b = (i < hi) & (v[e] != c["tag"])
            bad = b if bad is None else bad | b
            e += 1
    return bad


def wait_issue_all(c, srcs, u):
    """The first poll of a wait on ``srcs`` (a group name or several), issued now by every wave, then a scheduling
    barrier; ``wait_done_all`` finishes it."""
    if c["rt"].get("alone"):
        return None
    srcs = (srcs,) if isinstance(srcs, str) else tuple(srcs)
    specs = _mark_specs(c, srcs, u)
    tr = LR.current_trace()
    if tr is not None and hasattr(tr, "waited"):
        # the assembler checks after the trace that every declared need was waited on
        tr.waited.setdefault(c["rt"]["group"].name, set()).update(srcs)
    first = _marks_load(c, specs)
    rocdl.sched_barrier(0)
    return (specs, first)


def wait_done_all(c, h, label):
    """Every wave re-polls until the marks carry this launch's tag (guarded ``_spin``), then a CTA barrier."""
    if h is None:
        return
    specs, first = h
    stamp = getattr(LR, "_stamp_task", None)
    if stamp is not None:
        stamp(c, 1)
    tr = LR.current_trace()
    with (
        tr.at(c["rt"]["group"].name, f"wait {label}")
        if tr
        else contextlib.nullcontext()
    ):
        _ = _sync._spin(
            lambda: _marks_load(c, specs),
            lambda v: _marks_pending(c, specs, v),
            first=first,
        )
    gpu.barrier()
    if stamp is not None:
        stamp(c, 2)


def _wait_many(c, srcs, u):
    """One poll for several producers (where ``span_runtime`` has it); two waits with an older runtime."""
    if hasattr(LR, "_resolve_all"):
        LR.wait(c, tuple(srcs), u)
    else:
        for s in srcs:
            LR.wait(c, s, u)


# wob's slices issue their wo_b rows before they wait for o (the stage launch's order: o, then the rows); False: the stage launch's
# order after a plain wait (an A/B switch for the node: a module constant, so the kernels' cache key changes with it)
WOB_WEIGHTS_FIRST = True


@traced
def wob_gbody(c, u):
    a = c["a"]
    S = c["S"]
    topts = PB.tail_opts(S)
    PB.tail_set_numerics(topts)
    bnda_here = "bnda" in c["rt"]["n"]
    ta = dict(
        o=LR.buf(c, "o"),
        wob=a["w"],
        wob_s=a["ws"],
        res_in=a["ares"],
        post_in=a["apost"],
        comb_in=a["acomb"],
        hc_fn=a["hc_fn"],
        hc_scale=a["hc_scale"],
        hc_base=a["hc_base"],
        norm_w=a["norm_w"],
        res_out=a["bres"],
        x_out=a["bx"],
        post_out=a["bpost"],
        comb_out=a["bcomb"],
        attn_out=a.get("attn_out", 0),
        mbox=LR.buf(c, "bmbox"),
    )
    # A.* from the previous launch (post@1) or from bndA in this one (layer@1); B.* read in this launch (router,
    # ug, the next boundary A of down_a): device scope
    in_cm = CM_DEV if bnda_here else 0
    kc = PB.tail_ctx(
        S,
        c["tid"],
        c["bid"],
        c["lds"],
        ta,
        c["ep"],
        _peer_buf(c),
        topts,
        o_cm=CM_DEV,
        region_off=c["peer_off"],
        grid=LA.BLOCKS,
        in_cm=in_cm,
        out_cm=CM_DEV,
    )
    # slices: o (every wo_a unit; wo_b's K spans all of them) and, with bndA in the launch, A.residual / post /
    # comb (the slice stage reads its columns of all three): one poll for both producers. Rows: with bndA in the
    # launch, A.post / A.comb (the row stage reads them); otherwise nothing of this launch's before their own waits.
    srcs = ("woa", "bnda") if bnda_here else ("woa",)
    if const_expr(WOB_WEIGHTS_FIRST):
        if u < PB.TAIL_SLICES:
            h = wait_issue_all(c, srcs, u)
            wts = PB.slice_wob_weights(kc, u)
            wait_done_all(c, h, "o+A.*" if bnda_here else "o")
            PB.slice_wob_rest(kc, u, wts)
        else:
            if const_expr(bnda_here):
                LR.wait(c, "bnda", u, "A.post/comb")
            PB.tail_row(kc, u - PB.TAIL_SLICES)
    else:
        if const_expr(bnda_here):
            if u < PB.TAIL_SLICES:
                _wait_many(c, srcs, u)
            else:
                LR.wait(c, "bnda", u, "A.post/comb")
        else:
            if u < PB.TAIL_SLICES:
                LR.wait(c, "woa", u)
        PB.tail_body(kc, u)


def _route_ctx(c, red):
    a = c["a"]
    hash_route = bool(getattr(c["key"], "hash_route", False))
    bias_bf16 = not hash_route
    x_cm = CM_DEV if "wob" in c["rt"]["n"] else 0
    rc = PF.route_config(hash_route, bias_bf16, x_cm)
    ra = dict(
        x=a.get("bx", 0),
        gate_w=a.get("gate_w", 0),
        bias=a.get("bias", 0),
        tid2eid=a.get("tid2eid", 0),
        input_ids=a.get("input_ids", 0),
        ids_out=a.get("ids_out", 0),
        w_out=a.get("w_out", 0),
        scratch=LR.buf(c, "rmb"),
    )
    return PF.route_ctx(
        c["tid"], c["bid"], c["lane"], red, rc, c["ep"], ra, PF.route_layout()
    ), ra


@traced
def router_gbody(c, u):
    v = c["lds"]
    rcx, _ = _route_ctx(c, v.rred.ptr)
    if u < PF.GEMV_TASKS:
        if const_expr("wob" in c["rt"]["n"]):
            # gate rows first (they do not depend on x): the first poll of B.x's marks, the rows, then the wait
            h = wait_issue_all(c, "wob", u)
            wops = PF.route_gemv_issue(rcx, u)
            wait_done_all(c, h, "B.x")
            PF.route_gemv_finish(rcx, u, wops)
        else:
            PF.route_gemv(rcx, u)
    else:
        PF.route_select(rcx, u - PF.GEMV_TASKS, v.sel.ptr)


@traced
def ug_gbody(c, u):
    v = c["lds"]
    rcx, _ = _route_ctx(c, v.red.ptr)
    a = c["a"]
    in_launch = "wob" in c["rt"]["n"]
    if const_expr(in_launch):
        LR.wait(c, "wob", u, "B.x")
    lv = dict(
        x8=v.x8.ptr, xs=v.xs.ptr, red=v.red.ptr, rt=v.rt.ptr, rid=v.rid.ptr, rw=v.rw.ptr
    )
    # v15 (the stage launch's build): the intermediate is bf16 in ``mid``; ``mids`` (MXFP8 codes) is only read by the
    # non-v15 paths and as a profiling pointer, so it may alias ``mid``
    ua = dict(
        x=a["bx"],
        w13=a["w13"],
        w13s=a["w13s"],
        mid=LR.buf(c, "mid"),
        mids=LR.buf(c, "mid"),
    )
    KE.ug_body_e(
        rcx, c["tid"], u, c["lane"], lv, ua, CM_DEV if in_launch else 0, CM_DEV
    )


# down issues its route-table read and its first W2 slots before it waits for ug (the stage launch's one-launch FFN,
# ``experts.ffn1_down``); False: wait first, then the stage launch's ``down_part`` order (A/B switch, as WOB_WEIGHTS_FIRST)
DOWN_WEIGHTS_FIRST = True


@traced
def down_gbody(c, u):
    v = c["lds"]
    a = c["a"]
    rcx, _ = _route_ctx(c, v.con.ptr)
    hash_route = bool(getattr(c["key"], "hash_route", False))
    post_scale = PF.SCALE if hash_route else None
    arc = PF.ar_ctx(
        c["tid"], u, c["sym"], c["peers"], c["rank"], c["ep"], c["half"], c["peer_off"]
    )
    lv = dict(
        con=v.con.ptr,
        rt=v.rt.ptr,
        bl=v.bl.ptr,
        bsl=v.bsl.ptr,
        ow=v.ow.ptr,
        rid=v.rid.ptr,
        rw=v.rw.ptr,
    )
    da = dict(
        w2=a["w2"],
        w2s=a["w2s"],
        mid=LR.buf(c, "mid"),
        mids=LR.buf(c, "mid"),
        out=a["out"],
    )
    if const_expr(DOWN_WEIGHTS_FIRST):
        EX.rearm_other(
            arc,
            c["sym"] + fx.Int64((c["ep"] + 1) & 1) * fx.Int64(c["half"]),
            u,
            PF.DOWN_TASKS,
            SMAX_FFN,
        )
        dc, n_u = PF.down_tab_route(rcx, c["tid"], u, lv, da, post_scale, CM_DEV)
        h = wait_issue_all(c, "ug", u)
        wl = PF.down_w_first(dc, n_u)
        wait_done_all(c, h, "mid")
        KE.down_tab_rest_e(dc, n_u, wl)
        gpu.barrier()
        EX.ar_tail(arc, lv["ow"], a["out"])
    else:
        LR.wait(c, "ug", u, "mid")
        PF.down_sum_body_tab(
            arc,
            rcx,
            c["tid"],
            u,
            lv,
            da,
            c["ep"],
            c["sym"],
            c["half"],
            SMAX_FFN,
            post_scale,
            CM_DEV,
        )


@traced
def down_a_gbody(c, u):
    """down + the FFN's TP8 sum + the NEXT layer's boundary A (``post_ffn.down3_*``). Slices: the
    route table, the first W2 slots, one poll for wob (B.*) and ug (mid), the down, the sum, the boundary's slice
    stage; rows: wob (B.post / B.comb), the boundary's row stage (its own waits on the slices' sum)."""
    v = c["lds"]
    a = c["a"]
    S = c["S"]
    wob_here = "wob" in c["rt"]["n"]
    rcx, _ = _route_ctx(c, v.con.ptr)
    hash_route = bool(getattr(c["key"], "hash_route", False))
    post_scale = PF.SCALE if hash_route else None
    KM._set_lt(True, False, 0, 0)
    arc = PF.ar_ctx(
        c["tid"], u, c["sym"], c["peers"], c["rank"], c["ep"], c["half"], c["peer_off"]
    )
    own_o = c["sym"] + fx.Int64((c["ep"] + 1) & 1) * fx.Int64(c["half"])
    lv = {n: getattr(v, n).ptr for n, _, _ in PF.down3_lds_fields(S)}
    lv["rid"], lv["rw"] = v.rid.ptr, v.rw.ptr
    da = dict(
        w2=a["w2"],
        w2s=a["w2s"],
        mid=LR.buf(c, "mid"),
        mids=LR.buf(c, "mid"),
        out=a["out"],
        res_in=a["bres"],
        post_in=a["bpost"],
        comb_in=a["bcomb"],
        fn=a["hc_fn"],
        scale=a["hc_scale"],
        base=a["hc_base"],
        norm_w=a["norm_w"],
        res_out=a["nres"],
        x_out=a["nx"],
        post_out=a["npost"],
        comb_out=a["ncomb"],
    )
    kc = PF.down3_kc(
        c["tid"],
        c["bid"],
        lv,
        c["ep"],
        own_o,
        c["sym"],
        c["rank"],
        da,
        LR.buf(c, "amb"),
        0,
        in_cm=CM_DEV if wob_here else 0,
        out_cm=0,
        grid=LA.BLOCKS,
    )
    srcs = ("wob", "ug") if wob_here else ("ug",)
    if const_expr(DOWN_WEIGHTS_FIRST):
        if u < PF.DOWN_TASKS:
            EX.rearm_other(arc, own_o, u, PF.DOWN_TASKS, SMAX_FFN)
            dc, n_u = PF.down_tab_route(rcx, c["tid"], u, lv, da, post_scale, CM_DEV)
            h = wait_issue_all(c, srcs, u)
            wl = PF.down_w_first(dc, n_u)
            wait_done_all(c, h, "B.*+mid" if wob_here else "mid")
            KE.down_tab_rest_e(dc, n_u, wl)
            PF.down3_slice_tail(arc, kc, u, lv, da, True)
        else:
            if const_expr(wob_here):
                LR.wait(
                    c, "wob", u, "B.post/comb"
                )  # the row stage reads B.post / B.comb
            PF.down3_rows(arc, kc, u)
    else:
        _wait_many(
            c, srcs, u
        )  # B.residual / post / comb (every wob task) and mid (every ug task): one poll
        PF.down3_slices(
            arc, kc, own_o, c["tid"], u, lv, da, SMAX_FFN, post_scale, True, rcx, CM_DEV
        )
        PF.down3_rows(arc, kc, u)


# ---------------------------------------------------------------- the factory
# post's tagged mailboxes live in "persist" regions: one family-wide offset, never shared with another region of any
# kernel of the family. A "mbox" region used to be laid out per kernel (span_plan.make_plan), so in a
# family whose kernels alternate (HCA / CSA layers) a tag word of this launch could hold the other kernel's DATA from
# the launch before: a tag is matched by equality with (ep << 1) | 1 or
# (ep << 1) + 2, and activation words (bf16 pairs, fp32 in (0, 2)) share that bit range -- a stale data word equal to
# this launch's tag would be read as a published pair. In a region only ever written with this protocol's pairs, a
# stale tag is an older launch's tag, never the current one. The assembler now lays every region out family-wide by
# name, so "mbox" is safe there too; "persist" stays (it is safe with either runtime).
MBOX_KIND = "persist"


def _mbox_readers(*names):
    """Readers of a mailbox: the poll is the wait (span_plan's "mbox" exception); a "persist" region's readers would
    have to need the writer in the checker, so they are listed only for the "mbox" kind."""
    return names if MBOX_KIND == "mbox" else ()


# the producers of an earlier segment post's groups wait on when they run in the same launch: group -> (src, Need)
UPSTREAM = {
    "woa": (("attn", "all", "xq"),),
    "wob": (("bnda", "all", "A.residual/post/comb"),),
}


def _optional_ok():
    """The contract has ``Need(optional=True)``: dropped when its source group is not in the span."""
    import dataclasses

    return "optional" in {f.name for f in dataclasses.fields(LA.Need)}


def _need(src, tasks="all", label="", span=None, optional=False):
    kw = {"label": label}
    if span is not None:
        kw["span"] = span
    if optional and _optional_ok():
        kw["optional"] = True
    return LA.Need(src, tasks, **kw)


def _up_needs(name, upstream):
    """Post's needs on earlier segments' producers: declared always, as optional if the contract has it (the assembler
    drops them when the producer is not in the span); with an older runtime only for ``upstream`` (or ``fit``)."""
    return tuple(
        _need(src, tasks, lab, optional=True)
        for src, tasks, lab in UPSTREAM.get(name, ())
        if src in upstream or _optional_ok()
    )


def fit(gs):
    """The whole group list of one launch -> the same list with post's groups' ``Need``s matching the producers that
    run in it: a need on a group that is not in the launch is dropped (its data comes from an earlier launch:
    the bodies then read it with plain loads and do not wait), and the needs on earlier segments' producers that
    are in it are added (woa on attn, wob on bnda). The bodies switch on ``c["rt"]["n"]`` the same way; without
    the right needs the checker refuses the plan (a Give's reader must need its writer; a need must name a group of
    the span) and ``LR.wait`` raises at trace time. Spans this covers: post@1 (woa .. down), layer@1 (+ pre's
    groups), the attention back end alone (woa, wob), the FFN half alone (router, ug, down), with or without the next layer's
    boundary A in the down tasks."""
    import dataclasses

    names = {g.name for g in gs}
    out = []
    for g in gs:
        if g.module == __name__:
            keep = tuple(n for n in g.needs if n.src in names)
            have = {n.src for n in keep}
            add = tuple(
                n
                for n in _up_needs(g.name, names)
                if n.src in names and n.src not in have
            )
            if keep + add != g.needs:
                g = dataclasses.replace(g, needs=keep + add)
        out.append(g)
    return out


def groups(key=None, upstream=(), next_bnda=False):
    """The five groups for ``key`` (rows = key.rows, hash layer = key.hash_route). ``upstream``: the earlier
    producers in the same launch (("attn", "bnda") in layer@1; or call ``fit`` on the launch's group list).
    ``next_bnda``: the down group also runs the NEXT layer's boundary A (224 + S tasks, resident; the next
    layer's launch then starts at frontA: ``LA.span("layer@1", skip=("bndA",))``)."""
    S = _rows(key)
    assert S == EX.ROWS, f"the t1 groups are built for {EX.ROWS} rows, got {S}"
    topts = PB.tail_opts(S)
    rows = (PB.TAIL_SLICES, PB.TAIL_SLICES + S)
    bx = LA.Arg("bx", shared=True)  # B.x: the FFN's input
    bres = LA.Arg(
        "bres", shared=True
    )  # B.residual, B.post, B.comb: the next boundary A's inputs
    bpost = LA.Arg("bpost", shared=True)
    bcomb = LA.Arg("bcomb", shared=True)
    woa = LA.Group(
        name="woa",
        order=LA.SEG["woa"],
        n_cta=PB.WOA_TASKS,
        lds=PB.woa_lds(S),
        args=(
            LA.Arg("xq", shared=True),
            LA.Arg("xs", shared=True),
            LA.Arg("w"),
            LA.Arg("ws"),
        ),
        body=woa_gbody,
        needs=_up_needs("woa", upstream),
        gives=(LA.Give("o", "buffer", nbytes=S * 2048 * 2, readers=("wob",)),),
        module=__name__,
    )
    wob = LA.Group(
        name="wob",
        order=LA.SEG["wob"],
        n_cta=PB.tail_tasks(S),
        lds=PB.tail_lds(S),
        args=(
            LA.Arg("w"),
            LA.Arg("ws"),
            LA.Arg("ares", shared=True),
            LA.Arg("apost", shared=True),
            LA.Arg("acomb", shared=True),
            LA.Arg("hc_fn"),
            LA.Arg("hc_scale"),
            LA.Arg("hc_base"),
            LA.Arg("norm_w"),
            bres,
            bx,
            bpost,
            bcomb,
        ),
        body=wob_gbody,
        needs=(LA.Need("woa", "all", label="o"),) + _up_needs("wob", upstream),
        gives=(
            # the group's own mailbox (red2 / gates pairs): a family-wide region (see MBOX_KIND)
            LA.Give(
                "bmbox",
                MBOX_KIND,
                nbytes=KM.mbox_pairs(S, PB.TAIL_SLICES, {**topts, "dist": 0}) * 8,
            ),
            LA.Give("bx", "buffer", arg="bx", readers=("router", "ug")),
            # read by the next layer's boundary A: in this launch when the down group runs it (next_bnda)
            LA.Give(
                "bres", "buffer", arg="bres", readers=("down",) if next_bnda else ()
            ),
            LA.Give(
                "bpost", "buffer", arg="bpost", readers=("down",) if next_bnda else ()
            ),
            LA.Give(
                "bcomb", "buffer", arg="bcomb", readers=("down",) if next_bnda else ()
            ),
        ),
        resident=True,
        peer_bytes=MA.sent_bytes(S, 8),
        peer_init="sent",
        module=__name__,
    )
    lay = PF.route_layout()
    router = LA.Group(
        name="router",
        order=LA.SEG["router"],
        n_cta=PF.route_tasks(S),
        lds=_struct("KfRouterLds", PF.route_lds_fields()),
        args=(
            LA.Arg("gate_w"),
            LA.Arg("bias"),
            LA.Arg("tid2eid"),
            LA.Arg("input_ids"),
            LA.Arg("ids_out"),
            LA.Arg("w_out"),
            bx,
        ),
        body=router_gbody,
        needs=(_need("wob", lambda u: rows, "B.x", span=S, optional=True),),
        # the route table and the partial logits (tagged pairs; ug / down poll the table itself, no marks)
        gives=(
            LA.Give(
                "rmb",
                MBOX_KIND,
                nbytes=max(o + b for o, b in lay.values()),
                readers=_mbox_readers("ug", "down"),
            ),
        ),
        module=__name__,
    )
    ug = LA.Group(
        name="ug",
        order=LA.SEG["ug"],
        n_cta=PF.UG_TASKS,
        lds=_struct("KfUgLds", PF.ug_lds_fields()),
        args=(LA.Arg("w13"), LA.Arg("w13s"), bx),
        body=ug_gbody,
        needs=(_need("wob", lambda u: rows, "B.x", span=S, optional=True),),
        gives=(LA.Give("mid", "buffer", nbytes=EX.MIDB_BYTES, readers=("down",)),),
        module=__name__,
    )
    import flydsl.expr as fx

    if next_bnda:
        topa = {**PF.DOWN3_OPTS, "dist": 0}
        down_a = LA.Group(
            name="down",
            order=LA.SEG["down"],
            n_cta=PF.DOWN_TASKS + S,
            lds=_struct(
                "KfDownALds",
                PF.down3_lds_fields(S)
                + [("rid", fx.Int32, 64), ("rw", fx.Float32, 64)],
            ),
            # hc_fn / hc_scale / hc_base / norm_w: the NEXT layer's attention-side mHC weights; n*: its A.*
            args=(
                LA.Arg("w2"),
                LA.Arg("w2s"),
                LA.Arg("out"),
                LA.Arg("hc_fn"),
                LA.Arg("hc_scale"),
                LA.Arg("hc_base"),
                LA.Arg("norm_w"),
                LA.Arg("nres"),
                LA.Arg("nx"),
                LA.Arg("npost"),
                LA.Arg("ncomb"),
                bres,
                bpost,
                bcomb,
            ),
            body=down_a_gbody,
            needs=(
                _need("wob", "all", "B.*", optional=True),
                LA.Need("ug", "all", label="mid"),
            ),
            gives=(
                LA.Give(
                    "amb", MBOX_KIND, nbytes=KM.mbox_pairs(S, PF.DOWN_TASKS, topa) * 8
                ),
            ),
            resident=True,
            peer_bytes=A.sent_bytes(SMAX_FFN, 8),
            peer_init="sent",
            module=__name__,
        )
        return [woa, wob, router, ug, down_a]
    down = LA.Group(
        name="down",
        order=LA.SEG["down"],
        n_cta=PF.DOWN_TASKS,
        lds=_struct(
            "KfDownLds",
            PF.down_lds_fields() + [("rid", fx.Int32, 64), ("rw", fx.Float32, 64)],
        ),
        args=(LA.Arg("w2"), LA.Arg("w2s"), LA.Arg("out")),
        body=down_gbody,
        needs=(LA.Need("ug", "all", label="mid"),),
        peer_bytes=A.sent_bytes(SMAX_FFN, 8),
        peer_init="sent",
        module=__name__,
    )
    return [woa, wob, router, ug, down]


def register():
    """Put the groups in ``span_plan``'s registry (orders 60 .. 100). Where the contract has it, the needs on earlier
    segments' producers are optional (dropped when the producer is not in the span), so ``build_span(key, span)``
    works for post@1 and for a span that holds a part of it as is; with an older runtime a launch that also holds
    attn / bndA runs ``fit`` over its group list before ``assemble``."""
    # the cross-layer launch's key says ``next_a`` (cross_layer_groups.post_key)
    LA.register(
        LA.SEG["woa"],
        LA.SEG["down"],
        lambda key: groups(key, next_bnda=getattr(key, "next_a", False)),
    )
