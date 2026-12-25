# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1): the FFN half layer as groups of a layer launch.

The bodies of the stage launch's two FFN launches (``t1/experts.py``'s ``build_rug`` and
``build_down2(..., ar)``), taken out of their launches so that a layer launch can run them as stages:

``route``   (168 + S tasks)
    task u < 168: the gate GEMV task u (16 experts x 1024 columns, every row) -> partial logits (mailbox
    ``logit``, tagged); task 168 + t: row t's top-k (``stage_topk8``) or, on a hash layer, the table's experts
    (``stage_hash``) -> the route table (mailbox ``route``, tagged, 4 copies) and ``ids_out`` / ``w_out``.
``ug``      (256 tasks)
    x of the S rows quantized into LDS (MXFP8), the route table into LDS, the expert dedup (``route_lds``),
    the v15 pair tasks u, u + 256, ..: gate / up GEMV, SwiGLU (limit 10) -> the bf16 intermediate ``mid``
    (pick major).
``down_sum`` (224 tasks)
    re-arm of its share of the other parity's sentinel region, the v15 down of the 32-column block u (every
    pick, weighted, bf16, summed in top-k order; a hash layer times 2.5), then the TP8 two-shot sum of the block
    (the sentinel protocol) -> ``out`` [S, 7168] bf16, the same bits on every rank.

The waits are the stage launch's, unchanged (all ``common.sync._spin`` under the launch's guard):
  route   top-k task t: row t's 384 x 7 partial logits (tagged pairs; writers: the GEMV tasks, which wait on
          nothing);
  ug      the route table (tagged pairs; writers: the S top-k tasks, which wait only on the GEMV tasks);
  down_sum the owner's RS words of the 8 ranks (sentinel), its block's AG words (sentinel).
What a layer launch must add: the hand-offs between groups (``x`` -> route / ug, ``mid`` -> down_sum, the route
-> down_sum), each an earlier stage's completion; the cache policies of the hand-off data (``*_cm``: 0 = the stage launches,
the next launch reads it; ``CM_DEV`` = a later stage of the same launch reads it).
With the defaults the groups compile to the stage launches bit for bit.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import rsrc, uniform
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.common.sync import Mailbox, sreg

from ..stages import allreduce as A
from ..stages import route as R
from ..stages.compat import traced
from . import experts as EX

SOURCES = kernel_sources(__name__)

ROWS = EX.ROWS
GEMV_TASKS = R.LOGIT_TASKS  # 168
DOWN_TASKS = EX.DOWN_CTAS  # 224
UG_TASKS = 256
ROUTE_COPIES = EX.RUG_COPIES  # 4
SCALE = 2.5  # a hash layer's routed_scaling_factor (stock applies it after the experts)


def route_tasks(S: int = ROWS) -> int:
    return GEMV_TASKS + S


def route_config(hash_route: bool, bias_bf16: bool, x_cm: int = 0, ids64: bool = True):
    """The router build of the stage launch's ``build_rug`` (plain ``ids_out`` / ``w_out`` too, 4 table copies)."""
    return R.RouteConfig(
        rows=ROWS,
        hash_route=hash_route,
        bias_bf16=bias_bf16,
        ids64=ids64,
        out=True,
        copies=ROUTE_COPIES,
        x_cm=x_cm,
    )


def route_layout(start: int = 0):
    """The router's mailbox regions in the scratch buffer: name -> (byte offset, bytes)."""
    return R.route_scratch(ROWS, ROUTE_COPIES, start=start)


# ---------------------------------------------------------------- LDS of the groups
def route_lds_fields():
    """(name, dtype, words) of the route group's LDS: the GEMV's wave tiles, the top-k's selection scores."""
    return [
        ("rred", fx.Float32, R.red_words(ROWS)),
        ("sel", fx.Float32, R.topk8_words(ROWS)),
    ]


def ug_lds_fields():
    """(name, dtype, words) of the ug group's LDS: x as MXFP8 (codes, scales), the wave tiles, the dedup table,
    the route table (ids, weights)."""
    return [
        ("x8", fx.Int32, ROWS * EX.XROW),
        ("xs", fx.Int32, ROWS * EX.SROW),
        ("red", fx.Float32, EX.WAVES * 2 * 64 * 4),
        ("rt", fx.Int32, EX.RT_WORDS),
        ("rid", fx.Int32, max(52, 64 * EX.NH)),
        ("rw", fx.Float32, max(52, 64 * EX.NH)),
    ]


def down_lds_fields():
    """(name, dtype, words) of the down_sum group's LDS (the stage launch's ``Down2Lds`` but the epoch word)."""
    return [
        ("con", fx.Float32, EX.CON_WORDS),
        ("rt", fx.Int32, EX.RT_WORDS),
        ("bl", fx.Int32, EX.PICKS * EX.BROW),
        ("bsl", fx.Int32, EX.PICKS * EX.GROUPS),
        ("ow", fx.Int32, ROWS * 16),
    ]


# ---------------------------------------------------------------- route
def route_ctx(tid, bid, lane, rred, rc, ep, a, layout):
    """The router's context (the stage launch's ``rcx``). ``a``: Int64 addresses ``x``, ``gate_w``, ``bias``,
    ``tid2eid``, ``input_ids``, ``ids_out``, ``w_out``, ``scratch`` (the mailbox regions at ``layout``);
    the route mailbox's tag is (ep << 1) + 2."""
    rcx = {
        "S": ROWS,
        "tid": tid,
        "bid": bid,
        "lane": lane,
        "wave": tid // 64,
        "red": rred,
        "mb": Mailbox((ep << 1) + 2),
        "rc": rc,
        "args": {
            "x": a["x"],
            "gate_w": a["gate_w"],
            "bias": a["bias"],
            "tid2eid": a["tid2eid"],
            "input_ids": a["input_ids"],
            "ids_out": a["ids_out"],
            "w_out": a["w_out"],
        },
    }
    for region, (off, _n) in layout.items():
        rcx[region] = sreg(a["scratch"], off, region)
    return rcx


def route_gemv(rcx, u):
    """GEMV task u (< 168): the gate rows' loads first (they do not depend on x), then x, MFMAs, the 8 waves'
    sums -> the partial logits (no wait)."""
    wops = R.logit_weight_loads(rcx, u)
    R.stage_logits(rcx, u, wops)


def route_gemv_issue(rcx, u):
    """(level 4) The gate rows' loads of GEMV task u alone, issued before x is ready; ``route_gemv_finish``."""
    return R.logit_weight_loads(rcx, u)


def route_gemv_finish(rcx, u, wops):
    R.stage_logits(rcx, u, wops)


def route_select(rcx, t, sel):
    """Row t's picks (waits on the GEMV tasks' partial logits): top-k (``sel``: LDS f32 of
    ``topk8_words``) or the hash table's experts."""
    if const_expr(rcx["rc"].hash_route):
        R.stage_hash(rcx, t)
    else:
        R.stage_topk8(rcx, t, sel)


# ---------------------------------------------------------------- ug
def x_loads_cm(x, tid, cm=0):
    """``experts.x_loads`` with x's load policy ``cm`` (CM_DEV when a stage of this launch wrote x)."""
    rx = rsrc(x)
    out = []
    for it in range_constexpr(-(-EX.X_GROUPS // EX.THREADS)):
        g = fx.min(tid + EX.THREADS * it, EX.X_GROUPS - 1)
        row = g // (EX.HIDDEN // 32)
        col = g % (EX.HIDDEN // 32)
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        rx,
                        row * (EX.HIDDEN // 2) + col * 16 + 4 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                for q in range(4)
            ]
        )
    return out


def ug_body(rcx, tid, u, lane, lv, a, x_cm=0, mid_cm=0):
    """ug task u (0 .. 255): x's loads, the route table (waits on the top-k tasks), the dedup, then the pair
    tasks u, u + 256, .. of the slots' gate / up. ``lv``: the group's LDS views (x8, xs, red, rt, rid, rw);
    ``a``: Int64 ``x``, ``w13``, ``w13s``, ``mid``, ``mids``."""
    if const_expr(x_cm):
        xw = x_loads_cm(a["x"], tid, x_cm)
    else:
        xw = EX.x_loads(a["x"], tid)
    R.load_route_table(rcx, lv["rid"], lv["rw"], u % rcx["rc"].copies)
    eid0 = EX.lds_picks(lv["rid"], lane)
    eid, slot, first, n_u = EX.route_lds(eid0, tid, lane, lv["rt"])
    c = {
        "tid": tid,
        "bid": u,
        "lane": lane,
        "wave": uniform(tid // 64),
        "x8l": lv["x8"],
        "xsl": lv["xs"],
        "red": lv["red"],
        "w13": a["w13"],
        "w13s": a["w13s"],
        "mid": a["mid"],
        "mids": a["mids"],
        "x": a["x"],
        "xw": xw,
        "late_h1": True,
        "eid": eid,
        "slot": slot,
        "first": first,
    }
    if const_expr(mid_cm):
        c["mcm"] = mid_cm
    EX.ug_body_15(c, n_u * EX.PAIRS)


# ---------------------------------------------------------------- down_sum
def ar_ctx(tid, u, sym, peers, rank, ep, half, sent_off):
    """The sum's context (``bind``: this parity's bases, the region's offset ``sent_off``); ``u``: the
    task (= the 32-column block the task sums)."""
    arc = {"S": ROWS, "tid": tid, "bid": u}
    A.bind(arc, sym, peers, rank, ep, half, sent_off)
    EX._AR = A  # experts.py's sum stages (rearm_other, ar_tail, tail_ar) read the module through this global
    return arc


def route_ids_cm(ids, lane, cm=0):
    """``experts.route_ids`` (lane i < 49: pick i) with the load policy ``cm``."""
    if EX.NH == 1:
        return fx.Int32(
            bo.buffer_load(
                rsrc(ids),
                fx.min(lane, EX.PICKS - 1),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
    return [
        fx.Int32(
            bo.buffer_load(
                rsrc(ids),
                fx.min(lane + 64 * h, EX.PICKS - 1),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        for h in range(EX.NH)
    ]


def down_part(tid, u, lv, a, post_scale=None, route_cm=0, mid_cm=0):
    """The stage launch's v15 down of block u (``build_down2``'s ``body``): the picks (``ids`` / ``wts``, plain or with
    ``route_cm``), the intermediate's loads before the route math, the dedup, the W2 slots, the parked
    contributions summed in top-k order -> the block's words in LDS ``ow``."""
    lane = tid % 64
    if const_expr(route_cm):
        eid0 = route_ids_cm(a["ids"], lane, route_cm)
    else:
        eid0 = EX.route_ids(a["ids"], lane)
    mc = {"tid": tid, "mid": a["mid"]}
    if const_expr(mid_cm):
        mc["mcm"] = mid_cm
    bq = EX.b15_issue(mc)
    eid, slot, first, n_u = EX.route_lds(eid0, tid, lane, lv["rt"])
    if const_expr(route_cm):
        wbits = route_ids_cm(a["wts"], lane, route_cm)
    else:
        wbits = EX.route_ids(a["wts"], lane)
    c = {
        "tid": tid,
        "bid": u,
        "lane": lane,
        "wave": uniform(tid // 64),
        "bl": lv["bl"],
        "bsl": lv["bsl"],
        "con": lv["con"],
        "w2": a["w2"],
        "w2s": a["w2s"],
        "mid": a["mid"],
        "mids": a["mids"],
        "out": a["out"],
        "eid": eid,
        "slot": slot,
        "first": first,
        "wbits": wbits,
        "prof": False,
        "prof_ptr": a["mids"],
        "prof_off": EX.MIDS_WORDS + EX.PROF_WORDS,
    }
    if post_scale is not None:
        c["post_scale"] = float(post_scale)
    c["ow"] = lv["ow"]
    if const_expr(mid_cm):
        c["mcm"] = mid_cm
    EX.stamp(c, 0)
    EX.down_body_v15(c, n_u, bq)
    EX.stamp(c, 2)
    gpu.barrier()
    EX.down_out(c)
    return c


# ---------------------------------------------------------------- down_sum in a launch whose router ran in it
# The route comes from the router's mailbox (tagged pairs, device scope) rather than ``ids`` / ``wts`` (plain
# stores of the router: a later launch reads them). The down waits on every ug task first (``mid``), and every ug
# task read the whole table before it finished, so the table is complete: its first poll returns it.
@traced
def _table_store(rcx, ids_lds, w_lds, copy, first):
    """The route table's words (``first``: this thread's first poll, issued already) into LDS once current."""
    s, tid = rcx["S"], rcx["tid"]
    n = s * R.PICKS
    i = fx.min(tid, n - 1)
    if tid < n:
        (got,) = rcx["mb"].poll_wait([(rcx["route"], (copy * n + i) * 2, 2)], first)
        fx.ptr_store(fx.Int32(got[0]), ids_lds + i)
        fx.ptr_store(got[1].bitcast(fx.Float32), w_lds + i)
    gpu.barrier()


def table_issue(rcx, copy):
    """Every thread's first poll of the route table (pick min(tid, 48)): issued ahead of the intermediate's loads."""
    n = rcx["S"] * R.PICKS
    i = fx.min(rcx["tid"], n - 1)
    return rcx["mb"].poll_issue([(rcx["route"], (copy * n + i) * 2, 2)])


def down_part_tab(rcx, tid, u, lv, a, post_scale=None, mid_cm=0):
    """``down_part`` with the picks from the route table: its first poll, the intermediate's loads, the table into
    LDS (``rid`` / ``rw``), the dedup, the W2 slots, the parked contributions summed in top-k order -> ``ow``."""
    lane = tid % 64
    copy = u % rcx["rc"].copies
    first = table_issue(rcx, copy)
    mc = {"tid": tid, "mid": a["mid"]}
    if const_expr(mid_cm):
        mc["mcm"] = mid_cm
    bq = EX.b15_issue(mc)
    _table_store(rcx, lv["rid"], lv["rw"], copy, first)
    eid0 = EX.lds_picks(lv["rid"], lane)
    eid, slot, first_p, n_u = EX.route_lds(eid0, tid, lane, lv["rt"])
    wbits = EX.lds_picks(lv["rw"], lane, conv=lambda v: fx.Float32(v).bitcast(fx.Int32))
    c = {
        "tid": tid,
        "bid": u,
        "lane": lane,
        "wave": uniform(tid // 64),
        "bl": lv["bl"],
        "bsl": lv["bsl"],
        "con": lv["con"],
        "w2": a["w2"],
        "w2s": a["w2s"],
        "mid": a["mid"],
        "mids": a["mids"],
        "out": a["out"],
        "eid": eid,
        "slot": slot,
        "first": first_p,
        "wbits": wbits,
        "prof": False,
        "prof_ptr": a["mids"],
        "prof_off": EX.MIDS_WORDS + EX.PROF_WORDS,
        "ow": lv["ow"],
    }
    if post_scale is not None:
        c["post_scale"] = float(post_scale)
    if const_expr(mid_cm):
        c["mcm"] = mid_cm
    EX.down_body_v15(c, n_u, bq)
    gpu.barrier()
    EX.down_out(c)
    return c


def down_tab_route(rcx, tid, u, lv, a, post_scale=None, mid_cm=0):
    """``down_part_tab``'s route half, nothing of ug's yet: the table's first poll and the table into LDS (``rid`` /
    ``rw``), the dedup, the W2 slots' context. Returns (context, n_u) for ``down_w_first`` / ``down_tab_rest``."""
    lane = tid % 64
    copy = u % rcx["rc"].copies
    first = table_issue(rcx, copy)
    _table_store(rcx, lv["rid"], lv["rw"], copy, first)
    eid0 = EX.lds_picks(lv["rid"], lane)
    eid, slot, first_p, n_u = EX.route_lds(eid0, tid, lane, lv["rt"])
    wbits = EX.lds_picks(lv["rw"], lane, conv=lambda v: fx.Float32(v).bitcast(fx.Int32))
    c = {
        "tid": tid,
        "bid": u,
        "lane": lane,
        "wave": uniform(tid // 64),
        "bl": lv["bl"],
        "bsl": lv["bsl"],
        "con": lv["con"],
        "w2": a["w2"],
        "w2s": a["w2s"],
        "mid": a["mid"],
        "mids": a["mids"],
        "out": a["out"],
        "eid": eid,
        "slot": slot,
        "first": first_p,
        "wbits": wbits,
        "prof": False,
        "prof_ptr": a["mids"],
        "prof_off": EX.MIDS_WORDS + EX.PROF_WORDS,
        "ow": lv["ow"],
    }
    if post_scale is not None:
        c["post_scale"] = float(post_scale)
    if mid_cm:
        c["mcm"] = mid_cm
    return c, n_u


def down_w_first(c, n_u):
    """The first DOWN_AHEAD13 slots' W2 (as the stage launch's one-launch ``ffn1_down``: out before the wait for ug)."""
    ahead = min(EX.DOWN_AHEAD13, EX.MAXS)
    return [EX.down_issue_w(c, c["wave"] + EX.WAVES * i, n_u) for i in range(ahead)]


def down_sum_body_tab(
    arc, rcx, tid, u, lv, a, ep, sym, half, smax, post_scale=None, mid_cm=0
):
    """``down_sum_body`` with the picks from the route table (``down_part_tab``)."""
    EX._AR = A
    EX.rearm_other(
        arc, sym + fx.Int64((ep + 1) & 1) * fx.Int64(half), u, DOWN_TASKS, smax
    )
    c = down_part_tab(rcx, tid, u, lv, a, post_scale, mid_cm)
    gpu.barrier()
    EX.ar_tail(arc, lv["ow"], a["out"])
    return c


# ---------------------------------------------------------------- down_sum + the next layer's boundary A
# The stage launch's ``build_down3`` (not served): 224 + S tasks, all resident. Slice u: the down of block u,
# the block's TP8 sum (kept in LDS ``xl``; the AG words are not re-armed on read: the row tasks read them too, the
# next launch re-arms the other parity), then boundary A's slice stage on the sum; row task 224 + t: row t of the
# sum from the AG region, boundary A's row stage -> the next layer's A.residual / A.x / A.post / A.comb.
# The boundary's waits are the guarded ones (the stage launch's tree), its epoch the launch's, its mailbox its own.
# ``in_cm`` / ``out_cm``: the policies of the inputs (this layer's B.residual / B.post / B.comb) and outputs
# (``boundary_stages``); 0 = the stage launches (both from / for another launch).
def down3_lds_fields(S=ROWS):
    """(name, dtype, words) of the down + boundary A group's LDS (the stage launch's ``Down3Lds`` but the epoch word)."""
    from ..stages import mhc_boundary_kernel as KM

    NT = (S + 15) // 16
    return [
        ("con", fx.Float32, EX.CON_WORDS),
        ("rt", fx.Int32, EX.RT_WORDS),
        ("bl", fx.Int32, EX.PICKS * EX.BROW),
        ("bsl", fx.Int32, EX.PICKS * EX.GROUPS),
        ("ow", fx.Int32, S * 16),
        ("xl", fx.Int32, S * 16),
        ("red", fx.Float32, NT * KM.WAVES * 64 * 4),
        ("gsum", fx.Float32, KM.WAVES * 16),
        ("msum", fx.Float32, KM.WAVES * 40),
        ("misc", fx.Float32, 64),
        ("gpart", fx.Float32, NT * 8 * 16 * 12),
        ("gl", fx.Float32, 4 * 32 * 5 + 4),
    ]


DOWN3_OPTS = {"v2": 1, "lt": 1}


def down3_kc(
    tid, bid, lv, ep, own_o, sym, rank, a, mbox, kmerr=0, in_cm=0, out_cm=0, grid=None
):
    """Boundary A's context in the down + boundary A launch (the stage launch's ``kc``). ``lv``: LDS views (red, gsum,
    msum, misc, gpart, xl, gl); ``a``: res_in, post_in, comb_in, fn, scale, base, norm_w, res_out, x_out, post_out,
    comb_out, out (Int64)."""
    from ..stages import mhc_boundary_kernel as KM

    NB = DOWN_TASKS
    NT = (ROWS + 15) // 16
    red2 = KM.red2_of(DOWN3_OPTS)
    return {
        "S": ROWS,
        "NB": NB,
        "NT": NT,
        "COLS": 32,
        "tid": tid,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lv["red"],
        "gsum": lv["gsum"],
        "msum": lv["msum"],
        "misc": lv["misc"],
        "gpart": lv["gpart"],
        "xl": lv["xl"],
        "W": KM.rec_width(DOWN3_OPTS),
        "red2": red2,
        "lg": KM.lg_of(DOWN3_OPTS),
        "lgq": 1,
        "gl": lv["gl"],
        "pk": 1,
        "es": 1,
        "rd": False,
        "ps": 0,
        "v2": 1,
        "agd": True,
        "xrow": 0,
        "own_o": own_o,
        "sep": 0,
        "pb": 0,
        "sb": 0,
        "lr": 0,
        "arw": 1,
        "tag": (ep << 1) | 1,
        "ep": ep,
        "cta": bid,
        "NCTA_ALL": grid if grid is not None else NB + ROWS,
        "prof": 0,
        "stamps": 0,
        "mbox": mbox,
        "epoch": kmerr,
        "part": 0,
        "rank": rank,
        "tp": 8,
        "peer": [],
        "own": sym,
        "attn_out": a["out"],
        "write_ao": False,
        "in_cm": in_cm,
        "out_cm": out_cm,
        "args": dict(
            x=0,
            res_in=a["res_in"],
            post_in=a["post_in"],
            comb_in=a["comb_in"],
            fn=a["fn"],
            scale=a["scale"],
            base=a["base"],
            norm_w=a["norm_w"],
            res_out=a["res_out"],
            x_out=a["x_out"],
            post_out=a["post_out"],
            comb_out=a["comb_out"],
        ),
    }


@traced
def down3_slices(
    arc,
    kc,
    own_o,
    tid,
    u,
    lv,
    a,
    smax,
    post_scale=None,
    write_out=True,
    rcx=None,
    mid_cm=0,
):
    """Slice task u (< 224): re-arm its share of the other parity, the down of block u, boundary A's slice loads,
    the block's sum into LDS ``xl`` (and ``out``), boundary A's slice stage. ``rcx`` given: the picks from the
    route table (a launch whose router ran in it), else ``ids`` / ``wts`` (the stage launches)."""
    from ..stages import mhc_boundary_kernel as KM
    from . import boundary_stages as PBND

    if u < DOWN_TASKS:
        EX.rearm_other(arc, own_o, u, DOWN_TASKS, smax)
        if const_expr(rcx is None):
            down_part(tid, u, lv, a, post_scale, 0, mid_cm)
        else:
            down_part_tab(rcx, tid, u, lv, a, post_scale, mid_cm)
        pre = PBND.slice_loads_v2_cm(kc, u, x_later=True)
        gpu.barrier()
        EX.tail_ar(arc, lv["ow"], lv["xl"], a["out"], write_out)
        gpu.barrier()
        PBND.stage_slice_v2_cm(kc, u, pre=KM.with_x(pre, EX.x_from_xl(kc, u)))


@traced
def down3_slice_tail(arc, kc, u, lv, a, write_out=True):
    """``down3_slices`` after the down (``down_tab_rest``): boundary A's slice loads, the block's sum into LDS ``xl``
    (and ``out``), boundary A's slice stage."""
    from ..stages import mhc_boundary_kernel as KM
    from . import boundary_stages as PBND

    pre = PBND.slice_loads_v2_cm(kc, u, x_later=True)
    gpu.barrier()
    EX.tail_ar(arc, lv["ow"], lv["xl"], a["out"], write_out)
    gpu.barrier()
    PBND.stage_slice_v2_cm(kc, u, pre=KM.with_x(pre, EX.x_from_xl(kc, u)))


@traced
def tail_row_cm(arc, kc, t):
    """Row task t (``experts.tail_row``): its row's inputs (``kc["in_cm"]``), x of the whole row from the AG region,
    boundary A's row stage (outputs with ``kc["out_cm"]``)."""
    from ..stages import mhc_boundary_kernel as KM
    from . import boundary_stages as PBND

    tid = kc["tid"]
    k, rr, pv, cv, wv = PBND.row_inputs_cm(kc, t)
    o0 = (k % 2) * 2
    tile = k // 2
    xv = EX.row_x_keep(arc, tile, t, o0, tid < KM.ROW_THREADS)
    PBND.stage_row_cm(kc, t, pre=(rr, xv, pv, cv, wv))


@traced
def down3_rows(arc, kc, u):
    if u >= DOWN_TASKS:
        tail_row_cm(arc, kc, u - DOWN_TASKS)
