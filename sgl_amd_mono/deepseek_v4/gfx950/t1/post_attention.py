# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1): the attention half layer's back end as groups of a layer launch.

Two groups, each the body of a stage launch taken out of its launch (prologue: guard, epoch; epilogue: the
epoch's move) so that a layer launch can run it as one of its stages:

``woa``  (256 tasks, no wait)
    wo_a of the attention's MXFP8 output (``xq`` [S, 2, 4096] fp8, ``xs`` [S, 2, 32] e8m0) -> ``o`` [S, 2048]
    bf16. Task u = 8 wo_a rows of group u // 128 (``stages/attn_back.py``'s phase A, ``inp="mx"``; the stage launches:
    ``dsv4_attn_back_a_mx_s7``).
``tail`` (224 + S tasks, all resident)
    wo_b of ``o`` on slice u < 224 (columns 32 u .. 32 u + 31), the TP8 two-shot sum of the slice's block
    (the boundary's sentinel protocol, the ``agd`` all-gather kept for the row tasks), boundary B's slice stage; row
    task 224 + t: boundary B's row stage of row t (``stages/attn_back_mhc.py``; the stage launches:
    ``dsv4_attn_back_mhc_s7_g1_*``) -> B.residual, B.x, B.post, B.comb (+ attn_out).

A group is ``ctx(...)`` (the dict its stage functions read, built from the launch's thread / LDS / argument
values and its epoch) and ``body(c, u)`` (task u). Its waits are the stage functions' own, unchanged:
every one goes through ``common.sync._spin`` under the launch's ``guard.scope`` (the layer launch opens one).

What changes from the stage launches is only where the hand-off data lives: ``o_cm`` is the cache policy of ``o``'s
stores (``woa``) and loads (``tail``): 0 (the stage launches: the next launch reads it) or ``CM_DEV`` (a later stage of
the same launch reads it). With the defaults each group compiles to the stage launch's body bit for bit
(compiled and compared with its ISA).
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import bf16_pair, load_ptr64, rsrc
from sgl_amd_mono.common.plan import WAVES, kernel_sources

from ..stages import attn_back as AB
from ..stages import attn_back_mhc as BM
from ..stages import mhc_boundary_ar as MA
from ..stages import mhc_boundary_kernel as KM
from ..stages.compat import traced
from . import boundary_stages as PBND

SOURCES = kernel_sources(__name__)

# ---------------------------------------------------------------- woa: wo_a (256 tasks, no wait)
WOA_TASKS = AB.A_UNITS  # 256: 8 wo_a rows of one group a task
WOA_ARGS = ("xq", "xs", "woa", "woa_s", "o")


def woa_lds(S: int):
    """The group's LDS: the 8 waves' accumulator tiles (``attn_back._lds_struct(S, 1)``: 8 KB at 7 rows)."""
    return AB._lds_struct(S, 1)


def woa_ctx(S: int, tid, u, lds, a: dict, o_cm: int = 0, stamps=0):
    """The context of ``attn_back``'s phase A on prequantized input (``inp="mx"``). ``a``: Int64 addresses
    ``xq``, ``xs``, ``woa``, ``woa_s``, ``o``; ``lds``: the group's LDS view (``.red.ptr``)."""
    args = dict(
        x=a["xq"],
        xs=a["xs"],
        xstride=a.get("xstride", 0),
        pos=a["xs"],
        cos=a.get("cos", 0),
        sin=a.get("sin", 0),
        cos_bytes=a.get("cos_bytes", 0),
        woa=a["woa"],
        woa_s=a["woa_s"],
        o=a["o"],
        stamps=stamps,
    )
    c = AB._context(S, tid, u, lds, args, False, AB._opts(), "mx")
    c["o_cm"] = o_cm
    return c


@traced
def a_store_cm(c, ld, accs):
    """``attn_back.a_store`` (plain o rows) with o's store policy ``c["o_cm"]``."""
    S, NT = c["S"], c["NT"]
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    for nt in range_constexpr(NT):
        fx.ptr_store(accs[nt], red + ((nt * WAVES + wave) * 64 + lane) * 4)
    gpu.barrier()
    g, ru = ld["g"], ld["ru"]
    hp = AB.A_ROWS // 2  # row pairs a unit
    if tid < S * hp:
        t = tid // hp
        rp = tid % hp
        rr = red + (t // 16) * AB.RED_WORDS
        v0 = AB.row_sum_t(rr, 2 * rp, t % 16)
        v1 = AB.row_sum_t(rr, 2 * rp + 1, t % 16)
        word = bf16_pair(v0, v1).bitcast(fx.Int32)
        pair = t * (AB.KB // 2) + (g * AB.R + ru * AB.A_ROWS) // 2 + rp
        bo.buffer_store(word, rsrc(c["args"]["o"]), pair, cache_modifier=c["o_cm"])
    gpu.barrier()


def woa_body(c, u):
    """Task u (0 .. 255): the unit's xq / xs operands and wo_a rows, 4 scaled MFMAs a token tile, the 8 heads
    summed in LDS in head order -> bf16 o rows (no wait)."""
    ld = AB.a_loads_mx(c, u)
    AB.pin()
    accs = AB.a_mfmas(c, ld, None)
    a_store_cm(c, ld, accs)


def a_x_loads_mx_cm(c, u, x_cm=0):
    """The xq / xs half of ``attn_back.a_loads_mx`` (unit u's B operands and their e8m0 codes) with the loads'
    cache policy ``x_cm`` (0: the stage launch's plain loads; CM_DEV: the attention group of the same launch wrote them)."""
    a, S, NT = c["args"], c["S"], c["NT"]
    lane, wave = c["lane"], c["wave"]
    s16 = lane % 16
    j = lane // 16
    g = u // (AB.A_UNITS // AB.G)
    ru = u % (AB.A_UNITS // AB.G)
    r_q = rsrc(a["x"], S * AB.G * AB.D)
    r_e = rsrc(a["xs"], S * AB.G * (AB.D // 128))
    ld = {"q": [], "e": [], "g": g, "ru": ru}
    for nt in range_constexpr(NT):
        t = s16 + 16 * nt
        valid = t < S
        tt = fx.min(t, S - 1)
        row = tt * (AB.G * AB.D // 4) + g * (AB.D // 4) + 128 * wave + 4 * j
        ld["q"].append(
            [
                [
                    fx.Vector(
                        bo.buffer_load(
                            r_q,
                            row + 32 * i + off,
                            vec_width=4,
                            dtype=T.i32,
                            mask=valid,
                            cache_modifier=x_cm,
                        )
                    )
                    for off in (0, 16)
                ]
                for i in range(4)
            ]
        )
        ld["e"].append(
            fx.Int32(
                bo.buffer_load(
                    r_e,
                    tt * (AB.G * AB.D // 128 // 4) + g * (AB.D // 128 // 4) + wave,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=x_cm,
                )
            )
        )
    return ld


def woa_body_after(c, u, issue, done, x_cm):
    """Task u when xq / xs come from an earlier group of the same launch (the attention's MXFP8 epilogue):
    ``h = issue()`` sends the first poll of the producer's done marks, then the wo_a rows go out (they do not
    depend on x; a wave's loads return in issue order, so the first poll is not stuck behind them),
    ``done(h)`` finishes the wait (poll wave, CTA barrier), and only then xq / xs are loaded with ``x_cm``
    (CM_DEV: the producer stored them at device scope before its marks)."""
    h = issue()
    wl = AB.a_loads(c, u, weights_only=True)
    done(h)
    ld = a_x_loads_mx_cm(c, u, x_cm)
    ld["w"], ld["ws"] = wl["w"], wl["ws"]
    AB.pin()
    accs = AB.a_mfmas(c, ld, None)
    a_store_cm(c, ld, accs)


# ---------------------------------------------------------------- tail: wo_b + TP8 sum + boundary B
TAIL_SLICES = AB.SPLIT_B_CTAS  # 224 (= boundary B's slices, the sum's 32-column blocks)
TAIL_ARGS = (
    "o",
    "wob",
    "wob_s",
    "res_in",
    "post_in",
    "comb_in",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "norm_w",
    "res_out",
    "x_out",
    "post_out",
    "comb_out",
    "attn_out",
    "mbox",
)


def tail_opts(S: int, opts=None):
    """``build_wob_mhc``'s option resolution (the v2 / agd / arw path, red2 up to 14 rows, rd from 21)."""
    opts = dict(opts or {})
    opts.setdefault("v2", 1)
    assert int(opts["v2"]) == 1 and not int(opts.get("xr", 0)), "the v2 / agd path only"
    opts["dist"] = 0
    rd = MA.rd_of(S, opts)
    opts["rd"] = int(rd)
    if rd:
        opts["red2"] = 0
    return opts


def tail_tasks(S: int) -> int:
    return TAIL_SLICES + S


def tail_lds(S: int):
    """The group's LDS (the stage launch's ``build_wob_mhc`` struct, the epoch word apart: 25.8 KB at 7 rows)."""
    NT = (S + 15) // 16

    @fx.struct
    class TailLds:
        red: fx.Array[fx.Float32, NT * KM.WAVES * 64 * 4, 16]
        gsum: fx.Array[fx.Float32, KM.WAVES * 16, 16]
        msum: fx.Array[fx.Float32, KM.WAVES * 40, 16]
        misc: fx.Array[fx.Float32, 64, 16]
        gpart: fx.Array[fx.Float32, NT * 8 * 16 * 12, 16]
        gl: fx.Array[fx.Float32, 4 * 32 * 5 + 4, 16]
        xl: fx.Array[fx.Int32, S * 16, 16]
        wred: fx.Array[fx.Float32, 2 * NT * AB.RED_WORDS, 16]

    return TailLds


def tail_set_numerics(opts):
    """Trace time, before a tail body is traced: the boundary's numerics flags (module globals of
    ``mhc_boundary_kernel``; every boundary of a launch uses the same)."""
    KM._set_lt(
        bool(int(opts.get("lt", 1))),
        bool(int(opts.get("ipack", 0))),
        int(opts.get("fr", 0)),
        int(opts.get("gf", 0)),
    )


def tail_ctx(
    S,
    tid,
    bid,
    lds,
    a,
    ep,
    peer_buf,
    opts,
    o_cm=0,
    region_off=0,
    stamps=0,
    xrow=0,
    grid=None,
    in_cm=0,
    out_cm=0,
    tile_sync=False,
):
    """The tail's context (the stage launch's ``_kwm_body``). ``ep``: the launch epoch (from the launch);
    ``peer_buf`` = (sym, peers, rank, tp, half): this rank's peer buffer, the table of the ranks' bases, the
    rank, TP, the bytes of a parity half; ``region_off``: the byte offset of this group's sentinel regions in a
    parity half (the boundary's layout: RS, then AG at ``sent_bytes(S, tp) // 2``). ``bid`` is the CTA's id (only the
    profiling stamps read it). ``in_cm`` / ``out_cm``: the policies of boundary A's outputs' loads (A.residual /
    post / comb) and of boundary B's outputs' stores (B.residual / x / post / comb), ``boundary_stages``."""
    sym, peers, rank, tp, half = peer_buf
    rd = bool(opts["rd"])
    NB = TAIL_SLICES
    NT = (S + 15) // 16
    if grid is None:
        grid = NB + S
    par = fx.Int64(ep & 1) * fx.Int64(half)
    if const_expr(region_off):
        par = par + fx.Int64(region_off)
    peer = [load_ptr64(peers, p) + par for p in range(tp)]
    own_o = sym + (fx.Int64((ep + 1) & 1) * fx.Int64(half))
    if const_expr(region_off):
        own_o = own_o + fx.Int64(region_off)
    c = {
        "S": S,
        "NB": NB,
        "NT": NT,
        "COLS": 32,
        "tid": tid,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "gsum": lds.gsum.ptr,
        "msum": lds.msum.ptr,
        "misc": lds.misc.ptr,
        "gpart": lds.gpart.ptr,
        "xl": lds.xl.ptr,
        "W": KM.rec_width(opts),
        "red2": KM.red2_of(opts),
        "lg": KM.lg_of(opts),
        "lgq": int(opts.get("lgq", 1)),
        "gl": lds.gl.ptr,
        "pk": 1,
        "es": 0 if rd else int(opts.get("es", 1)),
        "rd": rd,
        "ps": int(opts.get("ps", 0)),
        "v2": 1,
        "agd": True,
        "xrow": xrow,
        "own_o": own_o,
        "sep": int(opts.get("sep", 0)),
        "pb": 0,
        "sb": 0,
        "lr": int(opts.get("lr", 0)),
        "arw": 1,
        "tag": (ep << 1) | 1,
        "ep": ep,
        "cta": bid,
        "NCTA_ALL": grid,
        "prof": int(opts.get("prof", 0)),
        "stamps": stamps,
        "mbox": a["mbox"],
        "epoch": a.get("epoch", 0),
        "part": 0,
        "rank": rank,
        "tp": tp,
        "peer": peer,
        "own": sym + par,
        "attn_out": a["attn_out"],
        # no attn_out store without an attn_out tensor: a group handed the Python int 0 (the layer launch's
        # wob, the draft's fused tail, batch 2's post) would store the all-gathered rows through a null-based
        # buffer descriptor (addresses 0 .. ~100 KB: a GPU page fault at the first launch)
        "write_ao": bool(int(opts.get("ao", 1)))
        and not (isinstance(a["attn_out"], int) and a["attn_out"] == 0),
        "args": dict(
            x=0,
            res_in=a["res_in"],
            post_in=a["post_in"],
            comb_in=a["comb_in"],
            fn=a["hc_fn"],
            scale=a["hc_scale"],
            base=a["hc_base"],
            norm_w=a["norm_w"],
            res_out=a["res_out"],
            x_out=a["x_out"],
            post_out=a["post_out"],
            comb_out=a["comb_out"],
        ),
    }
    # attn_back's phase-B context of this slice (its own LDS for the wave sums)
    cw = AB._context(
        S,
        tid,
        fx.min(bid, NB - 1),
        BM._LdsView(lds.wred.ptr),
        dict(
            o=a["o"],
            wob=a["wob"],
            wob_s=a["wob_s"],
            xstride=0,
            cos_bytes=0,
            stamps=stamps,
        ),
        False,
        AB._opts(),
    )
    cw["o_cm"] = o_cm
    c["wob"] = cw
    c["in_cm"] = in_cm
    c["out_cm"] = out_cm
    c["tile_sync"] = bool(
        tile_sync
    )  # S > 16 only: a CTA barrier between the slice's row tiles (boundary_stages)
    return c


def b_x_loads_cm(c):
    """``attn_back.b_x_loads`` with o's load policy ``c["o_cm"]``: this wave's o columns (bf16) of every token
    tile and K step: [nt][i] -> 4 dwordx4."""
    r_o = rsrc(c["args"]["o"], c["S"] * AB.KB * 2)
    out = []
    for nt in range_constexpr(c["NT"]):
        steps = []
        for i in range_constexpr(AB.B_STEPS):
            valid, base = AB.b_x_offsets(c, nt, i)
            steps.append(
                [
                    fx.Vector(
                        bo.buffer_load(
                            r_o,
                            base + off,
                            vec_width=4,
                            dtype=T.i32,
                            mask=valid,
                            cache_modifier=c["o_cm"],
                        )
                    )
                    for off in (0, 4, 32, 36)
                ]
            )
        out.append(steps)
    return out


@traced
def stage_slice_wob(c, b):
    """``attn_back_mhc.stage_slice_wob`` (the slice's partial from this launch's wo_b of tiles 2 b, 2 b + 1,
    its sum over the ranks, the boundary's slice stage), o's loads with ``c["wob"]["o_cm"]``, the boundary's
    inputs / outputs with ``c["in_cm"]`` / ``c["out_cm"]`` (``boundary_stages``)."""
    wave = c["wave"]
    cw = c["wob"]
    if const_expr(c["agd"]):
        MA.rearm_other(c, b)
    # wo_b's loads first (o of every row, the 32 wo_b rows), then the boundary slice's (loads complete in order)
    xs = b_x_loads_cm(cw)
    AB.pin()
    wts = [AB.b_w_loads(cw, n) for n in (2 * b, 2 * b + 1)]
    AB.pin()
    pre = PBND.slice_loads_v2_cm(c, b, x_later=True)
    xv = [
        [(AB.f32x16(v[0], v[1]), AB.f32x16(v[2], v[3])) for v in steps] for steps in xs
    ]
    tots = AB.b_compute(cw, xv, wts)
    AB.wob_to_lds(cw, tots)
    octs = BM._wob_octs(c, b)
    KM.stamp(c, 6)
    if const_expr(4 * c["S"] > 64):
        MA._push_owner_split(c, b, octs)
    else:
        if wave == KM.WAVES - 1:
            MA._push_tile(c, b, octs)
            if b // MA.SCHUNKS == c["rank"]:
                MA._owner_tile(c, b)
    MA.ar_gather(c, b)
    gpu.barrier()
    KM.stamp(c, 7)
    PBND.stage_slice_v2_cm(c, b, pre=KM.with_x(pre, MA.x_from_lds(c, b)))


def slice_wob_weights(c, b):
    """``stage_slice_wob``'s first part when o (and A.*) come from earlier groups of the same launch: the boundary's
    re-arm of the other parity half's words and the slice's 32 wo_b rows (two tiles) -- nothing of this launch's -- so
    they are in flight while the slice waits for o; ``slice_wob_rest`` then loads o and the boundary's inputs."""
    cw = c["wob"]
    if c["agd"]:
        MA.rearm_other(c, b)
    wts = [AB.b_w_loads(cw, n) for n in (2 * b, 2 * b + 1)]
    AB.pin()
    return wts


@traced
def slice_wob_rest(c, b, wts):
    """``stage_slice_wob`` after ``slice_wob_weights`` and the wait: o's loads, the boundary slice's loads, then the
    same compute / sum / slice stage (the arithmetic and its order are ``stage_slice_wob``'s)."""
    wave = c["wave"]
    cw = c["wob"]
    xs = b_x_loads_cm(cw)
    AB.pin()
    pre = PBND.slice_loads_v2_cm(c, b, x_later=True)
    xv = [
        [(AB.f32x16(v[0], v[1]), AB.f32x16(v[2], v[3])) for v in steps] for steps in xs
    ]
    tots = AB.b_compute(cw, xv, wts)
    AB.wob_to_lds(cw, tots)
    octs = BM._wob_octs(c, b)
    KM.stamp(c, 6)
    if const_expr(4 * c["S"] > 64):
        MA._push_owner_split(c, b, octs)
    else:
        if wave == KM.WAVES - 1:
            MA._push_tile(c, b, octs)
            if b // MA.SCHUNKS == c["rank"]:
                MA._owner_tile(c, b)
    MA.ar_gather(c, b)
    gpu.barrier()
    KM.stamp(c, 7)
    PBND.stage_slice_v2_cm(c, b, pre=KM.with_x(pre, MA.x_from_lds(c, b)))


def tail_row(c, t):
    """Row task t of the tail (boundary B's row stage)."""
    PBND.stage_row_ar_v2_cm(c, t)


@traced
def tail_body(c, u):
    """Task u: slice u (u < 224) or row u - 224. The waits (all under the launch's guard; the group must be
    resident: the slices' red2 sums wait on every slice):
      slice  owner RS (``rs (owner)``), its block's AG (``ag (slice gather)``), red2 mailbox pairs of every slice;
      row    its row of every block's AG (``ag (row CTA)``), the red2 sums (``mbox``), wave 0's gates (LDS flag)."""
    NB = c["NB"]
    if u < NB:
        stage_slice_wob(c, u)
    else:
        PBND.stage_row_ar_v2_cm(c, u - NB)
