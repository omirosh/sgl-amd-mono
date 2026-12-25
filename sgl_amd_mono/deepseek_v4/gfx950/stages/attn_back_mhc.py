# SPDX-License-Identifier: Apache-2.0
"""wo_b + the TP8 sum + boundary B in one launch: the attention half layer's tail, after wo_a.

    in:     o [S, 2048] bf16 (wo_a's output on this rank), boundary A's residual / post / comb; the weights of
            wo_b and of boundary B
    launch: wo_b of o (attn_back's phase B, per1x128 + FP8 MFMA) on slice CTA b = columns
            32 b .. 32 b + 31 (= the all-reduce's block b = the boundary's slice b), the block pushed straight from the
            wave sums in LDS to its owner rank (the two-shot sentinel all-reduce), then the fused boundary B (v2:
            slice CTAs 0..223 gather their block of attn_out and run the slice stage; row CTAs 224 .. 224 + S - 1
            run the row stage) -> B.residual, B.x, B.post, B.comb (+ attn_out)

``build_wob_mhc`` builds the launch. The draft's tail runs it on the draft's wo_a output (``t1/draft_stage.py``);
the layer launches run the same stages as groups of their own (``t1/post_attention.py``).

stock: per1x128, CK wo_b, aiter CustomAllreduce, mhc_post_pre (5 launches: mhc_post_pre is two).

The sum's steps and the row stage are ``mhc_boundary_ar``'s (the ``v2`` / ``agd`` / ``arw`` path); the slice
stage is here: its partial octs come from this launch's wo_b.
"""

import hashlib

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.ops import CM_DEV, load_ptr64
from sgl_amd_mono.common.plan import kernel_sources

from . import attn_back as AB
from . import mhc_boundary_ar as MA
from . import mhc_boundary_kernel as KM
from .compat import traced


def _wob_octs(c, b):
    """This slice's partial octs, from the wo_b wave sums in LDS: lane's (t, o) = ((lane + 64 k) // 4, % 4)."""
    S, lane = c["S"], c["lane"]
    cw = c["wob"]
    out = []
    for k in range((4 * S + 63) // 64):
        idx = lane + 64 * k
        out.append(AB.wob_oct(cw, fx.min(idx // 4, S - 1), idx % 4))
    return out


@traced
def stage_slice_wob(c, b):
    """Slice b: its partial computed here (wo_b of tiles 2 b, 2 b + 1), the push and the ranks' sum of its tile,
    then the boundary's slice stage on the gathered x."""
    wave = c["wave"]
    cw = c["wob"]
    if const_expr(c["agd"]):
        MA.rearm_other(c, b)
    # wo_b's loads first (o of every row, the 32 wo_b rows), then the boundary slice's (loads complete in order)
    xs = AB.b_x_loads(cw)
    AB.pin()
    wts = [AB.b_w_loads(cw, n) for n in (2 * b, 2 * b + 1)]
    AB.pin()
    pre = KM.slice_loads_v2(c, b, x_later=True)
    xv = [
        [(AB.f32x16(v[0], v[1]), AB.f32x16(v[2], v[3])) for v in steps] for steps in xs
    ]
    tots = AB.b_compute(cw, xv, wts)
    AB.wob_to_lds(cw, tots)
    octs = _wob_octs(c, b)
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
    KM.stage_slice_v2(c, b, pre=KM.with_x(pre, MA.x_from_lds(c, b)))


@traced
def run_wob(c, bid, ep, ncta):
    NB = c["NB"]
    if bid < NB:
        stage_slice_wob(c, bid)
    else:
        MA.stage_row_ar_v2(c, bid - NB)
    KM.arrive(c, ep, ncta)


def build_wob_mhc(S: int, tp: int, half: int, opts: dict | None = None):
    """launch(o, wob, wob_s, sym, peers, rank, res_in, post_in, comb_in, fn, scale, base, norm_w, res_out, x_out,
    post_out, comb_out, attn_out, mbox, epoch, stamps, xrow)."""
    opts = dict(opts or {})
    opts.setdefault("v2", 1)
    assert int(opts["v2"]) == 1 and not int(opts.get("xr", 0)), "the v2 / agd path only"
    opts["dist"] = 0
    rd = MA.rd_of(S, opts)
    opts["rd"] = int(rd)
    if rd:
        opts["red2"] = 0
    lt_flag = bool(int(opts.get("lt", 1)))
    write_ao = bool(int(opts.get("ao", 1)))
    NB = KM.slices_of(opts)
    NT = (S + 15) // 16
    assert KM.cols_of(opts) == 32 and 1 <= S <= 28 and NB == AB.SPLIT_B_CTAS
    grid = NB + S
    bopts = AB._opts()
    stop = KM.guard_stop()
    keyed = (
        S,
        tp,
        half,
        NB,
        tuple(sorted(opts.items())),
        tuple(sorted(bopts.items())),
        KM.SOURCES,
        MA._SRC,
        AB.SOURCES,
        _SRC,
        stop,
        SOURCES,
    )
    name = (
        f"dsv4_attn_back_mhc_s{S}_g{int(stop)}_"
        f"{hashlib.sha256(repr(keyed).encode()).hexdigest()[:8]}"
    )

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, NT * KM.WAVES * 64 * 4, 16]
        gsum: fx.Array[fx.Float32, KM.WAVES * 16, 16]
        msum: fx.Array[fx.Float32, KM.WAVES * 40, 16]
        misc: fx.Array[fx.Float32, 64, 16]
        gpart: fx.Array[fx.Float32, NT * 8 * 16 * 12, 16]
        gl: fx.Array[fx.Float32, 4 * 32 * 5 + 4, 16]
        xl: fx.Array[fx.Int32, S * 16, 16]
        wred: fx.Array[fx.Float32, 2 * NT * AB.RED_WORDS, 16]
        ep: fx.Array[fx.Int32, 4, 16]  # the launch epoch thread 0 read

    @flyc.kernel(name=name, known_block_size=[KM.THREADS, 1, 1])
    def kwm(
        o: Int64,
        wob: Int64,
        wob_s: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        fn: Int64,
        scale: Int64,
        base: Int64,
        norm_w: Int64,
        res_out: Int64,
        x_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        attn_out: Int64,
        mbox: Int64,
        epoch: Int64,
        stamps: Int64,
        xrow: Int64,
    ):
        _ = keyed
        KM._set_lt(
            lt_flag,
            bool(int(opts.get("ipack", 0))),
            int(opts.get("fr", 0)),
            int(opts.get("gf", 0)),
        )
        # every wait under the guard (the boundary's peer buffer: the flags at 2 half)
        with KM._guard.scope(
            KM._guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                stop=stop,
            )
        ):
            _kwm_body(
                o,
                wob,
                wob_s,
                sym,
                peers,
                rank,
                res_in,
                post_in,
                comb_in,
                fn,
                scale,
                base,
                norm_w,
                res_out,
                x_out,
                post_out,
                comb_out,
                attn_out,
                mbox,
                epoch,
                stamps,
                xrow,
            )

    def _kwm_body(
        o,
        wob,
        wob_s,
        sym,
        peers,
        rank,
        res_in,
        post_in,
        comb_in,
        fn,
        scale,
        base,
        norm_w,
        res_out,
        x_out,
        post_out,
        comb_out,
        attn_out,
        mbox,
        epoch,
        stamps,
        xrow,
    ):
        lds = fx.SharedAllocator().allocate(Lds).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        # thread 0 reads the epoch once, every wave takes it from LDS after a CTA barrier
        ep = KM.XE.read_epoch(
            lambda: KM.ld_i32(epoch, KM.EPOCH_WORD, 1, CM_DEV), tid, lds.ep.ptr
        )
        par = fx.Int64(ep & 1) * fx.Int64(half)
        peer = [load_ptr64(peers, p) + par for p in range(tp)]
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
            "own_o": sym + (fx.Int64((ep + 1) & 1) * fx.Int64(half)),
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
            "mbox": mbox,
            "epoch": epoch,
            "part": 0,
            "rank": rank,
            "tp": tp,
            "peer": peer,
            "own": sym + par,
            "attn_out": attn_out,
            "write_ao": write_ao,
            "args": dict(
                x=0,
                res_in=res_in,
                post_in=post_in,
                comb_in=comb_in,
                fn=fn,
                scale=scale,
                base=base,
                norm_w=norm_w,
                res_out=res_out,
                x_out=x_out,
                post_out=post_out,
                comb_out=comb_out,
            ),
        }
        # attn_back's phase-B context of this slice (its own LDS for the wave sums)
        cw = AB._context(
            S,
            tid,
            fx.min(bid, NB - 1),
            _LdsView(lds.wred.ptr),
            dict(o=o, wob=wob, wob_s=wob_s, xstride=0, cos_bytes=0, stamps=stamps),
            False,
            bopts,
        )
        c["wob"] = cw
        KM.stamp(c, 0)
        run_wob(c, bid, ep, grid)

    @flyc.jit
    def launch(
        o: Int64,
        wob: Int64,
        wob_s: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        fn: Int64,
        scale: Int64,
        base: Int64,
        norm_w: Int64,
        res_out: Int64,
        x_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        attn_out: Int64,
        mbox: Int64,
        epoch: Int64,
        stamps: Int64,
        xrow: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        kwm(
            o,
            wob,
            wob_s,
            sym,
            peers,
            rank,
            res_in,
            post_in,
            comb_in,
            fn,
            scale,
            base,
            norm_w,
            res_out,
            x_out,
            post_out,
            comb_out,
            attn_out,
            mbox,
            epoch,
            stamps,
            xrow,
        ).launch(grid=(grid,), block=(KM.THREADS,), stream=stream)

    return launch


SOURCES = kernel_sources(__name__)
_SRC = SOURCES


class _LdsView:
    """What ``attn_back._context`` reads off its LDS struct: ``.red.ptr``."""

    def __init__(self, ptr):
        self.red = type("R", (), {"ptr": ptr})()
