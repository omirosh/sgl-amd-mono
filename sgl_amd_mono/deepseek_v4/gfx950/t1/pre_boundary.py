# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1) phase groups: the mHC boundary A at the start of a layer -- alone (the stage launch's ``mhc_boundary``,
``stages/mhc_boundary_kernel.build_mhc``) or with the previous layer's FFN sum over the 8 ranks in front of it
(the down + boundary A group of ``post_ffn.py``: the two-shot sentinel sum of ``stages/allreduce.py``, then the
boundary's stages).

The stage launch's build already keeps its stages at module level (``stage_slice_v2`` / ``stage_row``); the
closure part was only the launch shell (``_kmhc_body``: the context, the form-C epoch read) and the role
dispatch with the epoch's arrival (``run_mhc``). Here the dispatch is ``mhc_body(c, u)`` without the arrival (a
layer launch has one epoch and one arrival of its own), and ``build_single`` rebuilds the stage launch from it
(dispatch + ``arrive``) so that the machine code can be checked against the stage launch's byte for byte.

Group contract (layer launch):
  - ``n_cta`` = NB + S = 224 + 7; ``resident``: with 7 rows the slices run the two-level reduction (``red2``:
    every slice's waves poll the other slices' partials, any index) and the row tasks poll the slices: the 231
    tasks must run at the same time, one a CTA.
  - task u < 224 = slice u (columns 32 u .. 32 u + 31), u >= 224 = row u - 224.
  - ``c["tag"]`` = (ep << 1) | 1 from the layer's epoch, ``c["mbox"]`` the group's mailbox.
  - the ``_ar`` variant also waits on the 7 other ranks (system scope; the guard carries the peers' flags).
"""

import hashlib
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64

from sgl_amd_mono.common.ops import CM_DEV
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.deepseek_v4.gfx950.stages import mhc_boundary_kernel as KM

traced = KM.traced
SOURCES = kernel_sources(__name__)


@traced
def mhc_body(c, u):
    """The stage launch's ``run_mhc`` (ROLE_BOTH) without the epoch's arrival: slice u, or row u - NB."""
    NB = c["NB"]
    sl = c["slice_fn"]
    if u < NB:
        sl(c, u)
    else:
        c["row_fn"](c, u - NB)


def mhc_opts(S: int, opts=None) -> dict:
    """The options the stage launch's glue builds the boundary with (``MhcBoundary.__init__``)."""
    opts = dict(opts or {})
    if "rd" not in opts and not int(opts.get("dist", 0)) and S >= 14:
        opts["rd"] = 1
    opts.pop("two", None)
    return opts


def mhc_ctx(S, opts, lds, tid, bid, ep, args, stamps, mbox, epoch):
    """The stage context the stage launch's ``_kmhc_body`` builds (``bid`` = the task index; ``ep`` = the launch epoch)."""
    NB = KM.slices_of(opts)
    NT = (S + 15) // 16
    dist = int(opts.get("dist", 0))
    slice_fn = (
        KM.stage_slice_v3
        if dist
        else (KM.stage_slice_v2 if KM.cols_of(opts) == 32 else KM.stage_slice)
    )
    row_fn = KM.stage_row_v3 if dist else KM.stage_row
    return {
        "S": S,
        "NB": NB,
        "NT": NT,
        "COLS": KM.cols_of(opts),
        "slice_fn": slice_fn,
        "row_fn": row_fn,
        "sb": int(opts.get("sb", 0)),
        "sep": int(opts.get("sep", 0)),
        "pk": int(opts.get("pk", 1))
        and (KM.red2_of(opts) or int(opts.get("rd", 0)))
        and not int(opts.get("dist", 0)),
        "rd": int(opts.get("rd", 0)) and not int(opts.get("dist", 0)),
        "es": int(opts.get("es", 1))
        and KM.red2_of(opts)
        and not int(opts.get("dist", 0))
        and KM.LT_OPT(opts),
        "pb": int(opts.get("pb", 0)),
        "lr": int(opts.get("lr", 0)),
        "W": KM.rec_width(opts),
        "red2": KM.red2_of(opts),
        "lg": KM.lg_of(opts),
        "lgq": int(opts.get("lgq", 1)),
        "gl": lds.gl.ptr,
        "gpart": lds.gpart.ptr,
        "tid": tid,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "gsum": lds.gsum.ptr,
        "msum": lds.msum.ptr,
        "misc": lds.misc.ptr,
        "tag": (ep << 1) | 1,
        "ep": ep,
        "cta": bid,
        "NCTA_ALL": NB + S,
        "prof": int(opts.get("prof", 0)),
        "stamps": stamps,
        "mbox": mbox,
        "epoch": epoch,
        "args": args,
    }


def mhc_lds_words(S, opts):
    """(name, f32 / i32 words) of the stage launch's boundary LDS struct, in order."""
    NT = (S + 15) // 16
    return (
        ("red", NT * (2 if KM.cols_of(opts) == 128 else 1) * KM.WAVES * 64 * 4),
        ("gsum", KM.WAVES * 16),
        ("msum", KM.WAVES * 40),
        ("gpart", NT * 8 * 16 * 12),
        ("gl", 4 * 32 * 5 + 4),
        ("misc", 64),
        ("ep", 4),
    )


def lds_bytes(words):
    n = 0
    for _name, w in words:
        n = -(-n // 16) * 16 + 4 * w
    return n


@dataclass(frozen=True)
class MhcGroup:
    name: str
    n_cta: int
    lds_bytes: int
    resident: bool
    needs: tuple
    gives: tuple
    peers: bool


def groups(S=7, opts=None):
    opts = mhc_opts(S, opts)
    NB = KM.slices_of(opts)
    return (
        MhcGroup(
            "mhc_a",
            NB + S,
            lds_bytes(mhc_lds_words(S, opts)),
            True,
            ("in.hidden_states", "in.prev_residual", "in.prev_post", "in.prev_comb"),
            ("A.residual", "A.x", "A.post", "A.comb"),
            False,
        ),
        MhcGroup(
            "mhc_ar_a",
            NB + S,
            None,
            True,
            (
                "ffn.partial (this rank)",
                "in.prev_residual",
                "in.prev_post",
                "in.prev_comb",
            ),
            ("A.residual", "A.x", "A.post", "A.comb", "ffn.sum"),
            True,
        ),
    )


# ---------------------------------------------------------------- one group alone = the stage launch
def build_single(S: int, opts=None, stem="dsv4_ka_mhc"):
    """The stage launch's ``build_mhc(S, opts, ROLE_BOTH)`` with ``mhc_body``: launch(x, res_in, post_in, comb_in, fn, scale,
    base, norm_w, res_out, x_out, post_out, comb_out, mbox, epoch, stamps)."""
    opts = dict(opts or {})
    lt_flag = bool(int(opts.get("lt", 1)))
    ipack_flag = bool(int(opts.get("ipack", 0)))
    NB = KM.slices_of(opts)
    NT = (S + 15) // 16
    assert 1 <= S <= 32 and NB % KM.WAVES == 0
    role = KM.ROLE_BOTH
    grid, first, ncta = NB + S, 0, NB + S
    stop = KM.guard_stop()
    keyed = (S, NB, role, tuple(sorted(opts.items())), SOURCES, stop, stem)
    dist = int(opts.get("dist", 0))
    assert not dist or KM.cols_of(opts) == 32
    vtag = hashlib.sha256(repr(keyed).encode()).hexdigest()[:8]
    name = f"{stem}_s{S}_r{role}_g{int(stop)}_{vtag}"

    @fx.struct
    class Lds:
        red: fx.Array[
            fx.Float32,
            NT * (2 if KM.cols_of(opts) == 128 else 1) * KM.WAVES * 64 * 4,
            16,
        ]
        gsum: fx.Array[fx.Float32, KM.WAVES * 16, 16]
        msum: fx.Array[fx.Float32, KM.WAVES * 40, 16]
        gpart: fx.Array[fx.Float32, NT * 8 * 16 * 12, 16]
        gl: fx.Array[fx.Float32, 4 * 32 * 5 + 4, 16]
        misc: fx.Array[fx.Float32, 64, 16]
        ep: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(name=name, known_block_size=[KM.THREADS, 1, 1])
    def kmhc(
        x: Int64,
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
        mbox: Int64,
        epoch: Int64,
        stamps: Int64,
    ):
        _ = keyed
        KM._set_lt(lt_flag, ipack_flag, int(opts.get("fr", 0)), int(opts.get("gf", 0)))
        with KM._guard.scope(KM._guard.Guard(epoch, stop=stop)):
            _kmhc_body(
                x,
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
                mbox,
                epoch,
                stamps,
            )

    def _kmhc_body(
        x,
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
        mbox,
        epoch,
        stamps,
    ):
        lds = fx.SharedAllocator().allocate(Lds).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x) + first
        ep = KM.XE.read_epoch(
            lambda: KM.ld_i32(epoch, KM.EPOCH_WORD, 1, CM_DEV), tid, lds.ep.ptr
        )
        c = mhc_ctx(
            S,
            opts,
            lds,
            tid,
            bid,
            ep,
            dict(
                x=x,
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
            stamps,
            mbox,
            epoch,
        )
        KM.stamp(c, 0)
        mhc_body(c, bid)
        if const_expr(ncta > 0):
            KM.arrive(c, ep, ncta)

    @flyc.jit
    def launch(
        x: Int64,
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
        mbox: Int64,
        epoch: Int64,
        stamps: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        kmhc(
            x,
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
            mbox,
            epoch,
            stamps,
        ).launch(grid=(grid,), block=(KM.THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- the group of a layer launch
try:  # the assembler's runtime (the layer launch's groups below need it)
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR  # noqa: F401
except ImportError:  # the single-launch builds above do not need it
    LR = None

from aiter.ops.flydsl.kernels import buffer_ops as _bo  # noqa: E402

from sgl_amd_mono.common.ops import rsrc as _rsrc  # noqa: E402


def _st_dev(addr, off, v, cm=0):
    """``KM.st`` with device scope (``CM_DEV``) where the call gave the default policy: the boundary's outputs
    (A.x, A.residual, A.post, A.comb) are read by later groups of the same launch."""
    _bo.buffer_store(v, _rsrc(addr), off, cache_modifier=cm if cm else CM_DEV)


def swap_st(fn):
    """Trace time: point the boundary module's store helper at ``fn``; returns the previous one."""
    prev = KM.st
    KM.st = fn
    return prev


# ---------------------------------------------------------------- layer 0: SGLang's entry, not the fused boundary
# Layer 0 has no previous FFN (prev_residual None). SGLang runs aiter's mhc_pre without a norm -> the layer input y in
# bf16 (mhc_pre_big_fuse: y = (p0 r0 + p1 r1) + (p2 r2 + p3 r3), each product rounded in its own lane, the four summed
# by DPP quad_perm [1,0,3,2] then [2,3,0,1]), then input_norm = aiter's Triton fused_rms_fp8_group_quant on y:
# nf = rsqrt(sum(y^2) / H + eps), x = (y nf) w in fp32 -> the bf16 x (A.x) and wqkv_a's FP8 operand quantized from the
# fp32 x (per 128: scale = amax / 448, q = x (1 / scale)). On the other layers the fused boundary hands attention the
# bf16 A.x and the FP8 operand is quantized from it (front A's own quant). The first build's row task writes both:
# A.x and the fp32 x into a tensor of its own (span output "A.x32", shared argument L0_X32), which front A of the first
# build quantizes the Triton way. (An output, not a scratch region: the family's scratch layout -- and so every other
# kernel of the family -- stays byte for byte as it was.)
L0_X32 = "ax32"


def _prod(a, b):
    """a b rounded by itself (no fma with the add after it: aiter forms each stream's product in its own lane)."""
    return KM._opaque_f32(a * b)


def fold_first(p, r):
    """y of layer 0 before its bf16 rounding (aiter mhc_pre_big_fuse's order)."""
    return (_prod(r[0], p[0]) + _prod(r[1], p[1])) + (
        _prod(r[2], p[2]) + _prod(r[3], p[3])
    )


def _bf(v):
    """v rounded to bf16 (RNE), as f32."""
    return fx.Float32(fx.Float32(v).to(fx.BFloat16))


def _eight(e):
    """A Triton thread's 8 squares, in the compiled kernel's order: ((s0 + s2) + (s4 + s6)) + ((s1 + s3) + (s5 + s7))."""
    return ((e[0] + e[2]) + (e[4] + e[6])) + ((e[1] + e[3]) + (e[5] + e[7]))


def _tree16(w):
    """The compiled kernel's 16-way tree: [((w0+w8)+(w4+w12)) + ((w2+w10)+(w6+w14))] + [((w1+w9)+(w5+w13)) + ((w3+w11)+(w7+w15))]."""
    return (((w[0] + w[8]) + (w[4] + w[12])) + ((w[2] + w[10]) + (w[6] + w[14]))) + (
        ((w[1] + w[9]) + (w[5] + w[13])) + ((w[3] + w[11]) + (w[7] + w[15]))
    )


@traced
def _wait_gs_flag(c, ptr):
    """Spin until the word at LDS ``ptr`` is this launch's tag (a wave's flag: its two warp sums are in LDS)."""
    tag = c["tag"]
    v = fx.ptr_load(ptr).bitcast(fx.Int32)
    while v != tag:
        rocdl.s_sleep(0)
        v = fx.ptr_load(ptr).bitcast(fx.Int32)


@traced
def row_sumsq_first_nb(c, rbw, live):
    """``row_sumsq_first`` without the CTA barriers, on waves 0..6 only (7 x 64 lanes x 16 columns = H;
    wave 7's Triton warps are the tree's two zeros), so the norm does not wait for wave 7's Sinkhorn.
    Each wave stores its two warp sums, then its flag
    (the launch tag, gsum[16 w + 14]); every wave waits for the 7 flags and sums the same 16-tree itself, in the same
    order: the same bits. Returns nf (every lane)."""
    misc, gs, lane, wave = c["misc"], c["gsum"], c["lane"], c["wave"]
    p = [fx.ptr_load(misc + j) for j in range(KM.HC)]
    sq = []
    for cc in range_constexpr(16):
        y = _bf(fold_first(p, [KM.bf_at(rbw[i], cc) for i in range(KM.HC)]))
        sq.append(KM._opaque_f32(y * y))
    z = fx.Float32(0.0)
    ev = live.select(_eight(sq[0:8]), z)
    od = live.select(_eight(sq[8:16]), z)
    ev = KM.butterfly(ev, (4, 2, 1))
    od = KM.butterfly(od, (4, 2, 1))
    r = ev + od
    wsum = KM.butterfly(r, (8, 16))
    if (lane == 0) | (lane == 32):
        fx.ptr_store(wsum, gs + (wave * 16 + 12 + lane // 32))
    rocdl.s_waitcnt(lgkmcnt=0)  # the sums before the flag
    if lane == 0:
        fx.ptr_store(c["tag"].bitcast(fx.Float32), gs + (wave * 16 + 14))
    for w in range_constexpr(KM.WAVES - 1):
        _wait_gs_flag(c, gs + (w * 16 + 14))
    ws = [fx.ptr_load(gs + ((i // 2) * 16 + 12 + i % 2)) for i in range(14)] + [z, z]
    tot = _tree16(ws)
    return KM.hw_rsq(tot / fx.Float32(float(KM.H)) + fx.Float32(KM.EPS))


def row_norm_first(
    c, t, rbw, wv, nf=None
):  # plain (inlined): its loops are trace-time ones, as the stage launch's row_norm
    """Layer 0, threads < 448: x = (bf16(y) nf) w of 16 columns in fp32 -> the scratch buffer (front A's FP8 operand);
    bf16(x) -> A.x."""
    a, misc, k = c["args"], c["misc"], c["tid"]
    p = [fx.ptr_load(misc + j) for j in range(KM.HC)]
    if nf is None:
        nf = fx.ptr_load(misc + 4)
    ws = KM.unpack16(wv)
    outs = []
    for cc in range(16):
        y = _bf(fold_first(p, [KM.bf_at(rbw[i], cc) for i in range(KM.HC)]))
        outs.append((y * nf) * ws[cc])
    words = KM.pack_bf16(outs)
    for h in range(2):
        KM.st(
            a["x_out"],
            t * (KM.H // 2) + k * 8 + 4 * h,
            fx.Vector.from_elements(words[4 * h : 4 * h + 4], fx.Int32),
        )
    for q in range(4):
        KM.st(
            a["x32"],
            t * KM.H + k * 16 + 4 * q,
            fx.Vector.from_elements(
                [fx.Float32(outs[4 * q + d]).bitcast(fx.Int32) for d in range(4)],
                fx.Int32,
            ),
        )


@traced
def stage_row_first(c, t, pre=None):
    """Layer 0's row task: the stage launch's ``stage_row`` (early-Sinkhorn path: phase A, the slices' partial mixes, the
    gates, the Sinkhorn) with SGLang's layer-0 input norm (``row_sumsq_first`` / ``row_norm_first``) in place of the
    fused boundary's."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    if const_expr(pre is None):
        pre = KM.row_loads(c, t)
    rr, xv, pv, cv, wv = pre
    live = tid < KM.ROW_THREADS
    vals, rbw = KM.row_phase_a(c, rr, xv, pv, cv)
    vals = [
        KM.butterfly(live.select(v, fx.Float32(0.0)), (32, 16, 8, 4, 2, 1))
        for v in vals
    ]
    if lane == 0:
        KM.store_gsum(c, vals)
        fx.ptr_store(
            fx.Float32(0.0), c["gsum"] + (wave * 16 + 14)
        )  # this wave's Σy² flag
    KM._clear_flag(c)
    gpu.barrier()
    e = fx.min(lane, len(KM.GRAM))
    tot_l = fx.ptr_load(c["gsum"] + e)
    for w in range_constexpr(1, KM.WAVES):
        tot_l = tot_l + fx.ptr_load(c["gsum"] + (w * 16 + e))
    KM.stamp(c, 1)
    if const_expr(c.get("rd", 0)):
        KM.poll_row_direct(c, t)
    elif const_expr(not c["red2"]):
        if lane < KM.MIX:
            KM.poll_row(c, t)
        gpu.barrier()
    KM.stamp(c, 2)
    if wave == 0:
        KM.row_gates(c, t, tot_l)
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.ptr_store(c["tag"].bitcast(fx.Float32), c["misc"] + 6)
    if wave == KM.WAVES - 1:
        KM.sinkhorn_early(c, t, tot_l)
    KM.wait_lds_flag(c)
    # waves 0..6 sum and normalize while wave 7 runs the Sinkhorn (no CTA barrier between them)
    if wave < KM.WAVES - 1:
        nf = row_sumsq_first_nb(c, rbw, live)
        row_norm_first(c, t, rbw, wv, nf)
    KM.stamp(c, 4)
    KM.stamp(c, 5, (KM.WAVES - 1) * 64)


BNDA_ARGS = (
    "x",
    "res_in",
    "post_in",
    "comb_in",
    "fn",
    "scale",
    "base",
    "norm_w",
    "res_out",
    "x_out",
    "post_out",
    "comb_out",
)
BNDA_ARGS_FIRST = BNDA_ARGS + ("x32",)  # layer 0's fp32 x (see L0_X32)


@traced
def bnda_body(c, u):
    """Group ``bnda`` (order bndA): the stage launch's boundary (``mhc_body``) on task u, the layer's epoch / tag, its
    outputs stored at device scope (the only change against the stage launch's code: the cache policy of 4 stores)."""
    S = c["S"]
    opts = mhc_opts(S)
    a = c["a"]
    first = bool(getattr(c["key"], "first", False))
    ctx = mhc_ctx(
        S,
        opts,
        c["lds"],
        c["tid"],
        u,
        c["ep"],
        local_args("bnda", a, BNDA_ARGS_FIRST if first else BNDA_ARGS),
        0,
        LR.buf(c, "bnda_mb"),
        0,
    )
    if const_expr(first):
        # layer 0 (SGLang's mhc_pre + fused RMSNorm / FP8 quant, see L0_X32)
        assert ctx["es"], "layer 0's row task is written for the early-Sinkhorn path"
        ctx["row_fn"] = stage_row_first
    prev = swap_st(_st_dev)
    if const_expr(BNDA_PAD):
        _bnda_live(
            ctx, u, ctx["NB"] + S
        )  # tasks NB + S .. 255 are pads (nothing to do)
    else:
        mhc_body(ctx, u)
    swap_st(prev)


@traced
def _bnda_live(ctx, u, n):
    if u < n:
        mhc_body(ctx, u)


# boundary A padded to 256 tasks. With 231 tasks every later group (256 tasks, chained bases) would start at
# CTA 231, and compT's compressor finishers (task 255 - k) would run on boundary A's row CTAs 229 / 230 -- the CTAs
# that reach front A last. Padded, every group's base is 0 and the finishers run on CTAs 254 / 255, which have no
# boundary work. The arithmetic and every task's work are the same.
BNDA_PAD = True


def bnda_lds(S=7, opts=None):
    """The group's LDS struct (the stage launch's boundary ``Lds``)."""
    opts = mhc_opts(S, opts)
    NT = (S + 15) // 16

    @fx.struct
    class BndaLds:
        red: fx.Array[
            fx.Float32,
            NT * (2 if KM.cols_of(opts) == 128 else 1) * KM.WAVES * 64 * 4,
            16,
        ]
        gsum: fx.Array[fx.Float32, KM.WAVES * 16, 16]
        msum: fx.Array[fx.Float32, KM.WAVES * 40, 16]
        gpart: fx.Array[fx.Float32, NT * 8 * 16 * 12, 16]
        gl: fx.Array[fx.Float32, 4 * 32 * 5 + 4, 16]
        misc: fx.Array[fx.Float32, 64, 16]
        ep: fx.Array[fx.Int32, 4, 16]

    return BndaLds


def bnda_group(key):
    """``bnda``: the boundary A alone. 231 tasks (224 slices + 7 rows), resident (slices and rows poll each other
    through the group's mailbox); no needs (its inputs come from the previous launch)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    S = key.batch * key.tokens
    opts = mhc_opts(S)
    NB = KM.slices_of(opts)
    readers_x = ("fronta", "comp", "compp")
    return LA.Group(
        name="bnda",
        order=LA.SEG["bndA"],
        n_cta=LA.BLOCKS
        if BNDA_PAD
        else NB + S,  # boundary A's tasks padded to 256 (see BNDA_PAD)
        lds=bnda_lds(S),
        args=decl_args(
            "bnda", BNDA_ARGS_FIRST if getattr(key, "first", False) else BNDA_ARGS
        ),
        body=bnda_body,
        needs=(),
        gives=(
            LA.Give("bnda_mb", "mbox", nbytes=KM.mbox_pairs(S, NB, opts) * 8),
            LA.Give("A.x", "buffer", nbytes=0, arg="x_out", readers=readers_x),
            LA.Give("A.residual", "buffer", nbytes=0, arg="res_out", readers=("wob",)),
            LA.Give("A.post", "buffer", nbytes=0, arg="post_out", readers=("wob",)),
            LA.Give("A.comb", "buffer", nbytes=0, arg="comb_out", readers=("wob",)),
        )
        + (
            (LA.Give("A.x32", "buffer", nbytes=0, arg="x32", readers=("fronta",)),)
            if getattr(key, "first", False)
            else ()
        ),
        resident=True,
    )


def bnda_rows(key):
    """The tasks of ``bnda`` that write A.x (the row tasks NB .. NB + S - 1): a ``Need`` range."""
    S = key.batch * key.tokens
    NB = KM.slices_of(mhc_opts(S))
    return lambda u: (NB, NB + S)


def register():
    """Register the boundary A with the assembler (``span_plan.register``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_binders

    pre_binders.register_binders()
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    LA.register(LA.SEG["bndA"], LA.SEG["bndA"], lambda key: [bnda_group(key)])


# ---------------------------------------------------------------- arguments shared between pre's groups
# One kernel parameter for a tensor several groups read or write (``Arg(shared=True)``): fewer kernel argument
# bytes (a CSA layer@1 went past the assembler's 1,024 B) and fewer SGPRs. Group -> {its local name: the shared name}.
SHARED = {
    # A.residual / A.post / A.comb under post's shared names (its wob reads them in a layer launch)
    "bnda": {
        "x_out": "ax",
        "res_out": "ares",
        "post_out": "apost",
        "comb_out": "acomb",
        "x32": L0_X32,
    },
    "fronta": {"x": "ax", "qkv": "qkv_a", "x32": L0_X32},
    "frontb": {
        "qkv": "qkv_a",
        "pos": "positions",
        "cos": "rope_cos",
        "sin": "rope_sin",
        "q_out": "q_out",
        "q_rope": "q_rope",
        "kv_pool": "kv_pool",
        "kv_rope": "kv_rope_pool",
        "idxq": "idxq",
    },
    "compp": {"x": "ax"},
    "compt": {
        "iq": "idxq",
        "qpos": "positions",
        "qcos": "rope_cos",
        "qsin": "rope_sin",
        "q4o": "qfp4",
        "qso": "qscale",
        "o2": "idxw",
        "ukv": "kv_pool",
        "ukvr": "kv_rope_pool",
        "ikv": "ik_payload",
        "iks": "ik_scale",
    },
}
SHARED["frontc"] = {
    "q_out": "q_out",
    "q_rope": "q_rope",
    "pos": "positions",
    "cos": "rope_cos",
    "sin": "rope_sin",
}


def in_launch(c, name):
    """Trace time: whether group ``name`` runs in this launch (the assembler's runtime lists the launch's groups in
    ``c["rt"]["n"]``; a group built alone, or a runtime without the list: True, so the wait stays)."""
    rt = c.get("rt") or {}
    if rt.get("alone") or "n" not in rt:
        return True
    return name in rt["n"]


def fit(gs):
    """(Kept for its callers.) ``Need(optional=True)`` does this now: pre's needs on
    boundary A and on the compressor (compT / comp) are optional, the plan drops the ones whose source is not in the
    span and the bodies' waits on them are no-ops. Returns the list unchanged."""
    return list(gs)


def decl_args(group, names, i32=()):
    """K1 ``Arg``s of ``group`` for its local ``names`` (shared ones under their shared name)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    sh = SHARED.get(group, {})
    out = []
    for n in names:
        ty = "i32" if n in i32 else "ptr"
        out.append(LA.Arg(sh[n], ty, shared=True) if n in sh else LA.Arg(n, ty))
    return tuple(out)


def local_args(group, a, names):
    """The group's arguments by local name from the runtime's ``c["a"]`` (shared ones looked up by shared name;
    a name the group did not declare -> absent)."""
    sh = SHARED.get(group, {})
    out = {}
    for n in names:
        k = sh.get(n, n)
        if k in a:
            out[n] = a[k]
    return out
