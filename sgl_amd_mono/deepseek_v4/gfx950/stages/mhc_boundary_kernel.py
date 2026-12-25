# SPDX-License-Identifier: Apache-2.0
"""Kernel of stage ``mhc_boundary``: DeepSeek-V4-Pro's mHC boundary (hc_post of one sublayer + hc_pre of the next + RMSNorm) in one launch.

Stock (TP8, gfx950): ``aiter.ops.mhc.mhc_fused_post_pre``. For S rows, H = 7168, in the numerics of ``LT``
(the default: the fused op of the image this tree serves, ``mhc_post_pre_gram``):

    R'[i]   = fma-chain(R[0] * comb[0][i], x * post[i], R[j] * comb[j][i], j = 1..3)   fp32
    resid   = bf16(R')                                                    [S, 4, H]
    m       = flatten(resid) . fn^T,  rms = rsqrt(sum resid^2 / 4H + eps) the bf16 streams (not the fp32 R')
    pre     = sigmoid(m rms s0 + b[0:4]) + eps,  post' = 2 sigmoid(m rms s1 + b[4:8])
    comb'   = sinkhorn(m rms s2 + b[8:24]): softmax(-1) + eps, col norm, 19 x (row, col) with rcp
    y       = fma(r0, p0, r1 p1) + fma(r2, p2, r3 p3),  r = bf16(R'), p = pre
    x_out   = bf16((y rsqrt(sum y^2 / H + eps)) w)                        one rounding

so ``post'`` and ``comb'`` are functions of the bf16 streams the boundary gives. (``LT`` off, the 10-19
image's ``mhc_fused_post_pre_gemm_sqrsum`` + ``mhc_pre_big_fuse_rmsnorm``: the chain starts with x * post[i],
m and rms take the fp32 R', y = (p0 r0 + p1 r1) + (p2 r2 + p3 r3) and x_out = bf16(bf16(y) w rsqrt(..)).)

Here, one launch of NB + S CTAs (512 threads):

``stage_slice(c, b)`` (CTAs 0 .. NB-1)
    columns [COLS b, COLS b + COLS) of all four streams (KT = 4 COLS of the K = 4H mix GEMM): R' of
    every row (stock's fma chain) -> the bf16 residual; the slice's [24, KT] fp32 ``fn`` as bf16 hi + lo
    against bf16(R') (two ``mfma_f32_16x16x32_bf16``, ~2^-16 of ``fn`` a product; ``LT`` off: R' as hi + lo
    too, three: hi.hi + hi.lo + lo.hi); the
    8 waves' sums in wave order -> the slice's partial mixes, a tagged pair each in the mailbox
    ``[row][slice][24]``.
``stage_row(c, t)`` (CTA NB + t)
    row t whole: its own R' (the same fma chain), the 4x4 Gram of bf16 R' (its trace is sum resid^2; sum y^2 =
    pre G pre, so the norm needs no second pass) and bf16 R' kept in registers; polls the row's
    NB x 24 partials (summed in slice order: deterministic) -> mix -> pre / post / rms_y; waves 0-6
    write y's RMSNorm, wave 7 the Sinkhorn comb.

The only hand-off between CTAs is the partial mixes (device-scope tagged pairs). The tag comes from an
epoch word that the last CTA to finish moves on, so the launch replays in a CUDA/HIP graph.
"""

import hashlib
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common import guard as _guard
from sgl_amd_mono.common import ops as _ops
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    mfma_bf16,
    rsrc,
)
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.common.sync import _spin

from . import rank_epoch as XE

# a helper with traced control flow: the 10-19 tree's ``ops.traced`` (FlyDSL 0.3), else ``flyc.jit`` (FlyDSL 0.5,
# where a jit function called while tracing a kernel is inlined with the AST rewrite)
traced = getattr(_ops, "traced", None) or flyc.jit

H = 7168
HC = 4
K = HC * H  # 28672
MIX = HC * (HC + 2)  # 24: pre 4 | post 4 | comb 16
THREADS = 512
WAVES = THREADS // 64
WCOLS = 16  # hidden columns a slice wave takes (x 4 streams = 64 K = 2 MFMA K steps)
POST_MULT = 2.0
LOG2E = 1.0 / math.log(2.0)
EPS = 1e-6  # rms_norm_eps = hc_eps = the norms' eps (V4-Pro config; prepare() checks)
SINKHORN = 20
ROW_THREADS = H // 16  # 448: a row CTA's threads with 16 columns each (waves 0-6)
# a fence (scheduling barrier + 16 wait states) between the row tiles' MFMAs of a slice (S > 16); see
# stage_slice_v2 (7 / 14-row builds have one row tile and do not get it)
MFMA_FENCE = 1

# no poll gives up any more (the earlier MAXPOLL bound let a launch carry on with words that never came: a silent
# wrong sum). Every wait is the guard's (``guarded_spin``): past the deadline the launch stops on every rank.
MAXPOLL = None

# epoch buffer words: the guard block of ``common.guard`` (0 the epoch, 1-2 the deadline in 100 MHz ticks, 3 the
# deadline error = 1 + the guard site that timed out, 4 a failure seen on a peer, 5 the fault injection), then
# ARRIVE_WORD (this package's launch-end counter)
EPOCH_WORD = 0
ERR_WORD = _guard.ERR_DEADLINE
ARRIVE_WORD = 6
EPOCH_WORDS = 64
assert ARRIVE_WORD >= max(_guard.ERROR_WORDS) + 1 and ARRIVE_WORD < _guard.GUARD_WORDS

# a build without a deadline (a kernel test: a server's glue hands SGLang's wait deadline on)
DEFAULT_WAIT_S = 60.0


def wait_seconds(deadline_s=None) -> float:
    """The waits' deadline: the caller's ``deadline_s`` (the glue's attach), else ``DEFAULT_WAIT_S``."""
    s = DEFAULT_WAIT_S if deadline_s is None else float(deadline_s)
    if not s > 0:
        raise ValueError(f"mhc_boundary: wait deadline {s!r} s, want > 0")
    return s


def arm_epoch(epoch, deadline_s=None) -> float:
    """Write the guard's deadline (words 1-2) into a launch's epoch buffer (a device int32 tensor); the error
    words 3-5 to 0. Returns the deadline in seconds."""
    s = wait_seconds(deadline_s)
    ticks = _guard.deadline_ticks(s)
    lo = ticks & 0xFFFFFFFF
    epoch[_guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[_guard.GUARD_DEADLINE + 1] = ticks >> 32
    for w in _guard.ERROR_WORDS:
        epoch[w] = 0
    return s


def guard_stop() -> bool:
    """Whether a failed wait stops the launch: always."""
    return True


ROLE_BOTH, ROLE_SLICES, ROLE_ROWS = 0, 1, 2

DPP_XOR1, DPP_XOR2 = 0xB1, 0x4E  # quad_perm [1,0,3,2] / [2,3,0,1]
DPP_ROR4, DPP_ROR8 = 0x124, 0x128  # row_ror:4 / row_ror:8 (within 16 lanes)


def dpp(v, ctrl):
    from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32

    x = fx.Float32(v).bitcast(fx.Int32)
    return fx.Int32(update_dpp_i32(x, x, ctrl, 0xF, 0xF, False)).bitcast(fx.Float32)


def sum_row4(v):
    """Sum over the 4 lanes 4 r .. 4 r + 3: (v0 + v1) + (v2 + v3) in every lane."""
    s = v + dpp(v, DPP_XOR1)
    return s + dpp(s, DPP_XOR2)


def max_row4(v):
    s = fx.max(v, dpp(v, DPP_XOR1))
    return fx.max(s, dpp(s, DPP_XOR2))


def sum_col4(v):
    """Sum over lanes q, q + 4, q + 8, q + 12 of a 16-lane row (two rotations)."""
    s = v + dpp(v, DPP_ROR4)
    return s + dpp(s, DPP_ROR8)


SOURCES = kernel_sources(__name__)


def cols_of(opts) -> int:
    """Hidden columns a slice CTA: 128 (v1: a wave 16 columns x 4 streams) or 32 (v2: a wave one
    (M tile, K step) of 32 columns x 4 streams; 224 slices spread the cold fn over most CUs)."""
    return int(opts.get("cols", 32))


def slices_of(opts) -> int:
    cols = cols_of(opts)
    assert cols in (32, 128) and H % cols == 0
    return H // cols


PART3 = (
    MIX + 1 + 10
)  # dist (v3) record a (row, slice): 24 mixes, sum R'^2, the 10 Gram entries
GATES = 5  # dist: a row's pre[4], rms_y (row CTA -> slices)


def rec_width(opts) -> int:
    return PART3 if int(opts.get("dist", 0)) else MIX


def red2_of(opts) -> bool:
    """Two-level reduction: slice waves each sum one (row, entry) over the NB slices, the row CTAs poll the sums."""
    opts = opts or {}
    return (
        bool(int(opts.get("red2", 1)))
        and not int(opts.get("rd", 0))
        and cols_of(opts) == 32
    )


def lg_of(opts) -> bool:
    """dist + red2: the slices form pre / rms_y themselves from the summed pairs (no gates hand-off)."""
    opts = opts or {}
    return (
        bool(int(opts.get("dist", 0)))
        and red2_of(opts)
        and bool(int(opts.get("lg", 1)))
        and LT_OPT(opts)
    )


def LT_OPT(opts) -> bool:
    return bool(int((opts or {}).get("lt", 1)))


def mbox_pairs(S: int, NB: int, opts=None) -> int:
    opts = opts or {}
    W = rec_width(opts)
    return (
        S * NB * W
        + (NQ * S * W if red2_of(opts) else 0)
        + (S * GATES if int(opts.get("dist", 0)) else 0)
    )


def pidx(c, t, e, b):
    """Pair of slice b's partial of (row t, entry e): [t][e][b] (red2) or [t][b][e]."""
    W, NB = c["W"], c["NB"]
    if c["red2"] and not c["pk"]:
        return (t * W + e) * NB + b
    return (t * NB + b) * W + e


NQ = 8  # copies of the summed pairs: the slices poll copy b % NQ (224 CTAs on one 2 KB region was a hotspot)


def qidx(c, t, e, copy=0):
    """Pair of the summed (row t, entry e) (red2), copy ``copy``."""
    return c["S"] * c["NB"] * c["W"] + (copy * c["S"] + t) * c["W"] + e


def gidx(c, t, q):
    """Pair of row t's gate q (dist: pre 0..3, rms_y 4)."""
    return (
        c["S"] * c["NB"] * c["W"]
        + (NQ * c["S"] * c["W"] if c["red2"] else 0)
        + t * GATES
        + q
    )


# ---------------------------------------------------------------- small helpers
def ld_i32(addr, off, n=1, cm=0, nbytes=None, mask=None):
    v = bo.buffer_load(
        rsrc(addr, nbytes), off, vec_width=n, dtype=T.i32, cache_modifier=cm, mask=mask
    )
    return fx.Vector(v) if n > 1 else fx.Int32(v)


def ld_f32(addr, off, n=1, cm=0, nbytes=None, mask=None):
    v = bo.buffer_load(
        rsrc(addr, nbytes), off, vec_width=n, dtype=T.f32, cache_modifier=cm, mask=mask
    )
    return fx.Vector(v) if n > 1 else fx.Float32(v)


def st(addr, off, v, cm=0):
    bo.buffer_store(v, rsrc(addr), off, cache_modifier=cm)


def fma(a, b, c):
    return fx.Float32(fx.math.fma(a, b, c))


def sigmoid(z):
    """aiter's ``1 / (1 + __expf(-z))``."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


def _readlane_f32(v, src):
    w = rocdl.readlane(
        T.i32, fx.Float32(v).bitcast(fx.Int32).ir_value(), fx.Int32(src).ir_value()
    )
    return fx.Int32(w).bitcast(fx.Float32)


def unpack4(w2):
    """2 i32 words of 4 bf16 -> 4 f32 (element order)."""
    return [bf_lo(w2[0]), bf_hi(w2[0]), bf_lo(w2[1]), bf_hi(w2[1])]


IPACK = False  # pack bf16 pairs with integer RNE (no v_cvt_pk_bf16_f32); set per build (``ipack``)


def _rne16(v):
    """bf16 bits (in the low 16 bits) of a finite f32, round to nearest even."""
    b = fx.Float32(v).bitcast(fx.Int32)
    return ((b + (((b >> 16) & 1) + 0x7FFF)) >> 16) & 0xFFFF


def pack_bf16(vals):
    """f32 list (even length) -> i32 words of bf16 pairs (RNE)."""
    if IPACK:
        return [
            _rne16(vals[2 * i]) | (_rne16(vals[2 * i + 1]) << 16)
            for i in range(len(vals) // 2)
        ]
    return [
        bf16_pair(vals[2 * i], vals[2 * i + 1]).bitcast(fx.Int32)
        for i in range(len(vals) // 2)
    ]


def hi_lo(vals):
    """8 f32 -> (hi, lo) bf16 x 8 operands: hi = bf16(v) (RNE), lo = bf16(v - hi)."""
    v = fx.Vector.from_elements(vals, fx.Float32)
    hi = v.to(fx.BFloat16)
    lo = (v - hi.to(fx.Float32)).to(fx.BFloat16)
    return hi, lo


LT = True  # the latest stock's numerics (aiter mhc_post_pre_gram, gfx950 decode); False: the 10-19 image's


def _set_lt(flag, ipack=False, fr=False, gf=False):
    global LT, IPACK, FR, GF
    LT = bool(flag)
    IPACK = bool(ipack)
    FR = bool(fr)
    GF = bool(gf)


def post_mix_col(xv, rs, post_i, comb_ji, lt=None):
    """One element of R'[i].
    lt (aiter ``mhc_post_pre_gram`` produce, = ``mhc_post`` on gfx950): R0 c0 rounded, fma(x, post, .), fma(R1..3).
    old (``mhc_fused_post_pre_gemm_sqrsum``): x post, then fma(R0..3, c0..3, .)."""
    if LT if lt is None else lt:
        acc = rs[0] * comb_ji[0]
        acc = fma(xv, post_i, acc)
        for j in range_constexpr(1, HC):
            acc = fma(rs[j], comb_ji[j], acc)
        return acc
    acc = xv * post_i
    for j in range_constexpr(HC):
        acc = fma(rs[j], comb_ji[j], acc)
    return acc


def b_operand(vals):
    """MFMA B operand (8 values of R'): lt -> (bf16(R'), None) (stock projects the rounded residual, fn hi + lo);
    old -> (hi, lo) of fp32 R' (three products)."""
    if LT:
        return fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16), None
    return hi_lo(vals)


def mfma3(ah, al, bh, bl, acc):
    acc = mfma_bf16(ah, bh, acc)
    if const_expr(bl is not None):
        acc = mfma_bf16(ah, bl, acc)
    return mfma_bf16(al, bh, acc)


def guarded_spin(load_all, pending, label):
    """Every wait of this package goes through ``common.sync._spin`` under the launch's guard
    (``common.guard``): past the deadline (``wait_seconds``) the wait sets the error word, flags every peer
    rank and stops the launch (a fault at 0x0); a wait that sees a failure elsewhere stops too: a launch never
    runs on with data that did not arrive. ``label`` names the wait (``SITES``: the guard's site number ->
    label, filled at trace time)."""
    g = _guard.current()
    if g is None:
        raise RuntimeError(
            f"mhc_boundary: the wait {label!r} is traced outside a guard scope"
        )
    sites = g.__dict__.setdefault(
        "xr_sites", {}
    )  # this trace's guard: site number -> label
    sites[g._sites + 1] = label
    if LAST_SITES.get("_guard") is not g:
        LAST_SITES.clear()
        LAST_SITES["_guard"] = g
    LAST_SITES[g._sites + 1] = label
    return _spin(load_all, pending)


# guard site number -> the wait's label, of the kernel traced last (diagnostics: XR_GUARD_STOP=0 tests)
LAST_SITES: dict = {}
SITES = LAST_SITES  # (older name)


def poll_pairs(c, idxs, base=None, cm=CM_DEV, width=1, sleep=1, label="mbox"):
    """f32 values of the tagged pairs ``idxs`` (``width`` consecutive pairs each, one load) of ``base``
    (default: the launch's mailbox), once every tag is this launch's (guarded spin; ``sleep`` is kept for the
    signature: the guarded spin sleeps one unit between polls)."""
    mb, tag = (c["mbox"] if base is None else base), c["tag"]
    n = len(idxs) * width

    def load_all():
        words = []
        for i in idxs:
            w = ld_i32(mb, i * 2, 2 * width, cm)
            words += [w[e] for e in range(2 * width)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, 2 * n, 2):
            bad = bad | (v[e] != tag)
        return bad

    v = guarded_spin(load_all, pending, label)
    return [v[2 * q].bitcast(fx.Float32) for q in range(n)]


NSTAMP = 8  # stamp slots a CTA (prof=1)
NREC = 64  # launches the stamp ring keeps


def clock():
    from flydsl._mlir.dialects import llvm as _llvm

    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
    )


def stamp(c, slot, who=0):
    """prof=1: thread ``who`` writes the 100 MHz clock to [launch % NREC][CTA][slot] (int64 as 2 words)."""
    if const_expr(c.get("prof", 0)):
        clk = clock()
        _stamp_if(c, slot, who, clk)


@traced
def _stamp_if(c, slot, who, clk):
    if c["tid"] == who:
        lo = fx.Int32(clk & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32(clk >> 32)
        at = ((c["ep"] & (NREC - 1)) * c["NCTA_ALL"] + c["cta"]) * NSTAMP * 2 + 2 * slot
        st(c["stamps"], at, fx.Vector.from_elements([lo, hi], fx.Int32))


def put_pair(c, i, val):
    bits = fx.Float32(val).bitcast(fx.Int32)
    st(c["mbox"], i * 2, fx.Vector.from_elements([bits, c["tag"]], fx.Int32), CM_DEV)


# ---------------------------------------------------------------- slice stage
def slice_loads(c, b):
    """Issue slice ``b``'s loads: fn (24 rows x 4 streams x 4 columns a lane), then the rows' inputs."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    a = c["args"]
    g = lane // 16
    r = lane % 16
    col0 = b * c["COLS"] + wave * WCOLS + g * 4
    fn = []
    for mt in range_constexpr(2):
        n = r + 16 * mt
        ok = n < MIX
        nn = fx.min(n, MIX - 1) if const_expr(mt == 1) else n
        fn.append(
            [
                ld_f32(
                    a["fn"],
                    nn * K + h * H + col0,
                    4,
                    CM_NT,
                    nbytes=MIX * K * 4,
                    mask=ok if const_expr(mt == 1) else None,
                )
                for h in range(HC)
            ]
        )
    rows = []
    for nt in range_constexpr(c["NT"]):
        t = r + 16 * nt
        ok = t < S
        tc = fx.min(t, S - 1)
        rr = [
            ld_i32(a["res_in"], ((tc * HC + j) * H + col0) // 2, 2) for j in range(HC)
        ]
        xv = ld_i32(a["x"], (tc * H + col0) // 2, 2)
        pv = ld_f32(a["post_in"], tc * HC, 4)
        cv = [ld_f32(a["comb_in"], (tc * HC + j) * HC, 4) for j in range(HC)]
        rows.append((t, ok, rr, xv, pv, cv))
    return col0, fn, rows


def store_resid_words(c, t, col0, rbw):
    """The residual's 4 streams x 4 columns from already packed bf16 words (2 a stream)."""
    a = c["args"]
    for i in range(HC):
        st(
            a["res_out"],
            ((t * HC + i) * H + col0) // 2,
            fx.Vector.from_elements(rbw[i], fx.Int32),
        )


def store_resid_late(c, t, col0, rbw, ok):
    """Masked buffer stores (no control flow): rows past S drop out (the resource ends at the tensor's end)."""
    a = c["args"]
    nbytes = c["S"] * HC * H * 2
    for i in range(HC):
        bo.buffer_store(
            fx.Vector.from_elements(rbw[i], fx.Int32),
            rsrc(a["res_out"], nbytes),
            ((t * HC + i) * H + col0) // 2,
            mask=ok,
        )


def store_resid(c, t, col0, rp):
    a = c["args"]
    for i in range(HC):
        st(
            a["res_out"],
            ((t * HC + i) * H + col0) // 2,
            fx.Vector.from_elements(pack_bf16(rp[i]), fx.Int32),
        )


def publish_mix(c, b, idx):
    """(row t, mix n) = divmod(idx, 24): the 8 waves' sums in wave order -> the mailbox."""
    red = c["red"]
    t = idx // MIX
    n = idx % MIX
    nn = n % 16
    src = (
        (((t // 16) * 2 + n // 16) * WAVES) * 64 + 16 * (nn // 4) + t % 16
    ) * 4 + nn % 4
    v = fx.ptr_load(red + src)
    for w in range(1, WAVES):
        v = v + fx.ptr_load(red + (src + w * 256))
    put_pair(c, pidx(c, t, n, b), v)


def slice_mfma(c, nt, rp, aops):
    """This wave's [32 mix rows, 16 rows] block over its 64 K -> LDS ``red``."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    bops = [
        b_operand([rp[2 * ks + q // 4][q % 4] for q in range(8)]) for ks in range(2)
    ]
    for mt in range(2):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for ks in range(2):
            ah, al = aops[mt][ks]
            bh, bl = bops[ks]
            acc = mfma3(ah, al, bh, bl, acc)
        fx.ptr_store(acc, red + (((nt * 2 + mt) * WAVES + wave) * 64 + lane) * 4)


def slice_rows(c, nt, row):
    """R' of a lane's 4 columns x 4 streams for row t = 16 nt + lane % 16."""
    t, ok, rr, xv, pv, cv = row
    rs = [unpack4(rr[j]) for j in range(HC)]
    xs = unpack4(xv)
    return [
        [
            post_mix_col(
                xs[cc],
                [rs[j][cc] for j in range(HC)],
                pv[i],
                [cv[j][i] for j in range(HC)],
            )
            for cc in range(4)
        ]
        for i in range(HC)
    ]


def slice_loads_v2(c, b, x_later=False):
    """v2 (32 columns a slice): wave w = (M tile w & 1, K step w >> 1); K step ks = (column group ks >> 1,
    stream pair ks & 1). A lane: fn rows 16 mt + r of its stream pair x 4 columns (2 x 16 B), and its row's
    inputs of all 4 streams x 4 columns. ``x_later``: x is not loaded (None in the rows; a fused launch fills it
    with ``with_x`` once it has the slice's columns, e.g. from its all-reduce sum in LDS)."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    a = c["args"]
    g = lane // 16
    r = lane % 16
    mt = wave & 1
    ks = wave >> 1
    sp = ks & 1
    col0 = b * 32 + (ks >> 1) * 16 + g * 4
    n = r + 16 * mt
    ok = n < MIX
    nn = fx.min(n, MIX - 1)
    fn = [
        ld_f32(
            a["fn"],
            nn * K + (2 * sp + hh) * H + col0,
            4,
            CM_NT,
            nbytes=MIX * K * 4,
            mask=ok,
        )
        for hh in range(2)
    ]
    rows = []
    for nt in range_constexpr(c["NT"]):
        t = r + 16 * nt
        tc = fx.min(t, S - 1)
        rr = [
            ld_i32(a["res_in"], ((tc * HC + j) * H + col0) // 2, 2) for j in range(HC)
        ]
        xv = None if x_later else ld_i32(a["x"], (tc * H + col0) // 2, 2)
        pv = ld_f32(a["post_in"], tc * HC, 4)
        cv = [ld_f32(a["comb_in"], (tc * HC + j) * HC, 4) for j in range(HC)]
        rows.append((t, t < S, rr, xv, pv, cv))
    return col0, fn, rows


def with_x(pre, x_of):
    """Fill a deferred x: ``x_of(t_clamped, col0)`` -> the lane's 2 words (4 bf16) of x."""
    col0, fn, rows = pre
    out = []
    for t, ok, rr, _, pv, cv in rows:
        out.append((t, ok, rr, x_of(t, col0), pv, cv))
    return col0, fn, out


def publish_mix_v2(c, b, idx):
    """(row t, mix n): the 4 K steps' waves (mt = n // 16) in K-step order -> the mailbox."""
    red = c["red"]
    t = idx // MIX
    n = idx % MIX
    nn = n % 16
    src = (((t // 16) * WAVES + n // 16) * 64 + 16 * (nn // 4) + t % 16) * 4 + nn % 4
    v = fx.ptr_load(red + src)
    for ks in range(1, 4):
        v = v + fx.ptr_load(red + (src + ks * 2 * 256))
    put_pair(c, pidx(c, t, n, b), v)


def publish_mix_v2_pk(c, b, idx):
    """pk: (row t, mixes 2 j, 2 j + 1) = divmod(idx, 12) -> one 16 B store of two tagged values."""
    red = c["red"]
    t = idx // (MIX // 2)
    n0 = (idx % (MIX // 2)) * 2
    vals = []
    for d in range(2):
        n = n0 + d
        nn = n % 16
        src = (
            ((t // 16) * WAVES + n // 16) * 64 + 16 * (nn // 4) + t % 16
        ) * 4 + nn % 4
        v = fx.ptr_load(red + src)
        for ks in range(1, 4):
            v = v + fx.ptr_load(red + (src + ks * 2 * 256))
        vals.append(fx.Float32(v).bitcast(fx.Int32))
    st(
        c["mbox"],
        pidx(c, t, n0, b) * 2,
        fx.Vector.from_elements([vals[0], c["tag"], vals[1], c["tag"]], fx.Int32),
        CM_DEV,
    )


@traced
def stage_slice_v2(c, b, pre=None):
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    if const_expr(pre is None):
        pre = slice_loads_v2(c, b)
    col0, fn, rows = pre
    sp1 = ((wave >> 1) & 1) == 1
    ah, al = hi_lo([fn[q // 4][q % 4] for q in range(8)])
    for nt in range_constexpr(c["NT"]):
        rp = slice_rows(c, nt, rows[nt])
        if rows[nt][1] & ((wave & 3) == 0):
            store_resid(c, rows[nt][0], col0, rp)
        bh, bl = b_operand(
            [sp1.select(rp[2 + q // 4][q % 4], rp[q // 4][q % 4]) for q in range(8)]
        )
        acc = mfma3(ah, al, bh, bl, fx.Vector.filled(4, 0.0, fx.Float32))
        fx.ptr_store(acc, red + ((nt * WAVES + wave) * 64 + lane) * 4)
        if const_expr(c["NT"] > 1 and nt + 1 < c["NT"] and MFMA_FENCE):
            # two row tiles (S > 16). LLVM put the next tile's VALU work right after this tile's MFMA, writing
            # registers the in-flight MFMA still reads as SrcC (v_mfma_f32_16x16x32_bf16, its late pass: the upper
            # lanes' accumulators): the published mixes 10 / 11 / 14 / 15 of rows 0-15 came out wrong now and then
            # (B.comb not the same on the 8 ranks). Nothing of the next tile is scheduled
            # before this point, and 16 wait states pass before it starts.
            rocdl.sched_barrier(0)
            rocdl.s_nop(7)
            rocdl.s_nop(7)
            rocdl.sched_barrier(0)
    gpu.barrier()
    stamp(c, 1)
    if const_expr(c["pk"]):
        for rnd in range_constexpr((S * MIX // 2 + THREADS - 1) // THREADS):
            if tid + THREADS * rnd < S * MIX // 2:
                publish_mix_v2_pk(c, b, tid + THREADS * rnd)
    else:
        for rnd in range_constexpr((S * MIX + THREADS - 1) // THREADS):
            if tid + THREADS * rnd < S * MIX:
                publish_mix_v2(c, b, tid + THREADS * rnd)
    if const_expr(c.get("prof", 0)):
        rocdl.s_waitcnt(vmcnt=0)
    stamp(c, 2)
    if const_expr(c["red2"]):
        stage_tasks(c, b)


@traced
def stage_slice(c, b, pre=None):
    """Slice ``b``: residual columns, and the partial mixes of every row -> mailbox."""
    S, tid = c["S"], c["tid"]
    if const_expr(pre is None):
        pre = slice_loads(c, b)
    col0, fn, rows = pre
    # A operands (fn rows), k slot q of a lane group: stream 2 ks + q // 4, column col0 + q % 4
    aops = [
        [hi_lo([fn[mt][2 * ks + q // 4][q % 4] for q in range(8)]) for ks in range(2)]
        for mt in range(2)
    ]
    for nt in range_constexpr(c["NT"]):
        rp = slice_rows(c, nt, rows[nt])
        if rows[nt][1]:
            store_resid(c, rows[nt][0], col0, rp)
        slice_mfma(c, nt, rp, aops)
    gpu.barrier()
    stamp(c, 1)
    for rnd in range_constexpr((S * MIX + THREADS - 1) // THREADS):
        if tid + THREADS * rnd < S * MIX:
            publish_mix(c, b, tid + THREADS * rnd)
    if const_expr(c.get("prof", 0)):
        rocdl.s_waitcnt(vmcnt=0)
    stamp(c, 2)


# ---------------------------------------------------------------- row stage
def row_loads(c, t):
    """Issue row t's loads (threads < 448: 16 columns each): R (4 streams), x, post, comb, norm w."""
    tid = c["tid"]
    a = c["args"]
    k = fx.min(tid, ROW_THREADS - 1)
    w0 = k * 8  # i32 word of column 16 k in a bf16 row
    rr = [
        [ld_i32(a["res_in"], (t * HC + j) * (H // 2) + w0 + 4 * h, 4) for h in range(2)]
        for j in range(HC)
    ]
    xv = [ld_i32(a["x"], t * (H // 2) + w0 + 4 * h, 4) for h in range(2)]
    pv = ld_f32(a["post_in"], t * HC, 4)
    cv = [ld_f32(a["comb_in"], (t * HC + j) * HC, 4) for j in range(HC)]
    wv = [ld_i32(a["norm_w"], w0 + 4 * h, 4) for h in range(2)]
    return rr, xv, pv, cv, wv


def unpack16(words2):
    """2 x (4 i32) -> 16 f32 (bf16 pairs, element order)."""
    out = []
    for h in range(2):
        for q in range(4):
            out += [bf_lo(words2[h][q]), bf_hi(words2[h][q])]
    return out


GRAM = [(j, l) for j in range(HC) for l in range(j, HC)]  # 10 upper-triangle entries
GRAM_F = [1.0 if j == l else 2.0 for j, l in GRAM]  # sum y^2 = sum_j,l p_j p_l G_jl


def bf_at(words, q):
    """Element q of a packed bf16 row (i32 words, 2 a word) as f32."""
    return bf_lo(words[q // 2]) if q % 2 == 0 else bf_hi(words[q // 2])


def row_phase_a(c, rr, xv, pv, cv):
    """R' of a thread's 16 columns x 4 streams -> (sum R'^2 and the Gram of bf16 R' as 11 values,
    bf16 R' packed: 8 i32 words a stream)."""
    rs = [unpack16(rr[j]) for j in range(HC)]
    xs = unpack16(xv)
    rp = [
        [
            post_mix_col(
                xs[cc],
                [rs[j][cc] for j in range(HC)],
                pv[i],
                [cv[j][i] for j in range(HC)],
            )
            for cc in range(16)
        ]
        for i in range(HC)
    ]
    sq = fx.Float32(0.0)
    if not LT:
        for i in range(HC):
            for cc in range(16):
                sq = fma(rp[i][cc], rp[i][cc], sq)
    rbw = [pack_bf16(rp[i]) for i in range(HC)]
    gram = [fx.Float32(0.0) for _ in GRAM]
    for cc in range(16):
        r = [bf_at(rbw[i], cc) for i in range(HC)]
        for e, (j, l) in enumerate(GRAM):
            gram[e] = fma(r[j], r[l], gram[e])
    return [sq] + gram, rbw


def store_gsum(c, vals):
    for e in range(len(vals)):
        fx.ptr_store(vals[e], c["gsum"] + (c["wave"] * 16 + e))


def poll_row(c, t):
    """Lane n < 24 of wave w: slices [BPW w, BPW (w + 1)) of row t's mix n, summed in order -> LDS."""
    NB, lane, wave = c["NB"], c["lane"], c["wave"]
    bpw = NB // WAVES
    got = poll_pairs(c, [pidx(c, t, lane, wave * bpw + q) for q in range(bpw)])
    v = got[0]
    for q in range(1, bpw):
        v = v + got[q]
    fx.ptr_store(v, c["msum"] + (wave * 32 + lane))


# rd (row-direct): the row CTA sums its row's pk records itself (no red2 tasks: one hand-off fewer). Thread
# (g, j) = divmod(tid, 12) < 504 reads 16 B chunks (mixes 2 j, 2 j + 1) of slices g, g + 42, ...: chunk tid + 504 i
# of the row's contiguous [b][e] block, so every load instruction is 1 KB contiguous a wave.
RD_G = 42


@traced
def _poll_row_direct(c, t):
    tid = c["tid"]
    NB = c["NB"]
    j = tid % (MIX // 2)
    g = fx.min(tid // (MIX // 2), RD_G - 1)
    nb = (NB + RD_G - 1) // RD_G
    v = poll_pairs(
        c, [pidx(c, t, 2 * j, fx.min(g + RD_G * i, NB - 1)) for i in range(nb)], width=2
    )
    a0 = fx.Float32(0.0)
    a1 = fx.Float32(0.0)
    for i in range_constexpr(nb):
        ok = g + RD_G * i < NB
        a0 = a0 + ok.select(v[2 * i], fx.Float32(0.0))
        a1 = a1 + ok.select(v[2 * i + 1], fx.Float32(0.0))
    if tid < (MIX // 2) * RD_G:
        fx.ptr_store(a0, c["red"] + (g * MIX + 2 * j))
        fx.ptr_store(a1, c["red"] + (g * MIX + 2 * j + 1))


@traced
def _fold_row_direct(c):
    """Threads (w, n) < 8 x 24: groups g = w, w + 8, ... in order -> msum[w][n] (row_gates sums the 8 in order)."""
    tid = c["tid"]
    if tid < WAVES * MIX:
        w = tid // MIX
        n = tid % MIX
        acc = fx.ptr_load(c["red"] + (w * MIX + n))
        for i in range_constexpr(1, (RD_G + WAVES - 1) // WAVES):
            gg = w + WAVES * i
            acc = acc + (gg < RD_G).select(
                fx.ptr_load(c["red"] + (fx.min(gg, RD_G - 1) * MIX + n)),
                fx.Float32(0.0),
            )
        fx.ptr_store(acc, c["msum"] + (w * 32 + n))


def poll_row_direct(c, t):
    _poll_row_direct(c, t)
    gpu.barrier()
    _fold_row_direct(c)
    gpu.barrier()


GDIAG = [GRAM.index((j, j)) for j in range(HC)]  # g00, g11, g22, g33 in GRAM order
CANCEL = 1.0e-3  # stock: the Gram norm while p^T G p > 1e-3 of its diagonal part, else the fold itself


def gates_math(c, n, m, sq, gr):
    """A lane's gate (mix n) and the row's RMSNorm factor from the summed mixes ``m`` (lane n), sum R'^2 ``sq``
    (old numerics) and the Gram entries ``gr`` (uniform). Returns (rms_y, direct as f32 1/0, logit, sigmoid, pre)."""
    a = c["args"]
    if LT:
        tr = ((gr[GDIAG[0]] + gr[GDIAG[1]]) + gr[GDIAG[2]]) + gr[GDIAG[3]]
        rms = hw_rsq(tr / fx.Float32(float(K)) + fx.Float32(EPS))
        sel = (n < 4).select(fx.Int32(0), (n < 8).select(fx.Int32(1), fx.Int32(2)))
        z = fma((m * rms), ld_f32(a["scale"], sel), ld_f32(a["base"], n))
    else:
        rms = hw_rsq(sq / fx.Float32(float(K)) + fx.Float32(EPS))
        sel = (n < 4).select(fx.Int32(0), (n < 8).select(fx.Int32(1), fx.Int32(2)))
        z = fma(m * rms, ld_f32(a["scale"], sel), ld_f32(a["base"], n))
    sg = sigmoid(z)
    prev = sg + fx.Float32(EPS)
    p = [_readlane_f32(prev, j) for j in range(HC)]
    diag = fx.Float32(0.0)
    for j in range_constexpr(HC):
        diag = diag + (p[j] * p[j]) * gr[GDIAG[j]]
    off = fx.Float32(0.0)
    for e in range_constexpr(len(GRAM)):
        if const_expr(GRAM[e][0] != GRAM[e][1]):
            off = off + (p[GRAM[e][0]] * p[GRAM[e][1]]) * gr[e]
    ssy = diag + fx.Float32(2.0) * off
    arg = ssy / fx.Float32(float(H)) + fx.Float32(EPS)
    ok = (
        (ssy > fx.Float32(CANCEL) * diag)
        & (arg > fx.Float32(0.0))
        & (arg < fx.Float32(3.0e38))
    )
    direct = ok.select(fx.Float32(0.0), fx.Float32(1.0))
    return hw_rsq(arg), direct, z, sg, prev


@traced
def row_gates(c, t, tot_l):
    """Wave 0: the mixes of row t -> pre, rms_y (LDS), post (out), comb logits (LDS). ``tot_l``: lane e < 11
    holds sum R'^2 (e = 0) and the Gram's entries (1..10)."""
    lane = c["lane"]
    a = c["args"]
    ms, misc = c["msum"], c["misc"]
    n = fx.min(lane, MIX - 1)
    if const_expr(c["red2"]):
        m = poll_pairs(c, [qidx(c, t, n)])[0]
    else:
        m = fx.ptr_load(ms + n)
        for w in range_constexpr(1, WAVES):
            m = m + fx.ptr_load(ms + (w * 32 + n))
    tot = [_readlane_f32(tot_l, e) for e in range(1 + len(GRAM))]
    ry, direct, z, sg, prev = gates_math(c, n, m, tot[0], tot[1:])
    if lane < 4:
        fx.ptr_store(prev, misc + lane)
    if lane == 0:
        fx.ptr_store(ry, misc + 4)
        fx.ptr_store(direct, misc + 5)
    if (lane >= 4) & (lane < 8):
        st(a["post_out"], t * HC + lane - 4, sg * fx.Float32(POST_MULT))
    if (lane >= 8) & (lane < MIX):
        fx.ptr_store(z, misc + (8 + lane))


def row_norm(c, t, rbw, wv):
    """Threads < 448: y of 16 columns, bf16, times w and rms_y -> bf16 x_out."""
    a, misc, k = c["args"], c["misc"], c["tid"]
    p = [fx.ptr_load(misc + j) for j in range(HC)]
    ry = fx.ptr_load(misc + 4)
    ws = unpack16(wv)
    outs = []
    for cc in range(16):
        r = [bf_at(rbw[i], cc) for i in range(HC)]
        outs.append(norm_out(fold(p, r), ws[cc], ry))
    words = pack_bf16(outs)
    for h in range(2):
        st(
            a["x_out"],
            t * (H // 2) + k * 8 + 4 * h,
            fx.Vector.from_elements(words[4 * h : 4 * h + 4], fx.Int32),
        )


def fold(p, r):
    """y = sum_j p_j r_j: lt fma(r0, p0, r1 p1) + fma(r2, p2, r3 p3) (aiter's fold_vector); old (p0 r0 + p1 r1) + (p2 r2 + p3 r3)."""
    if LT:
        return fma(r[0], p[0], r[1] * p[1]) + fma(r[2], p[2], r[3] * p[3])
    return (p[0] * r[0] + p[1] * r[1]) + (p[2] * r[2] + p[3] * r[3])


def norm_out(y, w, inv):
    """lt: (y inv) w, one rounding (aiter's finish); old: bf16(y) w inv."""
    if LT:
        return (y * inv) * w
    return (fx.Float32(y.to(fx.BFloat16)) * w) * inv


@traced
def row_direct_norm(c, rbw, live):
    """Cancelling streams (p^T G p <= 1e-3 of its diagonal, as stock decides): sum y^2 over the fold itself."""
    misc, gs, lane, wave = c["misc"], c["gsum"], c["lane"], c["wave"]
    p = [fx.ptr_load(misc + j) for j in range(HC)]
    acc = fx.Float32(0.0)
    for cc in range_constexpr(16):
        y = fold(p, [bf_at(rbw[i], cc) for i in range(HC)])
        acc = fma(y, y, acc)
    acc = butterfly(live.select(acc, fx.Float32(0.0)), (32, 16, 8, 4, 2, 1))
    if lane == 0:
        fx.ptr_store(acc, gs + (wave * 16 + 12))
    gpu.barrier()
    if c["tid"] == 0:
        tot = fx.ptr_load(gs + 12)
        for w in range_constexpr(1, WAVES):
            tot = tot + fx.ptr_load(gs + (w * 16 + 12))
        fx.ptr_store(hw_rsq(tot / fx.Float32(float(H)) + fx.Float32(EPS)), misc + 4)
    gpu.barrier()


@traced
def stage_row(c, t, pre=None):
    """Row t: phase A (own R', sum R'^2, Gram), poll the slices' partial mixes, gates, y + norm, Sinkhorn."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    if const_expr(pre is None):
        pre = row_loads(c, t)
    rr, xv, pv, cv, wv = pre
    live = tid < ROW_THREADS
    vals, rbw = row_phase_a(c, rr, xv, pv, cv)
    vals = [
        butterfly(live.select(v, fx.Float32(0.0)), (32, 16, 8, 4, 2, 1)) for v in vals
    ]
    if lane == 0:
        store_gsum(c, vals)
    if const_expr(c["es"]):
        _clear_flag(c)
    gpu.barrier()
    # wave 0 lane e < 11: the row's sum R'^2 / Gram entry e (8 waves in order), kept in a register
    e = fx.min(lane, len(GRAM))
    tot_l = fx.ptr_load(c["gsum"] + e)
    for w in range_constexpr(1, WAVES):
        tot_l = tot_l + fx.ptr_load(c["gsum"] + (w * 16 + e))
    stamp(c, 1)
    if const_expr(c.get("rd", 0)):
        poll_row_direct(c, t)
    elif const_expr(not c["red2"]):
        if lane < MIX:
            poll_row(c, t)
        gpu.barrier()
    stamp(c, 2)
    if const_expr(c["es"]):
        # early Sinkhorn: wave 7 forms its own comb logits from the summed mixes and starts at once; waves 0-6
        # wait for wave 0's gates on an LDS flag (no block barrier that would hold wave 7)
        if wave == 0:
            row_gates(c, t, tot_l)
            rocdl.s_waitcnt(lgkmcnt=0)
            fx.ptr_store(c["tag"].bitcast(fx.Float32), c["misc"] + 6)
        if wave == WAVES - 1:
            sinkhorn_early(c, t, tot_l)
        wait_lds_flag(
            c
        )  # wave 0 passes at once; wave 7 after its Sinkhorn (it must see misc[5] too)
        if live:
            row_norm(c, t, rbw, wv)
        if fx.ptr_load(c["misc"] + 5) != fx.Float32(0.0):
            gpu.barrier()
            row_direct_norm(c, rbw, live)
            if live:
                row_norm(c, t, rbw, wv)
    else:
        if wave == 0:
            row_gates(c, t, tot_l)
        gpu.barrier()
        if fx.ptr_load(c["misc"] + 5) != fx.Float32(0.0):
            row_direct_norm(c, rbw, live)
        stamp(c, 3)
        if live:
            row_norm(c, t, rbw, wv)
        if wave == WAVES - 1:
            stage_sinkhorn(c, t)
    if const_expr(c.get("prof", 0)):
        rocdl.s_waitcnt(vmcnt=0)
    stamp(c, 4)
    stamp(c, 5, (WAVES - 1) * 64)


@traced
def _clear_gl_flag(c):
    if c["tid"] == 0:
        fx.ptr_store(fx.Float32(0.0), c["gl"] + 4 * 32 * 5 + 1)


@traced
def _clear_flag(c):
    if c["tid"] == 0:
        fx.ptr_store(fx.Float32(0.0), c["misc"] + 6)


@traced
def wait_lds_flag(c):
    """Spin until wave 0 has published this launch's gates in LDS (misc[6] = the launch tag)."""
    tag = c["tag"]
    v = fx.ptr_load(c["misc"] + 6).bitcast(fx.Int32)
    while v != tag:
        rocdl.s_sleep(0)
        v = fx.ptr_load(c["misc"] + 6).bitcast(fx.Int32)


@traced
def sinkhorn_early(c, t, tot_l):
    """Wave 7 (es): comb logits of row t from the summed mixes (red2) and the Gram trace, then the Sinkhorn."""
    lane = c["lane"]
    a = c["args"]
    q = lane % 16
    gr = [_readlane_f32(tot_l, 1 + e) for e in range(len(GRAM))]
    m = poll_pairs(c, [qidx(c, t, 8 + q)])[0]
    tr = ((gr[GDIAG[0]] + gr[GDIAG[1]]) + gr[GDIAG[2]]) + gr[GDIAG[3]]
    rms = hw_rsq(tr / fx.Float32(float(K)) + fx.Float32(EPS))
    z = fma(m * rms, ld_f32(a["scale"], 2), ld_f32(a["base"], 8 + q))
    sinkhorn_core(c, t, z)


def sinkhorn_core(c, t, v):
    lane = c["lane"]
    mx = max_row4(v)
    v = hw_exp2((v - mx) * fx.Float32(LOG2E))
    v = v / sum_row4(v) + fx.Float32(EPS)
    v = v / (sum_col4(v) + fx.Float32(EPS))
    for _ in range(SINKHORN - 1):
        v = v * hw_rcp(sum_row4(v) + fx.Float32(EPS))
        v = v * hw_rcp(sum_col4(v) + fx.Float32(EPS))
    _store_comb(c, t, v)


@traced
def _store_comb(c, t, v):
    if c["lane"] < 16:
        st(c["args"]["comb_out"], t * HC * HC + c["lane"], v)


@traced
def stage_sinkhorn(c, t):
    """Wave 7: comb' of row t (lane 4 r + q holds comb[r][q]; lanes 16.. are copies). Row sums by quad DPP,
    column sums by two row rotations (one DPP add each)."""
    lane = c["lane"]
    a = c["args"]
    v = fx.ptr_load(c["misc"] + (16 + lane % 16))
    mx = max_row4(v)
    v = hw_exp2((v - mx) * fx.Float32(LOG2E))
    v = v / sum_row4(v) + fx.Float32(EPS)
    v = v / (sum_col4(v) + fx.Float32(EPS))
    for _ in range_constexpr(SINKHORN - 1):
        v = v * hw_rcp(sum_row4(v) + fx.Float32(EPS))
        v = v * hw_rcp(sum_col4(v) + fx.Float32(EPS))
    if lane < 16:
        st(a["comb_out"], t * HC * HC + lane, v)


# ---------------------------------------------------------------- red2: the slices' second level
def reduce_task(c, task):
    """One wave: (row t, entry e) = divmod(task, W) summed over the NB slices (4 pairs a lane, then the wave,
    in a fixed order) -> the summed pair."""
    W, NB, lane = c["W"], c["NB"], c["lane"]
    t = task // W
    e = task % W
    n = (NB + 63) // 64
    vals = poll_pairs(
        c, [pidx(c, t, e, fx.min(lane + 64 * j, NB - 1)) for j in range(n)]
    )
    v = fx.Float32(0.0)
    for j in range(n):
        v = v + (lane + 64 * j < NB).select(vals[j], fx.Float32(0.0))
    v = butterfly(v, (32, 16, 8, 4, 2, 1))
    _put_copies(c, t, e, v)


@traced
def _put_copies(c, t, e, v):
    lane = c["lane"]
    if lane < NQ:
        put_pair(c, qidx(c, t, e, lane), v)


@traced
def stage_tasks(c, b):
    """After its publish, wave k of slice b reduces task k NB + b (S W tasks: waves 0 .. ceil(S W / NB) - 1)."""
    wave = c["wave"]
    ntask = c["S"] * c["W"]
    for k in range_constexpr((ntask + c["NB"] - 1) // c["NB"]):
        if (wave == k) & (b + k * c["NB"] < ntask):
            reduce_task(c, b + k * c["NB"])


# ---------------------------------------------------------------- dist (v3): y in the slices
# Slices publish (24 mixes, sum R'^2, Gram) a row; row CTAs reduce them, publish (pre, rms_y) a row and run the
# Sinkhorn; the slices then finish y + RMSNorm of their own 32 columns. A slice needs only its own columns of
# x: the form an in-kernel all-reduce (each CTA sums its columns over the ranks) can feed directly.
FR = False  # diagnostic: an opaque move on each R' value before it is packed (``fr``)
GF = False  # diagnostic: the slice's Gram from the bf16-rounded values recomputed in f32, not re-read words (``gf``)


def _opaque_f32(v):
    from flydsl._mlir.dialects import llvm as _llvm

    w = _llvm.inline_asm(
        T.i32,
        [fx.Float32(v).bitcast(fx.Int32).ir_value()],
        "v_mov_b32 $0, $1",
        "=v,v",
        has_side_effects=True,
    )
    return fx.Int32(w).bitcast(fx.Float32)


def gram_part(rp):
    """A lane's 4 columns x 4 streams: [sum R'^2] + Gram of bf16 R' (10), and bf16 R' (2 words a stream)."""
    if FR:
        rp = [[_opaque_f32(v) for v in row] for row in rp]
    sq = fx.Float32(0.0)
    if not LT:
        for i in range(HC):
            for cc in range(4):
                sq = fma(rp[i][cc], rp[i][cc], sq)
    rbw = [pack_bf16(rp[i]) for i in range(HC)]
    gram = [fx.Float32(0.0) for _ in GRAM]
    for cc in range(4):
        if GF:
            r = [fx.Float32(fx.Float32(rp[i][cc]).to(fx.BFloat16)) for i in range(HC)]
        else:
            r = [bf_at(rbw[i], cc) for i in range(HC)]
        for e, (j, l) in enumerate(GRAM):
            gram[e] = fma(r[j], r[l], gram[e])
    return [sq] + gram, rbw


def store_gpart(c, nt, vals):
    """Every lane of waves 0 / 4 (column group cg): its 4 columns' 11 sums of row r -> LDS gpart
    [nt][cg][lane group g][r][12] (summed by ``publish_v3`` in a fixed order; no cross-lane ops)."""
    lane = c["lane"]
    cg = c["wave"] >> 2
    base = (((nt * 2 + cg) * 4 + lane // 16) * 16 + lane % 16) * 12
    for e in range(len(vals)):
        fx.ptr_store(vals[e], c["gpart"] + (base + e))


def publish_v3(c, b, idx):
    """(row t, e): e < 24 the mixes (4 K-step waves in order), else sum R'^2 / Gram (2 column groups)."""
    red = c["red"]
    t = idx // PART3
    e = idx % PART3
    nt = t // 16
    ee = fx.min(e, MIX - 1)
    nn = ee % 16
    src = ((nt * WAVES + ee // 16) * 64 + 16 * (nn // 4) + t % 16) * 4 + nn % 4
    v = fx.ptr_load(red + src)
    for ks in range(1, 4):
        v = v + fx.ptr_load(red + (src + ks * 2 * 256))
    g = fx.max(e - MIX, 0)
    gsrc = ((nt * 8) * 16 + t % 16) * 12 + g
    gv = fx.ptr_load(c["gpart"] + gsrc)
    for k in range(1, 8):  # (column group, lane group) in order
        gv = gv + fx.ptr_load(c["gpart"] + (gsrc + k * 16 * 12))
    put_pair(c, pidx(c, t, e, b), (e < MIX).select(v, gv))


def local_gates(c, t):
    """lg (dist + red2): a slice lane's row t: pre[0..3] and rms_y from the summed mixes / Gram (polled), the
    same arithmetic as the row CTA's ``gates_math`` (lt numerics). Returns (pre 4, rms_y)."""
    a = c["args"]
    tc = fx.min(t, c["S"] - 1)
    v = poll_pairs(
        c,
        [qidx(c, tc, e) for e in range(HC)]
        + [qidx(c, tc, MIX + 1 + q) for q in range(len(GRAM))],
    )
    m, gr = v[:HC], v[HC:]
    tr = ((gr[GDIAG[0]] + gr[GDIAG[1]]) + gr[GDIAG[2]]) + gr[GDIAG[3]]
    rms = hw_rsq(tr / fx.Float32(float(K)) + fx.Float32(EPS))
    s0 = ld_f32(a["scale"], 0)
    p = [
        sigmoid(fma(m[j] * rms, s0, ld_f32(a["base"], j))) + fx.Float32(EPS)
        for j in range(HC)
    ]
    diag = fx.Float32(0.0)
    for j in range(HC):
        diag = diag + (p[j] * p[j]) * gr[GDIAG[j]]
    off = fx.Float32(0.0)
    for e in range(len(GRAM)):
        if GRAM[e][0] != GRAM[e][1]:
            off = off + (p[GRAM[e][0]] * p[GRAM[e][1]]) * gr[e]
    ssy = diag + fx.Float32(2.0) * off
    return p, hw_rsq(ssy / fx.Float32(float(H)) + fx.Float32(EPS))


def local_gates_poll(c, t, b):
    """local_gates for row t from copy b % NQ of the sums, polled with a back-off."""
    a = c["args"]
    tc = fx.min(t, c["S"] - 1)
    cp = b % NQ
    v = poll_pairs(
        c,
        [qidx(c, tc, e, cp) for e in range(HC)]
        + [qidx(c, tc, MIX + 1 + q, cp) for q in range(len(GRAM))],
        sleep=2,
    )
    m, gr = v[:HC], v[HC:]
    tr = ((gr[GDIAG[0]] + gr[GDIAG[1]]) + gr[GDIAG[2]]) + gr[GDIAG[3]]
    rms = hw_rsq(tr / fx.Float32(float(K)) + fx.Float32(EPS))
    s0 = ld_f32(a["scale"], 0)
    p = [
        sigmoid(fma(m[j] * rms, s0, ld_f32(a["base"], j))) + fx.Float32(EPS)
        for j in range(HC)
    ]
    diag = fx.Float32(0.0)
    for j in range(HC):
        diag = diag + (p[j] * p[j]) * gr[GDIAG[j]]
    off = fx.Float32(0.0)
    for e in range(len(GRAM)):
        if GRAM[e][0] != GRAM[e][1]:
            off = off + (p[GRAM[e][0]] * p[GRAM[e][1]]) * gr[e]
    ssy = diag + fx.Float32(2.0) * off
    return p, hw_rsq(ssy / fx.Float32(float(H)) + fx.Float32(EPS))


@traced
def slice_gates_lds(c, b):
    """lgq: wave 0 lanes < 16 (rows r, r + 16) form the rows' gates once per slice -> LDS gl[t][5], then the flag."""
    lane = c["lane"]
    if lane < 16:
        for nt in range_constexpr(c["NT"]):
            if lane + 16 * nt < c["S"]:
                _gates_row_to_lds(c, lane + 16 * nt, b)
    rocdl.s_waitcnt(lgkmcnt=0)
    if lane == 0:
        fx.ptr_store(c["tag"].bitcast(fx.Float32), c["gl"] + 4 * 32 * 5 + 1)


def _gates_row_to_lds(c, t, b):
    p, ry = local_gates_poll(c, t, b)
    for j in range(HC):
        fx.ptr_store(p[j], c["gl"] + (t * 5 + j))
    fx.ptr_store(ry, c["gl"] + (t * 5 + 4))


@traced
def wait_gl_flag(c):
    tag = c["tag"]
    v = fx.ptr_load(c["gl"] + 4 * 32 * 5 + 1).bitcast(fx.Int32)
    while v != tag:
        rocdl.s_sleep(0)
        v = fx.ptr_load(c["gl"] + 4 * 32 * 5 + 1).bitcast(fx.Int32)


def slice_y_lds(c, t, col0, rbw, wv, ok):
    """lgq: y of the lane's 4 columns from the slice's gates in LDS -> bf16 x_out."""
    tc = fx.min(t, c["S"] - 1)
    p = [fx.ptr_load(c["gl"] + (tc * 5 + j)) for j in range(HC)]
    ry = fx.ptr_load(c["gl"] + (tc * 5 + 4))
    ws = unpack4(wv)
    outs = []
    for cc in range(4):
        r = [bf_at(rbw[i], cc) for i in range(HC)]
        outs.append(norm_out(fold(p, r), ws[cc], ry))
    store_x(c, t, col0, outs, ok)


def slice_y_local(c, t, col0, rbw, wv, ok):
    """lg: y of the lane's 4 columns from locally formed gates -> bf16 x_out."""
    p, ry = local_gates(c, t)
    ws = unpack4(wv)
    outs = []
    for cc in range(4):
        r = [bf_at(rbw[i], cc) for i in range(HC)]
        outs.append(norm_out(fold(p, r), ws[cc], ry))
    store_x(c, t, col0, outs, ok)


def slice_y(c, t, col0, rbw, wv, ok):
    """Waves 0 / 4: row t's gates (polled), y of the lane's 4 columns -> bf16 x_out."""
    a = c["args"]
    tc = fx.min(t, c["S"] - 1)
    g = poll_pairs(c, [gidx(c, tc, q) for q in range(GATES)])
    ws = unpack4(wv)
    outs = []
    for cc in range(4):
        r = [bf_at(rbw[i], cc) for i in range(HC)]
        outs.append(norm_out(fold(g[0:4], r), ws[cc], g[4]))
    store_x(c, t, col0, outs, ok)


@traced
def store_x(c, t, col0, outs, ok):
    if ok:
        st(
            c["args"]["x_out"],
            (t * H + col0) // 2,
            fx.Vector.from_elements(pack_bf16(outs), fx.Int32),
        )


@traced
def stage_slice_v3(c, b, pre=None):
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    if const_expr(pre is None):
        pre = slice_loads_v2(c, b)
    col0, fn, rows = pre
    wv = ld_i32(c["args"]["norm_w"], col0 // 2, 2)
    sp1 = ((wave >> 1) & 1) == 1
    owner = (wave & 3) == 0  # waves 0 / 4: the column group's residual, Gram, y
    if const_expr(c["lg"] and c["lgq"]):
        _clear_gl_flag(c)
    ah, al = hi_lo([fn[q // 4][q % 4] for q in range(8)])
    keep = []
    if const_expr(c.get("sep", 1)):
        # phases kept apart (sched barriers): R' of every row tile (VALU), the residual, Gram and bf16 words;
        # then the MFMAs. Interleaving them at two row tiles lost FMA results of one lane group (21 / 28 rows).
        rps = []
        for nt in range_constexpr(c["NT"]):
            rp = slice_rows(c, nt, rows[nt])
            vals, rbw = gram_part(rp)
            if rows[nt][1] & owner:
                store_resid_words(c, rows[nt][0], col0, rbw)
            if owner:
                store_gpart(c, nt, vals)
            keep.append(rbw)
            rps.append(rp)
            rocdl.sched_barrier(0)
        for nt in range_constexpr(c["NT"]):
            rp = rps[nt]
            bh, bl = b_operand(
                [sp1.select(rp[2 + q // 4][q % 4], rp[q // 4][q % 4]) for q in range(8)]
            )
            acc = mfma3(ah, al, bh, bl, fx.Vector.filled(4, 0.0, fx.Float32))
            fx.ptr_store(acc, red + ((nt * WAVES + wave) * 64 + lane) * 4)
            rocdl.sched_barrier(0)
    else:
        for nt in range_constexpr(c["NT"]):
            rp = slice_rows(c, nt, rows[nt])
            vals, rbw = gram_part(rp)
            if const_expr(not c.get("lr", 0)):
                if rows[nt][1] & owner:
                    store_resid_words(c, rows[nt][0], col0, rbw)
            if owner:
                store_gpart(c, nt, vals)
            keep.append(rbw)
            bh, bl = b_operand(
                [sp1.select(rp[2 + q // 4][q % 4], rp[q // 4][q % 4]) for q in range(8)]
            )
            acc = mfma3(ah, al, bh, bl, fx.Vector.filled(4, 0.0, fx.Float32))
            fx.ptr_store(acc, red + ((nt * WAVES + wave) * 64 + lane) * 4)
            if const_expr(c.get("sb", 0)):
                rocdl.sched_barrier(0)
    gpu.barrier()
    stamp(c, 1)
    for rnd in range_constexpr((S * PART3 + THREADS - 1) // THREADS):
        if tid + THREADS * rnd < S * PART3:
            publish_v3(c, b, tid + THREADS * rnd)
    stamp(c, 2)
    if const_expr(c.get("pb", 0)):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
    if const_expr(c["red2"]):
        stage_tasks(c, b)
    stamp(c, 4)
    if const_expr(c["lg"] and c["lgq"]):
        if wave == 0:
            slice_gates_lds(c, b)
        stamp(c, 5)
        if owner:
            wait_gl_flag(c)
            for nt in range_constexpr(c["NT"]):
                slice_y_lds(c, rows[nt][0], col0, keep[nt], wv, rows[nt][1])
    elif owner:
        for nt in range_constexpr(c["NT"]):
            if const_expr(c["lg"]):
                slice_y_local(c, rows[nt][0], col0, keep[nt], wv, rows[nt][1])
            else:
                slice_y(c, rows[nt][0], col0, keep[nt], wv, rows[nt][1])
    if const_expr(c.get("lr", 0)):
        # late residual stores (lr): from the kept words, after the y phase (at two row tiles the
        # early stores lost data in one lane group; their operand VGPRs were rewritten right after them)
        for k in range_constexpr(c["NT"]):
            store_resid_late(c, rows[k][0], col0, keep[k], rows[k][1] & owner)
    if const_expr(c.get("prof", 0)):
        rocdl.s_waitcnt(vmcnt=0)
    stamp(c, 3)


def poll_row_v3(c, t):
    """Lane e < 35 of wave w: slices [BPW w, BPW (w + 1)) of row t's record entry e, in order -> LDS."""
    NB, lane, wave = c["NB"], c["lane"], c["wave"]
    bpw = NB // WAVES
    got = poll_pairs(c, [pidx(c, t, lane, wave * bpw + q) for q in range(bpw)])
    v = got[0]
    for q in range(1, bpw):
        v = v + got[q]
    fx.ptr_store(v, c["msum"] + (wave * 40 + lane))


@traced
def row_gates_v3(c, t):
    """Wave 0: row t's sums -> gates (mailbox, for the slices), post (out), comb logits (LDS)."""
    lane = c["lane"]
    a = c["args"]
    ms, misc = c["msum"], c["misc"]
    e = fx.min(lane, PART3 - 1)
    if const_expr(c["red2"]):
        tot_l = poll_pairs(c, [qidx(c, t, e)])[0]
    else:
        tot_l = fx.ptr_load(ms + e)
        for w in range_constexpr(1, WAVES):
            tot_l = tot_l + fx.ptr_load(ms + (w * 40 + e))
    n = fx.min(lane, MIX - 1)
    m = tot_l
    sq = _readlane_f32(tot_l, MIX)
    gr = [_readlane_f32(tot_l, MIX + 1 + q) for q in range(len(GRAM))]
    ry, direct, z, sg, prev = gates_math(c, n, m, sq, gr)
    if const_expr(not c["lg"]):
        if lane < 4:
            put_pair(c, gidx(c, t, lane), prev)
        if lane == 4:
            put_pair(c, gidx(c, t, 4), ry)
    if (lane >= 4) & (lane < 8):
        st(a["post_out"], t * HC + lane - 4, sg * fx.Float32(POST_MULT))
    if (lane >= 8) & (lane < MIX):
        fx.ptr_store(z, misc + (8 + lane))


@traced
def stage_row_v3(c, t):
    lane, wave = c["lane"], c["wave"]
    stamp(c, 1)
    if const_expr(not c["red2"]):
        if lane < PART3:
            poll_row_v3(c, t)
        gpu.barrier()
    stamp(c, 2)
    if wave == 0:
        row_gates_v3(c, t)
    gpu.barrier()
    stamp(c, 3)
    if wave == WAVES - 1:
        stage_sinkhorn(c, t)
    if const_expr(c.get("prof", 0)):
        rocdl.s_waitcnt(vmcnt=0)
    stamp(c, 4)
    stamp(c, 5, (WAVES - 1) * 64)


# ---------------------------------------------------------------- the launch
def build_mhc(S: int, opts: dict | None = None, role: int = ROLE_BOTH):
    """The boundary launch for S rows: launch(x, res_in, post_in, comb_in, fn, scale, base, norm_w,
    res_out, x_out, post_out, comb_out, mbox, epoch)."""
    opts = dict(opts or {})
    lt_flag = bool(int(opts.get("lt", 1)))
    ipack_flag = bool(int(opts.get("ipack", 0)))
    NB = slices_of(opts)
    NT = (S + 15) // 16
    assert 1 <= S <= 32 and NB % WAVES == 0
    if role == ROLE_BOTH:
        grid, first, ncta = NB + S, 0, NB + S
    elif role == ROLE_SLICES:
        grid, first, ncta = NB, 0, 0
    else:
        grid, first, ncta = S, NB, S
    stop = guard_stop()
    keyed = (S, NB, role, tuple(sorted(opts.items())), SOURCES, stop)
    dist = int(opts.get("dist", 0))
    assert not dist or cols_of(opts) == 32
    slice_fn = (
        stage_slice_v3
        if dist
        else (stage_slice_v2 if cols_of(opts) == 32 else stage_slice)
    )
    row_fn = stage_row_v3 if dist else stage_row
    vtag = hashlib.sha256(repr(keyed).encode()).hexdigest()[:8]
    name = f"dsv4_mhc_boundary_s{S}_r{role}_g{int(stop)}_{vtag}"

    @fx.struct
    class Lds:
        red: fx.Array[
            fx.Float32, NT * (2 if cols_of(opts) == 128 else 1) * WAVES * 64 * 4, 16
        ]
        gsum: fx.Array[fx.Float32, WAVES * 16, 16]
        msum: fx.Array[fx.Float32, WAVES * 40, 16]
        gpart: fx.Array[fx.Float32, NT * 8 * 16 * 12, 16]
        gl: fx.Array[fx.Float32, 4 * 32 * 5 + 4, 16]
        misc: fx.Array[fx.Float32, 64, 16]
        ep: fx.Array[fx.Int32, 4, 16]  # the launch epoch thread 0 read

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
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
        _set_lt(
            lt_flag, ipack_flag, int(opts.get("fr", 0)), int(opts.get("gf", 0))
        )  # trace time: this build's options
        with _guard.scope(_guard.Guard(epoch, stop=stop)):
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
        # thread 0 reads the epoch once, every wave takes it from LDS after a CTA barrier
        ep = XE.read_epoch(
            lambda: ld_i32(epoch, EPOCH_WORD, 1, CM_DEV), tid, lds.ep.ptr
        )
        c = {
            "S": S,
            "NB": NB,
            "NT": NT,
            "COLS": cols_of(opts),
            "slice_fn": slice_fn,
            "row_fn": row_fn,
            "sb": int(opts.get("sb", 0)),
            "sep": int(opts.get("sep", 0)),
            "pk": int(opts.get("pk", 1))
            and (red2_of(opts) or int(opts.get("rd", 0)))
            and not int(opts.get("dist", 0)),
            "rd": int(opts.get("rd", 0)) and not int(opts.get("dist", 0)),
            "es": int(opts.get("es", 1))
            and red2_of(opts)
            and not int(opts.get("dist", 0))
            and LT_OPT(opts),
            "pb": int(opts.get("pb", 0)),
            "lr": int(opts.get("lr", 0)),
            "W": rec_width(opts),
            "red2": red2_of(opts),
            "lg": lg_of(opts),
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
            "args": dict(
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
        }
        stamp(c, 0)
        run_mhc(c, bid, role, ep, ncta)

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
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch


@traced
def run_mhc(c, bid, role, ep, ncta):
    NB = c["NB"]
    sl = c["slice_fn"]
    if const_expr(role == ROLE_BOTH):
        if bid < NB:
            sl(c, bid)
        else:
            c["row_fn"](c, bid - NB)
    elif const_expr(role == ROLE_SLICES):
        sl(c, bid)
    else:
        c["row_fn"](c, bid - NB)
    if const_expr(ncta > 0):
        arrive(c, ep, ncta)


@traced
def arrive(c, ep, ncta):
    """The last CTA of the launch to get here moves the epoch on (every CTA read it at its start)."""
    if c["tid"] == 0:
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            c["epoch"] + fx.Int64(4 * ARRIVE_WORD),
        )
        old = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        if old == ncta - 1:
            st(c["epoch"], ARRIVE_WORD, fx.Int32(0), CM_DEV)
            st(c["epoch"], EPOCH_WORD, ep + 1, CM_DEV)
