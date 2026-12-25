# SPDX-License-Identifier: Apache-2.0
"""attn_front: steps 1-4 of DeepSeek-V4-Pro's attention half layer (TP8 rank, gfx950).

Given the normed layer input x [S, 7168] bf16, positions [S] int64 and the SWA ring rows [S] int32:

  1  x -> FP8 per 1x128 group (stock: aiter per_group_quant_hip, fp32 scale max(amax, 1e-10) * fl32(1/448))
     -> wqkv_a (A8W8, 128x128 fp32 block scales, (16,16)-preshuffled) -> qkv_a [S, 2048] bf16
  2  q_lora = qkv_a[:, :1536] -> RMSNorm(q_norm) -> q_lora_norm bf16, FP8 per 128 (scale amax / 448)
  3  wq_b (same GEMM) -> q [S, 8192] bf16
  4  q: per head RMSNorm, GPT-J RoPE on the last 64, FP8 of the first 448 in 7 groups of 64 (E8M0
     RoundUp) packed like a pool row -> q_out [S, 16, 512] fp8, q_rope [S, 16, 64] bf16;
     kv = qkv_a[:, 1536:]: RMSNorm(kv_norm), same RoPE / quant -> written to unified_kv[loc] /
     unified_kv_rope[loc] (the SWA ring rows).

Work split (256 CTAs x 512 threads, one a CU):

  A  (GEMM1) CTA b owns wqkv_a rows 8b .. 8b+7 over all of K: waves 0..6 take 8 K blocks of 128
     each (the 8 rows ride MFMA rows 0..7, rows 8..15 load the same bytes), quantizing their x slice
     in registers (a lane holds token lane % 16, the 4 lanes of a token share a 128 group); wave 7
     sums the 7 partials in wave order, rounds to bf16 and stores qkv_a.
  B  (GEMM2) CTA b owns wq_b rows 32b .. 32b+31 (two 16-row tiles) over all of K: waves 0..5 take
     2 K blocks each; each wave normalizes and quantizes its q_lora slice itself (the sum of squares
     over 1536 goes through LDS), then multiplies both tiles; the waves' partials are summed in
     wave order -> q bf16.
  C  (step 4) a wave a (token, head) for q, a wave a token for kv, exactly as aiter's
     fused_qk_norm_rope_group_quant coarse kernel.

``plan`` picks how the phases map to launches: "k3" = A | B | C, "k2" = A | B+C (per-head
counters), "k1" = A+B+C (a grid counter after A, per-head counters after B).
"""

# no ``from __future__ import annotations``: FlyDSL reads the LDS struct's annotations as types
import hashlib
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common.mx import mfma_scaled
from sgl_amd_mono.common.sync import _spin

try:  # the latest common/sync._spin takes the first load's words (``first``)
    import inspect as _inspect

    _SPIN_FIRST = (
        "first"
        in _inspect.signature(
            _spin.__wrapped__ if hasattr(_spin, "__wrapped__") else _spin
        ).parameters
    )
except (TypeError, ValueError):
    _SPIN_FIRST = False
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    hw_rcp,
    hw_rsq,
    lane_gather,
    rsrc,
)
from sgl_amd_mono.common.plan import kernel_sources

try:
    from sgl_amd_mono.common.ops import traced
except (
    ImportError
):  # the latest common/ dropped the helper: the same AST rewrite, from FlyDSL
    from flydsl.compiler.ast_rewriter import ASTRewriter

    traced = ASTRewriter.transform

# ---------------------------------------------------------------- shapes (TP8 rank)
HIDDEN = 7168
NQA = 2048  # wqkv_a rows: q_lora 1536 | kv 512
QL = 1536
KVD = 512
NQ = 8192  # wq_b rows: 16 heads x 512
HEADS = 16
HD = 512
NOPE = 448
ROPE = 64
K1 = HIDDEN // 128  # 56
K2 = QL // 128  # 12
BLOCKS = 256
THREADS = 512
WAVES = 8
A_WAVES = 8  # GEMM1 waves = stock's 8 K splits (Triton NUM_KSPLIT 8 for M <= 64): 7 K blocks each
KW1 = K1 // A_WAVES  # 7 K blocks a GEMM1 wave
B_WAVES = 6  # GEMM2 waves
KW2 = K2 // B_WAVES  # 2 K blocks a GEMM2 wave
ROWS1 = NQA // BLOCKS  # 8
ROWS2 = NQ // BLOCKS  # 32
CTAS_PER_HEAD = HD // ROWS2  # 16
assert KW1 * A_WAVES == K1 and KW2 * B_WAVES == K2

_STREAM = fx.Stream(None)
SOURCES = kernel_sources(__name__)


def cdiv(a, b):
    return -(-a // b)


@dataclass(frozen=True)
class FrontConfig:
    rows: int  # S
    plan: str = "k3"
    max_pos: int = (
        1 << 20
    )  # RoPE table rows (positions are clamped into it, as aiter does)
    eps_q: float = 1e-6  # q_norm's variance_epsilon
    eps_qk: float = 1e-6  # the per-head / kv RMSNorm eps
    prof: bool = False  # k1: per-CTA clock stamps into scratch (see PROF_AT)
    idx: bool = (
        False  # CSA layer: also the indexer's wq_b (5b) on the same q_lora_fp8 -> idx.q
    )
    xfirst: bool = False  # quantize x before issuing the weight loads
    prep4: bool = False  # k1t: q_lora prep on waves 4..7 (3 K blocks each), GEMM2 units on waves 0..3
    now: bool = (
        False  # test only: no weight traffic (the weight loads read a zero-size buffer)
    )
    xq16: bool = False  # x quant: 16 elements a lane (a 128 group = 8 lanes, 3 butterfly steps), med3 clamp
    bdense: bool = False  # q_lora prep: all 8 waves, 8 lanes a (token, K block) pair (no padded token lanes)
    noclamp: bool = False  # xq16 / bdense: no range clamp before the FP8 convert (|v| <= 448 (1 + 4 ulp) rounds to 448)
    pfb: bool = False  # k3: launch A also reads launch B's weight rows of the same CTA (L2 / MALL warm for B)
    early: bool = False  # k3: weight scales loaded before the weights (not after the barrier); RoPE rows gathered in A for C
    tg2: bool = False  # k3 launch A: two token groups, 128 CTAs each, a CTA = a 16-row tile x its group's tokens (half the x quant)
    tg_cm: int = 0  # tg2: the weight loads' cache policy (0: cached, so the other group's CTA on the XCD hits L2)
    tg4: bool = False  # tg2 with four token groups (32 rows a CTA); needs rows >= 8
    lastc: bool = False  # k3 without launch C: each head's last-arriving B CTA does the head's step 4 (A | B+C)
    lastc_pf: bool = False  # lastc: every B CTA reads its waves' tokens' positions at the start and their cos / sin rows
    #                         while the arrival atomic is in flight (the last CTA's step 4 then waits on q only)


# ---------------------------------------------------------------- memory helpers
def gld(r, off, n=4, cm=0):
    """``n`` i32 words at word offset ``off`` of buffer resource ``r``."""
    v = bo.buffer_load(r, off, vec_width=n, dtype=T.i32, cache_modifier=cm)
    return fx.Vector(v) if n > 1 else fx.Int32(v)


def gst(r, off, v, cm=0, mask=None):
    """A store at word / element offset ``off``; ``mask`` moves the offset to 2 GB, so ``r`` must be
    sized (num_records = the buffer's bytes) for a masked-off store to drop."""
    bo.buffer_store(v, r, off, mask=mask, cache_modifier=cm)


def lds_f(ptr):
    return fx.ptr_load(ptr).bitcast(fx.Float32)


def lds_put_f(v, ptr):
    fx.ptr_store(fx.Float32(v).bitcast(fx.Int32), ptr)


def bf16x8(w):
    """A dwordx4 of 8 bf16 -> 8 f32 in element order."""
    out = []
    for d in range(4):
        out += [bf_lo(w[d]), bf_hi(w[d])]
    return out


def pack_bf16(a, b):
    """Two f32 -> one word of (bf16(a), bf16(b)), RNE."""
    return (
        fx.Vector.from_elements([a, b], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
    )


def fma(a, b, c):
    return fx.Float32(fmath.fma(fx.Float32(a), fx.Float32(b), fx.Float32(c)))


def div_rn(x, d):
    """IEEE x / d (round to nearest), from v_rcp and one fma correction."""
    r = hw_rcp(d)
    q = x * r
    return fma(fma(-q, d, x), r, q)


def clamp448(v):
    return fx.max(fx.min(v, fx.Float32(448.0)), fx.Float32(-448.0))


def fit448(c, v):
    """The range clamp before the FP8 convert, or nothing (cfg.noclamp: the products are within 448 (1 + 4 ulp),
    which the convert rounds to 448: checked on the hardware)."""
    return v if c["cfg"].noclamp else med448(v)


def med448(v):
    """v_med3_f32(v, -448, 448): the same clamp in one instruction (finite v)."""
    from flydsl._mlir.dialects import llvm as _llvm

    args = [
        fx.Float32(v).ir_value(),
        fx.Float32(-448.0).ir_value(),
        fx.Float32(448.0).ir_value(),
    ]
    return fx.Float32(
        _llvm.call_intrinsic(T.f32, "llvm.amdgcn.fmed3.f32", args, [], [])
    )


def e8m0_roundup(amax):
    """aiter fp_f32_to_e8m0_block_scale<RoundUp, FP8_E4M3>: (byte, 1 / dq) for amax > 0 (finite)."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 0xFF
    e = e + ((u & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
    inv = ((254 - e) << 23).bitcast(fx.Float32)  # exact 2^(127-e) for e in [1, 253]
    return e, inv


def mfma_fp8(a, b):
    """One 16x16x128 FP8 MFMA at unit scales, from zero."""
    return mfma_scaled(
        a, b, fx.Vector.filled(4, 0.0, fx.Float32), fx.Int32(127), fx.Int32(127)
    )


def b_operand(vals):
    """32 f32 (already scaled and in range: bytes 16j.. then 64+16j..) -> the 8-dword FP8 operand."""
    words = [
        fp8_pack4(vals[4 * k], vals[4 * k + 1], vals[4 * k + 2], vals[4 * k + 3])
        for k in range(8)
    ]
    return fx.Vector.from_elements(words, fx.Int32)


def a_operand(lo, hi):
    return fx.Vector.from_elements(
        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
    )


def ctiles(S):
    return cdiv(S, 16)


# ---------------------------------------------------------------- phase A: x quant + wqkv_a
X_ROW_W = (
    HIDDEN + 16
) // 4  # an FP8 x row in LDS (words), padded 16 B against bank conflicts
XCH = HIDDEN // 8  # 16 B chunks (8 bf16) of an x row


def a_weight_loads(c):
    """GEMM1 operands of this wave: KW1 K blocks of the CTA's 8 rows (lanes l and l^8 load the same row)."""
    lane, wave, bid = c["lane"], c["wave"], c["bid"]
    wv = fx.min(wave, A_WAVES - 1)
    nb = bid // 2
    ro = (bid % 2) * 8 + lane % 8
    j = lane // 16
    base = nb * (16 * HIDDEN // 4) + 64 * j + 4 * ro  # words
    # wave 7 reads through a zero-size buffer: zeros, no traffic
    r = rsrc(
        c["w1"],
        (wave < A_WAVES).select(
            fx.Int64(0 if c["cfg"].now else 0xFFFFFFFF), fx.Int64(0)
        ),
    )
    ops = []
    for i in range(KW1):
        off = base + (wv * KW1 + i) * 512
        ops.append((gld(r, off, 4, CM_NT), gld(r, off + 256, 4, CM_NT)))
    return ops


def a_x_issue(c, ct):
    """Every thread's x chunks (16 B = 8 bf16) of tokens 16 ct .. 16 ct + 15: issued, not yet used."""
    S, tid = c["S"], c["tid"]
    n_tok = min(16, S - 16 * ct)
    rounds = cdiv(n_tok * XCH, THREADS)
    r = rsrc(c["x"], S * HIDDEN * 2)  # chunks past the last token read zeros
    out = []
    for k in range(rounds):
        ch = tid + THREADS * k
        t = 16 * ct + ch // XCH
        out.append(gld(r, t * (HIDDEN // 2) + (ch % XCH) * 4, 4, c["cm_x"]))
    return out


def a_x_quant(c, ct, loads):
    """stock per_group_quant_hip: a 128 group = 16 chunks = 16 consecutive lanes; FP8 -> LDS xq, scale -> xs."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    n_tok = min(16, S - 16 * ct)
    for k, w in enumerate(loads):
        ch = tid + THREADS * k
        tl_ = ch // XCH
        cc = ch % XCH
        vals = bf16x8(w)
        amax = abs(vals[0])
        for v in vals[1:]:
            amax = fx.max(amax, abs(v))
        amax = butterfly(amax, (1, 2, 4, 8), fx.max)
        amax = fx.max(amax, fx.Float32(1e-10))
        scale = amax * fx.Float32(1.0 / 448.0)
        inv = div_rn(fx.Float32(1.0), scale)
        q = [clamp448(v * inv) for v in vals]
        w0 = fp8_pack4(q[0], q[1], q[2], q[3])
        w1 = fp8_pack4(q[4], q[5], q[6], q[7])
        live = tl_ < n_tok
        tlc = fx.min(tl_, n_tok - 1)
        dst = c["xq"] + tlc * X_ROW_W + cc * 2
        if const_expr(k + 1 < len(loads) or (len(loads) * THREADS) <= n_tok * XCH):
            fx.ptr_store(fx.Vector.from_elements([w0, w1], fx.Int32), dst)
            lds_sel_put(
                c, live & (lane % 16 == 0), scale, c["xs"] + tlc * K1 + cc // 16
            )
        else:
            lds_masked_put2(c, live, w0, w1, dst)
            lds_sel_put(
                c, live & (lane % 16 == 0), scale, c["xs"] + tlc * K1 + cc // 16
            )


XU = (
    HIDDEN // 16
)  # xq16: 32 B units (16 bf16) of an x row; a 128 group = 8 consecutive units = 8 consecutive lanes


def a_x_issue16(c, ct):
    """xq16: every thread's x units (32 B = 16 bf16) of tokens 16 ct .. 16 ct + 15: issued, not yet used."""
    S, tid = c["S"], c["tid"]
    n_tok = min(16, S - 16 * ct)
    rounds = cdiv(n_tok * XU, THREADS)
    r = rsrc(c["x"], S * HIDDEN * 2)  # units past the last token read zeros
    out = []
    for k in range(rounds):
        u = tid + THREADS * k
        t = 16 * ct + u // XU
        w = t * (HIDDEN // 2) + (u % XU) * 8
        out.append((gld(r, w, 4, c["cm_x"]), gld(r, w + 4, 4, c["cm_x"])))
    return out


def a_x_quant16(c, ct, loads):
    """xq16: as a_x_quant (the same per-element arithmetic, so the same bits), 16 elements a lane: the group's
    amax over 8 lanes (xor 1, 2, 4), the range clamp as one v_med3."""
    tid, lane = c["tid"], c["lane"]
    n_tok = min(16, c["S"] - 16 * ct)
    for k, (wa, wb) in enumerate(loads):
        u = tid + THREADS * k
        tl_ = u // XU
        uc = u % XU
        vals = bf16x8(wa) + bf16x8(wb)
        amax = abs(vals[0])
        for v in vals[1:]:
            amax = fx.max(amax, abs(v))
        amax = butterfly(amax, (1, 2, 4), fx.max)
        amax = fx.max(amax, fx.Float32(1e-10))
        scale = amax * fx.Float32(1.0 / 448.0)
        inv = div_rn(fx.Float32(1.0), scale)
        q = [fit448(c, v * inv) for v in vals]
        ws = [
            fp8_pack4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3])
            for i in range(4)
        ]
        live = tl_ < n_tok
        tlc = fx.min(tl_, n_tok - 1)
        dst = c["xq"] + tlc * X_ROW_W + uc * 4
        if const_expr(k + 1 < len(loads) or (len(loads) * THREADS) <= n_tok * XU):
            fx.ptr_store(fx.Vector.from_elements(ws, fx.Int32), dst)
        else:
            lds_masked_put4(c, live, ws, dst)
        lds_sel_put(c, live & (lane % 8 == 0), scale, c["xs"] + tlc * K1 + uc // 8)


def a_x_issue_any(c, ct):
    """x loads in the layout of the configured quant (xq16 or the 8-a-lane original)."""
    return a_x_issue16(c, ct) if c["cfg"].xq16 else a_x_issue(c, ct)


def a_x_quant_any(c, ct, loads):
    if const_expr(c["cfg"].xq16):
        a_x_quant16(c, ct, loads)
    else:
        a_x_quant(c, ct, loads)


@traced
def lds_masked_put4(c, live, ws, dst):
    if live:
        fx.ptr_store(fx.Vector.from_elements(ws, fx.Int32), dst)


@traced
def lds_masked_put2(c, live, w0, w1, dst):
    if live:
        fx.ptr_store(fx.Vector.from_elements([w0, w1], fx.Int32), dst)


@traced
def lds_sel_put(c, pred, v, dst):
    if pred:
        lds_put_f(v, dst)


def a_scale_loads(c):
    """early: this wave's KW1 weight scales (contiguous words), issued before the weight loads."""
    wv = fx.min(c["wave"], A_WAVES - 1)
    r_ws = rsrc(c["ws1"])
    rb = c["bid"] // 16
    return [gld(r_ws, rb * K1 + wv * KW1 + i, 1) for i in range(KW1)]


def a_mfma(c, wops, ct, wsl=None):
    """This wave's GEMM1 partial (split = wave: 8 K blocks, fma(d, xs*ws, acc) in K order) -> LDS red.
    wsl: the weight scales, loaded early (else loaded here)."""
    S, lane, wave, bid = c["S"], c["lane"], c["wave"], c["bid"]
    n_tok = min(16, S - 16 * ct)
    wv = fx.min(wave, A_WAVES - 1)
    r_ws = rsrc(c["ws1"])
    rb = bid // 16  # the 128-row scale block of rows 8b..8b+7
    tt = fx.min(lane % 16, n_tok - 1)
    j = lane // 16
    acc = [fx.Float32(0.0)] * 4
    for i in range_constexpr(KW1):
        kb = wv * KW1 + i
        base = c["xq"] + tt * X_ROW_W + kb * 32 + 4 * j
        lo = fx.Vector(fx.ptr_load(base, result_type=fx.Vector.make_type(4, fx.Int32)))
        hi = fx.Vector(
            fx.ptr_load(base + 16, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        bop = a_operand(lo, hi)
        xsc = lds_f(c["xs"] + tt * K1 + kb)
        wsc = (gld(r_ws, rb * K1 + kb, 1) if wsl is None else wsl[i]).bitcast(
            fx.Float32
        )
        d = mfma_fp8(a_operand(*wops[i]), bop)
        s = xsc * wsc
        acc = [fma(d[e], s, acc[e]) for e in range(4)]
    for e in range_constexpr(4):
        lds_put_f(acc[e], c["red"] + (wave * 64 + lane) * 4 + e)


def phase_a_store(c, ct):
    """Wave 7 (its own GEMM1 loads consumed by now, so its vmcnt holds only these stores): the CTA's 8 rows x
    16 tokens of a column tile, the 8 splits summed in order -> qkv_a (bf16 pairs)."""
    S, lane, bid = c["S"], c["lane"], c["bid"]
    r_out = rsrc(c["qkv"], S * NQA * 2)  # sized: a masked store goes out of bounds
    p = lane // 16  # row pair 0..3
    t = lane % 16
    vals = []
    for rr in range_constexpr(2):
        r = 2 * p + rr
        src = c["red"] + (16 * (r // 4) + t) * 4 + r % 4
        v = lds_f(src)
        for w in range_constexpr(1, A_WAVES):
            v = v + lds_f(src + w * 256)
        vals.append(v)
    tok = ct * 16 + t
    word = pack_bf16(vals[0], vals[1])
    if const_expr(c.get("TAGGED", False)):
        t_publish_qkv(c, ct, tok, p, word)
    gst(r_out, (tok * NQA + ROWS1 * bid + 2 * p) // 2, word, c["cm_out"], mask=tok < S)


# ---- tg2: launch A over G token groups (G = 2; tg4: G = 4). CTA b: group g = b // (256 / G) (a contiguous range of
# tokens, sizes differing by at most one), wqkv_a rows of TT = G / 2 16-row tiles (all 16 MFMA rows distinct). Each CTA
# quantizes only its group's x (1 / G of the VALU and of the x traffic); a weight tile is read by the G groups' CTAs,
# which share an XCD (b, b + 256 / G, ...), so the repeated reads hit L2. The per-element arithmetic, the 8 K splits
# (= waves) and their summation order are as before, so the bits are too.
def tg_groups(c):
    return 4 if c["cfg"].tg4 else 2


def tg_ctx(c):
    """tg: (first token, token count (runtime), the largest group's count (static), the smallest (static))."""
    S = c["S"]
    G = tg_groups(c)
    base, rem = S // G, S % G
    g = c["bid"] // (BLOCKS // G)
    t0 = g * base + fx.min(g, fx.Int32(rem))
    nloc = (g < rem).select(fx.Int32(base + 1), fx.Int32(base))
    return t0, nloc, cdiv(S, G), base


def tg_tile0(c):
    """tg: the CTA's first 16-row tile (TT = G / 2 consecutive tiles)."""
    G = tg_groups(c)
    return (c["bid"] % (BLOCKS // G)) * (G // 2)


def a_weight_loads_tg(c):
    """tg: this wave's KW1 K blocks of each of the CTA's tiles (a lane: row lane % 16): [tile][K block] -> (lo, hi)."""
    lane, wave = c["lane"], c["wave"]
    wv = fx.min(wave, A_WAVES - 1)
    nb0 = tg_tile0(c)
    r = rsrc(c["w1"], fx.Int64(0 if c["cfg"].now else 0xFFFFFFFF))
    cm = c["cfg"].tg_cm
    out = []
    for k in range(tg_groups(c) // 2):
        base = (nb0 + k) * (16 * HIDDEN // 4) + 64 * (lane // 16) + 4 * (lane % 16)
        ops = []
        for i in range(KW1):
            off = base + (wv * KW1 + i) * 512
            ops.append((gld(r, off, 4, cm), gld(r, off + 256, 4, cm)))
        out.append(ops)
    return out


def a_x_issue_tg(c):
    """tg: the group's x units (32 B = 16 bf16; xq16 layout); units past the group read the next group's tokens
    or zeros past S (both unused)."""
    S, tid = c["S"], c["tid"]
    t0, _nloc, nmax, _nmin = tg_ctx(c)
    r = rsrc(c["x"], S * HIDDEN * 2)
    out = []
    for k in range(cdiv(nmax * XU, THREADS)):
        u = tid + THREADS * k
        w = (t0 + u // XU) * (HIDDEN // 2) + (u % XU) * 8
        out.append((gld(r, w, 4, c["cm_x"]), gld(r, w + 4, 4, c["cm_x"])))
    return out


def a_x_quant_tg(c, loads):
    """tg: a_x_quant16 over the group's tokens (LDS row = token within the group)."""
    tid, lane = c["tid"], c["lane"]
    _t0, nloc, _nmax, nmin = tg_ctx(c)
    for k, (wa, wb) in enumerate(loads):
        u = tid + THREADS * k
        tl_ = u // XU
        uc = u % XU
        vals = bf16x8(wa) + bf16x8(wb)
        amax = abs(vals[0])
        for v in vals[1:]:
            amax = fx.max(amax, abs(v))
        amax = butterfly(amax, (1, 2, 4), fx.max)
        amax = fx.max(amax, fx.Float32(1e-10))
        scale = amax * fx.Float32(1.0 / 448.0)
        inv = div_rn(fx.Float32(1.0), scale)
        q = [fit448(c, v * inv) for v in vals]
        ws = [
            fp8_pack4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3])
            for i in range(4)
        ]
        live = tl_ < nloc
        tlc = fx.min(tl_, nloc - 1)
        dst = c["xq"] + tlc * X_ROW_W + uc * 4
        if const_expr((k + 1) * THREADS <= nmin * XU):  # full in every group
            fx.ptr_store(fx.Vector.from_elements(ws, fx.Int32), dst)
        else:
            lds_masked_put4(c, live, ws, dst)
        lds_sel_put(c, live & (lane % 8 == 0), scale, c["xs"] + tlc * K1 + uc // 8)


def a_mfma_tg(c, wops):
    """tg: as a_mfma for each of the CTA's tiles (one x operand a K block for all of them) -> LDS red[tile]."""
    lane, wave = c["lane"], c["wave"]
    _t0, nloc, _nmax, _nmin = tg_ctx(c)
    nb0 = tg_tile0(c)
    tts = len(wops)
    wv = fx.min(wave, A_WAVES - 1)
    r_ws = rsrc(c["ws1"])
    tt = fx.min(lane % 16, nloc - 1)
    j = lane // 16
    acc = [[fx.Float32(0.0)] * 4 for _ in range(tts)]
    for i in range_constexpr(KW1):
        kb = wv * KW1 + i
        base = c["xq"] + tt * X_ROW_W + kb * 32 + 4 * j
        lo = fx.Vector(fx.ptr_load(base, result_type=fx.Vector.make_type(4, fx.Int32)))
        hi = fx.Vector(
            fx.ptr_load(base + 16, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        xsc = lds_f(c["xs"] + tt * K1 + kb)
        for k in range_constexpr(tts):
            wsc = gld(r_ws, ((nb0 + k) // 8) * K1 + kb, 1).bitcast(fx.Float32)
            d = mfma_fp8(a_operand(*wops[k][i]), a_operand(lo, hi))
            s = xsc * wsc
            acc[k] = [fma(d[e], s, acc[k][e]) for e in range(4)]
    for k in range_constexpr(tts):
        for e in range_constexpr(4):
            lds_put_f(
                acc[k][e], c["red"] + k * (WAVES * 64 * 4) + (wave * 64 + lane) * 4 + e
            )


def phase_a_store_tg(c):
    """tg, wave 7: lane (q, t) sums the 8 splits (in order) of rows 4q .. 4q + 3 of each tile for token t0 + t."""
    S, lane = c["S"], c["lane"]
    t0, nloc, _nmax, _nmin = tg_ctx(c)
    nb0 = tg_tile0(c)
    q = lane // 16
    t = lane % 16
    tok = t0 + t
    r_out = rsrc(c["qkv"], S * NQA * 2)
    for k in range_constexpr(tg_groups(c) // 2):
        vals = []
        for e in range_constexpr(4):
            src = c["red"] + k * (WAVES * 64 * 4) + (16 * q + t) * 4 + e
            v = lds_f(src)
            for w in range_constexpr(1, A_WAVES):
                v = v + lds_f(src + w * 256)
            vals.append(v)
        words = [pack_bf16(vals[0], vals[1]), pack_bf16(vals[2], vals[3])]
        gst(
            r_out,
            (tok * NQA + 16 * (nb0 + k) + 4 * q) // 2,
            fx.Vector.from_elements(words, fx.Int32),
            c["cm_out"],
            mask=t < nloc,
        )


@traced
def a_store_wave7_tg(c):
    if c["wave"] == WAVES - 1:
        phase_a_store_tg(c)


def run_a_tg(c, w1, xl):
    a_x_quant_tg(c, xl)
    gpu.barrier()
    stamp(c, 1)
    a_mfma_tg(c, w1)
    gpu.barrier()
    a_store_wave7_tg(c)


def run_a(c, w1, xl0, xdone=False, wsl=None, after_quant=None):
    """Phase A after its loads were issued: quantize x, the MFMAs, wave 7 stores qkv_a (per column tile).
    xdone: column tile 0's x is already quantized into LDS (and the barrier passed)."""
    x16 = c["cfg"].xq16
    for ct in range_constexpr(c["CT"]):
        if const_expr(not (xdone and ct == 0)):
            xl = xl0 if ct == 0 else (a_x_issue16(c, ct) if x16 else a_x_issue(c, ct))
            if const_expr(x16):
                a_x_quant16(c, ct, xl)
            else:
                a_x_quant(c, ct, xl)
            gpu.barrier()
        if const_expr(ct == 0):
            stamp(c, 1)
            if const_expr(after_quant is not None):
                after_quant()
        a_mfma(c, w1, ct, wsl)
        gpu.barrier()
        a_store_wave7(c, ct)
        if const_expr(ct + 1 < c["CT"]):
            gpu.barrier()


def a_prefetch_b(c):
    """pfb: the wq_b rows 32 bid .. 32 bid + 31 (48 KB contiguous; CSA: and the indexer's) that launch B's CTA bid
    reads, read here with the default (cached) policy after A's own loads, so B finds them in the XCD's L2 or the
    MALL (B's CTA bid lands on the same XCD as A's: dispatch is round-robin over the XCDs)."""
    tid = c["tid"]
    words = 2 * 16 * QL // 4
    out = []
    for base in [c["w2"]] + ([c["w2i"]] if c["IDX"] else []):
        r = rsrc(base)
        for k in range(words // (4 * THREADS)):
            out.append(gld(r, c["bid"] * words + (tid + THREADS * k) * 4, 4))
    return out


def a_prefetch_fold(loads):
    acc = fx.Int32(0)
    for v in loads:
        for d in range(4):
            acc = acc ^ v[d]
    return acc


@traced
def a_prefetch_sink(c, acc):
    """Keeps the prefetch loads alive: a store no CTA makes (bid < 256)."""
    if (acc == 0x5A5A5A5A) & (c["bid"] > 100000):
        gst(rsrc(c["scratch"]), 0, acc)


@traced
def a_store_wave7(c, ct):
    if c["wave"] == WAVES - 1:
        phase_a_store(c, ct)


# ---------------------------------------------------------------- phase B: q_norm + quant + wq_b (+ indexer wq_b)
QB_ROW_W = (QL + 16) // 4  # an FP8 q_lora row in LDS (words), padded 16 B
U_WAVES = 7  # waves 0..6 run the GEMM2 units; wave 7 owns no prefetch (it arrives at the grid counter)


def b_tiles(c):
    """16-row tiles of the CTA: wq_b rows 32b .. 32b+31 (2), then the indexer's wq_b rows (2, CSA)."""
    return 4 if c["IDX"] else 2


def b_units(c):
    """This wave's GEMM2 units u = (wave - w0) + nw k over the unit waves [w0, w0 + nw) (c["PU"]; k1 / k1x: 0..6,
    k1y: 0..3) -> (live, tile = u % tiles, K block = u // tiles)."""
    w0, nw = c.get("PU", (0, U_WAVES))
    n = b_tiles(c) * K2
    wave = c["wave"]
    wr = fx.max(wave - w0, 0)
    out = []
    for k in range(cdiv(n, nw)):
        u = wr + nw * k
        live = (u < n) & (wave >= w0) & (wave < w0 + nw)
        uc = fx.min(u, n - 1)
        out.append((live, uc % b_tiles(c), uc // b_tiles(c)))
    return out


def prep_waves(c):
    """The q_lora prep waves [w0, w0 + n), kb K blocks each (c["PB"]; k1 / k1x: 0..5 x 2, k1y: 4..7 x 3)."""
    return c.get("PB", (0, B_WAVES, KW2))


def prep_kb(c, i):
    """(live, K block) of this wave's i-th prep K block."""
    w0, n, kbs = prep_waves(c)
    wave = c["wave"]
    live = (wave >= w0) & (wave < w0 + n)
    wv = fx.min(fx.max(wave - w0, 0), n - 1)
    return live, wv * kbs + i


def b_weight_loads(c):
    """This wave's GEMM2 operands (dead units read zeros through a zero-size buffer)."""
    lane, bid = c["lane"], c["bid"]
    ops = []
    for live, tile, kb in b_units(c):
        nt = 2 * bid + tile % 2
        base = (tile < 2).select(c["w2"], c["w2i"]) if c["IDX"] else c["w2"]
        r = rsrc(
            base, live.select(fx.Int64(0 if c["cfg"].now else 0xFFFFFFFF), fx.Int64(0))
        )
        off = nt * (16 * QL // 4) + kb * 512 + 4 * lane
        ops.append((gld(r, off, 4, CM_NT), gld(r, off + 256, 4, CM_NT)))
    return ops


def b_qlora_loads(c, ct):
    """q_lora (qkv_a[:, :1536]) of this prep wave's K blocks, column tile ct."""
    S, lane = c["S"], c["lane"]
    t = ct * 16 + lane % 16
    j = lane // 16
    live, _ = prep_kb(c, 0)
    r = rsrc(c["qkv"], live.select(fx.Int64(S * NQA * 2), fx.Int64(0)))
    out = []
    for i in range(prep_waves(c)[2]):
        _, kb = prep_kb(c, i)
        w0 = (t * NQA + kb * 128 + 16 * j) // 2
        out.append(
            [
                gld(r, w0, 4, c["cm_in"]),
                gld(r, w0 + 4, 4, c["cm_in"]),
                gld(r, w0 + 32, 4, c["cm_in"]),
                gld(r, w0 + 36, 4, c["cm_in"]),
            ]
        )
    return out


def b_qnorm_w(c):
    """q_norm's weight at this prep wave's K blocks: raw words (bf16: 4 x dwordx4 a K block; fp32: 8), unpacked at use."""
    lane = c["lane"]
    j = lane // 16
    r = rsrc(c["qnw"])
    out = []
    for i in range(prep_waves(c)[2]):
        _, kb = prep_kb(c, i)
        e0 = kb * 128 + 16 * j
        if const_expr(c["QNW_F32"]):
            out.append(
                [gld(r, e0 + 4 * q, 4) for q in range(4)]
                + [gld(r, e0 + 64 + 4 * q, 4) for q in range(4)]
            )
        else:
            out.append(
                [
                    gld(r, e0 // 2, 4),
                    gld(r, e0 // 2 + 4, 4),
                    gld(r, e0 // 2 + 32, 4),
                    gld(r, e0 // 2 + 36, 4),
                ]
            )
    return out


def qnw_vals(c, words):
    if const_expr(c["QNW_F32"]):
        vals = []
        for w in words:
            vals += [w[d].bitcast(fx.Float32) for d in range(4)]
        return vals
    vals = []
    for w in words:
        vals += bf16x8(w)
    return vals


@traced
def b_ssq_exchange(c, rs, ct):
    """Each prep wave's per-K-block sums of squares (lanes 0..15: token lane's) -> LDS ssq[ct][kb][t]; barrier."""
    lane = c["lane"]
    for i in range_constexpr(len(rs)):
        live, kb = prep_kb(c, i)
        if (lane < 16) & live:
            lds_put_f(rs[i], c["ssq"] + ct * K2 * 16 + kb * 16 + lane)
    gpu.barrier()


def chunk_ssq(e):
    """Stock's (Triton _fused_rms_fp8_group_quant_kernel, gfx950 asm) sum of squares of one thread's 8
    elements: (fma(e0,e0,e2^2) + fma(e4,e4,e6^2)) + (fma(e1,e1,e3^2) + fma(e5,e5,e7^2))."""
    ev = fma(e[0], e[0], e[2] * e[2]) + fma(e[4], e[4], e[6] * e[6])
    od = fma(e[1], e[1], e[3] * e[3]) + fma(e[5], e[5], e[7] * e[7])
    return ev + od


def kb_ssq(vals):
    """A 128 K block's sum of squares in stock's tree. A lane j holds chunks (8 elements) 2j, 2j+1, 2j+8, 2j+9
    (vals[0:8], [8:16], [16:24], [24:32]); stock's 16-lane DPP row_shr 8/4/2/1 reduction over the block's 16
    chunks is the tree ((Q3+Q1)+(Q2+Q0)) + ((P3+P1)+(P2+P0)) with P_j = c[2j+8]+c[2j], Q_j = c[2j+9]+c[2j+1]."""
    c0, c1, c8, c9 = (chunk_ssq(vals[8 * k : 8 * k + 8]) for k in range(4))
    pj = c8 + c0
    qj = c9 + c1
    pj = butterfly(pj, (32, 16))
    qj = butterfly(qj, (32, 16))
    return qj + pj


def phase_b_prep(c, ct, qv, qw):
    """Normalize + quantize this prep wave's q_lora slice: [(operand, scale, y)] a K block. The bf16 inputs stay
    packed in their load registers and are unpacked where used (fewer live VGPRs)."""
    lane = c["lane"]
    tsel = lane % 16
    nkb = prep_waves(c)[2]

    def xvals(i):
        vals = []
        for w in qv[i]:
            vals += bf16x8(w)
        return vals

    rs = [kb_ssq(xvals(i)) for i in range(nkb)]
    # stock's 3 Triton warps of 4 K blocks: W = (R0+R1)+(R2+R3); total (W0+W2)+W1 (the fourth warp is padding, 0)
    b_ssq_exchange(c, rs, ct)
    R = [lds_f(c["ssq"] + ct * K2 * 16 + kb * 16 + tsel) for kb in range(K2)]
    W = [(R[4 * w] + R[4 * w + 1]) + (R[4 * w + 2] + R[4 * w + 3]) for w in range(3)]
    tot = (W[0] + W[2]) + W[1]
    rstd = hw_rsq(div_rn(tot, fx.Float32(float(QL))) + fx.Float32(c["cfg"].eps_q))
    outs = []
    for i in range(nkb):
        x = xvals(i)
        w = qnw_vals(c, qw[i])
        y = [(x[e] * rstd) * w[e] for e in range(32)]
        m = abs(y[0])
        for v in y[1:]:
            m = fx.max(m, abs(v))
        m = butterfly(m, (16, 32), fx.max)
        m = fx.max(m, fx.Float32(1e-10))
        scale = div_rn(m, fx.Float32(448.0))
        recip = div_rn(fx.Float32(1.0), scale)
        qv8 = [clamp448(v * recip) for v in y]
        outs.append((b_operand(qv8), scale, y))
    return outs


@traced
def b_put_operands(c, outs):
    """Waves 0..5: their K blocks' FP8 operands and scales -> LDS qb8 / qbs (16 token rows)."""
    lane = c["lane"]
    t = lane % 16
    j = lane // 16
    live, _ = prep_kb(c, 0)
    if live:
        for i in range_constexpr(len(outs)):
            _, kb = prep_kb(c, i)
            op, scale, _y = outs[i]
            base = c["qb8"] + t * QB_ROW_W + kb * 32 + 4 * j
            fx.ptr_store(
                fx.Vector.from_elements([op[q] for q in range(4)], fx.Int32), base
            )
            fx.ptr_store(
                fx.Vector.from_elements([op[4 + q] for q in range(4)], fx.Int32),
                base + 16,
            )
            if j == 0:
                lds_put_f(scale, c["qbs"] + t * K2 + kb)


@traced
def b_write_qlora(c, ct, outs):
    """CTA 0's prep waves: q_lora_norm (bf16), q_lora_fp8 and its scale ([12, S] fp32) of their K blocks."""
    S, lane, bid = c["S"], c["lane"], c["bid"]
    t = ct * 16 + lane % 16
    j = lane // 16
    live, _ = prep_kb(c, 0)
    ok = (bid == 0) & live & (t < S)
    if ok:
        r_n = rsrc(c["qln"], S * QL * 2)
        r_8 = rsrc(c["ql8"], S * QL)
        r_s = rsrc(c["qls"], K2 * S * 4)
        for i in range_constexpr(len(outs)):
            _, kb = prep_kb(c, i)
            op, scale, y = outs[i]
            e0 = t * QL + kb * 128 + 16 * j
            for h in range_constexpr(2):
                ws = [
                    pack_bf16(y[16 * h + 2 * q], y[16 * h + 2 * q + 1])
                    for q in range(8)
                ]
                gst(r_n, (e0 + 64 * h) // 2, fx.Vector.from_elements(ws[0:4], fx.Int32))
                gst(
                    r_n,
                    (e0 + 64 * h) // 2 + 4,
                    fx.Vector.from_elements(ws[4:8], fx.Int32),
                )
                gst(
                    r_8,
                    (e0 + 64 * h) // 4,
                    fx.Vector.from_elements(
                        [op[4 * h + q] for q in range(4)], fx.Int32
                    ),
                )
            if j == 0:
                gst(r_s, kb * S + t, scale.bitcast(fx.Int32))


# ---- bdense: the q_lora prep over all 8 waves, 8 lanes a (token, K block) pair, no padded token lanes.
# Lane m = lane % 8 of a pair holds chunks m and m + 8 (8 elements each) of the K block: chunk sums
# L_m = c[m] + c[m+8] are stock's P_j (m = 2j) / Q_j (m = 2j+1), and the butterfly xor 4, 2, 1 over the
# 8 lanes is stock's tree ((Q3+Q1)+(Q2+Q0)) + ((P3+P1)+(P2+P0)) up to the order of the operands of each
# addition (commutative, so the same bits).
def bd_units(c, ct):
    """bdense: this lane's prep rounds over column tile ct's (token, K block) pairs, token-major:
    [(live, token in the tile, K block)]."""
    tid = c["tid"]
    n = min(16, c["S"] - 16 * ct) * K2
    per = THREADS // 8  # 64 pairs a round
    out = []
    for i in range(cdiv(n, per)):
        p = tid // 8 + per * i
        pc = fx.min(p, n - 1)
        out.append((p < n, pc // K2, pc % K2))
    return out


def bd_qlora_loads(c, ct, units):
    """bdense: chunks m and m + 8 of the pair's q_lora K block (2 x 16 B); dead pairs read nothing."""
    S, lane = c["S"], c["lane"]
    m = lane % 8
    out = []
    for live, tl, kb in units:
        r = rsrc(c["qkv"], live.select(fx.Int64(S * NQA * 2), fx.Int64(0)))
        w0 = ((16 * ct + tl) * NQA + kb * 128 + 8 * m) // 2
        out.append([gld(r, w0, 4, c["cm_in"]), gld(r, w0 + 32, 4, c["cm_in"])])
    return out


def bd_qnorm_w(c, units):
    """bdense: q_norm's weight at the pair's chunks m and m + 8 (raw words; unpacked at use)."""
    lane = c["lane"]
    m = lane % 8
    r = rsrc(c["qnw"])
    out = []
    for _live, _tl, kb in units:
        e0 = kb * 128 + 8 * m
        if const_expr(c["QNW_F32"]):
            out.append(
                [
                    gld(r, e0, 4),
                    gld(r, e0 + 4, 4),
                    gld(r, e0 + 64, 4),
                    gld(r, e0 + 68, 4),
                ]
            )
        else:
            out.append([gld(r, e0 // 2, 4), gld(r, e0 // 2 + 32, 4)])
    return out


@traced
def bd_ssq_exchange(c, ct, units, rs):
    """bdense: lane 0 of each live pair -> LDS ssq[ct][kb][t]; barrier."""
    lane = c["lane"]
    for i in range_constexpr(len(rs)):
        live, tl, kb = units[i]
        if live & (lane % 8 == 0):
            lds_put_f(rs[i], c["ssq"] + ct * K2 * 16 + kb * 16 + tl)
    gpu.barrier()


def phase_b_prep_dense(c, ct, units, qv, qw):
    """bdense: normalize + quantize the pairs (the same per-element arithmetic as phase_b_prep):
    [(live, t, kb, fp8 words of chunk m, of chunk m + 8, scale, y)]."""

    def xvals(i):
        return bf16x8(qv[i][0]) + bf16x8(qv[i][1])

    rs = []
    for i in range(len(units)):
        x = xvals(i)
        rs.append(butterfly(chunk_ssq(x[0:8]) + chunk_ssq(x[8:16]), (4, 2, 1)))
    bd_ssq_exchange(c, ct, units, rs)
    outs = []
    for i, (live, tl, kb) in enumerate(units):
        R = [lds_f(c["ssq"] + ct * K2 * 16 + k * 16 + tl) for k in range(K2)]
        W = [
            (R[4 * w] + R[4 * w + 1]) + (R[4 * w + 2] + R[4 * w + 3]) for w in range(3)
        ]
        tot = (W[0] + W[2]) + W[1]
        rstd = hw_rsq(div_rn(tot, fx.Float32(float(QL))) + fx.Float32(c["cfg"].eps_q))
        x = xvals(i)
        w = qnw_vals(c, qw[i])
        y = [(x[e] * rstd) * w[e] for e in range(16)]
        mx = abs(y[0])
        for v in y[1:]:
            mx = fx.max(mx, abs(v))
        mx = butterfly(mx, (1, 2, 4), fx.max)
        mx = fx.max(mx, fx.Float32(1e-10))
        scale = div_rn(mx, fx.Float32(448.0))
        recip = div_rn(fx.Float32(1.0), scale)
        q8 = [fit448(c, v * recip) for v in y]
        wlo = [fp8_pack4(*q8[0:4]), fp8_pack4(*q8[4:8])]
        whi = [fp8_pack4(*q8[8:12]), fp8_pack4(*q8[12:16])]
        outs.append((live, tl, kb, wlo, whi, scale, y))
    return outs


@traced
def bd_put_operands(c, outs):
    """bdense: the pairs' FP8 bytes -> LDS qb8 (row = token in the tile, K order), scales -> qbs."""
    m = c["lane"] % 8
    for i in range_constexpr(len(outs)):
        live, tl, kb, wlo, whi, scale, _y = outs[i]
        if live:
            base = c["qb8"] + tl * QB_ROW_W + kb * 32 + 2 * m
            fx.ptr_store(fx.Vector.from_elements(wlo, fx.Int32), base)
            fx.ptr_store(fx.Vector.from_elements(whi, fx.Int32), base + 16)
            if m == 0:
                lds_put_f(scale, c["qbs"] + tl * K2 + kb)


@traced
def bd_write_qlora(c, ct, outs):
    """bdense, CTA 0: q_lora_norm (bf16), q_lora_fp8 and its scale ([12, S] fp32) of the live pairs."""
    S, bid = c["S"], c["bid"]
    m = c["lane"] % 8
    if bid == 0:
        r_n = rsrc(c["qln"], S * QL * 2)
        r_8 = rsrc(c["ql8"], S * QL)
        r_s = rsrc(c["qls"], K2 * S * 4)
        for i in range_constexpr(len(outs)):
            live, tl, kb, wlo, whi, scale, y = outs[i]
            if live:
                t = ct * 16 + tl
                e0 = t * QL + kb * 128 + 8 * m
                for h in range_constexpr(2):
                    ws = [
                        pack_bf16(y[8 * h + 2 * q], y[8 * h + 2 * q + 1])
                        for q in range(4)
                    ]
                    gst(r_n, (e0 + 64 * h) // 2, fx.Vector.from_elements(ws, fx.Int32))
                gst(r_8, e0 // 4, fx.Vector.from_elements(wlo, fx.Int32))
                gst(r_8, (e0 + 64) // 4, fx.Vector.from_elements(whi, fx.Int32))
                if m == 0:
                    gst(r_s, kb * S + t, scale.bitcast(fx.Int32))


def red2_words(tiles):
    return tiles * K2 * 256


def s2_words(tiles):
    return tiles * K2 * 16


def b_scale_loads(c):
    """early: this wave's GEMM2 units' weight scales, issued before the weight loads."""
    out = []
    for live, tile, kb in b_units(c):
        nt = 2 * c["bid"] + tile % 2
        wsbase = (tile < 2).select(c["ws2"], c["ws2i"]) if c["IDX"] else c["ws2"]
        out.append(gld(rsrc(wsbase), (nt // 8) * K2 + kb, 1))
    return out


def phase_b_mfma(c, wops, ct, wsl=None):
    """This wave's raw GEMM2 MFMAs (B from LDS qb8) and their scale products -> LDS red2 / s2.
    wsl: the weight scales, loaded early (else loaded here)."""
    S, lane, bid = c["S"], c["lane"], c["bid"]
    n_tok = min(16, S - 16 * ct)
    tt = fx.min(lane % 16, n_tok - 1)
    j = lane // 16
    for k, (live, tile, kb) in enumerate(b_units(c)):
        nt = 2 * bid + tile % 2
        wsbase = (tile < 2).select(c["ws2"], c["ws2i"]) if c["IDX"] else c["ws2"]
        wsc = (
            gld(rsrc(wsbase), (nt // 8) * K2 + kb, 1) if wsl is None else wsl[k]
        ).bitcast(fx.Float32)
        base = c["qb8"] + tt * QB_ROW_W + kb * 32 + 4 * j
        lo = fx.Vector(fx.ptr_load(base, result_type=fx.Vector.make_type(4, fx.Int32)))
        hi = fx.Vector(
            fx.ptr_load(base + 16, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        sc = lds_f(c["qbs"] + tt * K2 + kb)
        d = mfma_fp8(a_operand(*wops[k]), a_operand(lo, hi))
        put_red2(
            c,
            live,
            (tile * K2 + kb) * 256 + lane * 4,
            d,
            (tile * K2 + kb) * 16 + lane,
            sc * wsc,
        )


@traced
def put_red2(c, live, at, d, sat, s):
    lane = c["lane"]
    if live:
        fx.ptr_store(d.bitcast(fx.Int32), c["red2"] + at)
        if lane < 16:
            lds_put_f(s, c["s2"] + sat)


def phase_b_store(c, ct):
    """The CTA's rows x 16 tokens: fma(d, s, acc) over the 12 K blocks in order (stock's Triton GEMM,
    no split-K) -> q / idx.q (bf16 pairs). Thread (tile, pair p, token t): 128 threads a tile."""
    S, tid, bid = c["S"], c["tid"], c["bid"]
    tiles = b_tiles(c)
    tile = fx.min(tid // 128, tiles - 1)
    p = (tid % 128) // 16
    t = tid % 16
    vals = []
    for rr in range_constexpr(2):
        r = 2 * p + rr
        acc = fx.Float32(0.0)
        for kb in range_constexpr(K2):
            d = lds_f(
                c["red2"] + (tile * K2 + kb) * 256 + (16 * (r // 4) + t) * 4 + r % 4
            )
            sc = lds_f(c["s2"] + (tile * K2 + kb) * 16 + t)
            acc = fma(d, sc, acc)
        vals.append(acc)
    tok = ct * 16 + t
    word = pack_bf16(vals[0], vals[1])
    live = (tok < S) & (tid < 128 * tiles)
    if const_expr(c.get("QV_LDS", False)):
        # k1x: this CTA's 32 q rows of token tok, bf16-rounded, for the per-head exchange
        qv_put(
            c,
            (tile < 2) & (tid < 256),
            c["qvl"] + tok * 32 + 16 * (tile % 2) + 2 * p,
            word,
        )
    off = (tok * NQ + ROWS2 * bid + 16 * (tile % 2) + 2 * p) // 2
    gst(rsrc(c["q"], S * NQ * 2), off, word, c["cm_out"], mask=live & (tile < 2))
    if const_expr(c["IDX"]):
        gst(
            rsrc(c["idxq"], S * NQ * 2), off, word, c["cm_out"], mask=live & (tile >= 2)
        )


def run_b_t(c, w2, qv0, qw):
    """run_b for k1t: column tiles after the first poll their q_lora."""
    for ct in range_constexpr(c["CT"]):
        qv = qv0 if ct == 0 else b_qlora_poll(c, ct)
        outs = phase_b_prep(c, ct, qv, qw)
        b_write_qlora(c, ct, outs)
        b_put_operands(c, outs)
        gpu.barrier()
        if const_expr(ct == 0):
            stamp(c, 4)
        phase_b_mfma(c, w2, ct)
        gpu.barrier()
        phase_b_store(c, ct)
        if const_expr(ct + 1 < c["CT"]):
            gpu.barrier()


@traced
def qv_put(c, pred, dst, word):
    if pred:
        fx.ptr_store(bf_lo(word).bitcast(fx.Int32), dst)
        fx.ptr_store(bf_hi(word).bitcast(fx.Int32), dst + 1)


def b_dense_ct(c, ct):
    """bdense on column tile ct (all tiles: the static VALU count is lower at 7, 14 and 16 tokens alike)."""
    return bool(c["cfg"].bdense)


def run_b(c, w2, qv0, qw, wsl=None):
    """Phase B after its loads were issued (qv0: column tile 0's q_lora; a dense tile 0: qv0 / qw are its)."""
    for ct in range_constexpr(c["CT"]):
        if const_expr(b_dense_ct(c, ct)):
            units = bd_units(c, ct)
            if const_expr(ct == 0):
                qv, qwc = qv0, qw
            else:
                qv, qwc = bd_qlora_loads(c, ct, units), bd_qnorm_w(c, units)
            outs = phase_b_prep_dense(c, ct, units, qv, qwc)
            bd_write_qlora(c, ct, outs)
            bd_put_operands(c, outs)
        else:
            qv = qv0 if ct == 0 else b_qlora_loads(c, ct)
            outs = phase_b_prep(c, ct, qv, qw)
            b_write_qlora(c, ct, outs)
            b_put_operands(c, outs)
        gpu.barrier()
        if const_expr(ct == 0):
            stamp(c, 4)
        phase_b_mfma(c, w2, ct, wsl)
        gpu.barrier()
        phase_b_store(c, ct)
        if const_expr(ct + 1 < c["CT"]):
            gpu.barrier()


# ---------------------------------------------------------------- phase C: per-head norm + RoPE + pack
def rope_cs(c, pos):
    """cos / sin of this pe lane's 4 pairs at position pos (bf16 tables [max_pos, 32]) -> 4 + 4 f32."""
    lane = c["lane"]
    pl = fx.max(lane - 56, 0)
    p = fx.max(fx.min(pos, c["cfg"].max_pos - 1), 0)
    off = (
        p * 16 + 2 * pl
    )  # words: a position's 32 bf16 = 16 words, a lane's 4 bf16 = 2 words
    cw = gld(rsrc(c["cos"]), off, 2)
    sw = gld(rsrc(c["sin"]), off, 2)
    cs = [bf_lo(cw[0]), bf_hi(cw[0]), bf_lo(cw[1]), bf_hi(cw[1])]
    ss = [bf_lo(sw[0]), bf_hi(sw[0]), bf_lo(sw[1]), bf_hi(sw[1])]
    return cs, ss


def rope_live(c):
    """early: wave 6 of CTA t < S gathers token t's RoPE rows in launch A (wave-uniform)."""
    return (c["bid"] < c["S"]) & (c["wave"] == WAVES - 2)


def rope_pos_issue(c):
    """early: token bid's position (low word), issued right after x."""
    tt = fx.min(c["bid"], c["S"] - 1)
    return gld(
        rsrc(c["pos"], rope_live(c).select(fx.Int64(c["S"] * 8), fx.Int64(0))),
        2 * tt,
        1,
    )


def rope_rows_issue(c, pos):
    """early: lanes 0..15 a word of the cos row, 16..31 of the sin row of position pos (clamped as rope_cs)."""
    lane = c["lane"]
    p = fx.max(fx.min(pos, c["cfg"].max_pos - 1), 0)
    nb = rope_live(c).select(fx.Int64(c["cfg"].max_pos * ROPE), fx.Int64(0))
    cw = gld(rsrc(c["cos"], nb), p * 16 + lane % 16, 1)
    sw = gld(rsrc(c["sin"], nb), p * 16 + lane % 16, 1)
    return (lane < 16).select(cw, sw)


@traced
def rope_table_store(c, v):
    if rope_live(c) & (c["lane"] < 32):
        gst(rsrc(c["scratch"]), ROPE_AT + c["bid"] * 32 + c["lane"], v)


def rope_cs_tab(c, tt):
    """early: this pe lane's 4 cos / 4 sin of token tt from the rows launch A gathered."""
    pl = fx.max(c["lane"] - 56, 0)
    r = rsrc(c["scratch"])
    cw = gld(r, ROPE_AT + tt * 32 + 2 * pl, 2)
    sw = gld(r, ROPE_AT + tt * 32 + 16 + 2 * pl, 2)
    cs = [bf_lo(cw[0]), bf_hi(cw[0]), bf_lo(cw[1]), bf_hi(cw[1])]
    ss = [bf_lo(sw[0]), bf_hi(sw[0]), bf_lo(sw[1]), bf_hi(sw[1])]
    return cs, ss


def rope_unpack(cw, sw):
    cs = [bf_lo(cw[0]), bf_hi(cw[0]), bf_lo(cw[1]), bf_hi(cw[1])]
    ss = [bf_lo(sw[0]), bf_hi(sw[0]), bf_lo(sw[1]), bf_hi(sw[1])]
    return cs, ss


def rope_words_issue(c, pos):
    """This pe lane's cos / sin words (2 + 2) at position pos, clamped as rope_cs; unpacked at use."""
    pl = fx.max(c["lane"] - 56, 0)
    p = fx.max(fx.min(pos, c["cfg"].max_pos - 1), 0)
    off = p * 16 + 2 * pl
    return gld(rsrc(c["cos"]), off, 2), gld(rsrc(c["sin"]), off, 2)


def q_head_wave(c, t, h, live, rope=None):
    """aiter's Q wave for (token t, head h): q_out[t, h] (448 fp8 + 7 scale pairs), q_rope[t, h].
    rope: this lane's (cos, sin) words, loaded earlier (lastc_pf)."""
    lane = c["lane"]
    tt = fx.min(t, c["S"] - 1)
    v = bf16x8(gld(rsrc(c["q"]), (tt * NQ + h * HD + 8 * lane) // 2, 4, c["cm_in"]))
    if const_expr(rope is not None):
        cs, sn = rope_unpack(*rope)
    elif const_expr(c["cfg"].early):
        cs, sn = rope_cs_tab(c, tt)
    else:
        cs, sn = rope_cs(c, gld(rsrc(c["pos"]), 2 * tt, 1))
    ax = v[0] * v[0]
    ay = v[1] * v[1]
    for i in (2, 4, 6):
        ax = fma(v[i], v[i], ax)
        ay = fma(v[i + 1], v[i + 1], ay)
    tot = butterfly(
        ax + ay, (1, 2, 4, 8, 16, 32)
    )  # aiter wave_reduce: DPP xor 1, 2, 4, 8, then rows (R0+R1)+(R2+R3)
    rstd = hw_rsq(tot * fx.Float32(1.0 / HD) + fx.Float32(c["cfg"].eps_qk))
    amax = abs(v[0])
    for e in range(1, 8):
        amax = fx.max(amax, abs(v[e]))
    tmax = fx.max(amax * rstd, fx.Float32(1e-8))
    tmax = butterfly(tmax, (1, 2, 4), fx.max)
    code, inv = e8m0_roundup(tmax)
    nope = lane < 56
    factor = rstd * nope.select(inv, fx.Float32(1.0))
    wv = [x * factor for x in v]
    row = tt * HEADS + h
    # nope lanes: 8 fp8 bytes; group leaders: the scale byte twice
    w0 = fp8_pack4(wv[0], wv[1], wv[2], wv[3])
    w1 = fp8_pack4(wv[4], wv[5], wv[6], wv[7])
    r_qo = rsrc(c["q_out"], c["S"] * HEADS * HD)
    gst(
        r_qo,
        (row * 512 + 8 * lane) // 4,
        fx.Vector.from_elements([w0, w1], fx.Int32),
        mask=live & nope,
    )
    pair = (code & 0xFF) | ((code & 0xFF) << 8)
    gst(
        r_qo,
        (row * 512 + NOPE) // 2 + lane // 8,
        fx.Int16(pair),
        mask=live & nope & (lane % 8 == 0),
    )
    # pe lanes: GPT-J rotation of x * rstd
    rot = []
    for k in range(4):
        x, y = wv[2 * k], wv[2 * k + 1]
        rot += [fma(x, cs[k], -(y * sn[k])), fma(y, cs[k], x * sn[k])]
    ws = [pack_bf16(rot[2 * q], rot[2 * q + 1]) for q in range(4)]
    pl = fx.max(lane - 56, 0)
    gst(
        rsrc(c["q_rope"], c["S"] * HEADS * ROPE * 2),
        (row * ROPE + 8 * pl) // 2,
        fx.Vector.from_elements(ws, fx.Int32),
        mask=live & (lane >= 56),
    )


def kv_wave(c, t, live, kvw4=None):
    """aiter's K wave for token t: kv_norm + RoPE + group quant -> the SWA ring row swa_loc[t].
    kvw4: this lane's 8 kv values (4 bf16 pair words), already polled (k1t)."""
    lane = c["lane"]
    tt = fx.min(t, c["S"] - 1)
    if const_expr(kvw4 is None):
        kvw4 = gld(rsrc(c["qkv"]), (tt * NQA + QL + 8 * lane) // 2, 4, c["cm_in"])
    v = bf16x8(kvw4)
    if const_expr(c["KVW_F32"]):
        ww = gld(rsrc(c["kvw"]), 8 * lane, 4)
        ww2 = gld(rsrc(c["kvw"]), 8 * lane + 4, 4)
        w = [ww[d].bitcast(fx.Float32) for d in range(4)] + [
            ww2[d].bitcast(fx.Float32) for d in range(4)
        ]
    else:
        w = bf16x8(gld(rsrc(c["kvw"]), 4 * lane, 4))
    pos_hi = gld(rsrc(c["pos"]), 2 * tt + 1, 1)
    loc = gld(rsrc(c["loc"]), tt, 1)
    if const_expr(c["cfg"].early):
        cs, sn = rope_cs_tab(c, tt)
    else:
        cs, sn = rope_cs(c, gld(rsrc(c["pos"]), 2 * tt, 1))
    s = v[0] * v[0]
    for i in range(1, 8):
        s = fma(v[i], v[i], s)
    tot = butterfly(s, (1, 2, 4, 8, 16, 32))  # aiter wave_reduce order
    rms = hw_rsq(tot * fx.Float32(1.0 / HD) + fx.Float32(c["cfg"].eps_qk))
    kn = [(v[e] * rms) * w[e] for e in range(8)]
    nope = lane < 56
    tmax = fx.Float32(1e-8)
    for e in range(8):
        tmax = fx.max(tmax, abs(kn[e]))
    tmax = nope.select(tmax, fx.Float32(1e-8))
    tmax = butterfly(tmax, (1, 2, 4), fx.max)
    code, inv = e8m0_roundup(tmax)
    ok = live & (pos_hi >= 0) & (loc >= 0) & (loc < c["swa_rows"])
    locc = fx.max(loc, 0)
    base_n = c["kv_pool"] + fx.Int64(locc) * 512
    base_r = c["kv_rope"] + fx.Int64(locc) * 128
    qn = [x * inv for x in kn]
    w0 = fp8_pack4(qn[0], qn[1], qn[2], qn[3])
    w1 = fp8_pack4(qn[4], qn[5], qn[6], qn[7])
    r_n = rsrc(base_n, 512)
    gst(r_n, 2 * lane, fx.Vector.from_elements([w0, w1], fx.Int32), mask=ok & nope)
    pair = (code & 0xFF) | ((code & 0xFF) << 8)
    gst(r_n, NOPE // 2 + lane // 8, fx.Int16(pair), mask=ok & nope & (lane % 8 == 0))
    rot = []
    for k in range(4):
        x, y = kn[2 * k], kn[2 * k + 1]
        rot += [fma(x, cs[k], -(y * sn[k])), fma(y, cs[k], x * sn[k])]
    ws = [pack_bf16(rot[2 * q], rot[2 * q + 1]) for q in range(4)]
    pl = fx.max(lane - 56, 0)
    gst(
        rsrc(base_r, 128),
        4 * pl,
        fx.Vector.from_elements(ws, fx.Int32),
        mask=ok & (lane >= 56),
    )


# ---------------------------------------------------------------- launches
CTR_GLOBAL = 0  # scratch word: the grid counter after phase A (+256 a launch)
CTR_HEAD = 64  # scratch words 64 + 16 h: head h's counter after phase B (+16 a launch)
PROF_AT = (
    64 + 16 * HEADS + 64 + 4 * HEADS * 32 * 16
)  # prof: stamps [launch % NREC][CTA][NSTAMP] (int64, 100 MHz)
NREC = 16
NSTAMP = 8
T_AT = (
    PROF_AT + NREC * BLOCKS * NSTAMP * 2
)  # k1t: the launch epoch, the CTAs' marks, then qkv_a as tagged pairs
EP_AT = T_AT
MARKS_AT = T_AT + 64
QT_AT = MARKS_AT + BLOCKS  # [token][1024] (bf16 pair word, tag)
ROPE_AT = (
    QT_AT + 32 * (NQA // 2) * 2
)  # early: [token][32 words]: the cos row (16 words = 32 bf16), the sin row
SCRATCH_WORDS = ROPE_AT + 32 * 32


def _memrealtime():
    from flydsl._mlir.dialects import llvm as _llvm

    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
    )


def stamp(c, k):
    """prof: thread 0's clock at mark k (kept in registers, written at the end)."""
    if const_expr(c["cfg"].prof):
        c.setdefault("stamps", {})[k] = _memrealtime()


@traced
def stamps_out(c):
    if c["tid"] == 0:
        ep = fx.ptr_load(c["misc"] + 1)
        base = PROF_AT + ((ep & (NREC - 1)) * BLOCKS + c["bid"]) * NSTAMP * 2
        r = rsrc(c["scratch"])
        for k, t in sorted(c["stamps"].items()):
            lo = fx.Int32(t & fx.Int64(0xFFFFFFFF))
            hi = fx.Int32(t >> 32)
            gst(r, base + 2 * k, fx.Vector.from_elements([lo, hi], fx.Int32))


@traced
def stamps_out_k3(c):
    """prof, k3: thread 0's stamps into record 0 (each launch writes its own stamp slots; the last step stays)."""
    if c["tid"] == 0:
        base = PROF_AT + c["bid"] * NSTAMP * 2
        r = rsrc(c["scratch"])
        for k, t in sorted(c["stamps"].items()):
            lo = fx.Int32(t & fx.Int64(0xFFFFFFFF))
            hi = fx.Int32(t >> 32)
            gst(r, base + 2 * k, fx.Vector.from_elements([lo, hi], fx.Int32))


def _ctx(cfg, args, lds_base, lay):
    tid = fx.Int32(fx.thread_idx.x)
    bid = fx.Int32(fx.block_idx.x)
    c = {
        "cfg": cfg,
        "S": cfg.rows,
        "CT": ctiles(cfg.rows),
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "cm_in": 0,
        "cm_out": 0,
        "cm_x": 0,
        "IDX": cfg.idx,
        "QNW_F32": args.pop("_qnw_f32"),
        "KVW_F32": args.pop("_kvw_f32"),
    }
    c.update(args)
    for k, off in lay.items():
        c[k] = lds_base + off
    return c


def lds_layout(S, idx, red_tiles=1):
    """Word offsets: xq (FP8 x, up to 16 rows) shares its space with phase B's qb8 / qbs / red2 / s2;
    then xs, red, ssq, misc."""
    nt = min(S, 16)
    xq = nt * X_ROW_W
    tiles = 4 if idx else 2
    lay, off = {}, 0
    for name, n in (
        ("qb8", 16 * QB_ROW_W),
        ("qbs", 16 * K2),
        ("red2", red2_words(tiles)),
        ("s2", s2_words(tiles)),
    ):
        lay[name] = off
        off += cdiv(n, 64) * 64
    lay["xq"] = 0
    off = cdiv(max(xq, off), 64) * 64
    for name, n in (
        ("xs", 16 * K1),
        ("red", red_tiles * WAVES * 64 * 4),
        ("ssq", ctiles(S) * K2 * 16),
        ("misc", 64 + 2 * S_MAX),
        ("qvl", S_MAX * 32),
    ):
        lay[name] = off
        off += cdiv(n, 64) * 64
    return lay, off


@traced
def run_c(c, gw):
    """Phase C on global wave gw: gw < S*16 -> q (t, h); next S -> kv token."""
    S = c["S"]
    nq = S * HEADS
    if gw < nq:
        q_head_wave(c, gw // HEADS, gw % HEADS, gw < nq)
    if (gw >= nq) & (gw < nq + S):
        kv_wave(c, gw - nq, gw < nq + S)


def _ctr_ptr(addr):
    return fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), addr)


@traced
def grid_arrive_wait(c):
    """Thread 448 (wave 7, which owns no loads in flight): its qkv_a stores drained, arrive at the grid
    counter and wait until all 256 CTAs have; then the CTA's barrier releases everyone."""
    if c["tid"] == (WAVES - 1) * 64:
        rocdl.s_waitcnt(vmcnt=0)
        ctr = c["scratch"] + fx.Int64(4 * CTR_GLOBAL)
        old = fx.llvm.atomic_add(_ctr_ptr(ctr), fx.Int32(1), syncscope="agent")
        target = (old & -BLOCKS) + BLOCKS
        fx.ptr_store(old >> 8, c["misc"] + 1)
        r = rsrc(ctr)
        v = gld(r, 0, 1, CM_DEV)
        while (v - target) < 0:
            rocdl.s_sleep(1)
            v = gld(r, 0, 1, CM_DEV)
    gpu.barrier()


@traced
def head_arrive(c):
    """After q's stores (threads < 256) drained: arrive at the head counter; its target -> LDS misc[0]."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if c["tid"] == 0:
        h = c["bid"] // CTAS_PER_HEAD
        ctr = c["scratch"] + fx.Int64(4 * CTR_HEAD) + fx.Int64(h) * 64
        old = fx.llvm.atomic_add(_ctr_ptr(ctr), fx.Int32(1), syncscope="agent")
        fx.ptr_store((old & -CTAS_PER_HEAD) + CTAS_PER_HEAD, c["misc"])
    gpu.barrier()


def lastc_tokens(c):
    """lastc: the tokens this wave runs in the last CTA's step 4: wave + 8 k."""
    return [c["wave"] + WAVES * k for k in range(cdiv(c["S"], WAVES))]


def lastc_pos_issue(c):
    """lastc_pf: the positions (low words) of this wave's step-4 tokens, issued at the start of launch B."""
    S = c["S"]
    return [gld(rsrc(c["pos"]), 2 * fx.min(t, S - 1), 1) for t in lastc_tokens(c)]


@traced
def head_last(c, poss=None):
    """lastc: after this CTA's q stores drained (device scope), count it in at its head's counter (+16 a launch);
    LDS misc[0] = 1 in the head's last (16th) CTA of this launch. poss (lastc_pf): the cos / sin words of the wave's
    step-4 tokens are issued here, in flight together with the atomic; returned."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    ropes = [rope_words_issue(c, p) for p in poss] if poss is not None else None
    if c["tid"] == 0:
        h = c["bid"] // CTAS_PER_HEAD
        ctr = c["scratch"] + fx.Int64(4 * CTR_HEAD) + fx.Int64(h) * 64
        old = fx.llvm.atomic_add(_ctr_ptr(ctr), fx.Int32(1), syncscope="agent")
        fx.ptr_store(
            ((old & (CTAS_PER_HEAD - 1)) == CTAS_PER_HEAD - 1).select(
                fx.Int32(1), fx.Int32(0)
            ),
            c["misc"],
        )
    gpu.barrier()
    return ropes


@traced
def head_last_run(c, ropes=None):
    """lastc: the head's last CTA runs launch C's q waves for its head (every token; q re-read at device scope:
    the other 15 CTAs' stores drained before their arrival); wave 7 of CTA 255 - t writes token t's ring row."""
    S = c["S"]
    h = c["bid"] // CTAS_PER_HEAD
    if fx.ptr_load(c["misc"]) == 1:
        for k in range_constexpr(cdiv(S, WAVES)):
            t = c["wave"] + WAVES * k
            if t < S:
                q_head_wave(c, t, h, t < S, None if ropes is None else ropes[k])
    kv_tail(c)


@traced
def head_wait_and_run(c):
    """Wave 6 of CTA 16 h + i: wait for head h's 16 CTAs, then (token i, head h) and (token i + 16, head h)."""
    S, bid = c["S"], c["bid"]
    if c["wave"] == WAVES - 2:
        h = bid // CTAS_PER_HEAD
        i = bid % CTAS_PER_HEAD
        if i < S:
            target = fx.ptr_load(c["misc"])
            r = rsrc(c["scratch"] + fx.Int64(4 * CTR_HEAD) + fx.Int64(h) * 64)
            v = gld(r, 0, 1, CM_DEV)
            while (v - target) < 0:
                rocdl.s_sleep(1)
                v = gld(r, 0, 1, CM_DEV)
            q_head_wave(c, i, h, i < S)
            if const_expr(S > CTAS_PER_HEAD):
                if i + CTAS_PER_HEAD < S:
                    q_head_wave(c, i + CTAS_PER_HEAD, h, i + CTAS_PER_HEAD < S)


# ---------------------------------------------------------------- k1x: per-head exchange of partial sums
XQ_AT = (
    64 + 16 * HEADS + 64
)  # scratch words: [h][t][chunk] x (quad sum, tag, max |q|, tag)
S_MAX = 32


def xq_pair(h, t, cc):
    return (h * S_MAX + t) * CTAS_PER_HEAD + cc


@traced
def head_exchange(c):
    """k1x phase C: thread (token t, aiter lane k of this CTA's 32 rows) = 8 dims. The CTA's quad sum of
    squares (aiter's per-lane fma chains, xor 1 / 2) and max |q| go out as tagged pairs; the token's thread
    k = 0 polls the head's 16 quad sums (+ the partner chunk's max) and combines them in aiter's tree; then
    each thread quantizes its 8 dims (chunks 0..13) or rotates them (chunks 14, 15: q_rope)."""
    S, tid, bid, lane = c["S"], c["tid"], c["bid"], c["lane"]
    h = bid // CTAS_PER_HEAD
    cc = bid % CTAS_PER_HEAD
    t = tid // 4
    k = tid % 4
    live = tid < 4 * S
    tc = fx.min(t, S - 1)
    tag = c["tag"] if const_expr("tag" in c) else fx.ptr_load(c["misc"] + 1) + 1
    v = [lds_f(c["qvl"] + tc * 32 + 8 * k + e) for e in range(8)]
    ax = v[0] * v[0]
    ay = v[1] * v[1]
    for i in range_constexpr(2, 8, 2):
        ax = fma(v[i], v[i], ax)
        ay = fma(v[i + 1], v[i + 1], ay)
    quad = butterfly(ax + ay, (1, 2))
    amax = abs(v[0])
    for e in range_constexpr(1, 8):
        amax = fx.max(amax, abs(v[e]))
    amax = butterfly(amax, (1, 2), fx.max)
    r = rsrc(c["scratch"] + fx.Int64(4 * XQ_AT))
    if live & (k == 0):
        bo.buffer_store(
            fx.Vector.from_elements(
                [quad.bitcast(fx.Int32), tag, amax.bitcast(fx.Int32), tag], fx.Int32
            ),
            r,
            4 * xq_pair(h, tc, cc),
            cache_modifier=CM_DEV,
        )
    tot = fx.Float32(0.0)
    pmax = fx.Float32(0.0)
    if live & (k == 0):
        base = 4 * xq_pair(h, tc, 0)
        part = 4 * xq_pair(h, tc, cc ^ 1)

        def load_all():
            words = []
            for i in range_constexpr(CTAS_PER_HEAD):
                w = gld(r, base + 4 * i, 2, CM_DEV)
                words += [w[0], w[1]]
            pw = gld(r, part, 4, CM_DEV)
            words += [pw[2], pw[3]]
            return fx.Vector.from_elements(words, fx.Int32)

        def pending(vv):
            bad = vv[1] != tag
            for i in range_constexpr(1, CTAS_PER_HEAD + 1):
                bad = bad | (vv[2 * i + 1] != tag)
            return bad

        vv = _spin(load_all, pending)
        q = [vv[2 * i].bitcast(fx.Float32) for i in range(CTAS_PER_HEAD)]
        l1 = [q[2 * i] + q[2 * i + 1] for i in range(8)]
        l2 = [l1[2 * i] + l1[2 * i + 1] for i in range(4)]
        tot = (l2[0] + l2[1]) + (l2[2] + l2[3])
        pmax = vv[2 * CTAS_PER_HEAD].bitcast(fx.Float32)
    # the token's 4 lanes are 4t .. 4t+3 of one wave: take lane 4t's values (no CTA barrier, so wave 7's
    # ring write does not hold this up)
    src = lane - k
    tot_b = lane_gather(tot.bitcast(fx.Int32), src).bitcast(fx.Float32)
    pmax_b = lane_gather(pmax.bitcast(fx.Int32), src).bitcast(fx.Float32)
    head_finish(c, v, amax, live, h, cc, tc, k, tot_b, pmax_b)


def head_finish(c, v, amax, live, h, cc, t, k, tot, pmax):
    rstd = hw_rsq(tot * fx.Float32(1.0 / HD) + fx.Float32(c["cfg"].eps_qk))
    tmax = fx.max(fx.max(amax, pmax) * rstd, fx.Float32(1e-8))
    code, inv = e8m0_roundup(tmax)
    nope = cc < NOPE // 32
    factor = rstd * nope.select(inv, fx.Float32(1.0))
    wv = [x * factor for x in v]
    row = t * HEADS + h
    w0 = fp8_pack4(wv[0], wv[1], wv[2], wv[3])
    w1 = fp8_pack4(wv[4], wv[5], wv[6], wv[7])
    r_qo = rsrc(c["q_out"], c["S"] * HEADS * HD)
    gst(
        r_qo,
        (row * HD + 32 * cc + 8 * k) // 4,
        fx.Vector.from_elements([w0, w1], fx.Int32),
        mask=live & nope,
    )
    pair = (code & 0xFF) | ((code & 0xFF) << 8)
    gst(
        r_qo,
        (row * HD + NOPE) // 2 + cc // 2,
        fx.Int16(pair),
        mask=live & nope & (k == 0) & (cc % 2 == 0),
    )
    # chunks 14, 15: GPT-J rotation of x * rstd (aiter's PE lanes 56..63 = 4 (cc - 14) + k)
    pos = gld(rsrc(c["pos"]), 2 * t, 1)
    pl = fx.max(fx.min(4 * (cc - 14) + k, 7), 0)
    pp = fx.max(fx.min(pos, c["cfg"].max_pos - 1), 0)
    off = pp * 16 + 2 * pl
    cw = gld(rsrc(c["cos"]), off, 2)
    sw = gld(rsrc(c["sin"]), off, 2)
    cs = [bf_lo(cw[0]), bf_hi(cw[0]), bf_lo(cw[1]), bf_hi(cw[1])]
    sn = [bf_lo(sw[0]), bf_hi(sw[0]), bf_lo(sw[1]), bf_hi(sw[1])]
    rot = []
    for i in range(4):
        x, y = wv[2 * i], wv[2 * i + 1]
        rot += [fma(x, cs[i], -(y * sn[i])), fma(y, cs[i], x * sn[i])]
    ws = [pack_bf16(rot[2 * q], rot[2 * q + 1]) for q in range(4)]
    gst(
        rsrc(c["q_rope"], c["S"] * HEADS * ROPE * 2),
        (row * ROPE + 8 * pl) // 2,
        fx.Vector.from_elements(ws, fx.Int32),
        mask=live & (cc >= NOPE // 32),
    )


@traced
def kv_tail(c):
    """Wave 7 of CTA 255 - t: token t's kv into the SWA ring (after the grid counter: qkv_a is complete)."""
    t = (BLOCKS - 1) - c["bid"]
    if (c["wave"] == WAVES - 1) & (t < c["S"]):
        kv_wave(c, t, t < c["S"])


# ---------------------------------------------------------------- k1t: tagged hand-offs, no counters
def t_epoch_load(c):
    """Every thread: the launch epoch (device scope), issued before anything else; the tag is ep + 1."""
    ep = gld(rsrc(c["scratch"] + fx.Int64(4 * EP_AT)), 0, 1, CM_DEV)
    c["ep"] = ep
    c["tag"] = ep + 1


@traced
def t_mark(c):
    """Thread 0: this CTA read the epoch (CTA 0 advances it once every CTA has); LDS misc[1] = ep (prof)."""
    if c["tid"] == 0:
        gst(rsrc(c["scratch"] + fx.Int64(4 * MARKS_AT)), c["bid"], c["ep"] + 1, CM_DEV)
        fx.ptr_store(c["ep"], c["misc"] + 1)


def t_marks_issue(c):
    """CTA 0, wave 7: the 256 marks' loads, issued early (after its GEMM1 store); checked at the end."""
    use = (c["bid"] == 0) & (c["wave"] == WAVES - 1)
    r = rsrc(
        c["scratch"] + fx.Int64(4 * MARKS_AT),
        use.select(fx.Int64(4 * BLOCKS), fx.Int64(0)),
    )
    return gld(r, 4 * c["lane"], 4, CM_DEV)


@traced
def t_epoch_finish(c, v0):
    """CTA 0, wave 7, at the end: once every CTA marked ep + 1 (normally already in v0), store ep + 1 as the epoch."""
    if (c["bid"] == 0) & (c["wave"] == WAVES - 1):
        lane = c["lane"]
        r = rsrc(c["scratch"] + fx.Int64(4 * MARKS_AT))
        want = c["ep"] + 1

        def load_all():
            return gld(r, 4 * lane, 4, CM_DEV)

        def pending(v):
            bad = (v[0] != want) | (v[1] != want) | (v[2] != want) | (v[3] != want)
            return ballot(bad) != 0

        _spin(load_all, pending, first=v0) if const_expr(_SPIN_FIRST) else _spin(
            load_all, pending
        )
        if lane == 0:
            gst(rsrc(c["scratch"] + fx.Int64(4 * EP_AT)), 0, want, CM_DEV)


def t_publish_qkv(c, ct, tok, p, word):
    """Wave 7: qkv_a rows 8 b + 2p, 2p + 1 of token tok as a tagged pair (device scope; nobody waits for it)."""
    S, bid = c["S"], c["bid"]
    r = rsrc(c["scratch"] + fx.Int64(4 * QT_AT), 32 * (NQA // 2) * 8)
    gst(
        r,
        (tok * (NQA // 2) + 4 * bid + p) * 2,
        fx.Vector.from_elements([word, c["tag"]], fx.Int32),
        CM_DEV,
        mask=tok < S,
    )


def t_poll_pairs(c, tok, pair0s, n4):
    """Poll tagged pairs: for each start pair in pair0s, n4 dwordx4 (2 pairs each) of token tok; -> the value words."""
    r = rsrc(c["scratch"] + fx.Int64(4 * QT_AT))
    tag = c["tag"]
    base = tok * (NQA // 2)

    def load_all():
        words = []
        for p0 in pair0s:
            for q in range(n4):
                w = gld(r, (base + p0 + 2 * q) * 2, 4, CM_DEV)
                words += [w[0], w[1], w[2], w[3]]
        return fx.Vector.from_elements(words, fx.Int32)

    nw = len(pair0s) * n4 * 4

    def pending(v):
        bad = v[1] != tag
        for e in range(3, nw, 2):
            bad = bad | (v[e] != tag)
        return ballot(bad) != 0

    v = _spin(load_all, pending)
    return [v[e] for e in range(0, nw, 2)]


def b_qlora_poll(c, ct):
    """k1t: this prep wave's q_lora (qkv_a[:, :1536]) from the tagged pairs: per K block 4 Vectors of 4 words
    (dims 16j .. 16j + 15 and 64 + 16j .., as b_qlora_loads)."""
    S, lane = c["S"], c["lane"]
    t = ct * 16 + lane % 16
    tt = fx.min(
        t, S - 1
    )  # lanes past the last token poll token S - 1 (theirs never comes)
    j = lane // 16
    out = []
    for i in range(prep_waves(c)[2]):
        live, kb = prep_kb(c, i)
        kbc = live.select(
            kb, fx.Int32(0)
        )  # waves outside the prep set poll block 0 (present), results unused
        p0 = kbc * 64 + 8 * j
        vals = t_poll_pairs(c, tt, [p0, p0 + 32], 4)
        out.append(
            [
                fx.Vector.from_elements(vals[4 * q : 4 * q + 4], fx.Int32)
                for q in range(4)
            ]
        )
    return out


@traced
def kv_tail_t(c):
    """k1t: wave 7 of CTA 255 - t: token t's kv (polled from the tagged pairs) into the SWA ring."""
    t = (BLOCKS - 1) - c["bid"]
    if (c["wave"] == WAVES - 1) & (t < c["S"]):
        vals = t_poll_pairs(c, fx.min(t, c["S"] - 1), [QL // 2 + 4 * c["lane"]], 2)
        kv_wave(c, t, t < c["S"], fx.Vector.from_elements(vals, fx.Int32))


def build_front(cfg: FrontConfig, qnw_f32: bool, kvw_f32: bool):
    """The launches of ``cfg.plan``: (list of callables(*addresses, stream), argument names)."""
    S = cfg.rows
    if cfg.lastc and cfg.early:
        raise NotImplementedError("lastc without early")
    if (
        cfg.bdense or cfg.early or cfg.pfb or cfg.tg2 or cfg.lastc
    ) and cfg.plan != "k3":
        raise NotImplementedError(
            "bdense / early / pfb / tg2 are wired into plan k3 only"
        )
    if cfg.tg2 and (not cfg.xq16 or cfg.early or cfg.pfb or cfg.rows > 32):
        raise NotImplementedError("tg2 needs xq16, without early / pfb, rows <= 32")
    if cfg.tg4 and (not cfg.tg2 or cfg.rows < 8):
        raise NotImplementedError("tg4 needs tg2 and rows >= 8")
    lay, words = lds_layout(S, cfg.idx, red_tiles=2 if (cfg.tg2 and cfg.tg4) else 1)
    keyed = (cfg, qnw_f32, kvw_f32, SOURCES)
    vtag = hashlib.sha256(repr(keyed).encode()).hexdigest()[:6]

    @fx.struct
    class Lds:
        w: fx.Array[fx.Int32, words, 16]

    names = (
        "x",
        "w1",
        "ws1",
        "qnw",
        "w2",
        "ws2",
        "kvw",
        "cos",
        "sin",
        "pos",
        "loc",
        "kv_pool",
        "kv_rope",
        "qkv",
        "q",
        "qln",
        "ql8",
        "qls",
        "q_out",
        "q_rope",
        "swa_rows",
        "scratch",
        "w2i",
        "ws2i",
        "idxq",
    )

    def mkargs(vals):
        d = dict(zip(names, vals))
        d["swa_rows"] = fx.Int32(d["swa_rows"])
        d["_qnw_f32"] = qnw_f32
        d["_kvw_f32"] = kvw_f32
        return d

    def body_a(c):
        stamp(c, 0)
        if const_expr(cfg.tg2):
            xl = a_x_issue_tg(c)
            w1 = a_weight_loads_tg(c)
            run_a_tg(c, w1, xl)
            if const_expr(cfg.prof):
                gpu.barrier()
                stamp(c, 2)
                stamps_out_k3(c)
            return
        xl = a_x_issue16(c, 0) if cfg.xq16 else a_x_issue(c, 0)
        rp = rope_pos_issue(c) if cfg.early else None
        wsl = a_scale_loads(c) if cfg.early else None
        w1 = a_weight_loads(c)
        pf = a_prefetch_b(c) if cfg.pfb else None
        rr = []
        run_a(
            c,
            w1,
            xl,
            wsl=wsl,
            after_quant=(lambda: rr.append(rope_rows_issue(c, rp)))
            if cfg.early
            else None,
        )
        if const_expr(cfg.early):
            rope_table_store(c, rr[0])
        if const_expr(cfg.pfb):
            a_prefetch_sink(c, a_prefetch_fold(pf))
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 2)
            stamps_out_k3(c)

    def body_b(c):
        poss = None
        if const_expr(cfg.lastc):
            c["cm_out"] = (
                CM_DEV  # q / idx.q device-coherent: the head's last CTA re-reads q
            )
            if const_expr(cfg.lastc_pf):
                poss = lastc_pos_issue(c)
        if const_expr(b_dense_ct(c, 0)):
            units = bd_units(c, 0)
            qv = bd_qlora_loads(c, 0, units)
            qw = bd_qnorm_w(c, units)
        else:
            qv = b_qlora_loads(c, 0)
            qw = b_qnorm_w(c)
        wsl = b_scale_loads(c) if cfg.early else None
        w2 = b_weight_loads(c)
        if const_expr(cfg.prof):
            c["stamps"] = {}
            stamp(c, 3)
        run_b(c, w2, qv, qw, wsl)
        if const_expr(cfg.lastc):
            ropes = head_last(c, poss)
            c["cm_in"] = CM_DEV
            head_last_run(c, ropes)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 5)
            stamps_out_k3(c)

    def body_c(c):
        run_c(c, c["bid"] * WAVES + c["wave"])

    def body_a2(c):
        # k2 launch 1: x quant + wqkv_a -> qkv_a (plain stores; the kernel boundary is the grid barrier)
        xl = a_x_issue_any(c, 0)
        w1 = a_weight_loads(c)
        run_a(c, w1, xl)

    def body_b2(c):
        # k2 launch 2: q_norm + quant + wq_b (+ 5b) + the per-head exchange (k1x) + the kv ring write; qkv_a
        # comes from launch 1, so plain (L2-cached) loads; the exchange tag is the launch epoch + 1 (k1t)
        c["QV_LDS"] = True
        c["TAGGED"] = True
        stamp(c, 0)
        t_epoch_load(c)
        qv = b_qlora_loads(c, 0)
        qw = b_qnorm_w(c)
        w2 = b_weight_loads(c)
        t_mark(c)
        marks = t_marks_issue(c)
        stamp(c, 3)
        run_b(c, w2, qv, qw)
        gpu.barrier()
        stamp(c, 5)
        kv_tail(c)
        head_exchange(c)
        t_epoch_finish(c, marks)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 6)
            stamps_out(c)

    def body_k1(c):
        c["cm_in"] = CM_DEV
        c["cm_out"] = CM_DEV
        stamp(c, 0)
        xl = a_x_issue_any(c, 0)
        if const_expr(cfg.xfirst):
            # x is 100 KB shared by every CTA: fetch and quantize it before the 27 MB of weight loads go out,
            # so its lines are not queued behind them
            a_x_quant_any(c, 0, xl)
            gpu.barrier()
        w1 = a_weight_loads(c)
        w2 = b_weight_loads(c)
        run_a(c, w1, xl, xdone=cfg.xfirst)
        stamp(c, 2)
        grid_arrive_wait(c)
        stamp(c, 3)
        qv = b_qlora_loads(c, 0)
        qw = b_qnorm_w(c)
        run_b(c, w2, qv, qw)
        head_arrive(c)
        stamp(c, 5)
        kv_tail(
            c
        )  # wave 7 (idle now): the ring rows; nothing in this launch reads them
        head_wait_and_run(c)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 6)
            stamps_out(c)

    def body_k1x(c):
        c["cm_in"] = CM_DEV
        c["cm_out"] = CM_DEV
        c["QV_LDS"] = True
        stamp(c, 0)
        xl = a_x_issue_any(c, 0)
        if const_expr(cfg.xfirst):
            a_x_quant_any(c, 0, xl)
            gpu.barrier()
        w1 = a_weight_loads(c)
        w2 = b_weight_loads(c)
        run_a(c, w1, xl, xdone=cfg.xfirst)
        stamp(c, 2)
        grid_arrive_wait(c)
        stamp(c, 3)
        qv = b_qlora_loads(c, 0)
        qw = b_qnorm_w(c)
        run_b(c, w2, qv, qw)
        gpu.barrier()
        stamp(c, 5)
        kv_tail(c)
        head_exchange(c)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 6)
            stamps_out(c)

    def body_k1t(c):
        # tagged hand-offs: qkv_a goes out as (word, tag) pairs, phase B / the kv wave poll exactly the pairs
        # they need (no grid counter, no s_waitcnt on the stores); the head exchange as k1x; tag = launch epoch + 1
        c["cm_in"] = CM_DEV
        c["cm_out"] = 0
        c["QV_LDS"] = True
        c["TAGGED"] = True
        if const_expr(cfg.prep4):
            c["PB"] = (4, 4, 3)
            c["PU"] = (0, 4)
        stamp(c, 0)
        t_epoch_load(c)
        xl = a_x_issue_any(c, 0)
        w1 = a_weight_loads(c)
        w2 = b_weight_loads(c)
        t_mark(c)  # waits only for the epoch load (issued first)
        run_a(c, w1, xl)
        stamp(c, 2)
        marks = t_marks_issue(c)
        qv = b_qlora_poll(c, 0)
        stamp(c, 3)
        qw = b_qnorm_w(c)
        run_b_t(c, w2, qv, qw)
        gpu.barrier()
        stamp(c, 5)
        kv_tail_t(c)
        head_exchange(c)
        t_epoch_finish(c, marks)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 6)
            stamps_out(c)

    def body_k1y(c):
        # k1x, but the q_lora prep runs on waves 4..7 (3 K blocks each; they hold no wq_b prefetch, so their
        # q_lora loads do not queue behind it) and the GEMM2 units on waves 0..3
        c["PB"] = (4, 4, 3)
        c["PU"] = (0, 4)
        body_k1x(c)

    if cfg.plan == "k3" and cfg.lastc:
        bodies = [("a", body_a, BLOCKS), ("bl", body_b, BLOCKS)]
    elif cfg.plan == "k3":
        bodies = [
            ("a", body_a, BLOCKS),
            ("b", body_b, BLOCKS),
            ("c", body_c, cdiv(S * (HEADS + 1), WAVES)),
        ]
    elif cfg.plan == "k2":
        bodies = [("a2", body_a2, BLOCKS), ("b2", body_b2, BLOCKS)]
    elif cfg.plan == "k1":
        bodies = [("k1", body_k1, BLOCKS)]
    elif cfg.plan == "k1x":
        bodies = [("k1x", body_k1x, BLOCKS)]
    elif cfg.plan == "k1y":
        bodies = [("k1y", body_k1y, BLOCKS)]
    elif cfg.plan == "k1t":
        bodies = [("k1t", body_k1t, BLOCKS)]
    else:
        raise NotImplementedError(cfg.plan)

    launches = []
    for tag, body, grid in bodies:

        def mk(tag=tag, body=body, grid=grid, outer_keyed=keyed):
            keyed = (outer_keyed, SOURCES, tag, body, grid)

            @flyc.kernel(
                name=f"dsv4_attn_front_{tag}_s{S}_{vtag}",
                known_block_size=[THREADS, 1, 1],
            )
            def kern(
                x: Int64,
                w1: Int64,
                ws1: Int64,
                qnw: Int64,
                w2: Int64,
                ws2: Int64,
                kvw: Int64,
                cos: Int64,
                sin: Int64,
                pos: Int64,
                loc: Int64,
                kv_pool: Int64,
                kv_rope: Int64,
                qkv: Int64,
                q: Int64,
                qln: Int64,
                ql8: Int64,
                qls: Int64,
                q_out: Int64,
                q_rope: Int64,
                swa_rows: Int64,
                scratch: Int64,
                w2i: Int64,
                ws2i: Int64,
                idxq: Int64,
            ):
                _ = keyed
                lds = fx.SharedAllocator().allocate(Lds).peek()
                c = _ctx(
                    cfg,
                    mkargs(
                        (
                            x,
                            w1,
                            ws1,
                            qnw,
                            w2,
                            ws2,
                            kvw,
                            cos,
                            sin,
                            pos,
                            loc,
                            kv_pool,
                            kv_rope,
                            qkv,
                            q,
                            qln,
                            ql8,
                            qls,
                            q_out,
                            q_rope,
                            swa_rows,
                            scratch,
                            w2i,
                            ws2i,
                            idxq,
                        )
                    ),
                    lds.w.ptr,
                    lay,
                )
                body(c)

            @flyc.jit
            def launch(
                x: Int64,
                w1: Int64,
                ws1: Int64,
                qnw: Int64,
                w2: Int64,
                ws2: Int64,
                kvw: Int64,
                cos: Int64,
                sin: Int64,
                pos: Int64,
                loc: Int64,
                kv_pool: Int64,
                kv_rope: Int64,
                qkv: Int64,
                q: Int64,
                qln: Int64,
                ql8: Int64,
                qls: Int64,
                q_out: Int64,
                q_rope: Int64,
                swa_rows: Int64,
                scratch: Int64,
                w2i: Int64,
                ws2i: Int64,
                idxq: Int64,
                stream: fx.Stream = _STREAM,
            ):
                _ = keyed
                kern(
                    x,
                    w1,
                    ws1,
                    qnw,
                    w2,
                    ws2,
                    kvw,
                    cos,
                    sin,
                    pos,
                    loc,
                    kv_pool,
                    kv_rope,
                    qkv,
                    q,
                    qln,
                    ql8,
                    qls,
                    q_out,
                    q_rope,
                    swa_rows,
                    scratch,
                    w2i,
                    ws2i,
                    idxq,
                ).launch(grid=(grid,), block=(THREADS,), stream=stream)

            return launch

        launches.append(mk())
    return launches, names


# ---------------------------------------------------------------- host side (DESIGN 11.2 object)
_W = {
    "w1": "self_attn.wqkv_a.weight",
    "ws1": "self_attn.wqkv_a.weight_scale_inv",
    "qnw": "self_attn.q_norm.weight",
    "w2": "self_attn.wq_b.weight",
    "ws2": "self_attn.wq_b.weight_scale_inv",
    "kvw": "self_attn.kv_norm.weight",
    "cos": "self_attn.cos_cache",
    "sin": "self_attn.sin_cache",
}
_WI = {
    "w2i": "self_attn.indexer.wq_b.weight",
    "ws2i": "self_attn.indexer.wq_b.weight_scale_inv",
}


def _find_pool(pools, rope):
    for k, v in pools.items():
        if "unified_kv" in k and (("rope" in k) == rope):
            return v
    raise KeyError(f"no unified_kv{'_rope' if rope else ''} pool in {sorted(pools)}")


class FrontHandle:
    """One layer's tensors (the service's own, no copies) and the step's output buffers."""

    extra_bytes = 0

    def __init__(self, t, outs, scratch):
        self.t = t
        self.outs = outs
        self.scratch = scratch


class AttnFront:
    """``attn_front`` (steps 1-4): prepare(state, meta) once a layer; run(stage, h, ins, pools) a step."""

    STAGE = "attn_front"

    def __init__(self, key, plan=None, eps_q=1e-6, eps_qk=1e-6, idx=None):

        self.key = key
        self.rows = key.batch * key.tokens
        self.plan = plan or "k3"
        # CSA layers (ratio 4) also run the indexer's wq_b (5b) in this launch, unless A1_IDX=0
        self.idx = (key.ratio == 4 and True) if idx is None else idx
        self.eps_q, self.eps_qk = eps_q, eps_qk
        self._built = {}

    def _launches(self, qnw_f32, kvw_f32, max_pos):

        k = (qnw_f32, kvw_f32, max_pos)
        if k not in self._built:
            cfg = FrontConfig(
                rows=self.rows,
                plan=self.plan,
                max_pos=max_pos,
                eps_q=self.eps_q,
                eps_qk=self.eps_qk,
                idx=self.idx,
                prof=False,
                xfirst=False,
                prep4=False,
                now=False,
                # defaults: x quant 16 a lane, dense q_lora prep, no range clamp (all three gated)
                xq16=True,
                bdense=(self.plan == "k3"),
                noclamp=True,
                pfb=False,
                early=False,
                # default: launch A over two token groups (k3)
                tg2=True and self.plan == "k3",
                tg_cm=0,
                # default: four token groups in launch A from 21 rows up
                tg4=(self.rows >= 21) and self.plan == "k3" and self.rows >= 8,
                # default: two launches (A | B + step 4 by each head's last CTA) up to 14 rows
                lastc=(self.rows <= 14) and self.plan == "k3",
                lastc_pf=False,
            )
            self._built[k] = build_front(cfg, qnw_f32, kvw_f32)
        return self._built[k]

    def prepare(self, state, meta):
        import torch

        t = {}
        for k, n in _W.items():
            if n not in state:
                raise KeyError(f"attn_front: {n} missing from the layer state")
            t[k] = state[n]
        if self.idx:
            for k, n in _WI.items():
                if n not in state:
                    raise KeyError(
                        f"attn_front (CSA): {n} missing from the layer state"
                    )
                t[k] = state[n]
        for k in [
            k for k in ("w1", "w2", "ws1", "ws2", "qnw", "kvw", "w2i", "ws2i") if k in t
        ]:
            if not t[k].is_contiguous():
                raise RuntimeError(f"attn_front: {k} is not contiguous")
        assert t["w1"].shape == (NQA, HIDDEN) and t["w2"].shape == (NQ, QL), (
            t["w1"].shape,
            t["w2"].shape,
        )
        assert t["ws1"].dtype == torch.float32 and t["ws1"].shape == (NQA // 128, K1), (
            t["ws1"].shape
        )
        assert t["ws2"].dtype == torch.float32 and t["ws2"].shape == (NQ // 128, K2), t[
            "ws2"
        ].shape
        assert (
            t["cos"].dtype == torch.bfloat16
            and t["cos"].shape[-1] == ROPE // 2
            and t["cos"].is_contiguous()
        )
        dev = t["w1"].device
        S = self.rows
        outs = {
            "qkv_a": torch.empty(S, NQA, dtype=torch.bfloat16, device=dev),
            "q": torch.empty(S, NQ, dtype=torch.bfloat16, device=dev),
            "q_lora_norm": torch.empty(S, QL, dtype=torch.bfloat16, device=dev),
            "q_lora_fp8": torch.empty(S, QL, dtype=torch.float8_e4m3fn, device=dev),
            "q_lora_scale_t": torch.empty(K2, S, dtype=torch.float32, device=dev),
            "q_out": torch.zeros(S, HEADS, HD, dtype=torch.uint8, device=dev).view(
                torch.float8_e4m3fn
            ),
            "q_rope": torch.empty(S, HEADS, ROPE, dtype=torch.bfloat16, device=dev),
            "idx.q": torch.empty(S, NQ, dtype=torch.bfloat16, device=dev),
        }
        outs["q_lora_scale"] = torch.as_strided(outs["q_lora_scale_t"], (S, K2), (1, S))
        # one scratch an object (all layers' handles share it: launches on one stream are ordered, the counters
        # only grow, and the k1x exchange tag comes from the grid counter); counters start at 0 (aligned)
        if getattr(self, "_scratch", None) is None or self._scratch.device != dev:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("attn_front: first prepare inside a graph capture")
            self._scratch = torch.zeros(SCRATCH_WORDS, dtype=torch.int32, device=dev)
        scratch = self._scratch
        h = FrontHandle(t, outs, scratch)
        h.qnw_f32 = t["qnw"].dtype == torch.float32
        h.kvw_f32 = t["kvw"].dtype == torch.float32
        h.max_pos = int(t["cos"].shape[0])
        self._launches(h.qnw_f32, h.kvw_f32, h.max_pos)
        return h

    def run(self, stage, h, ins, pools):

        import torch

        S = self.rows
        x = ins["A.x"]
        # positions / ring rows: the glue's names, else the unit test's (in.positions, snaps.swa_write.loc)
        pos = ins.get("positions")
        if pos is None:
            pos = ins["in.positions"]
        loc = ins.get("swa_loc")
        if loc is None:
            loc = ins["snaps"]["swa_write"]["loc"]
            if loc.device != x.device or loc.dtype != torch.int32:
                loc = loc.to(device=x.device, dtype=torch.int32)
        if not x.is_contiguous():
            x = x.contiguous()
        if not (
            x.shape == (S, HIDDEN) and x.dtype == torch.bfloat16 and x.is_contiguous()
        ):
            raise RuntimeError(f"attn_front: x {tuple(x.shape)} {x.dtype}")
        if not (
            pos.dtype == torch.int64
            and pos.numel() == S
            and loc.dtype == torch.int32
            and loc.numel() == S
        ):
            raise RuntimeError(
                f"attn_front: positions {pos.dtype} {tuple(pos.shape)}, swa_loc {loc.dtype} {tuple(loc.shape)}"
            )
        kv = _find_pool(pools, rope=False)
        kr = _find_pool(pools, rope=True)
        assert (
            kv.shape[-1] == HD and kr.shape[-1] == ROPE and kv.shape[0] == kr.shape[0]
        )
        launches, names = self._launches(h.qnw_f32, h.kvw_f32, h.max_pos)
        o, t = h.outs, h.t
        vals = {
            "x": x,
            "w1": t["w1"],
            "ws1": t["ws1"],
            "qnw": t["qnw"],
            "w2": t["w2"],
            "ws2": t["ws2"],
            "kvw": t["kvw"],
            "cos": t["cos"],
            "sin": t["sin"],
            "pos": pos,
            "loc": loc,
            "kv_pool": kv,
            "kv_rope": kr,
            "qkv": o["qkv_a"],
            "q": o["q"],
            "qln": o["q_lora_norm"],
            "ql8": o["q_lora_fp8"],
            "qls": o["q_lora_scale_t"],
            "q_out": o["q_out"],
            "q_rope": o["q_rope"],
            "scratch": h.scratch,
            "w2i": t.get("w2i", t["w2"]),
            "ws2i": t.get("ws2i", t["ws2"]),
            "idxq": o["idx.q"],
        }
        args = [
            vals[n].data_ptr() if n != "swa_rows" else int(kv.shape[0]) for n in names
        ]
        stream = torch.cuda.current_stream()
        dbg = False
        only = ""  # test only: run just these launch indices (timing a phase)
        for i, launch in enumerate(launches):
            if only and str(i) not in only.split(","):
                continue
            launch(*args, stream=stream)
            if dbg:
                torch.cuda.synchronize()
                print(f"attn_front: launch {i} ok", flush=True)
        names_out = (
            "qkv_a",
            "q_lora_fp8",
            "q_lora_scale",
            "q_lora_norm",
            "q",
            "q_out",
            "q_rope",
        ) + (("idx.q",) if self.idx else ())
        return {k: o[k] for k in names_out}


def build(key, **kw):
    return AttnFront(key, **kw)
