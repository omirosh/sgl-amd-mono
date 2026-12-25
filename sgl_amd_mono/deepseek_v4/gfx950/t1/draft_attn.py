# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft stage on gfx950, batch 1 (t1): the attention core from the
normed stage input to wo_a's output, one launch.

What stock runs between ``input_layernorm`` and ``wo_b`` (``DSparkAttention.forward``,
``sglang/srt/models/deepseek_v4_dspark.py``: about 14 launches), for one request's ``S`` rows
(6) on one TP8 rank:

    q_lora = wq_a(x)            FP8 128x128-block weights, x per-128 quantized (fp32 scale)
    kv     = wkv(x)             same
    kv     = rope(rmsnorm(kv, kv_norm))  -> the stage's bf16 ring at swa_loc (this step's rows)
    q      = wq_b(rmsnorm(q_lora, q_norm))  [S, 16, 512] bf16, each head RMS-normed, then RoPE on dims 448..
    o      = softmax-with-sink attention of every row over its SWA stream (<= 128 ring rows)
    o      = inverse RoPE of dims 448..
    out    = wo_a(o)            2 groups x (4096 -> 1024), bf16 weights -> [S, 2048] bf16

The groups (span_plan; one family, resident rotation; ``d{stage}_`` names):

  qkv  (128 tasks)  16 rows of [wq_a; wkv] (96 + 32 tiles), K 7168 = 56 blocks of 128, a wave 7
                    blocks; x quantized per 128 in registers (per1x128: scale = amax * fl(1/448));
                    one 16x16x128 FP8 MFMA a block (unit E8M0 scales), times x scale * w scale.
  qb   (256 tasks)  two 16-row tiles of wq_b (K 1536 = 12 blocks, a wave 3); first q_norm of the
                    whole q_lora (waits on qkv's 96 wq_a tiles); RoPE in the output threads.
  kv   (1 task)     kv norm + RoPE, the 6 ring rows (waits on qkv's 32 wkv tiles).
  swa  (16 tasks)   a head: scores by bf16 MFMA over the union of the rows' streams (batch 1:
                    consecutive positions, <= 133 ring rows), exp2 softmax with the sink folded in
                    like the Triton kernel, P.V by FMA in fp32, inverse RoPE (waits on its head's
                    16 qb tasks and on kv).
  woa  (128 tasks)  16 rows of wo_a (bf16), K 4096 = its group's 8 heads, a wave a head (waits on
                    the group's 8 swa tasks).

Every hand-off is the runtime's done mark (span_runtime.wait); everything written for a later group
of the launch is a CM_DEV store and read with CM_DEV loads. No wait in this file
is on a later group or a larger task of the same group; no group is resident.
Numerics: bounded, not bitwise, against stock (fp32 accumulation orders, the
RoPE's FMA contraction); the P.V takes P rounded to bf16, as stock's kernel does
(``tl.dot(p.to(kv.dtype), kv)``), and sums in fp32; the ring rows are written with the
same rule as stock's fused norm + rope (bounded).
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.extern import ffi
from flydsl.expr.typing import T

from sgl_amd_mono.common.mx import mfma_scaled
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    mfma_bf16,
    rsrc,
    xshfl,
)
from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_back import (
    b_quant,
    f32x16,
    fma,
    operand,
)
from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA
from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR

# ---------------------------------------------------------------- shapes (one TP8 rank)
H = 7168  # hidden
QL = 1536  # q_lora_rank
KVD = 512  # head_dim (the kv latent)
HD = 512
NH = 16  # local heads
ROPE0 = 448  # first rotated dim
G = 2  # o groups a rank
OL = 1024  # o_lora_rank
KO = NH * HD // G  # 4096: wo_a's K (8 heads)
WIN = 128  # sliding window
WAVES = 8
THREADS = 512
EPS = 1e-6
LOG2E = 1.4426950408889634
# the size given to every buffer resource a masked access reads: aiter's buffer_load(mask=m) moves a masked
# lane's offset to 0x7FFFFFFF bytes and leaves it to the hardware range check, which an unsized resource
# (num_records 0xFFFFFFFF) passes -- the lane then really reads base + 2 GB (a GPU page fault where that is unmapped:
# the batch-1 core faulted so on MI355X). The stage launches size these the same way (stages/attn_comp.py BIG).
BIG = 0x7FFFFFF0
SCALE = HD**-0.5  # softmax scale
NEG_LARGE = (
    -3.4028234663852886e38
)  # stock's masked score (a finite -FLT_MAX: exp2 of a masked key is 0, not NaN)
QA_TILES = QL // 16  # 96
QKV_TILES = QA_TILES + KVD // 16  # 128
QKV_KB = H // 128  # 56
QKV_KB_WAVE = QKV_KB // WAVES  # 7
QB_TILES = NH * HD // 16  # 512
QB_TASKS = QB_TILES // 2  # 256
QB_KB = QL // 128  # 12
QB_KB_WAVE = QB_KB // 4  # 3 (four waves a tile)
WOA_TILES = G * OL // 16  # 128
KMAX = 144  # key slots of a head task (>= WIN + S - 1, a multiple of 16)
RED_WORDS = WAVES * 64 * 4
assert QKV_KB % WAVES == 0 and QB_KB % 4 == 0


@dataclass(frozen=True)
class DattnCfg:
    rows: int = 6  # S: one request's draft rows
    stage: int = 0
    order: int = 0  # 0: the draft segment table's (1100 + 100 stage)

    @property
    def base(self):
        return self.order or (1100 + 100 * self.stage)


# ---------------------------------------------------------------- LDS
@fx.struct
class QkvLds:
    red: fx.Array[fx.Float32, RED_WORDS, 16]


@fx.struct
class QbLds:
    red: fx.Array[fx.Float32, RED_WORDS, 16]
    qn: fx.Array[
        fx.Int32, 8 * QL // 2, 16
    ]  # q_norm(q_lora) as bf16 pairs, [token][QL / 2]


@fx.struct
class KvLds:
    spare: fx.Array[fx.Int32, 16, 16]


@fx.struct
class SwaLds:
    sc: fx.Array[
        fx.Float32, 8 * KMAX, 16
    ]  # [token][key]: scores (log2 domain), then bf16(P) of the key's tile
    rows: fx.Array[fx.Int32, KMAX, 16]  # ring row of each key slot
    # (stock order) [token][16]: the 8 key tiles' split factors exp2(m_k - m_max), then exp2(m_max - m_final)
    # and the final denominator l_final
    fac: fx.Array[fx.Float32, 8 * 16, 16]
    # the full-window P.V: the upper key half's (tiles 4-7) per-tile sums, [row][tile][dim][pair]
    part: fx.Array[fx.Float32, 8 * 4 * 2 * 256, 16]


@fx.struct
class WoaLds:
    red: fx.Array[fx.Float32, RED_WORDS, 16]


# ---------------------------------------------------------------- helpers
def _pre(c):
    """This group's stage prefix ("d0_") at trace time."""
    return c["rt"]["group"].name.split("_")[0] + "_"


def _sh(c, name):
    """A tensor one group of the stage writes and another reads: a shared argument ``d{s}_<name>`` (the contract:
    cross-group tensors are ``Arg(shared=True)``, so the checker and isa_coherence see the hand-off)."""
    return c["a"][_pre(c) + name]


def _ld4(r, off, mask=None, cm=0):
    if mask is None:
        return fx.Vector(
            bo.buffer_load(r, off, vec_width=4, dtype=T.i32, cache_modifier=cm)
        )
    return fx.Vector(
        bo.buffer_load(r, off, vec_width=4, dtype=T.i32, mask=mask, cache_modifier=cm)
    )


def _ld1(r, off, ty=None, cm=0):
    return bo.buffer_load(
        r, off, vec_width=1, dtype=T.i32 if ty is None else ty, cache_modifier=cm
    )


def _rows_sum(red, r, s, w0, nw):
    """Row r, column s of the waves w0 .. w0 + nw - 1's 16x16 tiles, summed in wave order."""
    at = (16 * (r // 4) + s) * 4 + r % 4
    tot = fx.ptr_load(red + (w0 * 256 + at))
    for w in range(1, nw):
        tot = tot + fx.ptr_load(red + ((w0 + w) * 256 + at))
    return tot


def _bf(x):
    """f32 -> bf16 (RNE) -> f32."""
    return fx.Float32(fx.Float32(x).to(fx.BFloat16))


def _rope_pair(x0, x1, cs, sn, inverse):
    """One GPT-J pair in fp32 (Triton apply_rotary_emb: re*c - im*s, re*s + im*c; inverse:
    re*c + im*s, im*c - re*s), FMA-contracted as the GPU compiles it."""
    if const_expr(inverse):
        return fma(x0, cs, x1 * sn), fma(x1, cs, -(x0 * sn))
    return fma(x0, cs, -(x1 * sn)), fma(x0, sn, x1 * cs)


def _cos_sin(freqs, pos, i):
    """(cos, sin) of RoPE pair i at position ``pos`` from view_as_real(freqs_cis).flatten(1)
    (fp32 [max_pos, 64]): word 64 pos + 2 i, + 1."""
    v = fx.Vector(
        bo.buffer_load(rsrc(freqs), pos * 64 + 2 * i, vec_width=2, dtype=T.f32)
    )
    return fx.Float32(v[0]), fx.Float32(v[1])


def _pos(c, t):
    """Row t's position (the low word of the int64 positions)."""
    return fx.Int32(_ld1(rsrc(c["a"]["pos"]), 2 * t))


# ---------------------------------------------------------------- q: the per-head RMS norm + RoPE (in the swa group)
_OCML_RSQRT = ffi("__ocml_rsqrt_f32", ["float32"], "float32", is_pure=True)


def _q_head_norm_rope(qb, pos, freqs, lane):
    """V4's draft attention normalizes each query head before RoPE (DSparkAttention._compute_q, q_head_norm
    True on DeepSeek-V4-Pro's draft: fused_q_norm_rope = jit deepseek_v4/main_norm_rope.cuh FusedQNormRopeKernel with
    kApplyNorm): per (row, head) an fp32 sum of squares -- logical lane L (of 32) chains x[8 L + j]^2, then
    x[256 + 8 L + j]^2 (j = 0..7), the 32 partials added by an xor butterfly 16, 8, 4, 2, 1 -- rsqrt(ss / 512 + eps)
    (rsqrtf: __ocml_rsqrt_f32), each value rounded to bf16 after x * r, then RoPE on the last 64 (pairs (2 p, 2 p + 1),
    re * c - im * s, re * s + im * c), rounded to bf16. ``qb``: this lane's 16 vectors of its row's head (chunk s:
    values 32 s + 8 g .. + 7, g = lane // 16), i.e. stock's logical lanes L = 4 s + g, s < 8 (chunks s and s + 8);
    returns them normalized and rotated, in the same layout."""
    g = lane // 16

    def vals(s):
        out = []
        for k in range(4):
            w = fx.Int32(qb[s][k])
            out += [bf_lo(w), bf_hi(w)]
        return out

    parts = []
    for s in range(8):
        x = vals(s) + vals(s + 8)
        p = x[0] * x[0]
        for e in range(1, 16):
            p = fma(x[e], x[e], p)
        parts.append(p)
    v1 = [
        parts[s] + parts[s + 4] for s in range(4)
    ]  # xor 16: logical lanes 4 s + g and 4 (s ^ 4) + g
    v2 = [v1[0] + v1[2], v1[1] + v1[3]]  # xor 8
    v3 = v2[0] + v2[1]  # xor 4
    v4 = v3 + xshfl(v3.bitcast(fx.Int32), 32).bitcast(
        fx.Float32
    )  # xor 2: g ^ 2 = lane ^ 32
    ss = v4 + xshfl(v4.bitcast(fx.Int32), 16).bitcast(
        fx.Float32
    )  # xor 1: g ^ 1 = lane ^ 16
    r = fx.Float32(_OCML_RSQRT(ss * fx.Float32(1.0 / HD) + fx.Float32(EPS)))
    out = []
    for s in range(HD // 32):
        x = [_bf(e * r) for e in vals(s)]
        if s * 32 >= ROPE0:
            for m in range(4):
                cs, sn = _cos_sin(
                    freqs, pos, fx.Int32(16 * (s - ROPE0 // 32) + 4 * g + m)
                )
                y0, y1 = _rope_pair(x[2 * m], x[2 * m + 1], cs, sn, False)
                x[2 * m], x[2 * m + 1] = _bf(y0), _bf(y1)
        out.append(
            fx.Vector.from_elements(
                [bf16_pair(x[2 * k], x[2 * k + 1]).bitcast(fx.Int32) for k in range(4)],
                fx.Int32,
            )
        )
    return out


# ---------------------------------------------------------------- qkv: [wq_a; wkv] x
@flyc.jit
def qkv_body(c, u):
    _qkv(c, u)


@flyc.jit
def _qkv(c, u):
    a = c["a"]
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    isq = u < QA_TILES
    tile = fx.Int32(isq.select(u, u - QA_TILES))
    r_w = rsrc(fx.Int64(isq.select(a["wqa"], a["wkv"])))
    r_s = rsrc(fx.Int64(isq.select(a["wqa_s"], a["wkv_s"])))
    # this wave's weights first (7 blocks x two 1 KB halves of the 16-row tile)
    wl = []
    for i in range_constexpr(QKV_KB_WAVE):
        kb = QKV_KB_WAVE * wave + i
        base = tile * (16 * H // 4) + kb * 512 + lane * 4
        wl.append(
            (
                _ld4(r_w, base),
                _ld4(r_w, base + 256),
                fx.Float32(_ld1(r_s, (tile // 8) * QKV_KB + kb, T.f32)),
            )
        )
    t = lane % 16
    valid = t < S
    tt = fx.Int32(valid.select(t, fx.Int32(0)))
    r_x = rsrc(a["x"], BIG)
    vals = [fx.Float32(0.0)] * 4
    for i in range_constexpr(QKV_KB_WAVE):
        kb = QKV_KB_WAVE * wave + i
        xb = tt * (H // 2) + 64 * kb + 8 * (lane // 16)
        xs = [_ld4(r_x, xb + off, valid, 0) for off in (0, 4, 32, 36)]
        bv, xsc = b_quant(f32x16(xs[0], xs[1]) + f32x16(xs[2], xs[3]))
        lo, hi, wsc = wl[i]
        acc = mfma_scaled(
            operand(lo, hi),
            bv,
            fx.Vector.filled(4, 0.0, fx.Float32),
            fx.Int32(127),
            fx.Int32(127),
        )
        f = xsc * wsc
        vals = [fma(acc[e], f, vals[e]) for e in range(4)]
    red = c["lds"].red.ptr
    fx.ptr_store(
        fx.Vector.from_elements(vals, fx.Float32), red + (wave * 64 + lane) * 4
    )
    gpu.barrier()
    if tid < S * 8:
        tk = tid // 8
        rp = tid % 8
        v0 = _rows_sum(red, 2 * rp, tk, 0, WAVES)
        v1 = _rows_sum(red, 2 * rp + 1, tk, 0, WAVES)
        dst = fx.Int64(isq.select(_sh(c, "qlora"), _sh(c, "kvlat")))
        width = fx.Int32(isq.select(fx.Int32(QL // 2), fx.Int32(KVD // 2)))
        bo.buffer_store(
            bf16_pair(v0, v1),
            rsrc(dst),
            tk * width + tile * 8 + rp,
            cache_modifier=CM_DEV,
        )


# ---------------------------------------------------------------- qb: q_norm, wq_b, RoPE
@flyc.jit
def qb_body(c, u):
    a = c["a"]
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    ti = 2 * u + wave // 4  # this wave's tile
    r_w = rsrc(a["wqb"])
    r_s = rsrc(a["wqb_s"])
    wl = []
    for i in range_constexpr(QB_KB_WAVE):
        kb = QB_KB_WAVE * (wave % 4) + i
        base = ti * (16 * QL // 4) + kb * 512 + lane * 4
        wl.append(
            (
                _ld4(r_w, base),
                _ld4(r_w, base + 256),
                fx.Float32(_ld1(r_s, (ti // 8) * QB_KB + kb, T.f32)),
            )
        )
    LR.wait(c, _pre(c) + "qkv", u, "q_lora")
    qn = c["lds"].qn.ptr
    if wave < S:
        # q_norm of row ``wave``: 24 values a lane (cols 24 lane ..), RMS in fp32, times the weight
        r_q = rsrc(_sh(c, "qlora"))
        r_n = rsrc(a["qnw"])
        xs = [
            _ld4(r_q, wave * (QL // 2) + 12 * lane + 4 * k, None, CM_DEV)
            for k in range(3)
        ]
        ws = [_ld4(r_n, 12 * lane + 4 * k) for k in range(3)]
        xv = f32x16(xs[0], xs[1]) + f32x16(xs[2], fx.Vector.filled(4, 0, fx.Int32))[:8]
        wv = f32x16(ws[0], ws[1]) + f32x16(ws[2], fx.Vector.filled(4, 0, fx.Int32))[:8]
        ss = xv[0] * xv[0]
        for e in range_constexpr(1, 24):
            ss = fma(xv[e], xv[e], ss)
        ss = butterfly(ss, (32, 16, 8, 4, 2, 1))
        r = fx.Float32(1.0) / fx.Float32(
            fmath.sqrt(ss * fx.Float32(1.0 / QL) + fx.Float32(EPS))
        )
        for k in range_constexpr(12):
            fx.ptr_store(
                bf16_pair(
                    (xv[2 * k] * r) * wv[2 * k], (xv[2 * k + 1] * r) * wv[2 * k + 1]
                ).bitcast(fx.Int32),
                qn + (wave * (QL // 2) + 12 * lane + k),
            )
    gpu.barrier()
    # the B operands from LDS: token lane % 16, K 16 j .. and 64 + 16 j .. of each block
    t = lane % 16
    valid = t < S
    tt = fx.Int32(valid.select(t, fx.Int32(0)))
    vals = [fx.Float32(0.0)] * 4
    for i in range_constexpr(QB_KB_WAVE):
        kb = QB_KB_WAVE * (wave % 4) + i
        words = []
        for half in range_constexpr(2):
            for d in range_constexpr(8):
                w = fx.Int32(
                    fx.ptr_load(
                        qn
                        + (tt * (QL // 2) + 64 * kb + 32 * half + 8 * (lane // 16) + d)
                    )
                )
                words.append(fx.Int32(valid.select(w, fx.Int32(0))))
        x32 = []
        for w in words:
            x32 += [bf_lo(w), bf_hi(w)]
        bv, xsc = b_quant(x32)
        lo, hi, wsc = wl[i]
        acc = mfma_scaled(
            operand(lo, hi),
            bv,
            fx.Vector.filled(4, 0.0, fx.Float32),
            fx.Int32(127),
            fx.Int32(127),
        )
        f = xsc * wsc
        vals = [fma(acc[e], f, vals[e]) for e in range(4)]
    red = c["lds"].red.ptr
    fx.ptr_store(
        fx.Vector.from_elements(vals, fx.Float32), red + (wave * 64 + lane) * 4
    )
    gpu.barrier()
    if tid < 2 * S * 8:
        k = tid // (S * 8)
        rem = tid % (S * 8)
        tk = rem // 8
        rp = rem % 8
        tile = 2 * u + k
        x0 = _bf(_rows_sum(red, 2 * rp, tk, 4 * k, 4))
        x1 = _bf(_rows_sum(red, 2 * rp + 1, tk, 4 * k, 4))
        # the raw wq_b output, bf16: the per-head norm and the RoPE run where the whole head is, in swa
        bo.buffer_store(
            bf16_pair(x0, x1),
            rsrc(_sh(c, "q")),
            tk * (NH * HD // 2) + tile * 8 + rp,
            cache_modifier=CM_DEV,
        )


# ---------------------------------------------------------------- kv: norm + RoPE -> the ring
@flyc.jit
def kv_body(c, u):
    a = c["a"]
    S, lane, wave = c["S"], c["lane"], c["wave"]
    LR.wait(c, _pre(c) + "qkv", u, "kv")
    if wave < S:
        x = f32x16(
            _ld4(rsrc(_sh(c, "kvlat")), wave * (KVD // 2) + 4 * lane, None, CM_DEV),
            fx.Vector.filled(4, 0, fx.Int32),
        )[:8]
        wv = f32x16(_ld4(rsrc(a["kvw"]), 4 * lane), fx.Vector.filled(4, 0, fx.Int32))[
            :8
        ]
        ss = x[0] * x[0]
        for e in range_constexpr(1, 8):
            ss = fma(x[e], x[e], ss)
        ss = butterfly(ss, (32, 16, 8, 4, 2, 1))
        r = fx.Float32(1.0) / fx.Float32(
            fmath.sqrt(ss * fx.Float32(1.0 / KVD) + fx.Float32(EPS))
        )
        # stock (fused_norm_rope.cuh:99-102): bf16(x * r * w) first, the RoPE reads the bf16 values
        n = [_bf((x[e] * r) * wv[e]) for e in range(8)]
        rope = lane >= ROPE0 // 8
        p = _pos(c, wave)
        outs = []
        for m in range_constexpr(4):
            cs, sn = _cos_sin(
                a["freqs"],
                p,
                fx.Int32(rope.select(4 * lane - ROPE0 // 2 + m, fx.Int32(0))),
            )
            y0, y1 = _rope_pair(n[2 * m], n[2 * m + 1], cs, sn, False)
            outs.append(
                bf16_pair(
                    fx.Float32(rope.select(y0, n[2 * m])),
                    fx.Float32(rope.select(y1, n[2 * m + 1])),
                ).bitcast(fx.Int32)
            )
        loc = fx.Int32(_ld1(rsrc(a["loc"]), wave))
        if loc >= 0:
            bo.buffer_store(
                fx.Vector.from_elements(outs, fx.Int32),
                rsrc(_sh(c, "ring")),
                loc * (KVD // 2) + 4 * lane,
                cache_modifier=CM_DEV,
            )


# ---------------------------------------------------------------- swa: one head
@flyc.jit
def swa_body(c, u):
    a = c["a"]
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    L = c["lds"]
    r_ptr = rsrc(a["ptr"])
    r_idx = rsrc(a["idx"])
    ip0 = fx.Int32(_ld1(r_ptr, 0))
    n0 = fx.Int32(_ld1(r_ptr, 1)) - ip0  # row 0's stream length
    ipS = fx.Int32(_ld1(r_ptr, S))
    nkeys = n0 + (
        S - 1
    )  # the streams' union (the metadata's positions are consecutive: L + j)
    # each row's window is its stream's length in the metadata (not min(pos + 1, 128) from the
    # positions argument: the graph runner's warmup steps hold zeros there while the metadata's
    # positions come from seq_lens; stock reads its keys off the metadata either way)
    tl = lane % 16
    tvl = tl < S
    tcl = fx.Int32(tvl.select(tl, fx.Int32(0)))
    nrow = fx.Int32(_ld1(r_ptr, tcl + 1)) - fx.Int32(_ld1(r_ptr, tcl))
    # the union's ring rows: row 0's stream, then the last S - 1 entries of row S - 1's
    if tid < KMAX:
        first = tid < n0
        at = fx.Int32(first.select(ip0 + tid, ipS - (S - 1) + (tid - n0)))
        live = tid < nkeys
        row = fx.Int32(_ld1(r_idx, fx.Int32(live.select(at, ip0))))
        fx.ptr_store(fx.Int32(live.select(row, fx.Int32(0))), L.rows.ptr + tid)
    pre = _pre(c)
    LR.wait(c, pre + "qb", u, "q")
    LR.wait(c, pre + "kv", u, "ring rows")
    # ---- scores: wave w takes key tiles w and w + 8 (if any); bf16 MFMA, K = 512
    r_ring = rsrc(_sh(c, "ring"), BIG)
    r_q = rsrc(_sh(c, "q"), BIG)
    t = lane % 16
    tv = t < S
    tt = fx.Int32(tv.select(t, fx.Int32(0)))
    qb = []
    for s in range_constexpr(HD // 32):
        qb.append(
            _ld4(
                r_q,
                tt * (NH * HD // 2) + u * (HD // 2) + 16 * s + 4 * (lane // 16),
                tv,
                CM_DEV,
            )
        )
    qb = _q_head_norm_rope(
        qb, _pos(c, tt), a["freqs"], lane
    )  # stock's per-head norm, then RoPE
    for tk in range_constexpr(2):
        kt = wave + 8 * tk
        key = 16 * kt + lane % 16
        kl = key < nkeys
        rr = fx.Int32(fx.ptr_load(L.rows.ptr + fx.Int32(kl.select(key, fx.Int32(0)))))
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for s in range_constexpr(HD // 32):
            kv = _ld4(r_ring, rr * (KVD // 2) + 16 * s + 4 * (lane // 16), kl, CM_DEV)
            acc = mfma_bf16(kv.bitcast(fx.BFloat16), qb[s].bitcast(fx.BFloat16), acc)
        for e in range_constexpr(4):
            kk = 16 * kt + 4 * (lane // 16) + e  # key slot (MFMA row)
            tok = lane % 16  # row of the draft block (MFMA column)
            ntok = nrow  # this lane's row = tok (lane % 16)
            hi_k = n0 - 1 + tok
            ok = (tok < S) & (kk < nkeys) & (kk <= hi_k) & (kk > hi_k - ntok)
            sv = fx.Float32(
                ok.select(acc[e] * fx.Float32(SCALE * LOG2E), fx.Float32(float("-inf")))
            )
            if (tok < S) & (kk < KMAX):
                fx.ptr_store(sv, L.sc.ptr + (tok * KMAX + kk))
    gpu.barrier()
    # ---- softmax in stock's order (SGLang's Triton _paged_decode_split_kernel + _paged_decode_reduce_kernel
    # for 6 bf16 rows: KV_SPLITS 16, BLOCK_K 16 -> each row's stream in tiles of 16 keys, one tile a split): per tile
    # its own max m_k, p = exp2(s - m_k), l_k = sum(p) in fp32, the tile's P.V with bf16(p); the reduce: a_k =
    # exp2(m_k - m_max), l = sum l_k a_k, acc = sum acc_k a_k, the sink folded last, out = (acc * a_kv) / l_final.
    # Wave w < S takes row w: lane l the row's keys j = l and l + 64 (tile = 16-lane group).
    if wave < S:
        tokw = wave
        ntw = fx.Int32(_ld1(r_ptr, tokw + 1)) - fx.Int32(_ld1(r_ptr, tokw))
        basew = n0 + tokw - ntw  # the union slot of the row's key 0
        sink2 = fx.Float32(_ld1(rsrc(a["sink"]), u, T.f32)) * fx.Float32(LOG2E)
        neg = fx.Float32(NEG_LARGE)
        mts, lts, ps, js, ss = [], [], [], [], []
        for h in range_constexpr(
            2
        ):  # every lane's two loads before any store (each lane rewrites only its own slots)
            j = lane + 64 * h
            vj = ntw > j
            kk = fx.Int32(vj.select(basew + j, fx.Int32(0)))
            js.append((vj, kk))
            ss.append(fx.Float32(fx.ptr_load(L.sc.ptr + (tokw * KMAX + kk))))
        for h in range_constexpr(2):
            vj, kk = js[h]
            sv = fx.Float32(vj.select(ss[h], neg))
            mt = butterfly(sv, (8, 4, 2, 1), fx.max)
            pv = hw_exp2(sv - mt)
            lt = butterfly(pv, (8, 4, 2, 1))
            mts.append(mt)
            lts.append(lt)
            ps.append(pv)
        m_max = butterfly(fx.max(mts[0], mts[1]), (16, 32), fx.max)
        a0 = hw_exp2(
            mts[0] - m_max
        )  # a tile past the stream: m = NEG_LARGE -> 0, as stock's masked split
        a1 = hw_exp2(mts[1] - m_max)
        lsum = butterfly(lts[0] * a0 + lts[1] * a1, (16, 32))
        m_fin = fx.max(m_max, sink2)
        a_kv = hw_exp2(m_max - m_fin)
        a_sk = hw_exp2(sink2 - m_fin)
        l_fin = lsum * a_kv + a_sk
        g16 = lane // 16
        if lane % 16 == 0:
            fx.ptr_store(a0, L.fac.ptr + (tokw * 16 + g16))
            fx.ptr_store(a1, L.fac.ptr + (tokw * 16 + g16 + 4))
        if lane == 0:
            fx.ptr_store(a_kv, L.fac.ptr + (tokw * 16 + 8))
            fx.ptr_store(l_fin, L.fac.ptr + (tokw * 16 + 9))
        # bf16(P) over the row's own key slots (the P.V below reads only those: slots outside the window keep scores)
        for h in range_constexpr(2):
            vj, kk = js[h]
            if vj:
                fx.ptr_store(_bf(ps[h]), L.sc.ptr + (tokw * KMAX + kk))
    gpu.barrier()
    # ---- P.V in stock's order: thread (pair pi of dims, rows of parity rh); per row its 8 tiles of 16 keys, each
    # tile's sum of bf16(p) v in fp32, then sum_k acc_k a_k in tile order, times a_kv, over l_final
    pi = tid % 256
    rh = tid // 256
    dim = 2 * pi
    rope = dim >= ROPE0
    # the full window (every row's stream is WIN keys: n0 = WIN and the rows' streams are union slots
    # [t, t + WIN), so row t's tile k is slots [t + 16k, t + 16k + 16) at trace time -- every served step past the
    # first 127 positions): thread (pair pi, key half kh) takes tiles 4kh .. 4kh + 3 of all S rows and loads each
    # union slot's ring word once for the S rows (the general loop loads it once a row: 6x the ring reads), with its
    # arithmetic per row and dim: each tile's FMA chain in key order, then tot = tot + acc_k a_k in tile order (kh = 1
    # hands its four tiles' acc_k to kh = 0 through LDS; kh = 0 folds them after its own, in order). Run on every
    # step (its results are used only when the window is full: then the general loop below runs no tile).
    full = n0 == WIN
    for t in range_constexpr(1, S):
        full = full & ((fx.Int32(_ld1(r_ptr, t + 1)) - fx.Int32(_ld1(r_ptr, t))) == WIN)
    kh = tid // 256
    s0 = kh * (WIN // 2)
    facc = [[fx.Float32(0.0), fx.Float32(0.0)] for _ in range(S)]
    ftot = [[fx.Float32(0.0), fx.Float32(0.0)] for _ in range(S)]
    for sr in range_constexpr(WIN // 2 + S - 1):
        sl = s0 + sr  # the union slot (kh = 0: 0 .. 68, kh = 1: 64 .. 132)
        rr = fx.Int32(fx.ptr_load(L.rows.ptr + sl))
        w = fx.Int32(
            bo.buffer_load(
                r_ring,
                rr * (KVD // 2) + pi,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        v0 = fx.Float32(bf_lo(w))
        v1 = fx.Float32(bf_hi(w))
        for t in range_constexpr(S):
            jr = sr - t  # row t's key 64 kh + jr
            if const_expr(0 <= jr < WIN // 2):
                pk = fx.Float32(fx.ptr_load(L.sc.ptr + (t * KMAX + sl)))
                facc[t][0] = fma(pk, v0, facc[t][0])
                facc[t][1] = fma(pk, v1, facc[t][1])
                if const_expr(jr % 16 == 15):  # the end of row t's tile 4 kh + jr // 16
                    kt = jr // 16
                    ak = fx.Float32(fx.ptr_load(L.fac.ptr + (t * 16 + 4 * kh + kt)))
                    ftot[t][0] = ftot[t][0] + facc[t][0] * ak
                    ftot[t][1] = ftot[t][1] + facc[t][1] * ak
                    if kh == 1:
                        fx.ptr_store(
                            facc[t][0], L.part.ptr + (((t * 4 + kt) * 2 + 0) * 256 + pi)
                        )
                        fx.ptr_store(
                            facc[t][1], L.part.ptr + (((t * 4 + kt) * 2 + 1) * 256 + pi)
                        )
                    facc[t][0] = fx.Float32(0.0)
                    facc[t][1] = fx.Float32(0.0)
    gpu.barrier()
    if full & (kh == 0):
        for t in range_constexpr(S):
            t0 = ftot[t][0]
            t1 = ftot[t][1]
            for kt in range_constexpr(4):
                ak = fx.Float32(fx.ptr_load(L.fac.ptr + (t * 16 + 4 + kt)))
                b0 = fx.Float32(
                    fx.ptr_load(L.part.ptr + (((t * 4 + kt) * 2 + 0) * 256 + pi))
                )
                b1 = fx.Float32(
                    fx.ptr_load(L.part.ptr + (((t * 4 + kt) * 2 + 1) * 256 + pi))
                )
                t0 = t0 + b0 * ak
                t1 = t1 + b1 * ak
            akv = fx.Float32(fx.ptr_load(L.fac.ptr + (t * 16 + 8)))
            lf = fx.Float32(fx.ptr_load(L.fac.ptr + (t * 16 + 9)))
            o0 = _bf((t0 * akv) / lf)
            o1 = _bf((t1 * akv) / lf)
            cs, sn = _cos_sin(
                a["freqs"],
                _pos(c, t),
                fx.Int32(rope.select((dim - ROPE0) // 2, fx.Int32(0))),
            )
            y0, y1 = _rope_pair(o0, o1, cs, sn, True)
            bo.buffer_store(
                bf16_pair(
                    fx.Float32(rope.select(y0, o0)), fx.Float32(rope.select(y1, o1))
                ),
                rsrc(_sh(c, "o")),
                t * (NH * HD // 2) + u * (HD // 2) + pi,
                cache_modifier=CM_DEV,
            )
    # the general loop: every window (not full: the first 127 positions, the graph runner's warmup steps); no tile when
    # the window is full
    nf = full.select(fx.Int32(0), fx.Int32(1)) == 1
    kend = fx.Int32(full.select(fx.Int32(0), fx.Int32(WIN // 16)))
    for ir in range_constexpr((S + 1) // 2):
        tok = rh + 2 * ir
        rv = tok < S
        tokc = fx.Int32(rv.select(tok, fx.Int32(0)))
        nt = fx.Int32(_ld1(r_ptr, tokc + 1)) - fx.Int32(_ld1(r_ptr, tokc))
        base = n0 + tokc - nt
        tot0 = fx.Float32(0.0)
        tot1 = fx.Float32(0.0)
        # the 8 tiles as a real loop (not unrolled): the first version's arithmetic per row and dim, without its
        # 3 x 8 x 16 unrolled body (256 VGPRs, 96 spilled)
        k = fx.Int32(0)
        while k < kend:
            acc0 = fx.Float32(0.0)
            acc1 = fx.Float32(0.0)
            for jj in range_constexpr(16):
                j = k * 16 + jj
                vj = rv & (nt > j)
                kk = fx.Int32(vj.select(base + j, fx.Int32(0)))
                pk = fx.Float32(
                    vj.select(
                        fx.Float32(fx.ptr_load(L.sc.ptr + (tokc * KMAX + kk))),
                        fx.Float32(0.0),
                    )
                )
                rr = fx.Int32(fx.ptr_load(L.rows.ptr + kk))
                w = fx.Int32(
                    bo.buffer_load(
                        r_ring,
                        fx.Int32(vj.select(rr * (KVD // 2) + pi, fx.Int32(0))),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                acc0 = fma(pk, fx.Float32(vj.select(bf_lo(w), fx.Float32(0.0))), acc0)
                acc1 = fma(pk, fx.Float32(vj.select(bf_hi(w), fx.Float32(0.0))), acc1)
            ak = fx.Float32(fx.ptr_load(L.fac.ptr + (tokc * 16 + k)))
            tot0 = tot0 + acc0 * ak
            tot1 = tot1 + acc1 * ak
            k = k + 1
        akv = fx.Float32(fx.ptr_load(L.fac.ptr + (tokc * 16 + 8)))
        lf = fx.Float32(fx.ptr_load(L.fac.ptr + (tokc * 16 + 9)))
        o0 = _bf((tot0 * akv) / lf)
        o1 = _bf((tot1 * akv) / lf)
        if rv & nf:
            cs, sn = _cos_sin(
                a["freqs"],
                _pos(c, tokc),
                fx.Int32(rope.select((dim - ROPE0) // 2, fx.Int32(0))),
            )
            y0, y1 = _rope_pair(o0, o1, cs, sn, True)
            bo.buffer_store(
                bf16_pair(
                    fx.Float32(rope.select(y0, o0)), fx.Float32(rope.select(y1, o1))
                ),
                rsrc(_sh(c, "o")),
                tokc * (NH * HD // 2) + u * (HD // 2) + pi,
                cache_modifier=CM_DEV,
            )


# ---------------------------------------------------------------- woa: o -> wo_a (bf16)
@flyc.jit
def woa_body(c, u):
    a = c["a"]
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    g = u // (OL // 16)
    h = LR.wait_issue(c, _pre(c) + "swa", u)
    r_w = rsrc(a["woa"])
    wl = []
    for s in range_constexpr(HD // 32):
        wl.append(
            _ld4(
                r_w,
                (16 * u + lane % 16) * (KO // 2)
                + wave * (HD // 2)
                + 16 * s
                + 4 * (lane // 16),
            )
        )
    LR.wait_done(c, h, "o")
    t = lane % 16
    tv = t < S
    tt = fx.Int32(tv.select(t, fx.Int32(0)))
    r_o = rsrc(_sh(c, "o"), BIG)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for s in range_constexpr(HD // 32):
        ob = _ld4(
            r_o,
            tt * (NH * HD // 2)
            + (8 * g + wave) * (HD // 2)
            + 16 * s
            + 4 * (lane // 16),
            tv,
            CM_DEV,
        )
        acc = mfma_bf16(wl[s].bitcast(fx.BFloat16), ob.bitcast(fx.BFloat16), acc)
    red = c["lds"].red.ptr
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < S * 8:
        tk = tid // 8
        rp = tid % 8
        v0 = _rows_sum(red, 2 * rp, tk, 0, WAVES)
        v1 = _rows_sum(red, 2 * rp + 1, tk, 0, WAVES)
        bo.buffer_store(
            bf16_pair(v0, v1),
            rsrc(a["out"]),
            tk * (G * OL // 2) + 8 * u + rp,
            cache_modifier=CM_DEV,
        )


# ---------------------------------------------------------------- the groups and the launch
def groups(cfg: DattnCfg = DattnCfg()):
    """The stage's attention-core groups (span_plan); orders base + 10 .. + 30."""
    o, p = cfg.base, f"d{cfg.stage}_"
    A = LA.Arg
    return [
        LA.Group(
            p + "qkv",
            o + 10,
            QKV_TILES,
            QkvLds,
            (
                A("x"),
                A("wqa"),
                A("wqa_s"),
                A("wkv"),
                A("wkv_s"),
                A(p + "qlora", shared=True),
                A(p + "kvlat", shared=True),
            ),
            qkv_body,
            needs=(),
            gives=(
                LA.Give(p + "qlora", "buffer", arg=p + "qlora", readers=(p + "qb",)),
                LA.Give(p + "kvlat", "buffer", arg=p + "kvlat", readers=(p + "kv",)),
            ),
        ),
        LA.Group(
            p + "qb",
            o + 15,
            QB_TASKS,
            QbLds,
            (
                A(p + "qlora", shared=True),
                A("qnw"),
                A("wqb"),
                A("wqb_s"),
                A("freqs", shared=True),
                A("pos", shared=True),
                A(p + "q", shared=True),
            ),
            qb_body,
            needs=(
                LA.Need(
                    p + "qkv",
                    lambda u: (0, QA_TILES),
                    label="q_lora",
                    span=QA_TILES,
                ),
            ),
            gives=(LA.Give(p + "q", "buffer", arg=p + "q", readers=(p + "swa",)),),
        ),
        LA.Group(
            p + "kv",
            o + 15,
            1,
            KvLds,
            (
                A(p + "kvlat", shared=True),
                A("kvw"),
                A("freqs", shared=True),
                A("pos", shared=True),
                A(p + "ring", shared=True),
                A("loc"),
            ),
            kv_body,
            needs=(
                LA.Need(
                    p + "qkv",
                    lambda u: (QA_TILES, QKV_TILES),
                    label="kv",
                    span=QKV_TILES - QA_TILES,
                ),
            ),
            gives=(LA.Give(p + "ring", "pool", arg=p + "ring", readers=(p + "swa",)),),
        ),
        LA.Group(
            p + "swa",
            o + 20,
            NH,
            SwaLds,
            (
                A(p + "q", shared=True),
                A(p + "ring", shared=True),
                A("idx"),
                A("ptr"),
                A("sink"),
                A("freqs", shared=True),
                A("pos", shared=True),
                A(p + "o", shared=True),
            ),
            swa_body,
            needs=(
                LA.Need(p + "qb", lambda u: (16 * u, 16 * u + 16), label="q", span=16),
                LA.Need(p + "kv", "all", label="ring rows"),
            ),
            gives=(LA.Give(p + "o", "buffer", arg=p + "o", readers=(p + "woa",)),),
        ),
        LA.Group(
            p + "woa",
            o + 30,
            WOA_TILES,
            WoaLds,
            (A(p + "o", shared=True), A("woa"), A("out")),
            woa_body,
            needs=(
                LA.Need(
                    p + "swa",
                    lambda u: (8 * (u // (OL // 16)), 8 * (u // (OL // 16)) + 8),
                    label="o",
                    span=8,
                ),
            ),
            # wo_a's output goes to the next launch (the tail launch)
            gives=(LA.Give(p + "woa_out", "buffer", arg="out", readers=()),),
        ),
    ]


def build_dattn(cfg: DattnCfg = DattnCfg(), placement=None, timeline=False):
    """A draft stage's attention core in one launch (family ``draft_attn_s<rows>``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import assembler as L

    return L.assemble(
        groups(cfg),
        placement=placement or LA.Placement(),
        family=f"draft_attn_s{cfg.rows}",
        timeline=timeline,
        tp=8,
        rows=cfg.rows,
        name=f"dsv4_draft_attn_r{cfg.rows}_st{cfg.stage}",
    )
