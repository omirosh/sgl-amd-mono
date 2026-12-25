# SPDX-License-Identifier: Apache-2.0
"""``attn_back``: DeepSeek-V4-Pro's attention projection chain on one TP8 rank (steps 8-9).

    attn_o [S,16,512] bf16 (sparse attention output, dims 448.. still RoPE'd), positions [S]
      -> inverse RoPE of dims 448.. (GPT-J pairs) and MXFP8 of every 128 (E8M0 RoundUp)
      -> wo_a: 2 groups x (4096 -> 1024), FP8 x FP8 with E8M0 128x128 block scales -> o bf16
      -> o per 128 to FP8 with an fp32 absmax scale (aiter per1x128)
      -> wo_b: 2048 -> 7168, FP8 with fp32 128x128 block scales (bpreshuffled) -> partial bf16

stock runs these as four launches (aiter inverse_rope_group_quant, batched_gemm_a8w8_mxscale,
per1x128 quant, CK gemm_a8w8_blockscale_bpreshuffle). Here 256 CTAs x 512 threads:

- phase A (256 units = 8 wo_a rows of one group, 32 KB of weight each; one a CTA): wave w
  takes head 8 g + w, i.e. K 512 w .. of the group: it loads its rows' weights (MFMA rows 0..7;
  rows 8..15 read nothing) and every token's 512 dims of that head, inverse rotates dims
  448.. and quantizes them in registers into the MFMA's B operand (hardware scaled convert),
  then 4 scaled MFMAs; the 8 heads are summed in LDS in head order -> bf16 o rows.
- phase B (448 tiles = 16 wo_b rows, 32 KB each): wave w takes K steps 2 w, 2 w + 1: it loads
  o's 2 x 128 columns of every token, quantizes them per 128 (fp32 scale, in registers), runs
  unscaled FP8 MFMAs and applies the two block scales per K step; waves summed in wave order.

``split``: two launches (A: 256 CTAs -> plain o; B: 224 CTAs x 2 tiles).
``fused``: one launch (A then B on every CTA: CTAs 0..191 two wo_b tiles, 192..255 one); o
moves as (bf16 pair, launch tag) pairs, and each A unit raises a tagged hint flag once its
rows are stored: a B wave polls the 32 flags of its K range (cheap), then reads the pairs and
re-checks their tags (a flag may land before the data it follows).

The MFMA K order of a lane (16x16x128 f8f6f4): row / column ``lane % 16``, K bytes
16 j .. 16 j + 15 and 64 + 16 j .. of the step (j = lane // 16) - the order in which a wave's
two consecutive 1 KB loads of a (16, 16)-preshuffled 16-row step arrive; both operands use it.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.mx import clamp_fp8, code_ceil, mfma_scaled, rcp_pow2
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    fp8_pack4,
    hw_rcp,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources
from sgl_amd_mono.common.sync import _spin

try:  # the image's base (FlyDSL 0.3): helpers are AST-rewritten by ``traced``
    from sgl_amd_mono.common.ops import traced
except ImportError:  # the latest base (FlyDSL 0.5): ``flyc.jit`` traces device helpers
    traced = flyc.jit

_STREAM = fx.Stream(None)

# ---------------------------------------------------------------- shapes (TP8 rank)
HEADS = 16
HEAD_DIM = 512
ROPE0 = 448  # first rotated dim of a head
ROPE_HALF = 32  # cos / sin entries a position
G = 2  # o groups a rank
R = 1024  # wo_a rows a group (o_lora_rank)
D = 4096  # wo_a K (8 heads x 512)
NB = 7168  # wo_b rows (hidden)
KB = 2048  # wo_b K (G x R)
A_ROWS = 8  # wo_a rows a phase-A unit
A_UNITS = G * R // A_ROWS  # 256
UNITS_PER_WAVE = (
    KB // WAVES // A_ROWS
)  # the A units a phase-B wave's K range (256 columns) spans
B_TILES = NB // 16  # 448 phase-B tiles (16 rows each)
B_STEPS = KB // 128 // WAVES  # 2 K steps a wave
WOA_BYTES = G * R * D
WOA_S_BYTES = G * (R // 128) * (D // 128)
WOB_BYTES = NB * KB
WOB_S_BYTES = (NB // 128) * (KB // 128) * 4
INV448 = float(torch.tensor(1.0 / 448.0, dtype=torch.float32).item())  # fl32(1/448)
RED_WORDS = WAVES * 64 * 4  # one 16x16 accumulator tile of every wave (f32)
B_MAX_TILES = 2  # phase-B tiles a CTA at most (fused)
B_TWO = B_TILES - BLOCKS  # 192: fused CTAs with two tiles
SPLIT_B_CTAS = B_TILES // 2  # 224: two tiles a CTA (split mode)
assert A_UNITS == BLOCKS and UNITS_PER_WAVE <= 64

# build constants
CM_W = CM_NT  # the weights' cache policy
PROF = False
STAMP_CTAS = 512  # stamp rows a launch region (the split B launch may run 448 CTAs)
STAMP_WORDS = STAMP_CTAS * 16  # 8 stamps (int64) a CTA
PIN = True


def _opts():
    return {
        # phase A's MXFP8: the hardware scaled convert (1) or multiply + clamp + convert (0)
        "qscaled": 1,
        # quantize every K step's B operand before the first MFMA (1) or step by step (0)
        "preq": 1,
        # fused: poll the A units' hint flags before the tagged o pairs (1) or the pairs only (0)
        "hint": 1,
        # split: wo_b tiles a phase-B CTA (2: 224 CTAs, one a CU; 1: 448 CTAs, two a CU)
        "bt": 2,
    }


SOURCES = kernel_sources(__name__)


def cdiv(a, b):
    return -(-a // b)


# ---------------------------------------------------------------- lane helpers
def f32x16(v0, v1):
    """16 f32 of two dwordx4 of packed bf16 (element order)."""
    out = []
    for v in (v0, v1):
        for d in range(4):
            out += [bf_lo(v[d]), bf_hi(v[d])]
    return out


def pack16(vals, inv, clamp=True):
    """16 f32 times ``inv`` (clamped to the E4M3 range), RNE -> 4 dwords."""
    q = [clamp_fp8(v * inv) if clamp else v * inv for v in vals]
    return [
        fp8_pack4(q[4 * m], q[4 * m + 1], q[4 * m + 2], q[4 * m + 3]) for m in range(4)
    ]


def fp8x4_scaled(a, b, c, d, dq):
    """Four f32 / ``dq`` (a power of two) -> four E4M3 in a dword: v_cvt_scalef32_pk_fp8_f32
    (divide, saturate, RNE in one; bit-identical to multiply + clamp + convert)."""
    ty = fx.Vector.make_type(2, fx.Int16)
    z = fx.Vector.filled(2, 0, fx.Int16)
    sc = as_ir_value(fx.Float32(dq))
    lo = rocdl.cvt_scalef32_pk_fp8_f32(
        ty,
        as_ir_value(z),
        as_ir_value(fx.Float32(a)),
        as_ir_value(fx.Float32(b)),
        sc,
        False,
    )
    hi = rocdl.cvt_scalef32_pk_fp8_f32(
        ty, lo, as_ir_value(fx.Float32(c)), as_ir_value(fx.Float32(d)), sc, True
    )
    return fx.Vector(hi).bitcast(fx.Int32)[0]


def amax32(vals):
    """|max| of the lane's 32 values, then over the 4 lanes of the same column (j = 0..3)."""
    m = abs(vals[0])
    for v in vals[1:]:
        m = fx.max(m, abs(v))
    return butterfly(m, (16, 32), fx.max)


def operand(lo, hi):
    """A lane's 8-dword MFMA operand from its two 16-byte halves (lo: K 16 j .., hi: 64 + 16 j ..)."""
    return fx.Vector.from_elements(
        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
    )


def fma(a, b, c):
    return fx.Float32(fmath.fma(fx.Float32(a), fx.Float32(b), fx.Float32(c)))


def row_sum_t(red, r, s, nw=WAVES):
    """Row r, column s of a 16x16 MFMA tile summed over the waves in wave order."""
    tot = fx.ptr_load(red + ((16 * (r // 4) + s) * 4 + r % 4))
    for w in range(1, nw):
        tot = tot + fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + s) * 4 + r % 4))
    return tot


def pin():
    """A scheduling barrier: LLVM may not move instructions across it (keeps the load issue order:
    loads complete in issue order, so a prefetch sunk below a wait is no prefetch)."""
    if const_expr(PIN):
        rocdl.sched_barrier(0)


def stamp(c, k):
    """Profiling builds: thread 0 records the 100 MHz clock as stamp k of its CTA."""
    if const_expr(c["prof"]):
        _stamp(c, k)


@traced
def _stamp(c, k):
    t = guard.clock()
    if c["tid"] == 0:
        lo = fx.Int32(t & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32(t >> 32)
        bo.buffer_store(
            fx.Vector.from_elements([lo, hi], fx.Int32),
            rsrc(c["args"]["stamps"]),
            c["bid"] * 16 + 2 * k,
        )


# ---------------------------------------------------------------- phase A: inverse RoPE + MXFP8 + wo_a
def a_loads(c, u, weights_only=False):
    """Issue unit u's loads for this wave: the positions and attn_o slices of every token tile
    first (they return first: loads complete in issue order), then the wo_a rows (MFMA rows
    0..7; lanes of rows 8..15 read nothing) and the scale word."""
    a, S, NT = c["args"], c["S"], c["NT"]
    lane, wave = c["lane"], c["wave"]
    s16 = lane % 16
    j = lane // 16
    g = u // (A_UNITS // G)
    ru = u % (A_UNITS // G)
    h = g * 8 + wave
    ld = {"pos": [], "x": [], "g": g, "ru": ru}
    for nt in range_constexpr(0 if weights_only else NT):
        r_pos = rsrc(a["pos"], S * 8)
        r_x = rsrc(a["x"], c["x_bytes"])
        t = s16 + 16 * nt
        valid = t < S
        tt = fx.min(t, S - 1)
        ld["pos"].append(
            fx.Int32(bo.buffer_load(r_pos, tt * 2, vec_width=1, dtype=T.i32))
        )
        steps = []
        for i in range_constexpr(4):
            base = tt * c["xs_w"] + h * (HEAD_DIM // 2) + 64 * i + 8 * j
            steps.append(
                [
                    fx.Vector(
                        bo.buffer_load(
                            r_x, base + off, vec_width=4, dtype=T.i32, mask=valid
                        )
                    )
                    for off in (0, 4, 32, 36)
                ]
            )
        ld["x"].append(steps)
    r_w = rsrc(a["woa"], WOA_BYTES)
    wok = s16 < A_ROWS
    row = g * R + ru * A_ROWS + fx.min(s16, A_ROWS - 1)
    ld["w"] = [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    row * (D // 4) + 128 * wave + 32 * i + 4 * j + off,
                    vec_width=4,
                    dtype=T.i32,
                    mask=wok,
                    cache_modifier=CM_W,
                )
            )
            for off in (0, 16)
        ]
        for i in range(4)
    ]
    # E8M0 bytes of the unit's 128-row block, K blocks 4 w .. 4 w + 3 (one dword)
    ld["ws"] = fx.Int32(
        bo.buffer_load(
            rsrc(a["woa_s"], WOA_S_BYTES),
            (g * (R // 128) + (ru * A_ROWS) // 128) * (D // 128 // 4) + wave,
            vec_width=1,
            dtype=T.i32,
        )
    )
    return ld


def a_loads_mx(c, u):
    """Prequantized input (``xq`` [S, 2, 4096] fp8 + ``xs`` [S, 2, 32] e8m0, the attention
    kernel's wo_a epilogue): this wave's B operands are two 16 B loads a step, its codes one
    dword for its 4 steps; then the wo_a rows as in ``a_loads``."""
    a, S, NT = c["args"], c["S"], c["NT"]
    lane, wave = c["lane"], c["wave"]
    s16 = lane % 16
    j = lane // 16
    g = u // (A_UNITS // G)
    ru = u % (A_UNITS // G)
    r_q = rsrc(a["x"], S * G * D)
    r_e = rsrc(a["xs"], S * G * (D // 128))
    ld = {"q": [], "e": [], "g": g, "ru": ru}
    for nt in range_constexpr(NT):
        t = s16 + 16 * nt
        valid = t < S
        tt = fx.min(t, S - 1)
        row = tt * (G * D // 4) + g * (D // 4) + 128 * wave + 4 * j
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
                    tt * (G * D // 128 // 4) + g * (D // 128 // 4) + wave,
                    vec_width=1,
                    dtype=T.i32,
                )
            )
        )
    wl = a_loads(c, u, weights_only=True)
    ld["w"], ld["ws"] = wl["w"], wl["ws"]
    return ld


def a_rope_loads(c, ld):
    """cos / sin of this lane's 8 rope pairs (step 3's high half: pairs 8 j ..) per token tile."""
    a = c["args"]
    j = c["lane"] // 16
    r_c = rsrc(a["cos"], c["cos_bytes"])
    r_s = rsrc(a["sin"], c["cos_bytes"])
    out = []
    for nt in range_constexpr(c["NT"]):
        p = ld["pos"][nt]
        off = p * (ROPE_HALF // 2) + 4 * j
        out.append(
            (
                fx.Vector(bo.buffer_load(r_c, off, vec_width=4, dtype=T.i32)),
                fx.Vector(bo.buffer_load(r_s, off, vec_width=4, dtype=T.i32)),
            )
        )
    return out


def a_quant_step(c, ld, cs, nt, i):
    """Step i of token tile nt: (rope on step 3's high half) + MXFP8 -> (8-dword B operand, code)."""
    v = ld["x"][nt][i]
    lo = f32x16(v[0], v[1])
    hi = f32x16(v[2], v[3])
    if const_expr(i == 3):
        cw, sw = cs[nt]
        for p in range_constexpr(8):
            cp = bf_lo(cw[p // 2]) if p % 2 == 0 else bf_hi(cw[p // 2])
            sp = bf_lo(sw[p // 2]) if p % 2 == 0 else bf_hi(sw[p // 2])
            e = hi[2 * p]
            o = hi[2 * p + 1]
            # aiter: {e, o} * {c, c} + {o, e} * {s, -s}, contracted
            hi[2 * p] = fma(e, cp, o * sp)
            hi[2 * p + 1] = fma(o, cp, -(e * sp))
    am = fx.max(amax32(lo + hi), fx.Float32(1e-8))
    code = code_ceil(am * fx.Float32(INV448))
    if const_expr(c["opts"]["qscaled"]):
        dq = (code << 23).bitcast(fx.Float32)
        vals = lo + hi
        words = [
            fp8x4_scaled(
                vals[4 * m], vals[4 * m + 1], vals[4 * m + 2], vals[4 * m + 3], dq
            )
            for m in range(8)
        ]
    else:
        inv = rcp_pow2(code)
        words = pack16(lo, inv) + pack16(hi, inv)
    return fx.Vector.from_elements(words, fx.Int32), code


def a_mfmas(c, ld, cs):
    """Inverse RoPE + MXFP8 of this wave's head (every token tile) and its 4 MFMAs a tile."""
    preq = c["opts"]["preq"]
    accs = []
    for nt in range_constexpr(c["NT"]):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        if const_expr(preq and c["inp"] != "mx"):
            bq = [a_quant_step(c, ld, cs, nt, i) for i in range(4)]
            pin()
        for i in range_constexpr(4):
            if const_expr(c["inp"] == "mx"):
                q = ld["q"][nt][i]
                bv, code = operand(q[0], q[1]), (ld["e"][nt] >> (8 * i)) & 0xFF
            else:
                bv, code = bq[i] if preq else a_quant_step(c, ld, cs, nt, i)
            w = ld["w"][i]
            sa = (ld["ws"] >> (8 * i)) & 0xFF
            acc = mfma_scaled(operand(w[0], w[1]), bv, acc, sa, code)
        accs.append(acc)
    return accs


@traced
def a_store(c, ld, accs, tagged):
    """The 8 heads' partial sums -> LDS -> summed in head order -> bf16 o rows (plain, or as
    tagged pairs)."""
    S, NT = c["S"], c["NT"]
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    for nt in range_constexpr(NT):
        fx.ptr_store(accs[nt], red + ((nt * WAVES + wave) * 64 + lane) * 4)
    gpu.barrier()
    g, ru = ld["g"], ld["ru"]
    hp = A_ROWS // 2  # row pairs a unit
    if tid < S * hp:
        t = tid // hp
        rp = tid % hp
        rr = red + (t // 16) * RED_WORDS
        v0 = row_sum_t(rr, 2 * rp, t % 16)
        v1 = row_sum_t(rr, 2 * rp + 1, t % 16)
        word = bf16_pair(v0, v1).bitcast(fx.Int32)
        pair = t * (KB // 2) + (g * R + ru * A_ROWS) // 2 + rp
        if const_expr(tagged):
            bo.buffer_store(
                fx.Vector.from_elements([word, c["tag"]], fx.Int32),
                rsrc(c["args"]["o"]),
                pair * 2,
                cache_modifier=CM_DEV,
            )
        else:
            bo.buffer_store(word, rsrc(c["args"]["o"]), pair)
    gpu.barrier()


# ---------------------------------------------------------------- phase B: per1x128 quant + wo_b
def b_w_loads(c, n, live=None):
    """Tile n's wo_b operands of this wave's K steps (lo / hi 1 KB halves) and block scales."""
    a = c["args"]
    lane, wave = c["lane"], c["wave"]
    nb = WOB_BYTES if live is None else live.select(fx.Int64(WOB_BYTES), fx.Int64(0))
    r_w = rsrc(a["wob"], nb)
    r_s = rsrc(a["wob_s"], WOB_S_BYTES)
    out = []
    for i in range_constexpr(B_STEPS):
        kb = B_STEPS * wave + i
        base = n * (16 * KB // 4) + kb * 512 + lane * 4
        lo = fx.Vector(
            bo.buffer_load(r_w, base, vec_width=4, dtype=T.i32, cache_modifier=CM_W)
        )
        hi = fx.Vector(
            bo.buffer_load(
                r_w, base + 256, vec_width=4, dtype=T.i32, cache_modifier=CM_W
            )
        )
        ws = fx.Float32(
            bo.buffer_load(
                r_s,
                (fx.min(n, B_TILES - 1) // 8) * (KB // 128) + kb,
                vec_width=1,
                dtype=T.f32,
            )
        )
        out.append((lo, hi, ws))
    return out


def b_x_offsets(c, nt, i):
    """(valid, word offset of the lo half) of this lane's o columns of K step i, token tile nt."""
    S = c["S"]
    lane, wave = c["lane"], c["wave"]
    t = lane % 16 + 16 * nt
    valid = t < S
    tt = fx.min(t, S - 1)
    kb = B_STEPS * wave + i
    return valid, tt * (KB // 2) + 64 * kb + 8 * (lane // 16)


def b_x_loads(c):
    """This wave's plain o columns (bf16) of every token tile and K step: [nt][i] -> 4 dwordx4."""
    r_o = rsrc(c["args"]["o"], c["S"] * KB * 2)
    out = []
    for nt in range_constexpr(c["NT"]):
        steps = []
        for i in range_constexpr(B_STEPS):
            valid, base = b_x_offsets(c, nt, i)
            steps.append(
                [
                    fx.Vector(
                        bo.buffer_load(
                            r_o, base + off, vec_width=4, dtype=T.i32, mask=valid
                        )
                    )
                    for off in (0, 4, 32, 36)
                ]
            )
        out.append(steps)
    return out


def b_x_tagged_flat(c):
    """Issue this wave's tagged o pair loads (device scope) as one flat Vector of words:
    [nt][i][half][4 dwordx4]."""
    r_o = rsrc(c["args"]["o"], c["S"] * KB * 4)
    words = []
    for nt in range_constexpr(c["NT"]):
        for i in range_constexpr(B_STEPS):
            valid, base = b_x_offsets(c, nt, i)
            for half in range_constexpr(2):
                for q in range_constexpr(4):
                    v = fx.Vector(
                        bo.buffer_load(
                            r_o,
                            2 * (base + 32 * half) + 4 * q,
                            vec_width=4,
                            dtype=T.i32,
                            mask=valid,
                            cache_modifier=CM_DEV,
                        )
                    )
                    # an invalid token reads zeros: give it the current tag
                    words += [
                        v[0],
                        valid.select(v[1], c["tag"]),
                        v[2],
                        valid.select(v[3], c["tag"]),
                    ]
    return fx.Vector.from_elements(words, fx.Int32)


def b_x_tagged(c):
    """Poll this wave's tagged o pairs until every tag is this launch's: [nt][i] -> (16 f32, 16 f32)."""
    tag = c["tag"]
    nw = c["NT"] * B_STEPS * 2 * 16

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, nw, 2):
            bad = bad | (v[e] != tag)
        return bad

    v = _spin(lambda: b_x_tagged_flat(c), pending)
    out = []
    k = 0
    for nt in range_constexpr(c["NT"]):
        steps = []
        for i in range_constexpr(B_STEPS):
            halves = []
            for half in range_constexpr(2):
                vals = []
                for q in range_constexpr(8):
                    w = fx.Int32(v[k + 2 * q])
                    vals += [bf_lo(w), bf_hi(w)]
                k += 16
                halves.append(vals)
            steps.append(halves)
        out.append(steps)
    return out


def b_quant(vals):
    """per1x128: 32 f32 of a lane (its group's other 96 in lanes j' != j) -> (8-dword operand,
    fp32 scale): amax floored 1e-10, scale = amax * fl(1/448), q = RNE(x * (1 / scale)) (|x / s|
    <= 448 (1 + 2^-22): no clamp needed)."""
    am = fx.max(amax32(vals), fx.Float32(1e-10))
    scale = am * fx.Float32(INV448)
    inv = div_rn(fx.Float32(1.0), scale, hw_rcp(scale))
    return fx.Vector.from_elements(
        pack16(vals[:16], inv, False) + pack16(vals[16:], inv, False), fx.Int32
    ), scale


def b_compute(c, xs, ws_tiles):
    """Every tile's accumulators over this wave's K steps: [tile][nt] -> f32x4."""
    NT = c["NT"]
    bvs = []
    for nt in range_constexpr(NT):
        row = []
        for i in range_constexpr(B_STEPS):
            lo, hi = xs[nt][i]
            row.append(b_quant(lo + hi))
        bvs.append(row)
    tots = []
    for wt in ws_tiles:
        per = []
        for nt in range_constexpr(NT):
            vals = [fx.Float32(0.0)] * 4
            for i in range_constexpr(B_STEPS):
                lo, hi, ws = wt[i]
                bv, xsc = bvs[nt][i]
                acc = mfma_scaled(
                    operand(lo, hi),
                    bv,
                    fx.Vector.filled(4, 0.0, fx.Float32),
                    fx.Int32(127),
                    fx.Int32(127),
                )
                f = xsc * ws
                vals = [fma(acc[e], f, vals[e]) for e in range(4)]
            per.append(fx.Vector.from_elements(vals, fx.Float32))
        tots.append(per)
    return tots


@traced
def b_store(c, tiles, lives, tots):
    """The waves' partial sums -> LDS -> summed in wave order -> bf16 partial rows."""
    S, NT = c["S"], c["NT"]
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    nt_tiles = len(tiles)
    for k in range_constexpr(nt_tiles):
        for nt in range_constexpr(NT):
            fx.ptr_store(
                tots[k][nt], red + (((k * NT + nt) * WAVES + wave) * 64 + lane) * 4
            )
    gpu.barrier()
    r_out = rsrc(c["args"]["out"])
    for k in range_constexpr(nt_tiles):
        live = tid < S * 8
        if const_expr(lives[k] is not None):
            live = live & lives[k]
        if live:
            t = tid // 8
            rp = tid % 8
            rr = red + (k * NT + t // 16) * RED_WORDS
            v0 = row_sum_t(rr, 2 * rp, t % 16)
            v1 = row_sum_t(rr, 2 * rp + 1, t % 16)
            bo.buffer_store(bf16_pair(v0, v1), r_out, t * (NB // 2) + tiles[k] * 8 + rp)


# ---------------------------------------------------------------- kernels
def _context(S, tid, bid, lds, args, prof, opts, inp="bf16"):
    NT = cdiv(S, 16)
    return {
        "S": S,
        "NT": NT,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": uniform(tid // 64),
        "red": lds.red.ptr,
        "args": args,
        "prof": prof,
        "opts": opts,
        "inp": inp,
        "xs_w": fx.Int32(args["xstride"]) // 2,
        "x_bytes": fx.Int32(args["xstride"]) * (2 * S),
        "cos_bytes": fx.Int32(args["cos_bytes"]),
    }


def _lds_struct(S, n_tiles):
    NT = cdiv(S, 16)
    words = max(NT, n_tiles * NT) * RED_WORDS

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, words, 16]

    return Lds


def build_split(S: int, prof: bool = None, inp: str = "bf16"):
    """Two launches: (phase A over 256 CTAs -> plain o; phase B over 224 CTAs -> partial)."""
    prof = PROF if prof is None else prof
    opts = _opts()
    keyed = (
        "dsv4_attn_back_split",
        S,
        CM_W,
        prof,
        inp,
        PIN,
        tuple(sorted(opts.items())),
        SOURCES,
    )
    LdsA = _lds_struct(S, 1)
    bt = opts["bt"]
    LdsB = _lds_struct(S, bt)

    @flyc.kernel(name=f"dsv4_attn_back_a_{inp}_s{S}", known_block_size=[THREADS, 1, 1])
    def k_a(
        x: Int64,
        xstride: Int64,
        pos: Int64,
        cos: Int64,
        sin: Int64,
        cos_bytes: Int64,
        woa: Int64,
        woa_s: Int64,
        o: Int64,
        stamps: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(LdsA).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        # inp "mx": x = xq, pos = xs (the prequantized operands)
        args = dict(
            x=x,
            xs=pos,
            xstride=xstride,
            pos=pos,
            cos=cos,
            sin=sin,
            cos_bytes=cos_bytes,
            woa=woa,
            woa_s=woa_s,
            o=o,
            stamps=stamps,
        )
        c = _context(S, tid, bid, lds, args, prof, opts, inp)
        stamp(c, 0)
        if const_expr(inp == "mx"):
            ld = a_loads_mx(c, bid)
            cs = None
        else:
            ld = a_loads(c, bid)
            pin()
            cs = a_rope_loads(c, ld)
        pin()
        accs = a_mfmas(c, ld, cs)
        stamp(c, 1)
        a_store(c, ld, accs, False)
        stamp(c, 2)

    @flyc.kernel(name=f"dsv4_attn_back_b_s{S}", known_block_size=[THREADS, 1, 1])
    def k_b(o: Int64, wob: Int64, wob_s: Int64, out: Int64, stamps: Int64):
        _ = keyed
        lds = fx.SharedAllocator().allocate(LdsB).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        args = dict(
            o=o, wob=wob, wob_s=wob_s, out=out, xstride=0, cos_bytes=0, stamps=stamps
        )
        c = _context(S, tid, bid, lds, args, prof, opts)
        stamp(c, 0)
        xs = b_x_loads(c)
        pin()
        tiles = [bt * bid + k for k in range(bt)]
        wts = [b_w_loads(c, n) for n in tiles]
        pin()
        xv = [[(f32x16(v[0], v[1]), f32x16(v[2], v[3])) for v in steps] for steps in xs]
        tots = b_compute(c, xv, wts)
        stamp(c, 4)
        b_store(c, tiles, [None] * bt, tots)
        stamp(c, 5)

    @flyc.jit
    def launch_a(
        x: Int64,
        xstride: Int64,
        pos: Int64,
        cos: Int64,
        sin: Int64,
        cos_bytes: Int64,
        woa: Int64,
        woa_s: Int64,
        o: Int64,
        stamps: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_a(x, xstride, pos, cos, sin, cos_bytes, woa, woa_s, o, stamps).launch(
            grid=(A_UNITS,), block=(THREADS,), stream=stream
        )

    @flyc.jit
    def launch_b(
        o: Int64,
        wob: Int64,
        wob_s: Int64,
        out: Int64,
        stamps: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_b(o, wob, wob_s, out, stamps).launch(
            grid=(B_TILES // bt,), block=(THREADS,), stream=stream
        )

    return launch_a, launch_b


def fused_tiles(bid):
    """(tiles, lives) of CTA ``bid``: CTAs 0..191 tiles 2 b, 2 b + 1; CTAs 192..255 tile 384 + b - 192."""
    two = bid < B_TWO
    first = two.select(2 * bid, B_TWO * 2 + (bid - B_TWO))
    return [first, fx.min(first + 1, B_TILES - 1)], [None, two]


def gptr(addr):
    return fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), addr)


def wait_units(c):
    """Lanes 0..31 of wave w poll the hint flags of A units 32 w .. 32 w + 31 (o columns 256 w ..,
    this wave's K steps) until each carries this launch's tag."""
    lane, wave, tag = c["lane"], c["wave"], c["tag"]
    mine = lane < UNITS_PER_WAVE
    r_f = rsrc(c["args"]["flags"], A_UNITS * 8)

    def load_all():
        v = fx.Vector(
            bo.buffer_load(
                r_f,
                (UNITS_PER_WAVE * wave + lane % UNITS_PER_WAVE) * 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        return fx.Vector.from_elements([v[0], mine.select(v[1], tag)], fx.Int32)

    _spin(load_all, lambda v: v[1] != tag)


@traced
def raise_flag(c, u):
    if c["tid"] == 0:
        bo.buffer_store(
            fx.Vector.from_elements([fx.Int32(1), c["tag"]], fx.Int32),
            rsrc(c["args"]["flags"]),
            u * 2,
            cache_modifier=CM_DEV,
        )


@traced
def run_fused(c):
    tid, bid = c["tid"], c["bid"]
    stamp(c, 0)
    # the launch tag: the arrival counter (one increment a CTA at its end, 256 a launch, never
    # reset) read before this CTA's own increment lies in [256 N, 256 N + 255] during launch N
    ctr_v = fx.Int32(
        bo.buffer_load(
            rsrc(c["args"]["ctr"]), 0, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
        )
    )
    tiles, lives = fused_tiles(bid)
    # positions, attn_o, wo_a; then (once the positions are in) cos / sin, then wo_b, so phase A
    # never waits for the wo_b stream (loads complete in issue order)
    if const_expr(c["inp"] == "mx"):
        ld = a_loads_mx(c, bid)
        cs = None
    else:
        ld = a_loads(c, bid)
        pin()
        cs = a_rope_loads(c, ld)
    pin()
    wts = [b_w_loads(c, tiles[k], lives[k]) for k in range(B_MAX_TILES)]
    pin()
    tg = (ctr_v >> 8) + 1
    c["tag"] = (tg == 0).select(fx.Int32(1), tg)
    accs = a_mfmas(c, ld, cs)
    stamp(c, 1)
    a_store(c, ld, accs, True)
    raise_flag(c, bid)
    stamp(c, 2)
    if const_expr(c["opts"]["hint"]):
        wait_units(c)
    stamp(c, 3)
    xv = b_x_tagged(c)
    tots = b_compute(c, xv, wts)
    stamp(c, 4)
    b_store(c, tiles, lives, tots)
    stamp(c, 5)
    if tid == 0:
        fx.llvm.atomic_add(gptr(c["args"]["ctr"]), fx.Int32(1), syncscope="agent")


def build_fused(S: int, prof: bool = None, inp: str = "bf16"):
    """One launch over 256 CTAs (phase A then phase B on every CTA, tagged o hand-off)."""
    prof = PROF if prof is None else prof
    opts = _opts()
    keyed = (
        "dsv4_attn_back_fused",
        S,
        CM_W,
        prof,
        inp,
        PIN,
        tuple(sorted(opts.items())),
        SOURCES,
    )
    Lds = _lds_struct(S, B_MAX_TILES)

    @flyc.kernel(name=f"dsv4_attn_back_f_{inp}_s{S}", known_block_size=[THREADS, 1, 1])
    def k_f(
        x: Int64,
        xstride: Int64,
        pos: Int64,
        cos: Int64,
        sin: Int64,
        cos_bytes: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        o: Int64,
        out: Int64,
        ctr: Int64,
        flags: Int64,
        epoch: Int64,
        stamps: Int64,
    ):
        _ = keyed
        with guard.scope(guard.Guard(epoch, stop=True)):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            args = dict(
                x=x,
                xs=pos,
                xstride=xstride,
                pos=pos,
                cos=cos,
                sin=sin,
                cos_bytes=cos_bytes,
                woa=woa,
                woa_s=woa_s,
                wob=wob,
                wob_s=wob_s,
                o=o,
                out=out,
                ctr=ctr,
                flags=flags,
                stamps=stamps,
            )
            c = _context(S, tid, bid, lds, args, prof, opts, inp)
            run_fused(c)

    @flyc.jit
    def launch(
        x: Int64,
        xstride: Int64,
        pos: Int64,
        cos: Int64,
        sin: Int64,
        cos_bytes: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        o: Int64,
        out: Int64,
        ctr: Int64,
        flags: Int64,
        epoch: Int64,
        stamps: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_f(
            x,
            xstride,
            pos,
            cos,
            sin,
            cos_bytes,
            woa,
            woa_s,
            wob,
            wob_s,
            o,
            out,
            ctr,
            flags,
            epoch,
            stamps,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- phase B + the TP8 sum in the same launch
# the two-shot sentinel all-reduce (``allreduce.py``, the stage API): wo_b CTA b holds the
# partial of columns 32 b .. 32 b + 31 (tiles 2 b, 2 b + 1) = the all-reduce's block b; its rows are pushed
# to the block's owner rank (b // 28) once summed over the waves, the owner's CTA b sums the 8
# ranks (rank order, f32, rounded once: the same bits on every rank) and all-gathers, and every
# rank's CTA b gathers its block -> ``attn_out`` [S, 7168] bf16 (what stock's all-reduce returns).
def wob_to_lds(c, tots):
    """(stage API) The waves' wo_b partial sums of this CTA's two tiles -> LDS; ends with a CTA barrier."""
    NT = c["NT"]
    lane, wave, red = c["lane"], c["wave"], c["red"]
    for k in range_constexpr(2):
        for nt in range_constexpr(NT):
            fx.ptr_store(
                tots[k][nt], red + (((k * NT + nt) * WAVES + wave) * 64 + lane) * 4
            )
    gpu.barrier()


def wob_oct(c, t, o):
    """(stage API, after ``wob_to_lds``) Oct o of row t of this CTA's 32 columns (32 b + 8 o ..): the 8
    waves summed in wave order, rounded to bf16 -> 4 Int32 words (= what the plain path stores to
    ``partial[t, 32 b + 8 o ..]``)."""
    NT = c["NT"]
    rr = c["red"] + ((o // 2) * NT + t // 16) * RED_WORDS
    words = []
    for e in range_constexpr(4):
        rp = 4 * (o % 2) + e
        v0 = row_sum_t(rr, 2 * rp, t % 16)
        v1 = row_sum_t(rr, 2 * rp + 1, t % 16)
        words.append(bf16_pair(v0, v1).bitcast(fx.Int32))
    return words


def wob_stage(c, b):
    """(stage API) CTA b's wo_b work: o columns of every row (this wave's K steps), the wo_b rows of
    tiles 2 b, 2 b + 1, per1x128 quant + MFMAs, wave sums -> LDS. Afterwards ``wob_oct(c, t, o)`` gives
    the CTA's partial octs (the all-reduce's block b = the same 32 columns). ``c``: as ``_context`` builds it
    (S, NT, tid, lane, wave, red = LDS f32 of 2 NT RED_WORDS, args with o / wob / wob_s, opts, prof, bid)."""
    xs = b_x_loads(c)
    pin()
    wts = [b_w_loads(c, n) for n in (2 * b, 2 * b + 1)]
    pin()
    xv = [[(f32x16(v[0], v[1]), f32x16(v[2], v[3])) for v in steps] for steps in xs]
    tots = b_compute(c, xv, wts)
    wob_to_lds(c, tots)


@traced
def b_ar(c):
    """After ``wob_stage``: push the CTA's block (the two-shot sentinel), owner sum, gather -> attn_out."""
    from . import allreduce as AR

    S, tid, bid = c["S"], c["tid"], c["bid"]
    if tid < 4 * S:
        AR.rs_push_oct(c, bid, tid // 4, tid % 4, wob_oct(c, tid // 4, tid % 4))
    if bid // AR.SCHUNKS == c["rank"]:
        if tid < 4 * S:
            AR.owner_reduce_oct(c, bid, tid // 4, tid % 4)
    if tid < 4 * S:
        t2 = tid // 4
        o2 = tid % 4
        got = AR.gather_oct(c, bid, t2, o2)
        bo.buffer_store(
            fx.Vector.from_elements(got, fx.Int32),
            rsrc(c["args"]["out"]),
            t2 * (NB // 2) + 16 * bid + 4 * o2,
        )


@traced
def bar_work(c, sym, peers, rank, ep, half, sent_off):
    from . import allreduce as AR

    AR.bind(c, sym, peers, rank, ep, half, sent_off)
    stamp(c, 0)
    wob_stage(c, c["bid"])
    stamp(c, 4)
    b_ar(c)
    stamp(c, 5)


@traced
def epoch_end_dev(c, epoch, ep):
    """``common.epoch.epoch_end`` whose epoch store is device scope (sc1), as the next launch reads it."""
    from sgl_amd_mono.common.epoch import EPOCH_MARKS, spin_until

    if c["bid"] == 0:
        tid = c["tid"]
        if tid < BLOCKS:
            r = rsrc(epoch)

            def load_mark():
                return fx.Int32(
                    bo.buffer_load(
                        r,
                        EPOCH_MARKS + tid,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )

            _ = spin_until(load_mark, lambda v: v != ep + 1)
        gpu.barrier()
        if tid == 0:
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)


def _lds_struct_ep(S, n_tiles):
    """``_lds_struct`` + one word for the launch epoch."""
    NT = cdiv(S, 16)
    words = max(NT, n_tiles * NT) * RED_WORDS

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, words, 16]
        ep: fx.Array[fx.Int32, 4, 16]

    return Lds


def build_bar(S: int, half: int, sent_off: int, flags_offset: int, prof: bool = None):
    """Phase B + the TP8 sum (one launch of 256 CTAs: 224 wo_b / sum CTAs, all 256 mark the epoch)."""
    from sgl_amd_mono.common.epoch import epoch_begin

    from . import rank_epoch as XE

    prof = PROF if prof is None else prof
    opts = _opts()
    keyed = (
        "dsv4_attn_back_bar",
        S,
        CM_W,
        prof,
        PIN,
        half,
        sent_off,
        flags_offset,
        tuple(sorted(opts.items())),
        SOURCES,
    )
    Lds = _lds_struct_ep(S, 2)

    @flyc.kernel(name=f"dsv4_attn_back_bar_s{S}", known_block_size=[THREADS, 1, 1])
    def k_bar(
        o: Int64,
        wob: Int64,
        wob_s: Int64,
        out: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stamps: Int64,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=8,
                flags_offset=flags_offset,
            )
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)

            # the epoch (the previous launch's CTA 0 moved it on) read device-coherent (sc1):
            # thread 0 reads it once and writes the CTA's mark, every wave takes it from LDS after a CTA barrier
            def load_ep():
                return fx.Int32(
                    bo.buffer_load(
                        rsrc(epoch), 0, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                    )
                )

            ep = XE.read_epoch(
                load_ep,
                tid,
                lds.ep.ptr,
                on_read=lambda v: epoch_begin({"bid": bid, "tid": tid}, epoch, v),
            )
            args = dict(
                o=o,
                wob=wob,
                wob_s=wob_s,
                out=out,
                xstride=0,
                cos_bytes=0,
                stamps=stamps,
            )
            c = _context(S, tid, bid, lds, args, prof, opts)
            if bid < SPLIT_B_CTAS:
                bar_work(c, sym, peers, rank, ep, half, sent_off)
            epoch_end_dev({"bid": bid, "tid": tid}, epoch, ep)

    @flyc.jit
    def launch(
        o: Int64,
        wob: Int64,
        wob_s: Int64,
        out: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stamps: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_bar(o, wob, wob_s, out, sym, peers, rank, epoch, stamps).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


# ---------------------------------------------------------------- host side
STATE = {
    "woa": "self_attn.wo_a.weight",
    "woa_s": "self_attn.wo_a.weight_scale_inv",
    "wob": "self_attn.wo_b.weight",
    "wob_s": "self_attn.wo_b.weight_scale_inv",
    "cos": "self_attn.cos_cache",
    "sin": "self_attn.sin_cache",
}
WANT = {
    "woa": ((G * R, D), 1),
    "woa_s": ((G, R // 128, D // 128), 1),
    "wob": ((NB, KB), 1),
    "wob_s": ((NB // 128, KB // 128), 4),
}


class Handle:
    """One layer's tensors as the launches read them (SGLang's own, no copies: extra_bytes 0)."""

    extra_bytes = 0

    def __init__(self, t: dict):
        self.t = t


class AttnBack:
    """``attn_back`` for one LayerKey: ``prepare`` once a layer, ``run`` once a step (graph safe).

    ins: ``attn_o`` [S,16,512] bf16 (heads and dims contiguous; any token stride),
    ``positions`` (or ``in.positions``) [S] int64. outs: ``partial`` [S,7168] bf16 (a buffer
    of this object, overwritten by the next run)."""

    def __init__(self, key, mode=None):
        self.S = int(
            key.rows if hasattr(key, "rows") else key["batch"] * key.get("tokens", 7)
        )
        if not 1 <= self.S <= 32:
            raise ValueError(f"attn_back: {self.S} rows")
        self.mode = mode or "split"
        if self.mode not in ("split", "fused"):
            raise ValueError(f"attn_back mode {self.mode}")
        self._k = {}
        self.kernels("bf16")
        self._bufs = {}
        self.tp = None

    def attach_tp(self, rank: int, tp: int, group, device, deadline_s: float = 20.0):
        """TP8 sum in phase B's launch (``run`` then returns ``attn_out``, the 8 ranks' sum): every
        rank calls this once, in the same order (``group``: a CPU / gloo group of the ranks)."""
        import random

        import torch.distributed as dist

        from sgl_amd_mono.common.epoch import EPOCH_MARKS

        from . import allreduce as AR

        assert tp == 8 and self.mode == "split", (tp, self.mode)
        device = torch.device(device)
        sp = AR.SentinelPeers(device, rank, tp, group, smax=self.S)
        ep = torch.zeros(
            -(-(EPOCH_MARKS + BLOCKS) // 64) * 64, dtype=torch.int32, device=device
        )
        e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
        dist.broadcast_object_list(e0, src=dist.get_global_rank(group, 0), group=group)
        ep[0] = e0[0]
        ticks = guard.deadline_ticks(deadline_s)
        lo = ticks & 0xFFFFFFFF
        ep[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        ep[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.tp = {
            "rank": rank,
            "sp": sp,
            "epoch": ep,
            "attn_out": torch.empty(self.S, NB, dtype=torch.bfloat16, device=device),
            "k": None,
        }
        return self.tp

    def bar_kernel(self, precompile=False):
        """Phase B + sum's launch; ``precompile``: compile only (FlyDSL compile-only for one call), so
        no rank's first waiting launch races a peer that is still compiling."""
        tpi = self.tp
        if tpi["k"] is None:
            sp = tpi["sp"]
            tpi["k"] = build_bar(self.S, sp.half, sp.sent_off, sp.flags_offset)
        if precompile:
            from sgl_amd_mono.common.precompile import compile_only

            compile_only(tpi["k"])
        return tpi["k"]

    def kernels(self, inp):
        """The launches for an input mode: ``bf16`` (attn_o + positions) or ``mx`` (xq + xs)."""
        if inp not in self._k:
            if self.mode == "split":
                self._k[inp] = build_split(self.S, inp=inp)
            else:
                self._k[inp] = (build_fused(self.S, inp=inp),)
        return self._k[inp]

    def bufs(self, device):
        b = self._bufs.get(device)
        if b is None:
            ep = torch.zeros(64, dtype=torch.int32, device=device)
            ticks = guard.deadline_ticks(5.0)
            lo = ticks & 0xFFFFFFFF
            ep[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
            ep[guard.GUARD_DEADLINE + 1] = ticks >> 32
            b = {
                # o rows: plain bf16 [S, 2048] (split) or (bf16 pair, tag) pairs [S, 1024, 2] (fused)
                "o": torch.zeros(self.S * KB * 2, dtype=torch.int32, device=device),
                "out": torch.empty(self.S, NB, dtype=torch.bfloat16, device=device),
                "ctr": torch.zeros(64, dtype=torch.int32, device=device),
                "flags": torch.zeros(A_UNITS * 2, dtype=torch.int32, device=device),
                "epoch": ep,
                "stamps": torch.zeros(
                    2 * STAMP_WORDS, dtype=torch.int32, device=device
                ),
            }
            self._bufs[device] = b
        return b

    def prepare(self, state: dict, meta: dict | None = None) -> Handle:
        t = {}
        for k, name in STATE.items():
            if name in state:
                t[k] = state[name]
            elif k in ("cos", "sin"):
                # only the bf16 input mode needs the rope tables (= bf16(freqs_cis.real / imag), what
                # _freqs_cis_to_cos_sin hands aiter); the latest SGLang's mx path has none to give
                t[k] = None
            else:
                raise KeyError(f"attn_back: state has no {name}")
        for k, (shape, isz) in WANT.items():
            x = t[k]
            if (
                tuple(x.shape) != shape
                or x.element_size() != isz
                or not x.is_contiguous()
                or not x.is_cuda
            ):
                raise RuntimeError(
                    f"attn_back {k}: {tuple(x.shape)} {x.dtype}, want {shape} x {isz} B contiguous"
                )
        if t["wob_s"].dtype != torch.float32:
            raise RuntimeError(f"attn_back wob_s: {t['wob_s'].dtype}, want float32")
        for k in ("cos", "sin"):
            x = t[k]
            if x is not None and (
                x.dtype != torch.bfloat16
                or x.shape[-1] != ROPE_HALF
                or not x.is_contiguous()
            ):
                raise RuntimeError(f"attn_back {k}: {tuple(x.shape)} {x.dtype}")
        self.bufs(t["woa"].device)
        return Handle(t)

    def run(self, stage: str, h: Handle, ins: dict, pools: dict | None = None) -> dict:
        S = self.S
        x = ins.get("attn_o")
        if x is None:
            # prequantized (the attention kernel's wo_a epilogue): xq [S, 2, 4096] fp8, xs [S, 2, 32] e8m0
            inp = "mx"
            x, pos = ins["xq"], ins["xs"]
            if x.numel() != S * G * D or x.element_size() != 1 or not x.is_contiguous():
                raise ValueError(f"attn_back: xq {tuple(x.shape)} {x.dtype}")
            if (
                pos.numel() != S * G * (D // 128)
                or pos.element_size() != 1
                or not pos.is_contiguous()
            ):
                raise ValueError(f"attn_back: xs {tuple(pos.shape)} {pos.dtype}")
            xstride = 0
        else:
            inp = "bf16"
            pos = ins.get("positions")
            if pos is None:
                pos = ins["in.positions"]
            if (
                tuple(x.shape) != (S, HEADS, HEAD_DIM)
                or x.dtype != torch.bfloat16
                or x.stride(2) != 1
                or x.stride(1) != HEAD_DIM
            ):
                raise ValueError(
                    f"attn_back: attn_o {tuple(x.shape)} {x.dtype} {x.stride()}"
                )
            if pos.dtype != torch.int64 or pos.numel() != S or not pos.is_contiguous():
                raise ValueError(f"attn_back: positions {tuple(pos.shape)} {pos.dtype}")
            xstride = x.stride(0)
        ks = self.kernels(inp)
        b = self.bufs(x.device)
        t = h.t
        stream = torch.cuda.current_stream()
        if inp == "bf16" and t["cos"] is None:
            raise RuntimeError(
                "attn_back: attn_o given but the layer has no rope tables (cos_cache / freqs_cis)"
            )
        cos_ptr = t["cos"].data_ptr() if t["cos"] is not None else 0
        sin_ptr = t["sin"].data_ptr() if t["sin"] is not None else 0
        cos_bytes = t["cos"].numel() * 2 if t["cos"] is not None else 0
        st = b["stamps"].data_ptr()
        if self.mode == "split" and self.tp is not None and not ins.get("_no_sum"):
            # phase A, then phase B + the TP8 sum (attn_out = the 8 ranks' sum, every rank the same bits)
            tpi = self.tp
            sp = tpi["sp"]
            ks[0](
                x.data_ptr(),
                xstride,
                pos.data_ptr(),
                cos_ptr,
                sin_ptr,
                cos_bytes,
                t["woa"].data_ptr(),
                t["woa_s"].data_ptr(),
                b["o"].data_ptr(),
                st,
                stream=stream,
            )
            self.bar_kernel()(
                b["o"].data_ptr(),
                t["wob"].data_ptr(),
                t["wob_s"].data_ptr(),
                tpi["attn_out"].data_ptr(),
                sp.sym,
                sp.peers,
                tpi["rank"],
                tpi["epoch"].data_ptr(),
                st + 4 * STAMP_WORDS,
                stream=stream,
            )
            return {"attn_out": tpi["attn_out"]}
        if self.mode == "split":
            ks[0](
                x.data_ptr(),
                xstride,
                pos.data_ptr(),
                cos_ptr,
                sin_ptr,
                cos_bytes,
                t["woa"].data_ptr(),
                t["woa_s"].data_ptr(),
                b["o"].data_ptr(),
                st,
                stream=stream,
            )
            ks[1](
                b["o"].data_ptr(),
                t["wob"].data_ptr(),
                t["wob_s"].data_ptr(),
                b["out"].data_ptr(),
                st + 4 * STAMP_WORDS,
                stream=stream,
            )
        else:
            ks[0](
                x.data_ptr(),
                xstride,
                pos.data_ptr(),
                cos_ptr,
                sin_ptr,
                cos_bytes,
                t["woa"].data_ptr(),
                t["woa_s"].data_ptr(),
                t["wob"].data_ptr(),
                t["wob_s"].data_ptr(),
                b["o"].data_ptr(),
                b["out"].data_ptr(),
                b["ctr"].data_ptr(),
                b["flags"].data_ptr(),
                b["epoch"].data_ptr(),
                st,
                stream=stream,
            )
        return {"partial": b["out"]}

    def stamps_us(self, device):
        """Profiling builds: per launch region (A / fused, B) [CTA][8] µs after the earliest start."""
        w = self.bufs(device)["stamps"].view(2, STAMP_CTAS, 8, 2).to(torch.int64).cpu()
        t = (w[..., 0] & 0xFFFFFFFF) | (w[..., 1] << 32)
        out = []
        for r in range(2):
            tr = t[r]
            live = tr[:, 0] > 0
            if not bool(live.any()):
                out.append(None)
                continue
            base = tr[live, 0].min()
            us = (tr - base).double() * 1e6 / guard.CLOCK_HZ
            us[tr == 0] = float("nan")
            out.append(us)
        return out

    def o_plain(self, device):
        """Debug: the split mode's o [S, 2048] bf16 of the last run."""
        return (
            self.bufs(device)["o"][: self.S * KB // 2]
            .view(torch.bfloat16)
            .view(self.S, KB)
        )

    def o_tagged(self, device):
        """Debug: the fused mode's o [S, 2048] bf16 and tags of the last run."""
        w = self.bufs(device)["o"][: self.S * KB].view(self.S, KB // 2, 2)
        return w[..., 0].contiguous().view(torch.bfloat16).view(self.S, KB), w[..., 1]


def build(key):
    return AttnBack(key)
