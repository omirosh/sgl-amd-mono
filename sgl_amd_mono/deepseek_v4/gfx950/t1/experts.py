# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1, 7 rows): one TP8 rank's MoE experts of a DeepSeek-V4-Pro layer.

A8W4 as SGLang's stock path runs it (aiter ``fused_moe``, per_1x32, gate / up
interleaved): MXFP8 rows, MXFP4 weights, SwiGLU with limit 10, the intermediate
requantized to MXFP8, and each pick's down output weighted, rounded to bf16 and
summed in top-k order. Each row picks 6 routed experts and the fused shared
expert (id 384), so a step has 49 picks over at most 43 experts.

Two launches, both fixed grids (graph safe):

- ``ug``: every CTA quantizes the 7 rows into LDS, every wave dedups the 49
  picks itself (``wave_route``); task (slot u, 32-column group G) runs the
  gate / up tiles of the group over all 7 rows (the rows are the MFMA's N),
  then SwiGLU and the MXFP8 requant into ``mid`` / ``mids``.
- ``down``: CTA b owns output columns 32 b .. 32 b + 31; its waves take the
  slots in turn and park each pick's weighted bf16 contribution in LDS, then
  the CTA sums them in top-k order.

An expert's weights are read once a step however many rows picked it.
"""

import hashlib

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.mx import (
    FP4,
    FP8,
    FP8_MAX,
    clamp_fp8,
    code_ceil,
    mfma_scaled,
    rcp_pow2,
)
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    hw_exp2,
    hw_rcp,
    lane_gather,
    popcount,
    rsrc,
    uniform,
)

try:  # FlyDSL 0.3: helpers with traced control flow go through common.ops.traced
    from sgl_amd_mono.common.ops import traced

    _OLD_STACK = True
except (
    ImportError
):  # FlyDSL 0.5 (the latest common): a jit function inlines as a helper
    traced = flyc.jit
    _OLD_STACK = False

# The stage-1 output's MXFP8 rule, as the stock 7-row path quantizes it:
# "bf16" (latest aiter, mxfp4_gemm1 fp8out: the activation rounded to bf16, then the
# ceil(amax / 448) scale) or "f32" (the 10-19 image's FlyDSL stage 1: f32 values,
# exponent rounded at mantissa 1.5, minus 8). Default: the stack this runs on.
S1_QUANT = "f32" if _OLD_STACK else "bf16"
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources

_STREAM = fx.Stream(None)

# the weights' cache policy: nontemporal
CM_W = CM_NT

# ---------------------------------------------------------------- shapes
HIDDEN = 7168
INTER = 384  # a routed (and the fused shared) expert's intermediate on a TP8 rank
# t1: one request's DSpark verify rows (7); a second instance of this module (``t1.experts_for``)
# builds another row count (the draft's 6) with ``_ROWS`` set before it runs. Every kernel
# key carries SOURCES, which carries the row count.
ROWS = int(globals().get("_ROWS", 7))
assert 1 <= ROWS <= 16, ROWS  # the rows are one MFMA N tile
TOPK = 7  # 6 routed + the fused shared expert
PICKS = ROWS * TOPK  # 49
# picks a lane: pick p sits in lane p % 64 of register p // 64 (1 up to 9 rows, 2 up to 18)
NH = -(-PICKS // 64)
EXPERTS = 385
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634

KS1 = HIDDEN // 128  # ug K steps (56)
KS2 = INTER // 128  # down K steps (3)
GROUPS = INTER // 32  # MXFP8 groups of a pick's intermediate: an ug task each (12)
UG_KQ = 4  # an ug task's K quarters (two waves each: gate / up tile pair 0 and 1)
UG_STEPS = KS1 // UG_KQ  # 14

# bytes / words of SGLang's loaded layouts (aiter (16, 16) shuffle, gate / up interleaved)
W13_E = 2 * INTER * HIDDEN // 2  # an expert's w13 bytes
W13_RG_WORDS = 16 * HIDDEN // 2 // 4  # a 16-row group's words
W13S_E = 2 * INTER * HIDDEN // 32  # an expert's w13 scale bytes
W13S_K1 = HIDDEN // 256  # 8-group scale blocks of a w13 row (28)
W2_E = HIDDEN * INTER // 2
W2_RG_WORDS = 16 * INTER // 2 // 4  # 768
W2S_COLS = 16  # w2 scale columns: 12 padded to 8
W2S_E = HIDDEN * W2S_COLS
W2S_K1 = W2S_COLS // 8  # 2

# LDS rows (words), padded 16 B against bank conflicts in the MFMA B reads
XROW = HIDDEN // 4 + 4
SROW = HIDDEN // 32 + 4
X_GROUPS = ROWS * HIDDEN // 32  # 1568
MID_ROW = INTER // 4  # a pick row's MXFP8 intermediate words (96)
DOWN_CTAS = HIDDEN // 32  # 224: 32 output columns (two 16-row tiles) a CTA

# scratch: the MXFP8 intermediate of every (slot, row) and its codes (a word each)
MID_BYTES = PICKS * ROWS * INTER
MIDS_BYTES = PICKS * ROWS * GROUPS * 4


SOURCES = kernel_sources(__name__)


def _launch_symbol(stem: str, keyed) -> str:
    """The kernel symbol of a launch built from ``keyed`` (profilers demangle it to
    ``aiter::<stem>_s<rows>_<digest>``): its rows and a digest of all it is built from."""
    name = f"{stem}_s{ROWS}_{hashlib.sha256(repr(keyed).encode()).hexdigest()[:8]}"
    return f"_ZN5aiter{len(name)}{name}E"


# ---------------------------------------------------------------- routing
def route_ids(ids, lane):
    """Issue the load of lane's pick (lane i < 49: pick i = row i / 7, column i % 7); with
    more than 64 picks a list, register h holding pick lane + 64 h."""
    if NH == 1:
        return fx.Int32(
            bo.buffer_load(rsrc(ids), fx.min(lane, PICKS - 1), vec_width=1, dtype=T.i32)
        )
    return [
        fx.Int32(
            bo.buffer_load(
                rsrc(ids), fx.min(lane + 64 * h, PICKS - 1), vec_width=1, dtype=T.i32
            )
        )
        for h in range(NH)
    ]


def lds_picks(ptr, lane, conv=fx.Int32):
    """Lane's pick(s) from an LDS table [pick] (one value, or a list as ``route_ids``)."""
    if NH == 1:
        return conv(fx.ptr_load(ptr + fx.min(lane, PICKS - 1)))
    return [
        conv(fx.ptr_load(ptr + fx.min(lane + 64 * h, PICKS - 1))) for h in range(NH)
    ]


def pick_ballots(slot, u, lane):
    """The picks of slot u as a ballot (a list of NH ballots, register h = picks 64 h ..)."""
    if NH == 1:
        return ballot((lane < PICKS) & (slot == u))
    return [ballot(((lane + 64 * h) < PICKS) & (slot[h] == u)) for h in range(NH)]


def row_bits(pm, jr):
    """Row jr's 7 pick bits (column k = bit k) of ``pick_ballots``."""
    sh = jr * TOPK
    if NH == 1:
        return fx.Int32((pm >> fx.Int64(sh)) & fx.Int64(0x7F))
    lo = (sh < 64).select(pm[0] >> fx.Int64(fx.min(sh, 63)), fx.Int64(0))
    hi_r = pm[1] >> fx.Int64(fx.max(sh - 64, 0))
    hi_l = pm[1] << fx.Int64(fx.min(fx.max(64 - sh, 0), 63))
    hi = (sh >= 64).select(hi_r, (sh > 64 - TOPK).select(hi_l, fx.Int64(0)))
    return fx.Int32((lo | hi) & fx.Int64(0x7F))


def gather_pick(vals, p):
    """Pick p's value of a per-pick register (``route_ids`` form), any lane asking."""
    if NH == 1:
        return lane_gather(vals, p)
    a = lane_gather(vals[0], fx.min(p, 63))
    b = lane_gather(vals[1], fx.min(fx.max(p - 64, 0), 63))
    return (p < 64).select(a, b)


def wave_route(ids, lane, eid=None):
    """A wave's dedup of the 49 picks (``eid``: ``route_ids``, already issued).

    Returns (lane's expert, the slot of its expert, whether lane is the expert's
    first pick, slot count); slots number the experts in first-pick order."""
    if eid is None:
        eid = route_ids(ids, lane)
    firstj = fx.Int32(PICKS)
    for j in range_constexpr(PICKS):
        ej = fx.Int32(rocdl.readlane(T.i32, eid.ir_value(), fx.Int32(j).ir_value()))
        firstj = fx.Int32(((ej == eid) & (firstj == PICKS)).select(fx.Int32(j), firstj))
    first = (lane < PICKS) & (firstj == lane)
    fmask = ballot(first)
    slot = popcount(fmask & ((fx.Int64(1) << fx.Int64(firstj)) - 1))
    return eid, slot, first, uniform(popcount(fmask))


RT_WORDS = 448  # the route table: an expert's first pick (385 experts, 7 x 64 rounded)


@traced
def route_lds(eid, tid, lane, tab):
    """``wave_route`` through an LDS table (CTA-wide, one barrier): every thread
    clears an entry, then each wave's lanes take an atomic min of their pick index
    at their expert's entry (the same min in every wave), and read it back."""
    fx.ptr_store(fx.Int32(PICKS), tab + fx.min(tid, RT_WORDS - 1))
    gpu.barrier()
    if const_expr(NH == 1):
        valid = lane < PICKS
        at = tab + fx.min(eid, EXPERTS - 1)
        if valid:
            fx.llvm.atomic_min(at, fx.Int32(lane), syncscope="workgroup")
        firstj = fx.Int32(fx.ptr_load(at))
        first = valid & (firstj == lane)
        fmask = ballot(first)
        slot = popcount(fmask & ((fx.Int64(1) << fx.Int64(firstj)) - 1))
        n_u = uniform(popcount(fmask))
    else:
        ats = [tab + fx.min(eid[h], EXPERTS - 1) for h in range(NH)]
        for h in range_constexpr(NH):
            if (lane + 64 * h) < PICKS:
                fx.llvm.atomic_min(
                    ats[h], fx.Int32(lane + 64 * h), syncscope="workgroup"
                )
        fjs = [fx.Int32(fx.ptr_load(ats[h])) for h in range(NH)]
        first = [
            ((lane + 64 * h) < PICKS) & (fjs[h] == lane + 64 * h) for h in range(NH)
        ]
        fm = [ballot(first[h]) for h in range(NH)]
        cnt0 = popcount(fm[0])
        slot = []
        for h in range_constexpr(NH):
            f = fjs[h]
            s_lo = popcount(fm[0] & ((fx.Int64(1) << fx.Int64(fx.min(f, 63))) - 1))
            s_hi = cnt0 + popcount(
                fm[1] & ((fx.Int64(1) << fx.Int64(fx.min(fx.max(f - 64, 0), 63))) - 1)
            )
            slot.append(fx.Int32((f < 64).select(s_lo, s_hi)))
        n_u = uniform(cnt0 + popcount(fm[1]))
    return eid, slot, first, n_u


def slot_expert(eid, slot, first, u):
    """Slot u's expert (u < slot count), wave-uniform."""
    if NH == 1:
        b = ballot(first & (slot == u))
        at = uniform(fx.Int32(fmath.cttz(b)))
        return uniform(fx.Int32(rocdl.readlane(T.i32, eid.ir_value(), at.ir_value())))
    b0 = ballot(first[0] & (slot[0] == u))
    b1 = ballot(first[1] & (slot[1] == u))
    use0 = b0 != fx.Int64(0)
    at = uniform(
        fx.Int32(use0.select(fx.Int32(fmath.cttz(b0)), fx.Int32(fmath.cttz(b1))))
    )
    e0 = fx.Int32(rocdl.readlane(T.i32, eid[0].ir_value(), at.ir_value()))
    e1 = fx.Int32(rocdl.readlane(T.i32, eid[1].ir_value(), at.ir_value()))
    return uniform(fx.Int32(use0.select(e0, e1)))


def fp8_operand(halves):
    """A lane's MXFP8 MFMA operand of a K step from its two 16-byte halves."""
    return fx.Vector.from_elements(
        [fx.Vector(h).bitcast(fx.Int32)[d] for h in halves for d in range(4)],
        fx.Int32,
    )


# ---------------------------------------------------------------- ug
def x_loads(x, tid):
    """Issue the loads of this thread's x groups (32 bf16 each, up to 4 groups)."""
    rx = rsrc(x)
    out = []
    for it in range_constexpr(-(-X_GROUPS // THREADS)):
        g = fx.min(tid + THREADS * it, X_GROUPS - 1)
        row = g // (HIDDEN // 32)
        col = g % (HIDDEN // 32)
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        rx,
                        row * (HIDDEN // 2) + col * 16 + 4 * q,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for q in range(4)
            ]
        )
    return out


@traced
def x_quant_store(xw, tid, x8l, xsl):
    """The loaded x groups as MXFP8 into LDS (stage-1 input quant: amax floored
    1e-10, ceil code, RNE)."""
    for it in range_constexpr(len(xw)):
        gi = tid + THREADS * it
        g = fx.min(gi, X_GROUPS - 1)
        row = g // (HIDDEN // 32)
        col = g % (HIDDEN // 32)
        words = xw[it]
        v = [
            (bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2])
            for i in range(32)
        ]
        amax = abs(v[0])
        for y in v[1:]:
            amax = fx.max(amax, abs(y))
        code = code_ceil(fx.max(amax, fx.Float32(1e-10)) * fx.Float32(1.0 / FP8_MAX))
        inv = rcp_pow2(code)
        q8 = [
            fp8_pack4(*[clamp_fp8(v[4 * m + i] * inv) for i in range(4)])
            for m in range(8)
        ]
        if gi < X_GROUPS:
            fx.ptr_store(
                fx.Vector.from_elements(q8[:4], fx.Int32), x8l + (row * XROW + col * 8)
            )
            fx.ptr_store(
                fx.Vector.from_elements(q8[4:], fx.Int32),
                x8l + (row * XROW + col * 8 + 4),
            )
            fx.ptr_store(fx.Int32(code), xsl + (row * SROW + col))


def quant_x(x, tid, x8l, xsl):
    """The 7 rows as MXFP8 into LDS."""
    x_quant_store(x_loads(x, tid), tid, x8l, xsl)


def ug_gemm(c, e, grp):
    """This wave's share of ug task (expert e, group grp): gate / up tile pair h of
    the group over K quarter kq, all 7 rows -> two 16x16 accumulators."""
    lane, wave = c["lane"], c["wave"]
    h = wave % 2
    kq = wave // 2
    n1 = 2 * grp + h  # the 16 intermediate columns of the pair
    st0 = kq * UG_STEPS
    r_w = rsrc(c["w13"] + fx.Int64(e) * W13_E)
    r_s = rsrc(c["w13s"] + fx.Int64(e) * W13S_E)
    avs = [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (2 * n1 + gu) * W13_RG_WORDS + (st0 + i) * 256 + lane * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
            for i in range(UG_STEPS)
        ]
        for gu in range(2)
    ]
    # a word a lane holds (gate, up) x (even, odd step) of two K steps
    svs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                (n1 * W13S_K1 + kq * (UG_STEPS // 2) + p) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for p in range(UG_STEPS // 2)
    ]
    x8l, xsl = c["x8l"], c["xsl"]
    j4 = lane // 16
    jr = fx.min(lane % 16, ROWS - 1)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for i in range_constexpr(UG_STEPS):
        st = st0 + i
        halves = [
            fx.ptr_load(
                x8l + (jr * XROW + st * 32 + 16 * hh + j4 * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            for hh in range(2)
        ]
        bv = fp8_operand(halves)
        sb = fx.ptr_load(xsl + (jr * SROW + st * 4 + j4))
        for gu in range_constexpr(2):
            sa = (svs[i // 2] >> (8 * ((i % 2) * 2 + gu))) & 0xFF
            accs[gu] = mfma_scaled(avs[gu][i], bv, accs[gu], sa, sb, FP4, FP8)
    return accs


@traced
def ug_epilogue(c, u, grp):
    """Sum the K quarters, SwiGLU (limit 10) -> bf16 -> MXFP8 per 32 columns into MID."""
    tid, lane, red = c["tid"], c["lane"], c["red"]
    t = fx.min(tid, ROWS * 32 - 1)
    j = t // 32  # row
    col = t % 32  # intermediate column in the group
    h = col // 16
    r = col % 16
    at = (16 * (r // 4) + j) * 4 + r % 4
    sums = []
    for gu in range_constexpr(2):
        s = fx.Float32(0.0)
        for kq in range_constexpr(UG_KQ):
            s = s + fx.ptr_load(red + (((2 * kq + h) * 2 + gu) * 256 + at))
        sums.append(s)
    g = fx.min(sums[0], fx.Float32(LIMIT))
    up = fx.max(fx.min(sums[1], fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    sig = hw_rcp(fx.Float32(1.0) + hw_exp2(g * fx.Float32(-LOG2E)))
    v = g * sig * up
    if const_expr(S1_QUANT == "f32"):
        # the 10-19 image's 7-row stage 1 quantizes its f32 output in place (aiter
        # mixed_moe_gemm_2stage_common: amax exponent rounded at mantissa 1.5, 8 below)
        amax = butterfly(abs(v), (1, 2, 4, 8, 16), fx.max)
        ef = ((amax.bitcast(fx.Int32) + 0x400000) >> 23) & 0xFF
        code = fx.max(ef - 8, fx.Int32(0))
        q8 = v * ((254 - code) << 23).bitcast(fx.Float32)
    else:
        # the latest aiter (mxfp4_gemm1 fp8out): bf16 activation, ceil(amax / 448) scale
        v = bf16_round(v)
        amax = butterfly(abs(v), (1, 2, 4, 8, 16), fx.max)
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
    nb = [
        lane_gather(q8.bitcast(fx.Int32), fx.min(lane + q, 63)).bitcast(fx.Float32)
        for q in range(1, 4)
    ]
    word = fp8_pack4(q8, *nb)
    live = tid < ROWS * 32
    prow = u * ROWS + j
    cm = c.get("cm", 0)
    if live & (col % 4 == 0):
        bo.buffer_store(
            word, rsrc(c["mid"]), prow * MID_ROW + grp * 8 + col // 4, cache_modifier=cm
        )
    if live & (col == 0):
        bo.buffer_store(
            fx.Int32(code), rsrc(c["mids"]), prow * GROUPS + grp, cache_modifier=cm
        )


@traced
def ug_task(c, task):
    task = fx.Int32(task)
    u = task // GROUPS
    grp = task % GROUPS
    e = slot_expert(c["eid"], c["slot"], c["first"], u)
    accs = ug_gemm(c, e, grp)
    for gu in range_constexpr(2):
        fx.ptr_store(accs[gu], c["red"] + ((c["wave"] * 2 + gu) * 64 + c["lane"]) * 4)
    gpu.barrier()
    ug_epilogue(c, u, grp)
    gpu.barrier()


@traced
def run_ug(c, n_tasks):
    for task in range(c["bid"], n_tasks, BLOCKS):
        ug_task(c, task)


# ---------------------------------------------------------------- down
@traced
def down_slot(c, u):
    """Slot u's down tiles of this CTA's 32 columns for all 7 rows; each pick of the
    slot parks bf16(acc x w) in LDS CON[tile][row][k][16]."""
    lane, n1 = c["lane"], c["bid"]
    u = fx.Int32(u)
    e = slot_expert(c["eid"], c["slot"], c["first"], u)
    r_w = rsrc(c["w2"] + fx.Int64(e) * W2_E)
    r_s = rsrc(c["w2s"] + fx.Int64(e) * W2S_E)
    avs = [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (2 * n1 + t2) * W2_RG_WORDS + st * 256 + lane * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
            for st in range(KS2)
        ]
        for t2 in range(2)
    ]
    svs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                (n1 * W2S_K1 + k1) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for k1 in range(W2S_K1)
    ]
    j4 = lane // 16
    xr = lane % 16
    jr = fx.min(xr, ROWS - 1)
    prow = u * ROWS + jr
    r_mid = rsrc(c["mid"])
    bvs = [
        fp8_operand(
            [
                bo.buffer_load(
                    r_mid,
                    prow * MID_ROW + st * 32 + 16 * hh + j4 * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
                for hh in range(2)
            ]
        )
        for st in range(KS2)
    ]
    sbs = [
        fx.Int32(
            bo.buffer_load(
                rsrc(c["mids"]), prow * GROUPS + st * 4 + j4, vec_width=1, dtype=T.i32
            )
        )
        for st in range(KS2)
    ]
    accs = []
    for t2 in range_constexpr(2):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(KS2):
            sa = (svs[st // 2] >> (8 * ((st % 2) * 2 + t2))) & 0xFF
            acc = mfma_scaled(avs[t2][st], bvs[st], acc, sa, sbs[st], FP4, FP8)
        accs.append(acc)
    # the picks of this slot: bit i = pick i (row i / 7, column i % 7)
    pm = ballot((lane < PICKS) & (c["slot"] == u))
    bits = fx.Int32((pm >> fx.Int64(jr * TOPK)) & fx.Int64(0x7F))
    k = fx.Int32(fmath.cttz(bits | 0x80))
    w = lane_gather(c["wbits"], fx.min(jr * TOPK + k, PICKS - 1)).bitcast(fx.Float32)
    if (xr < ROWS) & (bits != 0):
        for t2 in range_constexpr(2):
            fx.ptr_store(
                fx.Vector.from_elements(
                    [bf16_round(accs[t2][q] * w) for q in range(4)], fx.Float32
                ),
                c["con"] + (((t2 * ROWS + xr) * TOPK + k) * 16 + j4 * 4),
            )


@traced
def run_down(c, n_u):
    for u in range(c["wave"], n_u, WAVES):
        down_slot(c, u)


@traced
def down_out(c):
    """Rows' sums over the top-k contributions in k order (f32) -> bf16 out."""
    tid, con, n1 = c["tid"], c["con"], c.get("n1", c["bid"])
    ut = c.get("ut", 2)  # 16-column tiles a unit
    # read outside the region below (a method call there would make c region state)
    ow = c.get(
        "ow"
    )  # the 8-rank sum: the tile's words go to LDS, ``ar_tail`` stores the sum
    ps = c.get(
        "post_scale"
    )  # hash layers under ffn_route: stock's x routed_scaling_factor
    if tid < ROWS * 8 * ut:
        xr = tid // (8 * ut)
        cp = tid % (8 * ut)
        t2 = cp // 8
        c16 = (cp % 8) * 2
        s0 = fx.Float32(0.0)
        s1 = fx.Float32(0.0)
        for k in range_constexpr(TOPK):
            base = ((t2 * ROWS + xr) * TOPK + k) * 16 + c16
            s0 = s0 + fx.ptr_load(con + base)
            s1 = s1 + fx.ptr_load(con + (base + 1))
        if const_expr(ps is not None):
            # stock: the experts' bf16 output, then ``final_hidden_states *= scale`` in bf16
            s0 = bf16_round(s0) * fx.Float32(ps)
            s1 = bf16_round(s1) * fx.Float32(ps)
        if const_expr(ow is not None):
            fx.ptr_store(bf16_pair(s0, s1).bitcast(fx.Int32), ow + (xr * 16 + cp))
        else:
            bo.buffer_store(
                bf16_pair(s0, s1),
                rsrc(c["out"]),
                xr * (HIDDEN // 2) + n1 * (8 * ut) + cp,
            )


# ---------------------------------------------------------------- v2: pipelined
MAXT = -(-PICKS * GROUPS // BLOCKS)  # ug tasks a CTA at most (3)
MAXS = -(-PICKS // WAVES)  # down slots a wave at most (7)
DOWN_AHEAD = 2  # down slots whose loads are in flight past the one computing


def ug_issue(c, task, n_tasks):
    """Issue this wave's weight and scale loads of ug task ``task``; a task past
    ``n_tasks`` loads nothing (masked: zeros, no memory traffic)."""
    lane, wave = c["lane"], c["wave"]
    live = task < n_tasks
    t = fx.min(task, n_tasks - 1)
    u = t // GROUPS
    grp = t % GROUPS
    e = slot_expert(c["eid"], c["slot"], c["first"], u)
    h = wave % 2
    kq = wave // 2
    n1 = 2 * grp + h
    st0 = kq * UG_STEPS
    r_w = rsrc(c["w13"] + fx.Int64(e) * W13_E, W13_E)
    r_s = rsrc(c["w13s"] + fx.Int64(e) * W13S_E, W13S_E)
    avs = [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (2 * n1 + gu) * W13_RG_WORDS + (st0 + i) * 256 + lane * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_W,
                    mask=live,
                )
            )
            for i in range(UG_STEPS)
        ]
        for gu in range(2)
    ]
    svs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                (n1 * W13S_K1 + kq * (UG_STEPS // 2) + p) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_W,
                mask=live,
            )
        )
        for p in range(UG_STEPS // 2)
    ]
    return {"avs": avs, "svs": svs, "u": u, "grp": grp, "live": live, "st0": st0}


def ug_mfma(c, ld):
    """The wave's 2 x 14 MFMAs of an issued ug task against the rows in LDS."""
    lane = c["lane"]
    x8l, xsl = c["x8l"], c["xsl"]
    avs, svs, st0 = ld["avs"], ld["svs"], ld["st0"]
    j4 = lane // 16
    jr = fx.min(lane % 16, ROWS - 1)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for i in range_constexpr(UG_STEPS):
        st = st0 + i
        halves = [
            fx.ptr_load(
                x8l + (jr * XROW + st * 32 + 16 * hh + j4 * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            for hh in range(2)
        ]
        bv = fp8_operand(halves)
        sb = fx.ptr_load(xsl + (jr * SROW + st * 4 + j4))
        for gu in range_constexpr(2):
            sa = (svs[i // 2] >> (8 * ((i % 2) * 2 + gu))) & 0xFF
            accs[gu] = mfma_scaled(avs[gu][i], bv, accs[gu], sa, sb, FP4, FP8)
    return accs


@traced
def ug_tail(c, ld):
    """After a task's partials are in RED: the epilogue, if the task is real."""
    if ld["live"]:
        ug_epilogue(c, ld["u"], ld["grp"])


@traced
def ug_body_v2(c, n_tasks):
    """The CTA's ug tasks bid, bid + 256, ..: each task's loads go out before the
    previous task's epilogue (and the first before the x quant)."""
    bid = c["bid"]
    if bid < n_tasks:
        # x first: loads complete in issue order, so its quant waits for no weights
        xw = c["xw"]
        ld = ug_issue(c, bid, n_tasks)
        x_quant_store(xw, c["tid"], c["x8l"], c["xsl"])
        gpu.barrier()
        for i in range_constexpr(MAXT):
            accs = ug_mfma(c, ld)
            for gu in range_constexpr(2):
                fx.ptr_store(
                    accs[gu], c["red"] + ((c["wave"] * 2 + gu) * 64 + c["lane"]) * 4
                )
            cur = ld
            if const_expr(i + 1 < MAXT):
                ld = ug_issue(c, bid + BLOCKS * (i + 1), n_tasks)
            gpu.barrier()
            ug_tail(c, cur)
            gpu.barrier()


def down_issue_w(c, u, n_u):
    """Issue this wave's weight loads of down slot u (none past ``n_u``): the two
    W2 tiles of the CTA's columns and their scales; and the slot's pick info."""
    lane, n1 = c["lane"], c.get("n1", c["bid"])
    ut = c.get("ut", 2)  # 16-row W2 tiles a unit: tiles ut n1 ..
    live = u < n_u
    uc = fx.min(u, n_u - 1)
    e = slot_expert(c["eid"], c["slot"], c["first"], uc)
    r_w = rsrc(c["w2"] + fx.Int64(e) * W2_E, W2_E)
    r_s = rsrc(c["w2s"] + fx.Int64(e) * W2S_E, W2S_E)
    avs = [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (ut * n1 + t2) * W2_RG_WORDS + st * 256 + lane * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_W,
                    mask=live,
                )
            )
            for st in range(KS2)
        ]
        for t2 in range(ut)
    ]
    # a scale word holds (tile 2 m, 2 m + 1) x (even, odd K step)
    n1s = n1 if ut == 2 else n1 // 2
    svs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                (n1s * W2S_K1 + k1) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_W,
                mask=live,
            )
        )
        for k1 in range(W2S_K1)
    ]
    xr = lane % 16
    jr = fx.min(xr, ROWS - 1)
    bits = row_bits(pick_ballots(c["slot"], uc, lane), jr)
    has = live & (xr < ROWS) & (bits != 0)
    return {"avs": avs, "svs": svs, "has": has, "bits": bits, "u": uc, "live": live}


def down_issue_b(c, ld):
    """Issue the loads of a down slot's MXFP8 intermediate (the rows that picked it)."""
    lane = c["lane"]
    j4 = lane // 16
    jr = fx.min(lane % 16, ROWS - 1)
    has = ld["has"]
    prow = ld["u"] * ROWS + jr
    cm = c.get("cm", 0)
    r_mid = rsrc(c["mid"], MID_BYTES)
    r_mids = rsrc(c["mids"], MIDS_BYTES)
    ld["bvs"] = [
        fp8_operand(
            [
                bo.buffer_load(
                    r_mid,
                    prow * MID_ROW + st * 32 + 16 * hh + j4 * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cm,
                    mask=has,
                )
                for hh in range(2)
            ]
        )
        for st in range(KS2)
    ]
    ld["sbs"] = [
        fx.Int32(
            bo.buffer_load(
                r_mids,
                prow * GROUPS + st * 4 + j4,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cm,
                mask=has,
            )
        )
        for st in range(KS2)
    ]
    return ld


def down_issue(c, u, n_u):
    return down_issue_b(c, down_issue_w(c, u, n_u))


@traced
def down_compute(c, ld):
    """A slot's 2 x 3 MFMAs; each picking row parks bf16(acc x w) in CON."""
    lane = c["lane"]
    j4 = lane // 16
    xr = lane % 16
    avs, svs, bvs, sbs = ld["avs"], ld["svs"], ld["bvs"], ld["sbs"]
    ut = c.get("ut", 2)
    accs = []
    for t2 in range_constexpr(ut):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        # the tile's byte of a scale word: 2 x (K step parity) + (tile parity)
        tp = t2 if ut == 2 else c.get("n1", c["bid"]) % 2
        for st in range_constexpr(KS2):
            sa = (svs[st // 2] >> (8 * ((st % 2) * 2 + tp))) & 0xFF
            acc = mfma_scaled(avs[t2][st], bvs[st], acc, sa, sbs[st], FP4, FP8)
        accs.append(acc)
    park(c, accs, ld["bits"], ld["has"], xr, fx.min(xr, ROWS - 1), j4, ut)


def down_body_v2(c, n_u):
    """The wave's slots wave, wave + 8, ..: DOWN_AHEAD slots' loads in flight."""
    wave = c["wave"]
    lds = [down_issue(c, wave + WAVES * i, n_u) for i in range(min(DOWN_AHEAD, MAXS))]
    for i in range_constexpr(MAXS):
        if const_expr(i + DOWN_AHEAD < MAXS):
            lds.append(down_issue(c, wave + WAVES * (i + DOWN_AHEAD), n_u))
        down_compute(c, lds[i])
        lds[i] = None


# ---------------------------------------------------------------- v6: down operands from LDS
BROW = INTER // 4 + 4  # LDS words of a pick's MXFP8 intermediate row (+16 B pad)
B_CHUNKS = PICKS * (INTER // 16)  # 16-byte chunks of all picks' rows (1176)
DOWN_AHEAD6 = 4  # W2 slots a wave keeps in flight (v6)


def b_coop_issue(c):
    """Issue the loads of every pick's MXFP8 intermediate row (its slot's row) and codes."""
    tid = c["tid"]
    cm = c.get("cm", 0)
    r_mid = rsrc(c["mid"], MID_BYTES)
    r_mids = rsrc(c["mids"], MIDS_BYTES)
    got = []
    for it in range_constexpr(-(-B_CHUNKS // THREADS)):
        idx = fx.min(tid + THREADS * it, B_CHUNKS - 1)
        pick = idx // (INTER // 16)
        q = idx % (INTER // 16)
        sl = lane_gather(c["slot"], pick)
        prow = sl * ROWS + pick // TOPK
        got.append(
            fx.Vector(
                bo.buffer_load(
                    r_mid,
                    prow * MID_ROW + q * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )
        )
    codes = []
    for it in range_constexpr(-(-PICKS * GROUPS // THREADS)):
        gidx = fx.min(tid + THREADS * it, PICKS * GROUPS - 1)
        gpick = gidx // GROUPS
        gsl = lane_gather(c["slot"], gpick)
        codes.append(
            fx.Int32(
                bo.buffer_load(
                    r_mids,
                    (gsl * ROWS + gpick // TOPK) * GROUPS + gidx % GROUPS,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )
        )
    return got, codes


@traced
def b_coop_store(c, bq):
    """Store ``b_coop_issue``'s rows and codes into LDS (B[pick][BROW], BS[pick][12])."""
    tid = c["tid"]
    got, codes = bq
    for it in range_constexpr(len(got)):
        i = tid + THREADS * it
        if i < B_CHUNKS:
            fx.ptr_store(
                got[it], c["bl"] + (i // (INTER // 16) * BROW + i % (INTER // 16) * 4)
            )
    for it in range_constexpr(len(codes)):
        i = tid + THREADS * it
        if i < PICKS * GROUPS:
            fx.ptr_store(codes[it], c["bsl"] + i)


def down_b_coop(c):
    """Every pick's MXFP8 intermediate row and codes into LDS: one round trip for the
    CTA instead of one a slot a wave."""
    b_coop_store(c, b_coop_issue(c))


DOWN_AHEAD13 = 2  # W2 slots a wave keeps in flight (v13 on)


def down_body_v13(c, n_u):
    """The rows' operands first (from L2: they return first, loads completing in
    issue order), then DOWN_AHEAD13 slots' weights; the operands land in LDS while
    the weights stream, and each slot computes as its weights arrive."""
    wave = c["wave"]
    ahead = min(DOWN_AHEAD13, MAXS)
    bq = b_coop_issue(c)
    lds = [down_issue_w(c, wave + WAVES * i, n_u) for i in range(ahead)]
    b_coop_store(c, bq)
    gpu.barrier()
    stamp(c, 1)
    for i in range_constexpr(MAXS):
        if const_expr(i + ahead < MAXS):
            lds.append(down_issue_w(c, wave + WAVES * (i + ahead), n_u))
        down_compute_lds(c, lds[i])
        lds[i] = None


@traced
def down_compute_lds(c, ld):
    """A slot's MFMAs with the rows' operands from LDS; each pick parks bf16(acc x w)."""
    lane = c["lane"]
    j4 = lane // 16
    xr = lane % 16
    jr = fx.min(xr, ROWS - 1)
    avs, svs = ld["avs"], ld["svs"]
    ut = c.get("ut", 2)
    k0 = fx.min(fx.Int32(fmath.cttz(ld["bits"] | 0x80)), TOPK - 1)
    pick = jr * TOPK + k0
    bvs, sbs = [], []
    for st in range_constexpr(KS2):
        bvs.append(
            fp8_operand(
                [
                    fx.ptr_load(
                        c["bl"] + (pick * BROW + st * 32 + 16 * hh + j4 * 4),
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                    for hh in range(2)
                ]
            )
        )
        sbs.append(fx.ptr_load(c["bsl"] + (pick * GROUPS + st * 4 + j4)))
    accs = []
    for t2 in range_constexpr(ut):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        tp = t2 if ut == 2 else c.get("n1", c["bid"]) % 2
        for st in range_constexpr(KS2):
            sa = (svs[st // 2] >> (8 * ((st % 2) * 2 + tp))) & 0xFF
            acc = mfma_scaled(avs[t2][st], bvs[st], acc, sa, sbs[st], FP4, FP8)
        accs.append(acc)
    park(c, accs, ld["bits"], ld["has"], xr, jr, j4, ut)


def park(c, accs, bits, has, xr, jr, j4, ut):
    """Store bf16(acc x w) of the row's picks of this slot into CON[tile][row][k]:
    branch-free, at most two picks (a row picks an expert twice only under hash
    routing); a store with nothing to park goes to the dummy row past CON."""
    k0 = fx.Int32(fmath.cttz(bits | 0x80))
    rest = bits & ~(fx.Int32(1) << fx.min(k0, 31))
    k1 = fx.Int32(fmath.cttz(rest | 0x80))
    for kk, ok in ((k0, has), (k1, has & (rest != 0))):
        kc = fx.min(kk, TOPK - 1)
        w = gather_pick(c["wbits"], jr * TOPK + kc).bitcast(fx.Float32)
        for t2 in range_constexpr(ut):
            at = ok.select(((t2 * ROWS + xr) * TOPK + kc) * 16, fx.Int32(CON_DUMMY))
            fx.ptr_store(
                fx.Vector.from_elements(
                    [bf16_round(accs[t2][q] * w) for q in range(4)], fx.Float32
                ),
                c["con"] + (at + j4 * 4),
            )


CON_DUMMY = 2 * ROWS * TOPK * 16  # the dummy CON row (16 words) parks no-op stores
CON_WORDS = CON_DUMMY + 16


def down_body_v6(c, n_u):
    """The wave's slots: DOWN_AHEAD6 slots' weights in flight; the rows' operands are
    all in LDS (``down_b_coop``) before the first MFMA."""
    wave = c["wave"]
    ahead = min(DOWN_AHEAD6, MAXS)
    lds = [down_issue_w(c, wave + WAVES * i, n_u) for i in range(ahead)]
    down_b_coop(c)
    gpu.barrier()
    stamp(c, 1)
    for i in range_constexpr(MAXS):
        if const_expr(i + ahead < MAXS):
            lds.append(down_issue_w(c, wave + WAVES * (i + ahead), n_u))
        down_compute_lds(c, lds[i])
        lds[i] = None


# ---------------------------------------------------------------- v15: pair tasks
# An ug task is (slot, 16-column pair): 24 a slot, 115 KB each, twice as fine as a
# group task, so the CTAs end closer together. A pair holds half an MXFP8 group, so
# the stage-1 output is kept as bf16 (the rule the latest stock quantizes: bf16
# activation, then ceil(amax / 448)) and the down launch quantizes it into LDS.
# v15's bf16 intermediate is pick-major ([pick][384]): the down issues its operand loads
# before the route math
PAIRS = INTER // 16  # 24
MAXT15 = -(-PICKS * PAIRS // BLOCKS)  # pair tasks a CTA at most (5)
K8 = KS1 // WAVES  # 7: a wave's K steps of a pair task
MIDB_ROW = INTER // 2  # words of a pick row's bf16 intermediate (192)
MIDB_BYTES = PICKS * ROWS * INTER * 2


def ug15_meta(c, task, n_tasks):
    """Pair task ``task``'s placement for this wave (K eighth = wave) and scale words."""
    lane, wave = c["lane"], c["wave"]
    live = task < n_tasks
    t = fx.min(task, n_tasks - 1)
    u = t // PAIRS
    n1 = t % PAIRS
    e = slot_expert(c["eid"], c["slot"], c["first"], u)
    st0 = wave * K8
    r_w = rsrc(c["w13"] + fx.Int64(e) * W13_E, W13_E)
    r_s = rsrc(c["w13s"] + fx.Int64(e) * W13S_E, W13S_E)
    # steps st0 .. st0 + 6 span scale words st0 / 2 .. st0 / 2 + 3
    svs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                (n1 * W13S_K1 + st0 // 2 + p) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_W,
                mask=live,
            )
        )
        for p in range(4)
    ]
    avs = [
        [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (2 * n1 + gu) * W13_RG_WORDS + (st0 + i) * 256 + lane * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_W,
                    mask=live,
                )
            )
            for i in range(K8)
        ]
        for gu in range(2)
    ]
    return {"svs": svs, "avs": avs, "u": u, "n1": n1, "live": live, "st0": st0}


def ug15_mfma(c, m):
    """The wave's 2 x 7 MFMAs of a pair task against the rows in LDS."""
    lane = c["lane"]
    x8l, xsl = c["x8l"], c["xsl"]
    j4 = lane // 16
    jr = fx.min(lane % 16, ROWS - 1)
    st0 = m["st0"]
    odd = (st0 % 2) == 1
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for i in range_constexpr(K8):
        st = st0 + i
        halves = [
            fx.ptr_load(
                x8l + (jr * XROW + st * 32 + 16 * hh + j4 * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            for hh in range(2)
        ]
        bv = fp8_operand(halves)
        sb = fx.ptr_load(xsl + (jr * SROW + st * 4 + j4))
        # the step's scale word: index st / 2 - st0 / 2, i.e. i / 2 (st0 even) or (i + 1) / 2
        w = fx.Int32(odd.select(m["svs"][min((i + 1) // 2, 3)], m["svs"][i // 2]))
        for gu in range_constexpr(2):
            sa = (w >> (8 * ((st % 2) * 2 + gu))) & 0xFF
            accs[gu] = mfma_scaled(m["avs"][gu][i], bv, accs[gu], sa, sb, FP4, FP8)
    return accs


@traced
def ug15_epilogue(c, m):
    """Sum the K eighths, SwiGLU (limit 10) -> bf16 into MIDB[pick][384] for each pick of
    the row that chose the slot's expert."""
    tid, red = c["tid"], c["red"]
    mcm = c.get("mcm", 0)  # MIDB's cache policy (the one-launch FFN: device scope)
    # the slot's picks (all lanes active here: the ballot sees every pick)
    smask = pick_ballots(c["slot"], m["u"], c["lane"])
    if m["live"] & (tid < ROWS * 16):
        j = tid // 16
        r = tid % 16
        at = (16 * (r // 4) + j) * 4 + r % 4
        sums = []
        for gu in range_constexpr(2):
            sv = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                sv = sv + fx.ptr_load(red + ((w * 2 + gu) * 256 + at))
            sums.append(sv)
        g = fx.min(sums[0], fx.Float32(LIMIT))
        up = fx.max(fx.min(sums[1], fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(g * fx.Float32(-LOG2E)))
        v = g * sig * up
        rb = row_bits(smask, j)
        k0 = fx.Int32(fmath.cttz(rb | 0x80))
        rest = rb & ~(fx.Int32(1) << fx.min(k0, 31))
        k1 = fx.Int32(fmath.cttz(rest | 0x80))
        # no pick: the store lands past the picks (MIDB has room), never read
        kks = [k0, k1]
        oks = [rb != 0, rest != 0]
        for q in range_constexpr(2):
            p = oks[q].select(j * TOPK + fx.min(kks[q], TOPK - 1), fx.Int32(PICKS))
            bo.buffer_store(
                v.to(fx.BFloat16),
                rsrc(c["mid"], MIDB_BYTES),
                p * INTER + m["n1"] * 16 + r,
                cache_modifier=mcm,
            )


@traced
def ug_body_15(c, n_tasks):
    """The CTA's pair tasks bid, bid + 256, ..: each task's loads go out right after
    the previous task's MFMAs, before its epilogue."""
    bid = c["bid"]
    if bid < n_tasks:
        xw = c["xw"]
        m = ug15_meta(c, bid, n_tasks)
        x_quant_store(xw, c["tid"], c["x8l"], c["xsl"])
        gpu.barrier()
        for i in range_constexpr(MAXT15):
            accs = ug15_mfma(c, m)
            for gu in range_constexpr(2):
                fx.ptr_store(
                    accs[gu], c["red"] + ((c["wave"] * 2 + gu) * 64 + c["lane"]) * 4
                )
            cur = m
            if const_expr(i + 1 < MAXT15):
                m = ug15_meta(c, bid + BLOCKS * (i + 1), n_tasks)
            gpu.barrier()
            ug15_epilogue(c, cur)
            gpu.barrier()


B15_GROUPS = PICKS * GROUPS  # 588: a thread a (pick, 32-column group)


def b15_issue(c):
    """Issue the loads of every pick's bf16 intermediate, a 32-value group a thread
    (pick major: from ``mid`` and ``tid`` alone, before the route is known)."""
    tid = c["tid"]
    mcm = c.get("mcm", 0)
    r_mid = rsrc(c["mid"], MIDB_BYTES)
    out = []
    for it in range_constexpr(-(-B15_GROUPS // THREADS)):
        gi = fx.min(tid + THREADS * it, B15_GROUPS - 1)
        pick = gi // GROUPS
        g = gi % GROUPS
        prow = pick
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_mid,
                        prow * MIDB_ROW + g * 16 + 4 * q,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=mcm,
                    )
                )
                for q in range(4)
            ]
        )
    return out


@traced
def b15_store(c, bq):
    """MXFP8 (bf16 rows: ceil(amax / 448), RNE) of each group into LDS B / BS."""
    tid = c["tid"]
    for it in range_constexpr(len(bq)):
        gi = tid + THREADS * it
        gc = fx.min(gi, B15_GROUPS - 1)
        pick = gc // GROUPS
        g = gc % GROUPS
        words = bq[it]
        v = [
            (bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2])
            for i in range(32)
        ]
        amax = abs(v[0])
        for y in v[1:]:
            amax = fx.max(amax, abs(y))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        inv = rcp_pow2(code)
        q8 = [
            fp8_pack4(*[clamp_fp8(v[4 * mm + i] * inv) for i in range(4)])
            for mm in range(8)
        ]
        if gi < B15_GROUPS:
            fx.ptr_store(
                fx.Vector.from_elements(q8[:4], fx.Int32),
                c["bl"] + (pick * BROW + g * 8),
            )
            fx.ptr_store(
                fx.Vector.from_elements(q8[4:], fx.Int32),
                c["bl"] + (pick * BROW + g * 8 + 4),
            )
            fx.ptr_store(fx.Int32(code), c["bsl"] + (pick * GROUPS + g))


def down_body_v15(c, n_u, bq=None):
    """``down_body_v13`` with the rows' bf16 intermediate quantized into LDS here
    (``bq``: its loads, when the caller issued them before the route math). The first
    DOWN_AHEAD13 slots' W2 goes out before the rows' operands are in LDS: weights in
    flight during the operands' loads and quantization."""
    wave = c["wave"]
    ahead = min(DOWN_AHEAD13, MAXS)
    if bq is None:
        bq = b15_issue(c)
    lds = [down_issue_w(c, wave + WAVES * i, n_u) for i in range(ahead)]
    b15_store(c, bq)
    gpu.barrier()
    stamp(c, 1)
    for i in range_constexpr(MAXS):
        j = i + ahead
        if const_expr(j < MAXS):
            lds.append(down_issue_w(c, wave + WAVES * j, n_u))
        down_compute_lds(c, lds[i])
        lds[i] = None


# ---------------------------------------------------------------- v3: one launch
# sync words: [0, 49) a slot's finished ug groups, 64: CTAs finished
SYNC_WORDS = 128
FIN = 64
SPIN_MAX = 1 << 16  # polls before a wait gives up (a hang guard, not a protocol)


def gptr(addr):
    return fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), addr)


PROF0 = (
    SYNC_WORDS  # profiling: 4 stamps (s_memrealtime, 100 MHz) a CTA past the sync words
)
PROF_WORDS = BLOCKS * 8


@traced
def stamp(c, k, value=None):
    """Profiling build only: thread 0 records stamp k (the clock, or ``value``) of its CTA."""
    if const_expr(c.get("prof", False)):
        if c["tid"] == 0:
            if const_expr(value is None):
                t = fx.Int64(
                    llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
                )
            else:
                t = fx.Int64(value)
            lo = fx.Int32(t)
            hi = fx.Int32(t >> 32)
            bo.buffer_store(
                fx.Vector.from_elements([lo, hi], fx.Int32),
                rsrc(c.get("prof_ptr", c.get("sync"))),
                c.get("prof_off", PROF0) + c["bid"] * 8 + 2 * k,
            )


@traced
def ug_publish(c, ld):
    """A finished ug task: its MID stores drained, then slot u's count += 1."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    word = DONE if c.get("done_counter", False) else ld["u"]
    if ld["live"] & (c["tid"] == 0):
        fx.llvm.atomic_add(
            gptr(c["sync"] + fx.Int64(word * 4)), fx.Int32(1), syncscope="agent"
        )


UG_HALF = UG_STEPS // 2  # 7: a wave's K steps a half task


def ug_meta(c, task, n_tasks):
    """Ug task ``task``'s placement for this wave, and its scale words (issued first)."""
    lane, wave = c["lane"], c["wave"]
    live = task < n_tasks
    t = fx.min(task, n_tasks - 1)
    u = t // GROUPS
    grp = t % GROUPS
    e = slot_expert(c["eid"], c["slot"], c["first"], u)
    h = wave % 2
    kq = wave // 2
    n1 = 2 * grp + h
    r_w = rsrc(c["w13"] + fx.Int64(e) * W13_E, W13_E)
    r_s = rsrc(c["w13s"] + fx.Int64(e) * W13S_E, W13S_E)
    svs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                (n1 * W13S_K1 + kq * (UG_STEPS // 2) + p) * 64 + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_W,
                mask=live,
            )
        )
        for p in range(UG_STEPS // 2)
    ]
    return {
        "svs": svs,
        "u": u,
        "grp": grp,
        "live": live,
        "n1": n1,
        "st0": kq * UG_STEPS,
        "r_w": r_w,
    }


def ug_half_loads(c, m, half):
    """Issue half ``half`` of the wave's weight loads of task ``m`` (2 tiles x 7 steps)."""
    lane = c["lane"]
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    m["r_w"],
                    (2 * m["n1"] + gu) * W13_RG_WORDS
                    + (m["st0"] + UG_HALF * half + i) * 256
                    + lane * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_W,
                    mask=m["live"],
                )
            )
            for i in range(UG_HALF)
        ]
        for gu in range(2)
    ]


def ug_half_mfma(c, m, avs, half, accs):
    """The wave's 2 x 7 MFMAs of one half against the rows in LDS."""
    lane = c["lane"]
    x8l, xsl = c["x8l"], c["xsl"]
    j4 = lane // 16
    jr = fx.min(lane % 16, ROWS - 1)
    accs = list(accs)
    for i in range_constexpr(UG_HALF):
        ii = UG_HALF * half + i  # the step within the wave's 14
        st = m["st0"] + ii
        halves = [
            fx.ptr_load(
                x8l + (jr * XROW + st * 32 + 16 * hh + j4 * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            for hh in range(2)
        ]
        bv = fp8_operand(halves)
        sb = fx.ptr_load(xsl + (jr * SROW + st * 4 + j4))
        for gu in range_constexpr(2):
            sa = (m["svs"][ii // 2] >> (8 * ((ii % 2) * 2 + gu))) & 0xFF
            accs[gu] = mfma_scaled(avs[gu][i], bv, accs[gu], sa, sb, FP4, FP8)
    return accs


@traced
def ug_body_h(c, n_tasks):
    """The CTA's ug tasks bid, bid + 256, ..: each half task's weights go out as soon
    as the half before it is consumed, so a wave always has a half in flight."""
    bid = c["bid"]
    publish = bool(c.get("done_counter", False) or c.get("publish", False))
    late_h1 = bool(
        c.get("late_h1", False)
    )  # outside the region: a method call there makes c region state
    if bid < n_tasks:
        xw = c["xw"]
        m = ug_meta(c, bid, n_tasks)
        h0 = ug_half_loads(c, m, 0)
        if const_expr(not late_h1):
            h1 = ug_half_loads(c, m, 1)
        x_quant_store(xw, c["tid"], c["x8l"], c["xsl"])
        if const_expr(late_h1):
            h1 = ug_half_loads(c, m, 1)
        gpu.barrier()
        for i in range_constexpr(MAXT):
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
            accs = ug_half_mfma(c, m, h0, 0, accs)
            if const_expr(i + 1 < MAXT):
                mn = ug_meta(c, bid + BLOCKS * (i + 1), n_tasks)
                h0 = ug_half_loads(c, mn, 0)
            accs = ug_half_mfma(c, m, h1, 1, accs)
            if const_expr(i + 1 < MAXT):
                h1 = ug_half_loads(c, mn, 1)
            for gu in range_constexpr(2):
                fx.ptr_store(
                    accs[gu], c["red"] + ((c["wave"] * 2 + gu) * 64 + c["lane"]) * 4
                )
            gpu.barrier()
            ug_tail(c, m)
            if const_expr(publish):
                ug_publish(c, m)
            else:
                gpu.barrier()
            if const_expr(i + 1 < MAXT):
                m = mn


DQ = 65  # sync word: the down pair queue (v4)
DONE = 96  # sync word: the launch's finished ug tasks (v8+), a cache line of its own


def poll_done(c):
    """Issue the load of the launch's finished-ug-task count (device scope)."""
    return fx.Int32(
        bo.buffer_load(
            rsrc(c["sync"]), DONE, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
        )
    )


@traced
def wait_done(c, n_tasks, v):
    """Spin until every ug task of the launch is published (``v``: the first poll)."""
    n = fx.Int32(0)
    while (v < n_tasks) & (n < SPIN_MAX):
        rocdl.s_sleep(1)
        v = poll_done(c)
        n = n + 1


# ---------------------------------------------------------------- builds
MIDS_WORDS = MIDS_BYTES // 4


def build(variant: int = 2, prof: bool = False):
    """The two launches: (ug, down), each ``f(*pointers, stream=...)``.
    variant 1: plain loops; 2: loads of the next task / slots in flight.
    ``prof`` (v9): each CTA stamps 4 times past MIDS (ug, then down)."""
    keyed = (
        "dsv4_t1_experts",
        SOURCES,
        ROWS,
        variant,
        CM_W,
        DOWN_AHEAD6,
        DOWN_AHEAD13,
        S1_QUANT,
        prof,
    )

    @fx.struct
    class UgLds:
        x8: fx.Array[fx.Int32, ROWS * XROW, 16]
        xs: fx.Array[fx.Int32, ROWS * SROW, 16]
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rt: fx.Array[fx.Int32, RT_WORDS, 16]

    @fx.struct
    class DownLds:
        con: fx.Array[fx.Float32, CON_WORDS, 16]
        rt: fx.Array[fx.Int32, RT_WORDS, 16]
        bl: fx.Array[fx.Int32, PICKS * BROW, 16]
        bsl: fx.Array[fx.Int32, PICKS * GROUPS, 16]

    ug_name = kernel_symbol("dsv4_t1_ug", s=ROWS, v=variant, cm=CM_W, p=int(prof))
    down_name = kernel_symbol("dsv4_t1_down", s=ROWS, v=variant, cm=CM_W, p=int(prof))

    @flyc.kernel(name=ug_name, known_block_size=[THREADS, 1, 1])
    def k_ug(x: Int64, ids: Int64, w13: Int64, w13s: Int64, mid: Int64, mids: Int64):
        _ = keyed
        lds = fx.SharedAllocator().allocate(UgLds).peek()
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        c = {
            "tid": tid,
            "bid": fx.Int32(fx.block_idx.x),
            "lane": lane,
            "wave": uniform(tid // 64),
            "x8l": lds.x8.ptr,
            "xsl": lds.xs.ptr,
            "red": lds.red.ptr,
            "w13": w13,
            "w13s": w13s,
            "mid": mid,
            "mids": mids,
            "x": x,
            "prof": prof,
            "prof_ptr": mids,
            "prof_off": MIDS_WORDS,
            "late_h1": variant >= 14,
        }
        stamp(c, 0)
        if const_expr(variant == 1):
            quant_x(x, tid, c["x8l"], c["xsl"])
            eid, slot, first, n_u = wave_route(ids, lane)
        else:
            # the picks and x in flight together, before the route math
            eid0 = route_ids(ids, lane)
            c["xw"] = x_loads(x, tid)
            if const_expr(variant >= 6):
                eid, slot, first, n_u = route_lds(eid0, tid, lane, lds.rt.ptr)
            else:
                eid, slot, first, n_u = wave_route(ids, lane, eid0)
        c["eid"], c["slot"], c["first"] = eid, slot, first
        if const_expr(variant == 1):
            gpu.barrier()
            run_ug(c, n_u * GROUPS)
        elif const_expr(variant == 15):
            stamp(c, 1)
            ug_body_15(c, n_u * PAIRS)
            stamp(c, 2)
        elif const_expr(variant >= 9):
            stamp(c, 1)
            ug_body_h(c, n_u * GROUPS)
            stamp(c, 2)
        else:
            ug_body_v2(c, n_u * GROUPS)

    @flyc.jit
    def launch_ug(
        x: Int64,
        ids: Int64,
        w13: Int64,
        w13s: Int64,
        mid: Int64,
        mids: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_ug(x, ids, w13, w13s, mid, mids).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    @flyc.kernel(name=down_name, known_block_size=[THREADS, 1, 1])
    def k_down(
        ids: Int64,
        wts: Int64,
        w2: Int64,
        w2s: Int64,
        mid: Int64,
        mids: Int64,
        out: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(DownLds).peek()
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        bq = None
        if const_expr(variant >= 6):
            eid0 = route_ids(ids, lane)
            if const_expr(variant == 15):
                # the operands' loads go out with the ids', ahead of the route math
                bq = b15_issue({"tid": tid, "mid": mid})
            eid, slot, first, n_u = route_lds(eid0, tid, lane, lds.rt.ptr)
        else:
            eid, slot, first, n_u = wave_route(ids, lane)
        wbits = route_ids(wts, lane)
        c = {
            "tid": tid,
            "bid": fx.Int32(fx.block_idx.x),
            "lane": lane,
            "wave": uniform(tid // 64),
            "bl": lds.bl.ptr,
            "bsl": lds.bsl.ptr,
            "con": lds.con.ptr,
            "w2": w2,
            "w2s": w2s,
            "mid": mid,
            "mids": mids,
            "out": out,
            "eid": eid,
            "slot": slot,
            "first": first,
            "wbits": wbits,
            "prof": prof,
            "prof_ptr": mids,
            "prof_off": MIDS_WORDS + PROF_WORDS,
        }
        stamp(c, 0)
        if const_expr(variant == 1):
            run_down(c, n_u)
        elif const_expr(variant == 15):
            down_body_v15(c, n_u, bq)
        elif const_expr(variant >= 13):
            down_body_v13(c, n_u)
        elif const_expr(variant >= 6):
            down_body_v6(c, n_u)
        else:
            down_body_v2(c, n_u)
        stamp(c, 2)
        gpu.barrier()
        down_out(c)
        stamp(c, 3)

    @flyc.jit
    def launch_down(
        ids: Int64,
        wts: Int64,
        w2: Int64,
        w2s: Int64,
        mid: Int64,
        mids: Int64,
        out: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_down(ids, wts, w2, w2s, mid, mids, out).launch(
            grid=(DOWN_CTAS,), block=(THREADS,), stream=stream
        )

    return launch_ug, launch_down


# ---------------------------------------------------------------- router + ug
# The router (``gfx950/stages/route.py``) and the ug stage in one launch:
# CTAs 0 .. 167 the gate GEMV tasks, 168 .. 174 a row's top-k each; every CTA then
# reads the route table into LDS, dedups it, and runs its ug tasks (v14). The top-k
# CTAs also write the plain [7, 7] ids / weights the down launch (v14) reads.
def build_rug(
    hash_route: bool,
    bias_bf16: bool,
    ids64: bool = True,
    prof: bool = False,
    v15: bool = False,
):
    """The router + ug launch: f(x, gate_w, bias, tid2eid, input_ids, ids_out, w_out,
    w13, w13s, mid, mids, scratch, epoch, stream=...)."""
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.sync import Mailbox, sreg

    from ..stages import route as R

    global _ROUTE
    _ROUTE = R

    rc = R.RouteConfig(
        rows=ROWS,
        hash_route=hash_route,
        bias_bf16=bias_bf16,
        ids64=ids64,
        out=True,
        copies=RUG_COPIES,
    )
    layout = R.route_scratch(ROWS, rc.copies)
    topk0 = R.LOGIT_TASKS
    gstop = True  # debug: 0 = a timed-out wait records and goes on
    # 168 + 256 CTAs, every wait on a lower CTA (``rug_split_body``)
    grid = topk0 + BLOCKS
    keyed = (
        "dsv4_t1_route_up",
        SOURCES,
        ROWS,
        hash_route,
        bias_bf16,
        ids64,
        CM_W,
        S1_QUANT,
        prof,
        v15,
        RUG_COPIES,
        gstop,
    )

    @fx.struct
    class RugLds:
        x8: fx.Array[fx.Int32, ROWS * XROW, 16]
        xs: fx.Array[fx.Int32, ROWS * SROW, 16]
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rt: fx.Array[fx.Int32, RT_WORDS, 16]
        rred: fx.Array[fx.Float32, R.red_words(ROWS), 16]
        sel: fx.Array[fx.Float32, R.topk8_words(ROWS), 16]
        rid: fx.Array[fx.Int32, max(52, 64 * NH), 16]
        rw: fx.Array[fx.Float32, max(52, 64 * NH), 16]
        epl: fx.Array[fx.Int32, 4, 16]

    name = _launch_symbol("dsv4_t1_route_up", keyed)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k_rug(
        x: Int64,
        gate_w: Int64,
        bias: Int64,
        tid2eid: Int64,
        input_ids: Int64,
        ids_out: Int64,
        w_out: Int64,
        w13: Int64,
        w13s: Int64,
        mid: Int64,
        mids: Int64,
        scratch: Int64,
        epoch: Int64,
    ):
        _ = keyed
        with guard.scope(guard.Guard(epoch, stop=gstop)):
            lds = fx.SharedAllocator().allocate(RugLds).peek()
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            lane = tid % 64
            ep = launch_epoch({"tid": tid, "bid": bid}, epoch, lds.epl.ptr)
            rcx = {
                "S": ROWS,
                "tid": tid,
                "bid": bid,
                "lane": lane,
                "wave": tid // 64,
                "red": lds.rred.ptr,
                "mb": Mailbox((ep << 1) + 2),
                "rc": rc,
                "args": {
                    "x": x,
                    "gate_w": gate_w,
                    "bias": bias,
                    "tid2eid": tid2eid,
                    "input_ids": input_ids,
                    "ids_out": ids_out,
                    "w_out": w_out,
                },
            }
            for region, (off, _n) in layout.items():
                rcx[region] = sreg(scratch, off, region)
            pc = {
                "tid": tid,
                "bid": bid,
                "prof": prof,
                "prof_ptr": mids,
                "prof_off": MIDS_WORDS,
            }
            stamp(pc, 0)
            if const_expr(prof):
                # the router stages' own marks (their hooks), in a third stamp region:
                # GEMV CTAs 1 = MFMAs done, 2 = partials put; top-k CTAs 1 = logits polled,
                # 2 = picks made (before the route is written)
                pm3 = {
                    "tid": tid,
                    "bid": bid,
                    "prof": True,
                    "prof_ptr": mids,
                    "prof_off": MIDS_WORDS + 2 * PROF_WORDS,
                }
                rcx["mark"] = lambda k: stamp(pm3, k)
            # CTAs 0 .. 167 the gate GEMV and nothing else; CTAs 168 .. 423 (u = bid - 168)
            # the top-k (u < S), then all of them the ug. Every wait is on a lower CTA
            # (top-k on the GEMV, the route table on the top-k), so the launch progresses
            # however few of its CTAs are resident (another stream's kernels on the GPU).
            rug_split_body(rcx, lds, tid, bid, lane, x, w13, w13s, mid, mids, rc, pc)
            epoch_arrive({"bid": bid, "tid": tid}, epoch, ep, grid)

    @flyc.jit
    def launch(
        x: Int64,
        gate_w: Int64,
        bias: Int64,
        tid2eid: Int64,
        input_ids: Int64,
        ids_out: Int64,
        w_out: Int64,
        w13: Int64,
        w13s: Int64,
        mid: Int64,
        mids: Int64,
        scratch: Int64,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_rug(
            x,
            gate_w,
            bias,
            tid2eid,
            input_ids,
            ids_out,
            w_out,
            w13,
            w13s,
            mid,
            mids,
            scratch,
            epoch,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    @traced
    def rug_split_body(rcx, lds, tid, bid, lane, x, w13, w13s, mid, mids, rc, pc):
        if bid < topk0:
            wops = _ROUTE.logit_weight_loads(rcx, bid)
            _ROUTE.stage_logits(rcx, bid, wops)
        else:
            u = bid - topk0
            if u < ROWS:
                if const_expr(hash_route):
                    _ROUTE.stage_hash(rcx, u)
                else:
                    _ROUTE.stage_topk8(rcx, u, lds.sel.ptr)
            xw = x_loads(x, tid)
            _ROUTE.load_route_table(rcx, lds.rid.ptr, lds.rw.ptr, u % rc.copies)
            eid0 = lds_picks(lds.rid.ptr, lane)
            eid, slot, first, n_u = route_lds(eid0, tid, lane, lds.rt.ptr)
            c = {
                "tid": tid,
                "bid": u,
                "lane": lane,
                "wave": uniform(tid // 64),
                "x8l": lds.x8.ptr,
                "xsl": lds.xs.ptr,
                "red": lds.red.ptr,
                "w13": w13,
                "w13s": w13s,
                "mid": mid,
                "mids": mids,
                "x": x,
                "xw": xw,
                "late_h1": True,
                "eid": eid,
                "slot": slot,
                "first": first,
            }
            if const_expr(v15):
                ug_body_15(c, n_u * PAIRS)
            else:
                ug_body_h(c, n_u * GROUPS)

    return launch, R.route_scratch(ROWS, rc.copies)


_ROUTE = None  # gfx950.stages.route, bound by build_rug
ARRIVE_WORD = (
    300  # the epoch buffer's arrival counter (past the guard block and the 256 marks)
)


@traced
def launch_epoch(c, epoch, slot):
    """This launch's epoch, the same in every wave of the CTA (``slot``: an LDS word): thread 0
    reads it (device scope) and hands it to the other waves through LDS after a barrier, so no
    wave can see an epoch another CTA already moved on."""
    if c["tid"] == 0:
        v = fx.Int32(
            bo.buffer_load(
                rsrc(epoch), 0, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
            )
        )
        fx.ptr_store(v, slot)
    gpu.barrier()
    return fx.Int32(fx.ptr_load(slot))


@traced
def epoch_arrive(c, epoch, ep, ncta):
    """The launch's last CTA to get here (an agent-scope add) re-arms the counter and moves the
    epoch on; nobody waits, so the epoch needs no CTA resident with the others."""
    if c["tid"] == 0:
        old = fx.llvm.atomic_add(
            gptr(epoch + fx.Int64(4 * ARRIVE_WORD)), fx.Int32(1), syncscope="agent"
        )
        if fx.Int32(old) == ncta - 1:
            bo.buffer_store(
                fx.Int32(0), rsrc(epoch), ARRIVE_WORD, cache_modifier=CM_DEV
            )
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)


# the route table's copies (the consumers poll copy bid % copies)
RUG_COPIES = 4


# ---------------------------------------------------------------- down + the 8-rank sum
# The v14 down launch, optionally (``post_scale``) times a hash layer's routed scaling
# factor as stock's MoE forward applies it, and optionally (``ar``) with the TP8 sum of
# the partials in its tail: the two-shot sentinel stages (``gfx950/stages/allreduce.py``).
# CTA b owns the 32-column tile b (224 tiles, as the all-reduce's), so once its down sums are final it
# pushes them to the tile's owner rank, the owner CTA sums the 8 ranks' (rank order, f32,
# one rounding) and pushes the sum to every rank, and CTA b gathers its tile into ``out``:
# every rank ends with the same bits.
_AR = None  # gfx950.stages.allreduce, bound by build_down2


@traced
def ar_tail(c, ow, out):
    """Tile ``bid``'s 8-rank sum: threads 0 .. 27 take (row tid / 4, oct tid % 4) of the
    words ``down_out`` staged in LDS."""
    tid, rank, bid = c["tid"], c["rank"], c["bid"]
    if tid < 4 * ROWS:
        t = tid // 4
        o = tid % 4
        v = fx.Vector(
            fx.ptr_load(
                ow + (t * 16 + o * 4), result_type=fx.Vector.make_type(4, fx.Int32)
            )
        )
        _AR.rs_push_oct(c, bid, t, o, [v[e] for e in range(4)])
    if bid // _AR.SCHUNKS == rank:
        if tid < 4 * ROWS:
            _AR.owner_reduce_oct(c, bid, tid // 4, tid % 4)
    if tid < 4 * ROWS:
        t2 = tid // 4
        o2 = tid % 4
        got = _AR.gather_oct(c, bid, t2, o2)
        bo.buffer_store(
            fx.Vector.from_elements(got, fx.Int32),
            rsrc(out),
            t2 * (HIDDEN // 2) + 16 * bid + 4 * o2,
        )


def build_down2(post_scale=None, ar=None, prof: bool = False, v15: bool = False):
    """The v14 down launch, f(ids, wts, w2, w2s, mid, mids, out, sym, peers, rank, epoch,
    stream=...). ``post_scale``: out times it, as stock scales a hash layer's experts
    output (bf16, then x scale, bf16 again). ``ar``: (half, sent_off, flags_offset) of the
    rank's ``SentinelPeers``: ``out`` gets the sum over the 8 ranks; ``sym`` / ``peers`` /
    ``rank`` / ``epoch`` (the launch's epoch and guard words) are read only then."""
    from sgl_amd_mono.common import guard

    global _AR
    if ar is not None:
        from ..stages import allreduce as A

        _AR = A
    half, sent_off, flags_offset = ar[:3] if ar is not None else (0, 0, 0)
    smax = ar[3] if ar is not None and len(ar) > 3 else AG_SMAX
    keyed = (
        "dsv4_t1_down_sum",
        SOURCES,
        ROWS,
        CM_W,
        DOWN_AHEAD13,
        S1_QUANT,
        prof,
        post_scale,
        *(ar or (0,)),
        v15,
        "arrive",
    )

    @fx.struct
    class Down2Lds:
        con: fx.Array[fx.Float32, CON_WORDS, 16]
        rt: fx.Array[fx.Int32, RT_WORDS, 16]
        bl: fx.Array[fx.Int32, PICKS * BROW, 16]
        bsl: fx.Array[fx.Int32, PICKS * GROUPS, 16]
        ow: fx.Array[fx.Int32, ROWS * 16, 16]
        epl: fx.Array[fx.Int32, 4, 16]

    name = _launch_symbol("dsv4_t1_down", keyed)

    def body(ids, wts, w2, w2s, mid, mids, out, lds, tid, bid):
        lane = tid % 64
        eid0 = route_ids(ids, lane)
        bq = None
        if v15:  # the operands' loads with the ids', ahead of the route math
            bq = b15_issue({"tid": tid, "mid": mid})
        eid, slot, first, n_u = route_lds(eid0, tid, lane, lds.rt.ptr)
        wbits = route_ids(wts, lane)
        c = {
            "tid": tid,
            "bid": bid,
            "lane": lane,
            "wave": uniform(tid // 64),
            "bl": lds.bl.ptr,
            "bsl": lds.bsl.ptr,
            "con": lds.con.ptr,
            "w2": w2,
            "w2s": w2s,
            "mid": mid,
            "mids": mids,
            "out": out,
            "eid": eid,
            "slot": slot,
            "first": first,
            "wbits": wbits,
            "prof": prof,
            "prof_ptr": mids,
            "prof_off": MIDS_WORDS + PROF_WORDS,
        }
        if post_scale is not None:  # (a trace-time helper: plain Python conditions)
            c["post_scale"] = float(post_scale)
        if ar is not None:
            c["ow"] = lds.ow.ptr
        stamp(c, 0)
        if v15:  # the rows' bf16 intermediate, quantized into LDS here
            down_body_v15(c, n_u, bq)
        else:
            down_body_v13(c, n_u)
        stamp(c, 2)
        gpu.barrier()
        down_out(c)
        return c

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k_down2(
        ids: Int64,
        wts: Int64,
        w2: Int64,
        w2s: Int64,
        mid: Int64,
        mids: Int64,
        out: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Down2Lds).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        if const_expr(ar is None):
            c = body(ids, wts, w2, w2s, mid, mids, out, lds, tid, bid)
            stamp(c, 3)
        else:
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
                ep = launch_epoch({"tid": tid, "bid": bid}, epoch, lds.epl.ptr)
                arc = {"S": ROWS, "tid": tid, "bid": bid}
                _AR.bind(arc, sym, peers, rank, ep, half, sent_off)
                # the other parity's sentinel words back to SENT (a down3 launch leaves its
                # all-gather words for the next launch to re-arm; see ``build_down3``)
                rearm_other(
                    arc,
                    sym + fx.Int64((ep + 1) & 1) * fx.Int64(half),
                    bid,
                    DOWN_CTAS,
                    smax,
                )
                c = body(ids, wts, w2, w2s, mid, mids, out, lds, tid, bid)
                gpu.barrier()
                ar_tail(arc, lds.ow.ptr, out)
                stamp(c, 3)
                epoch_arrive({"bid": bid, "tid": tid}, epoch, ep, DOWN_CTAS)

    @flyc.jit
    def launch(
        ids: Int64,
        wts: Int64,
        w2: Int64,
        w2s: Int64,
        mid: Int64,
        mids: Int64,
        out: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k_down2(ids, wts, w2, w2s, mid, mids, out, sym, peers, rank, epoch).launch(
            grid=(DOWN_CTAS,), block=(THREADS,), stream=stream
        )

    return launch


# ---------------------------------------------------------------- the FFN half in one launch
# router + ug (as ``build_rug``, v15) -> every CTA publishes that its intermediate rows are
# stored (device scope) -> CTA b < 224 issues its first W2 slots, waits for all 256 CTAs,
# loads the intermediate, runs the down of tile b (as ``build_down2``) and the 8-rank sum.
# The ug-done marks are per CTA, tagged with this object's launch epoch (no reset).
UGD = 64  # ug-done marks: word UGD + bid of the object's flags buffer; words 0 / 32: counters


# ---------------------------------------------------------------- down + 8-rank sum + the next layer's boundary A
# The FFN tail and the next layer's entry in one launch: 224 slice CTAs (CTA b = output tile b: its
# down, then the 8-rank sum of the tile, then the boundary's slice stage on the summed columns) and
# S row CTAs (the boundary's row stage: x of the whole row from the all-gather region, gates, y +
# RMSNorm, Sinkhorn). The boundary's stage functions are the stage kernel's (``stages/mhc_boundary_kernel``,
# v2: 32-column slices, red2); the sum is the two-shot sentinel all-reduce (``stages/allreduce``),
# except that the all-gather words have two readers here (slice b and the row CTAs), so they are
# not re-armed on read: each launch re-arms the whole all-gather region of the OTHER parity at its
# start (that region's last reader was the previous launch on this rank; the next writer into it is
# the launch after this one), and the down + sum launch (``build_down2``) does the same, so the two
# kinds of launch (and any row count) can share the peer buffer and the device epoch.
AG_SMAX = 9  # the peer buffer is laid out for up to this many rows (t1's bound)


@traced
def rearm_other(c, own_o, chunk, nchunks, smax=AG_SMAX):
    """At a launch's start, CTA ``chunk`` of ``nchunks``: re-arm (SENT) its share of the OTHER
    parity's whole sentinel region (reduce-scatter and all-gather words as laid out for any row
    count up to AG_SMAX). Safe: that parity's last readers on this rank were the previous launch
    (finished), and no rank can push into it before this rank has pushed this launch's words."""
    tid = c["tid"]
    octs = _AR.sent_bytes(smax, c["tp"]) // 16
    per = -(-octs // nchunks)
    base = own_o + fx.Int64(c["sent_off"])
    for k in range_constexpr(-(-per // THREADS)):
        i = tid + THREADS * k
        q = chunk * per + i
        if (i < per) & (q < octs):
            bo.buffer_store(
                fx.Vector.from_elements([fx.Int32(-1)] * 4, fx.Int32),
                rsrc(base),
                4 * q,
                cache_modifier=_AR_CM_SYS(),
            )


def _AR_CM_SYS():
    from sgl_amd_mono.common.ops import CM_SYS

    return CM_SYS


def poll_octs_keep(base, words, live=None):
    """``allreduce.poll_octs`` without the re-arm (the all-gather words have two readers);
    threads without ``live`` do not wait."""
    from sgl_amd_mono.common.sync import _spin

    cm = _AR_CM_SYS()

    def load_all():
        ws = []
        for w in words:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(base), w, vec_width=4, dtype=T.i32, cache_modifier=cm
                )
            )
            ws += [v[e] for e in range(4)]
        return fx.Vector.from_elements(ws, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(-1)
        for e in range_constexpr(1, 4 * len(words)):
            bad = bad | (v[e] == fx.Int32(-1))
        if live is not None:
            bad = bad & live
        return bad

    v = _spin(load_all, pending)
    return [[v[4 * k + e] for e in range(4)] for k in range(len(words))]


def ag_base(c):
    return c["own"] + fx.Int64(c["sent_off"] + _AR.sent_bytes(c["S"], c["tp"]) // 2)


@traced
def tail_ar(c, ow, xl, out, write_out):
    """Slice b: push tile b's words (LDS ``ow``) to the owner, the owner sums, read the sum back
    (kept, not re-armed) into LDS ``xl`` [t][16 words] (and ``out``)."""
    tid, rank, bid = c["tid"], c["rank"], c["bid"]
    if tid < 4 * ROWS:
        t = tid // 4
        o = tid % 4
        v = fx.Vector(
            fx.ptr_load(
                ow + (t * 16 + o * 4), result_type=fx.Vector.make_type(4, fx.Int32)
            )
        )
        _AR.rs_push_oct(c, bid, t, o, [v[e] for e in range(4)])
    if bid // _AR.SCHUNKS == rank:
        if tid < 4 * ROWS:
            _AR.owner_reduce_oct(c, bid, tid // 4, tid % 4)
    if tid < 4 * ROWS:
        t2 = tid // 4
        o2 = tid % 4
        (got,) = poll_octs_keep(
            ag_base(c),
            [_AR.s2_word(bid // _AR.SCHUNKS, bid % _AR.SCHUNKS, t2, ROWS, o2)],
        )
        for e in range_constexpr(4):
            fx.ptr_store(got[e], xl + (t2 * 16 + 4 * o2 + e))
        if const_expr(write_out):
            bo.buffer_store(
                fx.Vector.from_elements(got, fx.Int32),
                rsrc(out),
                t2 * (HIDDEN // 2) + 16 * bid + 4 * o2,
            )


def x_from_xl(kc, b):
    """The boundary's x of slice b's columns from LDS ``xl`` [t][16 words] (the tile's sum)."""

    def x_of(t, col0):
        tc = fx.min(t, ROWS - 1)
        at = tc * 16 + (col0 - b * 32) // 2
        return fx.Vector.from_elements(
            [fx.ptr_load(kc["xl"] + at), fx.ptr_load(kc["xl"] + (at + 1))], fx.Int32
        )

    return x_of


@traced
def tail_row(arc, kc, t, pcc=None):
    """Row CTA t: its row's boundary inputs (issued first), x of the whole row from the all-gather
    region (thread k < 448: tile k // 2, octs 2 (k % 2) + 0 / 1), then the boundary's row stage."""
    from ..stages import mhc_boundary_kernel as KM

    tid = kc["tid"]
    a = kc["args"]
    k = fx.min(tid, KM.ROW_THREADS - 1)
    w0 = k * 8
    rr = [
        [
            KM.ld_i32(a["res_in"], (t * KM.HC + j) * (KM.H // 2) + w0 + 4 * h, 4)
            for h in range(2)
        ]
        for j in range(KM.HC)
    ]
    pv = KM.ld_f32(a["post_in"], t * KM.HC, 4)
    cv = [KM.ld_f32(a["comb_in"], (t * KM.HC + j) * KM.HC, 4) for j in range(KM.HC)]
    wv = [KM.ld_i32(a["norm_w"], w0 + 4 * h, 4) for h in range(2)]
    o0 = (k % 2) * 2
    tile = k // 2
    xv = row_x_keep(arc, tile, t, o0, tid < KM.ROW_THREADS)
    if pcc is not None:
        stamp(pcc, 1)
    KM.stage_row(kc, t, pre=(rr, xv, pv, cv, wv))
    if pcc is not None:
        stamp(pcc, 2)


def row_x_keep(arc, tile, t, o0, live):
    """Two octs of row t of ``tile`` from the all-gather region once pushed (threads without
    ``live`` take whatever is there and do not wait)."""
    words = [
        _AR.s2_word(tile // _AR.SCHUNKS, tile % _AR.SCHUNKS, t, ROWS, o0 + h)
        for h in range(2)
    ]
    return poll_octs_keep(ag_base(arc), words, live)
