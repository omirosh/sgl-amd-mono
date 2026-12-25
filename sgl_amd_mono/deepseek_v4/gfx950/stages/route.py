# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's MoE router as stages of a persistent launch (256 CTAs x 512).

The router of a layer is ``x [S, 7168] bf16 @ gate.weight[384, 7168]^T`` and
then, per row, either the biased top-6 of ``sqrt(softplus(logit))`` (stock:
``aiter.topk_gating``) or, on the three hash layers, the six experts
``tid2eid[input_ids[row]]`` (stock: ``hash_topk_triton``). The fused shared
expert rides last as id 384. The stages:

``stage_logits(c, task, wops)``
    task = (tile of 16 experts, K part of 1024 columns): the tile's partial
    logits for every row, the 8 waves' K slices summed in wave order. Each
    partial goes to the mailbox region ``logit`` as a tagged pair at
    ``[row][expert][part]`` (8 slots a logit, 7 used). ``logit_weight_loads``
    issues the task's gate loads ahead of x (they do not depend on it).
``stage_topk8(c, t, sel_lds)`` (default) / ``stage_topk(c, t)`` / ``stage_hash(c, t)``
    row t on one CTA: polls the row's partials (``topk8``: the 8 waves 48
    experts each; ``topk``: wave 0 alone), sums the 7 parts in part order,
    rounds to bf16 as stock's gate output is, scores and picks exactly as
    ``aiter.topk_gating``'s register kernel (lane l holds experts l + 64 i,
    the same 6-input sorting network, the max-then-lowest-lane merge,
    ``2.5 / max(sum, 1e-20)``), appends (384, 1.0), and writes the row's 7
    (id, weight) picks to ``route`` (tagged, ``copies`` copies) and, when
    given, to plain ``ids_out`` / ``w_out`` tensors. Hash layers: the six
    ``tid2eid`` experts, ``sqrt(softplus)`` renormalized, shared 1 / 2.5.
``load_route_table(c, ids_lds, w_lds, copy)`` / ``poll_route(c, t, k, copy)``
    a consumer's read of every row's picks into LDS / of one pick.

Given stock's logits, the picks and the (non-hash) weights are stock's bit for
bit. Stock's own logits are not reproducible (its split-K gate GEMM adds eight
bf16 partials atomically), so ours (f32 sums, one rounding) pick other experts
than a stock run where stock's 6th and 7th scores are within its noise.

The context ``c`` holds ``S, tid, lane, wave, red`` (an LDS f32 buffer of
``red_words(S)``), ``mb`` (the launch's ``Mailbox``), the regions ``logit`` and
``route`` (``sreg`` addresses), ``args`` (``x, gate_w, bias, tid2eid,
input_ids, ids_out, w_out``: Int64 addresses, 0 where unused) and ``rc``
(a ``RouteConfig``).
"""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_NT,
    ballot,
    bf16_round,
    butterfly,
    hw_exp2,
    mfma_bf16,
    rsrc,
)
from sgl_amd_mono.common.plan import THREADS, WAVES, pair_layout

from .compat import hw_log2, traced

HIDDEN = 7168
EXPERTS = 384
TOPK = 6
PICKS = TOPK + 1  # the routed six, then the fused shared expert
SHARED_ID = EXPERTS
SCALE = 2.5  # V4-Pro's routed_scaling_factor (the captured TopK / HashTopK carry 2.5)
TILE = 16  # an MFMA's experts (rows) and rows of x (columns)
KSTEP = 32  # mfma_f32_16x16x32_bf16's K
PARTS = 7  # K parts of a logit, one CTA each
PART_STEPS = HIDDEN // KSTEP // PARTS  # 32 MFMA steps a part
WAVE_STEPS = PART_STEPS // WAVES  # 4 a wave
ETILES = EXPERTS // TILE  # 24
LOGIT_TASKS = ETILES * PARTS  # 168
SLOTS = 8  # a logit's partial pairs in ``logit`` (PARTS, padded to 16 B pairs)
EPL = EXPERTS // 64  # experts a lane of the top-k wave holds
ROUTE_COPIES = 4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
FLT_MAX = 3.4028234663852886e38
RENORM_FLOOR = 1e-20
# aiter's sort_network_desc<6>: (i, j) swaps when vals[i] < vals[j]
SORT6 = (
    (0, 1), (2, 3), (4, 5), (0, 2), (1, 4), (3, 5),
    (0, 1), (2, 3), (4, 5), (1, 2), (3, 4), (2, 3),
)  # fmt: skip
assert PART_STEPS * PARTS * KSTEP == HIDDEN and WAVE_STEPS * WAVES == PART_STEPS


@dataclass(frozen=True)
class RouteConfig:
    """A layer's router build constants (compile-time)."""

    rows: int  # S
    hash_route: bool = False
    logit_bf16: bool = True  # stock's router logits are bf16 (aiter tgemm, otype bf16)
    bias_bf16: bool = False  # e_score_correction_bias dtype
    ids64: bool = True  # input_ids are int64
    copies: int = ROUTE_COPIES
    x_cm: int = 0  # x's load policy (CM_DEV when x comes from this launch)
    out: bool = True  # also write ids_out / w_out (plain stores)
    scale: float = SCALE  # routed_scaling_factor
    topk8: bool = True  # top-k with the poll and scores over 8 waves (``stage_topk8``)
    skip_gemv: bool = (
        False  # test only: the host fills ``logit`` (stock's logits into the top-k)
    )
    probe: str = ""  # test only: "fake_gemv" (zero partials, no loads), "no_topk", "prefetch" (x late)


def token_tiles(s):
    """Return the row tiles [(first row, rows)] of 16 rows each."""
    return [(t0, min(TILE, s - t0)) for t0 in range(0, s, TILE)]


def red_words(s) -> int:
    """LDS f32 words ``stage_logits`` reduces in: a 16x16 accumulator a wave a row tile."""
    return len(token_tiles(s)) * WAVES * 64 * 4


def route_scratch(s, copies=ROUTE_COPIES, start=0) -> dict:
    """The router's mailbox regions: name -> (byte offset, bytes)."""
    return pair_layout(
        [("logit", s * EXPERTS * SLOTS), ("route", copies * s * PICKS * 2)],
        align=256,
        start=start,
    )


def logit_pair(t, e, part):
    return (t * EXPERTS + e) * SLOTS + part


def route_pair(s, copy, t, k):
    """Pair index of pick k's id in ``route`` (its weight is the next pair)."""
    return ((copy * s + t) * PICKS + k) * 2


# ---------------------------------------------------------------- logits (GEMV)
def _k_words(task, lane, wave):
    """This lane's first i32 word of its K slice in a gate / x row."""
    part = task % PARTS
    return (part * PART_STEPS + wave * WAVE_STEPS) * (KSTEP // 2) + 4 * (lane // 16)


def logit_weight_loads(c, task, cm=CM_NT):
    """Issue task's gate loads: 16 B (8 bf16) a lane a K step."""
    lane, wave = c["lane"], c["wave"]
    row = task // PARTS * TILE + lane % 16
    base = row * (HIDDEN // 2) + _k_words(task, lane, wave)
    r = rsrc(c["args"]["gate_w"])
    return [
        fx.Vector(
            bo.buffer_load(
                r, base + j * (KSTEP // 2), vec_width=4, dtype=T.i32, cache_modifier=cm
            )
        )
        for j in range(WAVE_STEPS)
    ]


def logit_x_loads(c, task, t0, n):
    """Issue task's x loads for rows t0 .. t0 + n (a column a row, clamped past n)."""
    lane, wave = c["lane"], c["wave"]
    tok = fx.min(lane % 16, n - 1) + t0
    base = tok * (HIDDEN // 2) + _k_words(task, lane, wave)
    r = rsrc(c["args"]["x"])
    return [
        fx.Vector(
            bo.buffer_load(
                r,
                base + j * (KSTEP // 2),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=c["rc"].x_cm,
            )
        )
        for j in range(WAVE_STEPS)
    ]


PREFETCH_TICKS = 800  # 8 us of the 100 MHz clock: about when x is ready


@traced
def _until_clock(t):
    now = guard.clock()
    while now < t:
        rocdl.s_sleep(2)
        now = guard.clock()


@traced
def stage_logits(c, task, wops):
    """Partial logits of task's 16 experts over its K part, every row -> ``logit``."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    tiles = token_tiles(s)
    if const_expr(c["rc"].probe == "prefetch"):
        # test only: x "arrives" PREFETCH_TICKS after the launch start; the gate loads
        # (``wops``) are in flight since the start, as in a launch that issues them first
        _until_clock(c["t0"] + PREFETCH_TICKS)
    xs = [logit_x_loads(c, task, t0, n) for t0, n in tiles]
    for ti in range_constexpr(len(tiles)):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for j in range_constexpr(WAVE_STEPS):
            acc = mfma_bf16(
                wops[j].bitcast(fx.BFloat16), xs[ti][j].bitcast(fx.BFloat16), acc
            )
        fx.ptr_store(acc, red + ((ti * WAVES + wave) * 64 + lane) * 4)
    gpu.barrier()
    if const_expr("mark" in c):
        c["mark"](1)
    # thread (row t, expert r of the tile): the 8 waves' sums in wave order
    if tid < TILE * s:
        r = tid % TILE
        t = tid // TILE
        src = (t // TILE * WAVES * 64 + TILE * (r // 4) + t % TILE) * 4 + r % 4
        v = fx.ptr_load(red + src)
        for w in range_constexpr(1, WAVES):
            v = v + fx.ptr_load(red + (src + w * 256))
        e = task // PARTS * TILE + r
        c["mb"].put(c["logit"], logit_pair(t, e, task % PARTS), v)
    gpu.barrier()
    if const_expr("mark" in c):
        c["mark"](2)


# ---------------------------------------------------------------- top-k
def score(x):
    """aiter's compute_score<SQRTSOFTPLUS>: sqrt(x > 20 ? x : log2(1 + exp2(x log2e)) ln2)."""
    x = fx.Float32((x > fx.Float32(FLT_MAX)).select(fx.Float32(FLT_MAX), x))
    sp = fx.Float32(
        (x > fx.Float32(20.0)).select(
            x,
            hw_log2(fx.Float32(1.0) + hw_exp2(x * fx.Float32(LOG2E))) * fx.Float32(LN2),
        )
    )
    return fx.Float32(fmath.sqrt(sp))


def _sum_parts(words):
    """A logit from its part words, added in part order."""
    tot = words[0].bitcast(fx.Float32)
    for p in range_constexpr(1, PARTS):
        tot = tot + words[p].bitcast(fx.Float32)
    return tot


def poll_logits(c, t, es):
    """Row t's logits of experts ``es`` (one a lane each), parts summed in order."""
    specs = []
    for e in es:
        base = logit_pair(t, e, 0)
        specs += [
            (c["logit"], base, 2),
            (c["logit"], base + 2, 2),
            (c["logit"], base + 4, 2),
            (c["logit"], base + 6, 1),
        ]
    # one batch: every load in flight before the first tag check
    got = c["mb"].poll(specs, batch=len(specs))
    out = []
    for i in range_constexpr(len(es)):
        words = got[4 * i] + got[4 * i + 1] + got[4 * i + 2] + got[4 * i + 3]
        v = _sum_parts(words)
        if const_expr(c["rc"].logit_bf16):
            v = bf16_round(v)
        out.append(v)
    return out


def _load_bias(c, e):
    r = rsrc(c["args"]["bias"])
    if const_expr(c["rc"].bias_bf16):
        return fx.Float32(fx.BFloat16(bo.buffer_load(r, e, vec_width=1, dtype=T.bf16)))
    return fx.Float32(bo.buffer_load(r, e, vec_width=1, dtype=T.f32))


def _readlane_i32(v, src):
    return fx.Int32(
        rocdl.readlane(T.i32, fx.Int32(v).ir_value(), fx.Int32(src).ir_value())
    )


def _readlane_f32(v, src):
    return _readlane_i32(v.bitcast(fx.Int32), src).bitcast(fx.Float32)


def _wave_max(v):
    """The wave's maximum of f32 v (exact: max does not depend on the order)."""
    return fx.Float32(butterfly(v, (32, 16, 8, 4, 2, 1), fx.max))


@traced
def write_route(c, t, pid, pw):
    """Lanes 0 .. 6 of the wave: row t's picks -> ``route`` copies (and the plain outputs)."""
    lane, s, rc = c["lane"], c["S"], c["rc"]
    if lane < PICKS:
        bits = pw.bitcast(fx.Int32)
        for cp in range_constexpr(rc.copies):
            c["mb"].put_words(c["route"], route_pair(s, cp, t, lane), [pid, bits])
        if const_expr(rc.out):
            a = c["args"]
            bo.buffer_store(pid, rsrc(a["ids_out"]), t * PICKS + lane)
            bo.buffer_store(pw, rsrc(a["w_out"]), t * PICKS + lane)


def topk8_words(s) -> int:
    """LDS f32 words ``stage_topk8`` stages a row's selection and plain scores in."""
    return 2 * EXPERTS


@traced
def stage_topk8(c, t, sel_lds):
    """``stage_topk`` with the poll and the scoring spread over the CTA's 8 waves (48
    experts each), the sort and merge on wave 0. ``sel_lds``: ``topk8_words`` f32 of LDS.
    Same picks and bits as ``stage_topk``: the merge reads lane l's experts l + 64 i."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    per = EXPERTS // WAVES  # 48
    if lane < per:
        e = wave * per + lane
        b = _load_bias(c, e)
        (logit,) = poll_logits(c, t, [e])
        if const_expr("mark" in c):
            c["mark"](1)
        sc = score(logit)
        o = fx.Float32(fx.isnan(sc).select(fx.Float32(0.0), sc))
        v = sc + b
        v = fx.Float32(fx.isnan(v).select(fx.Float32(float("-inf")), v))
        fx.ptr_store(v, sel_lds + e)
        fx.ptr_store(o, sel_lds + (EXPERTS + e))
    gpu.barrier()
    if wave == 0:
        es = [lane + 64 * i for i in range(EPL)]
        vals = [fx.ptr_load(sel_lds + e) for e in es]
        origs = [fx.ptr_load(sel_lds + (EXPERTS + e)) for e in es]
        pid, pw, total = merge_top6(c, vals, origs, es)
        scale = fx.Float32(c["rc"].scale) / fx.Float32(
            fx.max(total, fx.Float32(RENORM_FLOOR))
        )
        pw = pw * scale
        pid = fx.Int32((lane == TOPK).select(fx.Int32(SHARED_ID), pid))
        pw = fx.Float32((lane == TOPK).select(fx.Float32(1.0), pw))
        if const_expr("mark" in c):
            c["mark"](2)
        write_route(c, t, pid, pw)
    gpu.barrier()


@traced
def merge_top6(c, vals, orig, es):
    """The sort network and k-way merge of ``pick_top6`` on given (selection, plain) scores."""
    lane = c["lane"]
    vals, orig = list(vals), list(orig)
    idxs = [fx.Int32(e) for e in es]
    for i, j in SORT6:
        sw = vals[i] < vals[j]
        vals[i], vals[j] = sw.select(vals[j], vals[i]), sw.select(vals[i], vals[j])
        orig[i], orig[j] = sw.select(orig[j], orig[i]), sw.select(orig[i], orig[j])
        idxs[i], idxs[j] = sw.select(idxs[j], idxs[i]), sw.select(idxs[i], idxs[j])
    cursor = fx.Int32(0)
    total = fx.Float32(0.0)
    my_id = fx.Int32(0)
    my_w = fx.Float32(0.0)
    for k in range_constexpr(TOPK):
        cv = fx.Float32(float("-inf"))
        ci = fx.Int32(0)
        co = fx.Float32(0.0)
        for i in range_constexpr(EPL):
            at = cursor == i
            cv = fx.Float32(at.select(vals[i], cv))
            ci = fx.Int32(at.select(idxs[i], ci))
            co = fx.Float32(at.select(orig[i], co))
        best = _wave_max(cv)
        ball = ballot(cv == best)
        win = fx.Int32(
            (ball == fx.Int64(0)).select(fx.Int32(0), fx.Int32(fmath.cttz(ball)))
        )
        win_id = _readlane_i32(ci, win)
        won = (cursor < EPL) & (ci == win_id)
        mine = fx.Float32(won.select(co, fx.Float32(0.0)))
        w = _readlane_f32(mine, win_id & 63)
        cursor = cursor + won.select(fx.Int32(1), fx.Int32(0))
        total = total + w
        my_id = fx.Int32((lane == k).select(win_id, my_id))
        my_w = fx.Float32((lane == k).select(w, my_w))
    return my_id, my_w, total


# ---------------------------------------------------------------- hash layers
def hash_ids(c, t, k):
    """tid2eid[input_ids[t]][k] (k < 6)."""
    a = c["args"]
    if const_expr(c["rc"].ids64):
        tok = fx.Int32(
            bo.buffer_load(rsrc(a["input_ids"]), t * 2, vec_width=1, dtype=T.i32)
        )
    else:
        tok = fx.Int32(
            bo.buffer_load(rsrc(a["input_ids"]), t, vec_width=1, dtype=T.i32)
        )
    return fx.Int32(
        bo.buffer_load(rsrc(a["tid2eid"]), tok * TOPK + k, vec_width=1, dtype=T.i32)
    )


def hash_weight(x):
    """hash_topk_triton's sqrt(max(x, 0) + log(1 + exp(-|x|)))."""
    ax = fx.Float32(fx.max(x, -x))
    e = hw_exp2(-ax * fx.Float32(LOG2E))
    lg = hw_log2(fx.Float32(1.0) + e) * fx.Float32(LN2)
    sp = fx.Float32(fx.max(x, fx.Float32(0.0))) + lg
    return fx.Float32(fmath.sqrt(sp))


@traced
def stage_hash(c, t):
    """Row t of a hash layer on wave 0: the table's six experts, renormalized; shared 1 / scale."""
    lane, wave = c["lane"], c["wave"]
    if wave == 0:
        k = fx.min(lane, TOPK - 1)
        e = hash_ids(c, t, k)
        (logit,) = poll_logits(c, t, [e])
        w = hash_weight(logit)
        live = lane < TOPK
        w = fx.Float32(live.select(w, fx.Float32(0.0)))
        # tl.sum over the 8-wide block: pairwise (0+1, 2+3, 4+5, 6+7) then the tree
        ws = [_readlane_f32(w, j) for j in range(TOPK)]
        tot = ((ws[0] + ws[1]) + (ws[2] + ws[3])) + (ws[4] + ws[5])
        pw = w / tot
        pid = fx.Int32((lane == TOPK).select(fx.Int32(SHARED_ID), e))
        pw = fx.Float32(
            (lane == TOPK).select(fx.Float32(1.0) / fx.Float32(c["rc"].scale), pw)
        )
        write_route(c, t, pid, pw)


# ---------------------------------------------------------------- consumers


@traced
def load_route_table(c, ids_lds, w_lds, copy=0):
    """Every row's 7 picks from ``route`` into LDS (a thread a pick): ``ids_lds[t * 7 + k]``
    (Int32) and ``w_lds[t * 7 + k]`` (Float32), then a CTA barrier. ``copy``: which of the
    ``copies`` to poll (spread the CTAs over them, e.g. ``bid % copies``)."""
    s, tid = c["S"], c["tid"]
    n = s * PICKS
    for pas in range_constexpr(0, n, THREADS):
        i = tid + pas
        if i < n:
            (got,) = c["mb"].poll([(c["route"], (copy * n + i) * 2, 2)])
            fx.ptr_store(fx.Int32(got[0]), ids_lds + i)
            fx.ptr_store(got[1].bitcast(fx.Float32), w_lds + i)
    gpu.barrier()
