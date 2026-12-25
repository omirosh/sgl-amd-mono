# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1) phase group: the compressor / indexer projections of x (the stage launch's ``attn_comp``), as a group a
layer launch places on its resident CTAs.

The body is the stage launch's ``stages/attn_comp.build_comp`` closure ``run(c)`` moved to module level: what it closed
over (the build constants) is the explicit ``CompK`` argument, the helpers it called (``g0row``, ``g1row``,
``_store_out``, ``_store_state``) take it too. Nothing else changed: the stage helpers it calls are imported from
``stages/attn_comp.py`` (the stage launch's file, as it is). ``build_single(cfg)`` wraps the body in the stage launch's
launch shell (guard, epoch read, epoch mark / share, ``epoch_end``) so that its machine code can be checked
against the stage launch's kernel byte for byte (names masked).

Group contract (layer launch):
  - ``n_cta`` = 256 and ``resident``: every task waits on tasks of any index of the group (the reducer of a tile
    on its other parts -- lower indices --, the finisher CTAs 255 - k / 128 + k on the reducers of any index):
    the 256 tasks must run at the same time, one a CTA, with no CTA of the launch held by a wait that needs a
    later phase.
  - epoch hooks in ``c``: ``epoch_mark()`` (called once the weight loads are in flight), ``epoch_share()`` (after
    the barrier that ends the MFMAs; must set ``c["ep"]`` and ``c["mb"] = Mailbox((ep << 1) + 2)``), ``mark(slot)``
    (prof builds). A layer launch passes its own epoch through them.
  - a 1.5 GB a GPU pre-shuffled weight copy (``stages/attn_comp.shuffle_split``, HCA 14.7 MB / CSA 37.6 MB a
    layer; the ``shuf`` option) is what ``w0`` / ``w1`` point at.
"""

# no ``from __future__ import annotations``: FlyDSL reads the LDS struct's annotations as types
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import epoch_begin, epoch_end, kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    mfma_bf16,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, pair_layout
from sgl_amd_mono.common.sync import Mailbox, sreg
from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp as AC
from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_comp import (
    HIDDEN,
    KSTEP,
    Q4_DIM,
    Q4_HEADS,
    ROW_WORDS,
    TILE,
    _gld,
    _stamp,
    comp_dim_loads,
    comp_dim_math,
    comp_finish,
    icomp_finish,
    plan_pick,
    q4_compute_store,
    q4_rope_loads,
    q4_tasks,
    scratch_layout,
)

try:
    from sgl_amd_mono.common.ops import traced as _dev
except ImportError:  # the latest common runtime
    _dev = flyc.jit
try:
    from sgl_amd_mono.common.ops import clock as _clock
except ImportError:
    _clock = guard.clock

_STREAM = fx.Stream(None)
SOURCES = kernel_sources(__name__)


@dataclass(frozen=True)
class CompK:
    """The build constants the stage launch's ``run`` closed over (``build_comp``'s locals), from ``comp_consts(cfg)``."""

    cfg: object
    S: int
    NC: int
    groups: tuple
    layout: dict
    NRED: int
    NFIN: int
    ng: int
    NCOL: int
    KQ: int
    KD: int
    clay: dict
    NI: int
    KD1: int
    IFIN: int
    EPOCH_EARLY: bool
    NPF: int
    CW0: int
    IW0: int


def comp_consts(cfg) -> CompK:
    """``build_comp``'s constants for ``cfg`` (same asserts, same values)."""
    S = cfg.rows
    NC = cfg.ncol
    groups = cfg.groups
    for g in groups:
        assert g.tasks <= BLOCKS and AC.STEPS % g.parts == 0 and g.spp % WAVES == 0, g
        assert all(s.rows % TILE == 0 for s in g.segs)
    assert 1 <= S <= 2 * TILE
    bad = sorted(set(cfg.opts) - {"shuf"})
    if bad:
        raise ValueError(f"attn_comp: unknown opts {bad}")
    layout = scratch_layout(cfg)
    NRED = WAVES * 64 * 4
    NFIN = -(-S * TILE // 4) * 4
    ng = len(groups)
    NCOL = groups[0].segs[0].rows
    KQ = NCOL // 512
    KD = TILE // KQ
    clay = (
        pair_layout(
            [("y", 2 * S * 512)] + ([("z", 2 * S * 128)] if cfg.icomp else []),
            align=256,
            start=-(-max(o + n for o, n in layout.values()) // 256) * 256,
        )
        if cfg.comp
        else {}
    )
    assert not cfg.comp or 2 * S <= BLOCKS
    assert not cfg.icomp or (cfg.comp and cfg.ratio == 4 and cfg.state), (
        "v4 rides on v3's plan and state rows (CSA)"
    )
    NI = 512 // TILE
    KD1 = TILE // 4
    IFIN = BLOCKS // 2
    EPOCH_EARLY = cfg.prof
    NPF = min(S, cfg.npf) if cfg.npf > 0 else S
    CW0 = WAVES - KD
    IW0 = WAVES - KD1
    return CompK(
        cfg=cfg,
        S=S,
        NC=NC,
        groups=groups,
        layout=layout,
        NRED=NRED,
        NFIN=NFIN,
        ng=ng,
        NCOL=NCOL,
        KQ=KQ,
        KD=KD,
        clay=clay,
        NI=NI,
        KD1=KD1,
        IFIN=IFIN,
        EPOCH_EARLY=EPOCH_EARLY,
        NPF=NPF,
        CW0=CW0,
        IW0=IW0,
    )


def comp_g0row(K, tile, r):
    """Row of group 0's weight that row r of tile ``tile`` is (the stage launch's ``g0row``)."""
    if K.cfg.comp:
        return (r // K.KD) * 512 + K.KD * tile + (r % K.KD)
    return tile * TILE + r


def comp_g1row(K, tile, r):
    """Row of the indexer compressor's weight that row r of group-1 tile ``tile`` (< NI) is (the stage launch's ``g1row``)."""
    if K.cfg.icomp:
        return (r // K.KD1) * 128 + K.KD1 * tile + (r % K.KD1)
    return tile * TILE + r


@_dev
def comp_store_out(c, K, g, tile, t, r, tot):
    cfg, groups = K.cfg, K.groups
    a = c["args"]
    seg_lo = 0
    for si in range_constexpr(len(g.segs)):
        sg = g.segs[si]
        nt = sg.rows // TILE
        if (tile >= seg_lo) & (tile < seg_lo + nt):
            col = (tile - seg_lo) * TILE + r
            if const_expr(g is groups[0] and si == 0 and cfg.comp):
                col = comp_g0row(K, tile, r)
            if const_expr(len(groups) > 1 and g is groups[1] and si == 0 and cfg.icomp):
                col = comp_g1row(K, tile, r)
            if const_expr(sg.kind == "bf16"):
                bo.buffer_store(
                    fx.Float32(tot).to(fx.BFloat16),
                    rsrc(a[sg.out]),
                    t * sg.rows + col,
                )
            else:
                bo.buffer_store(tot, rsrc(a[sg.out]), t * sg.rows + col)
        seg_lo += nt


@_dev
def comp_store_state(c, K, g, tile, i, r, fin0):
    """Entry i of plan_w: state[write_loc][cols of the tile] = row ragged_id (from LDS)."""
    cfg, groups, S = K.cfg, K.groups, K.S
    a = c["args"]
    pw = c["pwv"]
    rag = fx.Int32(pw[0])
    loc = fx.Int32(pw[1])
    ok = (rag >= 0) & (rag < S) & (loc >= 0)
    ragc = fx.max(fx.min(rag, S - 1), 0)
    v = fx.ptr_load(c["fin"] + (fin0 + ragc * TILE + r))
    seg_lo = 0
    for si in range_constexpr(len(g.segs)):
        sg = g.segs[si]
        nt = sg.rows // TILE
        if const_expr(sg.state != ""):
            if ok & (tile >= seg_lo) & (tile < seg_lo + nt):
                col = (tile - seg_lo) * TILE + r
                if const_expr(g is groups[0] and si == 0 and cfg.comp):
                    col = comp_g0row(K, tile, r)
                if const_expr(
                    len(groups) > 1 and g is groups[1] and si == 0 and cfg.icomp
                ):
                    col = comp_g1row(K, tile, r)
                bo.buffer_store(v, rsrc(a[sg.state]), loc * sg.rows + col)
        seg_lo += nt


def q4_loads_cm(c, task, S, live):
    """``stages/attn_comp.q4_loads`` with the idx.q loads' cache policy from ``c["cm_iq"]`` (0 = the stage launch's; a layer
    launch where front B wrote idx.q in the same launch reads it at device scope, ``CM_DEV``)."""
    a = c["args"]
    lane = c["lane"]
    row = task * 8 + lane // 8
    tok = uniform(task * 8 // Q4_HEADS)
    sub = lane % 8
    nb = fx.Int64(live.select(fx.Int64(S * Q4_HEADS * Q4_DIM * 2), fx.Int64(0)))
    rq = rsrc(a["iq"], nb)
    base = row * (Q4_DIM // 2) + sub * 8
    cm = c.get("cm_iq", 0)
    w0 = fx.Vector(
        bo.buffer_load(rq, base, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )
    w1 = fx.Vector(
        bo.buffer_load(rq, base + 4, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )
    pos = uniform(
        fx.Int32(
            bo.buffer_load(
                rsrc(a["pos"], S * 8),
                fx.min(tok, S - 1) * 2,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
    )
    return [w0, w1, pos]


@_dev
def comp_run(c, K):
    """The stage launch's ``run(c)``: ``c["bid"]`` is the task index in the group (0 .. 255)."""
    cfg, S, NC, groups, NRED, NFIN, ng = (
        K.cfg,
        K.S,
        K.NC,
        K.groups,
        K.NRED,
        K.NFIN,
        K.ng,
    )
    KQ, KD, NI, KD1, IFIN, NPF, CW0, IW0 = (
        K.KQ,
        K.KD,
        K.NI,
        K.KD1,
        K.IFIN,
        K.NPF,
        K.CW0,
        K.IW0,
    )
    bid, tid, lane, wave = c["bid"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    cm_x = c.get(
        "cm_x", 0
    )  # A.x loads: 0 = the stage launch's policy; CM_DEV when A.x was written in this launch
    j = lane // 16
    # the write plan entry this thread stores (entry t of thread (r, t)), loaded up front: off the tail
    pwv = fx.Vector.filled(2, 0, fx.Int32)
    if const_expr(cfg.state):
        pwv = fx.Vector(
            bo.buffer_load(
                rsrc(a["planw"], S * 8),
                fx.min(tid // TILE, S - 1) * 2,
                vec_width=2,
                dtype=T.i32,
            )
        )
    c["pwv"] = pwv
    if const_expr(cfg.comp):
        # the compress plan as device-coherent vector loads, issued before the weight loads
        rpc = rsrc(a["planc"], S * 16)
        c["planraw"] = [
            fx.Vector(
                bo.buffer_load(
                    rpc, p * 4, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            for p in range(S)
        ]
    anyv = fx.Int32(0)
    pws = []
    # ---- every group's task: tile, part, the weight's address / rows / bytes (uniform)
    tasks = []
    for gi in range_constexpr(ng):
        g = groups[gi]
        live = bid < g.tasks
        task = fx.min(bid, g.tasks - 1)
        tile = task // g.parts
        part = task % g.parts
        seg_lo = 0
        w_addr = fx.Int64(a[g.segs[0].w])
        w_row0 = fx.Int32(tile * TILE)
        w_bytes = fx.Int64(g.segs[0].rows * HIDDEN * 2)
        for si in range_constexpr(1, len(g.segs)):
            seg_lo += g.segs[si - 1].rows // TILE
            ins = tile >= seg_lo
            w_addr = fx.Int64(ins.select(fx.Int64(a[g.segs[si].w]), w_addr))
            w_row0 = fx.Int32(ins.select(fx.Int32((tile - seg_lo) * TILE), w_row0))
            w_bytes = fx.Int64(
                ins.select(fx.Int64(g.segs[si].rows * HIDDEN * 2), w_bytes)
            )
        nb = fx.Int64(live.select(w_bytes, fx.Int64(0)))
        tasks.append((g, live, tile, part, w_addr, w_row0, nb))
    if const_expr(cfg.q4):
        NQ = q4_tasks(S)
        assert NQ <= BLOCKS
        qlive = (bid < NQ) & (wave == WAVES - 1)
        qtask = fx.min(bid, NQ - 1)
        qw0 = fx.Vector.filled(4, 0, fx.Int32)
        qw1 = fx.Vector.filled(4, 0, fx.Int32)
        qcw = fx.Vector.filled(4, 0, fx.Int32)
        qsw = fx.Vector.filled(4, 0, fx.Int32)
        if wave == WAVES - 1:
            qw0, qw1, qcw, qsw = q4_rope_loads(
                c, qtask, S, qlive, q4_loads_cm(c, qtask, S, qlive)
            )
        ql = (qw0, qw1, qcw, qsw)
    # ---- issue every load: weights (A, nontemporal) then x (B), a K step at a time
    rx = rsrc(a["x"], S * HIDDEN * 2)
    ops = []
    for gi in range_constexpr(ng):
        g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
        if const_expr("shuf" in cfg.opts):
            w_addr = fx.Int64(a[f"w{gi}"])
            nb = fx.Int64(
                live.select(fx.Int64(g.tasks * WAVES * g.spw * 1024), fx.Int64(0))
            )
        rw = rsrc(w_addr, nb)
        row = w_row0 + lane % TILE
        if const_expr(gi == 0 and cfg.comp):
            row = comp_g0row(K, tile, lane % TILE)
        if const_expr(gi == 1 and cfg.icomp):
            row = fx.Int32((tile < NI).select(comp_g1row(K, tile, lane % TILE), row))
        st0 = part * g.spp + wave * g.spw
        gops = []
        for i in range_constexpr(g.spw):
            k_words = (st0 + i) * (KSTEP // 2) + 4 * j
            if const_expr("shuf" in cfg.opts):
                tg = tile * g.parts + part
                av = _gld(rw, ((tg * WAVES + wave) * g.spw + i) * 256 + lane * 4, CM_NT)
            else:
                av = _gld(rw, row * ROW_WORDS + k_words, CM_NT)
            bvs = []
            for ct in range_constexpr(NC):
                t = lane % TILE + ct * TILE
                bvs.append(
                    fx.Vector(
                        bo.buffer_load(
                            rx,
                            t * ROW_WORDS + k_words,
                            vec_width=4,
                            dtype=T.i32,
                            mask=t < S,
                            cache_modifier=cm_x,
                        )
                    )
                )
            gops.append((av, bvs))
        ops.append(gops)
    # ---- every weight / x load is in flight: the epoch mark, then v3's plan and the loads it will need
    rocdl.sched_barrier(0)
    c["epoch_mark"]()
    cnt = fx.Int32(0)
    picks = []
    pre = []
    ipre = []
    if const_expr(cfg.comp):
        for p in range_constexpr(S):
            raw = c["planraw"][p]
            pws.append(
                fx.Vector.from_elements(
                    [uniform(fx.Int32(raw[e])) for e in range(4)], fx.Int32
                )
            )
        g, live, tile, part, w_addr, w_row0, nb = tasks[0]
        cnt, picks = plan_pick(pws, NPF)
        anyv = fx.Int32((cnt != 0).select(fx.Int32(1), fx.Int32(0)))
        cwok = (wave >= CW0) if CW0 + KD >= WAVES else (wave < CW0 + KD)
        iwok = (wave >= IW0) if IW0 + KD1 >= WAVES else (wave < IW0 + KD1)
        red = live & (part == g.parts - 1) & cwok
        dd = KD * tile + fx.min(fx.max(wave - CW0, 0), KD - 1)
        for k in range_constexpr(NPF):
            ok_k = picks[k][0] != 0
            pre.append(comp_dim_loads(c, picks[k][1], cfg, dd, red & ok_k))
        if const_expr(cfg.icomp):
            g1, live1, tile1, part1, w_addr1, w_row01, nb1 = tasks[1]
            red1 = live1 & (part1 == g1.parts - 1) & (tile1 < NI) & iwok
            d1 = KD1 * fx.min(tile1, NI - 1) + fx.min(fx.max(wave - IW0, 0), KD1 - 1)
            for k in range_constexpr(NPF):
                ok_k = picks[k][0] != 0
                ipre.append(
                    comp_dim_loads(
                        c, picks[k][1], cfg, d1, red1 & ok_k, 128, "st1", "iape"
                    )
                )
    if const_expr(cfg.q4):
        if qlive:
            q4_compute_store(c, qtask, S, ql, qlive)
    # ---- MFMA chains, the CTA's waves summed in LDS (wave order)
    own = []
    for gi in range_constexpr(ng):
        g = groups[gi]
        for ct in range_constexpr(NC):
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(g.spw):
                av, bvs = ops[gi][i]
                acc = mfma_bf16(
                    av.bitcast(fx.BFloat16), bvs[ct].bitcast(fx.BFloat16), acc
                )
            fx.ptr_store(
                acc, c["red"] + ((gi * NC + ct) * NRED + (wave * 64 + lane) * 4)
            )
    gpu.barrier()
    # every wave's tags from wave 0's epoch (written to LDS before the barrier, read before this CTA's mark)
    c["epoch_share"]()
    if const_expr(cfg.prof):
        c["mark"](1)
    # thread (r, t): row r of the tile, token t
    r = tid % TILE
    t = fx.min(tid // TILE, S - 1)
    ct = t // TILE
    tt = t % TILE
    active = tid < S * TILE
    for gi in range_constexpr(ng):
        src = (gi * NC + ct) * NRED + (TILE * (r // 4) + tt) * 4 + r % 4
        v = fx.ptr_load(c["red"] + src)
        for w in range_constexpr(1, WAVES):
            v = v + fx.ptr_load(c["red"] + (src + w * 256))
        own.append(v)
    # ---- publish the partials of the non-reducer parts (all groups before any poll)
    for gi in range_constexpr(ng):
        g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
        if live & (part != g.parts - 1) & active:
            c["mb"].put(
                c[f"g{gi}"], ((tile * g.parts + part) * S + t) * TILE + r, own[gi]
            )
    if const_expr(cfg.prof):
        c["mark"](2)
    # ---- the reducers: poll the other parts, sum in part order, round, store
    for gi in range_constexpr(ng):
        g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
        if live & (part == g.parts - 1):
            tot = own[gi]
            if active:
                specs = [
                    (c[f"g{gi}"], ((tile * g.parts + p) * S + t) * TILE + r, 1)
                    for p in range(g.parts - 1)
                ]
                got = c["mb"].poll(specs)
                tot = got[0][0].bitcast(fx.Float32)
                for p in range_constexpr(1, g.parts - 1):
                    tot = tot + got[p][0].bitcast(fx.Float32)
                tot = tot + own[gi]
                tot = bf16_round(tot)
                comp_store_out(c, K, g, tile, t, r, tot)
                if const_expr(cfg.state):
                    fx.ptr_store(tot, c["fin"] + (gi * NFIN + t * TILE + r))

            if const_expr(cfg.state):
                gpu.barrier()
                if active:
                    comp_store_state(c, K, g, tile, t, r, gi * NFIN)
        if const_expr(gi == 0 and cfg.comp):
            if anyv != 0:
                for k in range_constexpr(NPF):
                    if picks[k][0] != 0:
                        if live & (part == g.parts - 1) & cwok:
                            e0 = wave - CW0
                            comp_dim_math(
                                c,
                                k,
                                picks[k][1],
                                cfg,
                                S,
                                KD * tile + e0,
                                [q * KD + e0 for q in range(KQ)],
                                0,
                                pre[k],
                            )
    if const_expr(cfg.comp):
        g, live, tile, part, w_addr, w_row0, nb = tasks[0]
        if anyv != 0:
            if const_expr(cfg.prof):
                c["mark"](2)
            if const_expr(cfg.icomp):
                for k in range_constexpr(NPF):
                    if picks[k][0] != 0:
                        if live1 & (part1 == g1.parts - 1) & (tile1 < NI) & iwok:
                            e1 = wave - IW0
                            comp_dim_math(
                                c,
                                k,
                                picks[k][1],
                                cfg,
                                S,
                                KD1 * tile1 + e1,
                                [q * KD1 + e1 for q in range(4)],
                                NFIN,
                                ipre[k],
                                "cz",
                                128,
                            )
            if const_expr(NPF < S):
                if cnt > NPF:
                    guard.stop_launch()
            for k in range_constexpr(NPF):
                if bid == BLOCKS - 1 - k:
                    if picks[k][0] != 0:
                        comp_finish(c, k, picks[k][1], cfg)
            if const_expr(cfg.icomp):
                for k in range_constexpr(NPF):
                    if bid == IFIN + k:
                        if picks[k][0] != 0:
                            icomp_finish(c, k, picks[k][2], cfg)


# ---------------------------------------------------------------- projection (compP) | tail (compT)
# compP (order compP, between front A and front B): the GEMM of every group's task -- its weight / x loads, the MFMA
# chains, the CTA's 8 waves summed in LDS -- then the non-reducer parts publish their partials (the mailbox, tag
# from the layer's epoch) and every thread's own sums go to the carry (LDS kept from compP to compT on the same
# CTA). compT (order compT, after front B): the write / compress plans, 5c (CSA: idx.q is front B's), the
# block ends' prefetches, then the stage launch's reducers (poll the other parts, sum in part order, store, state rows),
# the in-place compress of the block-end dims and the finishers. The per-element arithmetic and every sum's order
# are unchanged; what moves is when the loads go out (the block ends' state / ape loads after the GEMM, not under it).
def comp_tasks(c, K):
    """Every group's task of task ``c["bid"]``: (group, live, tile, part, weight address, first row, bytes)."""
    S, groups, ng = K.S, K.groups, K.ng
    bid = c["bid"]
    a = c["args"]
    tasks = []
    for gi in range_constexpr(ng):
        g = groups[gi]
        live = bid < g.tasks
        task = fx.min(bid, g.tasks - 1)
        tile = task // g.parts
        part = task % g.parts
        seg_lo = 0
        w_addr = fx.Int64(a[g.segs[0].w])
        w_row0 = fx.Int32(tile * TILE)
        w_bytes = fx.Int64(g.segs[0].rows * HIDDEN * 2)
        for si in range_constexpr(1, len(g.segs)):
            seg_lo += g.segs[si - 1].rows // TILE
            ins = tile >= seg_lo
            w_addr = fx.Int64(ins.select(fx.Int64(a[g.segs[si].w]), w_addr))
            w_row0 = fx.Int32(ins.select(fx.Int32((tile - seg_lo) * TILE), w_row0))
            w_bytes = fx.Int64(
                ins.select(fx.Int64(g.segs[si].rows * HIDDEN * 2), w_bytes)
            )
        nb = fx.Int64(live.select(w_bytes, fx.Int64(0)))
        tasks.append((g, live, tile, part, w_addr, w_row0, nb))
    return tasks


# values front B's trace hands compP's trace on the same CTA. CSA: compP (order frontB + 2) follows front B
# on every CTA and runs the same task index (chained bases, every group 256 tasks); in resident rotation each group's
# body is straight-line code, so a value made in front B's body dominates compP's. Cleared by front B's trace.
_STASH_C: dict = {}


def compp_weight_loads(bid, wave, lane, waddrs, K, n_first=None):
    """compP's weight loads of task ``bid`` from the ``shuf`` copy (``waddrs[gi]``: group gi's copy): the same
    instructions, addresses, sizes and cache policy as ``compp_run``'s ``av`` loads, in its order: ops[gi][i].
    ``n_first``: only the first n_first of them in that order (the rest None: compP reads those itself)."""
    ops = []
    seen = 0
    for gi in range_constexpr(K.ng):
        g = K.groups[gi]
        live = bid < g.tasks
        task = fx.min(bid, g.tasks - 1)
        tile = task // g.parts
        part = task % g.parts
        nb = fx.Int64(
            live.select(fx.Int64(g.tasks * WAVES * g.spw * 1024), fx.Int64(0))
        )
        rw = rsrc(fx.Int64(waddrs[gi]), nb)
        tg = tile * g.parts + part
        gops = []
        for i in range(g.spw):
            if n_first is None or seen < n_first:
                gops.append(
                    _gld(rw, ((tg * WAVES + wave) * g.spw + i) * 256 + lane * 4, CM_NT)
                )
            else:
                gops.append(None)
            seen += 1
        ops.append(gops)
    return ops


@_dev
def compp_run(c, K):
    """compP on task ``c["bid"]``: loads, MFMA chains, LDS sums, the non-reducer partials out, own sums -> carry
    (``c["carry"]``: f32 [ng][512], thread tid's at gi * 512 + tid)."""
    cfg, S, NC, groups, NRED, ng, NI = K.cfg, K.S, K.NC, K.groups, K.NRED, K.ng, K.NI
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    a = c["args"]
    cm_x = c.get("cm_x", 0)
    pre_av = c.get(
        "pre_av"
    )  # the weights front B read for this task (compp_weight_loads), or None
    j = lane // 16
    tasks = comp_tasks(c, K)
    rx = rsrc(a["x"], S * HIDDEN * 2)
    ops = []
    for gi in range_constexpr(ng):
        g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
        if const_expr("shuf" in cfg.opts):
            w_addr = fx.Int64(a[f"w{gi}"])
            nb = fx.Int64(
                live.select(fx.Int64(g.tasks * WAVES * g.spw * 1024), fx.Int64(0))
            )
        rw = rsrc(w_addr, nb)
        row = w_row0 + lane % TILE
        if const_expr(gi == 0 and cfg.comp):
            row = comp_g0row(K, tile, lane % TILE)
        if const_expr(gi == 1 and cfg.icomp):
            row = fx.Int32((tile < NI).select(comp_g1row(K, tile, lane % TILE), row))
        st0 = part * g.spp + wave * g.spw
        gops = []
        for i in range_constexpr(g.spw):
            k_words = (st0 + i) * (KSTEP // 2) + 4 * j
            if const_expr(pre_av is not None and pre_av[gi][i] is not None):
                av = pre_av[gi][i]
            elif const_expr("shuf" in cfg.opts):
                tg = tile * g.parts + part
                av = _gld(rw, ((tg * WAVES + wave) * g.spw + i) * 256 + lane * 4, CM_NT)
            else:
                av = _gld(rw, row * ROW_WORDS + k_words, CM_NT)
            bvs = []
            for ct in range_constexpr(NC):
                t = lane % TILE + ct * TILE
                bvs.append(
                    fx.Vector(
                        bo.buffer_load(
                            rx,
                            t * ROW_WORDS + k_words,
                            vec_width=4,
                            dtype=T.i32,
                            mask=t < S,
                            cache_modifier=cm_x,
                        )
                    )
                )
            gops.append((av, bvs))
        ops.append(gops)
    rocdl.sched_barrier(0)
    for gi in range_constexpr(ng):
        g = groups[gi]
        for ct in range_constexpr(NC):
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(g.spw):
                av, bvs = ops[gi][i]
                acc = mfma_bf16(
                    av.bitcast(fx.BFloat16), bvs[ct].bitcast(fx.BFloat16), acc
                )
            fx.ptr_store(
                acc, c["red"] + ((gi * NC + ct) * NRED + (wave * 64 + lane) * 4)
            )
    gpu.barrier()
    r = tid % TILE
    t = fx.min(tid // TILE, S - 1)
    ct = t // TILE
    tt = t % TILE
    active = tid < S * TILE
    own = []
    for gi in range_constexpr(ng):
        src = (gi * NC + ct) * NRED + (TILE * (r // 4) + tt) * 4 + r % 4
        v = fx.ptr_load(c["red"] + src)
        for w in range_constexpr(1, WAVES):
            v = v + fx.ptr_load(c["red"] + (src + w * 256))
        own.append(v)
        fx.ptr_store(v, c["carry"] + (gi * THREADS + tid))
    for gi in range_constexpr(ng):
        g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
        pub = live & (part != g.parts - 1) & active
        if pub:
            c["mb"].put(
                c[f"g{gi}"], ((tile * g.parts + part) * S + t) * TILE + r, own[gi]
            )


# which compT task hosts which 5c task (the indexer query's RoPE / Hadamard / FP4 on wave 7, CSA). The stage launches ran
# 5c task k on task k (0 .. NQ - 1). Every 7th task there (7 t + 6) reduces an indexer tile whose in-place compress the
# indexer finisher (tasks 128 + k) waits for -- and that finisher ends the CSA launch -- and every odd one reduces a
# compressor tile (the other finisher's input). A reducer's state store waits at a CTA barrier for all 8 waves, so 5c on
# its wave 7 delays it; on a task that reduces nothing 5c delays nothing. This runs
# 5c task k on the k-th task (in task order) that reduces nothing and finishes nothing: even (the compressor's 2 parts),
# not 7 t + 6 (the indexer's 7 parts), not a finisher. Same 5c tasks, same arithmetic; only the CTA that runs each.
def q4_host(K, bid, NQ):
    """(task ``bid`` hosts a 5c task, which one) -- traced; the formula is checked against the plain list at trace time."""
    g0, g1 = K.groups[0], K.groups[1]
    assert g0.parts == 2 and g1.parts == 7, (g0.parts, g1.parts)
    fins = set(range(K.IFIN, K.IFIN + K.NPF)) | set(range(BLOCKS - K.NPF, BLOCKS))
    free = [
        u for u in range(BLOCKS) if u % 2 == 0 and u % 7 != 6
    ]  # period 14: offsets 0, 2, 4, 8, 10, 12
    skip = [u for u in sorted(fins) if u in free]
    hosts = [u for u in free if u not in fins][:NQ]
    assert len(hosts) == NQ, (len(hosts), NQ)

    def rank_py(u):
        m, off = divmod(u, 14)
        return 6 * m + off // 2 - (1 if off > 6 else 0) - sum(1 for e in skip if u > e)

    got = [u for u in range(BLOCKS) if u in free and u not in fins and rank_py(u) < NQ]
    assert got == hosts and [rank_py(u) for u in hosts] == list(range(NQ)), (got, hosts)
    m = bid // 14
    off = bid % 14
    ok = ((off % 2) == 0) & (off != 6)
    rank = m * 6 + off // 2 - fx.Int32((off > 6).select(fx.Int32(1), fx.Int32(0)))
    for e in skip:
        ok = ok & (bid != e)
        rank = rank - fx.Int32((bid > e).select(fx.Int32(1), fx.Int32(0)))
    ok = ok & (rank < NQ)
    return ok, fx.min(fx.max(rank, 0), NQ - 1)


@_dev
def compt_run(c, K):
    """compT on task ``c["bid"]`` (the same CTA ran compP's task ``c["bid"]``; its own sums are in the carry)."""
    cfg, S, NC, groups, NFIN, ng = K.cfg, K.S, K.NC, K.groups, K.NFIN, K.ng
    KQ, KD, NI, KD1, IFIN, NPF, CW0, IW0 = (
        K.KQ,
        K.KD,
        K.NI,
        K.KD1,
        K.IFIN,
        K.NPF,
        K.CW0,
        K.IW0,
    )
    bid, tid, lane, wave = c["bid"], c["tid"], c["lane"], c["wave"]
    a = c["args"]
    pwv = fx.Vector.filled(2, 0, fx.Int32)
    if const_expr(cfg.state):
        pwv = fx.Vector(
            bo.buffer_load(
                rsrc(a["planw"], S * 8),
                fx.min(tid // TILE, S - 1) * 2,
                vec_width=2,
                dtype=T.i32,
            )
        )
    c["pwv"] = pwv
    if const_expr(cfg.comp):
        rpc = rsrc(a["planc"], S * 16)
        c["planraw"] = [
            fx.Vector(
                bo.buffer_load(
                    rpc, p * 4, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            for p in range(S)
        ]
    anyv = fx.Int32(0)
    pws = []
    tasks = comp_tasks(c, K)
    if const_expr(cfg.q4):
        NQ = q4_tasks(S)
        assert NQ <= BLOCKS
        qok, qtask = q4_host(
            K, bid, NQ
        )  # 5c on tasks that reduce nothing (the stage launches: tasks 0 .. NQ - 1)
        qlive = qok & (wave == WAVES - 1)
        qw0 = fx.Vector.filled(4, 0, fx.Int32)
        qw1 = fx.Vector.filled(4, 0, fx.Int32)
        qcw = fx.Vector.filled(4, 0, fx.Int32)
        qsw = fx.Vector.filled(4, 0, fx.Int32)
        if wave == WAVES - 1:
            qw0, qw1, qcw, qsw = q4_rope_loads(
                c, qtask, S, qlive, q4_loads_cm(c, qtask, S, qlive)
            )
        ql = (qw0, qw1, qcw, qsw)
    rocdl.sched_barrier(0)
    cnt = fx.Int32(0)
    picks = []
    pre = []
    ipre = []
    if const_expr(cfg.comp):
        for p in range_constexpr(S):
            raw = c["planraw"][p]
            pws.append(
                fx.Vector.from_elements(
                    [uniform(fx.Int32(raw[e])) for e in range(4)], fx.Int32
                )
            )
        g, live, tile, part, w_addr, w_row0, nb = tasks[0]
        cnt, picks = plan_pick(pws, NPF)
        anyv = fx.Int32((cnt != 0).select(fx.Int32(1), fx.Int32(0)))
        cwok = (wave >= CW0) if CW0 + KD >= WAVES else (wave < CW0 + KD)
        iwok = (wave >= IW0) if IW0 + KD1 >= WAVES else (wave < IW0 + KD1)
        red = live & (part == g.parts - 1) & cwok
        dd = KD * tile + fx.min(fx.max(wave - CW0, 0), KD - 1)
        for k in range_constexpr(NPF):
            ok_k = picks[k][0] != 0
            pre.append(comp_dim_loads(c, picks[k][1], cfg, dd, red & ok_k))
        if const_expr(cfg.icomp):
            g1, live1, tile1, part1, w_addr1, w_row01, nb1 = tasks[1]
            red1 = live1 & (part1 == g1.parts - 1) & (tile1 < NI) & iwok
            d1 = KD1 * fx.min(tile1, NI - 1) + fx.min(fx.max(wave - IW0, 0), KD1 - 1)
            for k in range_constexpr(NPF):
                ok_k = picks[k][0] != 0
                ipre.append(
                    comp_dim_loads(
                        c, picks[k][1], cfg, d1, red1 & ok_k, 128, "st1", "iape"
                    )
                )
    if const_expr(cfg.q4):
        if qlive:
            q4_compute_store(c, qtask, S, ql, qlive)
    r = tid % TILE
    t = fx.min(tid // TILE, S - 1)
    active = tid < S * TILE
    own = []
    for gi in range_constexpr(ng):
        own.append(fx.ptr_load(c["carry"] + (gi * THREADS + tid)))
    for gi in range_constexpr(ng):
        g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
        if live & (part == g.parts - 1):
            tot = own[gi]
            if active:
                specs = [
                    (c[f"g{gi}"], ((tile * g.parts + p) * S + t) * TILE + r, 1)
                    for p in range(
                        g.parts - 1
                    )  # the poll leaves the carried own part out
                ]
                got = c["mb"].poll(specs)
                tot = got[0][0].bitcast(fx.Float32)
                for p in range_constexpr(1, g.parts - 1):
                    tot = tot + got[p][0].bitcast(fx.Float32)
                tot = tot + own[gi]
                tot = bf16_round(tot)
                comp_store_out(c, K, g, tile, t, r, tot)
                if const_expr(cfg.state):
                    fx.ptr_store(tot, c["fin"] + (gi * NFIN + t * TILE + r))

            if const_expr(cfg.state):
                gpu.barrier()
                if active:
                    comp_store_state(c, K, g, tile, t, r, gi * NFIN)
        if const_expr(gi == 0 and cfg.comp and not cfg.icomp):
            if anyv != 0:
                for k in range_constexpr(NPF):
                    if picks[k][0] != 0:
                        if live & (part == g.parts - 1) & cwok:
                            e0 = wave - CW0
                            comp_dim_math(
                                c,
                                k,
                                picks[k][1],
                                cfg,
                                S,
                                KD * tile + e0,
                                [q * KD + e0 for q in range(KQ)],
                                0,
                                pre[k],
                            )
    if const_expr(cfg.comp):
        g, live, tile, part, w_addr, w_row0, nb = tasks[0]
        if anyv != 0:
            if const_expr(cfg.icomp):
                for k in range_constexpr(NPF):
                    if picks[k][0] != 0:
                        if live1 & (part1 == g1.parts - 1) & (tile1 < NI) & iwok:
                            e1 = wave - IW0
                            comp_dim_math(
                                c,
                                k,
                                picks[k][1],
                                cfg,
                                S,
                                KD1 * tile1 + e1,
                                [q * KD1 + e1 for q in range(4)],
                                NFIN,
                                ipre[k],
                                "cz",
                                128,
                            )
                # CSA: the compressor's in-place dims of this task after the indexer's, not between the
                # two reducers. The indexer finisher (tasks 128 + k) ends the CSA launch and waits for the indexer
                # dims; on a task that reduces both a compressor tile and an indexer tile (odd 7 t + 6) the compressor's
                # dim math (waves 4-7) held the indexer reducer's state barrier and then the indexer dims (the same
                # waves). The compressor finisher (255 - k) has slack. Same math, same values.
                for k in range_constexpr(NPF):
                    if picks[k][0] != 0:
                        if live & (part == g.parts - 1) & cwok:
                            e0 = wave - CW0
                            comp_dim_math(
                                c,
                                k,
                                picks[k][1],
                                cfg,
                                S,
                                KD * tile + e0,
                                [q * KD + e0 for q in range(KQ)],
                                0,
                                pre[k],
                            )
            if const_expr(NPF < S):
                if cnt > NPF:
                    guard.stop_launch()
            for k in range_constexpr(NPF):
                if bid == BLOCKS - 1 - k:
                    if picks[k][0] != 0:
                        comp_finish(c, k, picks[k][1], cfg)
            if const_expr(cfg.icomp):
                for k in range_constexpr(NPF):
                    if bid == IFIN + k:
                        if picks[k][0] != 0:
                            icomp_finish(c, k, picks[k][2], cfg)


def compp_lds(K):
    """compP's LDS: the waves' MFMA sums (the stage launch's ``red``)."""
    ng, NC, NRED = K.ng, K.NC, K.NRED

    @fx.struct
    class CompPLds:
        red: fx.Array[fx.Float32, ng * NC * NRED, 16]

    return CompPLds


def compt_lds(K):
    """compT's LDS: the stage launch's ``fin``, ``cps`` (``epo`` is not needed: the layer's epoch)."""
    cfg, ng, NFIN = K.cfg, K.ng, K.NFIN

    @fx.struct
    class CompTLds:
        fin: fx.Array[fx.Float32, ng * NFIN, 16]
        cps: fx.Array[fx.Float32, 3 * WAVES * 64 if cfg.comp else 4, 16]

    return CompTLds


def comp_carry_lds(K):
    """The carry from compP to compT: every thread's own sums, f32 [ng][512]."""
    ng = K.ng

    @fx.struct
    class CompCarry:
        own: fx.Array[fx.Float32, ng * THREADS, 16]

    return CompCarry


def comp_lds(K):
    """The group's LDS (the stage launch's ``Smem``)."""
    cfg, ng, NC, NRED, NFIN = K.cfg, K.ng, K.NC, K.NRED, K.NFIN

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, ng * NC * NRED, 16]
        fin: fx.Array[fx.Float32, ng * NFIN, 16]
        cps: fx.Array[fx.Float32, 3 * WAVES * 64 if cfg.comp else 4, 16]
        epo: fx.Array[fx.Int32, 16, 16]

    return Smem


ARGS = (
    "x",
    "w0",
    "w1",
    "w2",
    "o0",
    "o1",
    "o2",
    "st0",
    "st1",
    "planw",
    "scratch",
    "epoch",
    "stamps",
    "iq",
    "qpos",
    "qcos",
    "qsin",
    "q4o",
    "qso",
    "planc",
    "oloc",
    "ape",
    "normw",
    "freqs",
    "ukv",
    "ukvr",
    "iape",
    "inormw",
    "ikv",
    "iks",
    "ipos",
    "islot",
)  # the stage launch's kernel arguments, in its order


def comp_args_dict(v):
    """The body's ``c["args"]`` from the kernel arguments ``v`` (name -> value, the stage launch's names)."""
    return {
        "x": v["x"],
        "w0": v["w0"],
        "w1": v["w1"],
        "w2": v["w2"],
        "o0": v["o0"],
        "o1": v["o1"],
        "o2": v["o2"],
        "st0": v["st0"],
        "st1": v["st1"],
        "planw": v["planw"],
        "iq": v["iq"],
        "pos": v["qpos"],
        "cos": v["qcos"],
        "sin": v["qsin"],
        "q4": v["q4o"],
        "qs": v["qso"],
        "planc": v["planc"],
        "oloc": v["oloc"],
        "ape": v["ape"],
        "normw": v["normw"],
        "freqs": v["freqs"],
        "ukv": v["ukv"],
        "ukvr": v["ukvr"],
        "iape": v["iape"],
        "inormw": v["inormw"],
        "ikv": v["ikv"],
        "iks": v["iks"],
        "ipos": v["ipos"],
        "islot": v["islot"],
        "epoch": v["epoch"],
    }


# ---------------------------------------------------------------- one group alone = the stage launch
def build_single(cfg, stem="dsv4_ka_comp"):
    """The stage launch's ``build_comp(cfg)`` launch with the module-level body: same arguments, same shell."""
    K = comp_consts(cfg)
    S = K.S
    Smem = comp_lds(K)
    name = kernel_symbol(
        stem,
        s=S,
        r=cfg.ratio,
        st=int(cfg.state),
        p=int(cfg.prof),
        q=int(cfg.q4),
        c=int(cfg.comp) + int(cfg.icomp),
    )
    keyed = (
        S,
        cfg.ratio,
        cfg.state,
        cfg.prof,
        cfg.q4,
        cfg.comp,
        cfg.opts,
        cfg.npf,
        cfg.icomp,
        SOURCES,
        stem,
    )
    layout = K.layout
    clay = K.clay
    EPOCH_EARLY = K.EPOCH_EARLY

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kcomp(
        x: Int64,
        w0: Int64,
        w1: Int64,
        w2: Int64,
        o0: Int64,
        o1: Int64,
        o2: Int64,
        st0: Int64,
        st1: Int64,
        planw: Int64,
        scratch: Int64,
        epoch: Int64,
        stamps: Int64,
        iq: Int64,
        qpos: Int64,
        qcos: Int64,
        qsin: Int64,
        q4o: Int64,
        qso: Int64,
        planc: Int64,
        oloc: Int64,
        ape: Int64,
        normw: Int64,
        freqs: Int64,
        ukv: Int64,
        ukvr: Int64,
        iape: Int64,
        inormw: Int64,
        ikv: Int64,
        iks: Int64,
        ipos: Int64,
        islot: Int64,
    ):
        _ = keyed
        with guard.scope(guard.Guard(epoch)):
            bid = fx.Int32(fx.block_idx.x)
            tid = fx.Int32(fx.thread_idx.x)
            lds = fx.SharedAllocator().allocate(Smem).peek()
            t0 = _clock()
            c = {
                "bid": bid,
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "red": lds.red.ptr,
                "fin": lds.fin.ptr,
                "args": {
                    "x": x,
                    "w0": w0,
                    "w1": w1,
                    "w2": w2,
                    "o0": o0,
                    "o1": o1,
                    "o2": o2,
                    "st0": st0,
                    "st1": st1,
                    "planw": planw,
                    "iq": iq,
                    "pos": qpos,
                    "cos": qcos,
                    "sin": qsin,
                    "q4": q4o,
                    "qs": qso,
                    "planc": planc,
                    "oloc": oloc,
                    "ape": ape,
                    "normw": normw,
                    "freqs": freqs,
                    "ukv": ukv,
                    "ukvr": ukvr,
                    "iape": iape,
                    "inormw": inormw,
                    "ikv": ikv,
                    "iks": iks,
                    "ipos": ipos,
                    "islot": islot,
                    "epoch": epoch,
                },
            }
            for region, (off, _n) in layout.items():
                c[region] = sreg(scratch, off, region)
            if const_expr(cfg.comp):
                c["cy"] = sreg(scratch, clay["y"][0], "cy")
                c["cps"] = lds.cps.ptr
            if const_expr(cfg.icomp):
                c["cz"] = sreg(scratch, clay["z"][0], "cz")

            c["epo"] = lds.epo.ptr
            ep_bytes = fx.Int64((tid < 64).select(fx.Int64(64), fx.Int64(0)))
            if const_expr(not EPOCH_EARLY):
                c["epraw"] = fx.Int32(
                    bo.buffer_load(
                        rsrc(epoch, ep_bytes),
                        0,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )

            def take_epoch():
                ep1 = uniform(c["epraw"])
                fx.ptr_store(ep1, c["epo"] + c["wave"])
                c["ep"] = ep1
                c["mb"] = Mailbox((ep1 << 1) + 2)
                epoch_begin({"bid": bid, "tid": tid}, epoch, ep1)

            def share_epoch():
                ep2 = uniform(fx.Int32(fx.ptr_load(c["epo"] + 0)))
                c["ep"] = ep2
                c["mb"] = Mailbox((ep2 << 1) + 2)

            c["epoch_share"] = share_epoch
            if const_expr(EPOCH_EARLY):
                ep0 = uniform(
                    fx.Int32(
                        bo.buffer_load(
                            rsrc(epoch, ep_bytes), 0, vec_width=1, dtype=T.i32
                        )
                    )
                )
                fx.ptr_store(ep0, c["epo"] + c["wave"])
                epoch_begin({"bid": bid, "tid": tid}, epoch, ep0)
                c["ep"] = ep0
                c["mb"] = Mailbox((ep0 << 1) + 2)
                c["epoch_mark"] = lambda: None
            else:
                c["epoch_mark"] = take_epoch

            def mark(slot):
                clk = _clock()
                if tid == 0:
                    _stamp(stamps, c["ep"], bid, slot, clk)

            c["mark"] = mark
            comp_run(c, K)
            if const_expr(cfg.prof):
                t1 = _clock()
                if tid == 0:
                    _stamp(stamps, c["ep"], bid, 0, t0)
                    _stamp(stamps, c["ep"], bid, 3, t1)
            epoch_end({"bid": bid, "tid": tid}, epoch, c["ep"])

    @flyc.jit
    def launch(
        x: Int64,
        w0: Int64,
        w1: Int64,
        w2: Int64,
        o0: Int64,
        o1: Int64,
        o2: Int64,
        st0: Int64,
        st1: Int64,
        planw: Int64,
        scratch: Int64,
        epoch: Int64,
        stamps: Int64,
        iq: Int64,
        qpos: Int64,
        qcos: Int64,
        qsin: Int64,
        q4o: Int64,
        qso: Int64,
        planc: Int64,
        oloc: Int64,
        ape: Int64,
        normw: Int64,
        freqs: Int64,
        ukv: Int64,
        ukvr: Int64,
        iape: Int64,
        inormw: Int64,
        ikv: Int64,
        iks: Int64,
        ipos: Int64,
        islot: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kcomp(
            x,
            w0,
            w1,
            w2,
            o0,
            o1,
            o2,
            st0,
            st1,
            planw,
            scratch,
            epoch,
            stamps,
            iq,
            qpos,
            qcos,
            qsin,
            q4o,
            qso,
            planc,
            oloc,
            ape,
            normw,
            freqs,
            ukv,
            ukvr,
            iape,
            inormw,
            ikv,
            iks,
            ipos,
            islot,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- the group of a layer launch
try:  # the assembler's runtime (the layer launch's groups below need it)
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR  # noqa: F401
except ImportError:  # the single-launch builds above do not need it
    LR = None

from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_comp import (  # noqa: E402
    CompConfig,
    comp_npf,
)
from sgl_amd_mono.deepseek_v4.gfx950.t1 import (  # noqa: E402  (the shared-argument tables)
    pre_boundary as PM,
)

COMP_ARGS = tuple(n for n in ARGS if n not in ("scratch", "epoch", "stamps"))


def comp_cfg(rows: int, ratio: int, tokens: int = 7) -> CompConfig:
    """The stage launch's configuration with both compressors' block tails: the
    projections, the state rows, the block ends in the launch (HCA config B; CSA config C with 5c and the
    indexer's block ends), the pre-shuffled weight copy."""
    csa = ratio == 4
    return CompConfig(
        rows=rows,
        ratio=ratio,
        state=True,
        prof=False,
        q4=csa,
        comp=True,
        opts=("shuf",),
        npf=comp_npf(rows, tokens, ratio),
        icomp=csa,
    )


class _BoDev:
    """``buffer_ops`` with device scope where a store gave the default policy (loads and the rest pass through)."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def buffer_store(self, v, r, off, *a, cache_modifier=0, **kw):
        return self._real.buffer_store(
            v,
            r,
            off,
            *a,
            cache_modifier=cache_modifier if cache_modifier else CM_DEV,
            **kw,
        )


def swap_bo(dev):
    """Trace time: the stores of this module and of ``stages/attn_comp`` (5c, the block ends' finishers) at device
    scope (``dev``) or as the stage launches had them; returns nothing (call again with False to restore)."""
    import sys

    me = sys.modules[__name__]
    real = getattr(me, "_BO_REAL", None)
    if real is None:
        real = me._BO_REAL = bo
    proxy = _BoDev(real) if dev else real
    me.bo = proxy
    AC.bo = proxy


# ---------------------------------------------------------------- the groups
def comp_mb_bytes(K):
    """(compP's mailbox bytes: the split-K partial regions g0 / g1; compT's: the block-end regions cy / cz)."""
    p = max(o + n for o, n in K.layout.values())
    if not K.cfg.comp:
        return p, 0
    t0 = min(o for o, _n in K.clay.values())
    return p, max(o + n for o, n in K.clay.values()) - t0


def comp_regions_split(cc, K, mb_p, mb_t):
    """The mailbox regions with compP's (g0 / g1) in ``mb_p`` and compT's (cy / cz) in ``mb_t``."""
    for region, (off, _n) in K.layout.items():
        cc[region] = sreg(mb_p, off, region)
    if K.cfg.comp:
        t0 = min(o for o, _n in K.clay.values())
        cc["cy"] = sreg(mb_t, K.clay["y"][0] - t0, "cy")
        if K.cfg.icomp:
            cc["cz"] = sreg(mb_t, K.clay["z"][0] - t0, "cz")


def _comp_ctx2(c, u, K, ep, group):
    v = PM.local_args(group, c["a"], COMP_ARGS)
    for n in COMP_ARGS:
        if n not in v:
            v[n] = fx.Int64(0)
    v["epoch"] = 0
    cc = {
        "bid": u,
        "tid": c["tid"],
        "lane": c["lane"],
        "wave": c["wave"],
        "args": comp_args_dict(v),
        "cm_x": CM_DEV,
        "cm_iq": CM_DEV,
        "ep": ep,
        "mb": Mailbox((ep << 1) + 2),
    }
    return cc


def _carry_ptr(c):
    """The carry ``comp_own``'s LDS address."""
    return c["carry"]["comp_own"].own.ptr


@_dev
def compp_body(c, u):
    """Group ``compp`` (order compP): wait for A.x (bnda's rows; front A on this CTA waited for them already),
    then the projection of task u (``compp_run``)."""
    key = c["key"]
    K = comp_consts(comp_cfg(c["S"], key.ratio, key.tokens))
    # no boundary A in this span (the need is optional and was dropped): skip the wait (LR.wait raises
    # when every source of a wait was dropped)
    if const_expr(PM.in_launch(c, "bnda")):
        LR.wait(c, "bnda", u)
    cc = _comp_ctx2(c, u, K, c["ep"], "compp")
    cc["red"] = c["lds"].red.ptr
    cc["carry"] = _carry_ptr(c)
    comp_regions_split(cc, K, LR.buf(c, "compp_mb"), LR.buf(c, "compp_mb"))
    if const_expr("shuf" in K.cfg.opts):
        cc["pre_av"] = _STASH_C.pop(
            "wc", None
        )  # CSA: front B on this CTA read compP's weights
    compp_run(cc, K)


@_dev
def compt_body(c, u):
    """Group ``compt`` (order compT): CSA waits for all of front B (5c reads idx.q); then the tail of task u
    (``compt_run``; the partials of the other parts come through compP's mailbox: polling it is the wait)."""
    key = c["key"]
    K = comp_consts(comp_cfg(c["S"], key.ratio, key.tokens))
    if const_expr(K.cfg.q4):
        # idx.q (front B's) is read only by 5c, and 5c runs on the tasks ``q4_host`` picks: the other
        # tasks -- every reducer and finisher among them -- spend no device-scope poll round trip before their
        # reducer work. The barrier a wait ends with stays on every task.
        qok, _qt = q4_host(K, u, q4_tasks(K.S))
        if qok:
            LR.wait(c, "frontb", u)
        else:
            gpu.barrier()
    cc = _comp_ctx2(c, u, K, c["ep"], "compt")
    cc["fin"] = c["lds"].fin.ptr
    cc["cps"] = c["lds"].cps.ptr
    cc["carry"] = _carry_ptr(c)
    comp_regions_split(cc, K, LR.buf(c, "compp_mb"), LR.buf(c, "compt_mb"))
    # every store of compT at device scope: idx.weights / q_fp4 / q_scale, this step's compressed KV row and index-K
    # page are read by index / attn in the same launch
    swap_bo(True)
    compt_run(cc, K)
    swap_bo(False)


COMPP_ARGS = ("x", "w0", "w1", "w2")
COMPT_ARGS = tuple(n for n in COMP_ARGS if n not in ("x", "w0", "w1", "w2"))


def comp_groups_l2(key):
    """``compp`` (order compP, 256 tasks, no wait inside: its loads, MFMAs, the partials out) and ``compt``
    (order compT, 256 tasks, resident: the reducers poll compP's partials of lower tasks, the finishers
    255 - k / 128 + k poll the reducers of any task). The carry ``comp_own`` (f32 [ng][512]) goes from compP's
    task u to compT's task u (the two groups have the same base: the same CTA, in the resident placement)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_boundary as PM
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    S = key.batch * key.tokens
    cfg = comp_cfg(S, key.ratio, key.tokens)
    K = comp_consts(cfg)
    nb_p, nb_t = comp_mb_bytes(K)
    needs_t = [LA.Need("frontb", "all", label="idx.q")] if cfg.q4 else []
    carries = (
        LA.Carry(
            "comp_own",
            lds=comp_carry_lds(K),
            writer="compp",
            readers=("compt",),
            task_map=lambda u: u,
        ),
    )
    return [
        LA.Group(
            name="compp",
            # Where compP sits depends on the layer kind. Front B waits for all 256 front A tasks, and an HCA
            # compP task is short enough to fill that hand-off: order 25, between front A and front B. A CSA
            # compP task is longer (143 KB of weights, HBM-bound): in that slot it delays front B, and CSA's
            # compT then waits on every CTA for idx.q (5c), so it runs after front B (order 32). compT (35)
            # follows compP on the same CTA either way (the carry's task u -> task u holds: chained bases,
            # every group 256 tasks).
            order=LA.SEG["compP"] if key.ratio == 128 else LA.SEG["frontB"] + 2,
            n_cta=BLOCKS,
            lds=compp_lds(K),
            args=PM.decl_args("compp", COMPP_ARGS),
            body=compp_body,
            # front A on this CTA waited for the same row tasks (chained bases, both 256 tasks; its wait is
            # under trace-time conditions only), so the assembler drops this poll where the cover holds (the assembler's
            # implied_by): compP's loads do not go out a device-scope round trip late.
            needs=(
                LA.Need(
                    "bnda",
                    PM.bnda_rows(key),
                    label="A.x",
                    optional=True,
                    implied_by="fronta",
                ),
            ),
            gives=(LA.Give("compp_mb", "mbox", nbytes=nb_p, readers=("compt",)),),
            resident=False,
            carry=carries,
        ),
        LA.Group(
            name="compt",
            # HCA's compT needs nothing of front B (CSA's waits for idx.q), so it runs right after compP
            # (order 26; the carry's task u -> task u still holds: 256-task groups chained), and front B -- whose
            # LASTC CTAs and boundary A's row CTAs end the HCA launch -- is the last group of the span.
            order=(LA.SEG["compP"] + 1) if key.ratio == 128 else LA.SEG["compT"],
            n_cta=BLOCKS,
            lds=compt_lds(K),
            args=PM.decl_args("compt", COMPT_ARGS),
            body=compt_body,
            needs=tuple(needs_t),
            gives=(
                LA.Give("compt_mb", "mbox", nbytes=max(nb_t, 256), readers=("compt",)),
                LA.Give(
                    "comp_rows", "pool", nbytes=0, arg="ukv", readers=("attn", "index")
                ),
            )
            + (
                (LA.Give("index_k", "pool", nbytes=0, arg="ikv", readers=("index",)),)
                if cfg.icomp
                else ()
            ),
            resident=True,
        ),
    ]


def register():
    """Register the compressor's groups (compP | compT) with the assembler (``span_plan.register``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_binders

    pre_binders.register_binders()
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    LA.register(LA.SEG["compP"], LA.SEG["compT"], comp_groups_l2)
