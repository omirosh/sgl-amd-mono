# SPDX-License-Identifier: Apache-2.0
"""``attn_comp``: the bf16 projections of x in DeepSeek-V4-Pro's compressor / indexer, one launch.

Stock (HIP, TP8) runs these as separate aiter bf16 GEMMs (``tgemm.mm`` -> FlyDSL
hgemm), each followed by a torch ``.float()``:

- HCA layers: ``kv_score = x @ compressor.wkv_gate^T``  [S, 1024] (14.68 MB of weight)
- CSA layers: ``kv_score``  [S, 2048] (29.36 MB), the indexer's compressor
  ``idx.kv_score = x @ indexer.compressor.wkv_gate^T``  [S, 512] (7.34 MB) and
  ``idx.weights = x @ indexer.weights_proj^T``  [S, 64] bf16 (0.92 MB)

Stock's GEMM output is bf16 (``otype=x.dtype``) and the kv scores are that bf16
widened to fp32; here every output element is one fp32 sum rounded once to bf16
(RNE), stored as fp32 (kv scores) or bf16 (indexer weights).

One launch, 256 CTAs x 512 threads. The weights are cut into row tiles of 16
(the MFMA's M; ``mfma_f32_16x16x32_bf16``, x's S rows ride the 16 columns, a
second column tile past 16 rows) and the K axis (7168 = 224 steps of 32) into
``parts``; a task is (tile, part) and each CTA runs one task of each group:

- HCA: one group, 64 tiles x 4 parts (56 K steps, 7 a wave).
- CSA: group 0 = wkv_gate, 128 tiles x 2 parts (14 steps a wave); group 1 =
  the indexer compressor's 32 tiles then weights_proj's 4 tiles, x 7 parts
  (4 steps a wave), on CTAs 0 .. 251.

Every wave issues all of its weight (nontemporal) and x loads at once, chains
its MFMAs, and the CTA sums its 8 waves in LDS in wave order. The task of part
``parts - 1`` is the tile's reducer: the other parts publish their partials as
tagged pairs (``Mailbox``, device scope), the reducer polls them, adds the
parts in part order, rounds and stores. Every CTA publishes all its partials
before it polls any, so no reducer waits on a CTA that waits on it.

``state=True`` (v2) also writes the compress state rows stock's write kernel
(``FlashCompress{4,128}Kernel`` prefill write) stores: for each valid entry of
the prefill write plan (``plan_w`` [S, 8] u8: u32 ragged_id, i32 write_loc;
ragged_id == -1 is a padding entry) the reducer stores its 16 columns of input
row ``ragged_id`` at state row ``write_loc``; stock's compress kernel then runs
with an empty write plan. The state row layout is the kv_score row's (kv | score,
CSA: kv overlap | kv | score overlap | score), so the row is a copy.

``q4=True`` (CSA) also runs 5c, the indexer query's RoPE + Hadamard + FP4 quant,
bit for bit aiter's ``rope_hadamard_rotate_activation_fp4quant_kernel``, as wave
tasks beside the GEMM (``q4_loads`` / ``q4_compute_store``).

``comp=True`` (v3) also does the attention compressor's block ends in the launch
(stock: ``compress_forward`` + ``compress_norm_rope_store``), only on a step that
has a valid compress plan (a branch uniform over the grid). The group-0 tiles
interleave the 512-wide quarters (``g0row``), so one CTA holds the kv and score
rows of some dims: its reducer compresses those dims in place
(``comp_dim_math``: softmax(score + ape) over the block, earlier rows from the
state pool, this step's from LDS) and posts them; plan p's finisher CTA
(255 - p) gathers the 512 dims, RMS-norms them and stores the FP8 row and the
RoPE'd bf16 tail (``comp_finish``).

``icomp=True`` (v4, CSA, on top of v3) does the indexer compressor's block ends
too (stock: its compress kernel + aiter's FP4 K write): group 1's indexer tiles
interleave the 128-wide quarters (``g1row``), their reducers compress in place
(``comp_dim_math`` into the "cz" slots) and plan entry k's finisher CTA
(128 + k) rounds the row to bf16, RMS-norms it and does 5c's RoPE / Hadamard /
FP4 core into the preshuffled index-K pages (``icomp_finish``).

Numerics of the block ends: stock's math in another summation order (the
softmax-weighted sums and the RMS norms' sums of squares are trees here, fma
chains or other trees in stock), so the fp32 values can differ in their last
bits; the stored FP8 rows, scales, state rows and FP4 K pages matched stock's
byte for byte in every test, the bf16 RoPE tail in all but one case (one
element 1 ulp off).

Block ends: a launch handles the first ``npf`` of a step (the most a step of
``tokens``-row requests can have, ``comp_npf``) and stops the launch on more
(``guard.stop_launch``; never in DSpark verify). The control words the previous
kernels write (the compress plan, the epoch, 5c's position, the FP4 K metadata)
are read with device-coherent vector loads -- the plan, the epoch and the
position before the weight loads; the epoch once a CTA (wave 0, before the
CTA's mark), shared through LDS.

``opts``: "shuf" reads a copy of the weights pre-shuffled into the load order
(``shuffle_split``), so each load instruction reads contiguous memory.
"""

# no ``from __future__ import annotations``: FlyDSL reads the LDS struct's annotations as types
from dataclasses import dataclass, field

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import EPOCH_MARKS, epoch_begin, epoch_end, kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    butterfly,
    hw_exp2,
    hw_rsq,
    mfma_bf16,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, pair_layout
from sgl_amd_mono.common.sync import Mailbox, sreg

# the device helpers' decorator and the 100 MHz clock: FlyDSL 0.3.4 (``ops.traced``,
# ``guard.clock``) or 0.5 (``flyc.jit`` traces a helper inline; ``ops.clock``)
try:
    from sgl_amd_mono.common.ops import traced as _dev
except ImportError:  # the latest common runtime
    _dev = flyc.jit
try:
    from sgl_amd_mono.common.ops import clock as _clock
except ImportError:
    _clock = guard.clock

HIDDEN = 7168
KSTEP = 32  # mfma_f32_16x16x32_bf16's K
STEPS = HIDDEN // KSTEP  # 224
ROW_WORDS = HIDDEN // 2  # i32 words of a bf16 row
TILE = 16
EPOCH_WORDS = -(-(EPOCH_MARKS + BLOCKS) // 64) * 64
NREC = 64  # launches the stamps keep
_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class Seg:
    """A weight of a group: its kernel argument, rows, output argument and kind."""

    w: str  # weight argument name
    rows: int
    out: str  # output argument name
    kind: str  # "f32": bf16-rounded fp32 (kv scores); "bf16"
    state: str = ""  # state pool argument (v2) or ""


@dataclass(frozen=True)
class Group:
    segs: tuple
    parts: int

    @property
    def tiles(self):
        return sum(s.rows for s in self.segs) // TILE

    @property
    def tasks(self):
        return self.tiles * self.parts

    @property
    def spp(self):
        return STEPS // self.parts

    @property
    def spw(self):
        return self.spp // WAVES


def groups_of(ratio: int):
    if ratio == 128:
        return (Group((Seg("w0", 1024, "o0", "f32", "st0"),), 4),)
    if ratio == 4:
        return (
            Group((Seg("w0", 2048, "o0", "f32", "st0"),), 2),
            Group((Seg("w1", 512, "o1", "f32", "st1"), Seg("w2", 64, "o2", "bf16")), 7),
        )
    raise ValueError(f"compress ratio {ratio}")


@dataclass(frozen=True)
class CompConfig:
    rows: int  # S (compile-time)
    ratio: int  # 4 (CSA) or 128 (HCA)
    state: bool = False  # v2: also write the compress state rows (plan_w)
    prof: bool = False  # stamp phase times
    q4: bool = False  # CSA: also 5c (the indexer query's RoPE + Hadamard + FP4) on wave 7 of CTAs 0 .. 8S-1
    comp: bool = False  # v3: also the attention compressor's block-end compress + norm + RoPE + FP8 store
    opts: tuple = field(default_factory=tuple)
    npf: int = 0  # v3 (split design): block ends a step can have, their loads issued early (0: S; ``comp_npf``)
    icomp: bool = False  # v4 (CSA, split, with comp): also the indexer compressor's block ends -- compress,
    # RMSNorm, RoPE, Hadamard, FP4 into the index-K cache (stock: its compress kernel + aiter's K write)

    @property
    def groups(self):
        return groups_of(self.ratio)

    @property
    def ncol(self):
        return -(-self.rows // TILE)


def scratch_layout(cfg: CompConfig, start=0):
    """Mailbox regions: one pair a (task, row, column) of each group."""
    return pair_layout(
        [(f"g{i}", g.tasks * cfg.rows * TILE) for i, g in enumerate(cfg.groups)],
        align=256,
        start=start,
    )


def scratch_bytes(cfg: CompConfig):
    lay = scratch_layout(cfg)
    n = max(o + n for o, n in lay.values())
    if cfg.comp:
        # v3's region after it: a 512-dim compressed row a slot (pairs); slots 0 .. 2S-1 (``build_comp``);
        # v4's: a 128-dim one a slot
        n = -(-n // 256) * 256 + 2 * cfg.rows * 512 * 8
        if cfg.icomp:
            n = -(-n // 256) * 256 + 2 * cfg.rows * 128 * 8
    return n


# upstream's cache-key rule: the digest of the code this module's kernels trace, taken at import
SOURCES = kernel_sources(__name__)


def _gld(r, off, cm=0):
    return fx.Vector(
        bo.buffer_load(r, off, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )


def _stamp(stamps, ep, bid, slot, clk):
    lo = fx.Int32(clk & fx.Int64(0xFFFFFFFF))
    hi = fx.Int32(clk >> 32)
    at = ((ep & (NREC - 1)) * BLOCKS + bid) * 8 + 2 * slot
    bo.buffer_store(fx.Vector.from_elements([lo, hi], fx.Int32), rsrc(stamps), at)


def build_comp(cfg: CompConfig):
    """The launch for ``cfg``: ``launch(x, w0, w1, w2, o0, o1, o2, st0, st1, planw, scratch, epoch, stamps, stream=)``."""
    S = cfg.rows
    NC = cfg.ncol
    groups = cfg.groups
    for g in groups:
        assert g.tasks <= BLOCKS and STEPS % g.parts == 0 and g.spp % WAVES == 0, g
        assert all(s.rows % TILE == 0 for s in g.segs)
    assert 1 <= S <= 2 * TILE
    bad = sorted(set(cfg.opts) - {"shuf"})
    if bad:
        raise ValueError(f"attn_comp: unknown opts {bad}")
    layout = scratch_layout(cfg)
    NRED = WAVES * 64 * 4  # one column tile's accumulators (f32)
    NFIN = -(-S * TILE // 4) * 4
    ng = len(groups)

    NCOL = (
        groups[0].segs[0].rows
    )  # the attention compressor's kv_score width (1024 / 2048)
    KQ = NCOL // 512
    KD = TILE // KQ  # v3: dims a group-0 tile holds (its rows interleave the quarters)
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
    # v4: the indexer compressor's 512 rows (kv ov | kv | score ov | score, 128 each) are group 1's first NI
    # tiles; tile t holds dims KD1 t .. KD1 t + KD1 - 1 of every quarter, so its reducer compresses them in place.
    # Plan entry k's indexer finisher is CTA IFIN + k (not a v3 finisher: those are 255 - k).
    NI = 512 // TILE
    KD1 = TILE // 4
    IFIN = BLOCKS // 2
    # the epoch mark and the block ends' plan / prefetches go after the weight loads are in flight (the prof build's
    # stamps index rows by the epoch from the start)
    EPOCH_EARLY = cfg.prof
    NPF = min(S, cfg.npf) if cfg.npf > 0 else S
    # every block end's state rows / ape are loaded before this launch writes any state row -- the order stock's
    # compress-then-write has (a step whose writes hit rows its block ends read, e.g. two stacked steps of the same
    # requests, needs it)
    # One epoch read a CTA: every wave tags with the epoch wave 0 read before this CTA's mark (shared through LDS
    # after the barrier that ends the MFMAs). CTA 0 moves the epoch on once every CTA's mark is in, so a wave that
    # read the epoch itself, later than its CTA's mark, could get the next launch's: its pairs would carry a tag
    # nobody polls for (a hang seen at block ends)
    # the waves that compress in place: the last KD / KD1 of the CTA
    CW0 = WAVES - KD
    IW0 = WAVES - KD1

    def g0row(tile, r):
        """Row of group 0's weight that row r of tile ``tile`` is (v3: tile t holds dims KD t .. KD t + KD - 1 of
        every quarter, so its reducer has a dim's kv and score)."""
        if cfg.comp:
            return (r // KD) * 512 + KD * tile + (r % KD)
        return tile * TILE + r

    def g1row(tile, r):
        """Row of the indexer compressor's weight that row r of group-1 tile ``tile`` (< NI) is (v4: interleaved
        like ``g0row``, quarters of 128)."""
        if cfg.icomp:
            return (r // KD1) * 128 + KD1 * tile + (r % KD1)
        return tile * TILE + r

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, ng * NC * NRED, 16]
        fin: fx.Array[fx.Float32, ng * NFIN, 16]
        cps: fx.Array[fx.Float32, 3 * WAVES * 64 if cfg.comp else 4, 16]
        epo: fx.Array[
            fx.Int32, 16, 16
        ]  # the epoch each wave read (slot = wave); slot 0 is the CTA's

    name = kernel_symbol(
        "dsv4_attn_comp",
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
    )

    @_dev
    def run(c):
        bid, tid, lane, wave = c["bid"], c["tid"], c["lane"], c["wave"]
        a = c["args"]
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
            # the compress plan as device-coherent vector loads, issued before the weight loads (vmcnt is in order:
            # using them later waits for nothing issued after them). Every CTA has to branch alike on the plan the
            # metadata kernel stored for this step -- a reducer that skipped its block-end dims would leave the
            # finisher waiting -- and the device scope is the cautious way to read it. It dates from a hang whose
            # cause turned out to be the moment a wave read the epoch; that a plain load returns another kernel's
            # older store was never measured, and the write plan above is read plainly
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
            # the weight the tile is in: segments in tile order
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
            # only the 5c wave waits for the position (then its cos / sin), the other waves go straight to their
            # weights; the 5c compute (below) runs on that wave alone
            qw0 = fx.Vector.filled(4, 0, fx.Int32)
            qw1 = fx.Vector.filled(4, 0, fx.Int32)
            qcw = fx.Vector.filled(4, 0, fx.Int32)
            qsw = fx.Vector.filled(4, 0, fx.Int32)
            if wave == WAVES - 1:
                qw0, qw1, qcw, qsw = q4_rope_loads(
                    c, qtask, S, qlive, q4_loads(c, qtask, S, qlive)
                )
            ql = (qw0, qw1, qcw, qsw)
        # ---- issue every load: weights (A, nontemporal) then x (B), a K step at a time
        rx = rsrc(a["x"], S * HIDDEN * 2)
        ops = []
        for gi in range_constexpr(ng):
            g, live, tile, part, w_addr, w_row0, nb = tasks[gi]
            if const_expr("shuf" in cfg.opts):
                # the group's weights pre-shuffled in prepare (``shuffle_split``): task, wave, step, lane order
                w_addr = fx.Int64(a[f"w{gi}"])
                nb = fx.Int64(
                    live.select(fx.Int64(g.tasks * WAVES * g.spw * 1024), fx.Int64(0))
                )
            rw = rsrc(w_addr, nb)
            row = w_row0 + lane % TILE
            if const_expr(gi == 0 and cfg.comp):
                row = g0row(tile, lane % TILE)
            if const_expr(gi == 1 and cfg.icomp):
                row = fx.Int32((tile < NI).select(g1row(tile, lane % TILE), row))
            st0 = part * g.spp + wave * g.spw
            gops = []
            for i in range_constexpr(g.spw):
                k_words = (st0 + i) * (KSTEP // 2) + 4 * j
                if const_expr("shuf" in cfg.opts):
                    # the pre-shuffled copy: 1 KB contiguous an instruction
                    tg = (
                        tile * g.parts + part
                    )  # this group's task (not the last group's ``task``)
                    av = _gld(
                        rw, ((tg * WAVES + wave) * g.spw + i) * 256 + lane * 4, CM_NT
                    )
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
            # v3: the compress plan's entries (loaded before the weights), picked down to the first NPF block ends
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
            # this wave is one of the KD (KD1) that compress: CW0 <= wave < CW0 + KD (the upper bound is implied
            # when the placement ends at the last wave)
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
                d1 = KD1 * fx.min(tile1, NI - 1) + fx.min(
                    fx.max(wave - IW0, 0), KD1 - 1
                )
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
                    _store_out(c, g, tile, t, r, tot)
                    if const_expr(cfg.state):
                        fx.ptr_store(tot, c["fin"] + (gi * NFIN + t * TILE + r))

                if const_expr(cfg.state):
                    gpu.barrier()
                    if active:
                        _store_state(c, g, tile, t, r, gi * NFIN)
            if const_expr(gi == 0 and cfg.comp):
                # v3: the attention compressor's dims right after group 0's sums, before group 1's hand-off (a CTA
                # that also reduces a group-1 tile would otherwise hold the attention finisher back by that wait)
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
            # v3: the k-th block end of the step -> mailbox slot k, finisher CTA 255 - k; its loads came early
            g, live, tile, part, w_addr, w_row0, nb = tasks[0]
            if anyv != 0:
                if const_expr(cfg.prof):
                    c["mark"](2)  # (comp builds: slot 2 = the attention dims posted)
                if const_expr(cfg.icomp):
                    # (g1 / live1 / tile1 / part1: bound with the prefetches -- a runtime if must not rebind them)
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
                        # more block ends than requests of ``tokens`` rows can have (never in DSpark verify):
                        # stop the launch rather than drop one (fail-stop, as a failed wait does)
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

    @_dev
    def _store_out(c, g, tile, t, r, tot):
        a = c["args"]
        seg_lo = 0
        for si in range_constexpr(len(g.segs)):
            sg = g.segs[si]
            nt = sg.rows // TILE
            if (tile >= seg_lo) & (tile < seg_lo + nt):
                col = (tile - seg_lo) * TILE + r
                if const_expr(g is groups[0] and si == 0 and cfg.comp):
                    col = g0row(tile, r)
                if const_expr(
                    len(groups) > 1 and g is groups[1] and si == 0 and cfg.icomp
                ):
                    col = g1row(tile, r)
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
    def _store_state(c, g, tile, i, r, fin0):
        """Entry i of plan_w: state[write_loc][cols of the tile] = row ragged_id (from LDS)."""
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
                        col = g0row(tile, r)
                    if const_expr(
                        len(groups) > 1 and g is groups[1] and si == 0 and cfg.icomp
                    ):
                        col = g1row(tile, r)
                    bo.buffer_store(v, rsrc(a[sg.state]), loc * sg.rows + col)
            seg_lo += nt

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
            # (only wave 0's read is used: the other waves' loads are past an empty buffer, no traffic)
            ep_bytes = fx.Int64((tid < 64).select(fx.Int64(64), fx.Int64(0)))
            if const_expr(not EPOCH_EARLY):
                # the epoch as a device-coherent vector load issued first (the last launch's CTA 0 bumped it)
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
                # called by run() once its weight loads are in flight: the epoch (issued first, used here), this CTA's
                # mark (wave 0's read; the other waves' reads are empty and their LDS slots unused) -- nothing before
                # the first weight load waits for memory
                ep1 = uniform(c["epraw"])
                fx.ptr_store(ep1, c["epo"] + c["wave"])
                c["ep"] = ep1
                c["mb"] = Mailbox((ep1 << 1) + 2)
                epoch_begin({"bid": bid, "tid": tid}, epoch, ep1)

            def share_epoch():
                # (after the barrier that ends the MFMAs, before any tag is used) every wave takes wave 0's epoch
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
            run(c)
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


# =====================================================================================
# 5c: the indexer query's RoPE + Hadamard + FP4 quant (stock: aiter rope_rotate_activation,
# ``rope_hadamard_rotate_activation_fp4quant_kernel<bf16, fp4, true, 128, 16>``), a wave task
# =====================================================================================
# idx.q [S, 64 heads, 128] bf16 -> q_fp4 [S, 64, 64] (fp4x2) + q_scale [S, 1, 4, 16, 4] (e8m0,
# aiter's shuffled layout: [token][group of 32][head % 16][head // 16]).
# A wave takes 8 rows (row = token * 64 + head), 8 lanes a row, 16 elements a lane, as stock:
# GPT-J RoPE on elements 64 .. 127 (cos / sin bf16 [max_pos, 32] at the token's position),
# the 128-point Hadamard (4 in-lane butterfly stages, then lanes xor 1, 2, 4), x 1/sqrt(128),
# the group-32 amax (2 lanes), e8m0 = ceil_pow2(amax / 6), cvt_scalef32_pk_fp4_f32.
Q4_HEADS = 64
Q4_DIM = 128
Q4_RSQRT = 0.08838834764831845  # aiter rotate_dim_rsqrt<128>
FP4_EPS_AMAX = 6.0 * 1.1754943508222875e-38  # fp4_max * FLT_MIN (aiter eps_amax)
INV6 = 0.16666666666666666  # rounded to f32 as aiter's 1.0f / fp4_max


def q4_tasks(S):
    return S * Q4_HEADS // 8


def q4_loads(c, task, S, live):
    """Issue a 5c task's first loads (masked to nothing when not ``live``): [q words (2), the token's position].
    The position (one token's: the wave's 8 rows are its heads) is a device-coherent vector load made uniform; the
    cos / sin loads that need it follow (``q4_rope_loads``), on the 5c wave, before its weight loads."""
    a = c["args"]
    lane = c["lane"]
    row = task * 8 + lane // 8
    tok = uniform(task * 8 // Q4_HEADS)
    sub = lane % 8
    nb = fx.Int64(live.select(fx.Int64(S * Q4_HEADS * Q4_DIM * 2), fx.Int64(0)))
    rq = rsrc(a["iq"], nb)
    base = row * (Q4_DIM // 2) + sub * 8
    w0 = fx.Vector(bo.buffer_load(rq, base, vec_width=4, dtype=T.i32))
    w1 = fx.Vector(bo.buffer_load(rq, base + 4, vec_width=4, dtype=T.i32))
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


def q4_rope_loads(c, task, S, live, ql):
    """The 5c task's cos / sin loads at its token's position: (q words, cos, sin) for ``q4_compute_store``."""
    a = c["args"]
    lane = c["lane"]
    sub = lane % 8
    pos = fx.max(ql[2], 0)
    fo = fx.max(sub - 4, 0) * 8  # the lane's first frequency (rope lanes)
    tb = fx.Int64(live.select(fx.Int64(0x7FFFFFF0), fx.Int64(0)))
    cw = fx.Vector(
        bo.buffer_load(
            rsrc(a["cos"], tb), (pos * 32 + fo) // 2, vec_width=4, dtype=T.i32
        )
    )
    sw = fx.Vector(
        bo.buffer_load(
            rsrc(a["sin"], tb), (pos * 32 + fo) // 2, vec_width=4, dtype=T.i32
        )
    )
    return (ql[0], ql[1], cw, sw)


@_dev
def q4_compute_store(c, task, S, loads, live):
    a = c["args"]
    lane = c["lane"]
    row = task * 8 + lane // 8
    tok = row // Q4_HEADS
    head = row % Q4_HEADS
    sub = lane % 8  # this lane's 16 elements: sub * 16 ..
    w0, w1, cw, sw = loads
    v = bf16_words_f32([w0[i] for i in range(4)] + [w1[i] for i in range(4)])
    outw, e8 = rope_hadamard_fp4(v, lane, sub, cw, sw)
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(outw, fx.Int32), rsrc(a["q4"]), row * 16 + sub * 2
        )
        if lane % 2 == 0:
            g = sub // 2
            at = ((tok * 4 + g) * 16 + head % 16) * 4 + head // 16
            bo.buffer_store(fx.Int8(e8), rsrc(a["qs"]), at)


def bf16_words_f32(words):
    """bf16 pairs packed in i32 words -> their f32 values in element order."""
    v = []
    for wd in words:
        v.append((wd << 16).bitcast(fx.Float32))
        v.append((wd & fx.Int32(-65536)).bitcast(fx.Float32))
    return v


def rope_hadamard_fp4(v, lane, sub, cw, sw):
    """aiter's rope + rotate + FP4 core on a 128-wide row held by 8 lanes (``sub`` = lane % 8 holds elements
    16 sub ..): GPT-J RoPE on elements 64 .. 127 (cos / sin words of the lane's 8 frequencies), the 128-point
    Hadamard (4 in-lane stages, lanes xor 1, 2, 4) x 1/sqrt(128), the group-32 e8m0 (this lane and lane ^ 1),
    cvt_scalef32_pk_fp4_f32. Returns ([2 code words: elements 16 sub .. 16 sub + 15], e8m0)."""
    v = list(v)
    rope = sub >= 4
    for i in range(8):
        cwd = cw[i // 2]
        swd = sw[i // 2]
        if i % 2 == 0:
            cf = (cwd << 16).bitcast(fx.Float32)
            sf = (swd << 16).bitcast(fx.Float32)
        else:
            cf = (cwd & fx.Int32(-65536)).bitcast(fx.Float32)
            sf = (swd & fx.Int32(-65536)).bitcast(fx.Float32)
        x = v[2 * i]
        y = v[2 * i + 1]
        # hipcc contracts x * c - y * s into fma(x, c, -(y * s)) and y * c + x * s into fma(y, c, x * s)
        ev = fx.Float32(fmath.fma(x, cf, -(y * sf)))
        od = fx.Float32(fmath.fma(y, cf, x * sf))
        v[2 * i] = fx.Float32(rope.select(ev, x))
        v[2 * i + 1] = fx.Float32(rope.select(od, y))
    # Hadamard, in-lane stages h = 1, 2, 4, 8
    for st in range(4):
        h = 1 << st
        for jj in range(8):
            i0 = (jj // h) * (2 * h) + jj % h
            i1 = i0 + h
            x0 = v[i0]
            x1 = v[i1]
            v[i0] = x0 + x1
            v[i1] = x0 - x1
    # cross-lane stages: partner lane ^ 1, ^ 2, ^ 4 (the lower lane keeps the sum)
    for st in range(3):
        off = 1 << st
        low = (lane % (2 * off)) < off
        for jj in range(16):
            xo = xshfl(v[jj], off)
            v[jj] = fx.Float32(low.select(v[jj] + xo, xo - v[jj]))
    for jj in range(16):
        v[jj] = v[jj] * fx.Float32(Q4_RSQRT)
    # e8m0 of the 32-group (this lane and lane ^ 1)
    amax = fx.Float32(FP4_EPS_AMAX)
    for jj in range(16):
        amax = fx.max(amax, abs(v[jj]))
    amax = fx.max(amax, xshfl(amax, 1))
    t6 = amax * fx.Float32(INV6)
    bits = t6.bitcast(fx.Int32)
    ex = (bits >> 23) & 0xFF
    e8 = fx.Int32(
        (ex == 255).select(
            ex, ex + ((bits & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
        )
    )
    scale = (e8 << 23).bitcast(fx.Float32)
    outw = []
    for q in range(2):
        wv = fx.Int32(0)
        for k in range(4):
            wv = fx.Int32(
                rocdl.cvt_scalef32_pk_fp4_f32(
                    T.i32, wv, v[8 * q + 2 * k], v[8 * q + 2 * k + 1], scale, k
                )
            )
        outw.append(wv)
    return outw, e8


# =====================================================================================
# host: the split design's weights pre-shuffled into its load order (opt "shuf")
# =====================================================================================
def shuffle_split(cfg: CompConfig, weights):
    """[group buffers]: group g's rows (its segments' weights stacked) reordered so that task (tile, part),
    wave w, step i, lane l (A row l % 16, K chunk l // 16) reads 16 B at ((task * 8 + w) * spw + i) * 1 KB + 16 l.
    ``weights``: {"w0": tensor, "w1": ..., "w2": ...} bf16 [rows, 7168]."""
    import torch

    out = []
    for gi, g in enumerate(cfg.groups):
        w = (
            torch.cat([weights[sg.w] for sg in g.segs], 0)
            if len(g.segs) > 1
            else weights[g.segs[0].w]
        )
        T_, P = g.tiles, g.parts
        if gi == 0 and cfg.comp:
            # v3's interleaved group-0 tiles (``g0row``)
            kq = g.segs[0].rows // 512
            kd = TILE // kq
            t = torch.arange(T_, device=w.device)[:, None]
            r = torch.arange(TILE, device=w.device)[None, :]
            w = w[((r // kd) * 512 + kd * t + (r % kd)).reshape(-1)]
        if gi == 1 and cfg.icomp:
            # v4's interleaved indexer-compressor tiles (``g1row``): its 512 rows are the group's first 32 tiles
            t = torch.arange(512 // TILE, device=w.device)[:, None]
            r = torch.arange(TILE, device=w.device)[None, :]
            idx = torch.cat(
                [
                    ((r // 4) * 128 + 4 * t + (r % 4)).reshape(-1),
                    torch.arange(512, w.shape[0], device=w.device),
                ]
            )
            w = w[idx]
        v = w.reshape(
            T_, TILE, P, WAVES, g.spw, 4, 8
        )  # tile, r, part, wave, step, j, e
        v = v.permute(
            0, 2, 3, 4, 5, 1, 6
        ).contiguous()  # tile, part, wave, step, j, r, e
        out.append(v.reshape(-1))
    return out


# v3, in place: a CTA compresses the dims whose kv and score rows it owns; a finisher CTA a plan stores the row.
# Each step is split into its loads (``*_loads``: plain functions, no branches, so the split design issues them
# while its weights stream -- they depend only on the plan, never on this launch's GEMM) and its math.
BIG = 0x7FFFFFF0  # buffer size of the v3 resources: a masked load (offset 0x7FFFFFFF) falls outside, reads nothing


def comp_npf(S, tokens, ratio):
    """Block ends a step of S rows can have when every request is ``tokens`` consecutive positions: at most
    floor((tokens - 1) / ratio) + 1 a request (DSpark verify, 7 rows: HCA 1, CSA 2)."""
    if tokens <= 0 or S % tokens:
        return S
    return min(S, (S // tokens) * ((tokens - 1) // ratio + 1))


def plan_pick(pws, n):
    """The first ``n`` valid entries of a compress plan (``pws``: its S entries, uniform [4] i32 each: seq,
    ragged_id | block_len << 16, page0, page1; seq == -1 ends no block). Returns (the number of valid entries,
    [(valid, entry as 4 i32, its index in the plan) for k < n])."""
    cnt = fx.Int32(0)
    picks = []
    for _k in range(n):
        picks.append(
            [
                fx.Int32(0),
                [fx.Int32(-1), fx.Int32(0), fx.Int32(0), fx.Int32(0)],
                fx.Int32(0),
            ]
        )
    for p in range(len(pws)):
        v = fx.Int32(pws[p][0]) != -1
        for k in range(n):
            take = v & (cnt == k)
            picks[k][0] = fx.Int32(take.select(fx.Int32(1), picks[k][0]))
            for e in range(4):
                picks[k][1][e] = fx.Int32(
                    take.select(fx.Int32(pws[p][e]), picks[k][1][e])
                )
            picks[k][2] = fx.Int32(take.select(fx.Int32(p), picks[k][2]))
        cnt = cnt + fx.Int32(v.select(fx.Int32(1), fx.Int32(0)))
    return cnt, picks


def comp_dim_loads(c, pw, cfg, d, mask=None, hd=512, st="st0", ape="ape"):
    """v3: what dim d's compress of plan ``pw`` reads besides this launch's rows: the block's earlier rows (state
    pool) and ape. The state rows read are earlier steps' -- never rows this launch writes -- so the loads may
    go before this launch's state stores. HCA: [kv, score, ape] of block rows lane, lane + 64; CSA: of window
    row min(lane, 7). ``hd`` / ``st`` / ``ape``: head width, state pool and ape arguments (the indexer's: 128,
    "st1", "iape")."""
    a = c["args"]
    lane = c["lane"]
    page0 = fx.max(uniform(fx.Int32(pw[2])), 0)
    page1 = fx.max(uniform(fx.Int32(pw[3])), 0)
    rs = rsrc(a[st], BIG)
    rape = rsrc(a[ape], BIG)
    out = []
    if cfg.ratio == 128:
        for h in range(2):
            j = lane + 64 * h
            srow = page1 * 128 + j
            out.append(
                fx.Float32(
                    bo.buffer_load(
                        rs, srow * 1024 + d, vec_width=1, dtype=T.f32, mask=mask
                    )
                )
            )
            out.append(
                fx.Float32(
                    bo.buffer_load(
                        rs, srow * 1024 + 512 + d, vec_width=1, dtype=T.f32, mask=mask
                    )
                )
            )
            out.append(
                fx.Float32(
                    bo.buffer_load(
                        rape, j * 512 + d, vec_width=1, dtype=T.f32, mask=mask
                    )
                )
            )
    else:
        i = fx.min(lane, 7)
        ov = i < 4
        ii = i % 4
        srow = ov.select(page0 * 4 + ii, page1 * 4 + ii)
        qk = ov.select(fx.Int32(0), fx.Int32(1))
        out.append(
            fx.Float32(
                bo.buffer_load(
                    rs,
                    srow * (4 * hd) + qk * hd + d,
                    vec_width=1,
                    dtype=T.f32,
                    mask=mask,
                )
            )
        )
        out.append(
            fx.Float32(
                bo.buffer_load(
                    rs,
                    srow * (4 * hd) + (qk + 2) * hd + d,
                    vec_width=1,
                    dtype=T.f32,
                    mask=mask,
                )
            )
        )
        out.append(
            fx.Float32(
                bo.buffer_load(rape, i * hd + d, vec_width=1, dtype=T.f32, mask=mask)
            )
        )
    return out


@_dev
def comp_dim_math(c, slot, pw, cfg, S, d, qrows, fin0, ld, region="cy", stride=512):
    """v3: plan ``pw``'s softmax(score + ape)-weighted kv of dim d (0 .. 511) on this wave -> mailbox slot
    ``slot`` ("cy"). This step's rows come from LDS ``fin`` (row t at fin0 + 16 t; quarter q of dim d at A row
    ``qrows[q]``), the block's earlier rows and ape from ``ld`` (``comp_dim_loads``)."""
    lane = c["lane"]
    seq = uniform(fx.Int32(pw[0]))
    rag = uniform(fx.Int32(pw[1]) & 0xFFFF)
    blen = uniform((fx.Int32(pw[1]) >> 16) & 0xFFFF)
    LOG2E = 1.4426950408889634
    NEG = -3.4028234663852886e38
    if const_expr(cfg.ratio == 128):
        # rows j = lane, lane + 64 of the 128-row block; kv = quarter 0, score = quarter 1
        ks, ss = [], []
        for h in range_constexpr(2):
            j = lane + 64 * h
            fromst = j < blen
            tin = fx.max(fx.min(rag - 127 + j, S - 1), 0)
            kv_i = fx.ptr_load(c["fin"] + (fin0 + tin * TILE + qrows[0]))
            sc_i = fx.ptr_load(c["fin"] + (fin0 + tin * TILE + qrows[1]))
            kv = fx.Float32(fromst.select(ld[3 * h], kv_i))
            sc = fx.Float32(fromst.select(ld[3 * h + 1], sc_i)) + ld[3 * h + 2]
            ks.append(kv)
            ss.append(sc)
    else:
        # rows i = lane < 8 of the 8-row window: 0..3 the previous block (overlap quarters 0 / 2), 4..7 this one (1 / 3)
        i = fx.min(lane, 7)
        ov = i < 4
        ii = i % 4
        fromst = i < blen
        tin = fx.max(fx.min(ov.select(rag - 7 + i, rag - 3 + ii), S - 1), 0)
        rk = fx.Int32(ov.select(fx.Int32(qrows[0]), fx.Int32(qrows[1])))
        rsc = fx.Int32(ov.select(fx.Int32(qrows[2]), fx.Int32(qrows[3])))
        kv_i = fx.ptr_load(c["fin"] + (fin0 + tin * TILE + rk))
        sc_i = fx.ptr_load(c["fin"] + (fin0 + tin * TILE + rsc))
        kv = fx.Float32(fromst.select(ld[0], kv_i))
        sc = fx.Float32(fromst.select(ld[1], sc_i)) + ld[2]
        live = (lane < 8) & ((seq > 4) | (i >= 4))
        ks = [fx.Float32(live.select(kv, fx.Float32(0.0)))]
        ss = [fx.Float32(live.select(sc, fx.Float32(NEG)))]
    m = ss[0]
    for h in range_constexpr(1, len(ss)):
        m = fx.max(m, ss[h])
    mx = butterfly(m, (32, 16, 8, 4, 2, 1), fx.max)
    se = fx.Float32(0.0)
    sp = fx.Float32(0.0)
    for h in range_constexpr(len(ss)):
        ex = hw_exp2((ss[h] - mx) * fx.Float32(LOG2E))
        sp = sp + ks[h] * ex
        se = se + ex
    se = butterfly(se, (32, 16, 8, 4, 2, 1))
    sp = butterfly(sp, (32, 16, 8, 4, 2, 1))
    if lane == 0:
        c["mb"].put(c[region], slot * stride + d, sp / se)


def comp_finish_loads(c, pw, cfg, mask=None):
    """v3: what plan ``pw``'s finisher reads besides the mailbox: [norm weight of dim tid, out_loc[ragged_id],
    the RoPE freqs (re, im) of wave-7 lane's pair at the block's position]."""
    a = c["args"]
    tid, lane = c["tid"], c["lane"]
    seq = uniform(fx.Int32(pw[0]))
    rag = fx.max(fx.min(uniform(fx.Int32(pw[1]) & 0xFFFF), cfg.rows - 1), 0)
    pos = fx.max(seq - cfg.ratio, 0)
    fi = lane // 2
    rf = rsrc(a["freqs"], BIG)
    return [
        fx.Float32(
            bo.buffer_load(
                rsrc(a["normw"], BIG), tid, vec_width=1, dtype=T.f32, mask=mask
            )
        ),
        fx.Int32(
            bo.buffer_load(
                rsrc(a["oloc"], BIG), rag * 2, vec_width=1, dtype=T.i32, mask=mask
            )
        ),
        fx.Float32(
            bo.buffer_load(rf, (pos * 32 + fi) * 2, vec_width=1, dtype=T.f32, mask=mask)
        ),
        fx.Float32(
            bo.buffer_load(
                rf, (pos * 32 + fi) * 2 + 1, vec_width=1, dtype=T.f32, mask=mask
            )
        ),
    ]


@_dev
def comp_finish_math(c, slot, pw, cfg, ld):
    """v3: plan ``pw``'s row on its finisher CTA, thread k = dim k, from mailbox slot ``slot``: RMS norm, then FP8
    (waves 0..6) / RoPE + bf16 (wave 7) into unified_kv / unified_kv_rope at out_loc[ragged_id]."""
    a = c["args"]
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    got = c["mb"].poll([(c["cy"], slot * 512 + tid, 1)])
    y = got[0][0].bitcast(fx.Float32)
    q = butterfly(y * y, (32, 16, 8, 4, 2, 1))
    if lane == 0:
        fx.ptr_store(q, c["cps"] + wave)
    gpu.barrier()
    tq = fx.ptr_load(c["cps"] + 0)
    for w in range_constexpr(1, WAVES):
        tq = tq + fx.ptr_load(c["cps"] + w)
    nf = hw_rsq(tq / fx.Float32(512.0) + fx.Float32(1e-6))
    y = y * nf * ld[0]
    oloc = ld[1]
    if wave < 7:
        xb = bf16_round(y)
        am = butterfly(abs(xb), (32, 16, 8, 4, 2, 1), fx.max)
        sv = fx.max(am, fx.Float32(1e-4)) / fx.Float32(448.0)
        sb = sv.bitcast(fx.Int32)
        e8 = ((sb >> 23) & 0xFF) + ((sb & 0x7FFFFF) != 0).select(
            fx.Int32(1), fx.Int32(0)
        )
        inv = ((254 - e8) << 23).bitcast(fx.Float32)
        qv = fx.max(fx.min(xb * inv, fx.Float32(448.0)), fx.Float32(-448.0))
        wq = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, qv, qv, fx.Int32(0), False))
        rowk = rsrc(fx.Int64(a["ukv"]) + fx.Int64(oloc) * fx.Int64(512))
        bo.buffer_store(fx.Int8(wq & 0xFF), rowk, tid)
        if lane == 0:
            bo.buffer_store(fx.Int8(e8), rowk, 448 + 2 * wave)
            bo.buffer_store(fx.Int8(e8), rowk, 449 + 2 * wave)
    else:
        yo = xshfl(y, 1)
        fre = ld[2]
        fim = ld[3]
        even = (lane % 2) == 0
        xr = fx.Float32(even.select(y, yo))
        xi = fx.Float32(even.select(yo, y))
        o_re = fx.Float32(fmath.fma(xr, fre, -(xi * fim)))
        o_im = fx.Float32(fmath.fma(xr, fim, xi * fre))
        ov2 = fx.Float32(even.select(o_re, o_im))
        rowr = rsrc(fx.Int64(a["ukvr"]) + fx.Int64(oloc) * fx.Int64(128))
        bo.buffer_store(fx.Float32(ov2).to(fx.BFloat16), rowr, lane)
    gpu.barrier()


@_dev
def comp_finish(c, p, pw, cfg):
    """v3: ``comp_finish_math`` with its loads issued here, on the finisher CTA."""
    comp_finish_math(c, p, pw, cfg, comp_finish_loads(c, pw, cfg))


# v4: the indexer compressor's block end, after its in-place compress (``comp_dim_math`` on the reducers of the
# indexer's interleaved tiles): one finisher CTA a block end gathers the 128 dims and does aiter's
# ``norm_rope_hadamard_rotate_activation_fp4quant_kvcache_kernel<bf16, fp4, true, 128, 16>`` on them -- 8 lanes,
# 16 elements a lane: the bf16 compressed row (stock's compress kernel writes bf16), RMSNorm (fma'd sum of
# squares, 8-lane reduce, rsq, x rms, x weight), then 5c's RoPE / Hadamard / FP4 core, stored in the
# FlyDSL preshuffled index-K layout: payload [blocks, 1, 4, 64, 16] (byte of element e of slot s: block s // 64,
# (e // 32) * 1024 + (s % 64) * 16 + (e % 32) // 2), scale [blocks, 1, 4, 64] (group g at g * 64 +
# (s % 16) * 4 + (s % 64) // 16). Slot / position: the backend's FP4 K-write metadata of the plan entry.
IK_BLOCK = 64  # index-K page (fp4_indexer_hip._KV_BLOCK_SIZE)


def icomp_finish_loads(c, pidx, cfg, mask):
    """v4: what the indexer finisher of plan entry ``pidx`` reads besides the mailbox, for lane sub = lane % 8:
    [norm weight words (2 x [4] i32 = its 16 bf16), K slot (low word; -1 = padding), cos words, sin words]."""
    a = c["args"]
    lane = c["lane"]
    sub = lane % 8
    rn = rsrc(a["inormw"], BIG)
    w0 = fx.Vector(bo.buffer_load(rn, sub * 8, vec_width=4, dtype=T.i32, mask=mask))
    w1 = fx.Vector(bo.buffer_load(rn, sub * 8 + 4, vec_width=4, dtype=T.i32, mask=mask))
    slot = uniform(
        fx.Int32(
            bo.buffer_load(
                rsrc(a["islot"], cfg.rows * 8),
                pidx * 2,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
    )
    pos = fx.max(
        uniform(
            fx.Int32(
                bo.buffer_load(
                    rsrc(a["ipos"], cfg.rows * 8),
                    pidx * 2,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
        ),
        0,
    )
    fo = fx.max(sub - 4, 0) * 8
    cw = fx.Vector(
        bo.buffer_load(
            rsrc(a["cos"], BIG),
            (pos * 32 + fo) // 2,
            vec_width=4,
            dtype=T.i32,
            mask=mask,
        )
    )
    sw = fx.Vector(
        bo.buffer_load(
            rsrc(a["sin"], BIG),
            (pos * 32 + fo) // 2,
            vec_width=4,
            dtype=T.i32,
            mask=mask,
        )
    )
    return [w0, w1, slot, cw, sw]


@_dev
def icomp_finish_math(c, slot, cfg, ld):
    """v4: mailbox slot ``slot``'s 128 compressed dims -> the FP4 K row (see above)."""
    a = c["args"]
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    if tid < 128:
        got = c["mb"].poll([(c["cz"], slot * 128 + tid, 1)])
        fx.ptr_store(bf16_round(got[0][0].bitcast(fx.Float32)), c["cps"] + (64 + tid))
    gpu.barrier()
    if wave == 0:
        sub = lane % 8
        v = []
        for i in range_constexpr(16):
            v.append(fx.ptr_load(c["cps"] + (64 + sub * 16 + i)))
        sq = fx.Float32(0.0)
        for i in range_constexpr(16):
            sq = fx.Float32(fmath.fma(v[i], v[i], sq))
        sq = butterfly(sq, (1, 2, 4))
        nf = hw_rsq(sq / fx.Float32(128.0) + fx.Float32(1e-6))
        wf = bf16_words_f32([ld[0][i] for i in range(4)] + [ld[1][i] for i in range(4)])
        for i in range_constexpr(16):
            v[i] = v[i] * nf
            v[i] = v[i] * wf[i]
        outw, e8 = rope_hadamard_fp4(v, lane, sub, ld[3], ld[4])
        ks = ld[2]
        if (ks >= 0) & (lane < 8):
            blk = ks // IK_BLOCK
            pib = ks % IK_BLOCK
            off = (
                blk * (4 * IK_BLOCK * 16)
                + (sub // 2) * (IK_BLOCK * 16)
                + pib * 16
                + (sub % 2) * 8
            )
            bo.buffer_store(
                fx.Vector.from_elements(outw, fx.Int32), rsrc(a["ikv"]), off // 4
            )
            if sub % 2 == 0:
                bo.buffer_store(
                    fx.Int8(e8),
                    rsrc(a["iks"]),
                    blk * (4 * IK_BLOCK)
                    + (sub // 2) * IK_BLOCK
                    + (pib % 16) * 4
                    + pib // 16,
                )
    gpu.barrier()


@_dev
def icomp_finish(c, slot, pidx, cfg):
    """v4: ``icomp_finish_math`` with its loads issued here, on the finisher CTA."""
    icomp_finish_math(c, slot, cfg, icomp_finish_loads(c, pidx, cfg, None))


def build(key, deadline_s: float = 5.0):
    """The glue's stage object for ``attn_comp`` (``attn_comp_stage.CompStage``: configuration A -- projections,
    state rows, 5c -- unless the key asks for the in-launch block ends: ``comp`` / ``icomp``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_comp_stage import build as _build

    return _build(key, deadline_s)
