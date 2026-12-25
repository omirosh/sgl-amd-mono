# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft Markov block on gfx950, batch 1 (t1): every step of a sampled
draft block in one launch -- SGLang's ``draft_markov_block`` with the TP-sharded ``markov_w2``,
``sharded_accept`` on, fp32 step logits (``dspark_draft.py:332-401``, ``markov_sample.py``).

The launch's control words are read the way the stage launch's kernels read them:

- thread 0 of each CTA reads the epoch word, the noise counter, the step temperatures
  and the anchor tokens -- this launch's control words -- with device-coherent loads, before
  any other global load, into LDS; a CTA barrier; every wave reads them from LDS;
- the epoch and the noise counter move on by an arrival count (an agent-scope add a CTA once
  it is done; the last one to arrive re-arms the counter, writes the counter + 1 and the epoch
  + 1); no CTA waits on the arrivals, nothing in the launch reads either word again.

A step, for each of the block's rows (``B`` requests, compile time; 6 tokens a row):

    latent = markov_w1[prev]                          bf16 [DIM]
    bias   = bf16(latent . markov_w2[v])              this rank's vocab shard v
    value  = f32(base[row, step, v]) + f32(bias)      -> the step logits (kept on the shard)
    key    = value                                    temperature 0
           = value / T - log(-log1p(-u))              else; u from Philox4x32-10 at
                                                      (v // 4, row, step, offset)
    token  = the lowest global id among the NaN keys if any, else among the maxima

The CTAs split this rank's shard into 64-column slices (a wave a 16-column MFMA tile, its
``markov_w2`` rows held in registers for every step). A step's hand-off is two-level: every
CTA posts its best (key, id) a row to a device-scope mailbox; CTA 0 reduces them and posts the
rank's best to every rank (system scope); every CTA of every rank reduces the ranks' bests to
the token, so all ranks walk the same tokens with no collective.

Waits (all under the launch's guard; the group is resident: all CTAs at once, one a CU):
  (1) CTA 0, the CTAs' step-s candidates: every CTA posts them unconditionally once it has
      step s's token of step s - 1 (wait 2), by induction every CTA posts every step;
  (2) every CTA, the ranks' step-s bests: every rank's CTA 0 posts them unconditionally after
      its wait (1). Both mailboxes carry (value, tag) pairs, tag = 2 * epoch + 2 of this
      launch; the device scratch and the peer region have two parity halves (epoch & 1).
"""

import random

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.extern import ffi
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import CM_DEV, bf2_f32, mfma_bf16, peer_bases, rsrc, xshfl
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.common.sync import Mailbox, preg, sreg

_STREAM = fx.Stream(None)

GAMMA = 6  # draft tokens a block (the steps of one launch)
DIM = 512  # the Markov rank
WAVE = 64
WAVES = 4
THREADS = WAVES * WAVE
COLS = WAVES * 16  # vocab columns a CTA (a wave a 16-column MFMA tile)
KSTEPS = DIM // 32  # MFMAs a tile (mfma_f32_16x16x32_bf16)
BMAX = 8  # rows (requests) a launch at most
NO_INDEX = 2147483647
ENTRY = 16  # a mailbox entry: (key bits, tag, id, tag)
FLAG_BYTES = 256
EPOCH_WORDS = 128
ARRIVE_WORD = 64  # the arrival counter, on its own 256-byte line
CTL_WORDS = (
    4 + 2 * BMAX
)  # LDS: epoch, noise lo / hi, spare, temperatures [BMAX], anchors [BMAX]

# Philox4x32-10 (triton.language.random)
_ROUND_A, _ROUND_B = 0xD2511F53, 0xCD9E8D57
_KEY_A, _KEY_B = 0x9E3779B9, 0xBB67AE85
_PHILOX_ROUNDS = 10
_UNIFORM_SCALE = 2.3283064365386963e-10  # 2**-32

# libdevice.log1p is OCML's __ocml_log1p_f32 on gfx950 (MLIR's math.log1p would expand to
# log(1 + x)); tl.log is llvm.log.f32.
_OCML_LOG1P = ffi("__ocml_log1p_f32", ["float32"], "float32", is_pure=True)

# The bias GEMV's summation order as stock's hipBLASLt kernel for F.linear([b, 512], [width,
# 512]) runs it: b 1-2 a kernel with a 4-way local split of K (MT64x16x128, WG16_4_4), b 3-8 one
# K chain (MT64x16x256, WG64_4_1). The sampler's factory holds the launch's block bit for bit
# against SGLang's before it serves (draft_sampler._factory).
#   "seq"   one accumulator over the 32-K chunks in order
#   "lsuS"  four accumulators, the g-th over chunks g, g + 4, ..., summed ((p0 + p1) + p2) + p3,
#           with hipBLASLt's StaggerU: the 64-column tile t's four 128-K iterations start at
#           iteration t % 4 and wrap
BIAS_ORDER = {"small": "lsuS", "large": "seq"}


def bias_order(b: int) -> str:
    return BIAS_ORDER["small" if b <= 2 else "large"]


def ctas(width: int) -> int:
    return -(-width // COLS)


def scratch_bytes(width: int) -> int:
    """Device scratch: [2 parities][GAMMA][BMAX rows][CTAs] entries."""
    return 2 * GAMMA * BMAX * ctas(width) * ENTRY


def peer_region_bytes(tp: int) -> int:
    """A rank's peer buffer past the guard flags: [2 parities][GAMMA][tp sources][BMAX] entries."""
    return 2 * GAMMA * tp * BMAX * ENTRY


def _u32(x):
    return fx.Int64(fx.Uint32(x))


def _philox(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10 on Int32 bit patterns, as ``tl.philox`` (umulhi / mul lo, key bumps)."""
    for _ in range(_PHILOX_ROUNDS):
        pb = _u32(c2) * fx.Int64(_ROUND_B)
        pa = _u32(c0) * fx.Int64(_ROUND_A)
        hb, lb = fx.Int32(pb >> 32), fx.Int32(pb)
        ha, la = fx.Int32(pa >> 32), fx.Int32(pa)
        c0, c1, c2, c3 = hb ^ c1 ^ k0, lb, ha ^ c3 ^ k1, la
        k0 = k0 + fx.Int32(_KEY_A - (1 << 32))
        k1 = k1 + fx.Int32(_KEY_B - (1 << 32))
    return c0, c1, c2, c3


def _uitofp(w):
    """uint32 bits -> f32, rounded once (hi * 2**16 is exact, the sum rounds)."""
    w = fx.Int32(w)
    hi = fx.Float32(fx.Int32((w >> 16) & fx.Int32(0xFFFF)))
    lo = fx.Float32(fx.Int32(w & fx.Int32(0xFFFF)))
    return hi * fx.Float32(65536.0) + lo


def _better(ka, ia, kb, ib):
    """Whether candidate a (key, id) wins over b: NaN keys first (lowest id), then the larger
    key, then the lower id. Invalid candidates carry (-inf, NO_INDEX)."""
    na = fx.Boolean(fmath.isnan(ka))
    nb = fx.Boolean(fmath.isnan(kb))
    lower = ia < ib
    num_win = (ka > kb) | ((ka == kb) & lower)
    return (na & ~nb) | (na & nb & lower) | (~na & ~nb & num_win)


def _pick(ka, ia, kb, ib):
    w = _better(ka, ia, kb, ib)
    return fx.Float32(w.select(ka, kb)), fx.Int32(w.select(ia, ib))


def _xpick(k, i, off):
    """Combine with lane ``lane ^ off``'s candidate."""
    ko = xshfl(k.bitcast(fx.Int32), off).bitcast(fx.Float32)
    io = xshfl(i, off)
    return _pick(k, i, ko, io)


def _bias_sum(aw, bw, order):
    """The 16 x 16 bias tile of a wave: A = markov_w2 rows (16 columns), B = latents."""

    def mm(t, acc):
        return mfma_bf16(aw[t].bitcast(fx.BFloat16), bw[t].bitcast(fx.BFloat16), acc)

    if order == "seq":
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for t in range_constexpr(KSTEPS):
            acc = mm(t, acc)
        return acc
    # lsuS: the operands were loaded K-rotated (see kchunk), four chains over them
    q = KSTEPS // 4
    parts = []
    for g in range(4):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for t in [g + 4 * i for i in range(q)]:
            acc = mm(t, acc)
        parts.append(acc)
    out = []
    for v in range(4):
        x = parts[0][v] + parts[1][v]
        x = x + parts[2][v]
        out.append(x + parts[3][v])
    return fx.Vector.from_elements(out, fx.Float32)


def build_markov(b: int, width: int, tp: int):
    """The launch of a ``b``-row block over a ``width``-column vocab shard at TP ``tp``."""
    assert 1 <= b <= BMAX and width % 4 == 0 and tp in (1, 2, 4, 8)
    nb = ctas(width)
    order = bias_order(b)
    name = kernel_symbol("dsv4_draft_markov", b=b, w=width, tp=tp)
    keyed = (b, width, tp, nb, order, SOURCES)
    region_off = FLAG_BYTES
    neg_inf = float("-inf")

    @fx.struct
    class Smem:
        ctl: fx.Array[fx.Int32, CTL_WORDS, 16]
        red_k: fx.Array[fx.Float32, WAVES * 16, 16]
        red_i: fx.Array[fx.Int32, WAVES * 16, 16]
        px_k: fx.Array[fx.Float32, 8 * BMAX, 16]
        px_i: fx.Array[fx.Int32, 8 * BMAX, 16]
        tok: fx.Array[fx.Int32, 16, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kmarkov(
        base: Int64,  # bf16 [b * GAMMA, width]: SGLang's base logits shard
        anchor: Int64,  # int64: the block's anchor tokens, request r at anchor[r * astride]
        astride: Int32,
        temps: Int64,  # f32 [b]: the step temperatures (0: argmax)
        offset: Int64,  # int64 [1]: the noise counter (read; the last CTA to finish adds one)
        w1: Int64,  # bf16 [vocab, DIM]: markov_w1
        w2: Int64,  # bf16 [width, DIM]: this rank's rows of markov_w2
        out: Int64,  # int64 [b * GAMMA]: the draft tokens
        logits: Int64,  # f32 [b, GAMMA, width]: the step logits shard
        scratch: Int64,  # device scratch (scratch_bytes)
        sym: Int64,  # this rank's peer buffer
        peers: Int64,  # int64 [tp]: the ranks' peer buffers
        rank: Int32,
        epoch: Int64,  # int32 [EPOCH_WORDS]: the epoch, the guard block, the arrival counter
        vstart: Int32,  # this shard's first global vocab id
        key0: Int32,  # Philox key, low word
        key1: Int32,  # Philox key, high word
    ):
        _ = keyed
        bid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wave = tid // WAVE
        lds = fx.SharedAllocator().allocate(Smem).peek()
        # ---- this launch's control words, thread 0, device coherent, before any other load
        if tid == 0:
            ew = fx.Int32(
                bo.buffer_load(
                    rsrc(epoch), 0, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            ow = fx.Vector(
                bo.buffer_load(
                    rsrc(offset), 0, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            tws = [
                fx.Int32(
                    bo.buffer_load(
                        rsrc(temps), r, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                    )
                )
                for r in range(b)
            ]
            aws = [
                fx.Int32(
                    bo.buffer_load(
                        rsrc(anchor),
                        astride * (2 * r),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                for r in range(b)
            ]
            fx.ptr_store(ew, lds.ctl.ptr + 0)
            fx.ptr_store(ow[0], lds.ctl.ptr + 1)
            fx.ptr_store(ow[1], lds.ctl.ptr + 2)
            for r in range_constexpr(b):
                fx.ptr_store(tws[r], lds.ctl.ptr + (4 + r))
                fx.ptr_store(aws[r], lds.ctl.ptr + (4 + BMAX + r))
        gpu.barrier()
        ep = fx.Int32(fx.ptr_load(lds.ctl.ptr + 0))
        noise_lo = fx.Int32(fx.ptr_load(lds.ctl.ptr + 1))
        with guard.scope(
            guard.Guard(epoch, own=sym, peers=peers, rank=rank, npes=tp, flags_offset=0)
        ):
            # (a dict: a method call on a local inside a traced if would make it a branch result)
            ctx = {"mb": Mailbox((ep << 1) + 2)}
            par = ep & 1
            g = lane // 16  # K chunk of the MFMA operands; column quad of the result
            j = lane % 16  # the result's row (request); the weight operand's column
            tile = bid * COLS + wave * 16
            jr = fx.Int32((j < b).select(j, fx.Int32(0)))
            temp = fx.Int32(fx.ptr_load(lds.ctl.ptr + (4 + jr))).bitcast(fx.Float32)
            prev = fx.Int32(fx.ptr_load(lds.ctl.ptr + (4 + BMAX + jr)))
            # the K chunk operand slot t holds: t itself, or under lsuS (hipBLASLt's StaggerU at bs 1-2) the
            # slot's 128-K iteration rotated by this tile's start (bid % 4), so the four chains run in its order
            if const_expr(order == "lsuS"):
                rot = bid & fx.Int32(3)
                kchunk = [
                    fx.Int32(t % 4)
                    + fx.Int32(4) * ((fx.Int32(t // 4) + rot) & fx.Int32(3))
                    for t in range(KSTEPS)
                ]
            else:
                kchunk = [fx.Int32(t) for t in range(KSTEPS)]
            # this wave's 16 markov_w2 rows, every K step, held for all the steps
            wcol = tile + j
            wrow = fx.Int32((wcol < width).select(wcol, fx.Int32(width - 1)))
            rw2 = rsrc(w2)
            aw = [
                fx.Vector(
                    bo.buffer_load(
                        rw2,
                        (wrow * DIM + 32 * kchunk[t] + 8 * g) // 2,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for t in range(KSTEPS)
            ]
            # the lane's four result columns c0 .. c0 + 3 of row j
            c0 = tile + 4 * g
            live = (j < b) & (c0 < width)
            cr = fx.Int32((c0 < width).select(c0, fx.Int32(0)))
            rbase = rsrc(base)
            bw = [
                fx.Vector(
                    bo.buffer_load(
                        rbase,
                        ((jr * GAMMA + s) * width + cr) // 2,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                for s in range(GAMMA)
            ]
            quad = (vstart + cr) >> 2
            rw1 = rsrc(w1)
            rlog = rsrc(logits)
            sbase = scratch + fx.Int64(par) * fx.Int64(GAMMA * BMAX * nb * ENTRY)
            own = (
                sym
                + fx.Int64(region_off)
                + fx.Int64(par) * fx.Int64(GAMMA * tp * BMAX * ENTRY)
            )
            bases = peer_bases(peers, tp)
            for s in range_constexpr(GAMMA):
                # ---- the bias GEMV: 16 columns x 16 rows a wave
                bwv = [
                    fx.Vector(
                        bo.buffer_load(
                            rw1,
                            (prev * DIM + 32 * kchunk[t] + 8 * g) // 2,
                            vec_width=4,
                            dtype=T.i32,
                        )
                    )
                    for t in range(KSTEPS)
                ]
                acc = _bias_sum(aw, bwv, order)
                # ---- values, step logits, keys
                b01 = bf2_f32(bw[s][0])
                b23 = bf2_f32(bw[s][1])
                bvals = [b01[0], b01[1], b23[0], b23[1]]
                vals = []
                for v in range_constexpr(4):
                    bias = fx.Float32(fx.Float32(acc[v]).to(fx.BFloat16))
                    vals.append(bvals[v] + bias)
                if live:
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [x.bitcast(fx.Int32) for x in vals], fx.Int32
                        ),
                        rlog,
                        (jr * GAMMA + s) * width + cr,
                    )
                w0, w1_, w2_, w3 = _philox(quad, jr, fx.Int32(s), noise_lo, key0, key1)
                words = [w0, w1_, w2_, w3]
                sampled = temp != fx.Float32(0.0)
                bk = fx.Float32(neg_inf)
                bi = fx.Int32(NO_INDEX)
                for v in range_constexpr(4):
                    u = (_uitofp(words[v]) + fx.Float32(0.5)) * fx.Float32(
                        _UNIFORM_SCALE
                    )
                    lg = fx.Float32(fmath.log(-fx.Float32(_OCML_LOG1P(fx.Float32(-u)))))
                    noisy = vals[v] / temp - lg
                    k = fx.Float32(sampled.select(noisy, vals[v]))
                    k = fx.Float32(live.select(k, fx.Float32(neg_inf)))
                    i = fx.Int32(live.select(vstart + cr + v, fx.Int32(NO_INDEX)))
                    bk, bi = _pick(bk, bi, k, i)
                # ---- the wave's best a row (lanes j, j + 16, j + 32, j + 48), then the CTA's
                bk, bi = _xpick(bk, bi, 16)
                bk, bi = _xpick(bk, bi, 32)
                if lane < 16:
                    fx.ptr_store(bk, lds.red_k.ptr + (wave * 16 + lane))
                    fx.ptr_store(bi, lds.red_i.ptr + (wave * 16 + lane))
                gpu.barrier()
                if tid < b:
                    ck = fx.ptr_load(lds.red_k.ptr + tid)
                    ci = fx.ptr_load(lds.red_i.ptr + tid)
                    for w in range_constexpr(1, WAVES):
                        ck, ci = _pick(
                            ck,
                            ci,
                            fx.ptr_load(lds.red_k.ptr + (w * 16 + tid)),
                            fx.ptr_load(lds.red_i.ptr + (w * 16 + tid)),
                        )
                    ctx["mb"].put_words(
                        sreg(sbase, 0, "markov_cta"),
                        2 * ((s * BMAX + tid) * nb + bid),
                        [ck.bitcast(fx.Int32), ci],
                    )
                # ---- CTA 0: this rank's best a row -> every rank       (wait 1)
                if bid == 0:
                    rrow = tid // 32  # 32 threads a row
                    q = tid % 32
                    if rrow < b:
                        specs = []
                        for m in range_constexpr(-(-nb // 32)):
                            cta = fx.Int32(
                                (q + 32 * m < nb).select(q + 32 * m, fx.Int32(nb - 1))
                            )
                            specs.append(
                                (
                                    sreg(sbase, 0, "markov_cta"),
                                    2 * ((s * BMAX + rrow) * nb + cta),
                                    2,
                                )
                            )
                        got = ctx["mb"].poll(specs)
                        rk = fx.Float32(neg_inf)
                        ri = fx.Int32(NO_INDEX)
                        for m in range_constexpr(len(specs)):
                            rk, ri = _pick(
                                rk, ri, got[m][0].bitcast(fx.Float32), got[m][1]
                            )
                        for off in (1, 2, 4, 8, 16):
                            rk, ri = _xpick(rk, ri, off)
                        if q == 0:
                            for p in range_constexpr(tp):
                                ctx["mb"].put_words(
                                    preg(
                                        bases[p]
                                        + fx.Int64(region_off)
                                        + fx.Int64(par)
                                        * fx.Int64(GAMMA * tp * BMAX * ENTRY),
                                        0,
                                        "markov_rank",
                                    ),
                                    2 * ((s * tp + rank) * BMAX + rrow),
                                    [rk.bitcast(fx.Int32), ri],
                                )
                # ---- every CTA: the ranks' bests -> the token of each row       (wait 2)
                src = tid // BMAX
                row = tid % BMAX
                if (src < tp) & (row < b):
                    (pg,) = ctx["mb"].poll(
                        [
                            (
                                preg(own, 0, "markov_rank"),
                                2 * ((s * tp + src) * BMAX + row),
                                2,
                            )
                        ]
                    )
                    fx.ptr_store(pg[0].bitcast(fx.Float32), lds.px_k.ptr + tid)
                    fx.ptr_store(pg[1], lds.px_i.ptr + tid)
                gpu.barrier()
                if tid < b:
                    xk = fx.ptr_load(lds.px_k.ptr + tid)
                    xi = fx.ptr_load(lds.px_i.ptr + tid)
                    for p in range_constexpr(1, tp):
                        xk, xi = _pick(
                            xk,
                            xi,
                            fx.ptr_load(lds.px_k.ptr + (p * BMAX + tid)),
                            fx.ptr_load(lds.px_i.ptr + (p * BMAX + tid)),
                        )
                    fx.ptr_store(xi, lds.tok.ptr + tid)
                    if bid == 0:
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [
                                    xi,
                                    fx.Int32(
                                        (xi < 0).select(fx.Int32(-1), fx.Int32(0))
                                    ),
                                ],
                                fx.Int32,
                            ),
                            rsrc(out),
                            (tid * GAMMA + s) * 2,
                        )
                gpu.barrier()
                prev = fx.Int32(fx.ptr_load(lds.tok.ptr + jr))
        # ---- arrival: the last CTA to get here moves the noise counter and the epoch on
        gpu.barrier()
        if tid == 0:
            old = fx.llvm.atomic_add(
                fx.inttoptr(
                    fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                    epoch + fx.Int64(4 * ARRIVE_WORD),
                ),
                fx.Int32(1),
                syncscope="agent",
            )
            if fx.Int32(old) == nb - 1:
                lo = noise_lo + fx.Int32(1)
                hi = fx.Int32(fx.ptr_load(lds.ctl.ptr + 2)) + fx.Int32(
                    (lo == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                )
                bo.buffer_store(
                    fx.Int32(0), rsrc(epoch), ARRIVE_WORD, cache_modifier=CM_DEV
                )
                bo.buffer_store(
                    fx.Vector.from_elements([lo, hi], fx.Int32),
                    rsrc(offset),
                    0,
                    cache_modifier=CM_DEV,
                )
                bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)

    @flyc.jit
    def launch(
        base: Int64,
        anchor: Int64,
        astride: Int32,
        temps: Int64,
        offset: Int64,
        w1: Int64,
        w2: Int64,
        out: Int64,
        logits: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        vstart: Int32,
        key0: Int32,
        key1: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kmarkov(
            base, anchor, astride, temps, offset, w1, w2, out, logits, scratch,
            sym, peers, rank, epoch, vstart, key0, key1,
        ).launch(grid=(nb,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


# the launch's cache key covers this module and every plugin / aiter module it imports (test_source_digest)
SOURCES = kernel_sources(__name__)


def _signed32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= 1 << 31 else x


class MarkovRunner:
    """One rank's Markov block launches: the peer buffer (guard flags + the rank exchange),
    the device scratch, the epoch / guard words and the kernels a row count. ``group``: a CPU
    (gloo) group of the ``tp`` ranks, None at TP 1. Collective: every rank builds it in the
    same order. The peer buffer is never closed (MI355X hands a freed uncached page back
    with stale data)."""

    def __init__(
        self, device, rank: int, tp: int, group, width: int, deadline_s: float = 30.0
    ):
        import torch.distributed as dist

        from sgl_amd_mono.common.peer import PeerBuffer

        self.device = torch.device(device)
        self.rank, self.tp, self.width = rank, tp, width
        self.peer = PeerBuffer(
            FLAG_BYTES + peer_region_bytes(tp), group, rank, tp, self.device
        )
        self.peer.bytes.zero_()
        self.scratch = torch.zeros(
            scratch_bytes(width) // 4, dtype=torch.int32, device=self.device
        )
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=self.device)
        # a random first epoch, the same on every rank: tags an earlier process left in a
        # reused page never match this one's
        e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
        if tp > 1:
            dist.broadcast_object_list(
                e0, src=dist.get_global_rank(group, 0), group=group
            )
        self.epoch[0] = e0[0]
        ticks = guard.deadline_ticks(deadline_s)
        self.epoch[guard.GUARD_DEADLINE] = _signed32(ticks)
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self._k: dict = {}
        torch.cuda.synchronize(self.device)
        if tp > 1:
            dist.barrier(group=group)

    def kernel(self, b: int):
        if b not in self._k:
            self._k[b] = build_markov(b, self.width, self.tp)
        return self._k[b]

    def precompile(self, b: int) -> None:
        """Compile the ``b``-row launch without running it."""
        from sgl_amd_mono.common.precompile import compile_only

        compile_only(self.kernel(b))

    def run(
        self, *, base, anchor, astride, temps, offset, w1, w2, out, logits, vstart, key
    ):
        """One block: ``base`` [b * GAMMA, width] bf16 (contiguous), ``anchor`` an int64 view
        whose request r is at element r * astride, ``temps`` [b] f32, ``offset`` int64 [1],
        ``out`` int64 [b * GAMMA], ``logits`` [b, GAMMA, width] f32."""
        b = base.shape[0] // GAMMA
        assert base.shape == (b * GAMMA, self.width) and base.dtype == torch.bfloat16
        assert base.is_contiguous() and logits.is_contiguous() and out.is_contiguous()
        assert logits.shape == (b, GAMMA, self.width) and logits.dtype == torch.float32
        assert w2.shape == (self.width, DIM) and w2.is_contiguous()
        assert w1.shape[1] == DIM and w1.is_contiguous()
        assert temps.dtype == torch.float32 and offset.dtype == torch.int64
        self.kernel(b)(
            base.data_ptr(), anchor.data_ptr(), int(astride), temps.data_ptr(), offset.data_ptr(),
            w1.data_ptr(), w2.data_ptr(), out.data_ptr(), logits.data_ptr(), self.scratch.data_ptr(),
            self.peer.local, self.peer.addresses.data_ptr(), self.rank, self.epoch.data_ptr(),
            int(vstart), _signed32(int(key)), _signed32(int(key) >> 32),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def errors(self) -> list:
        """The guard's error words (deadline site + 1, peer, fault): all zero when clean."""
        return [int(x) for x in self.epoch[3:6].tolist()]
