# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1): the mHC boundary's stage functions with the cache policies of a layer launch's hand-offs.

``stages/mhc_boundary_kernel.py`` (the boundary, the guarded waits) and ``mhc_boundary_ar.py`` read the
boundary's inputs (the previous sub-layer's residual / post / comb) and write its outputs (residual', x', post',
comb') with plain loads and stores: between two stage launches the next launch reads them. In one launch a later stage reads them
(boundary B's outputs -> the FFN and the next layer's boundary A; boundary A's outputs -> the front), so those
loads and stores need the device scope (CM_DEV both ways). The functions below are the stage launch's
with two more context keys, ``c["in_cm"]`` (the inputs' loads) and ``c["out_cm"]`` (the outputs' stores), read
at trace time; with both 0 they are the stage launch's code (a gate compiles the tail and the down + boundary A
launches from them and compares with the stage launch's ISA). Weights (fn, the norm weight) keep their policies. Nothing
about a wait changes: every poll here is the stage launch's (``KM.poll_pairs``, ``KM.wait_lds_flag``).
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from sgl_amd_mono.common.ops import CM_NT

from ..stages import mhc_boundary_ar as MA
from ..stages import mhc_boundary_kernel as KM
from ..stages.compat import traced

HC, H, MIX, K = KM.HC, KM.H, KM.MIX, KM.K


# ---------------------------------------------------------------- slice stage
def slice_loads_v2_cm(c, b, x_later=False):
    """``KM.slice_loads_v2`` with the inputs' load policy ``c["in_cm"]``."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    a = c["args"]
    cm = c["in_cm"]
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
        KM.ld_f32(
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
            KM.ld_i32(a["res_in"], ((tc * HC + j) * H + col0) // 2, 2, cm)
            for j in range(HC)
        ]
        xv = None if x_later else KM.ld_i32(a["x"], (tc * H + col0) // 2, 2)
        pv = KM.ld_f32(a["post_in"], tc * HC, 4, cm)
        cv = [KM.ld_f32(a["comb_in"], (tc * HC + j) * HC, 4, cm) for j in range(HC)]
        rows.append((t, t < S, rr, xv, pv, cv))
    return col0, fn, rows


def store_resid_cm(c, t, col0, rp):
    """``KM.store_resid`` with the outputs' store policy ``c["out_cm"]``."""
    a = c["args"]
    for i in range(HC):
        KM.st(
            a["res_out"],
            ((t * HC + i) * H + col0) // 2,
            fx.Vector.from_elements(KM.pack_bf16(rp[i]), fx.Int32),
            c["out_cm"],
        )


@traced
def stage_slice_v2_cm(c, b, pre=None):
    """``KM.stage_slice_v2`` with ``store_resid_cm``."""
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    if const_expr(pre is None):
        pre = slice_loads_v2_cm(c, b)
    col0, fn, rows = pre
    sp1 = ((wave >> 1) & 1) == 1
    ah, al = KM.hi_lo([fn[q // 4][q % 4] for q in range(8)])
    for nt in range_constexpr(c["NT"]):
        rp = KM.slice_rows(c, nt, rows[nt])
        if rows[nt][1] & ((wave & 3) == 0):
            store_resid_cm(c, rows[nt][0], col0, rp)
        bh, bl = KM.b_operand(
            [sp1.select(rp[2 + q // 4][q % 4], rp[q // 4][q % 4]) for q in range(8)]
        )
        acc = KM.mfma3(ah, al, bh, bl, fx.Vector.filled(4, 0.0, fx.Float32))
        fx.ptr_store(acc, red + ((nt * KM.WAVES + wave) * 64 + lane) * 4)
        if const_expr(c.get("tile_sync", False) and c["NT"] > 1 and nt + 1 < c["NT"]):
            # a candidate fix of the S > 16 B.comb non-determinism: the row tile's store drained and
            # the CTA past a barrier before the next tile's VALU reuses the MFMA's registers -- the order the
            # single-tile (7 / 14-row) builds have, which never showed it
            gpu.barrier()
        if const_expr(c["NT"] > 1 and nt + 1 < c["NT"] and KM.MFMA_FENCE):
            # two row tiles (S > 16): nothing of the next tile before this point, 16 wait states
            KM.rocdl.sched_barrier(0)
            KM.rocdl.s_nop(7)
            KM.rocdl.s_nop(7)
            KM.rocdl.sched_barrier(0)
    gpu.barrier()
    KM.stamp(c, 1)
    if const_expr(c["pk"]):
        for rnd in range_constexpr((S * MIX // 2 + KM.THREADS - 1) // KM.THREADS):
            if tid + KM.THREADS * rnd < S * MIX // 2:
                KM.publish_mix_v2_pk(c, b, tid + KM.THREADS * rnd)
    else:
        for rnd in range_constexpr((S * MIX + KM.THREADS - 1) // KM.THREADS):
            if tid + KM.THREADS * rnd < S * MIX:
                KM.publish_mix_v2(c, b, tid + KM.THREADS * rnd)
    if const_expr(c.get("prof", 0)):
        KM.rocdl.s_waitcnt(vmcnt=0)
    KM.stamp(c, 2)
    if const_expr(c["red2"]):
        KM.stage_tasks(c, b)


# ---------------------------------------------------------------- row stage
@traced
def row_gates_cm(c, t, tot_l):
    """``KM.row_gates`` with post_out's store policy ``c["out_cm"]``."""
    lane = c["lane"]
    a = c["args"]
    ms, misc = c["msum"], c["misc"]
    n = fx.min(lane, MIX - 1)
    if const_expr(c["red2"]):
        m = KM.poll_pairs(c, [KM.qidx(c, t, n)])[0]
    else:
        m = fx.ptr_load(ms + n)
        for w in range_constexpr(1, KM.WAVES):
            m = m + fx.ptr_load(ms + (w * 32 + n))
    tot = [KM._readlane_f32(tot_l, e) for e in range(1 + len(KM.GRAM))]
    ry, direct, z, sg, prev = KM.gates_math(c, n, m, tot[0], tot[1:])
    if lane < 4:
        fx.ptr_store(prev, misc + lane)
    if lane == 0:
        fx.ptr_store(ry, misc + 4)
        fx.ptr_store(direct, misc + 5)
    if (lane >= 4) & (lane < 8):
        KM.st(
            a["post_out"], t * HC + lane - 4, sg * fx.Float32(KM.POST_MULT), c["out_cm"]
        )
    if (lane >= 8) & (lane < MIX):
        fx.ptr_store(z, misc + (8 + lane))


@traced
def _store_comb_cm(c, t, v):
    if c["lane"] < 16:
        KM.st(c["args"]["comb_out"], t * HC * HC + c["lane"], v, c["out_cm"])


def sinkhorn_core_cm(c, t, v):
    mx = KM.max_row4(v)
    v = KM.hw_exp2((v - mx) * fx.Float32(KM.LOG2E))
    v = v / KM.sum_row4(v) + fx.Float32(KM.EPS)
    v = v / (KM.sum_col4(v) + fx.Float32(KM.EPS))
    for _ in range(KM.SINKHORN - 1):
        v = v * KM.hw_rcp(KM.sum_row4(v) + fx.Float32(KM.EPS))
        v = v * KM.hw_rcp(KM.sum_col4(v) + fx.Float32(KM.EPS))
    _store_comb_cm(c, t, v)


@traced
def sinkhorn_early_cm(c, t, tot_l):
    """``KM.sinkhorn_early`` with comb_out's store policy ``c["out_cm"]``."""
    lane = c["lane"]
    a = c["args"]
    q = lane % 16
    gr = [KM._readlane_f32(tot_l, 1 + e) for e in range(len(KM.GRAM))]
    m = KM.poll_pairs(c, [KM.qidx(c, t, 8 + q)])[0]
    tr = ((gr[KM.GDIAG[0]] + gr[KM.GDIAG[1]]) + gr[KM.GDIAG[2]]) + gr[KM.GDIAG[3]]
    rms = KM.hw_rsq(tr / fx.Float32(float(K)) + fx.Float32(KM.EPS))
    z = KM.fma(m * rms, KM.ld_f32(a["scale"], 2), KM.ld_f32(a["base"], 8 + q))
    sinkhorn_core_cm(c, t, z)


@traced
def stage_sinkhorn_cm(c, t):
    """``KM.stage_sinkhorn`` with comb_out's store policy ``c["out_cm"]``."""
    lane = c["lane"]
    a = c["args"]
    v = fx.ptr_load(c["misc"] + (16 + lane % 16))
    mx = KM.max_row4(v)
    v = KM.hw_exp2((v - mx) * fx.Float32(KM.LOG2E))
    v = v / KM.sum_row4(v) + fx.Float32(KM.EPS)
    v = v / (KM.sum_col4(v) + fx.Float32(KM.EPS))
    for _ in range_constexpr(KM.SINKHORN - 1):
        v = v * KM.hw_rcp(KM.sum_row4(v) + fx.Float32(KM.EPS))
        v = v * KM.hw_rcp(KM.sum_col4(v) + fx.Float32(KM.EPS))
    if lane < 16:
        KM.st(a["comb_out"], t * HC * HC + lane, v, c["out_cm"])


def row_norm_cm(c, t, rbw, wv):
    """``KM.row_norm`` with x_out's store policy ``c["out_cm"]``."""
    a, misc, k = c["args"], c["misc"], c["tid"]
    p = [fx.ptr_load(misc + j) for j in range(HC)]
    ry = fx.ptr_load(misc + 4)
    ws = KM.unpack16(wv)
    outs = []
    for cc in range(16):
        r = [KM.bf_at(rbw[i], cc) for i in range(HC)]
        outs.append(KM.norm_out(KM.fold(p, r), ws[cc], ry))
    words = KM.pack_bf16(outs)
    for h in range(2):
        KM.st(
            a["x_out"],
            t * (H // 2) + k * 8 + 4 * h,
            fx.Vector.from_elements(words[4 * h : 4 * h + 4], fx.Int32),
            c["out_cm"],
        )


@traced
def stage_row_cm(c, t, pre=None):
    """``KM.stage_row`` (phase A, the slices' summed mixes, gates, y + norm, Sinkhorn) with the outputs' store
    policy ``c["out_cm"]`` (x_out, post_out, comb_out)."""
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
    if const_expr(c["es"]):
        KM._clear_flag(c)
    gpu.barrier()
    # wave 0 lane e < 11: the row's sum R'^2 / Gram entry e (8 waves in order), kept in a register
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
    if const_expr(c["es"]):
        # early Sinkhorn: wave 7 forms its own comb logits from the summed mixes and starts at once; waves 0-6
        # wait for wave 0's gates on an LDS flag (no block barrier that would hold wave 7)
        if wave == 0:
            row_gates_cm(c, t, tot_l)
            KM.rocdl.s_waitcnt(lgkmcnt=0)
            fx.ptr_store(c["tag"].bitcast(fx.Float32), c["misc"] + 6)
        if wave == KM.WAVES - 1:
            sinkhorn_early_cm(c, t, tot_l)
        KM.wait_lds_flag(
            c
        )  # wave 0 passes at once; wave 7 after its Sinkhorn (it must see misc[5] too)
        if live:
            row_norm_cm(c, t, rbw, wv)
        if fx.ptr_load(c["misc"] + 5) != fx.Float32(0.0):
            gpu.barrier()
            KM.row_direct_norm(c, rbw, live)
            if live:
                row_norm_cm(c, t, rbw, wv)
    else:
        if wave == 0:
            row_gates_cm(c, t, tot_l)
        gpu.barrier()
        if fx.ptr_load(c["misc"] + 5) != fx.Float32(0.0):
            KM.row_direct_norm(c, rbw, live)
        KM.stamp(c, 3)
        if live:
            row_norm_cm(c, t, rbw, wv)
        if wave == KM.WAVES - 1:
            stage_sinkhorn_cm(c, t)
    if const_expr(c.get("prof", 0)):
        KM.rocdl.s_waitcnt(vmcnt=0)
    KM.stamp(c, 4)
    KM.stamp(c, 5, (KM.WAVES - 1) * 64)


def row_inputs_cm(c, t):
    """Row t's inputs of a row task (threads < 448: 16 columns each; issued first): residual (4 streams), post,
    comb with ``c["in_cm"]``, the norm weight plain."""
    tid = c["tid"]
    a = c["args"]
    cm = c["in_cm"]
    k = fx.min(tid, KM.ROW_THREADS - 1)
    w0 = k * 8
    rr = [
        [
            KM.ld_i32(a["res_in"], (t * HC + j) * (H // 2) + w0 + 4 * h, 4, cm)
            for h in range(2)
        ]
        for j in range(HC)
    ]
    pv = KM.ld_f32(a["post_in"], t * HC, 4, cm)
    cv = [KM.ld_f32(a["comb_in"], (t * HC + j) * HC, 4, cm) for j in range(HC)]
    wv = [KM.ld_i32(a["norm_w"], w0 + 4 * h, 4) for h in range(2)]
    return k, rr, pv, cv, wv


@traced
def stage_row_ar_v2_cm(c, t):
    """``MA.stage_row_ar_v2`` (row task t: its row's inputs issued first, x of the row from this rank's AG region,
    the row stage) with ``row_inputs_cm`` and ``stage_row_cm``."""
    tid = c["tid"]
    k, rr, pv, cv, wv = row_inputs_cm(c, t)
    if const_expr(c.get("prof", 0) and c.get("ps", 0)):
        KM.rocdl.s_waitcnt(vmcnt=0)
        KM.stamp(c, 7)
    o0 = (k % 2) * 2
    if const_expr(c["agd"]):
        # agd: row t of every tile straight from this rank's AG region (thread k: tile k // 2, octs o0, o0 + 1)
        ag = c["own"] + fx.Int64(MA.sent_bytes(c["S"], c["tp"]) // 2)
        tile = k // 2
        xv = MA.poll_octs_keep(
            c,
            ag,
            [
                MA.s2_word(tile // MA.SCHUNKS, tile % MA.SCHUNKS, t, c["S"], o0 + h)
                for h in range(2)
            ],
            tid < KM.ROW_THREADS,
            label="ag (row CTA)",
        )
    else:
        xv = MA.poll_xrow(
            c,
            [MA.xrow_word(t, k // 2, o0), MA.xrow_word(t, k // 2, o0 + 1)],
            tid < KM.ROW_THREADS,
        )
    KM.stamp(c, 6)
    stage_row_cm(c, t, pre=(rr, xv, pv, cv, wv))
