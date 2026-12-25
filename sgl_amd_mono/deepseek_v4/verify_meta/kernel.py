# SPDX-License-Identifier: Apache-2.0
"""One FlyDSL launch that writes every tensor of a DSpark step's in-graph attention metadata on DeepSeek-V4-Pro
(target verify, or the draft's SWA-only flavor; layout.py lists them), bit for bit as
SGLang's 93 (verify) / 63 (draft) GPU operations do.

Grid: N * CPR row workgroups (row t, column chunk c) + 4 global workgroups (1 for the draft), 256 threads each.
No workgroup waits on another: each recomputes the few per-row values it needs (N <= 28 rows) from the raw
inputs (request slots, lengths, write locations).

* row workgroups: the page table row, its fp4-schedule copy (guarded), the c128 page indices and the HCA stream
  tail (all from one req_to_token gather a page column), the -1 top-k row; chunk 0 also the SWA page indices row
  (req_to_token -> full_to_swa) and the SWA prefix of the three decode streams. Every load is issued before the
  stores (a store the compiler cannot prove apart from a later load would serialize them).
* global workgroup 0: the per-row vectors (lengths, positions, write slots, prefill maps, SWA ring slots) and the
  stream indptrs; 1: the c4 compressor plan and the fp4 K-write slots; 2: the c128 plan; 3: the fp4 prefill
  schedule (split factor and prefix sums by wave reductions, cta_info by a binary search in LDS).

Integer semantics follow each SGLang op: Triton / C ``//`` and ``%`` truncate (``_tdiv`` / ``_srem``), torch's
floor (``//`` on FlyDSL signed ints is floor too; ``_fmod``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import wave_incl_scan, wave_max, wave_sum
from sgl_amd_mono.common.plan import kernel_sources

SOURCES = kernel_sources(__name__)

THREADS = 256
_STREAM = fx.Stream(None)


def _rs(addr):
    return bo.create_buffer_resource_from_addr(addr)


def _ld32(rs, i):
    return fx.Int32(bo.buffer_load(rs, fx.Int32(i), vec_width=1, dtype=T.i32))


def _ld64(rs, i):
    v = fx.Vector(bo.buffer_load(rs, fx.Int32(i) * 2, vec_width=2, dtype=T.i32))
    return (fx.Int64(v[1]) << 32) | fx.Int64(fx.Uint32(v[0]))


def _st32(rs, i, x):
    bo.buffer_store(fx.Int32(x), rs, fx.Int32(i))


def _st64(rs, i, x):
    x = fx.Int64(x)
    vec = fx.Vector.from_elements([fx.Int32(x), fx.Int32(x >> 32)], fx.Int32)
    bo.buffer_store(vec, rs, fx.Int32(i) * 2)


def _tdiv(a, d):
    """C / Triton integer division (toward zero) by a positive compile-time d."""
    q = a // d  # floor
    return ((a < 0) & ((a - q * d) != 0)).select(q + 1, q)


def _srem(a, d):
    return a - _tdiv(a, d) * d


def _fmod(a, d):
    """torch / Python modulo (floor) by a positive compile-time d."""
    return a - (a // d) * d


def _udiv(a, b):
    """a // b for a >= 0, b > 0 (unsigned division; equals Triton's on these)."""
    return fx.Int32(fx.Uint32(a) // fx.Uint32(b))


def build(p, offs):
    """Kernel for plan ``p`` (layout.Plan) and arena offsets ``offs`` (name -> (arena, byte offset, dtype, shape))."""
    B, D, N = p.B, p.D, p.N
    DRAFT = p.draft
    assert N <= 64 and p.swa_w <= THREADS and p.win <= THREADS and p.win == p.swa_w
    PAGE, NC, C128P, W128, TOPKW = p.page, p.num_cols, p.c128p, p.w128, p.topk_w
    VPT = 4  # page columns a thread
    CPR = max(1, -(-NC // (THREADS * VPT)))  # column chunks (workgroups) a row
    ROWWG = N * CPR
    GWG = 1 if DRAFT else 4  # global workgroups after the row ones
    GW = p.pw + 4  # guarded width
    TOPK_PER = max(1, -(-TOPKW // CPR))
    P = p.cta
    S_MAX = max(1, (p.pw * 64 + 255) // 256)

    def W(name):  # word index (int32 units) of a 32-bit / byte tensor in arena 0
        a, o, _, _ = offs[name]
        assert a == 0 and o % 4 == 0
        return o // 4

    def Q(name):  # element index (int64 units) of an int64 tensor in arena 1
        a, o, _, _ = offs[name]
        assert a == 1 and o % 8 == 0
        return o // 8

    keyed = (
        ("sources", SOURCES),
        DRAFT,
        B,
        D,
        PAGE,
        NC,
        C128P,
        W128,
        TOPKW,
        p.swa_w,
        p.win,
        p.ring,
        p.swa_pages,
        p.pw,
        P,
        p.max_kv_len,
        p.index_topk,
        p.ring_c4,
        p.ring_c128,
        p.map_n,
        p.r2t_stride,
        p.cta_w,
        tuple(sorted((k, v[0], v[1]) for k, v in offs.items())),
    )

    name = kernel_symbol(
        "dsv4_draft_meta" if DRAFT else "dsv4_verify_meta", b=B, d=D, c=NC
    )

    @fx.struct
    class Lds:
        incl: fx.Array[fx.Int32, 64, 16]
        excl: fx.Array[fx.Int32, 64, 16]
        ch: fx.Array[fx.Int32, 64, 16]
        le: fx.Array[fx.Int32, 64, 16]
        sc: fx.Array[fx.Int32, 16, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k(
        seq: Int64,
        req: Int64,
        loc: Int64,
        fbloc: Int64,
        r2t: Int64,
        mp: Int64,
        a32: Int64,
        a64: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds).peek()
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        rs_seq, rs_req, rs_loc, rs_fb, rs_mp = (
            _rs(seq),
            _rs(req),
            _rs(loc),
            _rs(fbloc),
            _rs(mp),
        )
        A, Q8 = _rs(a32), _rs(a64)
        # per request: the committed length and the request slot (B <= 4 scalar loads)
        Ls = [_ld64(rs_seq, b) for b in range(B)]
        Rs = [_ld64(rs_req, b) for b in range(B)]

        def casual_of(u):  # u: compile-time row
            return fx.Int32(Ls[u // D] + (1 + u % D))

        def swa_len_of(cu):
            return fx.min(cu, fx.Int32(128))

        def pick(vals, t):  # vals[t] for a run-time t (unrolled select chain)
            out = vals[0]
            for u in range_constexpr(1, len(vals)):
                out = (t == u).select(vals[u], out)
            return out

        cas = [casual_of(u) for u in range(N)]
        swal = [swa_len_of(c) for c in cas]
        c4r = [_tdiv(c, 4) for c in cas]
        if const_expr(DRAFT):
            # the draft's streams carry no compressed tail
            hcal = [fx.Int32(0) for c in cas]
            csal = [fx.Int32(0) for c in cas]
        else:
            hcal = [_tdiv(c, 128) for c in cas]
            csal = [fx.min(x, fx.Int32(p.index_topk)) for x in c4r]

        if bid < ROWWG:
            # ------------------------------------------------ a row's page columns (chunk c of row t)
            t = bid // CPR
            c = bid - t * CPR
            reqt = pick([Rs[u // D] for u in range(N)], t)
            cast = pick(cas, t)
            post = cast - 1
            swalt = pick(swal, t)
            hcalt = pick(hcal, t)
            hp = fx.Int32(0)
            sp = fx.Int32(0)
            cp = fx.Int32(0)
            for u in range_constexpr(N):
                before = fx.Int32(u) < t
                hp = hp + before.select(swal[u] + hcal[u], fx.Int32(0))
                sp = sp + before.select(swal[u], fx.Int32(0))
                cp = cp + before.select(swal[u] + csal[u], fx.Int32(0))
            row_r2t = _rs(r2t + reqt * (p.r2t_stride * 4))
            # every load first (clamped in range, used only where SGLang writes): the stores that follow cannot
            # be ordered before a later load they might alias, so loads interleaved with them would serialize
            vals = []
            for v in range_constexpr(VPT):
                col = c * (THREADS * VPT) + v * THREADS + tid
                vals.append(_ld32(row_r2t, fx.min(col, fx.Int32(NC - 1)) * PAGE))
            # get_swa_page_indices: r2t[req, pos - k] (k = tid), -1 before the request, through full_to_swa
            off = post - tid
            before = off < 0
            raw = _ld32(
                row_r2t, fx.min(fx.max(off, fx.Int32(0)), fx.Int32(p.r2t_stride - 1))
            )
            raw = before.select(fx.Int32(-1), raw)
            mi = (raw < 0).select(raw + p.map_n, raw)
            # (an index SGLang would reject as out of range is clamped: a wrong value, never a fault)
            mi = fx.min(fx.max(mi, fx.Int32(0)), fx.Int32(p.map_n - 1))
            swa_val = fx.Int32(
                _ld64(rs_mp, ((c == 0) & (tid < p.swa_w)).select(mi, fx.Int32(0)))
            )
            for v in range_constexpr(VPT):
                col = c * (THREADS * VPT) + v * THREADS + tid
                if col < NC:
                    q = vals[v] // PAGE  # floor, as page_table_from_req_to_token
                    _st32(A, W("page_table") + t * NC + col, q)
                    if const_expr(not DRAFT):
                        _st32(A, W("guarded") + t * GW + col, q)
                        for e in range_constexpr(C128P):
                            jj = col * C128P + e
                            pi = (jj < hcalt).select(q * C128P + e, fx.Int32(-1))
                            _st32(A, W("c128_page_indices") + t * W128 + jj, pi)
                            if jj < hcalt:
                                _st32(
                                    A,
                                    W("hca_indices") + hp + swalt + jj,
                                    (pi >= 0).select(pi + p.swa_pages, fx.Int32(-1)),
                                )
            if const_expr(not DRAFT):
                for v in range_constexpr(-(-TOPK_PER // THREADS)):
                    i = c * TOPK_PER + v * THREADS + tid
                    if (i < TOPKW) & (v * THREADS + tid < TOPK_PER):
                        _st32(
                            A, W("c4_sparse_page_indices") + t * TOPKW + i, fx.Int32(-1)
                        )
            if c == 0:
                if const_expr(not DRAFT):
                    if tid < GW - NC:
                        _st32(A, W("guarded") + t * GW + NC + tid, fx.Int32(0))
                    if tid < W128 - NC * C128P:
                        _st32(
                            A,
                            W("c128_page_indices") + t * W128 + NC * C128P + tid,
                            fx.Int32(-1),
                        )
                if tid < p.swa_w:
                    _st32(A, W("swa_page_indices") + t * p.swa_w + tid, swa_val)
                    # the SWA prefix of the three decode streams
                    n = fx.min(post + 1, fx.Int32(p.win))
                    if tid < n:
                        absp = post - n + 1 + tid
                        paged = fx.Int32(reqt) * p.ring + _srem(absp, p.ring)
                        _st32(A, W("swa_indices") + sp + tid, paged)
                        _st32(A, W("csa_indices") + cp + tid, paged)
                        _st32(A, W("hca_indices") + hp + tid, paged)
        else:
            # ------------------------------------------------ the global workgroups: g 0 the per-row vectors and the
            # stream indptrs, g 1 the c4 plan and the fp4 K-write slots, g 2 the c128 plan, g 3 the fp4 schedule
            g = bid - ROWWG
            if g == 0:
                if tid < N:
                    t = tid
                    b = t // D
                    Lb = pick([Ls[u // D] for u in range(N)], t)
                    rq = pick([Rs[u // D] for u in range(N)], t)
                    cast = pick(cas, t)
                    post = cast - 1
                    _st32(A, W("seq_lens_casual") + t, cast)
                    _st32(A, W("positions_casual") + t, post)
                    _st32(A, W("swa_topk_lengths") + t, fx.min(cast, fx.Int32(128)))
                    if const_expr(not DRAFT):
                        c4rt = pick(c4r, t)
                        c128rt = pick(hcal, t)
                        lt = _ld32(rs_loc, t)
                        _st32(A, W("c4_topk_lengths_raw") + t, c4rt)
                        _st32(
                            A,
                            W("c4_topk_lengths_clamp1") + t,
                            fx.max(c4rt, fx.Int32(1)),
                        )
                        _st32(
                            A,
                            W("c4_sparse_topk_lengths") + t,
                            fx.min(fx.max(c4rt, fx.Int32(1)), fx.Int32(p.index_topk)),
                        )
                        _st32(
                            A,
                            W("c4_sparse_topk_lengths_raw") + t,
                            fx.min(c4rt, fx.Int32(p.index_topk)),
                        )
                        _st32(A, W("c128_topk_lengths_raw") + t, c128rt)
                        _st32(
                            A,
                            W("c128_topk_lengths_clamp1") + t,
                            fx.max(c128rt, fx.Int32(1)),
                        )
                        c4o = (_srem(cast, 4) == 0).select(
                            fx.Int64(_tdiv(lt, 4)), fx.Int64(0)
                        )
                        c128o = (_srem(cast, 128) == 0).select(
                            fx.Int64(_tdiv(lt, 128)), fx.Int64(0)
                        )
                        _st64(Q8, Q("c4_out_loc") + t, c4o)
                        _st64(Q8, Q("c128_out_loc") + t, c128o)
                        _st64(Q8, Q("u_c4_out_loc") + t, c4o + p.swa_pages)
                        _st64(Q8, Q("u_c128_out_loc") + t, c128o + p.swa_pages)
                        _st64(Q8, Q("fp4_q_positions") + t, fx.Int64(post))
                    _st64(Q8, Q("req_rep") + t, rq)
                    Sb = Lb + D
                    extb = fx.max(fx.min(fx.Int64(D), Sb), fx.Int64(1))
                    _st64(Q8, Q("pf_state_slot") + t, rq)
                    _st64(Q8, Q("pf_chunk_start") + t, Sb - extb)
                    cu = fx.Int64(0)
                    for u in range_constexpr(B):
                        Su = Ls[u] + D
                        eu = fx.max(fx.min(fx.Int64(D), Su), fx.Int64(1))
                        cu = cu + (fx.Int32(u) < b).select(eu, fx.Int64(0))
                    _st64(Q8, Q("pf_cu_q") + t, cu)
                    _st64(Q8, Q("pf_final_pos") + t, Sb - 1)
                    _st32(
                        A,
                        W("swa_loc") + t,
                        fx.Int32(rq * p.ring + _fmod(fx.Int64(post), p.ring)),
                    )
                    fl = _ld64(rs_fb, t)
                    fl = (fl < 0).select(fl + p.map_n, fl)
                    fl = fx.min(fx.max(fl, fx.Int64(0)), fx.Int64(p.map_n - 1))
                    _st32(
                        A,
                        W("swa_out_cache_loc") + t,
                        fx.Int32(_ld64(rs_mp, fx.Int32(fl))),
                    )
                    # stream indptrs: entry t + 1
                    hp = fx.Int32(0)
                    sp = fx.Int32(0)
                    cp = fx.Int32(0)
                    for u in range_constexpr(N):
                        upto = fx.Int32(u) <= t
                        hp = hp + upto.select(swal[u] + hcal[u], fx.Int32(0))
                        sp = sp + upto.select(swal[u], fx.Int32(0))
                        cp = cp + upto.select(swal[u] + csal[u], fx.Int32(0))
                    _st32(A, W("swa_indptr") + t + 1, sp)
                    _st32(A, W("hca_indptr") + t + 1, hp)
                    _st32(A, W("csa_indptr") + t + 1, cp)
                    if t == 0:
                        _st32(A, W("swa_indptr"), fx.Int32(0))
                        _st32(A, W("hca_indptr"), fx.Int32(0))
                        _st32(A, W("csa_indptr"), fx.Int32(0))
            if const_expr(not DRAFT):

                def plan(cr, ring, kc, kw):
                    """Entry q = tid (< N) of the compressor plan of ratio cr, as c_plan.cuh's GPU path writes it: kernel 0
                    emits the events in token order (one wave; its LDS slot counter hands slots out in lane order), then
                    invalid entries; kernel 1 translates them to the request's state ring. The q-th event is found request
                    by request in closed form (B steps)."""
                    q = tid
                    window = cr * (2 if cr == 4 else 1)
                    mtp_pad = ring - window + 2 if ring > window else 0
                    c_w = [fx.Int32(-1), fx.Int32(0), fx.Int32(-1), fx.Int32(-1)]
                    w_w = [fx.Int32(-1), fx.Int32(-1)]
                    base_c = fx.Int32(0)
                    base_w = fx.Int32(0)
                    for b in range_constexpr(B):
                        sl = fx.Int32(Ls[b] + D)
                        el = fx.Int32(
                            fx.max(fx.min(fx.Int64(D), Ls[b] + D), fx.Int64(1))
                        )
                        pl = sl - el
                        rid = Rs[b]
                        # compress events: the j in [0, D) with (pl + j + 1) % cr == 0, every cr from j0
                        j0 = _fmod(fx.Int32(0) - (pl + 1), cr)
                        cnt_c = (j0 < D).select((D - 1 - j0) // cr + 1, fx.Int32(0))
                        m = q - base_c
                        hit_c = (m >= 0) & (m < cnt_c)
                        j = j0 + m * cr
                        position = pl + j
                        buf_len = window - fx.min(j + 1, fx.Int32(window))
                        p0 = fx.max(position - cr, fx.Int32(0))
                        rp0 = _tdiv(
                            fx.Int32(rid * ring + fx.Int64(_srem(p0, ring))), cr
                        )
                        rp1 = _tdiv(
                            fx.Int32(rid * ring + fx.Int64(_srem(position, ring))), cr
                        )
                        has_buf = buf_len > 0
                        c_w[0] = hit_c.select(position + 1, c_w[0])
                        c_w[1] = hit_c.select((j + b * D) | (buf_len << 16), c_w[1])
                        c_w[2] = hit_c.select(has_buf.select(rp0, fx.Int32(-1)), c_w[2])
                        c_w[3] = hit_c.select(has_buf.select(rp1, fx.Int32(b)), c_w[3])
                        base_c = base_c + cnt_c
                        # write events: the j in [0, D) with pl + j >= first_w
                        last_c = _tdiv(sl, cr) * cr
                        first_w = fx.min(last_c - (cr if cr == 4 else 0), sl - mtp_pad)
                        jw = fx.min(fx.max(first_w - pl, fx.Int32(0)), fx.Int32(D))
                        mw = q - base_w
                        hit_w = (mw >= 0) & (mw < D - jw)
                        jj = jw + mw
                        w_w[0] = hit_w.select(jj + b * D, w_w[0])
                        w_w[1] = hit_w.select(
                            fx.Int32(rid * ring + fx.Int64(_srem(pl + jj, ring))),
                            w_w[1],
                        )
                        base_w = base_w + (D - jw)
                    for e in range_constexpr(4):
                        _st32(A, W(kc) + q * 4 + e, c_w[e])
                    for e in range_constexpr(2):
                        _st32(A, W(kw) + q * 2 + e, w_w[e])
                    return c_w

                if g == 1:
                    if tid < N:
                        c_w = plan(4, p.ring_c4, "plan_c4_c", "plan_c4_w")
                        # prepare_fp4_k_write_metadata on this c4 plan entry
                        t = tid
                        seq_l = fx.Int64(c_w[0])
                        kp = seq_l - 4
                        valid = (kp >= 0) & (kp < p.max_kv_len)
                        kw_pos = valid.select(kp, fx.Int64(0))
                        valid = valid & (_fmod(seq_l, 4) == 0)
                        rag = c_w[1] & 0xFFFF
                        valid = valid & (rag < N)
                        rr = fx.min(rag, fx.Int32(N - 1))
                        crr = pick(cas, rr)
                        lr = _ld32(rs_loc, rr)
                        c4r_o = (_srem(crr, 4) == 0).select(
                            fx.Int64(_tdiv(lr, 4)), fx.Int64(0)
                        )
                        _st64(Q8, Q("kw_positions") + t, kw_pos)
                        _st64(Q8, Q("kw_slots") + t, valid.select(c4r_o, fx.Int64(-1)))
                if g == 2:
                    if tid < N:
                        plan(128, p.ring_c128, "plan_c128_c", "plan_c128_w")
                if g == 3:
                    # ---- fp4 prefill schedule. Wave 0, lane t < N: row t's chunk count; the split factor, the CTA
                    # prefix sums and the totals by wave reductions; then every thread writes cta_info slots, a binary
                    # search over the prefix sums in LDS each
                    lane = tid % 64
                    wave = tid // 64
                    bt = lane // D
                    Lt = Ls[0]
                    for u in range_constexpr(1, B):
                        Lt = (bt == u).select(Ls[u], Lt)
                    c4t = _tdiv(fx.Int32(Lt + 1) + (lane - bt * D), 4)
                    live = lane < N
                    ch = live.select(
                        (fx.max(c4t, fx.Int32(0)) + 255) // 256, fx.Int32(0)
                    )
                    if wave == 0:
                        sum_c = wave_sum(ch)
                        any_fits = (
                            wave_sum(_udiv(ch + (S_MAX - 1), fx.Int32(S_MAX))) <= P
                        )
                        # the smallest fitting split factor: SGLang binary-searches [1, S_MAX] (a monotone predicate);
                        # nothing below ceil(sum / P) fits, and a few steps up from there one does
                        sfit = fx.max(_udiv(sum_c + (P - 1), fx.Int32(P)), fx.Int32(1))
                        while (sfit < S_MAX) & (
                            wave_sum(_udiv(ch + (sfit - 1), sfit)) > P
                        ):
                            sfit = sfit + 1
                        safe = any_fits.select(sfit, fx.max(wave_max(ch), fx.Int32(1)))
                        ctas = _udiv(ch + (safe - 1), safe)
                        incl = wave_incl_scan(ctas, lane)
                        total = wave_max(incl)
                        if live:
                            _st32(A, W("sched") + lane, ch)
                            _st32(A, W("sched") + N + lane, incl)
                            _st32(A, W("sched") + 2 * N + lane, incl - ctas)
                            _st32(A, W("sched") + 3 * N + lane, lane)
                            _st32(A, W("sched") + 4 * N + lane, fx.Int32(0))
                            fx.ptr_store(incl, lds.incl.ptr + lane)
                            fx.ptr_store(incl - ctas, lds.excl.ptr + lane)
                            fx.ptr_store(ch, lds.ch.ptr + lane)
                            fx.ptr_store(c4t, lds.le.ptr + lane)
                        if lane == 0:
                            _st32(A, W("sched") + 5 * N, safe)
                            _st32(A, W("sched") + 5 * N + 1, total)
                            fx.ptr_store(safe, lds.sc.ptr)
                            fx.ptr_store(total, lds.sc.ptr + 1)
                    gpu.barrier()
                    safe = fx.Int32(fx.ptr_load(lds.sc.ptr))
                    total = fx.Int32(fx.ptr_load(lds.sc.ptr + 1))
                    for r in range_constexpr(-(-P // THREADS)):
                        s = r * THREADS + tid
                        if s < P:
                            # searchsorted(incl, s, right=True), as aiter's _prefill_cta_info_kernel
                            lo = fx.Int32(0)
                            hi = fx.Int32(N)
                            for _ in range_constexpr(N.bit_length()):
                                searching = lo < hi
                                mid = (lo + hi) >> 1
                                le_s = (
                                    fx.Int32(
                                        fx.ptr_load(
                                            lds.incl.ptr + fx.min(mid, fx.Int32(N - 1))
                                        )
                                    )
                                    <= s
                                )
                                lo = (searching & le_s).select(mid + 1, lo)
                                hi = (searching & (~le_s)).select(mid, hi)
                            row = fx.min(lo, fx.Int32(N - 1))
                            exr = fx.Int32(fx.ptr_load(lds.excl.ptr + row))
                            chr_ = fx.Int32(fx.ptr_load(lds.ch.ptr + row))
                            ler = fx.Int32(fx.ptr_load(lds.le.ptr + row))
                            valid = s < total
                            vi = valid.select(fx.Int32(1), fx.Int32(0))
                            start = (s - exr) * safe
                            count = fx.max(fx.min(safe, chr_ - start), fx.Int32(0))
                            base = W("cta_info") + s * p.cta_w
                            _st32(A, base + 0, row * vi)
                            _st32(A, base + 1, row * vi)
                            _st32(A, base + 2, start * vi)
                            _st32(A, base + 3, valid.select(count, fx.Int32(1)))
                            _st32(A, base + 4, fx.Int32(0))
                            _st32(A, base + 5, ler * vi)

    @flyc.jit
    def launch(
        seq: Int64,
        req: Int64,
        loc: Int64,
        fbloc: Int64,
        r2t: Int64,
        mp: Int64,
        a32: Int64,
        a64: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k(seq, req, loc, fbloc, r2t, mp, a32, a64).launch(
            grid=(ROWWG + GWG,), block=(THREADS,), stream=stream
        )

    return launch
