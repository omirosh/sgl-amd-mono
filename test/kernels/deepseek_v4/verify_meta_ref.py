# SPDX-License-Identifier: Apache-2.0
"""The torch reference of the fused metadata launch (``sgl_amd_mono/deepseek_v4/verify_meta``): every tensor of the
in-graph metadata with plain torch ops, the formulas read off SGLang's source and written independently of its
call chain. ``check_verify_meta.py`` holds the launch and SGLang's build to it."""

import sys

import torch

from sgl_amd_mono.deepseek_v4.verify_meta.layout import HIP, layout


# ---------------------------------------------------------------- the reference (plain torch)
class _Guard(dict):
    """t[name] for a name the flavor does not write: a throwaway sink."""

    def __init__(self, t):
        super().__init__(t)

    def __missing__(self, name):
        return _Sink()


class _Sink:
    def copy_(self, *a, **k):
        return self

    def fill_(self, *a, **k):
        return self

    def zero_(self):
        return self

    def __setitem__(self, k, v):
        pass


def _floor_div(a, b):
    return torch.div(a, b, rounding_mode="floor")


def _trunc_div(a, b):
    return torch.div(a, b, rounding_mode="trunc")


def ref_fill(be, fb, raw, t):
    p = layout(be, raw)
    t = _Guard(t)
    B, D, N = p.B, p.D, p.N
    dev = raw.seq_lens.device
    r2t = be.req_to_token
    mapping = be.token_to_kv_pool.full_to_swa_index_mapping
    req = raw.req_pool_indices.to(torch.int64)
    L = raw.seq_lens.to(torch.int64)
    loc32 = raw.out_cache_loc.to(torch.int32)
    S = L + D
    ext = torch.clamp(torch.minimum(torch.full_like(S, D), S), min=1)
    rows = torch.arange(N, device=dev)
    b_of = rows // D
    j_of = rows % D
    casual = (S[b_of] - (D - 1) + j_of).to(torch.int32)
    pos = casual - 1
    req_rep = req[b_of]
    t["seq_lens_casual"].copy_(casual)
    t["positions_casual"].copy_(pos)
    t["req_rep"].copy_(req_rep)
    # SWA page indices: r2t at pos - k (k < 128); a slot before the request reads -1, i.e. the mapping's last entry
    k = torch.arange(p.swa_w, device=dev, dtype=torch.int32)
    off = pos[:, None] - k[None, :]
    before = off < 0
    rawi = r2t[req_rep[:, None], torch.where(before, torch.zeros_like(off), off)].to(
        torch.int64
    )
    rawi = torch.where(before, torch.full_like(rawi, -1), rawi)
    rawi = torch.where(rawi < 0, rawi + p.map_n, rawi)
    t["swa_page_indices"].copy_(mapping[rawi].to(torch.int32))
    swa_len = torch.clamp(casual, max=sys.modules[HIP].SWA_WINDOW)
    t["swa_topk_lengths"].copy_(swa_len)
    # page table: floor(r2t[req, c * page] / page)
    cols = torch.arange(p.num_cols, device=dev, dtype=torch.int64)
    v = r2t[req_rep[:, None], cols[None, :] * p.page]
    pt = _floor_div(v, p.page).to(torch.int32)
    t["page_table"].copy_(pt)
    # compression metadata (Triton int32 semantics: // and % truncate)
    loc_q4 = _trunc_div(loc32, 4).to(torch.int64)
    loc_q128 = _trunc_div(loc32, 128).to(torch.int64)
    c4_raw = _trunc_div(casual, 4)
    c128_raw = _trunc_div(casual, 128)
    c4_out = torch.where(
        torch.remainder(casual, 4) == 0, loc_q4, torch.zeros_like(loc_q4)
    )
    c128_out = torch.where(
        torch.remainder(casual, 128) == 0, loc_q128, torch.zeros_like(loc_q128)
    )
    t["c4_out_loc"].copy_(c4_out)
    t["c128_out_loc"].copy_(c128_out)
    t["c4_topk_lengths_raw"].copy_(c4_raw)
    t["c4_topk_lengths_clamp1"].copy_(torch.clamp(c4_raw, min=1))
    t["c128_topk_lengths_raw"].copy_(c128_raw)
    t["c128_topk_lengths_clamp1"].copy_(torch.clamp(c128_raw, min=1))
    if p.draft:
        c128_pi = None
    else:
        jj = torch.arange(max(p.w128, 1), device=dev, dtype=torch.int32)
        pg = (
            pt[:, torch.clamp(jj // p.c128p, max=max(p.num_cols - 1, 0))]
            if p.num_cols
            else torch.zeros((N, p.w128), dtype=torch.int32, device=dev)
        )
        c128_pi = torch.where(
            (jj[None, :] < c128_raw[:, None]) & (jj[None, :] < p.num_cols * p.c128p),
            pg * p.c128p + (jj % p.c128p)[None, :],
            torch.full_like(pg, -1),
        )
    t["c128_page_indices"].copy_(c128_pi)
    t["u_c4_out_loc"].copy_(c4_out + p.swa_pages)
    t["u_c128_out_loc"].copy_(c128_out + p.swa_pages)
    t["c4_sparse_topk_lengths"].copy_(
        torch.clamp(torch.clamp(c4_raw, min=1), max=p.index_topk)
    )
    t["c4_sparse_topk_lengths_raw"].copy_(torch.clamp(c4_raw, max=p.index_topk))
    t["c4_sparse_page_indices"].fill_(-1)
    # prefill-style per-token maps
    cu = torch.cumsum(ext, 0) - ext
    t["pf_state_slot"].copy_(req[b_of])
    t["pf_chunk_start"].copy_((S - ext)[b_of])
    t["pf_cu_q"].copy_(cu[b_of])
    t["pf_final_pos"].copy_((S - 1)[b_of])
    # decode streams
    hca_len = c128_raw if not p.draft else torch.zeros_like(c128_raw)
    csa_len = (
        torch.clamp(c4_raw, max=p.index_topk)
        if not p.draft
        else torch.zeros_like(c4_raw)
    )
    zero = torch.zeros(1, dtype=torch.int32, device=dev)
    swa_p = torch.cat([zero, torch.cumsum(swa_len, 0, dtype=torch.int32)])
    hca_p = torch.cat([zero, torch.cumsum(swa_len + hca_len, 0, dtype=torch.int32)])
    csa_p = torch.cat([zero, torch.cumsum(swa_len + csa_len, 0, dtype=torch.int32)])
    t["swa_indptr"].copy_(swa_p)
    t["hca_indptr"].copy_(hca_p)
    t["csa_indptr"].copy_(csa_p)
    slot32 = req_rep.to(torch.int32)
    sw, hc, cs = t["swa_indices"], t["hca_indices"], t["csa_indices"]
    for r in range(N):
        n = int(min(int(pos[r]) + 1, p.win))
        if n <= 0:
            continue
        i = torch.arange(n, device=dev, dtype=torch.int32)
        absp = pos[r] - n + 1 + i
        paged = slot32[r] * p.ring + torch.remainder(absp, p.ring)
        sw[int(swa_p[r]) : int(swa_p[r]) + n] = paged
        cs[int(csa_p[r]) : int(csa_p[r]) + n] = paged
        hc[int(hca_p[r]) : int(hca_p[r]) + n] = paged
        nc = int(hca_len[r])
        if nc > 0 and not p.draft:
            jidx = torch.clamp(torch.arange(nc, device=dev), max=p.w128 - 1)
            pi = c128_pi[r, jidx]
            base = int(hca_p[r]) + int(swa_len[r])
            hc[base : base + nc] = torch.where(
                pi >= 0, pi + p.swa_pages, torch.full_like(pi, -1)
            )
    t["swa_loc"].copy_(
        (req_rep * p.ring + torch.remainder(pos.to(torch.int64), p.ring)).to(
            torch.int32
        )
    )
    t["swa_out_cache_loc"].copy_(
        mapping[fb.out_cache_loc.to(torch.int64)].to(torch.int32)
    )
    if p.draft:
        return
    # compressor plans (c_plan.cuh, the GPU path: kernel 0 in lane order, kernel 1 the ring translation)
    for cr, ring, kc, kw in (
        (4, p.ring_c4, "plan_c4_c", "plan_c4_w"),
        (128, p.ring_c128, "plan_c128_c", "plan_c128_w"),
    ):
        window = cr * (2 if cr == 4 else 1)
        mtp_pad = ring - window + 2 if ring > window else 0
        pc = torch.zeros((N, 4), dtype=torch.int64)
        pw_ = torch.zeros((N, 2), dtype=torch.int64)
        nc_ = nw_ = 0
        Sc, Lc, reqc = S.cpu().tolist(), (S - ext).cpu().tolist(), req.cpu().tolist()
        E = int(ext[0])
        for kk in range(B * E):
            bb, j = kk // E, kk % E
            position = Lc[bb] + j
            sl = Sc[bb]
            if (position + 1) % cr == 0:
                buf_len = window - min(j + 1, window)
                rp0, rp1 = -1, bb
                if buf_len > 0:
                    p1 = position
                    p0 = max(p1 - cr, 0)
                    rid = reqc[bb]
                    rp0 = int((rid * ring + p0 % ring) & 0xFFFFFFFF)
                    rp0 = rp0 - (1 << 32) if rp0 >= 1 << 31 else rp0
                    rp0 = int(rp0 / cr)
                    rp1 = int((rid * ring + p1 % ring) & 0xFFFFFFFF)
                    rp1 = rp1 - (1 << 32) if rp1 >= 1 << 31 else rp1
                    rp1 = int(rp1 / cr)
                pc[nc_] = torch.tensor([position + 1, kk | (buf_len << 16), rp0, rp1])
                nc_ += 1
            last_c = (sl // cr) * cr
            first_w = min(last_c - (cr if cr == 4 else 0), sl - mtp_pad)
            if position >= first_w:
                rid = reqc[bb]
                wl = int((rid * ring + position % ring) & 0xFFFFFFFF)
                wl = wl - (1 << 32) if wl >= 1 << 31 else wl
                pw_[nw_] = torch.tensor([kk, wl])
                nw_ += 1
        for q in range(nc_, N):
            pc[q] = torch.tensor([0xFFFFFFFF, 0, -1, -1])
        for q in range(nw_, N):
            pw_[q] = torch.tensor([0xFFFFFFFF, -1])
        t[kc].copy_(
            torch.from_numpy(
                (pc.numpy() & 0xFFFFFFFF).astype("<u4").view("u1").reshape(N, 16).copy()
            ).to(dev)
        )
        t[kw].copy_(
            torch.from_numpy(
                (pw_.numpy() & 0xFFFFFFFF).astype("<u4").view("u1").reshape(N, 8).copy()
            ).to(dev)
        )
    # fp4 K-write metadata from the c4 plan
    words = t["plan_c4_c"].view(torch.int32)
    seq_l = words[:, 0].to(torch.int64)
    kpos = seq_l - 4
    valid = (kpos >= 0) & (kpos < p.max_kv_len)
    kpos = torch.where(valid, kpos, torch.zeros_like(kpos))
    valid &= torch.remainder(seq_l, 4) == 0
    rag = words[:, 1].bitwise_and(0xFFFF).to(torch.int64)
    valid &= rag < N
    slots = c4_out[torch.clamp(rag, max=N - 1)]
    t["kw_positions"].copy_(kpos)
    t["kw_slots"].copy_(torch.where(valid, slots, torch.full_like(slots, -1)))
    t["fp4_q_positions"].copy_(pos.to(torch.int64))
    t["swa_out_cache_loc"].copy_(
        mapping[fb.out_cache_loc.to(torch.int64)].to(torch.int32)
    )
    # fp4 prefill schedule (fp4_indexer_schedule_hip + aiter's cta_info)
    g = t["guarded"]
    g.zero_()
    g[:, : p.num_cols] = pt
    le = c4_raw.to(torch.int64)
    chunks = (torch.clamp(le, min=0) + 255) // 256
    P = p.cta
    s_max = max(1, (p.pw * 64 + 255) // 256)
    fits_at = lambda s: int(((chunks + (s - 1)) // s).sum()) <= P  # noqa: E731
    any_fits = fits_at(s_max)
    lo, hi = 1, s_max
    for _ in range(32):
        if lo < hi:
            mid = (lo + hi) // 2
            if fits_at(mid):
                hi = mid
            else:
                lo = mid + 1
    safe = lo if any_fits else max(int(chunks.max()), 1)
    ctas = (chunks + (safe - 1)) // safe
    incl = torch.cumsum(ctas, 0)
    excl = incl - ctas
    sch = t["sched"]
    sch[0:N] = chunks.to(torch.int32)
    sch[N : 2 * N] = incl.to(torch.int32)
    sch[2 * N : 3 * N] = excl.to(torch.int32)
    sch[3 * N : 4 * N] = torch.arange(N, device=dev, dtype=torch.int32)
    sch[4 * N : 5 * N] = 0
    total = int(incl.max())
    sch[5 * N] = safe
    sch[5 * N + 1] = total
    slot = torch.arange(P, device=dev)
    row = torch.clamp((incl[None, :] <= slot[:, None]).sum(1), max=N - 1)
    validc = slot < total
    vi = validc.to(torch.int64)
    start = (slot - excl[row]) * safe
    count = torch.clamp(
        torch.minimum(torch.full_like(start, safe), chunks[row] - start), min=0
    )
    ci = torch.stack(
        [
            row * vi,
            row * vi,
            start * vi,
            torch.where(validc, count, torch.ones_like(count)),
            torch.zeros_like(row),
            le[row] * vi,
        ],
        1,
    )
    t["cta_info"].copy_(ci.to(torch.int32))
