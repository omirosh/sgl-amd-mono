# SPDX-License-Identifier: Apache-2.0
"""The DSpark verify / draft steps' in-graph attention metadata of DeepSeek-V4-Pro on HIP, as named tensors.

``layout(be, raw)`` gives the static shape plan of one step (every output tensor's dtype and shape);
``alloc(plan, device)`` allocates them as views of two arenas (one int32 / uint8, one int64);
``tree(be, fb, raw, t)`` assembles SGLang's metadata objects around those tensors -- the same object tree
``DeepseekV4HipRadixBackend.init_forward_metadata_in_graph`` leaves in ``backend.forward_metadata``;
"""

import dataclasses
import math
import sys

import torch

HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "SWA_WINDOW",
        "PAGE_INDEX_ALIGNED_SIZE",
        "DSV4AttnMetadata",
        "UnifiedKvMetadata",
        "DSV4Metadata",
        "_create_flashmla_metadata",
        "token_to_kv_pool",
        "req_to_token",
        "target_verify_num_draft_tokens",
        "page_size",
        "max_kv_len",
        "index_topk",
        "need_compress",
        "low_ratios",
        "cuda_int32_kwargs",
    ),
    "srt/layers/attention/dsv4/indexer.py": ("dsa_topk_backend",),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "unified_swa_window",
        "unified_swa_ring_size",
        "unified_swa_pages",
        "get_ring_size",
        "full_to_swa_index_mapping",
        "get_index_k_page_size",
    ),
    "kernels/ops/attention/dsv4/fp4_indexer_hip.py": (
        "_guarded_pages",
        "FP4KWriteMetadata",
        "FP4PrefillWorkspace",
    ),
    "kernels/ops/attention/dsv4/fp4_indexer_schedule_hip.py": (
        "PrefillScheduleBuffers",
    ),
    "kernels/ops/attention/dsv4/topk.py": ("_PLAN_METADATA_INTS_PER_BATCH",),
    "kernels/ops/attention/dsv4/compress.py": ("CompressorPrefillPlan",),
    "srt/layers/attention/dsv4/metadata.py": ("PagedIndexerMetadata",),
    "srt/layers/attention/dsa/dsa_topk_backend.py": ("should_use_topk_v2",),
}

# (name, dtype, shape-key) of every tensor the build writes; shapes resolved in layout()
_I32_NAMES = (
    "seq_lens_casual",
    "positions_casual",
    "swa_topk_lengths",
    "swa_out_cache_loc",
    "c4_topk_lengths_raw",
    "c4_topk_lengths_clamp1",
    "c4_sparse_topk_lengths",
    "c4_sparse_topk_lengths_raw",
    "c128_topk_lengths_raw",
    "c128_topk_lengths_clamp1",
    "swa_loc",
)
_I64_NAMES = (
    "c4_out_loc",
    "c128_out_loc",
    "u_c4_out_loc",
    "u_c128_out_loc",
    "req_rep",
    "pf_state_slot",
    "pf_chunk_start",
    "pf_cu_q",
    "pf_final_pos",
    "kw_positions",
    "kw_slots",
    "fp4_q_positions",
)


@dataclasses.dataclass(frozen=True)
class Plan:
    B: int
    D: int
    N: int
    page: int
    num_cols: int
    c128p: int  # page // 128
    w128: int  # c128_page_indices width (padded to 64)
    topk_w: int  # c4_sparse_page_indices width
    swa_w: int  # swa_page_indices width (SWA_WINDOW padded to 64)
    win: int  # pool.unified_swa_window
    ring: int  # pool.unified_swa_ring_size
    swa_pages: int
    pw: int  # guarded pages (padded width of the fp4 schedule page table)
    cta: int  # fp4 prefill schedule CTAs (cta_info rows)
    max_kv_len: int
    index_topk: int
    ring_c4: int
    ring_c128: int
    map_n: int
    r2t_stride: int
    topk_ints: int
    cta_w: int
    draft: bool = (
        False  # the DSpark draft's flavor (need_compress off: no c4 / c128, no indexer)
    )


def layout(be, raw) -> Plan:
    hip = sys.modules[HIP]
    if not be.need_compress:
        pool, r2t = be.token_to_kv_pool, be.req_to_token
        B = raw.seq_lens.shape[0]
        D = be.target_verify_num_draft_tokens
        page, align = be.page_size, hip.PAGE_INDEX_ALIGNED_SIZE
        return Plan(
            B=B,
            D=D,
            N=B * D,
            page=page,
            num_cols=max(0, (min(be.max_kv_len, r2t.shape[1]) + page - 1) // page),
            c128p=0,
            w128=0,
            topk_w=0,
            swa_w=-(-hip.SWA_WINDOW // align) * align,
            win=pool.unified_swa_window,
            ring=pool.unified_swa_ring_size,
            swa_pages=pool.unified_swa_pages,
            pw=0,
            cta=0,
            max_kv_len=be.max_kv_len,
            index_topk=be.index_topk,
            ring_c4=0,
            ring_c128=0,
            map_n=pool.full_to_swa_index_mapping.shape[0],
            r2t_stride=r2t.stride(0),
            topk_ints=0,
            cta_w=0,
            draft=True,
        )
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        CTA_INFO_WIDTH,
    )
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import _guarded_pages
    from sglang.kernels.ops.attention.dsv4.topk import _PLAN_METADATA_INTS_PER_BATCH

    pool, r2t = be.token_to_kv_pool, be.req_to_token
    B = raw.seq_lens.shape[0]
    D = be.target_verify_num_draft_tokens
    N = B * D
    page = be.page_size
    align = hip.PAGE_INDEX_ALIGNED_SIZE
    num_cols = max(0, (min(be.max_kv_len, r2t.shape[1]) + page - 1) // page)
    c128p = page // 128
    w128 = -(-(num_cols * c128p) // align) * align
    topk_w = -(-be.index_topk // align) * align
    return Plan(
        B=B,
        D=D,
        N=N,
        page=page,
        num_cols=num_cols,
        c128p=c128p,
        w128=w128,
        topk_w=topk_w,
        swa_w=-(-hip.SWA_WINDOW // align) * align,
        win=pool.unified_swa_window,
        ring=pool.unified_swa_ring_size,
        swa_pages=pool.unified_swa_pages,
        pw=_guarded_pages(num_cols, 4),
        cta=max(1024, N),
        max_kv_len=be.max_kv_len,
        index_topk=be.index_topk,
        ring_c4=pool.get_ring_size(4),
        ring_c128=pool.get_ring_size(128),
        map_n=pool.full_to_swa_index_mapping.shape[0],
        r2t_stride=r2t.stride(0),
        topk_ints=_PLAN_METADATA_INTS_PER_BATCH,
        cta_w=CTA_INFO_WIDTH,
    )


def shapes(p: Plan):
    """name -> (dtype, shape) of every written tensor, in arena order."""
    N = p.N
    s = {}
    if p.draft:
        for n in (
            "seq_lens_casual",
            "positions_casual",
            "swa_topk_lengths",
            "swa_out_cache_loc",
            "swa_loc",
        ):
            s[n] = (torch.int32, (N,))
        s["page_table"] = (torch.int32, (N, p.num_cols))
        s["swa_page_indices"] = (torch.int32, (N, p.swa_w))
        for n in ("swa", "hca", "csa"):
            s[f"{n}_indptr"] = (torch.int32, (N + 1,))
            s[f"{n}_indices"] = (torch.int32, (N * p.win,))
        for n in (
            "req_rep",
            "pf_state_slot",
            "pf_chunk_start",
            "pf_cu_q",
            "pf_final_pos",
        ):
            s[n] = (torch.int64, (N,))
        return s
    for n in _I32_NAMES:
        s[n] = (torch.int32, (N,))
    s["page_table"] = (torch.int32, (N, p.num_cols))
    s["swa_page_indices"] = (torch.int32, (N, p.swa_w))
    s["c128_page_indices"] = (torch.int32, (N, p.w128))
    s["c4_sparse_page_indices"] = (torch.int32, (N, p.topk_w))
    s["swa_indptr"] = (torch.int32, (N + 1,))
    s["hca_indptr"] = (torch.int32, (N + 1,))
    s["csa_indptr"] = (torch.int32, (N + 1,))
    s["swa_indices"] = (torch.int32, (N * p.win,))
    s["hca_indices"] = (torch.int32, (N * (p.win + p.w128),))
    s["csa_indices"] = (torch.int32, (N * (p.win + p.topk_w),))
    s["topk_metadata"] = (torch.int32, (N + 1, p.topk_ints))
    s["guarded"] = (torch.int32, (N, p.pw + 4))
    s["sched"] = (torch.int32, (5 * N + 2,))
    s["cta_info"] = (torch.int32, (p.cta, p.cta_w))
    s["plan_c4_c"] = (torch.uint8, (N, 16))
    s["plan_c4_w"] = (torch.uint8, (N, 8))
    s["plan_c128_c"] = (torch.uint8, (N, 16))
    s["plan_c128_w"] = (torch.uint8, (N, 8))
    for n in _I64_NAMES:
        s[n] = (torch.int64, (N,))
    return s


ALIGN = 256  # bytes: every tensor starts on its own 256-byte boundary


def offsets(p: Plan):
    """name -> (arena, byte offset, dtype, shape); arena 0 holds 32-bit / byte tensors, arena 1 int64."""
    off = [0, 0]
    out = {}
    for name, (dt, shp) in shapes(p).items():
        a = 1 if dt == torch.int64 else 0
        nbytes = (
            math.prod(shp)
            * (torch.finfo(dt).bits if dt.is_floating_point else torch.iinfo(dt).bits)
            // 8
        )
        out[name] = (a, off[a], dt, shp)
        off[a] += -(-max(nbytes, 1) // ALIGN) * ALIGN
    return out, off


def alloc(p: Plan, device):
    """The written tensors as views of two fresh arenas (no launch)."""
    offs, sizes = offsets(p)
    arenas = [
        torch.empty(sizes[0], dtype=torch.uint8, device=device),
        torch.empty(max(sizes[1], 8), dtype=torch.uint8, device=device),
    ]
    t = {}
    for name, (a, o, dt, shp) in offs.items():
        nb = math.prod(shp) * torch.empty((), dtype=dt).element_size()
        t[name] = arenas[a][o : o + nb].view(dt).view(shp)
    t["__arenas__"] = arenas
    return t


def tree(be, fb, raw, t):
    """SGLang's metadata objects around the tensors ``t`` (what the in-graph build leaves behind)."""
    hip = sys.modules[HIP]
    from sglang.kernels.ops.attention.dsv4.compress import CompressorPrefillPlan
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        FP4KWriteMetadata,
        FP4PrefillWorkspace,
    )
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_schedule_hip import (
        PrefillScheduleBuffers,
    )
    from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata

    p = layout(be, raw)
    N = p.N
    if p.draft:
        return _draft_tree(hip, be, raw, t, p)
    core = hip.DSV4AttnMetadata(
        page_size=p.page,
        raw_out_loc=raw.out_cache_loc,
        seq_lens_casual=t["seq_lens_casual"],
        cuda_int32_kwargs=be.cuda_int32_kwargs,
        positions_casual=t["positions_casual"],
        page_table=t["page_table"],
        swa_page_indices=t["swa_page_indices"],
        swa_topk_lengths=t["swa_topk_lengths"],
        index_topk=p.index_topk,
        low_ratios=be.low_ratios,
        request_window_layout=None,
        swa_out_cache_loc=None,
    )
    core.c4_out_loc = t["c4_out_loc"]
    core.c4_topk_lengths_raw = t["c4_topk_lengths_raw"]
    core.c4_topk_lengths_clamp1 = t["c4_topk_lengths_clamp1"]
    core.c128_out_loc = t["c128_out_loc"]
    core.c128_topk_lengths_raw = t["c128_topk_lengths_raw"]
    core.c128_topk_lengths_clamp1 = t["c128_topk_lengths_clamp1"]
    core.c128_page_indices = t["c128_page_indices"]
    u = hip.UnifiedKvMetadata()
    u.c4_out_loc = t["u_c4_out_loc"]
    u.c128_out_loc = t["u_c128_out_loc"]
    core.unified = u
    core.c4_sparse_topk_lengths = t["c4_sparse_topk_lengths"]
    core.c4_sparse_topk_lengths_raw = t["c4_sparse_topk_lengths_raw"]
    core.c4_sparse_page_indices = t["c4_sparse_page_indices"]
    core.c0_flashmla_metadata = hip._create_flashmla_metadata()
    core.c4_flashmla_metadata = hip._create_flashmla_metadata()
    core.c128_flashmla_metadata = hip._create_flashmla_metadata()
    u.pf_state_slot = t["pf_state_slot"]
    u.pf_chunk_start = t["pf_chunk_start"]
    u.pf_cu_q = t["pf_cu_q"]
    u.pf_final_pos = t["pf_final_pos"]
    u.swa_indices, u.swa_indptr = t["swa_indices"], t["swa_indptr"]
    u.hca_indices, u.hca_indptr = t["hca_indices"], t["hca_indptr"]
    u.csa_indices, u.csa_indptr = t["csa_indices"], t["csa_indptr"]
    u.gasm_indices = u.gasm_kv_indptr = u.gasm_qo_indptr = None
    u.grp_qo_indptr = None
    u.grp_hca_indices = u.grp_hca_indptr = u.grp_hca_bounds = None
    u.grp_swa_indices = u.grp_swa_indptr = u.grp_swa_bounds = None
    u.swa_loc = t["swa_loc"]
    u.verify_store_state_slot = t["req_rep"]
    # PagedIndexerMetadata without its __post_init__ (which only allocates the unwritten top-k plan on HIP)
    im = object.__new__(PagedIndexerMetadata)
    im.page_size = p.page
    im.compressed_page_size = be.token_to_kv_pool.get_index_k_page_size(4)
    im.page_table = t["page_table"]
    im.compressed_seq_lens = t["c4_topk_lengths_raw"]
    im.use_topk_v2 = be.dsa_topk_backend.should_use_topk_v2()
    im.force_deep_gemm_metadata = False
    im.use_prefill_cuda_graph = False
    im.compress_ratio = 4
    im.rows_per_request = 1
    im.deep_gemm_varlen = False
    im.deep_gemm_metadata = None
    im.deep_gemm_indices = None
    im.topk_metadata = t["topk_metadata"] if im.use_topk_v2 else torch.empty((0,))
    im.nonpaged_plan = None
    im.rows_per_chunk = None
    im.mqa_logits_budget_bytes = None
    im.topk_metadata_chunks = None
    pin = torch.empty(0, dtype=torch.uint8)
    c4 = CompressorPrefillPlan(4, t["plan_c4_c"], t["plan_c4_w"], pin)
    c128 = CompressorPrefillPlan(
        128, t["plan_c128_c"], t["plan_c128_w"], torch.empty(0, dtype=torch.uint8)
    )
    md = hip.DSV4Metadata(
        core, im, c4_compress_metadata=c4, c128_compress_metadata=c128
    )
    core._aiter_sparse_masked_indices = None
    core.swa_out_cache_loc = t["swa_out_cache_loc"]
    md.fp4_k_write_metadata = FP4KWriteMetadata(t["kw_positions"], t["kw_slots"])
    md.fp4_q_positions = t["fp4_q_positions"]
    sched = t["sched"]
    buf = object.__new__(PrefillScheduleBuffers)
    buf.fused = True
    buf.storage = sched
    buf.chunks = sched[0:N]
    buf.incl = sched[N : 2 * N]
    buf.excl = sched[2 * N : 3 * N]
    buf.row_to_batch = sched[3 * N : 4 * N]
    buf.local_starts = sched[4 * N : 5 * N]
    buf.safe = sched[5 * N : 5 * N + 1]
    buf.total_splits = sched[5 * N + 1 : 5 * N + 2]
    md.fp4_prefill_workspace = FP4PrefillWorkspace(
        guarded_page_table=t["guarded"],
        row_to_batch=buf.row_to_batch,
        local_starts=buf.local_starts,
        cta_info=t["cta_info"],
        cta_count=p.cta,
        max_seq_len=p.pw * 64,
        schedule_buffers=buf,
    )
    return md


def _draft_tree(hip, be, raw, t, p):
    core = hip.DSV4AttnMetadata(
        page_size=p.page,
        raw_out_loc=raw.out_cache_loc,
        seq_lens_casual=t["seq_lens_casual"],
        cuda_int32_kwargs=be.cuda_int32_kwargs,
        positions_casual=t["positions_casual"],
        page_table=t["page_table"],
        swa_page_indices=t["swa_page_indices"],
        swa_topk_lengths=t["swa_topk_lengths"],
        index_topk=p.index_topk,
        low_ratios=be.low_ratios,
        request_window_layout=None,
        swa_out_cache_loc=None,
    )
    core.c4_sparse_topk_lengths = None
    core.c4_sparse_topk_lengths_raw = None
    core.c4_sparse_page_indices = None
    core.c4_sparse_raw_indices = None
    core.c0_flashmla_metadata = hip._create_flashmla_metadata()
    core.c4_flashmla_metadata = None
    core.c128_flashmla_metadata = None
    u = hip.UnifiedKvMetadata()
    core.unified = u
    u.pf_state_slot = t["pf_state_slot"]
    u.pf_chunk_start = t["pf_chunk_start"]
    u.pf_cu_q = t["pf_cu_q"]
    u.pf_final_pos = t["pf_final_pos"]
    u.swa_indices, u.swa_indptr = t["swa_indices"], t["swa_indptr"]
    u.hca_indices, u.hca_indptr = t["hca_indices"], t["hca_indptr"]
    u.csa_indices, u.csa_indptr = t["csa_indices"], t["csa_indptr"]
    u.gasm_indices = u.gasm_kv_indptr = u.gasm_qo_indptr = None
    u.grp_qo_indptr = None
    u.grp_hca_indices = u.grp_hca_indptr = u.grp_hca_bounds = None
    u.grp_swa_indices = u.grp_swa_indptr = u.grp_swa_bounds = None
    u.swa_loc = t["swa_loc"]
    u.verify_store_state_slot = t["req_rep"]
    md = hip.DSV4Metadata(
        core, None, c4_compress_metadata=None, c128_compress_metadata=None
    )
    core._aiter_sparse_masked_indices = None
    core.swa_out_cache_loc = t["swa_out_cache_loc"]
    return md


def plan_from_cfg(cfg, B, draft=False):
    """A Plan from a harness config (mdlib.DEFAULT_CFG-like dict), without a backend (compile-only tests)."""
    D = cfg["num_draft"] - (1 if draft else 0)
    N = B * D
    page = cfg["page_size"]
    num_cols = (cfg["row_width"] + page - 1) // page
    if draft:
        return Plan(
            B=B,
            D=D,
            N=N,
            page=page,
            num_cols=num_cols,
            c128p=0,
            w128=0,
            topk_w=0,
            swa_w=128,
            win=cfg["win"],
            ring=cfg["ring"],
            swa_pages=cfg["num_slots"] * cfg["ring"],
            pw=0,
            cta=0,
            max_kv_len=cfg["row_width"],
            index_topk=cfg["index_topk"],
            ring_c4=0,
            ring_c128=0,
            map_n=cfg["pool_tokens"],
            r2t_stride=cfg["row_width"],
            topk_ints=0,
            cta_w=0,
            draft=True,
        )
    c128p = page // 128
    pw = max(4, (num_cols + 3) // 4 * 4)
    return Plan(
        B=B,
        D=D,
        N=N,
        page=page,
        num_cols=num_cols,
        c128p=c128p,
        w128=-(-(num_cols * c128p) // 64) * 64,
        topk_w=-(-cfg["index_topk"] // 64) * 64,
        swa_w=128,
        win=cfg["win"],
        ring=cfg["ring"],
        swa_pages=cfg["num_slots"] * cfg["ring"],
        pw=pw,
        cta=max(1024, N),
        max_kv_len=cfg["row_width"],
        index_topk=cfg["index_topk"],
        ring_c4=cfg["ring_c4"],
        ring_c128=cfg["ring_c128"],
        map_n=cfg["pool_tokens"],
        r2t_stride=cfg["row_width"],
        topk_ints=2,
        cta_w=6,
    )
