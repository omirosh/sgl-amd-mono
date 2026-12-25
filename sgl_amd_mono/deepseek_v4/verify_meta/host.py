# SPDX-License-Identifier: Apache-2.0
"""Host side of the fused DSpark verify / draft metadata build (one FlyDSL launch, kernel.py).

``why_not(be, fb, raw)``: None when the fused build covers this backend and step, else the reason (the caller then
keeps SGLang's build); ``build(be, fb, raw)``: allocates the outputs (two arenas, no launch), launches the kernel and
returns SGLang's metadata tree around them (layout.tree); ``in_graph(be, fb)``: the replacement of
``init_forward_metadata_in_graph`` on raw verify metadata.
"""

import sys

import torch

from sgl_amd_mono.deepseek_v4 import compiled

from . import kernel as mdk
from . import layout as mdtree

HIP = mdtree.HIP

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "DSV4RawVerifyMetadata",
        "_grouped_asm_enabled",
        "get_parallel",
        "SWA_WINDOW",
        "PAGE_INDEX_ALIGNED_SIZE",
        "is_draft_worker",
        "is_dspark_draft",
        "_uses_dspark_draft_window",
        "need_compress",
        "has_c4",
        "has_c128",
        "low_ratios",
        "encoder_replay",
        "encoder_row_floor",
        "enable_deepseek_v4_fp4_indexer",
        "speculative_num_steps",
        "is_dspark",
        "topk",
        "page_size",
        "target_verify_num_draft_tokens",
        "req_to_token",
        "max_kv_len",
        "index_topk",
        "_fp4_c4_rowgroup_columns",
        "_fp8_decode_num_heads",
        "_fp8_verify_epi",
        "forward_metadata",
        "low_ratio_extend_k_slots",
    ),
    "srt/layers/attention/dsv4/unified_kv_gate.py": (
        "is_unified_kv_fp8",
        "is_unified_kv_triton",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "DeepSeekV4TokenToKVPool",
        "translate_loc_from_full_to_swa",
        "request_window",
        "swa_valid_from",
        "_unified_kv",
        "unified_swa_window",
        "full_to_swa_index_mapping",
        "get_index_k_page_size",
        "get_ring_size",
        "swa_page_size",
    ),
    "srt/model_executor/forward_mode.py": ("ForwardMode", "TARGET_VERIFY"),
    "kernels/ops/attention/dsv4/fp4_indexer_hip.py": ("C4_ROWGROUP_MIN_VERIFY_ROWS",),
    "kernels/ops/attention/dsv4/fp4_indexer_schedule_hip.py": ("MAX_FUSED_ROWS",),
    "kernels/ops/attention/dsv4/unified_kv_kernels/runtime.py": (
        "flydsl_grouped_verify_pays",
    ),
    "srt/layers/attention/dsv4/indexer.py": ("dsa_topk_backend",),
}
_KERNELS = {}


def why_not(be, fb, raw):
    """None when the fused build applies to this in-graph call, else the reason."""
    hip = sys.modules[HIP]
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_fp8,
        is_unified_kv_triton,
    )
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.model_executor.forward_mode import ForwardMode

    pool = be.token_to_kv_pool
    if type(raw) is not hip.DSV4RawVerifyMetadata:
        return "not raw verify metadata"
    if raw.extend_seq_lens is not None:
        return "raw metadata carries extend lengths"
    draft = bool(getattr(be, "is_draft_worker", False))
    if be.low_ratios:
        return "low-ratio (V4.1) backend"
    if draft:
        # the DSpark draft's build: SWA only (need_compress off), unified-KV decode streams with empty tails
        if (
            be.need_compress
            or be.has_c4
            or be.has_c128
            or not be.is_dspark_draft
            or be._uses_dspark_draft_window()
        ):
            return "draft backend layout"
    elif not be.need_compress or not (be.has_c4 and be.has_c128) or be.is_dspark_draft:
        return "not the target's c4 / c128 backend"
    if not is_unified_kv_triton() or not is_unified_kv_fp8():
        return "not the unified fp8 KV"
    if pool.request_window is not None or pool.swa_valid_from is not None:
        return "pool layout"
    if not draft and not getattr(pool, "_unified_kv", False):
        return "pool layout (not unified)"
    if (
        type(pool).translate_loc_from_full_to_swa
        is not DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa
    ):
        return "pool translates differently"
    if hip._grouped_asm_enabled():
        return "grouped asm decode"
    if be.encoder_replay or getattr(be, "encoder_row_floor", None) is not None:
        return "encoder replay"
    if not be.is_dspark or be.topk not in (0, 1):
        return "speculative setup"
    if not draft and (
        not be.enable_deepseek_v4_fp4_indexer or be.speculative_num_steps != 0
    ):
        return "indexer setup"
    try:
        if hip.get_parallel().attn_cp_size != 1:
            return "attention context parallel"
    except Exception as e:  # noqa: BLE001
        return f"parallel context: {e!r}"
    if (
        be.page_size != 256
        or hip.SWA_WINDOW != 128
        or hip.PAGE_INDEX_ALIGNED_SIZE != 64
    ):
        return "page / window constants"
    if pool.unified_swa_window != hip.SWA_WINDOW:
        return "unified window differs from SWA_WINDOW"
    if (
        fb.forward_mode != ForwardMode.TARGET_VERIFY
        or getattr(fb, "tbo_children", None)
        or getattr(fb, "tbo_parent_token_range", None) is not None
    ):
        return "forward mode"
    if (
        fb.out_cache_loc is None
        or fb.out_cache_loc.dtype != torch.int64
        or not fb.out_cache_loc.is_contiguous()
    ):
        return "forward batch out_cache_loc"
    D = be.target_verify_num_draft_tokens
    B = raw.seq_lens.shape[0]
    N = B * D
    if not (1 <= B and N <= 64 and 2 <= D <= 32):
        return f"batch {B} x {D}"
    if fb.out_cache_loc.shape[0] != N:
        return "out_cache_loc rows"
    if fb.batch_size != B:
        return "batch size"
    for name, t, dt, n in (
        ("seq_lens", raw.seq_lens, torch.int64, B),
        ("req_pool_indices", raw.req_pool_indices, torch.int64, B),
        ("out_cache_loc", raw.out_cache_loc, torch.int32, N),
    ):
        if (
            t.dtype != dt
            or t.dim() != 1
            or t.shape[0] != n
            or not t.is_contiguous()
            or not t.is_cuda
        ):
            return f"raw {name} {t.dtype}{tuple(t.shape)}"
    r2t = be.req_to_token
    if (
        r2t.dtype != torch.int32
        or r2t.dim() != 2
        or r2t.stride(1) != 1
        or be.max_kv_len != r2t.shape[1]
    ):
        return "req_to_token"
    m = pool.full_to_swa_index_mapping
    if (
        m is None
        or m.dtype != torch.int64
        or m.dim() != 1
        or not m.is_contiguous()
        or m.shape[0] >= (1 << 28)
    ):
        return "full_to_swa_index_mapping"
    if r2t.numel() >= (1 << 29):
        return "req_to_token too large for 32-bit offsets"
    if not draft:
        if be.index_topk not in (512, 1024) or pool.get_index_k_page_size(4) <= 0:
            return "index top-k"
        r4, r128, sps = (
            pool.get_ring_size(4),
            pool.get_ring_size(128),
            pool.swa_page_size,
        )
        if r4 % 4 or r128 % 128 or sps % r4 or sps % r128 or r4 <= 0 or r128 <= 0:
            return "compress state rings"
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            C4_ROWGROUP_MIN_VERIFY_ROWS,
        )
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_schedule_hip import (
            MAX_FUSED_ROWS,
        )

        if be._fp4_c4_rowgroup_columns is not None and N >= C4_ROWGROUP_MIN_VERIFY_ROWS:
            return "row-group indexer rows"
        if N > MAX_FUSED_ROWS:
            return "fp4 schedule rows"
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.runtime import (
        flydsl_grouped_verify_pays,
    )

    for r in (128, 0):
        if flydsl_grouped_verify_pays(
            be._fp8_decode_num_heads, D, B, r, epi=be._fp8_verify_epi
        ):
            return "grouped verify streams"
    return None


def kernel_for(p, offs):
    """The launch of a layout, compiled once (every step calls it: ``compiled.Launch``)."""
    key = (p, tuple(sorted((k, v[0], v[1]) for k, v in offs.items())))
    f = _KERNELS.get(key)
    if f is None:
        f = _KERNELS[key] = compiled.Launch(mdk.build(p, offs))
    return f


def build(be, fb, raw):
    p = mdtree.layout(be, raw)
    offs, _ = mdtree.offsets(p)
    t = mdtree.alloc(p, raw.seq_lens.device)
    a32, a64 = t["__arenas__"]
    f = kernel_for(p, offs)
    f(
        raw.seq_lens.data_ptr(),
        raw.req_pool_indices.data_ptr(),
        raw.out_cache_loc.data_ptr(),
        fb.out_cache_loc.data_ptr(),
        be.req_to_token.data_ptr(),
        be.token_to_kv_pool.full_to_swa_index_mapping.data_ptr(),
        a32.data_ptr(),
        a64.data_ptr(),
        stream=torch.cuda.current_stream(),
    )
    md = mdtree.tree(be, fb, raw, t)
    md.__dict__["_md_arenas"] = (a32, a64)  # keep the arenas alive with the metadata
    return md


def in_graph(be, fb):
    """The fused replacement of init_forward_metadata_in_graph for a raw verify step (assumes why_not() is None)."""
    be.forward_metadata = build(be, fb, be.forward_metadata)
    # the one other state SGLang's in-graph call leaves (its _refresh_fp4_prefill_workspace)
    be.low_ratio_extend_k_slots = {}
