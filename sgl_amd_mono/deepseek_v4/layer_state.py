# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's decoder layer as the span launches read it.

``layer_launch.py`` runs each layer of a routed DSpark verify step in two launches.
This module holds what those launches are handed of SGLang's layer, and what of a
layer makes its model another than the one they were built on:

- ``attn_state``, ``moe_state`` and ``layer_state``: every tensor the layer owns, in
  place, by its name in SGLang's module, with the modules' plain facts; a launch's
  ``prepare`` binds what it reads by those names.
- ``sglang_calls``: SGLang's functions and process facts the glue reads, looked up
  once at build (``Calls``).
- ``blockers``, ``moe_blockers`` and ``layout_blockers``: why the launches cannot
  stand in for what SGLang's layer would run, or cannot read its tensors in place.
  The launches were built on one layer: SGLang's, as the recipe of
  ``test/e2e/deepseek_v4_server.py`` loads DeepSeek-V4-Pro on a gfx950 TP8 rank.
  ``TENSORS`` is that layer's layout. A model that differs in any of it is not the
  launches', and the spec builds the one-launch layer for it
  (``layer_launch.serves``).
"""

from __future__ import annotations

import importlib
import logging
from typing import Callable

import msgspec
import torch

from sgl_amd_mono.deepseek_v4.gfx950 import config as C
from sgl_amd_mono.deepseek_v4.gfx950.entry import TOKENS, TP

logger = logging.getLogger(__name__)

RATIOS = (4, 128)  # the compress ratios of the layers: CSA, HCA

# The SGLang names this module reads, by file under the sglang package (``f(p)``:
# a parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/models/deepseek_v4.py": (
        "self_attn",
        "fuse_wqa_wkv",
        "compress_ratio",
        "indexer",
        "compressor",
        "alt_streams",
        "wo_b",
        "attn_tp_size",
        "use_fused_mhc_post_pre",
        "mlp",
        # what selects the code path the launches stand in for
        "q_head_norm",
        "wo_a_fp8_block128",
        "n_local_heads",
        "hc_pre_from_prev_sublayer",
        "_q_lora_quant_e8m0",
        "_q_lora_quant_e8m0(with_indexer)",
        # the tensors a launch reads in place (TENSORS)
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "input_layernorm",
        "post_attention_layernorm",
        "wqkv_a",
        "q_norm",
        "kv_norm",
        "wq_b",
        "wo_a",
        "cos_cache",
        "sin_cache",
        "freqs_cis",
        # a draft stage's (DRAFT_TENSORS, draft_blockers)
        "wq_a",
        "wkv",
        "attn_sink",
        "is_dsv41",
    ),
    # the router a checkpoint may name for the draft's stages alone
    "srt/models/deepseek_v4_dspark.py": (
        '"dspark_n_routed_experts"',
        '"dspark_num_experts_per_tok"',
    ),
    "srt/layers/attention/dsv4/compressor.py": (
        "wkv_gate",
        "ape",
        "norm",
        '"fp4_weight_bf16"',
    ),
    # the module whose function closes a layer's attention half
    "srt/models/deepseek_v4_platform_stage.py": ("_prepare_ffn_input",),
    # wo_b's all-reduce over the attention's TP group
    "srt/layers/linear.py": (
        "reduce_results",
        "use_dp_attention_reduce",
        "use_decode_attn_tp",
        "parallel_group",
        '"attn_tp"',
    ),
    "srt/layers/moe/utils.py": ("should_skip_mlp_all_reduce",),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "get_compress_state_write_pad",
        "get_compress_state_write_pad(compress_ratio)",
        "get_compress_state_write_pad(ring_size)",
        "resolve_compress_state_ring_size",
        "resolve_compress_state_ring_size(compress_ratio)",
    ),
    "srt/runtime_context.py": (
        "get_forward",
        "get_parallel",
        '"sp_active"',
        '"tp_size"',
    ),
    "srt/layers/attention/dsv4/indexer.py": (
        "use_fp4_indexer",
        "wq_b",
        "weights_proj",
    ),
    # whether the unified FP8 decode also quantizes wo_a's input (MQALayer's
    # _wo_a_quant_freqs): aiter's block GEMM and FlyDSL's decode of a rank's heads
    "srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py": (
        "is_wo_a_fp8_mxscale_supported",
    ),
    "kernels/ops/attention/dsv4/unified_kv_kernels/runtime.py": (
        "flydsl_decode_supported",
        "flydsl_decode_supported(num_heads)",
    ),
    "srt/layers/attention/dsv4/unified_kv_gate.py": (
        "is_unified_kv_fp8",
        "is_unified_kv_triton",
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/cp/utils.py": ("is_cp_active",),
    "srt/utils/device.py": ("is_gfx95_supported", "is_hip"),
    # the MoE a launch reads in place
    "srt/models/deepseek_v2.py": (
        "experts",
        "is_nextn",
        "is_hash",
        "num_fused_shared_experts",
        "gate",
        "topk",
        "reduce_results",
        "e_score_correction_bias",
    ),
    "srt/layers/moe/topk.py": ("enable_waterfill",),
    "srt/layers/moe/hash_topk.py": ("enable_waterfill", "tid2eid"),
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "reduce_results",
        "quant_method",
        "moe_runner_config",
    ),
    "srt/layers/quantization/fp8.py": (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
        "weight_scale_inv",
        "is_shuffled",
        "format_ue8m0",
    ),
}

# The tensors of a decoder layer a launch reads in place, by their names in SGLang's
# layer: name -> (shape, dtype, the loader's marks on the parameter), as SGLang loads
# DeepSeek-V4-Pro's FP8 checkpoint on a gfx950 TP8 rank. In a shape, None is a dim no
# launch depends on (a table's rows) and a dict is by compress ratio; a dtype is
# torch's, or the bytes of an element where the packed format has more than one name
# (MXFP4 pairs, e8m0 scales). ``is_shuffled`` marks aiter's preshuffled weight (the
# GEMM's own byte order) and ``format_ue8m0`` an e8m0 block scale: neither shows in a
# shape or a dtype. A launch's ``prepare`` reads these tensors and no other
# (test_deepseek_v4_span_stack.py holds the list to the launches).
_H = C.HIDDEN
_Q = C.V4_PRO_CONFIG["num_attention_heads"] // TP * C.HEAD_DIM  # a rank's 16 heads
_QKV = C.Q_LORA + C.HEAD_DIM  # wq_a and wkv as one projection
_O = C.O_GROUPS * C.O_LORA  # wo_a's rows, wo_b's columns
_B = C.SCALE_BM  # the block of an FP8 block scale
_IQ = C.INDEX_HEADS * C.INDEX_HEAD_DIM  # the indexer's query
_E = C.N_EXPERTS + 1  # the routed experts and the shared one fused in as the last
_F8, _BF16, _F32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
_SHUFFLED, _ROWS = {"is_shuffled": True}, {"is_shuffled": False}
_BLOCK, _E8M0 = {"format_ue8m0": False}, {"format_ue8m0": True}
TENSORS = {
    # the mHC boundaries (pre, post and comb in one fn) and the two norms
    "hc_attn_fn": ((C.HC_MIX, C.HC_MULT * _H), _F32, {}),
    "hc_attn_scale": ((3,), _F32, {}),
    "hc_attn_base": ((C.HC_MIX,), _F32, {}),
    "hc_ffn_fn": ((C.HC_MIX, C.HC_MULT * _H), _F32, {}),
    "hc_ffn_scale": ((3,), _F32, {}),
    "hc_ffn_base": ((C.HC_MIX,), _F32, {}),
    "input_layernorm.weight": ((_H,), _BF16, {}),
    "post_attention_layernorm.weight": ((_H,), _BF16, {}),
    # the attention's FP8 projections, a float32 scale a 128 x 128 block; wo_a's
    # scale is e8m0, a group of rows at a time
    "self_attn.wqkv_a.weight": ((_QKV, _H), _F8, _SHUFFLED),
    "self_attn.wqkv_a.weight_scale_inv": ((_QKV // _B, _H // _B), _F32, _BLOCK),
    "self_attn.q_norm.weight": ((C.Q_LORA,), _BF16, {}),
    "self_attn.kv_norm.weight": ((C.HEAD_DIM,), _BF16, {}),
    "self_attn.wq_b.weight": ((_Q, C.Q_LORA), _F8, _SHUFFLED),
    "self_attn.wq_b.weight_scale_inv": ((_Q // _B, C.Q_LORA // _B), _F32, _BLOCK),
    "self_attn.wo_a.weight": ((_O, _Q // C.O_GROUPS), _F8, _ROWS),
    "self_attn.wo_a.weight_scale_inv": (
        (C.O_GROUPS, C.O_LORA // _B, _Q // C.O_GROUPS // _B),
        1,
        _E8M0,
    ),
    "self_attn.wo_b.weight": ((_H, _O), _F8, _SHUFFLED),
    "self_attn.wo_b.weight_scale_inv": ((_H // _B, _O // _B), _F32, _BLOCK),
    "self_attn.cos_cache": ((None, 1, 1, C.ROPE_DIM // 2), _BF16, {}),
    "self_attn.sin_cache": ((None, 1, 1, C.ROPE_DIM // 2), _BF16, {}),
    "self_attn.freqs_cis": ((None, C.ROPE_DIM // 2), torch.complex64, {}),
    # the compressor: kv and gate of each window a block overlaps (two at ratio 4)
    "self_attn.compressor.wkv_gate.weight": (
        {128: (2 * C.HEAD_DIM, _H), 4: (4 * C.HEAD_DIM, _H)},
        _BF16,
        {},
    ),
    "self_attn.compressor.ape": (
        {128: (128, C.HEAD_DIM), 4: (4, 2 * C.HEAD_DIM)},
        _F32,
        {},
    ),
    "self_attn.compressor.norm.weight": ((C.HEAD_DIM,), _F32, {}),
}
# a CSA layer's indexer, and its compressor's FP4 K
CSA_TENSORS = {
    "self_attn.indexer.wq_b.weight": ((_IQ, C.Q_LORA), _F8, _SHUFFLED),
    "self_attn.indexer.wq_b.weight_scale_inv": (
        (_IQ // _B, C.Q_LORA // _B),
        _F32,
        _BLOCK,
    ),
    "self_attn.indexer.weights_proj.weight": ((C.INDEX_HEADS, _H), _BF16, {}),
    "self_attn.indexer.compressor.wkv_gate.weight": (
        (4 * C.INDEX_HEAD_DIM, _H),
        _BF16,
        {},
    ),
    "self_attn.indexer.compressor.ape": ((4, 2 * C.INDEX_HEAD_DIM), _F32, {}),
    "self_attn.indexer.compressor.norm.fp4_weight_bf16": (
        (C.INDEX_HEAD_DIM,),
        _BF16,
        {},
    ),
}
# the MoE: the gate, and the experts' MXFP4 bank (two values a byte, aiter's
# shuffle) with an e8m0 scale a 32-column block, the columns padded to 8 scales
MOE_TENSORS = {
    "mlp.gate.weight": ((C.N_EXPERTS, _H), _BF16, {}),
    "mlp.experts.w13_weight": ((_E, 2 * C.INTER, _H // 2), 1, _SHUFFLED),
    "mlp.experts.w13_weight_scale_inv": ((_E * 2 * C.INTER, _H // 32), 1, {}),
    "mlp.experts.w2_weight": ((_E, _H, C.INTER // 2), 1, _SHUFFLED),
    "mlp.experts.w2_weight_scale_inv": (
        (_E * _H, -(-(C.INTER // 32) // 8) * 8),
        1,
        {},
    ),
}
# a layer routed by its gate adds a bias to the scores; one routed by the token id
# looks its picks up
GATE_ROUTED = {"mlp.gate.e_score_correction_bias": ((C.N_EXPERTS,), _BF16, {})}
HASH_ROUTED = {"mlp.topk.tid2eid": ((None, C.TOP_K), torch.int32, {})}
LAYOUT_SAID = 3  # the tensors ``layout_blockers`` names of a layer that differs
# A DSpark draft stage as the draft's launches read it (``gfx950/t1/draft_stage.py``):
# SGLang's platform layer with a ``DSparkAttention`` -- the rows' sliding window alone
# (no compressor, no indexer), wq_a and wkv apart, a bf16 wo_a, the heads' sinks --
# and the MoE of a layer routed by its gate. As a layer's where both have the tensor.
# A dtype of None is any: the launch's prepare converts the tensor (the mHC scales
# and bases, the two norms' weights). A tuple of dtypes is either: the router launch
# is built for the gate's bias in bf16 and in float32.
_HEADS = C.V4_PRO_CONFIG["num_attention_heads"]
DRAFT_TENSORS = {
    "hc_attn_fn": TENSORS["hc_attn_fn"],
    "hc_attn_scale": ((3,), None, {}),
    "hc_attn_base": ((C.HC_MIX,), None, {}),
    "hc_ffn_fn": TENSORS["hc_ffn_fn"],
    "hc_ffn_scale": ((3,), None, {}),
    "hc_ffn_base": ((C.HC_MIX,), None, {}),
    "input_layernorm.weight": ((_H,), None, {}),
    "post_attention_layernorm.weight": ((_H,), None, {}),
    "self_attn.wq_a.weight": ((C.Q_LORA, _H), _F8, _SHUFFLED),
    "self_attn.wq_a.weight_scale_inv": ((C.Q_LORA // _B, _H // _B), _F32, _BLOCK),
    "self_attn.wkv.weight": ((C.HEAD_DIM, _H), _F8, _SHUFFLED),
    "self_attn.wkv.weight_scale_inv": ((C.HEAD_DIM // _B, _H // _B), _F32, _BLOCK),
    "self_attn.q_norm.weight": TENSORS["self_attn.q_norm.weight"],
    "self_attn.kv_norm.weight": TENSORS["self_attn.kv_norm.weight"],
    "self_attn.wq_b.weight": TENSORS["self_attn.wq_b.weight"],
    "self_attn.wq_b.weight_scale_inv": TENSORS["self_attn.wq_b.weight_scale_inv"],
    "self_attn.wo_a.weight": ((_O, _Q // C.O_GROUPS), _BF16, {}),
    "self_attn.wo_b.weight": TENSORS["self_attn.wo_b.weight"],
    "self_attn.wo_b.weight_scale_inv": TENSORS["self_attn.wo_b.weight_scale_inv"],
    "self_attn.attn_sink": ((_HEADS,), _F32, {}),
    "self_attn.freqs_cis": TENSORS["self_attn.freqs_cis"],
    **MOE_TENSORS,
    "mlp.gate.e_score_correction_bias": ((C.N_EXPERTS,), (_BF16, _F32), {}),
}


class Calls(msgspec.Struct):
    """SGLang's functions and process facts the glue reads, looked up once at build."""

    attn_backend: Callable  # get_attn_backend
    is_cp_active: Callable
    # the verify step's stores: the fused Q / K store into the unified FP8 pools
    unified_fp8: bool
    gfx95: bool
    # what turns the all-reduce of a layer's sums off for a step
    skips_reduce: Callable | None = None  # should_skip_mlp_all_reduce
    sp_active: Callable | None = None
    tp_size: int = 0
    # the module whose ``_prepare_ffn_input`` closes a layer's attention half, and
    # that function
    platform: object | None = None
    prepare_ffn: Callable | None = None
    # ratio -> how many tokens a request a step may write into the compress state
    # ring ahead of SGLang's compress (get_compress_state_write_pad of the ring)
    state_pad: Callable | None = None
    # a rank's heads -> whether the unified FP8 decode can also run the inverse RoPE
    # and the MXFP8 quant of wo_a's input (it then hands wo_a codes and scales)
    decode_quants: Callable | None = None


def sglang_calls() -> Calls:
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_fp8,
        is_unified_kv_triton,
    )
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        get_compress_state_write_pad,
        resolve_compress_state_ring_size,
    )
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_forward, get_parallel
    from sglang.srt.utils.device import is_gfx95_supported, is_hip

    # an SGLang without the module has no closing boundary to stand in for
    # (blockers says so)
    try:
        platform = importlib.import_module(
            "sglang.srt.models.deepseek_v4_platform_stage"
        )
    except ImportError:
        platform = None

    def decode_quants(heads: int) -> bool:
        # MQALayer._wo_a_quant_freqs: aiter's e8m0 block GEMM for wo_a, and FlyDSL's
        # unified decode of that many heads
        try:
            from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.runtime import (
                flydsl_decode_supported,
            )
            from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
                is_wo_a_fp8_mxscale_supported,
            )
        except ImportError:
            return False
        return bool(is_wo_a_fp8_mxscale_supported() and flydsl_decode_supported(heads))

    return Calls(
        attn_backend=get_attn_backend,
        is_cp_active=is_cp_active,
        unified_fp8=bool(is_unified_kv_triton() and is_unified_kv_fp8()),
        gfx95=bool(is_hip() and is_gfx95_supported()),
        skips_reduce=should_skip_mlp_all_reduce,
        sp_active=lambda: get_forward().sp_active,
        tp_size=get_parallel().tp_size,
        platform=platform,
        prepare_ffn=getattr(platform, "_prepare_ffn_input", None),
        state_pad=lambda ratio: get_compress_state_write_pad(
            ratio, resolve_compress_state_ring_size(ratio)
        ),
        decode_quants=decode_quants,
    )


def _state_pad(calls: Calls, ratio) -> int | None:
    """The write pad of the ratio's compress state ring; None where SGLang does not
    say (``blockers`` then keeps the layer on its own forward: a guard that cannot
    be read does not pass)."""
    if calls.state_pad is None:
        return None
    try:
        return int(calls.state_pad(ratio))
    except Exception as e:  # noqa: BLE001 (said in the log; the layer is not served)
        logger.warning("the compress state ring of ratio %s: %r", ratio, e)
        return None


def blockers(layer, calls: Calls, tokens: int = TOKENS) -> list[str]:
    """Why the launches cannot stand in for ``layer``'s attention half: what SGLang's
    attention would run there is not the call sites they replace. [] where they can.
    ``tokens``: a step's rows a request."""
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return ["no self_attn"]
    indexer = getattr(attn, "indexer", None)
    ratio = getattr(attn, "compress_ratio", None)
    wo_b = getattr(attn, "wo_b", None)
    checks = [
        (calls.gfx95, "not a gfx95 device"),
        (ratio in RATIOS, "an unknown compress ratio"),
        (getattr(attn, "compressor", None) is not None, "no compressor"),
        (
            (indexer is not None) == (ratio == 4),
            "the indexer does not go with the compress ratio",
        ),
        # with alternate streams SGLang's forward takes a multi-stream prepare, not
        # the call sites the pre launch replaces (DeepSeek-V4 on ROCm keeps one stream)
        (getattr(attn, "alt_streams", None) is None, "the layer overlaps streams"),
        (calls.unified_fp8, "not the unified FP8 KV cache with the fused store"),
        (getattr(attn, "fuse_wqa_wkv", False), "wq_a and wkv not fused"),
        (
            getattr(attn, "attn_tp_size", None) == calls.tp_size,
            "the attention's TP is not the model's",
        ),
        (
            wo_b is not None
            and getattr(wo_b, "reduce_results", False)
            and not getattr(wo_b, "use_dp_attention_reduce", False)
            and not getattr(wo_b, "use_decode_attn_tp", False)
            and getattr(wo_b, "parallel_group", None) == "attn_tp",
            "wo_b does not all-reduce over the attention's TP group",
        ),
        (
            getattr(layer, "use_fused_mhc_post_pre", False),
            "the layer does not fuse the mHC post and pre",
        ),
        (
            not getattr(layer, "hc_pre_from_prev_sublayer", False),
            "the layer's mHC hands its pre on (V4.1's scheme)",
        ),
        (calls.prepare_ffn is not None, "no boundary function to stand in for"),
        # the front norms each head of the query before RoPE, as V4 does
        (getattr(attn, "q_head_norm", False), "the query's heads are not normed"),
        # the post launch starts at wo_a on the decode's MXFP8 codes and scales: the
        # unified FP8 decode makes them for a wo_a scaled a 128-column block, where
        # aiter has the block GEMM and FlyDSL the decode of a rank's heads
        (
            getattr(attn, "wo_a_fp8_block128", False)
            and (
                calls.decode_quants is None
                or calls.decode_quants(getattr(attn, "n_local_heads", 0))
            ),
            "the sparse attention does not hand wo_a its MXFP8 output",
        ),
    ]
    # the front hands wq_b (and the indexer's) q LoRA with float32 scales a block
    e8m0 = getattr(attn, "_q_lora_quant_e8m0", None)
    checks.append(
        (
            not (callable(e8m0) and e8m0(with_indexer=True)),
            "the q LoRA quant is e8m0",
        )
    )
    if ratio in RATIOS:
        # The pre launch writes the step's state rows ahead of SGLang's compress,
        # which SGLang itself runs before its write: its compress reads the ring for
        # the window's rows before the step. A step's write at position w lands on
        # the slot of w - ring; with fewer tokens a request than the ring's write pad
        # (ring - window + 2: 10 of 16 rows at ratio 4, 130 of 256 at 128, under
        # speculative decoding) that slot is older than any row those windows read.
        pad = _state_pad(calls, ratio)
        checks.append(
            (
                pad is not None and tokens < pad,
                "the compress state ring is too narrow to write a step's rows "
                "ahead of its compress"
                if pad is not None
                else "the compress state ring's write pad cannot be read",
            )
        )
    if indexer is not None:
        checks += [
            (getattr(indexer, "use_fp4_indexer", False), "the indexer is not FP4"),
            (
                getattr(indexer, "compressor", None) is not None,
                "the indexer has no compressor",
            ),
        ]
    return [why for ok, why in checks if not ok]


def moe_blockers(moe, hf_config) -> list[str]:
    """Why a launch cannot stand in for ``moe`` (a layer's ``mlp``): [] where it is
    SGLang's routed MoE with the shared expert fused into the experts (a launch
    computes it as their last expert), the ranks' sum its own and the router's picks
    the gate's or the token id's (``layout_blockers`` holds its tensors)."""
    experts = getattr(moe, "experts", None)
    if experts is None or getattr(moe, "is_nextn", False):
        return ["not a routed MoE"]
    reasons = []
    if getattr(moe, "num_fused_shared_experts", 0) != hf_config.n_shared_experts:
        reasons.append(
            "the shared expert is not fused into the experts "
            "(--enforce-shared-experts-fusion)"
        )
    if getattr(experts, "reduce_results", False) or not getattr(
        moe, "reduce_results", False
    ):
        reasons.append("the MoE's sum over the ranks is not the layer's own")
    if getattr(getattr(moe, "topk", None), "enable_waterfill", False):
        reasons.append("the router waterfills its picks")
    return reasons


def _said(shape, dtype, marks: dict) -> str:
    """A layout in words: ``float8_e4m3fn (2048, 7168), is_shuffled``."""
    if isinstance(dtype, int):
        kind = f"{dtype} B"
    elif dtype is None:
        kind = "any dtype"
    else:
        kinds = dtype if isinstance(dtype, tuple) else (dtype,)
        kind = " or ".join(str(k).replace("torch.", "") for k in kinds)
    dims = ", ".join("any" if d is None else str(d) for d in shape)
    on = "".join(f", {'' if value else 'not '}{mark}" for mark, value in marks.items())
    return f"{kind} ({dims}){on}"


def _layout_differs(module, want: dict, ratio=None) -> list[str]:
    """The tensors of ``want`` (a table as ``TENSORS``) that ``module`` does not have,
    or has in another layout: what each is and what the launches read, the first
    ``LAYOUT_SAID`` in words."""
    reasons = []
    for name, (shape, dtype, marks) in want.items():
        if isinstance(shape, dict):
            shape = shape.get(ratio)
        if shape is None:  # an unknown compress ratio (``blockers`` says so)
            continue
        tensor = module
        for part in name.split("."):
            tensor = getattr(tensor, part, None)
        if not isinstance(tensor, torch.Tensor):
            reasons.append(f"no {name}")
            continue
        has = {mark: bool(getattr(tensor, mark, False)) for mark in marks}
        if isinstance(dtype, int):
            had, typed = tensor.element_size(), tensor.element_size() == dtype
        else:
            kinds = dtype if isinstance(dtype, tuple) else (dtype,)
            had, typed = tensor.dtype, dtype is None or tensor.dtype in kinds
        same = (
            tensor.dim() == len(shape)
            and all(w is None or w == d for w, d in zip(shape, tensor.shape))
            and typed
            and has == marks
        )
        if not same:
            reasons.append(
                f"{name} is {_said(tuple(tensor.shape), had, has)}; the launches read "
                f"{_said(shape, dtype, marks)}"
            )
    if len(reasons) > LAYOUT_SAID:  # a layer loaded another way differs in many
        more = len(reasons) - LAYOUT_SAID
        reasons = reasons[:LAYOUT_SAID] + [f"{more} more tensors differ"]
    return reasons


def layout_blockers(layer) -> list[str]:
    """Why a launch cannot read ``layer``'s tensors in place: each tensor of
    ``TENSORS`` (a CSA layer's indexer and the MoE's with it) that the layer does not
    have, or has in another layout than the launches were built on. [] where every
    one is as they read it."""
    attn, moe = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
    ratio = getattr(attn, "compress_ratio", None)
    want = dict(TENSORS)
    if ratio == 4:
        want.update(CSA_TENSORS)
    want.update(MOE_TENSORS)
    want.update(HASH_ROUTED if getattr(moe, "is_hash", False) else GATE_ROUTED)
    return _layout_differs(layer, want, ratio)


def draft_blockers(stage, hf_config, tp_size: int) -> list[str]:
    """Why the draft's launches cannot stand in for a DSpark draft ``stage``: what
    SGLang's stage would run there is not what they compute, or a tensor they read is
    not laid out as they read it (``DRAFT_TENSORS``). [] where they can. The stage is
    SGLang's ``NonCudaDSparkMixin.forward`` -- the plain mHC pre, norm, attention and
    post, then the same around the MoE -- on a ``DSparkAttention`` and the MoE of a
    layer routed by its gate, the shared expert fused in; each rank sums wo_b's output
    and the MoE's over the TP group. What the checkpoint's config holds for both
    models (the head norm's and the mHC's constants, the router's rule) the target's
    spec has refused a server for before any build."""
    attn, moe = getattr(stage, "self_attn", None), getattr(stage, "mlp", None)
    if attn is None or moe is None:
        return ["no self_attn or no mlp"]
    wo_b, experts = getattr(attn, "wo_b", None), getattr(moe, "experts", None)

    def overridden(name, target):
        value = getattr(hf_config, name, None) or 0
        return value not in (0, getattr(hf_config, target, None))

    checks = [
        (
            not getattr(stage, "hc_pre_from_prev_sublayer", False),
            "the stage's mHC hands its pre on (V4.1's scheme)",
        ),
        (
            getattr(attn, "compress_ratio", None) == 0,
            "the attention is not the draft's sliding window alone",
        ),
        (not getattr(attn, "is_dsv41", False), "a V4.1 attention"),
        # the launch norms each head of the query before RoPE, as V4 does
        (getattr(attn, "q_head_norm", False), "the query's heads are not normed"),
        (
            getattr(attn, "attn_tp_size", None) == tp_size,
            "the attention's TP is not the model's",
        ),
        (
            wo_b is not None
            and getattr(wo_b, "reduce_results", False)
            and not getattr(wo_b, "use_dp_attention_reduce", False)
            and not getattr(wo_b, "use_decode_attn_tp", False)
            and getattr(wo_b, "parallel_group", None) == "attn_tp",
            "wo_b does not all-reduce over the attention's TP group",
        ),
        (experts is not None, "no experts"),
        (not getattr(moe, "is_hash", False), "the MoE is routed by the token id"),
        (
            getattr(moe, "num_fused_shared_experts", 0) == hf_config.n_shared_experts,
            "the shared expert is not fused into the experts "
            "(--enforce-shared-experts-fusion)",
        ),
        (
            not getattr(experts, "reduce_results", False)
            and getattr(moe, "reduce_results", False),
            "the MoE's sum over the ranks is not the stage's own",
        ),
        (
            not getattr(getattr(moe, "topk", None), "enable_waterfill", False),
            "the router waterfills its picks",
        ),
        # SGLang builds a stage's MoE on the target's config unless the checkpoint
        # names another router for the draft
        (
            not overridden("dspark_n_routed_experts", "n_routed_experts")
            and not overridden("dspark_num_experts_per_tok", "num_experts_per_tok"),
            "the draft's router is not the target's (dspark_n_routed_experts / "
            "dspark_num_experts_per_tok)",
        ),
    ]
    # the launch quants wq_b's q LoRA with float32 scales a block
    e8m0 = getattr(attn, "_q_lora_quant_e8m0", None)
    checks.append(
        (
            not (callable(e8m0) and e8m0(with_indexer=False)),
            "the q LoRA quant is e8m0",
        )
    )
    return [why for ok, why in checks if not ok] + _layout_differs(stage, DRAFT_TENSORS)


def _facts(obj) -> dict:
    """An object's plain attributes (scalars, and short lists / dicts of them)."""
    plain = (int, float, bool, str)
    out = {}
    for k, v in vars(obj).items():
        if k.startswith("__"):
            continue
        if isinstance(v, plain) or v is None:
            out[k] = v
        elif isinstance(v, (tuple, list)) and len(v) <= 16:
            if all(isinstance(e, plain) for e in v):
                out[k] = list(v)
        elif isinstance(v, dict) and len(v) <= 16:
            if all(isinstance(e, plain) for e in v.values()):
                out[str(k)] = {str(a): b for a, b in v.items()}
    return out


def _skipped(name: str) -> bool:
    return name.startswith(("mlp", "engram"))


def attn_state(layer, *, layer_id: int, rank: int, copies: dict | None = None) -> tuple:
    """A layer's attention half as a launch's ``prepare`` takes it: ``state``, every
    tensor the layer owns outside its MoE, in place, by its name in SGLang's module
    (``self_attn.wqkv_a.weight``, ``self_attn.cos_cache``, ...); a tensor kept as a
    plain attribute of a module as ``<module path>.@<attribute>``, one hung on a
    parameter as ``<parameter>@<attribute>``; and ``meta``, the modules' plain
    facts. A tensor that is not contiguous is copied (kept in ``copies``)."""
    state = {}
    for name, tensor in list(layer.named_parameters()) + list(layer.named_buffers()):
        if _skipped(name) or tensor.numel() == 0:
            continue
        state[name] = tensor.detach()
    seen = {t.data_ptr() for t in state.values()}

    def add(name, value):
        if isinstance(value, torch.Tensor) and value.numel():
            if value.data_ptr() not in seen:
                seen.add(value.data_ptr())
                state[name] = value.detach()

    modules = [("", layer)] + [
        (name + ".", module)
        for name, module in layer.named_modules()
        if name and not _skipped(name)
    ]
    param_attrs = {}
    for prefix, module in modules:
        for attr, value in list(vars(module).items()):
            if attr not in ("_parameters", "_buffers", "_modules"):
                add(f"{prefix}@{attr}", value)
        for pname, param in list(module._parameters.items()):
            if param is None:
                continue
            hung = getattr(param, "__dict__", {})
            for attr, value in list(hung.items()):
                add(f"{prefix}{pname}@{attr}", value)
            plain = {
                k: v for k, v in hung.items() if isinstance(v, (bool, int, float, str))
            }
            if plain:
                param_attrs[prefix + pname] = plain
    for name, tensor in list(state.items()):
        if not tensor.is_contiguous():
            state[name] = tensor.contiguous()
            if copies is not None:
                copies["contiguous attention tensor", layer_id, name] = state[name]
    attn = layer.self_attn
    meta = {
        "layer": layer_id,
        "rank": rank,
        "shapes": {k: [list(v.shape), str(v.dtype)] for k, v in state.items()},
        "layer_scalars": _facts(layer),
        "attn_scalars": _facts(attn),
        "attn_cls": type(attn).__name__,
        "layer_cls": type(layer).__name__,
        "rope_kwargs": dict(getattr(attn, "rope_kwargs", None) or {}),
        "param_attrs": param_attrs,
        "pools": {},  # the pools exist from the first forward on: ``run`` gets them
    }
    for name in ("compressor", "indexer"):
        module = getattr(attn, name, None)
        if module is not None:
            meta[name + "_scalars"] = _facts(module)
            meta[name + "_cls"] = type(module).__name__
    inner = getattr(getattr(attn, "indexer", None), "compressor", None)
    if inner is not None:
        meta["indexer_compressor_scalars"] = _facts(inner)
    return state, meta


def _scalars(obj) -> dict:
    return {
        k: v
        for k, v in vars(obj).items()
        if not k.startswith("__") and isinstance(v, (int, float, bool, str))
    }


def moe_state(moe, *, layer: int, rank: int, copies: dict | None = None) -> tuple:
    """A layer's MoE as a launch's ``prepare`` takes it: ``state``, every parameter
    and buffer of SGLang's module by its name there (``experts.w13_weight``,
    ``gate.weight``, ...), in place; and ``meta``, the module's plain facts. A
    tensor that is not contiguous is copied (kept in ``copies``)."""
    state = {}
    for name, tensor in list(moe.named_parameters()) + list(moe.named_buffers()):
        t = tensor.detach()
        if not t.is_contiguous():
            t = t.contiguous()
            if copies is not None:
                copies["contiguous moe tensor", layer, name] = t
        state[name] = t
    experts = moe.experts
    meta = {
        "layer": layer,
        "rank": rank,
        "is_hash": bool(getattr(moe, "is_hash", False)),
        "shapes": {k: [list(v.shape), str(v.dtype)] for k, v in state.items()},
        "moe": _scalars(moe),
        "experts": _scalars(experts),
        "topk": _scalars(moe.topk),
        "gate": _scalars(moe.gate),
        "experts_cls": type(experts).__name__,
        "topk_cls": type(moe.topk).__name__,
        "quant_method": type(getattr(experts, "quant_method", None)).__name__,
        "runner_cfg": repr(getattr(experts, "moe_runner_config", None))[:2000],
    }
    return state, meta


def layer_state(layer, *, layer_id: int, rank: int, copies: dict | None = None):
    """A whole layer as a span's ``prepare`` takes it: the attention half's tensors
    (``attn_state``: ``self_attn.*``, the norms, the mHC parameters) and the MoE's
    (``moe_state``, under ``mlp.``), in place, by their names in SGLang's module;
    ``meta``: both halves' facts."""
    state, attn_meta = attn_state(layer, layer_id=layer_id, rank=rank, copies=copies)
    moe, moe_meta = moe_state(layer.mlp, layer=layer_id, rank=rank, copies=copies)
    for name, tensor in moe.items():
        state["mlp." + name] = tensor
    meta = {
        "layer": layer_id,
        "rank": rank,
        "attn": attn_meta,
        "moe": moe_meta,
        "ratio": getattr(layer.self_attn, "compress_ratio", None),
        "hash_route": bool(getattr(layer.mlp, "is_hash", False)),
        "first": layer_id == 0,
    }
    return state, meta
