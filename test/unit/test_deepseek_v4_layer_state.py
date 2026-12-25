"""DeepSeek-V4-Pro's decoder layer as the span launches read it
(``deepseek_v4/layer_state.py``) on CPU: SGLang's tensors in place by their names, and
what of a layer keeps the launches from standing in for it."""

from types import SimpleNamespace as NS

import torch

from sgl_amd_mono.deepseek_v4 import layer_state as ls
from sgl_amd_mono.deepseek_v4.gfx950.config import V4_PRO_CONFIG

TP = 8
PRO = NS(**V4_PRO_CONFIG)


# ---------------------------------------------------------------------------------
# what keeps a layer on SGLang's own forward
# ---------------------------------------------------------------------------------
def _layer(ratio=4):
    """A decoder layer's attention as SGLang builds DeepSeek-V4-Pro's at TP8."""
    wo_b = NS(
        reduce_results=True,
        use_dp_attention_reduce=False,
        use_decode_attn_tp=False,
        parallel_group="attn_tp",
    )
    indexer = NS(use_fp4_indexer=True, compressor=object()) if ratio == 4 else None
    attn = NS(
        compress_ratio=ratio,
        compressor=object(),
        indexer=indexer,
        alt_streams=None,
        fuse_wqa_wkv=True,
        attn_tp_size=TP,
        wo_b=wo_b,
        q_head_norm=True,
        wo_a_fp8_block128=True,
        n_local_heads=PRO.num_attention_heads // TP,
    )
    return NS(self_attn=attn, use_fused_mhc_post_pre=True)


def _calls(**kw):
    said = dict(
        attn_backend=None,
        is_cp_active=None,
        unified_fp8=True,
        gfx95=True,
        tp_size=TP,
        prepare_ffn=lambda *a: None,
        state_pad={4: 10, 128: 130}.get,  # the speculative rings' write pads
    )
    return ls.Calls(**{**said, **kw})


def test_blockers_name_what_the_launches_do_not_stand_in_for():
    calls = _calls()
    assert ls.blockers(_layer(4), calls) == ls.blockers(_layer(128), calls) == []
    assert ls.blockers(NS(), calls) == ["no self_attn"]

    def one(change, calls=calls, ratio=4):
        layer = _layer(ratio)
        change(layer)
        return ls.blockers(layer, calls)

    assert one(lambda L: setattr(L.self_attn, "fuse_wqa_wkv", False)) == [
        "wq_a and wkv not fused"
    ]
    assert one(lambda L: setattr(L.self_attn.indexer, "use_fp4_indexer", False)) == [
        "the indexer is not FP4"
    ]
    assert one(lambda L: setattr(L.self_attn.indexer, "compressor", None)) == [
        "the indexer has no compressor"
    ]
    # a layer that overlaps streams takes SGLang's multi-stream prepare
    assert one(lambda L: setattr(L.self_attn, "alt_streams", [object()])) == [
        "the layer overlaps streams"
    ]
    assert one(lambda L: setattr(L.self_attn, "attn_tp_size", 4)) == [
        "the attention's TP is not the model's"
    ]
    assert one(lambda L: setattr(L.self_attn.wo_b, "use_decode_attn_tp", True)) == [
        "wo_b does not all-reduce over the attention's TP group"
    ]
    assert one(lambda L: setattr(L, "use_fused_mhc_post_pre", False)) == [
        "the layer does not fuse the mHC post and pre"
    ]
    assert one(lambda L: setattr(L.self_attn, "compress_ratio", 16)) == [
        "an unknown compress ratio",
        "the indexer does not go with the compress ratio",
    ]
    assert one(lambda L: None, _calls(unified_fp8=False)) == [
        "not the unified FP8 KV cache with the fused store"
    ]
    assert one(lambda L: None, _calls(gfx95=False)) == ["not a gfx95 device"]
    assert one(lambda L: None, _calls(prepare_ffn=None)) == [
        "no boundary function to stand in for"
    ]
    assert one(lambda L: setattr(L, "hc_pre_from_prev_sublayer", True)) == [
        "the layer's mHC hands its pre on (V4.1's scheme)"
    ]
    assert one(lambda L: setattr(L.self_attn, "q_head_norm", False)) == [
        "the query's heads are not normed"
    ]
    # the post launch starts at wo_a, on the MXFP8 output the decode hands it: a
    # wo_a scaled a 128-column block, on a build whose decode makes that output
    no_output = "the sparse attention does not hand wo_a its MXFP8 output"
    assert one(lambda L: setattr(L.self_attn, "wo_a_fp8_block128", False)) == [
        no_output
    ]
    heads = []
    asked = _calls(decode_quants=lambda n: heads.append(n) or False)
    assert one(lambda L: None, asked) == [no_output] and heads == [16]
    assert one(lambda L: None, _calls(decode_quants=lambda n: True)) == []
    # the front hands wq_b its q LoRA with float32 scales
    assert one(
        lambda L: setattr(L.self_attn, "_q_lora_quant_e8m0", lambda with_indexer: True)
    ) == ["the q LoRA quant is e8m0"]
    assert (
        one(
            lambda L: setattr(
                L.self_attn, "_q_lora_quant_e8m0", lambda with_indexer: False
            )
        )
        == []
    )
    # the pre launch writes the step's state rows ahead of SGLang's compress: only
    # where the ring's write pad leaves that compress the rows it reads
    narrow = (
        "the compress state ring is too narrow to write a step's rows ahead of its "
        "compress"
    )
    rings = _calls(state_pad={4: 10, 128: 130}.get)  # the speculative rings' pads
    assert ls.blockers(_layer(4), rings) == ls.blockers(_layer(128), rings) == []
    assert ls.blockers(_layer(4), rings, tokens=10) == [narrow]
    # no speculation: the ring is one window wide
    assert one(lambda L: None, _calls(state_pad=lambda ratio: 0)) == [narrow]

    def unpublished(ratio):
        raise ValueError("spec not published")

    # SGLang does not say, or the lookup fails: a guard that cannot be read does
    # not pass
    unread = "the compress state ring's write pad cannot be read"
    assert one(lambda L: None, _calls(state_pad=unpublished)) == [unread]
    assert one(lambda L: None, _calls(state_pad=None)) == [unread]


def _moe(**experts):
    """A decoder layer's MoE as SGLang builds DeepSeek-V4-Pro's at TP8."""
    return NS(
        is_nextn=False,
        num_fused_shared_experts=1,
        reduce_results=True,
        experts=NS(**{**dict(reduce_results=False), **experts}),
        topk=NS(enable_waterfill=False),
    )


def test_moe_blockers_name_what_a_launch_does_not_stand_in_for():
    assert ls.moe_blockers(_moe(), PRO) == []
    assert ls.moe_blockers(NS(experts=None), PRO) == ["not a routed MoE"]
    nextn = _moe()
    nextn.is_nextn = True
    assert ls.moe_blockers(nextn, PRO) == ["not a routed MoE"]
    unfused = _moe()
    unfused.num_fused_shared_experts = 0  # no --enforce-shared-experts-fusion
    (why,) = ls.moe_blockers(unfused, PRO)
    assert "--enforce-shared-experts-fusion" in why
    # the ranks' sum is the layer's own: not the experts', not a later boundary's
    late = _moe()
    late.reduce_results = False
    for moe in (_moe(reduce_results=True), late):
        assert ls.moe_blockers(moe, PRO) == [
            "the MoE's sum over the ranks is not the layer's own"
        ]
    balanced = _moe()
    balanced.topk.enable_waterfill = True
    assert ls.moe_blockers(balanced, PRO) == ["the router waterfills its picks"]


# ---------------------------------------------------------------------------------
# the layout of the tensors a launch reads in place
# ---------------------------------------------------------------------------------
F8, BF16, F32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
FP4, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
# A served layer's tensors as recorded on a DeepSeek-V4-Pro server (gfx950, TP8, the
# recipe of test/e2e/deepseek_v4_server.py): name -> (shape, dtype, the loader's
# marks). Layer 2 (CSA, routed by the token id); HCA and GATE: what layers 1 and 31
# (HCA) and 30 (routed by the gate) have instead. The RoPE tables had 1048576 rows.
SERVED = {
    "hc_attn_fn": ((24, 28672), F32, {}),
    "hc_attn_scale": ((3,), F32, {}),
    "hc_attn_base": ((24,), F32, {}),
    "hc_ffn_fn": ((24, 28672), F32, {}),
    "hc_ffn_scale": ((3,), F32, {}),
    "hc_ffn_base": ((24,), F32, {}),
    "input_layernorm.weight": ((7168,), BF16, {}),
    "post_attention_layernorm.weight": ((7168,), BF16, {}),
    "self_attn.wqkv_a.weight": ((2048, 7168), F8, {"is_shuffled": True}),
    "self_attn.wqkv_a.weight_scale_inv": ((16, 56), F32, {"format_ue8m0": False}),
    "self_attn.q_norm.weight": ((1536,), BF16, {}),
    "self_attn.kv_norm.weight": ((512,), BF16, {}),
    "self_attn.wq_b.weight": ((8192, 1536), F8, {"is_shuffled": True}),
    "self_attn.wq_b.weight_scale_inv": ((64, 12), F32, {"format_ue8m0": False}),
    "self_attn.wo_a.weight": ((2048, 4096), F8, {}),
    "self_attn.wo_a.weight_scale_inv": (
        (2, 8, 32),
        torch.uint8,
        {"format_ue8m0": True},
    ),
    "self_attn.wo_b.weight": ((7168, 2048), F8, {"is_shuffled": True}),
    "self_attn.wo_b.weight_scale_inv": ((56, 16), F32, {"format_ue8m0": False}),
    "self_attn.cos_cache": ((4096, 1, 1, 32), BF16, {}),
    "self_attn.sin_cache": ((4096, 1, 1, 32), BF16, {}),
    "self_attn.freqs_cis": ((4096, 32), torch.complex64, {}),
    "self_attn.compressor.wkv_gate.weight": ((2048, 7168), BF16, {}),
    "self_attn.compressor.ape": ((4, 1024), F32, {}),
    "self_attn.compressor.norm.weight": ((512,), F32, {}),
    "self_attn.indexer.wq_b.weight": ((8192, 1536), F8, {"is_shuffled": True}),
    "self_attn.indexer.wq_b.weight_scale_inv": (
        (64, 12),
        F32,
        {"format_ue8m0": False},
    ),
    "self_attn.indexer.weights_proj.weight": ((64, 7168), BF16, {}),
    "self_attn.indexer.compressor.wkv_gate.weight": ((512, 7168), BF16, {}),
    "self_attn.indexer.compressor.ape": ((4, 256), F32, {}),
    "self_attn.indexer.compressor.norm.fp4_weight_bf16": ((128,), BF16, {}),
    "mlp.gate.weight": ((384, 7168), BF16, {}),
    "mlp.experts.w13_weight": ((385, 768, 3584), FP4, {"is_shuffled": True}),
    "mlp.experts.w13_weight_scale_inv": ((295680, 224), E8M0, {}),
    "mlp.experts.w2_weight": ((385, 7168, 192), FP4, {"is_shuffled": True}),
    "mlp.experts.w2_weight_scale_inv": ((2759680, 16), E8M0, {}),
    "mlp.topk.tid2eid": ((129280, 6), torch.int32, {}),
}
HCA = {
    "self_attn.compressor.wkv_gate.weight": ((1024, 7168), BF16, {}),
    "self_attn.compressor.ape": ((128, 512), F32, {}),
}
GATE = {"mlp.gate.e_score_correction_bias": ((384,), BF16, {})}


def _served(ratio=4, hashed=True, **other):
    """A layer whose tensors are a served layer's: shapes, dtypes and marks, without
    storage. ``other``: name -> (shape, dtype, marks) in place of the served one, or
    None for a tensor the layer does not have."""
    tensors = dict(SERVED)
    if ratio == 128:
        tensors = {k: v for k, v in tensors.items() if ".indexer." not in k}
        tensors.update(HCA)
    if not hashed:
        del tensors["mlp.topk.tid2eid"]
        tensors.update(GATE)
    tensors.update({k.replace("__", "."): v for k, v in other.items()})
    layer = NS(self_attn=NS(compress_ratio=ratio), mlp=NS(is_hash=hashed))
    for name, said in tensors.items():
        if said is None:
            continue
        shape, dtype, marks = said
        tensor = torch.empty(shape, dtype=dtype, device="meta")
        for mark, value in marks.items():
            setattr(tensor, mark, value)
        *path, last = name.split(".")
        owner = layer
        for part in path:
            if not hasattr(owner, part):
                setattr(owner, part, NS())
            owner = getattr(owner, part)
        setattr(owner, last, tensor)
    return layer


def test_the_layout_table_is_a_served_layers():
    # every kind of layer the model has: HCA / CSA, routed by the token id / the gate
    for ratio in ls.RATIOS:
        for hashed in (True, False):
            assert ls.layout_blockers(_served(ratio, hashed)) == [], (ratio, hashed)
    # the table names the recorded tensors and no other
    table = {**ls.TENSORS, **ls.CSA_TENSORS, **ls.MOE_TENSORS}
    table.update({**ls.GATE_ROUTED, **ls.HASH_ROUTED})
    assert set(table) == set(SERVED) | set(GATE)
    # a table's rows are what the server's context makes them
    longer = {
        "self_attn__cos_cache": ((1048576, 1, 1, 32), BF16, {}),
        "mlp__topk__tid2eid": ((200000, 6), torch.int32, {}),
    }
    assert ls.layout_blockers(_served(**longer)) == []


def test_layout_blockers_name_the_tensor_a_launch_cannot_read_in_place():
    def one(ratio=4, hashed=True, **other):
        return ls.layout_blockers(_served(ratio, hashed, **other))

    # another dtype: a bf16 wq_b (a load without the FP8 linears)
    assert one(self_attn__wq_b__weight=((8192, 1536), BF16, {"is_shuffled": True})) == [
        "self_attn.wq_b.weight is bfloat16 (8192, 1536), is_shuffled; the launches "
        "read float8_e4m3fn (8192, 1536), is_shuffled"
    ]
    # another shape: scales of another block
    (why,) = one(self_attn__wqkv_a__weight_scale_inv=((64, 224), F32, {}))
    assert why.startswith("self_attn.wqkv_a.weight_scale_inv is float32 (64, 224)")
    # the loader's marks, which no shape shows: a weight in its rows' order where
    # the launch reads aiter's shuffle, a float32 scale where it reads e8m0
    (why,) = one(self_attn__wo_b__weight=((7168, 2048), F8, {}))
    assert "not is_shuffled; the launches read" in why and why.endswith("is_shuffled")
    (why,) = one(self_attn__wo_a__weight_scale_inv=((2, 8, 32), torch.uint8, {}))
    assert "1 B (2, 8, 32), not format_ue8m0; the launches read" in why
    (why,) = one(mlp__experts__w2_weight=((385, 7168, 192), FP4, {}))
    assert why.startswith("mlp.experts.w2_weight is 1 B (385, 7168, 192), not is_shu")
    # another TP size's shard of the experts
    (why,) = one(
        mlp__experts__w13_weight=((385, 1536, 3584), FP4, {"is_shuffled": True})
    )
    assert "(385, 1536, 3584)" in why and "read 1 B (385, 768, 3584)" in why
    # a tensor the layer does not have
    assert one(self_attn__sin_cache=None) == ["no self_attn.sin_cache"]
    assert one(hashed=False, mlp__gate__e_score_correction_bias=None) == [
        "no mlp.gate.e_score_correction_bias"
    ]
    assert one(mlp__topk__tid2eid=None) == ["no mlp.topk.tid2eid"]
    # a layer's kind decides its compressor's layout, and whether it has an indexer
    hca_in_csa = one(ratio=4, **{k.replace(".", "__"): v for k, v in HCA.items()})
    assert len(hca_in_csa) == 2 and "(4, 1024)" in hca_in_csa[1]
    assert one(ratio=128, self_attn__indexer__wq_b__weight=None) == []
    # a layer loaded another way differs in many tensors: the first are named
    bf16 = {
        name.replace(".", "__"): (shape, BF16, marks)
        for name, (shape, dtype, marks) in SERVED.items()
        if dtype is F8
    }
    said = one(**bf16)
    assert len(bf16) == 5 and len(said) == ls.LAYOUT_SAID + 1
    assert said[-1] == "2 more tensors differ"
    # an unknown compress ratio is ``blockers``' to say
    odd = _served()
    odd.self_attn.compress_ratio = 16
    assert all("compressor" not in why for why in ls.layout_blockers(odd))


# ---------------------------------------------------------------------------------
# the layer's tensors, in place, by SGLang's names
# ---------------------------------------------------------------------------------
class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        u8 = torch.uint8
        self.w13_weight = torch.nn.Parameter(
            torch.zeros(5, 4, 8, dtype=u8), requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(
            torch.zeros(5, 16, 1, dtype=u8), requires_grad=False
        )
        self.intermediate_pad = 0


class _MoE(torch.nn.Module):
    def __init__(self, hashed):
        super().__init__()
        self.is_hash, self.num_fused_shared_experts = hashed, 1
        self.gate = torch.nn.Linear(4, 4, bias=False)
        self.topk = torch.nn.Identity()
        self.experts = _Experts()


class _Attn(torch.nn.Module):
    def __init__(self, ratio):
        super().__init__()
        self.compress_ratio = ratio
        self.wqkv_a = torch.nn.Linear(4, 4, bias=False)
        self.wqkv_a.weight.weight_scale_inv = torch.ones(2)  # hung on a parameter
        self.cos_cache = torch.ones(3)  # a plain attribute of the module
        self.compressor = torch.nn.Linear(2, 2, bias=False)
        # a view that is not contiguous: the launches bind contiguous tensors
        self.register_buffer("ape", torch.arange(12.0).view(3, 4).t())


class _Layer(torch.nn.Module):
    def __init__(self, ratio=4, hashed=True):
        super().__init__()
        self.self_attn = _Attn(ratio)
        self.mlp = _MoE(hashed)
        self.hc_attn_fn = torch.nn.Parameter(torch.zeros(3))
        self.rms_norm_eps = 1e-6


def test_moe_state_is_sglangs_module_in_place():
    moe = _MoE(True)
    state, meta = ls.moe_state(moe, layer=1, rank=5)
    assert set(state) == {"experts.w13_weight", "experts.w2_weight", "gate.weight"}
    assert state["experts.w13_weight"].data_ptr() == moe.experts.w13_weight.data_ptr()
    assert meta["layer"] == 1 and meta["rank"] == 5 and meta["is_hash"] is True
    assert meta["shapes"]["gate.weight"] == [[4, 4], "torch.float32"]
    assert (
        meta["experts"]["intermediate_pad"] == 0 and meta["experts_cls"] == "_Experts"
    )
    assert meta["moe"]["num_fused_shared_experts"] == 1


def test_layer_state_holds_both_halves_by_sglangs_names():
    layer, copies = _Layer(), {}
    state, meta = ls.layer_state(layer, layer_id=3, rank=2, copies=copies)
    attn = layer.self_attn
    assert {
        "hc_attn_fn",
        "self_attn.wqkv_a.weight",
        "self_attn.wqkv_a.weight@weight_scale_inv",
        "self_attn.@cos_cache",
        "self_attn.compressor.weight",
        "self_attn.ape",
        "mlp.gate.weight",
        "mlp.experts.w13_weight",
        "mlp.experts.w2_weight",
    } == set(state)
    # in place: the module's own storage
    assert state["self_attn.wqkv_a.weight"].data_ptr() == attn.wqkv_a.weight.data_ptr()
    assert state["self_attn.@cos_cache"] is not None
    assert state["self_attn.@cos_cache"].data_ptr() == attn.cos_cache.data_ptr()
    assert (
        state["mlp.experts.w2_weight"].data_ptr()
        == layer.mlp.experts.w2_weight.data_ptr()
    )
    # ... but for a tensor that is not contiguous: one copy, which the build logs
    assert state["self_attn.ape"].is_contiguous()
    assert torch.equal(state["self_attn.ape"], attn.ape)
    assert list(copies) == [("contiguous attention tensor", 3, "self_attn.ape")]
    assert meta["layer"] == 3 and meta["rank"] == 2 and meta["first"] is False
    assert meta["ratio"] == 4 and meta["hash_route"] is True
    assert meta["attn"]["attn_scalars"]["compress_ratio"] == 4
    assert meta["attn"]["layer_scalars"]["rms_norm_eps"] == 1e-6
    assert meta["moe"]["layer"] == 3
    assert ls.layer_state(_Layer(128, False), layer_id=0, rank=0)[1]["first"] is True


# ---------------------------------------------------------------------------------
# SGLang's own definitions (source, no import of its model modules)
# ---------------------------------------------------------------------------------
def test_sglang_calls_resolve_against_sglang():
    """What a rank's build looks up in SGLang (``sglang_calls``) is there under those
    names; the functions that need a published server are not called here."""
    import ast
    from importlib.util import find_spec
    from pathlib import Path

    from sglang.srt.layers.attention.dsv4 import unified_kv_gate
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_forward, get_parallel
    from sglang.srt.utils.device import is_gfx95_supported, is_hip

    # the function the build takes from SGLang's model modules, read from its source:
    # those modules import more than a CPU install loads
    root = Path(find_spec("sglang").origin).resolve().parent
    file = root / "srt/models/deepseek_v4_platform_stage.py"
    (prepare,) = [
        node.args
        for node in ast.parse(file.read_text()).body
        if getattr(node, "name", None) == "_prepare_ffn_input"
    ]
    assert prepare.vararg is None and prepare.kwarg is None
    assert [
        a.arg for a in (*prepare.posonlyargs, *prepare.args, *prepare.kwonlyargs)
    ] == [
        "layer",
        "hidden_states",
        "residual",
        "post",
        "comb",
        "forward_batch",
    ]
    for f in (
        is_cp_active,
        should_skip_mlp_all_reduce,
        get_attn_backend,
        unified_kv_gate.is_unified_kv_fp8,
        unified_kv_gate.is_unified_kv_triton,
        is_gfx95_supported,
        is_hip,
    ):
        assert callable(f)
    # whether the decode hands wo_a its MXFP8 input: a bool on any build (False
    # without AITER)
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.runtime import (
        flydsl_decode_supported,
    )
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
        is_wo_a_fp8_mxscale_supported,
    )

    assert isinstance(is_wo_a_fp8_mxscale_supported(), bool)
    assert isinstance(flydsl_decode_supported(PRO.num_attention_heads // TP), bool)
    # their .tp_size / .sp_active need a published server (SGLANG_READS pins the names)
    assert callable(get_parallel) and callable(get_forward)
    # the rings of a DSpark server (7 draft tokens) and their write pads
    rings = {r: pool.get_compress_state_ring_size(r, 7) for r in ls.RATIOS}
    pads = {r: pool.get_compress_state_write_pad(r, rings[r]) for r in ls.RATIOS}
    if rings[128] != 1:  # the online c128 state keeps no ring (and no launch of ours)
        assert rings == {4: 16, 128: 256} and pads == {4: 10, 128: 130}
    assert pads[4] > 7
