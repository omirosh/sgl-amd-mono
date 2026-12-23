# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi-K3 narrow MLA front admission, handoff, and non-DSA AST guard."""

from __future__ import annotations

import functools
import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k3 import mla_guard
from sgl_amd_mono.kimi_k3 import spec as k3


def _guarded_mla_prepare(self, prev_topk_indices):
    pre = self.__dict__.get("_mono_pre")
    if self.q_lora_rank is not None and pre is not None:
        if self.use_dsa:
            if self.should_run_indexer(prev_topk_indices):
                self.indexer(pre["q_lora"])


def _unguarded_mla_prepare(self, prev_topk_indices):
    pre = self.__dict__.get("_mono_pre")
    if self.q_lora_rank is not None and pre is not None:
        if self.should_run_indexer(prev_topk_indices):
            self.indexer(pre["q_lora"])


def _make_mla_test_layer(
    *,
    mp,
    hidden: int,
    quark_cls,
    g_bf16: bool = False,
    with_indexer: bool = False,
    prepare=_guarded_mla_prepare,
):
    def fp8_lin(rows, cols):
        scheme = quark_cls(
            {"qscheme": "per_channel"},
            {"qscheme": "per_channel", "is_dynamic": True},
        )
        return SimpleNamespace(
            weight=torch.zeros(rows, cols, dtype=torch.float8_e4m3fn).t(),
            weight_scale=torch.ones(rows, 1, dtype=torch.float32),
            bias=None,
            scheme=scheme,
        )

    g_proj = (
        SimpleNamespace(
            weight=torch.zeros(mp.GATE, hidden, dtype=torch.bfloat16), bias=None
        )
        if g_bf16
        else fp8_lin(mp.GATE, hidden)
    )
    attn = SimpleNamespace(
        fused_qkv_a_proj_with_mqa=fp8_lin(mp.LATW, hidden),
        g_proj=g_proj,
        q_b_proj=fp8_lin(mp.QB, mp.QL),
        q_a_layernorm=SimpleNamespace(
            weight=torch.ones(mp.QL, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        kv_a_layernorm=SimpleNamespace(
            weight=torch.ones(mp.KV, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        w_kc=torch.zeros(mp.NHQ, mp.QN, mp.KV, dtype=torch.bfloat16),
        w_scale=1.0,
        indexer=SimpleNamespace() if with_indexer else None,
        use_dsa=with_indexer,
        forward_absorb_rocm_prepare=prepare,
    )
    return SimpleNamespace(
        layer_idx=3,
        prev_valid_blocks=2,
        is_block_write_layer=True,
        self_attention_res_norm=SimpleNamespace(
            weight=torch.ones(hidden, dtype=torch.bfloat16), variance_epsilon=1e-5
        ),
        self_attention_res_proj=SimpleNamespace(
            weight=torch.ones(1, hidden, dtype=torch.bfloat16)
        ),
        input_layernorm=SimpleNamespace(
            weight=torch.ones(hidden, dtype=torch.bfloat16), variance_epsilon=1e-5
        ),
        self_attn=attn,
    )


def _make_indexed_mla_test_layer(
    *, mp, hidden: int, quark_cls, bias_on=None, prepare=_guarded_mla_prepare
):
    def bf_lin(rows, cols):
        return SimpleNamespace(
            weight=torch.zeros(rows, cols, dtype=torch.bfloat16), bias=None
        )

    layer = _make_mla_test_layer(
        mp=mp,
        hidden=hidden,
        quark_cls=quark_cls,
        with_indexer=True,
        prepare=prepare,
    )
    attn = layer.self_attn
    attn.fused_qkv_a_proj_with_mqa = bf_lin(mp.LATW, hidden)
    attn.g_proj = bf_lin(mp.GATE, hidden)
    attn.q_b_proj = bf_lin(mp.QB, mp.QL)
    attn.indexer = SimpleNamespace(
        wk=bf_lin(mp.IK, hidden),
        weights_proj=bf_lin(mp.IW, hidden),
        wq_b=bf_lin(mp.IQ, mp.QL),
    )
    if bias_on:
        getattr(attn.indexer, bias_on).bias = torch.zeros(1, dtype=torch.bfloat16)
    return layer


def _setup_mla_build_env(monkeypatch):
    pytest.importorskip("aiter")
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: SimpleNamespace(attn_dcp_size=1),
    )
    monkeypatch.setattr(
        "sglang.srt.layers.quantization.fp8_utils.use_aiter_bpreshuffle_gemm",
        lambda rows: True,
    )
    return mp, wfmt, HIDDEN, QuarkW8A8Fp8


def test_mla_build_accepts_quark_fp8_without_indexer(monkeypatch, caplog):
    mp, wfmt, hidden, quark_cls = _setup_mla_build_env(monkeypatch)
    layer_kw = dict(mp=mp, hidden=hidden, quark_cls=quark_cls)

    key, weights = k3._mla_build(_make_mla_test_layer(**layer_kw), 8)
    assert key.has_indexer is False
    # a layer whose attention has no indexer attribute at all builds the same way
    bare = _make_mla_test_layer(**layer_kw)
    del bare.self_attn.indexer
    assert k3._mla_build(bare, 8)[0].has_indexer is False
    assert key.qkv_fmt == wfmt.FP8_SHUFFLED
    assert key.qb_fmt == wfmt.FP8_SHUFFLED
    assert weights["w_qkv_s"].numel() == mp.LATW
    assert weights["w_g_s"].numel() == mp.GATE
    assert weights["w_qb_s"].numel() == mp.QB

    biased = _make_mla_test_layer(**layer_kw)
    biased.self_attn.g_proj.bias = torch.zeros(mp.GATE, dtype=torch.bfloat16)
    per_tensor_act = _make_mla_test_layer(**layer_kw)
    per_tensor_act.self_attn.g_proj.scheme = quark_cls(
        {"qscheme": "per_channel"},
        {"qscheme": "per_tensor", "is_dynamic": True},
    )
    with caplog.at_level(logging.INFO):
        assert k3._mla_build(biased, 8) is None
        assert k3._mla_build(per_tensor_act, 8) is None
        assert k3._mla_build(_make_mla_test_layer(g_bf16=True, **layer_kw), 8) is None
        assert (
            k3._mla_build(_make_mla_test_layer(with_indexer=True, **layer_kw), 8)
            is None
        )
    assert "w_qkv format" in caplog.text
    assert "g_proj has a bias" in caplog.text
    assert "does not use per-token dynamic activations" in caplog.text
    assert "indexer layers require bf16" in caplog.text

    assert k3._mla_build(_make_indexed_mla_test_layer(**layer_kw), 8)[0].has_indexer
    # SGLANG_AMD_MONO_K3_TILED: bf16 layers read tiled copies; an FP8 one stays untiled
    monkeypatch.setattr(k3, "_TILED_ENV", "1")
    bf_key, bf_w = k3._mla_build(_make_indexed_mla_test_layer(**layer_kw), 8)
    assert bf_key.tiled is True
    assert set(bf_w) >= {"w_qkv", "w_k", "w_iq"}
    fp8_key, fp8_w = k3._mla_build(_make_mla_test_layer(**layer_kw), 8)
    assert fp8_key.tiled is False and fp8_w["w_qkv"].dtype == torch.float8_e4m3fn
    monkeypatch.setattr(k3, "_TILED_ENV", "0")
    with caplog.at_level(logging.INFO):
        for m in ("wk", "weights_proj", "wq_b"):
            assert (
                k3._mla_build(_make_indexed_mla_test_layer(bias_on=m, **layer_kw), 8)
                is None
            ), m
    assert "biased ['wq_b']" in caplog.text
    no_qb = _make_mla_test_layer(**layer_kw)
    del no_qb.self_attn.q_b_proj
    with caplog.at_level(logging.INFO):
        assert k3._mla_build(no_qb, 8) is None
    assert "q_b_proj is missing" in caplog.text


def test_mla_non_tensor_weights_decline_without_error(caplog):
    """Non-tensor projection and indexer weights decline cleanly without raising
    AttributeError on .dtype/.shape (CPU-safe, no AITER required)."""
    mp = SimpleNamespace(IK=128, IW=32, IQ=4096, QL=1536, KV=512)
    bad_idx = SimpleNamespace(
        wk=SimpleNamespace(weight=object(), bias=None),
        weights_proj=SimpleNamespace(
            weight=torch.zeros(32, 7168, dtype=torch.bfloat16), bias=None
        ),
        wq_b=SimpleNamespace(
            weight=torch.zeros(4096, 1536, dtype=torch.bfloat16), bias=None
        ),
    )
    with caplog.at_level(logging.INFO):
        assert (
            k3._mla_indexer_weights(idx=bad_idx, layer_id=3, mp=mp, hidden=7168) is None
        )
    assert "w_k is object" in caplog.text

    with pytest.raises(ValueError, match="fused weight is object, not a tensor"):
        k3._mla_proj_operands(
            linear=SimpleNamespace(weight=object()), name="fused", shape=(2112, 7168)
        )


@pytest.mark.parametrize("ares_qk_shape", [(1, 7168), (7168,)])
def test_mla_norm_weights_accepts_valid_bf16_shapes(ares_qk_shape):
    """Contiguous bf16 norm/residual weights in (1, H) or (H,) pass CPU validation."""
    mp = SimpleNamespace(QL=1536, KV=512)
    ok_norm = SimpleNamespace(weight=torch.ones(7168, dtype=torch.bfloat16))
    layer = SimpleNamespace(
        self_attention_res_proj=SimpleNamespace(
            weight=torch.ones(ares_qk_shape, dtype=torch.bfloat16)
        ),
        self_attention_res_norm=ok_norm,
        input_layernorm=ok_norm,
    )
    attn = SimpleNamespace(
        q_a_layernorm=SimpleNamespace(weight=torch.ones(1536, dtype=torch.bfloat16)),
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)),
    )
    got = k3._mla_norm_weights(layer=layer, attn=attn, layer_id=3, mp=mp, hidden=7168)
    assert got is not None
    assert set(got) == {"ares_qk", "ares_nw", "in_nw", "q_nw", "kv_nw"}
    assert tuple(got["ares_qk"].shape) == (7168,)


@pytest.mark.parametrize(
    ("target", "bad_val", "expected_msg"),
    [
        (
            "ares_qk",
            torch.ones(1, 7168, dtype=torch.float32),
            "ares_qk is (torch.float32",
        ),
        (
            "ares_qk",
            torch.ones(2, 3584, dtype=torch.bfloat16),
            "ares_qk is (torch.bfloat16, (2, 3584))",
        ),
        (
            "ares_qk",
            torch.ones(7168, 1, dtype=torch.bfloat16),
            "ares_qk is (torch.bfloat16, (7168, 1))",
        ),
        ("ares_qk", torch.ones(1, 14336, dtype=torch.bfloat16)[:, ::2], "ares_qk is"),
        ("ares_nw", torch.ones(7168, dtype=torch.float16), "ares_nw is"),
        ("in_nw", torch.ones(14336, dtype=torch.bfloat16)[::2], "in_nw is"),
        ("q_nw", object(), "q_nw is object"),
        ("kv_nw", torch.ones(256, dtype=torch.bfloat16), "kv_nw is"),
    ],
)
def test_mla_norm_weights_rejects_bad_dtype_shape_or_layout(
    caplog, target, bad_val, expected_msg
):
    """Rejects wrong dtype, wrong shape (including equal-numel 2D), non-contiguous,
    or non-tensor weights across all five norm/residual inputs."""
    mp = SimpleNamespace(QL=1536, KV=512)
    layer = SimpleNamespace(
        self_attention_res_proj=SimpleNamespace(
            weight=torch.ones(1, 7168, dtype=torch.bfloat16)
        ),
        self_attention_res_norm=SimpleNamespace(
            weight=torch.ones(7168, dtype=torch.bfloat16)
        ),
        input_layernorm=SimpleNamespace(weight=torch.ones(7168, dtype=torch.bfloat16)),
    )
    attn = SimpleNamespace(
        q_a_layernorm=SimpleNamespace(weight=torch.ones(1536, dtype=torch.bfloat16)),
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)),
    )
    holders = {
        "ares_qk": layer.self_attention_res_proj,
        "ares_nw": layer.self_attention_res_norm,
        "in_nw": layer.input_layernorm,
        "q_nw": attn.q_a_layernorm,
        "kv_nw": attn.kv_a_layernorm,
    }
    holders[target].weight = bad_val
    with caplog.at_level(logging.INFO):
        assert (
            k3._mla_norm_weights(layer=layer, attn=attn, layer_id=3, mp=mp, hidden=7168)
            is None
        )
    assert expected_msg in caplog.text


def test_mla_build_guards_non_dsa_and_skips_indexerless_dsa(monkeypatch, caplog):
    mp, _, hidden, quark_cls = _setup_mla_build_env(monkeypatch)
    layer_kw = dict(mp=mp, hidden=hidden, quark_cls=quark_cls)

    class _UnguardedAttn:
        forward_absorb_rocm_prepare = _unguarded_mla_prepare

    layer_a = _make_mla_test_layer(
        prepare=_UnguardedAttn().forward_absorb_rocm_prepare, **layer_kw
    )
    layer_b = _make_mla_test_layer(
        prepare=_UnguardedAttn().forward_absorb_rocm_prepare, **layer_kw
    )
    layer_b.layer_idx = 7
    with caplog.at_level(logging.INFO):
        assert k3._mla_build(layer_a, 8) is None
        assert k3._mla_build(layer_b, 8) is None
    guard_logs = [rec for rec in caplog.records if "sglang#53130" in rec.message]
    assert len(guard_logs) == 1

    # Shared-topk DSA layers (use_dsa=True, indexer=None) skip once across layers.
    dsa_no_idx = _make_mla_test_layer(**layer_kw)
    dsa_no_idx.self_attn.use_dsa = True
    dsa_no_idx_2 = _make_mla_test_layer(**layer_kw)
    dsa_no_idx_2.self_attn.use_dsa = True
    dsa_no_idx_2.layer_idx = 7
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert k3._mla_build(dsa_no_idx, 8) is None
        assert k3._mla_build(dsa_no_idx_2, 8) is None
    dsa_skip_logs = [
        rec for rec in caplog.records if "indexer-less DSA layers" in rec.message
    ]
    assert len(dsa_skip_logs) == 1

    idx_unguarded = _make_indexed_mla_test_layer(
        prepare=_unguarded_mla_prepare, **layer_kw
    )
    assert k3._mla_build(idx_unguarded, 8)[0].has_indexer is True


def test_mla_pre_launch_refuses_an_indexer_layer_without_its_outputs(monkeypatch):
    """With an indexer, stages 1 and 2 write its projections: with every other operand
    valid, each missing indexer buffer stops the launch before dispatch."""
    pytest.importorskip("aiter")
    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    dispatched = []
    monkeypatch.setattr(
        mp,
        "build",
        lambda key: lambda *args, **kwargs: dispatched.append((args, kwargs)),
    )
    monkeypatch.setattr(
        mp,
        "_run_compiled",
        lambda fn, *args, **kwargs: fn(*args, **kwargs),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")

    def bf(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16)

    key = mp.MlaPreBuild(tokens=8, nblocks=3)
    assert key.has_indexer
    w = dict(
        ares_nw=bf(HIDDEN), ares_qk=bf(HIDDEN), in_nw=bf(HIDDEN),
        w_qkv=bf(mp.LATW, HIDDEN), w_g=bf(mp.GATE, HIDDEN), w_qb=bf(mp.QB, mp.QL),
        w_k=bf(mp.IK, HIDDEN), w_p=bf(mp.IW, HIDDEN), w_iq=bf(mp.IQ, mp.QL),
        q_nw=bf(mp.QL), kv_nw=bf(mp.KV),
    )  # fmt: skip
    full = dict(
        q=bf(8, mp.QB), latent=bf(8, mp.KV + mp.ROPE), k_nope=bf(8, mp.KV),
        q_lora=bf(8, mp.QL), gate=bf(8, mp.GATE),
        idx_q=bf(8, mp.IQ), idx_k=bf(8, mp.IK), idx_w=bf(8, mp.IW),
    )  # fmt: skip
    kw = dict(prefix=bf(8, HIDDEN), blocks=bf(8, 8, HIDDEN), w=w, scratch=bf(1),
              layer=3, epoch=torch.zeros(1, dtype=torch.int32))  # fmt: skip
    mp.mla_pre_launch(key, out=full, **kw)
    assert len(dispatched) == 1
    for gone in ("idx_q", "idx_k", "idx_w"):
        out = {n: t for n, t in full.items() if n != gone}
        with pytest.raises(AssertionError, match=f"lacks \\['{gone}'\\]"):
            mp.mla_pre_launch(key, out=out, **kw)
        cols = full[gone].shape[1]
        for bad in (bf(7, cols), bf(8, cols + 32)):
            with pytest.raises(AssertionError, match=gone):
                mp.mla_pre_launch(key, out={**full, gone: bad}, **kw)
    assert len(dispatched) == 1


def test_the_narrow_mla_handoff_needs_no_indexer_and_is_cleared_on_error(
    monkeypatch, caplog
):
    """A Kimi-K3 MLA layer has no indexer attribute: the handoff skips it, and `_mono_pre`
    is gone again even when SGLang's attention raises."""
    import sgl_amd_mono.kimi_k3.gfx950.attention as attention_pkg
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    rows = 8
    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    fake_mp = SimpleNamespace(
        mla_pre_launch=lambda key, **kw: None,
        scratch_layout=lambda key: {"x": (0, rows * HIDDEN * 2)},
    )
    monkeypatch.setitem(
        sys.modules, "sgl_amd_mono.kimi_k3.gfx950.attention.mla_pre", fake_mp
    )
    monkeypatch.setattr(attention_pkg, "mla_pre", fake_mp, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.layer_boundary.residual.batch",
        SimpleNamespace(set_written=lambda *a: None),
    )
    built = object.__new__(k3._Built)
    out = {n: torch.zeros(1) for n in ("q", "latent", "k_nope", "q_lora", "gate")}
    built._mla_out = {rows: out}
    built.runner = SimpleNamespace(
        scratch=torch.zeros(rows * HIDDEN * 2, dtype=torch.uint8), epoch=None
    )
    seen = []

    def attend(layer, x, forward_batch, zero_allocator):
        seen.append(dict(layer.self_attn.__dict__["_mono_pre"]))
        raise RuntimeError("attention failed")

    built._pre_o_proj = attend
    layer = SimpleNamespace(self_attn=SimpleNamespace())
    packed = SimpleNamespace(
        mla=(SimpleNamespace(write_idx=-1, qn=False, has_indexer=False), {}), i=3
    )
    bank = SimpleNamespace(block_residual=None)
    hidden = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError, match="attention failed"):
            built._mla_core(layer, packed, hidden, bank, None, None)
    assert seen and seen[0]["q"] is out["q"] and seen[0]["q_nope_out"] is None
    assert "_mono_pre" not in layer.self_attn.__dict__
    assert "MLA front engaged (has_indexer=False)" in caplog.text


def test_fn_guards_mono_pre_non_dsa_edge_cases():
    """Rejects unguarded direct, aliased, method, or indirect indexer references
    and requires self.use_dsa when self.indexer is absent."""

    def no_mono_pre(self):
        return self.use_dsa

    def inverted_guard(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if not self.use_dsa:
                self.indexer(pre["q_lora"])

    def indexer_not_none_guard(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.indexer is not None:
                self.indexer(pre["q_lora"])

    def aliased_indexer(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            ind = self.indexer
            ind(pre["q_lora"])

    def indexer_method_call(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            self.indexer.forward(pre["q_lora"])

    def indexer_call_in_if_test(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.indexer.forward(pre["q_lora"]):
                return None

    def guarded_alias(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa:
                ind = self.indexer
                ind(pre["q_lora"])

    def use_dsa_not_none_bug(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa is not None:
                self.indexer(pre["q_lora"])

    def nested_cond_reads_indexer_attr(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.indexer.enabled:
                self.indexer(pre["q_lora"])

    def short_circuit_dsa_then_indexer_attr(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa and self.indexer.enabled:
                self.indexer(pre["q_lora"])

    def indirect_getattr_indexer(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            getattr(self, "indexer", None)(pre["q_lora"])

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(no_mono_pre) is False
    assert guard(inverted_guard) is False
    assert guard(indexer_not_none_guard) is False
    assert guard(indexer_not_none_guard, has_indexer_attr=True) is True
    assert guard(aliased_indexer) is False
    assert guard(indexer_method_call) is False
    assert guard(indexer_call_in_if_test) is False
    assert guard(guarded_alias) is True
    assert guard(use_dsa_not_none_bug) is False
    assert guard(nested_cond_reads_indexer_attr) is False
    assert guard(short_circuit_dsa_then_indexer_attr) is True
    assert guard(indirect_getattr_indexer) is False
    assert guard(indirect_getattr_indexer, has_indexer_attr=True) is False


def test_fn_guards_mono_pre_non_dsa_boolean_guard_combinators():
    """Rejects unsafe OR guards, reversed AND operand ordering, and unsafe OR safety tests."""

    def or_guard_allows_non_dsa(self, other):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa or other:
                self.indexer(pre["q_lora"])

    def unsafe_and_order(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.indexer.enabled and self.use_dsa:
                self.indexer(pre["q_lora"])

    def unsafe_or_operand(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa or self.indexer.enabled:
                return None

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(or_guard_allows_non_dsa) is False
    assert guard(unsafe_and_order) is False
    assert guard(unsafe_or_operand) is False


def test_fn_guards_mono_pre_non_dsa_callable_and_signature_validation():
    """Rejects non-self receivers, functools.wraps wrappers whose executing body
    differs from __wrapped__, and non-function / unhashable callables."""

    def wrong_receiver_name(attn, self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa:
                self.indexer(pre["q_lora"])

    def wrapped_prepare(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa:
                self.indexer(pre["q_lora"])

    @functools.wraps(wrapped_prepare)
    def unsafe_wrapper(self):
        self.indexer()

    class _UnhashablePrepare:
        __hash__ = None

        def __call__(self):
            return None

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(wrong_receiver_name) is False
    assert guard(unsafe_wrapper) is False
    assert guard(_UnhashablePrepare()) is False
    assert mla_guard._resolve_mla_prepare(SimpleNamespace()) is None


def test_fn_guards_mono_pre_non_dsa_outer_condition():
    """Rejects outer _mono_pre tests that can skip the handoff on non-DSA layers
    or invoke the indexer before entering the guarded branch."""

    def outer_cond_calls_indexer(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None and self.indexer(pre["q_lora"]):
            return None

    def outer_cond_excludes_non_dsa(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None and self.use_dsa:
            self.indexer(pre["q_lora"])
        else:
            self.indexer(pre["q_lora"])

    def outer_cond_use_dsa_is_true(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None and self.use_dsa is True:
            return None
        else:
            self.indexer(pre["q_lora"])

    def outer_cond_bool_use_dsa(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None and bool(self.use_dsa):
            return None
        else:
            self.indexer(pre["q_lora"])

    def alias_before_mono_pre(self):
        ind = self.indexer
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            ind(pre["q_lora"])

    def bare_q_lora_rank_outer(self):
        pre = self.__dict__.get("_mono_pre")
        if self.q_lora_rank and pre is not None:
            if self.use_dsa:
                self.indexer(pre["q_lora"])

    def outer_or_test(self):
        pre = self.__dict__.get("_mono_pre")
        if self.q_lora_rank is not None or pre is not None:
            return pre["q"]

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(outer_cond_calls_indexer) is False
    assert guard(outer_cond_excludes_non_dsa) is False
    assert guard(outer_cond_excludes_non_dsa, has_indexer_attr=True) is False
    assert guard(outer_cond_use_dsa_is_true) is False
    assert guard(outer_cond_bool_use_dsa) is False
    assert guard(alias_before_mono_pre) is False
    assert guard(alias_before_mono_pre, has_indexer_attr=True) is False
    assert guard(bare_q_lora_rank_outer) is True
    assert guard(outer_or_test) is False


def test_fn_guards_mono_pre_non_dsa_pre_rebinding():
    """Rejects conditional, duplicated, or rebound _mono_pre / self bindings that
    could redirect execution into an unguarded fallback branch."""

    def conditional_pre_assign(self):
        pre = self.__dict__.get("_mono_pre") if self.use_dsa else None
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def rebound_pre_assign(self):
        pre = self.__dict__.get("_mono_pre")
        if not self.use_dsa:
            pre = None
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def match_rebinds_pre(self):
        pre = self.__dict__.get("_mono_pre")
        match {"pre": None}:
            case {"pre": pre}:
                pass
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def except_rebinds_pre(self):
        pre = self.__dict__.get("_mono_pre")
        try:
            raise RuntimeError()
        except RuntimeError as pre:  # noqa: F841
            pass
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def bare_if_pre_after_clear(self):
        pre = self.__dict__.get("_mono_pre")
        pre.clear()
        if pre:
            return pre["q"]
        else:
            return self.indexer()

    def duplicate_mono_pre_read(self):
        pre = self.__dict__.get("_mono_pre")
        second = self.__dict__.get("_mono_pre")
        if second is not None:
            return pre["q"]
        else:
            return self.indexer()

    def rebinds_self(self):
        pre = self.__dict__.get("_mono_pre")
        self = None
        if pre is not None:
            if self.use_dsa:
                self.indexer()

    def except_rebinds_self(self):
        pre = self.__dict__.get("_mono_pre")
        try:
            raise RuntimeError()
        except RuntimeError as self:
            pass
        if pre is not None:
            if self.use_dsa:
                self.indexer()

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(conditional_pre_assign) is False
    assert guard(rebound_pre_assign) is False
    assert guard(match_rebinds_pre) is False
    assert guard(except_rebinds_pre) is False
    assert guard(bare_if_pre_after_clear) is False
    assert guard(duplicate_mono_pre_read) is False
    assert guard(rebinds_self) is False
    assert guard(except_rebinds_self) is False


def test_fn_guards_mono_pre_non_dsa_non_assign_rebinding():
    """Rejects match-mapping rest, import-alias, and nested-def rebindings of pre."""

    def match_mapping_rest_rebinds_pre(self):
        pre = self.__dict__.get("_mono_pre")
        match {"a": 1}:
            case {**pre}:
                pass
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def import_alias_rebinds_pre(self):
        pre = self.__dict__.get("_mono_pre")
        import math as pre  # noqa: F811

        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def nested_def_rebinds_pre(self):
        pre = self.__dict__.get("_mono_pre")

        def pre():  # noqa: F811
            return None

        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(match_mapping_rest_rebinds_pre) is False
    assert guard(import_alias_rebinds_pre) is False
    assert guard(nested_def_rebinds_pre) is False


def test_fn_guards_mono_pre_non_dsa_self_and_handoff_mutation():
    """Rejects direct or aliased mutations of self or the _mono_pre handoff
    source that could invalidate use_dsa or fall through to an unguarded else."""

    def pop_mono_pre_before_read(self):
        self.__dict__.pop("_mono_pre", None)
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def clear_q_lora_rank_before_branch(self):
        pre = self.__dict__.get("_mono_pre")
        self.q_lora_rank = None
        if self.q_lora_rank is not None and pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def clear_mono_pre_and_reread(self):
        pre = self.__dict__.get("_mono_pre")
        self._mono_pre = None
        second = self.__dict__.get("_mono_pre")
        if second is not None:
            return pre["q"]
        else:
            return self.indexer()

    def mutates_use_dsa_true(self):
        self.use_dsa = True
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa:
                self.indexer()

    def object_setattr_clears_q_lora_rank(self):
        pre = self.__dict__.get("_mono_pre")
        object.__setattr__(self, "q_lora_rank", None)
        if self.q_lora_rank is not None and pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def vars_update_clears_mono_pre(self):
        vars(self).update(_mono_pre=None)
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def aliases_self_to_mutate_use_dsa(self):
        other = self
        other.use_dsa = True
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa:
                self.indexer()

    def aliases_setattr_to_clear_q_lora_rank(self):
        setter = setattr
        setter(self, "q_lora_rank", None)
        pre = self.__dict__.get("_mono_pre")
        if self.q_lora_rank is not None and pre is not None:
            return pre["q"]
        else:
            return self.indexer()

    def pure_self_alias(self):
        other = self
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return other

    def writes_guard_attr_on_other(self, obj):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            obj.use_dsa = True
            return pre["q"]

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(pop_mono_pre_before_read) is False
    assert guard(clear_q_lora_rank_before_branch) is False
    assert guard(clear_mono_pre_and_reread) is False
    assert guard(mutates_use_dsa_true) is False
    assert guard(object_setattr_clears_q_lora_rank) is False
    assert guard(vars_update_clears_mono_pre) is False
    assert guard(aliases_self_to_mutate_use_dsa) is False
    assert guard(aliases_setattr_to_clear_q_lora_rank) is False
    assert guard(pure_self_alias) is False
    assert guard(writes_guard_attr_on_other) is False


def test_fn_guards_mono_pre_non_dsa_meta_and_post_branch_escapes():
    """Rejects imported mutation builtins, dunder attribute lookups, and
    post-branch self aliases or indexer references."""

    def call_arg_aliases_self(self):
        other = (lambda x: x)(self)
        other.use_dsa = True
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            if self.use_dsa:
                self.indexer()

    def imported_setattr_alias(self):
        from builtins import setattr as setter

        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return setter
        else:
            return self.indexer()

    def dunder_getattribute_lookup(self, field="index"):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            self.__getattribute__(field + "er")(pre["q_lora"])

    def post_branch_alias_mutates_use_dsa(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        alias = (lambda value: value)(self)
        alias.use_dsa = True
        if self.use_dsa:
            self.indexer(q)

    def post_branch_lambda_calls_indexer(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            pass
        (lambda obj: obj.indexer())(self)

    def pure_lambda_without_self(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        fn = lambda x: x  # noqa: E731
        return fn(q)

    def post_branch_attr_call_positional_self(self, obj):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        return obj.helper(self, q)

    def post_branch_attr_call_keyword_self(self, obj):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            pass
        return obj.helper(ctx=self)

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(call_arg_aliases_self) is False
    assert guard(imported_setattr_alias) is False
    assert guard(dunder_getattribute_lookup) is False
    assert guard(post_branch_alias_mutates_use_dsa) is False
    assert guard(post_branch_lambda_calls_indexer) is False
    assert guard(pure_lambda_without_self) is False
    assert guard(post_branch_attr_call_positional_self) is False
    assert guard(post_branch_attr_call_keyword_self) is False


def test_fn_guards_mono_pre_non_dsa_post_branch_and_meta_names():
    """Rejects post-branch indexer references, repeated handoff branches, and
    direct meta/handoff-source references while allowing named post-branch helpers."""

    def post_branch_guarded_indexer(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        if self.use_dsa:
            self.indexer(q)

    def repeated_mono_pre_branch(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        if pre is not None:
            if self.use_dsa:
                self.indexer(q)

    def references_forbidden_meta_name(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return vars

    def imports_forbidden_builtins(self):
        import builtins as b

        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return b

    def post_branch_helper_calls_with_self(self, helper):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        helper(self, q)
        return helper(ctx=self)

    def reads_self_mono_pre_attr(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return self._mono_pre

    def references_mono_pre_literal(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return "_mono_pre"

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(post_branch_guarded_indexer) is False
    assert guard(repeated_mono_pre_branch) is False
    assert guard(references_forbidden_meta_name) is False
    assert guard(imports_forbidden_builtins) is False
    assert guard(reads_self_mono_pre_attr) is False
    assert guard(references_mono_pre_literal) is False
    assert guard(post_branch_helper_calls_with_self) is True


def test_fn_guards_mono_pre_non_dsa_pre_dict_mutation():
    """Rejects aliasing or mutating the tracked _mono_pre dict while permitting
    read-only key lookups and pre.get(...) checks."""

    def mutates_pre_dict_with_clear(self):
        pre = self.__dict__.get("_mono_pre")
        pre.clear()
        if pre is not None:
            return pre["q"]

    def mutates_pre_dict_subscript(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            del pre["q"]
            return pre["q"]

    def mutates_pre_dict_store(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            pre["q"] = None
            return pre["q"]

    def aliases_pre_dict_to_clear(self):
        pre = self.__dict__.get("_mono_pre")
        alias = pre
        alias.clear()
        if pre is not None:
            return pre["q"]

    def unbound_dict_pop_on_pre(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            dict.pop(pre, "q")
            return pre["q"]

    def read_only_pre_get_is_allowed(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            q = pre["q"]
        return pre.get("q_nope_out") if pre is not None else q

    def escapes_pre_get_bound_method_assign(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            getter = pre.get
            return getter("q")

    def escapes_pre_get_bound_method_return(self):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return pre.get

    def escapes_pre_get_bound_method_arg(self, helper):
        pre = self.__dict__.get("_mono_pre")
        if pre is not None:
            return helper(pre.get)

    guard = mla_guard.fn_guards_mono_pre_non_dsa
    assert guard(mutates_pre_dict_with_clear) is False
    assert guard(mutates_pre_dict_subscript) is False
    assert guard(mutates_pre_dict_store) is False
    assert guard(aliases_pre_dict_to_clear) is False
    assert guard(unbound_dict_pop_on_pre) is False
    assert guard(read_only_pre_get_is_allowed) is True
    assert guard(escapes_pre_get_bound_method_assign) is False
    assert guard(escapes_pre_get_bound_method_return) is False
    assert guard(escapes_pre_get_bound_method_arg) is False


def test_agree_mla_across_ranks_drops_mla_on_disagreement(monkeypatch, caplog):
    """When TP ranks disagree on a layer's MLA eligibility, every rank drops MLA
    for that layer so all ranks route identically."""
    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    def fake_all_gather(out, local, group=None):
        out[0] = dict(local)
        # Rank 1 disagrees on layer 4 (False) while agreeing on layer 8 (True).
        out[1] = {4: False, 8: True}

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather)
    packed_layers = {
        4: k3._Layer(i=4, key="k4", module=None, mla=("key4", {})),
        8: k3._Layer(i=8, key="k8", module=None, mla=("key8", {})),
    }
    with caplog.at_level(logging.INFO):
        k3._agree_mla_across_ranks(
            packed_layers=packed_layers, group="cpu_group", tp_size=2
        )
    assert packed_layers[4].mla is None
    assert packed_layers[8].mla == ("key8", {})
    assert "layer 4: TP ranks disagreed" in caplog.text

    # Rank 0 still logs disagreement even when rank 0 locally rejected MLA.
    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, local, group=None: (
            out.__setitem__(0, dict(local)) or out.__setitem__(1, {4: True})
        ),
    )
    rank0_rejected = {4: k3._Layer(i=4, key="k4", module=None, mla=None)}
    caplog.clear()
    with caplog.at_level(logging.INFO):
        k3._agree_mla_across_ranks(
            packed_layers=rank0_rejected, group="cpu_group", tp_size=2
        )
    assert rank0_rejected[4].mla is None
    assert "layer 4: TP ranks disagreed" in caplog.text

    caplog.clear()
    summary_layers = {
        4: k3._Layer(
            i=4, key="k4", module=None, mla=(SimpleNamespace(has_indexer=False), {})
        ),
        8: k3._Layer(
            i=8, key="k8", module=None, mla=(SimpleNamespace(has_indexer=True), {})
        ),
    }
    with caplog.at_level(logging.INFO):
        k3._log_mla_front_summary(summary_layers)
        k3._log_mla_front_summary(summary_layers)
    summary_logs = [
        r
        for r in caplog.records
        if "MLA front built for 2 layer(s) (1 non-DSA)" in r.message
    ]
    assert len(summary_logs) == 1


def test_mono_pre_skip_logs_once_on_rank_zero(monkeypatch, caplog):
    class _StubAttn:
        forward_absorb_rocm_prepare = _unguarded_mla_prepare

    # Uninitialized distributed logs once across repeated calls.
    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with caplog.at_level(logging.INFO):
        assert mla_guard.mono_pre_supports_non_dsa(_StubAttn()) is False
        assert mla_guard.mono_pre_supports_non_dsa(_StubAttn()) is False
    assert len([r for r in caplog.records if "sglang#53130" in r.message]) == 1

    # Initialized rank 0 logs once across repeated calls.
    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert mla_guard.mono_pre_supports_non_dsa(_StubAttn()) is False
        assert mla_guard.mono_pre_supports_non_dsa(_StubAttn()) is False
    assert len([r for r in caplog.records if "sglang#53130" in r.message]) == 1

    # Non-zero ranks suppress duplicate startup logs.
    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert mla_guard.mono_pre_supports_non_dsa(_StubAttn()) is False
    assert not [r for r in caplog.records if "sglang#53130" in r.message]

    # Unhashable prepare callables decline and log once without TypeError.
    class _UnhashablePrepare:
        __hash__ = None

        def __call__(self):
            return None

    monkeypatch.setattr(mla_guard, "_MLA_SKIP_LOGGED", set())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        attn = SimpleNamespace(forward_absorb_rocm_prepare=_UnhashablePrepare())
        assert mla_guard.mono_pre_supports_non_dsa(attn) is False
        assert mla_guard.mono_pre_supports_non_dsa(attn) is False
    assert len([r for r in caplog.records if "sglang#53130" in r.message]) == 1
