# SPDX-License-Identifier: Apache-2.0
"""Derived-property, negative-branch, and GPU parity tests for wide ``dsa_pre``."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k31 import wide
from sgl_amd_mono.kimi_k31.gfx950 import dsa_pre as dpre


def _fake_dsa_layer(
    *,
    dcp_size: int | None = 1,
    qrep: bool | None = False,
    qn: bool = True,
    bad_bias: bool = False,
):
    def lin(out_f, in_f, bias=None):
        return SimpleNamespace(
            weight=torch.zeros(out_f, in_f, dtype=torch.bfloat16),
            bias=bias,
        )

    idx = SimpleNamespace(
        wk=lin(dpre.IK, dpre.H),
        weights_proj=lin(dpre.IW, dpre.H),
        wq_b=lin(dpre.IQ, dpre.QL),
    )
    attn = SimpleNamespace(
        fused_qkv_a_proj_with_mqa=lin(
            dpre.LATW, dpre.H, bias=torch.zeros(dpre.LATW) if bad_bias else None
        ),
        g_proj=lin(dpre.GATE, dpre.H),
        q_b_proj=lin(dpre.QB, dpre.QL),
        q_a_layernorm=SimpleNamespace(
            weight=torch.ones(dpre.QL, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        kv_a_layernorm=SimpleNamespace(
            weight=torch.ones(dpre.KV, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
        indexer=idx,
        w_kc=(
            torch.zeros(dpre.NHQ, dpre.QN, dpre.KV, dtype=torch.bfloat16)
            if qn
            else None
        ),
        w_scale=1.0,
        dcp_size=dcp_size,
    )
    if qrep is not None:
        attn._dcp_q_replicated = lambda: qrep
    return SimpleNamespace(self_attn=attn)


def _set_dcp_replicate_q_proj(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: SimpleNamespace(dcp_replicate_q_proj=enabled),
    )


def test_dsa_pre_off_when_dcp_replicates_q_before_its_buffers_exist(
    monkeypatch,
) -> None:
    """``_dcp_q_replicated()`` still reads False when the wide runner is built, so the
    setting alone must keep ``dsa_pre`` off."""
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", raising=False)
    _set_dcp_replicate_q_proj(monkeypatch, True)
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=8, qrep=False)) is None
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=8, qrep=None)) is None
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=1, qrep=None)) is not None


def test_dsa_pre_eligibility_gates(monkeypatch) -> None:
    """Negative-branch contract: DCP fail-closed, biased projections, and env bools."""
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", raising=False)
    _set_dcp_replicate_q_proj(monkeypatch, False)
    ok = wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=1, qrep=None))
    assert ok is not None
    w, q_eps, kv_eps, qn = ok
    assert q_eps == 1e-6 and kv_eps == 1e-6 and qn is True
    assert tuple(w["w_kc"].shape) == (dpre.NHQ * dpre.KV, dpre.QN)

    # DCP8 allowed only when _dcp_q_replicated explicitly returns False (fail closed otherwise)
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=8, qrep=False)) is not None
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=8, qrep=True)) is None
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=8, qrep=None)) is None
    assert wide._dsa_pre_weights(_fake_dsa_layer(dcp_size=None, qrep=None)) is None
    assert wide._dsa_pre_weights(_fake_dsa_layer(bad_bias=True)) is None

    no_qn = wide._dsa_pre_weights(_fake_dsa_layer(qn=False))
    assert no_qn is not None and no_qn[3] is False and no_qn[0]["w_kc"] is None

    for truthy in ("1", "true", "YES", "on"):
        monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", truthy)
        assert wide._dsa_pre_weights(_fake_dsa_layer()) is not None
    for falsy in ("0", "false", "NO", "off"):
        monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", falsy)
        assert wide._dsa_pre_weights(_fake_dsa_layer()) is None


def test_dsa_pre_scratch_monotone_for_partial_buckets() -> None:
    """Derived property: bucket scratch accommodates every partial row count rows <= b."""
    for L in wide.SUPPORTED_L:
        for b in wide.buckets(L):
            s1_b, s2_b = dpre.scratch_shape(b)
            for rows in range(L, b + 1, L):
                s1_r, s2_r = dpre.scratch_shape(rows)
                assert s1_r <= s1_b and s2_r <= s2_b, (L, b, rows)


def _is_gfx950() -> bool:
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        return False
    return "gfx950" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")


@pytest.mark.skipif(not _is_gfx950(), reason="requires MI355X gfx950")
@pytest.mark.parametrize(
    "bucket,rows",
    [(16, 16), (24, 24), (24, 16), (48, 48), (64, 64), (80, 72)],
)
def test_dsa_pre_gpu_parity_and_inactive_row_isolation(bucket: int, rows: int) -> None:
    """Derived property: dsa_pre matches PyTorch across masked M tiles and leaves inactive rows untouched."""
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    x = torch.randn(rows, dpre.H, dtype=torch.bfloat16, device=dev) * 0.1
    w_qkv = torch.randn(dpre.LATW, dpre.H, dtype=torch.bfloat16, device=dev) * 0.02
    w_g = torch.randn(dpre.GATE, dpre.H, dtype=torch.bfloat16, device=dev) * 0.02
    w_k = torch.randn(dpre.IK, dpre.H, dtype=torch.bfloat16, device=dev) * 0.02
    w_p = torch.randn(dpre.IW, dpre.H, dtype=torch.bfloat16, device=dev) * 0.02
    w_qb = torch.randn(dpre.QB, dpre.QL, dtype=torch.bfloat16, device=dev) * 0.02
    w_iq = torch.randn(dpre.IQ, dpre.QL, dtype=torch.bfloat16, device=dev) * 0.02
    q_nw = torch.randn(dpre.QL, dtype=torch.bfloat16, device=dev)
    kv_nw = torch.randn(dpre.KV, dtype=torch.bfloat16, device=dev)
    w_kc_orig = (
        torch.randn(dpre.NHQ, dpre.QN, dpre.KV, dtype=torch.bfloat16, device=dev) * 0.02
    )
    w_kc = w_kc_orig.transpose(1, 2).contiguous().view(dpre.NHQ * dpre.KV, dpre.QN)

    bufs = dpre.alloc_buffers(bucket, dev, qn=True)
    sentinel = torch.tensor(123.0, dtype=torch.bfloat16, device=dev)
    out_keys = (
        "q",
        "latent",
        "k_nope",
        "q_lora",
        "gate",
        "idx_q",
        "idx_k",
        "idx_w",
        "qn",
    )
    for name in out_keys:
        bufs[name].fill_(sentinel)

    dpre.launch_dsa_pre(
        x,
        w_qkv=w_qkv,
        w_g=w_g,
        w_k=w_k,
        w_p=w_p,
        w_qb=w_qb,
        w_iq=w_iq,
        q_nw=q_nw,
        kv_nw=kv_nw,
        w_kc=w_kc,
        bufs=bufs,
    )
    torch.cuda.synchronize()

    qkv = x @ w_qkv.T
    q_raw = qkv[:, : dpre.QL].float()
    q_lora = (
        (q_raw * torch.rsqrt((q_raw * q_raw).mean(-1, keepdim=True) + 1e-6))
        * q_nw.float()
    ).to(torch.bfloat16)
    kv_raw = qkv[:, dpre.QL : dpre.QL + dpre.KV].float()
    k_nope = (
        (kv_raw * torch.rsqrt((kv_raw * kv_raw).mean(-1, keepdim=True) + 1e-6))
        * kv_nw.float()
    ).to(torch.bfloat16)
    q = q_lora @ w_qb.T
    qn = (
        torch.bmm(
            q.view(rows, dpre.NHQ, dpre.QHD)[:, :, : dpre.QN].transpose(0, 1), w_kc_orig
        )
        .transpose(0, 1)
        .contiguous()
    )
    refs = {
        "q": q,
        "latent": qkv[:, dpre.QL :],
        "k_nope": k_nope,
        "q_lora": q_lora,
        "gate": x @ w_g.T,
        "idx_q": q_lora @ w_iq.T,
        "idx_k": x @ w_k.T,
        "idx_w": x @ w_p.T,
        "qn": qn,
    }
    for name, ref in refs.items():
        got = bufs[name][:rows].float().flatten()
        exp = ref.float().flatten()
        cos = torch.nn.functional.cosine_similarity(
            got.unsqueeze(0), exp.unsqueeze(0)
        ).item()
        rel = (got - exp).norm().item() / (exp.norm().item() + 1e-12)
        assert cos > 0.99999 and rel < 0.002, (name, cos, rel)
        if rows < bucket:
            assert torch.equal(
                bufs[name][rows:], torch.full_like(bufs[name][rows:], sentinel)
            ), (
                name,
                rows,
                bucket,
            )


def test_dsa_pre_dcp_none_and_invalid_env_and_spec_key(monkeypatch) -> None:
    """Bug regressions: DCP8 callable returning None fails closed; invalid env raises;
    specialization_key separates m=8 from m=16 (Triton %16 specialization)."""
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", "1")
    _set_dcp_replicate_q_proj(monkeypatch, False)
    layer = _fake_dsa_layer(dcp_size=8, qrep=False)
    layer.self_attn._dcp_q_replicated = lambda: None
    assert wide._dsa_pre_weights(layer) is None

    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", "invalid_bool")
    with pytest.raises(ValueError, match="SGLANG_AMD_MONO_K31_WIDE_DSA_PRE"):
        wide._dsa_pre_weights(_fake_dsa_layer())
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", "")
    assert wide._dsa_pre_weights(_fake_dsa_layer()) is not None
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_DSA_PRE", raising=False)

    assert dpre.specialization_key(8, q_eps=1e-6, kv_eps=1e-6, qn=True) != (
        dpre.specialization_key(16, q_eps=1e-6, kv_eps=1e-6, qn=True)
    )


def test_dsa_step_enabled_mono_pre_handoff_and_cleanup(monkeypatch) -> None:
    """Critical-path bookkeeping: _dsa_step populates attn/indexer _mono_pre with exact
    sliced tensors (including q_nope_out=None) and always cleans up on success and failure."""
    import sys

    b, rows = 24, 16
    pbuf = {
        "q": torch.arange(b * dpre.QB, dtype=torch.bfloat16).view(b, dpre.QB),
        "latent": torch.ones(b, dpre.KV + dpre.ROPE, dtype=torch.bfloat16),
        "k_nope": torch.full((b, dpre.KV), 2.0, dtype=torch.bfloat16),
        "q_lora": torch.full((b, dpre.QL), 3.0, dtype=torch.bfloat16),
        "gate": torch.full((b, dpre.GATE), 4.0, dtype=torch.bfloat16),
        "idx_q": torch.full((b, dpre.IQ), 5.0, dtype=torch.bfloat16),
        "idx_k": torch.full((b, dpre.IK), 6.0, dtype=torch.bfloat16),
        "idx_w": torch.full((b, dpre.IW), 7.0, dtype=torch.bfloat16),
        "qn": torch.full((b, dpre.NHQ, dpre.KV), 8.0, dtype=torch.bfloat16),
    }
    attn = SimpleNamespace(indexer=SimpleNamespace())
    layer = SimpleNamespace(
        attn_boundary=SimpleNamespace(prepare=lambda h, fb, capture_gathered=None: h),
        self_attn=attn,
    )
    prefix = torch.zeros(b, wide.H, dtype=torch.bfloat16)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.layer_boundary.residual.batch",
        SimpleNamespace(written_residual=lambda fb: prefix[:fb]),
    )
    monkeypatch.setattr(dpre, "launch_dsa_pre", lambda *args, **kwargs: None)
    monkeypatch.setattr(wide, "_routed", lambda *args, **kwargs: None)
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.kernels.tensor_shim",
        SimpleNamespace(_run_compiled=lambda fn, *args: None),
    )

    w = object.__new__(wide.Wide)
    w.slots_dsa = {3: 0}
    w._build_dsa_launch = lambda pk_, b_, cfg_: None
    w._dsa_launch_args = lambda *args: ()
    bufs = dict(
        cfg=None,
        dsa_pre=pbuf,
        lat=torch.zeros(b, 1),
        logits=torch.zeros(b, 1),
        ids=torch.zeros(b, 1),
        w=torch.zeros(b, 1),
        lat_p=[torch.zeros(b, 1), torch.zeros(b, 1)],
        sortv=None,
    )

    seen = {}

    def fake_pre_o_proj(layer_, x_, positions_, fb_, zero_allocator_):
        seen["attn"] = dict(layer_.self_attn.__dict__["_mono_pre"])
        seen["idx"] = dict(layer_.self_attn.indexer.__dict__["_mono_pre"])
        return torch.zeros(x_.shape[0], wide.KO, dtype=torch.bfloat16)

    monkeypatch.setattr(wide, "_pre_o_proj", fake_pre_o_proj)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: None)
    pk = SimpleNamespace(
        i=3,
        layer=layer,
        moe=SimpleNamespace(),
        pre_w={},
        q_eps=1e-6,
        kv_eps=1e-6,
        pre_qn=True,
    )
    assert w._dsa_step(pk, prefix[:rows], None, rows, None, b, bufs, rows, ping=0) == 1
    assert seen["attn"]["q"].data_ptr() == pbuf["q"].data_ptr()
    assert seen["attn"]["q"].shape == (rows, dpre.QB)
    assert seen["attn"]["q_nope_out"].shape == (rows, dpre.NHQ, dpre.KV)
    assert seen["idx"]["q"].shape == (rows, dpre.IQ)
    assert seen["idx"]["k"].shape == (rows, dpre.IK)
    assert seen["idx"]["w"].shape == (rows, dpre.IW)
    assert "_mono_pre" not in attn.__dict__ and "_mono_pre" not in attn.indexer.__dict__

    # Verify q_nope_out=None when pre_qn=False
    pk.pre_qn = False
    w._dsa_step(pk, prefix[:rows], None, rows, None, b, bufs, rows, ping=0)
    assert seen["attn"]["q_nope_out"] is None
    assert "_mono_pre" not in attn.__dict__ and "_mono_pre" not in attn.indexer.__dict__

    # Verify cleanup on exception inside _pre_o_proj
    def boom(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(wide, "_pre_o_proj", boom)
    with pytest.raises(RuntimeError, match="injected"):
        w._dsa_step(pk, prefix[:rows], None, rows, None, b, bufs, rows, ping=0)
    assert "_mono_pre" not in attn.__dict__ and "_mono_pre" not in attn.indexer.__dict__


def test_dsa_pre_weights_dcp8_attribute_fallback_when_method_absent(
    monkeypatch,
) -> None:
    """When _dcp_q_replicated is absent, fall back to qrep attributes and fail closed."""
    from sgl_amd_mono.kimi_k31 import wide

    _set_dcp_replicate_q_proj(monkeypatch, False)
    layer = _fake_dsa_layer(dcp_size=8, qrep=False)
    delattr(layer.self_attn, "_dcp_q_replicated")
    assert wide._dsa_pre_weights(layer) is None

    layer.self_attn.use_deep_gemm_bmm = False
    layer.self_attn.w_kc_qrep = None
    layer.self_attn.q_b_proj_qrep_weight = None
    got = wide._dsa_pre_weights(layer)
    assert got is not None and got[3] is True

    layer.self_attn.w_kc_qrep = torch.empty(1)
    layer.self_attn.q_b_proj_qrep_weight = torch.empty(1)
    assert wide._dsa_pre_weights(layer) is None
