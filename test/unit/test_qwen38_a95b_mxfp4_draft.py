"""The Qwen3.8 MTP draft spec on CPU (RFC #43949): its registry entry, the draft
steps its wrapper routes to K2 and the ones it leaves to SGLang's forward, the step
it runs (SGLang's MTP forward with K2 as the draft layer's tail) and its build keys.
The K2 launch itself runs on 8 GPUs in test/e2e/test_qwen38_a95b_mxfp4_server.py."""

import inspect
from types import SimpleNamespace

import pytest
import torch

try:
    from sglang.srt.model_executor.forward_mode import ForwardMode
except ModuleNotFoundError:  # ForwardMode in forward_batch_info.py before
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.qwen38_a95b_mxfp4 import HF_CONFIG
from sgl_amd_mono.qwen38_a95b_mxfp4 import draft as mtp
from sgl_amd_mono.qwen38_a95b_mxfp4 import spec as q38
from sgl_amd_mono.qwen38_a95b_mxfp4.gfx950 import layer as k2

D = 4  # the hidden size of the fakes


def test_the_plugin_registers_the_draft_spec():
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND,
        architectures=["Qwen3_5ForCausalLMMTP"],
        isa="gfx950",
    )
    assert found is mtp.SPEC, why
    assert mtp.SPEC.api_version == registry.MONOKERNEL_API_VERSION
    # SGLang keeps the forward of a draft whose config differs (Qwen3.5-A17B's)
    assert dict(mtp.SPEC.requires.hf_config) == HF_CONFIG
    assert mtp.SPEC.widths("gfx950") == tuple(range(1, 9))


class _Lm(torch.nn.Module):
    """Qwen3_5ForCausalLMMTP: its forward signature, records that it ran; the
    modules the step calls are torch ops on [rows, D]."""

    def __init__(self):
        super().__init__()
        self.ran = []
        self.lm_head = "lm_head"
        self.pre_fc_norm_embedding = lambda x: x * 2
        self.pre_fc_norm_hidden = lambda x: x * 3
        self.fc = lambda x: (x[:, :D] - x[:, D:], None)
        layer = SimpleNamespace(
            input_layernorm=lambda x: x + 1,
            rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10]),
        )
        self.model = SimpleNamespace(
            layers=[layer],
            start_layer=0,
            embed_tokens=lambda ids: ids.float()[:, None].expand(-1, D) + 0,
            norm=lambda out, res: (out + res, None),
        )

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        self.ran.append(forward_batch.forward_mode.name)
        return "the model's forward"

    def logits_processor(self, input_ids, h, lm_head, fb):
        return h


class UnquantizedLinearMethod:
    """SGLang's bf16 linear method, by name."""


def _fc(weight, bias=None, method=UnquantizedLinearMethod):
    """SGLang's fc: [x[:, :D] - x[:, D:]] as a weight, for ``_fc_slice``."""
    return SimpleNamespace(weight=weight, bias=bias, quant_method=method())


FC = torch.cat([torch.eye(D), -torch.eye(D)], dim=1)  # the fake fc's weight


def _step(mode, R, rows, hidden_rows=None, **changes):
    hidden = torch.arange((hidden_rows or rows) * D, dtype=torch.float32)
    fb = SimpleNamespace(
        forward_mode=ForwardMode[mode],
        batch_size=R,
        input_ids=torch.arange(rows),
        mm_input_embeds=None,
        spec_info=SimpleNamespace(hidden_states=hidden.view(-1, D)),
    )
    return SimpleNamespace(**{**vars(fb), **changes})


TAKEN = [
    ("DRAFT_EXTEND_V2", 1, 4),
    ("DRAFT_EXTEND_V2", 2, 8),
    ("DECODE", 1, 1),
    ("DECODE", 5, 5),
    ("DECODE", 8, 8),
]
NOT_TAKEN = {
    "nine requests": _step("DECODE", 9, 9),
    "three requests extend": _step("DRAFT_EXTEND_V2", 3, 12),
    "verify": _step("TARGET_VERIFY", 2, 8),
    "extend": _step("EXTEND", 2, 8),
    "idle": _step("IDLE", 0, 0),
    "mm embeddings": _step("DECODE", 2, 2, mm_input_embeds=torch.zeros(2, D)),
    "no spec info": _step("DECODE", 2, 2, spec_info=None),
    "no hidden states": _step(
        "DECODE", 2, 2, spec_info=SimpleNamespace(hidden_states=None)
    ),
}


def _draft(lm, monkeypatch, fc=None):
    """The draft of ``lm`` with K2 at 1..8 rows; its _core and _k2 record their
    inputs and return torch ops of them."""
    calls = []

    def core(layer, positions, x, fb):
        calls.append(("core", positions, x.clone()))
        return x * 5

    def tail(self, i, layer, core, residual, s, check_batch=None):
        calls.append(("k2", i, s, residual.clone(), check_batch))
        return core + 7, residual

    monkeypatch.setattr(mtp._Draft, "_core", staticmethod(core))
    monkeypatch.setattr(mtp._Draft, "_k2", tail)
    keys = {(w, True, False, False): None for w in range(1, 9)}
    draft = mtp._Draft(lm, 0, keys, {}, torch.zeros(4, dtype=torch.int32), None, fc)
    mtp._route_draft_steps(lm, draft)
    return draft, calls


def _sglang(fb):
    """Qwen3_5ForCausalLMMTP.forward on the fakes, K2 as o_proj + MoE + add."""
    e = fb.input_ids.float()[:, None].expand(-1, D) * 2
    h = fb.spec_info.hidden_states * 3
    if h.shape[0] != e.shape[0]:
        slot = h.new_zeros(e.shape)
        slot[: min(len(h), len(e))] = h[: len(e)]
        h = slot
    h = e - h
    return (h + 1) * 5 + 7 + h, h


def test_the_draft_wrapper_keeps_the_forward_signature(monkeypatch):
    lm = _Lm()
    _draft(lm, monkeypatch)
    # SGLang's graph runners choose what to pass from the forward's parameters
    assert inspect.signature(lm.forward) == inspect.signature(_Lm().forward)


@pytest.mark.parametrize("mode, R, rows", TAKEN)
@pytest.mark.parametrize("as_kwarg", [False, True], ids=["positional", "kwarg"])
def test_the_draft_wrapper_runs_k2_on_the_draft_steps(
    monkeypatch, mode, R, rows, as_kwarg
):
    lm = _Lm()
    draft, calls = _draft(lm, monkeypatch)
    fb = _step(mode, R, rows)
    pos = torch.arange(rows) + 100
    out = (
        lm.forward(input_ids=fb.input_ids, positions=pos, forward_batch=fb)
        if as_kwarg
        else lm.forward(fb.input_ids, pos, fb)
    )
    want, residual = _sglang(fb)
    assert torch.equal(out, want) and lm.ran == []
    assert [c[0] for c in calls] == ["core", "k2"]
    # the text position on the 3 mrope axes, a view: the target's Triton rope
    assert torch.equal(calls[0][1], pos.expand(3, -1)) and calls[0][1].stride(0) == 0
    # K2 at the step's rows, the fc output as the residual, eager: no check batch
    assert calls[1][1:3] == (0, rows) and torch.equal(calls[1][3], residual)
    assert calls[1][4] is None
    assert int(draft.epoch[0]) == 1 and (mode, R, rows) in draft.seen


def test_a_captured_draft_extend_puts_the_target_rows_in_a_slot(monkeypatch):
    # SGLang's captured draft extend pads the embedding rows, not the target's
    lm = _Lm()
    _draft(lm, monkeypatch)
    fb = _step("DRAFT_EXTEND_V2", 2, 8, hidden_rows=6)
    assert torch.equal(lm.forward(fb.input_ids, torch.arange(8), fb), _sglang(fb)[0])


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_the_fc_partials_of_the_ranks_sum_to_sglangs_fc(monkeypatch, tp):
    # 8 ranks of a D=4 fc: one input column a rank
    fb = _step("DRAFT_EXTEND_V2", 2, 8)
    p = SimpleNamespace(tp_size=tp)
    partials = []
    for rank in range(tp):
        p.tp_rank = rank
        w, lo, _ = mtp._fc_slice(_fc(FC), p)
        assert torch.equal(w, FC[:, lo : lo + 2 * D // tp]) and w.is_contiguous()
        lm = _Lm()
        _, calls = _draft(lm, monkeypatch, (w, lo, lambda x: partials.append(x) or x))
        lm.forward(fb.input_ids, torch.arange(8), fb)
    assert len(partials) == tp
    torch.testing.assert_close(sum(partials), _sglang(fb)[1])
    if tp == 1:  # one rank: the step is SGLang's
        assert torch.equal(calls[1][3], _sglang(fb)[1])


@pytest.mark.parametrize(
    "fc",
    [
        _fc(FC, method=type("Mxfp4LinearMethod", (), {})),
        _fc(FC, bias=torch.zeros(D)),
        _fc(FC[:, :7]),
    ],
    ids=["quantized", "bias", "indivisible"],
)
def test_an_fc_the_split_does_not_cover_stays_sglangs(fc):
    assert mtp._fc_slice(fc, SimpleNamespace(tp_rank=0, tp_size=2)) is None


def test_strided_positions_give_the_triton_rope_a_token_stride_of_1(monkeypatch):
    lm = _Lm()
    _, calls = _draft(lm, monkeypatch)
    fb, pos = _step("DECODE", 2, 2), torch.arange(4)[::2]
    lm.forward(fb.input_ids, pos, fb)
    assert calls[0][1].stride() == (0, 1) and torch.equal(calls[0][1][2], pos)


@pytest.mark.parametrize("section", [None, []], ids=["no-mrope", "empty-section"])
def test_a_draft_without_mrope_keeps_its_positions(monkeypatch, section):
    lm = _Lm()
    lm.model.layers[0].rotary_emb = SimpleNamespace(mrope_section=section)
    _, calls = _draft(lm, monkeypatch)
    fb, pos = _step("DECODE", 2, 2), torch.arange(2)
    lm.forward(fb.input_ids, pos, fb)
    assert calls[0][1] is pos


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
def test_check_mode_compares_an_eager_step(monkeypatch, capturing):
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    lm = _Lm()
    _, calls = _draft(lm, monkeypatch)
    fb = _step("DECODE", 2, 2)
    lm.forward(fb.input_ids, torch.arange(2), fb)
    assert calls[1][4] is (None if capturing else fb)


@pytest.mark.parametrize("fb", NOT_TAKEN.values(), ids=NOT_TAKEN.keys())
@pytest.mark.parametrize("as_kwarg", [False, True], ids=["positional", "kwarg"])
def test_the_draft_wrapper_runs_the_forward_it_wraps(monkeypatch, fb, as_kwarg):
    lm = _Lm()
    _, calls = _draft(lm, monkeypatch)
    out = (
        lm.forward(input_ids=fb.input_ids, positions="p", forward_batch=fb)
        if as_kwarg
        else lm.forward(fb.input_ids, "p", fb)
    )
    assert out == "the model's forward"
    assert lm.ran == [fb.forward_mode.name] and calls == []


def test_a_draft_step_with_input_embeds_runs_the_forward_it_wraps(monkeypatch):
    lm = _Lm()
    _, calls = _draft(lm, monkeypatch)
    fb = _step("DECODE", 2, 2)
    assert lm.forward(fb.input_ids, "p", fb, torch.zeros(2, D)) == "the model's forward"
    assert lm.forward(fb.input_ids, "p", fb, input_embeds=torch.zeros(2, D)) == (
        "the model's forward"
    )
    assert lm.ran == ["DECODE", "DECODE"] and calls == []


def test_the_runtimes_forward_wraps_the_draft_wrapper(monkeypatch):
    # build installs the draft wrapper, then SGLang wraps it: API v1 routes the
    # draft by the target's verify key, which never matches a draft step, so every
    # draft step reaches the draft wrapper
    try:
        from sglang.srt.kernel_plugins.amd import binding as runtime
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels import runtime

    lm = _Lm()
    draft, calls = _draft(lm, monkeypatch)
    served = frozenset(
        registry.ShapeKey("target_verify", batch_size=r, tokens_per_request=1)
        for r in range(1, 9)
    )
    kw = {"model": lm, "built": draft, "served": served, "spec": mtp.SPEC}
    # SGLang before sgl-project/sglang#45389 also takes the backend name
    if "backend" in inspect.signature(runtime._install_forward).parameters:
        kw["backend"] = sgl_amd_mono.BACKEND
    runtime._install_forward(**kw)
    for mode, R, rows in TAKEN:
        fb = _step(mode, R, rows)
        lm.forward(fb.input_ids, torch.arange(rows), fb)
    assert [c[2] for c in calls if c[0] == "k2"] == [r for *_, r in TAKEN]
    assert lm.ran == []


@pytest.mark.parametrize("fse", [False, True], ids=["fse-off", "fse-on"])
def test_the_build_keys_k2_at_one_to_eight_rows(monkeypatch, caplog, fse):
    from sglang.srt import runtime_context

    built, compiled = [], []
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(tp_rank=3, tp_size=8),
    )
    monkeypatch.setattr(q38, "_writable_flydsl_cache", lambda: None)
    monkeypatch.setattr(q38, "_guard", lambda device, s: torch.zeros(4))
    monkeypatch.setattr(q38, "_peer", lambda nbytes, p, device: "peer")
    monkeypatch.setattr(q38, "_compile_only", compiled.append)
    monkeypatch.setattr(k2, "build", lambda key: built.append(key) or key.tokens)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    lm = _Lm()
    lm.fc = _fc(FC)
    o_proj = SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
    mlp = SimpleNamespace(num_fused_shared_experts=int(fse))
    lm.model.layers[0] = SimpleNamespace(
        input_layernorm=SimpleNamespace(weight=torch.zeros(1)),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-6),
        rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10]),
        o_proj=o_proj,
        mlp=mlp,
    )
    with caplog.at_level("INFO"):
        draft = mtp._build(lm, None, SimpleNamespace(deadline_s=1.0))
    assert sorted(draft.k2_keys) == [(w, fse, False, False) for w in range(1, 9)]
    assert all(k.eps == 1e-6 and k.fault_site == 0 for k in built)
    # each rank compiles from its own share: rank 3 of 8 starts at width 4
    assert compiled[:2] == [4, 5] and sorted(compiled) == list(range(1, 9))
    assert sorted(draft.k2_scratch) == list(range(1, 9))
    assert draft.peer == "peer" and "forward" in lm.__dict__
    assert f"fused shared expert {'on' if fse else 'off'}" in caplog.text
    # rank 3 of 8: input column 3 of the fake fc
    assert torch.equal(draft.fc[0], FC[:, 3:4]) and draft.fc[1] == 3
    assert "fc split over 8 ranks" in caplog.text


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the Triton rope runs on a GPU"
)
@pytest.mark.parametrize("interleaved", [False, True], ids=["sections", "interleaved"])
def test_the_triton_rope_of_the_expanded_positions_is_the_1d_rope(interleaved):
    # the draft step's rope: SGLang's fused Triton mrope on the stride-0 view
    # against SGLang's native rope of the 1-D positions, Qwen3.8's attention head
    # (256, a quarter rotary) and one rank's heads
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    rope = MRotaryEmbedding(
        head_size=256,
        rotary_dim=64,
        max_position_embeddings=1 << 18,
        base=10_000_000,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[11, 11, 10],
        mrope_interleaved=interleaved,
    ).cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    pos = torch.randint(0, 1 << 18, (8,), device="cuda", generator=g)
    q = torch.randn(8, 8 * 256, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16, generator=g)
    rope._match_cos_sin_cache_dtype(q)
    want = rope.forward_native(pos, q.clone(), k.clone())
    got = rope.forward_triton(pos.expand(3, -1), q.clone(), k.clone())
    for w, x in zip(want, got):
        w, x = w.to(x.dtype).view(8, -1, 256), x.view(8, -1, 256)
        assert torch.equal(w[..., 64:], x[..., 64:])  # the unrotated dims
        torch.testing.assert_close(x[..., :64], w[..., :64], atol=2e-2, rtol=1e-2)
