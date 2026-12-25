"""The span launches the tree assembles (the layer assembler, the group modules' groups and binders), through the
glue's own build: every span key the glue asks for at one request a step is built, prepared on a layer state
by SGLang's names (the served shapes and dtypes, values zero) and run on the step's inputs as ``LayerForward``
hands them, with the launch replaced by a recorder: every kernel parameter bound, the outputs the glue reads
after the span present. No GPU, nothing compiled. Skipped without FlyDSL; the template's package needs AITER to
import."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v4 import layer_launch as ll  # noqa: E402
from sgl_amd_mono.deepseek_v4 import span_host as SH  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA  # noqa: E402

H, HC = 7168, 4
# the family runtime's own arguments of a launch
RUNTIME_ARGS = tuple(name for name, _ in LA.RUNTIME_PARAMS)
F8, BF, F32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
I32, I64, U8 = torch.int32, torch.int64, torch.uint8


def z(*shape, dtype=F32):
    return torch.zeros(*shape, dtype=dtype)


def layer_state(ratio):
    """A layer as ``layer_state.layer_state`` gives it: the attention half's names (``attn_state``) and the
    MoE's under ``mlp.``; the shapes and dtypes of the served V4-Pro on a TP8 rank."""
    st = {
        "hc_attn_fn": z(24, HC * H), "hc_attn_scale": z(3), "hc_attn_base": z(24),
        "hc_ffn_fn": z(24, HC * H), "hc_ffn_scale": z(3), "hc_ffn_base": z(24),
        "input_layernorm.weight": z(H, dtype=BF), "post_attention_layernorm.weight": z(H, dtype=BF),
        "self_attn.wqkv_a.weight": z(2048, H, dtype=F8), "self_attn.wqkv_a.weight_scale_inv": z(16, 56),
        "self_attn.q_norm.weight": z(1536, dtype=BF), "self_attn.kv_norm.weight": z(512, dtype=BF),
        "self_attn.wq_b.weight": z(8192, 1536, dtype=F8), "self_attn.wq_b.weight_scale_inv": z(64, 12),
        "self_attn.wo_a.weight": z(2048, 4096, dtype=F8), "self_attn.wo_a.weight_scale_inv": z(2, 8, 32, dtype=U8),
        "self_attn.wo_b.weight": z(H, 2048, dtype=F8), "self_attn.wo_b.weight_scale_inv": z(56, 16),
        "self_attn.cos_cache": z(4096, 1, 1, 32, dtype=BF), "self_attn.sin_cache": z(4096, 1, 1, 32, dtype=BF),
        "self_attn.compressor.wkv_gate.weight": z(1024 if ratio == 128 else 2048, H, dtype=BF),
        "self_attn.compressor.ape": z(128 if ratio == 128 else 8, 512),
        "self_attn.compressor.norm.weight": z(512),
        "self_attn.freqs_cis": torch.polar(torch.ones(4096, 32), torch.zeros(4096, 32)),
        "self_attn.attn_sink": z(16),
        "mlp.gate.weight": z(384, H, dtype=BF), "mlp.topk.tid2eid": z(129280, 6, dtype=I32),
        "mlp.gate.e_score_correction_bias": z(384, dtype=BF),
        "mlp.experts.w13_weight": z(385, 768, 3584, dtype=U8), "mlp.experts.w2_weight": z(385, H, 192, dtype=U8),
        "mlp.experts.w13_weight_scale_inv": z(295680, 224, dtype=U8),
        "mlp.experts.w2_weight_scale_inv": z(2759680, 16, dtype=U8),
    }  # fmt: skip
    if ratio == 4:
        st.update({
            "self_attn.indexer.wq_b.weight": z(8192, 1536, dtype=F8), "self_attn.indexer.wq_b.weight_scale_inv": z(64, 12),
            "self_attn.indexer.compressor.wkv_gate.weight": z(512, H, dtype=BF),
            "self_attn.indexer.weights_proj.weight": z(64, H, dtype=BF),
            "self_attn.indexer.compressor.ape": z(8, 128), "self_attn.indexer.compressor.norm.weight": z(128),
            "self_attn.indexer.compressor.norm.fp4_weight_bf16": z(128, dtype=BF),
        })  # fmt: skip
    return st


def step(key):
    """What the glue hands a span: ``step_inputs``' metadata, plans, slots and pools, and ``LayerForward._run``'s."""
    r, S = key.ratio, key.batch * 7
    uni = NS(hca_indices=z(4096, dtype=I32), hca_indptr=z(S + 1, dtype=I32), csa_indices=z(8192, dtype=I32),
             csa_indptr=z(S + 1, dtype=I32), c4_out_loc=z(S, dtype=I64), c128_out_loc=z(S, dtype=I64))  # fmt: skip
    core = NS(unified=uni, c4_sparse_page_indices=z(S, 1024, dtype=I32), swa_topk_lengths=z(S, dtype=I32),
              c4_sparse_topk_lengths_raw=z(S, dtype=I32))  # fmt: skip
    md = NS(core_attn_metadata=core, indexer_metadata=NS(page_table=z(S, 256, dtype=I32), compressed_seq_lens=z(S, dtype=I32)),
            fp4_k_write_metadata=NS(positions=z(S, dtype=I64), slots=z(S, dtype=I64)))  # fmt: skip
    pos = torch.arange(S, dtype=I64)
    first = key.first
    ins = {
        "metadata": md, "swa_loc": z(S, dtype=I32), "swa_pages": 1206,
        f"plan_w.c{r}": z(S, 8, dtype=U8), f"plan_c.c{r}": z(S, 16, dtype=U8), f"out_loc.c{r}": getattr(uni, f"c{r}_out_loc"),
        "positions": pos, "in.positions": pos,
        "in.hidden_states": z(S, HC, H, dtype=BF) if first else z(S, H, dtype=BF),  # layer 0: the residual stream
        "in.prev_residual": None if first else z(S, HC, H, dtype=BF),
        "in.prev_post": None if first else z(S, HC), "in.prev_comb": None if first else z(S, HC, HC),
        "in.input_ids": z(S, dtype=I64),
    }  # fmt: skip
    pools = {"pool:unified_kv": z(4096, 512, dtype=U8), "pool:unified_kv_rope": z(4096, 64, dtype=BF),
             "pool:attn_state": z(1024, 1024 if r == 128 else 2048)}  # fmt: skip
    if r == 4:
        ins.update({"idx.k_pos": z(S, dtype=I64), "idx.k_slot": z(S, dtype=I64)})
        pools.update({"pool:indexer_state": z(1024, 512), "pool:index_k_payload": z(64, 1, 4, 64, 16, dtype=U8),
                      "pool:index_k_scale": z(64, 1, 4, 64, dtype=U8)})  # fmt: skip
    if key.preset == "post":
        ins.update({"xq": z(S, 16 * 512, dtype=F8), "xs": z(S, 64, dtype=U8), "wo_a.kwargs": {},
                    "A.residual": z(S, HC, H, dtype=BF), "A.post": z(S, HC), "A.comb": z(S, HC, HC)})  # fmt: skip
    return ins, pools


def keys():
    """The plain keys ``layer_launch.build`` makes: each span of a layer's form by compress ratio and routing, and
    the first layer's pre."""
    out = []
    for preset in ll.FORM:
        for ratio in (128, 4):
            for hr in (False, True):
                out.append(
                    ll.SpanKey(batch=1, preset=preset, ratio=ratio, hash_route=hr)
                )
    out.append(
        ll.SpanKey(batch=1, preset="pre", ratio=128, hash_route=True, first=True)
    )
    return out


def test_the_template_refuses_a_span_over_sglangs_segments():
    # SGLang's indexer and sparse attention run between a layer's two launches: no launch covers them
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import layer_host

    for span in ((10, 79), (10, 109)):
        key = NS(batch=1, preset="whole", ratio=4, tokens=7, tp=8, hash_route=False, first=False,
                 timeline=False, next_pre=False, span=span)  # fmt: skip
        with pytest.raises(
            NotImplementedError, match="no launch over the index segment"
        ):
            layer_host.build(key)


def expected_outs(key):
    want = set(ll.SPAN_IO[key.preset][1])
    if key.preset == "pre" and key.ratio == 4:
        want |= set(ll.PRE_CSA_OUTS)
    return want


def _name(key):
    return (
        f"{key.preset}@{key.batch}-r{key.ratio}-h{int(key.hash_route)}"
        f"{'-first' if key.first else ''}"
    )


class Recorder:
    """A built launch with its call replaced: the values it was handed."""

    def __init__(self, built):
        self._b, self.values = built, None

    def __getattr__(self, n):
        return getattr(self._b, n)

    def __call__(self, values, stream=None):
        self.values = dict(values)


@pytest.fixture(scope="module")
def built():
    """Every key built once, in one order, as ``layer_launch.build`` builds them before any attach (the
    families are made of all their variants): key -> host, or the NotImplementedError of a key not built."""
    SH.reset()
    out = {}
    for key in keys():
        try:
            out[key] = ll.host_build(key)
        except NotImplementedError as e:  # a part not in this tree (groups, a binder)
            out[key] = e
    return out


@pytest.mark.parametrize("key", keys(), ids=_name)
def test_a_span_is_built_bound_and_gives_what_the_glue_reads(built, key):
    host = built[key]
    if isinstance(host, NotImplementedError):
        pytest.skip(f"not built here: {host}"[:300])
    state = layer_state(key.ratio)
    meta = {
        "layer": 5,
        "rank": 0,
        "ratio": key.ratio,
        "hash_route": key.hash_route,
        "first": key.first,
    }
    handle = host.prepare(state, meta)
    ins, pools = step(key)
    # the glue's span host over the layer assembler: the launch replaced by a recorder
    host.state = NS(
        runtime_args=lambda: {k: 1 for k in RUNTIME_ARGS},
        errors=lambda: [0, 0, 0],
    )
    rec = Recorder(host.built)
    host.built = rec
    try:
        outs = host.run(key.preset, handle, ins, pools)
    finally:
        host.built = rec._b
    assert rec.values is not None and set(host.built.params) <= set(rec.values)
    missing = expected_outs(key) - set(outs)
    assert not missing, f"{_name(key)}: no {sorted(missing)}"


class Tripwire:
    """In the place of one tensor of a layer's state: any use of it raises."""

    def __getattr__(self, attr):
        raise AssertionError(f"used ({attr})")


def _used(host, key) -> set:
    """The tensors of a layer's state ``host``'s prepare uses: those it trips on,
    with one at a time replaced by a tripwire (a binder that reads a copy of the
    state hides its reads from the dict; none hides a use of the tensor)."""
    base, used = layer_state(key.ratio), set()
    for i, name in enumerate(sorted(base)):
        meta = {
            "layer": 100 + i,
            "rank": 0,
            "ratio": key.ratio,
            "hash_route": key.hash_route,
            "first": key.first,
        }
        try:
            host.prepare({**base, name: Tripwire()}, meta)
        except Exception:  # noqa: BLE001 (the tripwire, or what a binder makes of it)
            used.add(name)
    return used


def _table() -> dict:
    from sgl_amd_mono.deepseek_v4 import layer_state as ls

    table = {**ls.TENSORS, **ls.CSA_TENSORS, **ls.MOE_TENSORS}
    return {**table, **ls.GATE_ROUTED, **ls.HASH_ROUTED}


@pytest.mark.parametrize("key", keys(), ids=_name)
def test_a_launch_reads_no_tensor_the_guard_does_not_hold(built, key):
    """``layer_state``'s table is the layout of the tensors the launches read in
    place, and the spec builds them only for a model whose tensors are in it
    (``layout_blockers``). A tensor a launch read outside the table could be in
    another layout on a server the launches still took."""
    host = built[key]
    if isinstance(host, NotImplementedError):
        pytest.skip(f"not built here: {host}"[:300])
    used = _used(host, key)
    assert used and not used - set(_table()), sorted(used - set(_table()))


def test_the_guards_table_holds_no_tensor_no_launch_reads(built):
    hosts = {k: h for k, h in built.items() if not isinstance(h, NotImplementedError)}
    if len(hosts) != len(built):
        pytest.skip("not every span is built in this tree")
    used = set().union(*(_used(host, key) for key, host in hosts.items()))
    assert used == set(_table()), sorted(used ^ set(_table()))


def test_every_variant_of_a_family_fits_the_state_k1_makes_for_it(built):
    """What ``span_host.attach`` runs at load (a refusal stops the server): each family's state made from all
    its variants as ``FamilyState`` makes it, then every variant's plan through ``FamilyState.check``."""
    hosts = [h for h in built.values() if not isinstance(h, NotImplementedError)]
    if not hosts:
        pytest.skip("no span of the assembler is built in this tree")
    check = getattr(getattr(hosts[0].LR, "FamilyState", None), "check", None)
    if check is None:
        pytest.skip("this tree's K1 runtime has no FamilyState.check")
    refused = []
    for family, hosts in SH.FAMILIES.items():
        plans = [h.built.plan for h in hosts]
        half = max(int(getattr(p, "peer_half", 0) or 0) for p in plans)
        table = {
            g.name: p.peers[g.name]
            for p in plans
            for g in p.groups
            if getattr(g, "peer_bytes", 0)
        }
        state = NS(scratch=torch.zeros(max(max(int(p.scratch_bytes) for p in plans), 256), dtype=torch.uint8),
                   peer=object() if half else None, peer_table=table if half else {}, peer_half=half, tl=None)  # fmt: skip
        for h, p in zip(hosts, plans):
            try:
                check(state, p)
            except Exception as e:  # noqa: BLE001
                refused.append(f"{h.built.name}: {e}")
    assert not refused, refused


# ---------------------------------------------------------------------------------
# the draft's stages: the tensors its launches are handed against the draft's table
# ---------------------------------------------------------------------------------
def _draft_stage():
    """A DSpark draft stage by SGLang's names with the tensors of
    ``layer_state.DRAFT_TENSORS`` (values zero; the experts' bank left out: no stage
    function reads it, the FFN launch's ``prepare`` does, by name)."""
    from sgl_amd_mono.deepseek_v4 import layer_state as ls

    stage = NS(stage_id=0, self_attn=NS(n_local_heads=16), mlp=NS())
    stage.self_attn._local_attn_sink = lambda heads: stage.self_attn.attn_sink
    held = {}
    for name, (shape, dtype, marks) in ls.DRAFT_TENSORS.items():
        if name.startswith("mlp."):
            continue
        if dtype is None:
            dtype = BF
        elif isinstance(dtype, tuple):
            dtype = dtype[0]
        tensor = torch.zeros(tuple(d or 8 for d in shape), dtype=dtype)
        for mark, value in marks.items():
            setattr(tensor, mark, value)
        *path, last = name.split(".")
        owner = stage
        for part in path:
            if getattr(owner, part, None) is None:
                setattr(owner, part, NS())
            owner = getattr(owner, part)
        setattr(owner, last, tensor)
        held[name] = tensor
    return stage, held


def test_the_drafts_table_holds_the_tensors_its_launches_are_handed():
    """What ``draft_stage._stage_weights`` hands the boundary, the attention core and
    the tail of a stage is the draft's table less the MoE, tensor for tensor; the FFN
    launch's ``prepare`` takes the MoE's by the names the table holds."""
    from sgl_amd_mono.deepseek_v4 import layer_state as ls
    from sgl_amd_mono.deepseek_v4.gfx950 import t1
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import draft_stage

    stage, held = _draft_stage()
    assert ls._layout_differs(stage, {n: ls.DRAFT_TENSORS[n] for n in held}) == []
    bstate, w, wob = draft_stage._stage_weights(stage)
    handed = {t.data_ptr() for t in (*bstate.values(), *w.values(), *wob)}
    table = {t.data_ptr(): name for name, t in held.items()}
    assert len(table) == len(held)  # no two of the stand-in's tensors share storage
    assert handed == set(table), sorted(table[p] for p in set(table) - handed) + [
        f"{len(handed - set(table))} tensors not in the table"
    ]
    moe = {n[len("mlp.") :] for n in ls.DRAFT_TENSORS if n.startswith("mlp.")}
    names = (t1.W13, t1.W13_S, t1.W2, t1.W2_S)
    assert moe == {f"experts.{n}" for n in names} | {t1.GATE_W, t1.GATE_BIAS}
    # a tensor of another layout than the table's is not handed on: the stage keeps
    # SGLang's forward (``draft_blockers`` says so before any kernel is built)
    stage.self_attn.wkv.weight.is_shuffled = False
    (why,) = ls._layout_differs(stage, {n: ls.DRAFT_TENSORS[n] for n in held})
    assert why.startswith("self_attn.wkv.weight is float8_e4m3fn (512, 7168), not is_")
