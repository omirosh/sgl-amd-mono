"""The cross-layer launch (``gfx950/t1/cross_layer_groups.py``: a layer's ``post`` and the next layer's ``pre`` in one
launch) through its host (``cross_layer_host.build``), as ``test_deepseek_v4_span_stack.py`` holds the other spans: every variant
built, prepared on layer states by SGLang's names (the served shapes and dtypes, values zero) and run on a step's
inputs with the launch replaced by a recorder. What is held: the launch's groups and their places, the family's one
layout over its four variants, every kernel parameter bound -- the next layer's half to the next layer's tensors
only --, the cross-layer hand-off's four tensors one parameter each, the outputs the glue reads. No GPU, nothing
compiled. Skipped without FlyDSL."""

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v4 import layer_launch as ll  # noqa: E402
from sgl_amd_mono.deepseek_v4 import span_host as SH  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t1 import cross_layer_groups as XL  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t1 import cross_layer_host  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t1 import layer_host  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t1 import post_ffn as PF  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA  # noqa: E402

H, HC, S = 7168, 4, 7
# the family runtime's own arguments of a launch
RUNTIME_ARGS = tuple(name for name, _ in LA.RUNTIME_PARAMS)
F8, BF, F32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
I32, I64, U8 = torch.int32, torch.int64, torch.uint8
VARIANTS = [(h, r) for r in (128, 4) for h in (False, True)]
POST_OUTS = {"ffn_out", "B.residual", "B.post", "B.comb"}
NEXT_OUTS = {
    "next.A.residual",
    "next.A.x",
    "next.A.post",
    "next.A.comb",
    "next.q_out",
    "next.q_rope",
}
NEXT_CSA_OUTS = {"next.idx.q_fp4", "next.idx.q_scale", "next.idx.weights"}


def z(*shape, dtype=F32):
    return torch.zeros(*shape, dtype=dtype)


def layer_state(ratio):
    """A layer as ``layer_launch.layer_state`` gives it (the served V4-Pro on a TP8 rank)."""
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


def pre_step(r):
    """``step_inputs`` of a layer of compress ratio ``r``: its plans, slots and pools."""
    uni = NS(c4_out_loc=z(S, dtype=I64), c128_out_loc=z(S, dtype=I64))
    pos = torch.arange(S, dtype=I64)
    ins = {"metadata": NS(), "swa_loc": z(S, dtype=I32), "swa_pages": 1206, f"plan_w.c{r}": z(S, 8, dtype=U8),
           f"plan_c.c{r}": z(S, 16, dtype=U8), f"out_loc.c{r}": getattr(uni, f"c{r}_out_loc"), "positions": pos}  # fmt: skip
    pools = {"pool:unified_kv": z(4096, 512, dtype=U8), "pool:unified_kv_rope": z(4096, 64, dtype=BF),
             "pool:attn_state": z(1024, 1024 if r == 128 else 2048)}  # fmt: skip
    if r == 4:
        ins.update({"idx.k_pos": z(S, dtype=I64), "idx.k_slot": z(S, dtype=I64)})
        pools.update({"pool:indexer_state": z(1024, 512), "pool:index_k_payload": z(64, 1, 4, 64, 16, dtype=U8),
                      "pool:index_k_scale": z(64, 1, 4, 64, dtype=U8)})  # fmt: skip
    return ins, pools


def post_step():
    return {"xq": z(S, 16 * 512, dtype=F8), "xs": z(S, 64, dtype=U8), "wo_a.kwargs": {}, "A.residual": z(S, HC, H, dtype=BF),
            "A.post": z(S, HC), "A.comb": z(S, HC, HC), "in.input_ids": z(S, dtype=I64), "positions": torch.arange(S, dtype=I64)}  # fmt: skip


def xkey(hash_route, next_ratio, ratio=128, **more):
    """The glue's key of the launch: ``layer_launch.SpanKey`` where it has the fields, else the same attributes."""
    kw = dict(
        batch=1,
        preset="post",
        ratio=ratio,
        hash_route=hash_route,
        next_pre=True,
        next_ratio=next_ratio,
    )
    kw.update(more)
    try:
        return ll.SpanKey(**kw)
    except TypeError:
        base = {
            f.name: getattr(
                ll.SpanKey(batch=1, preset="post", ratio=ratio, hash_route=hash_route),
                f.name,
            )
            for f in dataclasses.fields(ll.SpanKey)
        }
        return NS(**{**base, **kw})


def key_fields(k) -> dict:
    return (
        {f.name: getattr(k, f.name) for f in dataclasses.fields(k)}
        if dataclasses.is_dataclass(k)
        else dict(vars(k))
    )


class Recorder:
    def __init__(self, built):
        self._b, self.values = built, None

    def __getattr__(self, n):
        return getattr(self._b, n)

    def __call__(self, values, stream=None):
        self.values = dict(values)


def launch(host, hash_route, next_ratio, drop=(), drop_meta=False):
    """prepare + run with the launch recorded: (values by kernel parameter, the outputs, what was handed in)."""
    state, nstate = layer_state(128), layer_state(next_ratio)
    full = dict(state)
    full.update({"next." + n: t for n, t in nstate.items()})
    meta = {
        "layer": 5,
        "rank": 0,
        "ratio": 128,
        "hash_route": hash_route,
        "first": False,
    }
    if not drop_meta:
        meta["next"] = {
            "layer": 6,
            "rank": 0,
            "ratio": next_ratio,
            "hash_route": False,
            "first": False,
        }
    ins = post_step()
    nins, npools = pre_step(next_ratio)
    ins.update({"next." + k: v for k, v in nins.items()})
    pools = {"next." + k: v for k, v in npools.items()}
    for name in drop:
        for d in (full, ins, pools):
            d.pop(name, None)
    handle = host.prepare(full, meta)
    host.state = NS(
        runtime_args=lambda: {k: 1000 + i for i, k in enumerate(RUNTIME_ARGS)},
        errors=lambda: [0, 0, 0],
    )
    real = host.built
    host.built = rec = Recorder(real)
    try:
        outs = host.run("post", handle, ins, pools)
    finally:
        host.built = real
        host.state = None
    return (
        rec.values,
        outs,
        {"state": full, "ins": ins, "pools": pools, "handle": handle},
    )


@pytest.fixture(scope="module")
def hosts():
    SH.reset()
    return {(h, r): layer_host.build(xkey(h, r)) for h, r in VARIANTS}


def test_the_template_says_it_builds_the_launch():
    assert layer_host.NEXT_PRE is True


def test_the_template_says_every_launch_carries_the_variant_check(hosts):
    """What the glue reads before it serves the form, and what it stands for: the check's group in every plan."""
    for host in hosts.values():
        assert [g.name for g in host.built.plan.groups].count(XL.VARIANT) == 1


@pytest.mark.parametrize("variant", VARIANTS)
def test_groups_and_places(hosts, variant):
    h, r = variant
    host = hosts[variant]
    plan = host.built.plan
    by = {g.name: g for g in plan.groups}
    names = [g.name for g in plan.groups]
    post = ["woa", "wob", "router", "ug", "down"]
    pre = (
        ["n_fronta", "n_compp", "n_compt", "n_frontb"]
        if r == 128
        else ["n_fronta", "n_frontb", "n_compp", "n_compt", "n_frontc"]
    )
    assert names == post + ["variant"] + pre
    assert host.family == (XL.CROSS_SPAN, 1, False) and host.span == (60, 135)
    assert all(60 <= g.order <= 139 for g in plan.groups)
    # this layer's groups where post@1 has them; every group of the next layer on down's base: one CTA a task index
    # through the next layer's groups
    assert [plan.base[n] for n in ("woa", "wob", "router", "ug", "down")] == [
        0,
        0,
        231,
        150,
        150,
    ]
    assert {plan.base[n] for n in pre} == {plan.base["down"]}
    # the down + boundary A group: 224 tiles + 7 row tasks; the front waits for A.x on the row tasks
    assert by["down"].n_cta == PF.DOWN_TASKS + S and by["down"].resident
    for name in ("n_fronta", "n_compp"):
        nd = {n.src: n for n in by[name].needs}["down"]
        assert all(
            LA.need_range(nd, u, by["down"].n_cta) == (PF.DOWN_TASKS, PF.DOWN_TASKS + S)
            for u in range(256)
        )
    # the variant check: one task on a CTA without a down task
    assert by["variant"].n_cta == 1 and plan.cta_of("variant", 0) not in {
        plan.cta_of("down", u) for u in range(PF.DOWN_TASKS + S)
    }
    params = [p[0] for p in plan.params]
    assert (
        "down_out" in params and "ffn_out" not in params and params.count("n_ax") == 1
    )
    # the two layers' boundary A tensors under different parameters
    assert {"ares", "apost", "acomb", "n_ares", "n_apost", "n_acomb", "n_ax"} <= set(
        params
    )
    assert LA.check(plan) == []
    assert LA.implied_needs(plan) == {"n_compp": ("down",)}


def test_one_layout_for_the_family(hosts):
    plans = {v: hosts[v].built.plan for v in VARIANTS}
    for v, p in plans.items():
        assert LA.check(p, family_plans=[q for w, q in plans.items() if w != v]) == []
        karg = 0
        for _, ty, _, _ in p.params:
            size = 8 if ty == "ptr" else 4
            karg = -(-karg // size) * size + size
        assert karg <= LA.KARG_LIMIT and p.lds["total_est"] <= LA.LDS_LIMIT
    for attr in ("scratch_bytes", "peer_half"):
        assert len({getattr(p, attr) for p in plans.values()}) == 1
    places = {}
    for p in plans.values():
        for n, w in p.marks.items():
            if w is not None:
                places.setdefault(("mark", n), set()).add(w)
        for n, v in p.scratch.items():
            places.setdefault(("region", n), set()).add(tuple(v))
        for n, v in p.peers.items():
            places.setdefault(("peer", n), set()).add(v)
    assert all(len(v) == 1 for v in places.values()), {
        k: v for k, v in places.items() if len(v) > 1
    }
    assert set(next(iter(plans.values())).peers) == {"wob", "down", "variant"}
    # two span keys that differ in this layer's compress ratio only are one kernel
    assert layer_host.build(xkey(False, 4, ratio=4)).built is hosts[(False, 4)].built


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_parameter_bound(hosts, variant):
    h, r = variant
    host = hosts[variant]
    values, outs, given = launch(host, h, r)
    assert set(values) == set(host.built.params)
    assert POST_OUTS | NEXT_OUTS | (NEXT_CSA_OUTS if r == 4 else set()) <= set(outs)
    ptr = lambda t: t.data_ptr()  # noqa: E731
    state, ins, pools, handle = (
        given["state"],
        given["ins"],
        given["pools"],
        given["handle"],
    )
    # the hand-off: the launch's own output tensors
    assert values["down_out"] == ptr(outs["ffn_out"]) and values["bres"] == ptr(
        outs["B.residual"]
    )
    assert values["bpost"] == ptr(outs["B.post"]) and values["bcomb"] == ptr(
        outs["B.comb"]
    )
    # this layer's half: this layer's tensors
    assert values["ares"] == ptr(ins["A.residual"]) and values["xq"] == ptr(ins["xq"])
    assert values["woa_w"] == ptr(state["self_attn.wo_a.weight"]) and values[
        "ug_w13"
    ] == ptr(state["mlp.experts.w13_weight"])
    assert values["wob_hc_fn"] == ptr(state["hc_ffn_fn"])
    # the next layer's half: the next layer's weights, plans, slots and pools -- none of this layer's
    assert (
        values["down_hc_fn"]
        == ptr(state["next.hc_attn_fn"])
        != ptr(state["hc_attn_fn"])
    )
    assert (
        values["n_fronta_w1"]
        == ptr(state["next.self_attn.wqkv_a.weight"])
        != ptr(state["self_attn.wqkv_a.weight"])
    )
    assert values["n_frontb_w2"] == ptr(state["next.self_attn.wq_b.weight"])
    assert values["n_kv_pool"] == ptr(pools["next.pool:unified_kv"]) and values[
        "n_kv_rope_pool"
    ] == ptr(pools["next.pool:unified_kv_rope"])
    assert values["n_compt_st0"] == ptr(pools["next.pool:attn_state"])
    assert values["n_compt_planw"] == ptr(ins[f"next.plan_w.c{r}"]) and values[
        "n_compt_planc"
    ] == ptr(ins[f"next.plan_c.c{r}"])
    assert values["n_compt_oloc"] == ptr(ins[f"next.out_loc.c{r}"]) and values[
        "n_frontb_loc"
    ] == ptr(ins["next.swa_loc"])
    assert values["n_positions"] == ptr(ins["next.positions"])
    assert values["n_ax"] == ptr(outs["next.A.x"]) and values["n_ares"] == ptr(
        outs["next.A.residual"]
    )
    assert values["n_apost"] == ptr(outs["next.A.post"]) and values["n_acomb"] == ptr(
        outs["next.A.comb"]
    )
    assert values["n_q_out"] == ptr(outs["next.q_out"]) and values["n_q_rope"] == ptr(
        outs["next.q_rope"]
    )
    if r == 4:
        assert values["n_compt_st1"] == ptr(pools["next.pool:indexer_state"])
        assert values["n_ik_payload"] == ptr(
            pools["next.pool:index_k_payload"]
        ) and values["n_ik_scale"] == ptr(pools["next.pool:index_k_scale"])
        assert values["n_compt_ipos"] == ptr(ins["next.idx.k_pos"]) and values[
            "n_compt_islot"
        ] == ptr(ins["next.idx.k_slot"])
        assert values["n_qfp4"] == ptr(outs["next.idx.q_fp4"]) and values[
            "n_idxw"
        ] == ptr(outs["next.idx.weights"])
    # a parameter bound to 0 is one the build never reads: an HCA build's CSA-only arguments, the unused router table
    zero = {p for p, v in values.items() if v == 0}
    allowed = {"router_bias" if h else "router_tid2eid"}
    if r == 128:
        allowed |= {"n_compp_w1", "n_compp_w2", "n_compt_iape", "n_compt_inormw", "n_compt_ipos", "n_compt_islot", "n_compt_o1",
                    "n_compt_st1", "n_idxq", "n_idxw", "n_ik_payload", "n_ik_scale", "n_qfp4", "n_qscale"}  # fmt: skip
    assert zero <= allowed, sorted(zero - allowed)
    # every tensor the next layer's binders made stays alive with the handle
    assert all(isinstance(t, torch.Tensor) for t in handle.held)


@pytest.mark.parametrize(
    "missing",
    [
        "next.swa_loc",
        "next.pool:unified_kv",
        "next.hc_attn_fn",
        "next.self_attn.wqkv_a.weight",
        "next.plan_w.c4",
    ],
)
def test_no_fallback_to_this_layers_tensors(hosts, missing):
    """A missing ``next.`` entry fails the prepare / the run: it is never taken from the entry without the prefix."""
    with pytest.raises((KeyError, ValueError, AttributeError, TypeError)):
        launch(hosts[(False, 4)], False, 4, drop=(missing,))


def test_no_meta_of_the_next_layer_fails(hosts):
    with pytest.raises(KeyError):
        launch(hosts[(False, 128)], False, 128, drop_meta=True)


@pytest.mark.parametrize(
    "bad",
    [
        dict(next_ratio=0),
        dict(next_ratio=64),
        dict(first=True),
        dict(batch=2),
    ],
)
def test_keys_the_launch_is_not_built_for(bad):
    kw = dict(hash_route=False, next_ratio=128)
    kw.update(bad)
    with pytest.raises(NotImplementedError):
        cross_layer_host.build(xkey(**kw))


def test_the_plain_post_is_untouched():
    """A span key without ``next_pre`` builds the plain post@1: its own family, down's output its own parameter."""
    host = layer_host.build(ll.SpanKey(batch=1, preset="post", ratio=128))
    params = [p[0] for p in host.built.plan.params]
    assert host.family == ((60, 109), 1, False)
    assert (
        "down_out" in params
        and "ffn_out" not in params
        and not any(p.startswith("n_") for p in params)
    )
    assert [g.name for g in host.built.plan.groups] == [
        "woa",
        "wob",
        "router",
        "ug",
        "down",
    ]
    assert host.built.plan.marks["down"] is None


# ---------------------------------------------------------------- what a key may say
def glue_key(hash_route=False, next_ratio=128, **more):
    """A key as attributes, with more of them than the glue's key has."""
    base = key_fields(xkey(hash_route, next_ratio))
    base.setdefault("next_pre", True)
    base.setdefault("next_ratio", next_ratio)
    return NS(**{**base, **more})


def test_nothing_but_the_key_chooses_the_build(monkeypatch, hosts):
    """One launch a (routing, next layer): no attribute of a key selects another build of it -- the variant check
    is always in."""
    assert layer_host.build(xkey(False, 128)).built is hosts[(False, 128)].built
    more = dict(x_sig="", x_bnd="bnda", x_neg="nowait", neg="nowait", next_a=True)
    assert cross_layer_host.build(glue_key(**more)).built is hosts[(False, 128)].built
    fields = {f.name for f in dataclasses.fields(XL.CrossKey)}
    assert fields == {"batch", "tokens", "tp", "hash_route", "next_ratio"}


def test_the_checks_negative_control_is_a_tests_build_and_a_family_of_its_own(hosts):
    """The kernel check's control (the launch without the front groups' wait for A.x) is built
    under test/, from the package's group makers: never by a key, never on the served
    family's state."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels/deepseek_v4"))
    try:
        import cross_layer_control as control
    finally:
        sys.path.pop(0)
    served = hosts[(False, 128)]
    host = control.host(xkey(False, 128))
    assert host.family != served.family and host.built is not served.built
    assert host.built.name != served.built.name and "nowait" in host.built.name
    by = {g.name: g for g in host.built.plan.groups}
    assert set(by) == {g.name for g in served.built.plan.groups}
    # the front groups do not wait for A.x there; in the served launch they do
    for name in ("n_fronta", "n_compp"):
        assert "down" not in {n.src for n in by[name].needs}
    waits = {g.name: {n.src for n in g.needs} for g in served.built.plan.groups}
    assert "down" in waits["n_fronta"] and "down" in waits["n_compp"]
