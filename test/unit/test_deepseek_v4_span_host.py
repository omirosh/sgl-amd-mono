"""The span host (``deepseek_v4/span_host.py``) on CPU: the assembler and family runtime stood in for,
the group modules' binders by name; what a launch is handed, built and shared."""

from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

from sgl_amd_mono.deepseek_v4 import span_host as SH
from sgl_amd_mono.deepseek_v4.layer_launch import SpanKey

# the family runtime's own arguments of a launch (span_runtime.FamilyState.runtime_args)
RUNTIME_ARGS = ("epoch", "scratch", "sym", "peers", "rank", "tl")


@dataclass(frozen=True)
class BuildKey:
    batch: int = 1
    tokens: int = 7
    tp: int = 8
    ratio: int = 128
    hash_route: bool = False
    first: bool = False


class Built:
    def __init__(self, key1, span, groups):
        params = [(n, "ptr", None, n) for n in RUNTIME_ARGS]
        for g in groups:
            for a, shared in g.args:
                p = a if shared else f"{g.name}_{a}"
                if p not in [x[0] for x in params]:
                    params.append((p, "ptr", g.name, a))
        self.plan = NS(groups=groups, params=params)
        self.params = [p[0] for p in params]
        self.name = f"layer_{span[0]}_{span[1]}_r{key1.ratio}"
        self.calls = []
        self.compiled = 0
        self.sites = {6: {"group": "wob", "label": "peer sum"}}

    def __call__(self, values, stream=None):
        self.calls.append(dict(values))

    def compile_only(self):
        self.compiled += 1


class Family:
    made = []

    def __init__(self, device, plans, rank, tp, group, deadline_s, timeline):
        self.plans, self.rank = plans, rank
        self.words = [0, 0, 0]
        self.epoch = torch.zeros(4, dtype=torch.int32)
        Family.made.append(self)

    def runtime_args(self):
        return {
            "epoch": 1,
            "scratch": 2,
            "sym": 3,
            "peers": 4,
            "rank": self.rank,
            "tl": 0,
        }

    def errors(self):
        return list(self.words)


GROUPS = {
    "bnda": NS(
        name="bnda", args=(("x", False), ("hc_fn", False), ("rows", True)), peer_bytes=0
    ),
    "fronta": NS(
        name="fronta",
        args=(("w", False), ("q_out", False), ("rows", True)),
        peer_bytes=0,
    ),
    "wob": NS(name="wob", args=(("w", False), ("o", False)), peer_bytes=1024),
}


class Binder:
    def __init__(self, name):
        self.name = name

    def outputs(self, key):
        return (
            {"q_out": ("q_out", (7, 16, 512), torch.uint8)}
            if self.name == "fronta"
            else {}
        )

    def static(self, key, state, meta):
        if self.name == "bnda":
            return {"hc_fn": state["hc_attn_fn"], "rows": 7}
        if self.name == "fronta":
            return {"w": state["self_attn.wqkv_a.weight"]}
        return {"w": state["self_attn.wo_b.weight"]}

    def step(self, key, ins, pools, outs):
        if self.name == "bnda":
            return {"x": ins["in.hidden_states"]} if "in.hidden_states" in ins else {}
        if self.name == "wob":
            return {"o": ins["xq"]}
        return {}


def _host(span_groups, preset="pre", ratio=128, binders=None, batch=1):
    def build_span(key1, span, timeline=False):
        return Built(key1, span, [GROUPS[g] for g in span_groups])

    key = SpanKey(batch=batch, preset=preset, ratio=ratio)
    return SH.SpanHost(key, build_span=build_span, LA=NS(BuildKey=BuildKey), LR=NS(FamilyState=Family),
                       binders=binders if binders is not None else {g: Binder(g) for g in GROUPS})  # fmt: skip


@pytest.fixture(autouse=True)
def fresh():
    SH.reset()
    Family.made.clear()
    yield
    SH.reset()


def test_a_launch_gets_the_runtimes_the_weights_and_the_steps_tensors():
    host = _host(("bnda", "fronta"))
    host.attach(
        tp_rank=3, tp_size=8, group=None, device=torch.device("cpu"), deadline_s=20.0
    )
    state = {"hc_attn_fn": torch.ones(4), "self_attn.wqkv_a.weight": torch.ones(8)}
    h = host.prepare(state, {"layer": 5})
    x = torch.zeros(7, 16)
    outs = host.run("pre", h, {"in.hidden_states": x}, {})
    (values,) = host.built.calls
    assert values["rank"] == 3 and values["epoch"] == 1
    assert (
        values["bnda_hc_fn"] == state["hc_attn_fn"].data_ptr() and values["rows"] == 7
    )
    assert values["fronta_w"] == state["self_attn.wqkv_a.weight"].data_ptr()
    assert values["bnda_x"] == x.data_ptr()
    # the output the host allocated a layer, handed to the group and returned by name
    assert set(outs) == {"q_out"} and values["fronta_q_out"] == outs["q_out"].data_ptr()
    assert outs["q_out"] is h.outs["q_out"] and outs["q_out"].shape == (7, 16, 512)


def test_the_family_runtime_is_one_for_its_variants_made_at_the_first_attach():
    a = _host(("bnda", "fronta"), ratio=128)
    b = _host(("bnda", "fronta"), ratio=4)
    c = _host(("wob",), preset="post")
    for h in (a, b, c):
        h.attach(
            tp_rank=0,
            tp_size=8,
            group=None,
            device=torch.device("cpu"),
            deadline_s=20.0,
        )
    assert a.state is b.state and c.state is not a.state and len(Family.made) == 2
    assert Family.made[0].plans == [
        a.built.plan,
        b.built.plan,
    ]  # sized by every variant
    assert c.reduces and not a.reduces


def test_what_is_not_bound_fails_by_name():
    with pytest.raises(
        NotImplementedError, match=r"no binder for the groups \['wob'\]"
    ):
        _host(("bnda", "wob"), binders={"bnda": Binder("bnda")})
    host = _host(("bnda", "wob"))
    host.attach(
        tp_rank=0, tp_size=8, group=None, device=torch.device("cpu"), deadline_s=20.0
    )
    h = host.prepare(
        {"hc_attn_fn": torch.ones(1), "self_attn.wo_b.weight": torch.ones(1)}, {}
    )
    with pytest.raises(KeyError, match="nothing binds bnda.bnda_x"):
        host.run(
            "post", h, {"xq": torch.zeros(1)}, {}
        )  # no in.hidden_states: nothing binds bnda's x
    with pytest.raises(RuntimeError, match="before attach"):
        _host(("bnda",)).run("pre", h, {}, {})


def test_no_groups_for_the_span_is_not_built():
    def build_span(key1, span, timeline=False):
        raise LookupError(f"no groups registered for span {span}")

    with pytest.raises(NotImplementedError, match="no groups registered"):
        SH.SpanHost(
            SpanKey(batch=1, preset="pre", ratio=4),
            build_span=build_span,
            LA=NS(BuildKey=BuildKey),
            LR=NS(),
        )


def _attach(*hosts):
    for h in hosts:
        h.attach(
            tp_rank=0,
            tp_size=8,
            group=None,
            device=torch.device("cpu"),
            deadline_s=20.0,
        )


def test_each_kernel_compiles_once_without_a_launch_and_batches_do_not_share_a_family():
    a = _host(("bnda", "fronta"), ratio=128)
    b = _host(("bnda", "fronta"), ratio=128, batch=2)
    _attach(a, b)
    assert a.built.compiled == 0
    for h in (a, b, a):
        h.compile()
    assert a.built.compiled == 1 and b.built.compiled == 1 and not a.built.calls
    # a batch-2 template lays its regions out for its own variants: its own state
    assert a.family != b.family and a.state is not b.state and len(Family.made) == 2


def test_a_failed_launch_check_turns_the_family_off():
    a = _host(("wob",), preset="post", ratio=128)
    b = _host(("wob",), preset="post", ratio=4)
    _attach(a, b)
    h = a.prepare({"self_attn.wo_b.weight": torch.ones(1)}, {})
    assert a.verify(None) == [] and a.bad() is None and a.errors() == []
    # a wait ran out of time at site 6 (word 3 = 1 + the site), named by the kernels that have it
    a.state.words[0] = 7
    (err,) = a.errors()
    assert "site 6" in err and "wob peer sum" in err
    reasons = a.verify(None)
    assert reasons and "site 6" in reasons[0]
    # the family is off: its other variant too, and a run refuses
    assert b.bad() is not None and b.verify(None) == [b.bad()]
    with pytest.raises(RuntimeError, match="the family is off"):
        a.run("post", h, {"xq": torch.zeros(1)}, {})


def test_the_timeline_families_rings_are_dumped_by_family():
    dumped = []

    class TlFamily(Family):
        def __init__(self, device, plans, rank, tp, group, deadline_s, timeline):
            super().__init__(device, plans, rank, tp, group, deadline_s, timeline)
            self.tl = torch.zeros(8) if timeline else None

        def dump_timeline(self, prefix, builts):
            dumped.append((prefix, [b.name for b in builts]))

    def host(ratio, timeline):
        def build_span(key1, span, timeline=False):
            return Built(key1, span, [GROUPS["bnda"], GROUPS["fronta"]])

        key = SpanKey(batch=1, preset="pre", ratio=ratio, timeline=timeline)
        return SH.SpanHost(key, build_span=build_span, LA=NS(BuildKey=BuildKey), LR=NS(FamilyState=TlFamily),
                           binders={g: Binder(g) for g in GROUPS})  # fmt: skip

    hosts = [host(128, True), host(4, True), host(128, False)]
    _attach(*hosts)
    assert SH.dump_timelines("/tmp/x/tl1") == ["span10_39_b1"]
    # one ring for the family, with both variants' kernels (the report splits the slots by kernel id)
    assert dumped == [
        ("/tmp/x/tl1.span10_39_b1", ["layer_10_39_r128", "layer_10_39_r4"])
    ]


def test_the_modules_fit_the_launchs_group_list_before_it_is_placed(monkeypatch):
    """t1/layer_host: each registered group module's ``fit`` runs over the span's whole group
    list, in GROUP_MODULES order, for the key and for each variant of its family (the assembler
    takes the same factories for both)."""
    import importlib

    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")  # the template's package imports its kernels
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import layer_host

    order, seen = [], []
    modules = {
        "pre_boundary": NS(
            fit=lambda gs: order.append("pre") or [g + "+pre" for g in gs]
        ),
        "post_groups": NS(
            fit=lambda gs: order.append("post") or [g + "+post" for g in gs]
        ),
        "pre_front": NS(),  # no fit
    }
    monkeypatch.setattr(
        layer_host, "_REGISTERED", ["pre_boundary", "pre_front", "post_groups"]
    )
    monkeypatch.setattr(
        importlib, "import_module", lambda n: modules[n.rsplit(".", 1)[1]]
    )
    LA = NS(
        span_range=lambda span: span,
        groups_for=lambda key, span, factories=None: [f"{key}:{span[0]}"],
    )

    def build_span(key1, span, timeline=False, factories=None):
        ((lo, hi, fac),) = factories
        seen.append((lo, hi, fac(key1), fac("variant")))
        return "built"

    build = layer_host.fitted(NS(build_span=build_span), LA)
    assert build("k", (10, 109)) == "built"
    assert seen == [(10, 109, ["k:10+pre+post"], ["variant:10+pre+post"])]
    assert order == ["pre", "post", "pre", "post"]


def test_a_variant_built_after_the_familys_first_attach_must_fit_its_state():
    """The family state is sized by the variants built before its first attach (the glue
    builds every key first); a later, larger variant is refused, not run over the scratch."""

    class Sized(Family):
        def __init__(self, device, plans, rank, tp, group, deadline_s, timeline):
            super().__init__(device, plans, rank, tp, group, deadline_s, timeline)
            self.scratch = torch.zeros(
                max(p.scratch_bytes for p in plans), dtype=torch.uint8
            )

    def host(ratio, nbytes):
        def build_span(key1, span, timeline=False):
            b = Built(key1, span, [GROUPS["bnda"]])
            b.plan.scratch_bytes = nbytes
            return b

        return SH.SpanHost(SpanKey(batch=1, preset="pre", ratio=ratio), build_span=build_span,
                           LA=NS(BuildKey=BuildKey), LR=NS(FamilyState=Sized), binders={"bnda": Binder("bnda")})  # fmt: skip

    a = host(128, 1024)
    _attach(a)
    b = host(4, 4096)  # built after the state was made for a alone
    with pytest.raises(
        SH.AttachRefused,
        match="build every variant of the family before the first attach",
    ):
        _attach(b)
    SH.reset()
    a, b = host(128, 1024), host(4, 4096)  # both first: one state for both
    _attach(a, b)
    assert a.state is b.state and a.state.scratch.numel() == 4096


def test_a_variant_dropped_before_the_attach_does_not_size_the_family():
    """The glue drops a host another rank did not build: the family's state is made from
    the variants every rank has; after the attach a drop changes nothing."""

    class Sized(Family):
        def __init__(self, device, plans, rank, tp, group, deadline_s, timeline):
            super().__init__(device, plans, rank, tp, group, deadline_s, timeline)
            self.scratch = torch.zeros(
                max(p.scratch_bytes for p in plans), dtype=torch.uint8
            )

    def host(ratio, nbytes):
        def build_span(key1, span, timeline=False):
            b = Built(key1, span, [GROUPS["bnda"]])
            b.plan.scratch_bytes = nbytes
            return b

        return SH.SpanHost(SpanKey(batch=1, preset="pre", ratio=ratio), build_span=build_span,
                           LA=NS(BuildKey=BuildKey), LR=NS(FamilyState=Sized), binders={"bnda": Binder("bnda")})  # fmt: skip

    a, b = host(128, 1024), host(4, 4096)
    b.drop()
    _attach(a)
    assert a.state.scratch.numel() == 1024 and b not in SH.FAMILIES[a.family]
    a.drop()
    assert a in SH.FAMILIES[a.family]


def test_a_handle_holds_what_its_addresses_point_at():
    """A binder's copy (a norm weight made bf16 at prepare) lives as long as the handle
    whose launch reads it: a layer prepared for two variants (a plain post and a post
    that runs the next layer's pre) gets two copies, and a binder that keeps only the last one per layer
    (as the attention half's binders do) must not free the first launch's."""
    import gc
    import weakref

    class Copying(Binder):
        def __init__(self, name):
            super().__init__(name)
            self.by_layer = {}

        def static(self, key, state, meta):
            w = state["hc_attn_fn"].to(torch.bfloat16)  # a fresh tensor each call
            self.by_layer[meta["layer"]] = w  # the binder keeps the last one a layer
            return {"hc_fn": w, "rows": 7}

    b = Copying("bnda")
    host = _host(["bnda"], binders={"bnda": b})
    state = {"hc_attn_fn": torch.ones(4)}
    first = host.prepare(state, {"layer": 3})
    copy = weakref.ref(b.by_layer[3])
    second = host.prepare(state, {"layer": 3})
    gc.collect()
    alive = copy()
    assert alive is not None and alive is not b.by_layer[3]
    pname = next(p for p in first.static if first.static[p] == alive.data_ptr())
    assert second.static[pname] == b.by_layer[3].data_ptr() != first.static[pname]


def test_the_familys_own_check_refuses_a_variant_it_was_not_made_for():
    """``FamilyState.check`` also covers what the sizes do not show, such
    as a peer region at another offset; its refusal stops the attach."""

    class Checked(Family):
        def check(self, plan):
            if plan.groups[0].name == "wob":
                raise ValueError(
                    "FamilyState.check: peer region of wob: (0, 1024) here"
                )

    def host(groups):
        def build_span(key1, span, timeline=False):
            return Built(key1, span, [GROUPS[g] for g in groups])

        return SH.SpanHost(SpanKey(batch=1, preset="post", ratio=128), build_span=build_span,
                           LA=NS(BuildKey=BuildKey), LR=NS(FamilyState=Checked),
                           binders={g: Binder(g) for g in GROUPS})  # fmt: skip

    ok = host(["bnda"])
    _attach(ok)
    assert ok.state is not None
    late = host(["wob"])
    with pytest.raises(
        SH.AttachRefused, match="peer region of wob.*build every variant"
    ):
        _attach(late)
    assert late.state is None
