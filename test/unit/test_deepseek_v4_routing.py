"""Which forward a DeepSeek-V4-Pro server's routed steps run (RFC #43949), on CPU.

The spec routes a plain decode step, or with DSpark one request's verify step, to one
launch a layer (``gfx950/runner.py``). One server runs its verify steps in the span
launches of ``layer_launch.py`` instead: DSpark at 7 tokens a request on SGLang's plain
TP layers and aiter's MoE, with the shared expert fused into the experts and the
experts where the checkpoint has them (``layer_launch.serves``). Every other server
starts, refuses and builds as it did
before ``layer_launch.py``, and ``CASES`` says what that is, server by server: what
the launcher refuses, the steps SGLang routes, the runner the build makes.

The cases are written in terms a tree without ``layer_launch.py`` has too. Run there,
this file is the comparison: every assertion holds but those of the one server on the
span launches, which that tree builds as any other (``SPANS``).
"""

import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.deepseek_v4 import spec as dsv4
from sgl_amd_mono.deepseek_v4.gfx950.config import V4_PRO_CONFIG, compress_ratios

try:
    from sgl_amd_mono.deepseek_v4 import layer_launch as ll
    from sgl_amd_mono.deepseek_v4 import layer_state as ls
except ImportError:  # a tree before the span launches
    ll = ls = None

TP, LAYERS = 8, 61
# DeepSeek-V4-Pro-0813's config.json, as SGLang holds it
PRO = NS(
    **V4_PRO_CONFIG,
    compress_ratios=list(compress_ratios(LAYERS, n_mtp=3)),
    model_type="deepseek_v4",
    architectures=["DeepseekV4ForCausalLM"],
    context_len=1 << 20,
    _name_or_path="/models/DeepSeek-V4-Pro-0813",
)
DRAFT = dict(architectures=["DeepseekV4ForCausalLMDSpark"], model_type="deepseek_v4")
# the launcher's reasons, as the spec words them
VERIFY = (
    "a verify of {k} tokens a request: a launch takes one request's verify of 5 to 8 "
    "tokens"
)
BOUND = (
    "SGLang's decode must run the routed experts on MXFP8 activations, as the kernels "
    "do (AITER_BF16_FP8_MOE_BOUND=0)"
)
DECODE = tuple((w, 1) for w in (1, 2, 4, 7, 8))  # a decode step of that many requests


@dataclass(frozen=True)
class Server:
    """A server's configuration, and what the spec does with it."""

    name: str
    tokens: int = 0  # DSpark's tokens a request; 0: a plain decode server
    pd: str = "null"  # the disaggregation mode
    transfer: str = "mooncake"
    load_format: str = "auto"
    a2a: bool = False  # a MoE all-to-all backend
    fused: bool = True  # the shared expert fused into the experts
    # (argument, value) of where the experts are, over SGLang's defaults: what the
    # server is given (SGLang resolves what it publishes from it: ``_published``)
    placement: tuple = ()
    env: tuple = ()  # (name, value or None) over the recipe's environment
    # what the spec does
    refused: tuple = ()  # the launcher's reasons
    steps: tuple = ()  # (requests, tokens a request) of the steps SGLang routes
    spans: bool = False  # the one server on the span launches

    @property
    def algorithm(self):
        return "DSPARK" if self.tokens else None


def dspark(k, name="", **kw):
    return Server(f"DSpark, {k} tokens a request{name and ', ' + name}", tokens=k, **kw)


ONE = ((1, 7),)  # one request's verify of 7 rows
CASES = [
    Server("a plain decode", steps=DECODE),
    # two requests' verifies would fit a launch, or one would not
    dspark(2, refused=(VERIFY.format(k=2),), steps=((1, 2), (2, 2), (4, 2))),
    dspark(3, refused=(VERIFY.format(k=3),)),
    dspark(4, refused=(VERIFY.format(k=4),), steps=((1, 4), (2, 4))),
    dspark(9, refused=(VERIFY.format(k=9),)),
    # no width holds whole requests of 5 or 6 rows: SGLang refuses the server at load
    dspark(5),
    dspark(6),
    dspark(8, steps=((1, 8),)),
    dspark(7, steps=ONE, spans=True),
    dspark(7, "PD decode over mori", pd="decode", transfer="mori", steps=ONE),
    dspark(
        7,
        "PD decode over mooncake",
        pd="decode",
        steps=ONE,
        refused=("PD monokernels require the mori transfer backend",),
    ),
    dspark(
        7,
        "PD prefill",
        pd="prefill",
        steps=ONE,
        refused=("PD monokernels support the decode role only",),
    ),
    dspark(7, "a MoE all-to-all backend", a2a=True, steps=ONE),
    dspark(7, "the shared expert not fused", fused=False, steps=ONE),
    # the experts placed: SGLang hands its router's picks to its experts through
    # their placement, which the span launches do not read
    dspark(
        7,
        "an expert dispatch algorithm",
        placement=(("ep_dispatch_algorithm", "dynamic"),),
        steps=ONE,
    ),
    dspark(
        7,
        "an initial expert placement",
        placement=(("init_expert_location", "placement.json"),),
        steps=ONE,
    ),
    dspark(
        7,
        "redundant experts",
        placement=(("ep_num_redundant_experts", 2),),
        steps=ONE,
    ),
    dspark(7, "SGLang's own MoE", env=(("SGLANG_USE_AITER", "0"),), steps=ONE),
    dspark(
        7,
        "the online c128 compress",
        env=(
            ("SGLANG_OPT_USE_ONLINE_COMPRESS", "1"),
            ("SGLANG_EXPERIMENTAL_ONLINE_C128_MTP", "1"),
        ),
        steps=ONE,
    ),
    dspark(
        7,
        "a dummy load",
        load_format="dummy",
        steps=ONE,
        refused=("the kernels pack the attention weights from the checkpoint",),
    ),
    dspark(
        7,
        "bf16 MoE activations under 4 rows",
        env=(("AITER_BF16_FP8_MOE_BOUND", "4"),),
        steps=ONE,
        refused=(BOUND,),
    ),
    dspark(
        7,
        "aiter's default MoE bound",
        env=(("AITER_BF16_FP8_MOE_BOUND", None),),
        steps=ONE,
        refused=(BOUND,),
    ),
]
# the server whose verify steps this tree runs in the span launches
SPANS = [c for c in CASES if c.spans and ll is not None]
# the servers that start and route a step to the one-launch layer
ONE_LAUNCH = [c for c in CASES if c.steps and not c.refused and c not in SPANS]


def _id(case):
    return case.name


# where SGLang's experts are by its defaults, as a server publishes it (``exec.moe``):
# no dispatch algorithm, the trivial placement, no redundant experts
TRIVIAL = {
    "ep_dispatch_algorithm": None,
    "init_expert_location": "trivial",
    "ep_num_redundant_experts": 0,
}


def _published(given=(), a2a=False):
    """Where SGLang's experts are as a server publishes it that was given ``given``
    over SGLang's defaults: SGLang's own resolution of the arguments
    (``handle_eplb_and_dispatch``), run on a stand-in of them."""
    from sglang.srt.arg_groups.model_override_base import resolved_view
    from sglang.srt.arg_groups.parallel_hook import handle_eplb_and_dispatch

    args = NS(
        **TRIVIAL,
        enable_eplb=False,
        expert_distribution_recorder_mode=None,
        moe_a2a_backend="mori" if a2a else "none",
    )
    for name, value in given:
        setattr(args, name, value)
    handle_eplb_and_dispatch(args)
    view = resolved_view(args)
    return {name: getattr(view, name) for name in TRIVIAL}


class Runner:
    """``gfx950/runner.py``'s Dsv4MonoRunner, recorded (the module needs a GPU stack)."""

    made: list = []

    def __init__(self, **kw):
        self.kw, self.built, self.compiled, self.deadline = kw, [], [], None
        Runner.made.append(self)

    def set_deadline(self, seconds):
        self.deadline = seconds

    def build_width(self, rows):
        self.built.append(rows)

    def precompile(self, rows):
        self.compiled.append(rows)


def _tensors(layer, ratio, hashed):
    """The layer's tensors as the span launches read them in place (``layer_state``'s
    table, in a tree that has it): shapes, dtypes and the loader's marks, no storage."""
    if getattr(ls, "TENSORS", None) is None:
        return
    table = {**ls.TENSORS, **ls.MOE_TENSORS}
    table.update(ls.CSA_TENSORS if ratio == 4 else {})
    table.update(ls.HASH_ROUTED if hashed else ls.GATE_ROUTED)
    _table(layer, table, ratio)


def _table(layer, table, ratio=None):
    """``layer``'s tensors as a table of ``layer_state`` reads them: no storage. A
    packed format as bytes, any dtype as bf16, either of two as the first."""
    for name, (shape, dtype, marks) in table.items():
        shape = shape[ratio] if isinstance(shape, dict) else shape
        if isinstance(dtype, int):
            dtype = torch.uint8
        elif dtype is None:
            dtype = torch.bfloat16
        elif isinstance(dtype, tuple):
            dtype = dtype[0]
        tensor = torch.empty(tuple(d or 1 for d in shape), dtype=dtype, device="meta")
        for mark, value in marks.items():
            setattr(tensor, mark, value)
        *path, last = name.split(".")
        owner = layer
        for part in path:
            if getattr(owner, part, None) is None:
                setattr(owner, part, NS())
            owner = getattr(owner, part)
        setattr(owner, last, tensor)


def _model(case):
    """The target model as the build reads it: each layer's attention and MoE."""
    layers = []
    for i in range(LAYERS):
        ratio = PRO.compress_ratios[i]
        hashed = i < 3  # the first layers route by the token id
        attn = NS(
            compress_ratio=ratio,
            compressor=NS(),
            indexer=NS(use_fp4_indexer=True, compressor=NS()) if ratio == 4 else None,
            alt_streams=None,
            fuse_wqa_wkv=True,
            attn_tp_size=TP,
            wo_b=NS(
                reduce_results=True,
                use_dp_attention_reduce=False,
                use_decode_attn_tp=False,
                parallel_group="attn_tp",
            ),
            q_head_norm=True,
            wo_a_fp8_block128=True,
            n_local_heads=PRO.num_attention_heads // TP,
        )
        mlp = NS(
            is_nextn=False,
            is_hash=hashed,
            num_fused_shared_experts=PRO.n_shared_experts if case.fused else 0,
            reduce_results=True,
            experts=NS(reduce_results=False),
            topk=NS(enable_waterfill=False),
        )
        layer = NS(self_attn=attn, mlp=mlp, use_fused_mhc_post_pre=True)
        _tensors(layer, ratio, hashed)
        layers.append(layer)
    return NS(model=NS(layers=layers), forward=lambda *a, **k: "sglang's forward")


@pytest.fixture
def server(monkeypatch):
    """``server(case)``: this process as rank 0 of that server at TP8 -- the recipe's
    environment, SGLang's published configuration, and the build's own modules stood
    in for (the checkpoint's reader, the packer and the runner)."""
    import sglang.srt.runtime_context as rc

    def stand(case):
        if ll is not None:  # no target was decided in this process yet
            monkeypatch.setattr(ll, "_DECIDED", None, raising=False)
        monkeypatch.setenv("AITER_BF16_FP8_MOE_BOUND", "0")
        monkeypatch.setenv("SGLANG_USE_AITER", "1")
        monkeypatch.delenv("AITER_FORCE_A8W4", raising=False)
        for name, value in case.env:
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        spec = NS(
            speculative_algorithm=case.algorithm,
            speculative_num_draft_tokens=case.tokens or None,
        )
        parallel = NS(
            tp_size=TP, tp_rank=0, tp_group=NS(cpu_group=None), attn_dp_size=1
        )
        monkeypatch.setattr(rc, "get_spec", lambda: spec)
        monkeypatch.setattr(rc, "get_parallel", lambda: parallel)
        monkeypatch.setattr(rc, "get_disagg", lambda: NS(disaggregation_mode=case.pd))
        placed = _published(case.placement, case.a2a) if case.placement else TRIVIAL
        published = NS(moe=NS(**placed))
        monkeypatch.setattr(rc, "get_exec", lambda: published)
        try:
            import sglang.srt.layers.moe as moe

            backend = NS(is_none=lambda: not case.a2a)
            monkeypatch.setattr(moe, "get_moe_a2a_backend", lambda: backend)
        except ImportError:
            pass
        gfx950 = "sgl_amd_mono.deepseek_v4.gfx950"
        runner = types.ModuleType(f"{gfx950}.runner")
        runner.Dsv4MonoRunner = Runner
        weights = types.ModuleType(f"{gfx950}.weights")
        weights.Checkpoint = lambda path: ("the checkpoint", path)
        monkeypatch.setitem(sys.modules, runner.__name__, runner)
        monkeypatch.setitem(sys.modules, weights.__name__, weights)
        packed = [NS(ratio=0, cos=NS(device="cpu"))]
        monkeypatch.setattr(dsv4, "_layers", lambda *a: packed)
        Runner.made.clear()
        if ll is not None:
            calls = ls.Calls(
                attn_backend=None,
                is_cp_active=None,
                unified_fp8=True,
                gfx95=True,
                tp_size=TP,
                prepare_ffn=lambda *a: None,
                # the speculative rings' write pads
                state_pad={4: 10, 128: 130}.get,
            )
            monkeypatch.setattr(ls, "sglang_calls", lambda: calls)
        return NS(
            load_format=case.load_format,
            disaggregation_mode=case.pd,
            disaggregation_transfer_backend=case.transfer,
            speculative_algorithm=case.algorithm,
            speculative_num_draft_tokens=case.tokens or None,
        )

    return stand


def _routed(spec, tokens):
    """The steps SGLang's binding routes to ``spec``: its widths that hold whole
    requests (``install_monokernel_forward``); none refuses the server at load."""
    return tuple((w // tokens, tokens) for w in spec.widths("gfx950") if not w % tokens)


# ---------------------------------------------------------------------------------
# the launcher: what it refuses, and the steps SGLang routes
# ---------------------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_the_launcher_refuses_what_it_refused(server, case):
    cfg = server(case)
    reasons = [r for r in dsv4._config_disable_reasons(cfg, PRO) if "FlyDSL" not in r]
    assert tuple(reasons) == case.refused


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_sglang_routes_the_steps_it_routed(server, case):
    server(case)
    assert dsv4.SPEC.widths("gfx950") == (1, 2, 4, 7, 8)
    assert _routed(dsv4.SPEC, case.tokens or 1) == case.steps
    if case.tokens and not case.refused:
        # a verify step of two or more requests is past every width: SGLang's forward
        assert not [requests for requests, _ in case.steps if requests > 1]


# ---------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------
@pytest.mark.parametrize("case", ONE_LAUNCH, ids=_id)
def test_any_other_server_builds_the_one_launch_layer(server, monkeypatch, case):
    server(case)
    if ll is not None:
        spans = []
        monkeypatch.setattr(ll, "build", lambda *a: spans.append(a))
    tokens = case.tokens or 1
    widths = tuple(n * t for n, t in case.steps)
    ctx = NS(widths=widths, copies={}, deadline_s=60.0, isa="gfx950")
    model = _model(case)
    built = dsv4._build(model, PRO, ctx)
    (runner,) = Runner.made
    assert type(built) is dsv4._Built and built.runner is runner and built.lm is model
    assert runner.kw["spec_steps"] == tokens - 1
    assert runner.kw["tokens_per_request"] == tokens
    assert (runner.kw["tp"], runner.kw["rank"]) == (TP, 0)
    assert runner.built == list(widths) and sorted(runner.compiled) == list(widths)
    assert runner.deadline == 60.0
    if ll is not None:
        # no span launch is built
        assert spans == [] and ll.serves(model, PRO)[0] is False


@pytest.mark.parametrize("case", SPANS, ids=_id)
def test_the_one_server_builds_the_span_launches(server, monkeypatch, case):
    server(case)
    spans = []
    monkeypatch.setattr(ll, "build", lambda *a: spans.append(a) or "the span launches")
    ctx = NS(widths=(7,), copies={}, deadline_s=60.0, isa="gfx950")
    model = _model(case)
    assert ll.serves(model, PRO) == (True, [])
    assert dsv4._build(model, PRO, ctx) == "the span launches"
    assert spans == [(model, PRO, ctx)] and Runner.made == []
    # one request a step: the launcher refuses nothing more, SGLang routes no more
    assert case.steps == ONE and case.refused == ()


# the span launches' reasons of a server whose experts are placed
DISPATCH = (
    "the expert dispatch algorithm '{}': SGLang maps its router's picks through the "
    "experts' placement"
)
LOCATION = (
    "an initial expert placement (init_expert_location) other than the trivial one"
)
REDUNDANT = (
    "redundant experts (ep_num_redundant_experts {}): more experts than the checkpoint "
    "has"
)


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
def test_serves_says_why_a_server_keeps_the_one_launch_layer(server):
    said = {}
    for case in CASES:
        if case.steps and not case.refused:
            server(case)
            said[case.name] = ll.serves(_model(case), PRO)
    assert said.pop("DSpark, 7 tokens a request") == (True, [])
    assert all(ok is False and why for ok, why in said.values())
    assert said["a plain decode"][1] == ["a plain decode server"]
    assert "a verify of 8 tokens a request" in said["DSpark, 8 tokens a request"][1][0]
    assert said["DSpark, 7 tokens a request, PD decode over mori"][1] == [
        "PD disaggregation (the span launches are not validated with the mori transfer)"
    ]
    assert said["DSpark, 7 tokens a request, a MoE all-to-all backend"][1] == [
        "a MoE all-to-all backend moves the rows"
    ]
    (why,) = said["DSpark, 7 tokens a request, the shared expert not fused"][1]
    assert why.startswith("layers 0-60: the shared expert is not fused")
    (why,) = said["DSpark, 7 tokens a request, the online c128 compress"][1]
    assert why.startswith("the online c128 compress (SGLANG_OPT_USE_ONLINE_COMPRESS")
    (why,) = said["DSpark, 7 tokens a request, SGLang's own MoE"][1]
    assert why.startswith("not aiter's MoE")
    assert said["DSpark, 7 tokens a request, an expert dispatch algorithm"][1] == [
        DISPATCH.format("dynamic")
    ]
    # SGLang set the algorithm itself for the placement the server was given
    assert said["DSpark, 7 tokens a request, an initial expert placement"][1] == [
        DISPATCH.format("dynamic"),
        LOCATION,
    ]
    assert said["DSpark, 7 tokens a request, redundant experts"][1] == [
        REDUNDANT.format(2)
    ]


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
def test_each_setting_of_the_experts_placement_keeps_the_one_launch_layer(
    server, monkeypatch
):
    """Where SGLang's experts are is read as the server publishes it -- SGLang's own
    resolution, not what the server was given: each of the three settings alone
    keeps the one-launch layer, and a server given a placement alone is declined for
    the dispatch algorithm SGLang set for it as well."""
    import sglang.srt.runtime_context as rc

    (case,) = SPANS
    server(case)
    assert ll.serves(_model(case), PRO) == (True, [])
    # the stand-in's defaults are SGLang's, and the names the decision reads
    assert tuple(TRIVIAL) == ll.PLACEMENT and _published() == TRIVIAL

    def said(**placed):
        published = NS(moe=NS(**{**TRIVIAL, **placed}))
        monkeypatch.setattr(rc, "get_exec", lambda: published)
        ok, why = ll.serves(_model(case), PRO)
        assert ok is False
        return why

    for algorithm in ("static", "dynamic", "fake", "lp"):
        assert said(ep_dispatch_algorithm=algorithm) == [DISPATCH.format(algorithm)]
    assert said(init_expert_location="placement.json") == [LOCATION]
    assert said(init_expert_location=None) == [LOCATION]
    assert said(ep_num_redundant_experts=2) == [REDUNDANT.format(2)]
    assert said(ep_num_redundant_experts=None) == [REDUNDANT.format(None)]
    # a server given a placement alone: SGLang publishes a dispatch algorithm with it
    given = (("init_expert_location", "placement.json"),)
    placed = _published(given)
    assert placed == {
        **TRIVIAL,
        "init_expert_location": "placement.json",
        "ep_dispatch_algorithm": "dynamic",
    }
    assert said(**placed) == [DISPATCH.format("dynamic"), LOCATION]
    # ... and one given redundant experts alone publishes no algorithm
    placed = _published((("ep_num_redundant_experts", 2),))
    assert placed == {**TRIVIAL, "ep_num_redundant_experts": 2}
    assert said(**placed) == [REDUNDANT.format(2)]
    # the trivial placement again: the span launches
    monkeypatch.setattr(rc, "get_exec", lambda: NS(moe=NS(**TRIVIAL)))
    assert ll.serves(_model(case), PRO) == (True, [])


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
def test_a_server_condition_that_cannot_be_read_does_not_pass(server, monkeypatch):
    """The three conditions of the server that are read through an accessor: where
    SGLang does not say which the server has, it keeps the one-launch layer."""
    import sglang.srt.layers.moe as moe
    import sglang.srt.runtime_context as rc

    case = next(c for c in CASES if c.name == "DSpark, 7 tokens a request")
    server(case)
    assert ll.serves(_model(case), PRO) == (True, [])
    parallel = NS(tp_size=TP, tp_rank=0, tp_group=NS(cpu_group=None))
    monkeypatch.setattr(rc, "get_parallel", lambda: parallel)
    assert ll.serves(_model(case), PRO) == (
        False,
        ["the attention DP size cannot be read"],
    )
    server(case)
    assert ll.serves(_model(case), PRO) == (True, [])
    # a configuration without its MoE's settings, or without one of the three that
    # say where the experts are
    for name in (None, *TRIVIAL):
        left = {n: v for n, v in TRIVIAL.items() if n != name}
        published = NS(moe=NS(**left)) if name else NS()
        monkeypatch.setattr(rc, "get_exec", lambda published=published: published)
        assert ll.serves(_model(case), PRO) == (
            False,
            ["the experts' placement cannot be read"],
        )

    # ... and one that is not published at all, as SGLang's accessor says it
    def unpublished():
        raise ValueError("config namespace 'exec' not published")

    monkeypatch.setattr(rc, "get_exec", unpublished)
    assert ll.serves(_model(case), PRO) == (
        False,
        [
            "the server's configuration cannot be read: ValueError: config namespace "
            "'exec' not published"
        ],
    )
    server(case)
    assert ll.serves(_model(case), PRO) == (True, [])
    monkeypatch.delattr(moe, "get_moe_a2a_backend")
    assert ll.serves(_model(case), PRO) == (
        False,
        ["the MoE all-to-all backend cannot be read"],
    )


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
@pytest.mark.parametrize(
    "broken, said",
    [
        ("model_blockers", "the model's conditions cannot be read: KeyError: 'wq_b'"),
        (
            "server_blockers",
            "the server's configuration cannot be read: KeyError: 'wq_b'",
        ),
    ],
)
def test_a_condition_that_raises_is_a_reason_not_a_failed_start(
    server, monkeypatch, broken, said
):
    """A condition of the server or of the model that raises does not pass and does
    not end the build: the rank votes no and builds the one-launch layer, as on a
    server the span launches do not take."""
    (case,) = SPANS
    server(case)
    votes = []
    monkeypatch.setattr(ll, "_agree", lambda ok, group: votes.append(ok) or ok)
    monkeypatch.setattr(ll, "build", lambda *a: pytest.fail("the span launches"))

    def raises(*a):
        raise KeyError("wq_b")

    monkeypatch.setattr(ll, broken, raises)
    model = _model(case)
    ctx = NS(widths=(7,), copies={}, deadline_s=60.0, isa="gfx950")
    built = dsv4._build(model, PRO, ctx)
    (runner,) = Runner.made
    assert type(built) is dsv4._Built and built.runner is runner
    assert votes == [False] and ll.serving() is False
    assert ll.serves(model, PRO) == (False, [said])


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
@pytest.mark.parametrize("case", [c for c in CASES if not c.refused], ids=_id)
def test_a_plain_decode_server_alone_does_not_vote(server, monkeypatch, case):
    """Which servers vote is the spec's own reading of the server's step
    (``_tokens_per_request``): every DSpark server the launcher starts, once -- and
    a plain decode server never."""
    server(case)
    assert ll.verify_tokens() == dsv4._tokens_per_request() == (case.tokens or 1)
    votes = []
    monkeypatch.setattr(ll, "_agree", lambda ok, group: votes.append(ok) or ok)
    ok, why = ll.serves(_model(case), PRO)
    assert votes == ([] if not case.tokens else [case in SPANS])
    assert ok is (case in SPANS) and bool(why) is not ok


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
def test_the_servers_step_is_read_as_the_spec_reads_it(server, monkeypatch):
    """``layer_launch.verify_tokens`` is the spec's ``_tokens_per_request`` on any
    configuration: a draft-token count left on a server without speculative decoding
    is no verify step, and DSpark without one is one token a request."""
    import sglang.srt.runtime_context as rc

    server(CASES[0])
    for algorithm, tokens, want in (
        (None, None, 1),
        (None, 7, 1),
        ("DSPARK", None, 1),
        ("DSPARK", 1, 1),
        ("DSPARK", 7, 7),
    ):
        spec = NS(speculative_algorithm=algorithm, speculative_num_draft_tokens=tokens)
        monkeypatch.setattr(rc, "get_spec", lambda spec=spec: spec)
        assert ll.verify_tokens() == dsv4._tokens_per_request() == want


@pytest.mark.skipif(
    getattr(ls, "layout_blockers", None) is None,
    reason="a tree before the layout of the launches' tensors",
)
def test_a_model_loaded_another_way_keeps_the_one_launch_layer(server, monkeypatch):
    """The one server's model in another layout, or on another code path of SGLang's
    layer, is not the model the launches were built on."""
    (case,) = SPANS
    server(case)
    spans = []
    monkeypatch.setattr(ll, "build", lambda *a: spans.append(a) or "the span launches")
    ctx = NS(widths=(7,), copies={}, deadline_s=60.0, isa="gfx950")

    def kept(change):
        model = _model(case)
        change(model.model.layers)
        ok, why = ll.serves(model, PRO)
        built = dsv4._build(model, PRO, ctx)
        assert (
            ok is False
            and spans == []
            and Runner.made.pop().kw["tokens_per_request"] == 7
        )
        assert built is not None
        return why

    # one layer's wq_b in its rows' order, where the launch reads aiter's shuffle
    (why,) = kept(lambda L: setattr(L[5].self_attn.wq_b.weight, "is_shuffled", False))
    assert why.startswith(
        "layers 5: self_attn.wq_b.weight is float8_e4m3fn (8192, 1536), not is_shuffled"
    )
    # every layer's wo_a without its FP8 block scales: no MXFP8 output of the decode

    def bf16_wo_a(layers):
        for layer in layers:
            layer.self_attn.wo_a_fp8_block128 = False

    (why,) = kept(bf16_wo_a)
    assert why == (
        "layers 0-60: the sparse attention does not hand wo_a its MXFP8 output"
    )
    # a build whose unified decode does not quantize wo_a's input
    calls = ls.sglang_calls()
    calls.decode_quants = lambda heads: False
    (why,) = kept(lambda L: None)
    assert why.startswith("layers 0-60: the sparse attention does not hand wo_a")


# ---------------------------------------------------------------------------------
# the draft model
# ---------------------------------------------------------------------------------
def _draft_spec():
    """The spec of V4-Pro's DSpark draft, or None: SGLang keeps the draft's forward."""
    sgl_amd_mono.register_specs()
    if not registry.spec_registered(backend=sgl_amd_mono.BACKEND, **DRAFT):
        return None
    spec, why = registry.find_spec(backend=sgl_amd_mono.BACKEND, isa="gfx950", **DRAFT)
    assert spec is not None, why
    return spec


META = "sgl_amd_mono.deepseek_v4.verify_meta"


def _draft(case):
    """The draft model as its spec's build reads it on that server: three stages,
    each SGLang's platform stage with a draft attention and the MoE of a layer routed
    by its gate, its tensors as the draft's launches read them (no storage)."""
    stages = []
    for _ in range(3):
        attn = NS(
            compress_ratio=0,
            q_head_norm=True,
            is_dsv41=False,
            attn_tp_size=TP,
            wo_b=NS(
                reduce_results=True,
                use_dp_attention_reduce=False,
                use_decode_attn_tp=False,
                parallel_group="attn_tp",
            ),
        )
        mlp = NS(
            is_nextn=True,
            is_hash=False,
            num_fused_shared_experts=PRO.n_shared_experts if case.fused else 0,
            reduce_results=True,
            experts=NS(reduce_results=False),
            topk=NS(enable_waterfill=False),
        )
        stage = NS(self_attn=attn, mlp=mlp, hc_pre_from_prev_sublayer=False)
        if getattr(ls, "DRAFT_TENSORS", None) is not None:
            _table(stage, ls.DRAFT_TENSORS)
        stages.append(stage)
    return NS(
        stages=stages,
        sample_from_anchor=True,
        forward=lambda *a, **k: "the draft's forward",
    )


@pytest.fixture
def meta(monkeypatch):
    """A stand-in of the steps' metadata launch (the module imports AITER's kernels)
    that records which model's steps each build routes."""
    import sgl_amd_mono.deepseek_v4 as package

    module = types.ModuleType(META)
    module.drafts = []
    module.install = lambda draft=False: module.drafts.append(draft)
    monkeypatch.setitem(sys.modules, META, module)
    monkeypatch.setattr(package, "verify_meta", module, raising=False)
    return module


@pytest.mark.parametrize("case", [c for c in ONE_LAUNCH if c.tokens], ids=_id)
def test_any_other_servers_draft_runs_its_own_forward(server, monkeypatch, case):
    server(case)
    spec = _draft_spec()
    if spec is None:
        return  # no spec for the draft: its forward is not touched
    from sgl_amd_mono.deepseek_v4 import draft as ds

    def no_host(batch):
        raise AssertionError("a draft host was asked for")

    monkeypatch.setattr(ds, "_host_module", no_host)
    # SGLang builds the target, then its draft: the target took the one-launch layer
    dsv4._build(
        _model(case), PRO, NS(widths=(7,), copies={}, deadline_s=60.0, isa="gfx950")
    )
    calls, model = [], _draft(case)
    model.forward = lambda *a, **k: calls.append((a, k)) or "the draft's forward"
    assert spec.model_disable_reasons(model, PRO, {}) == []
    if getattr(ds, "BESIDE", None) is not None:
        assert ds.serves(model, PRO) == (False, [ds.BESIDE])
    # SGLang finds a width for the draft's block (with the anchor sampled or not)
    for rows in (case.tokens - 1, case.tokens):
        assert _routed(spec, rows) == ((1, rows),)
    rows = spec.tokens_per_request(model)
    assert rows == case.tokens - 1
    ctx = NS(widths=(rows,), copies={}, deadline_s=60.0, isa="gfx950")
    built = spec.build(model, PRO, ctx)
    plan = NS(key=NS(batch_size=1, tokens_per_request=rows))
    assert built.forward(plan, "ids", "positions", "batch") == "the draft's forward"
    assert calls == [(("ids", "positions", "batch"), {})]


@pytest.mark.parametrize("case", SPANS, ids=_id)
def test_the_one_servers_draft_builds_its_kernels(server, monkeypatch, meta, case):
    server(case)
    from sgl_amd_mono.deepseek_v4 import draft as ds

    asked = []
    host = NS(build=lambda model, hf_config, ctx, batch: asked.append(batch) or "host")
    monkeypatch.setattr(ds, "_host_module", lambda batch: host)
    # SGLang builds the target, then its draft: the target took the span launches
    monkeypatch.setattr(ll, "build", lambda *a: "the span launches")
    dsv4._build(
        _model(case), PRO, NS(widths=(7,), copies={}, deadline_s=60.0, isa="gfx950")
    )
    model = _draft(case)
    spec = _draft_spec()
    rows = spec.tokens_per_request(model)
    assert rows == 6 and _routed(spec, rows) == ((1, 6),)
    ctx = NS(widths=(6,), copies={}, deadline_s=60.0, isa="gfx950")
    assert ds.serves(model, PRO) == (True, [])
    built = spec.build(model, PRO, ctx)
    assert asked == [1] and built.hosts == {1: "host"}
    # and routes the draft steps' metadata launch: its own, not the verify steps'
    assert meta.drafts == [True]


# ---------------------------------------------------------------------------------
# the draft's kernels beside the target's span launches alone
# ---------------------------------------------------------------------------------
def _both(server, monkeypatch, case, target=None, draft=None, draft_first=False):
    """Both models of the one server built, in SGLang's order (the target, then its
    draft; ``draft_first``: the other way round): what each decided at its build and
    what each build made. ``target`` / ``draft``: a change to that model as SGLang
    loaded it."""
    from sgl_amd_mono.deepseek_v4 import draft as ds

    server(case)
    spans, asked = [], []
    monkeypatch.setattr(ll, "build", lambda *a: spans.append(a) or "span launches")
    host = NS(build=lambda model, hf_config, ctx, batch: asked.append(batch) or "h")
    monkeypatch.setattr(ds, "_host_module", lambda batch: host)
    sys.modules[META].drafts.clear()
    models = {"target": _model(case), "draft": _draft(case)}
    if target is not None:
        target(models["target"].model.layers)
    if draft is not None:
        draft(models["draft"].stages)
    before = {name: dict(vars(model)) for name, model in models.items()}
    builds = {
        "target": lambda: dsv4._build(
            models["target"],
            PRO,
            NS(widths=(7,), copies={}, deadline_s=60.0, isa="gfx950"),
        ),
        "draft": lambda: _draft_spec().build(
            models["draft"],
            PRO,
            NS(widths=(6,), copies={}, deadline_s=60.0, isa="gfx950"),
        ),
    }
    decides = {"target": ll.serves, "draft": ds.serves}
    built, decided = {}, {}
    for name in ("draft", "target") if draft_first else ("target", "draft"):
        built[name] = builds[name]()
        decided[name] = decides[name](models[name], PRO)  # as its build just did
    # a build leaves the models as SGLang made them: its own (the binding installs
    # the forward) and the other one, which it is not handed
    assert before == {name: dict(vars(model)) for name, model in models.items()}
    return dict(
        target=decided["target"],
        draft=decided["draft"],
        spans=len(spans),
        one_launch=len(Runner.made),
        span_build_got=[a[0] is models["target"] for a in spans],
        hosts=sorted(built["draft"].hosts),
        asked=list(asked),
        draft_steps_routed=list(sys.modules[META].drafts),
    )


@pytest.mark.skipif(
    getattr(ls, "draft_blockers", None) is None,
    reason="a tree before the draft's own decision",
)
def test_a_draft_loaded_another_way_keeps_its_forward_beside_the_span_launches(
    server, monkeypatch, meta
):
    """The one mixed server: the target on the span launches and the draft on its own
    forward, where the draft's own condition fails; the target's decision and build
    are as without it."""
    (case,) = SPANS

    def rows_order(stages):  # a stage's wq_b in its rows' order, not aiter's shuffle
        stages[1].self_attn.wq_b.weight.is_shuffled = False

    got = _both(server, monkeypatch, case, draft=rows_order)
    assert got["target"] == (True, [])
    ok, (why,) = got["draft"]
    assert ok is False and why.startswith(
        "stages 1: self_attn.wq_b.weight is float8_e4m3fn (8192, 1536), not is_shuffled"
    )
    # the target's build as on the one server; no host asked of the draft, nothing
    # of the draft's routed
    assert (got["spans"], got["one_launch"], got["span_build_got"]) == (1, 0, [True])
    assert (got["hosts"], got["asked"], got["draft_steps_routed"]) == ([], [], [])


@pytest.mark.skipif(
    getattr(ls, "draft_blockers", None) is None,
    reason="a tree before the draft's own decision",
)
def test_a_target_on_the_one_launch_layer_keeps_the_draft_on_its_own_forward(
    server, monkeypatch, meta
):
    """The reverse cannot be: where the target's own condition fails and it builds the
    one-launch layer, the draft builds no kernel -- the draft's kernels were measured
    beside the span launches alone -- whatever the draft itself is."""
    from sgl_amd_mono.deepseek_v4 import draft as ds

    (case,) = SPANS

    def rows_order(layers):
        layers[5].self_attn.wq_b.weight.is_shuffled = False

    got = _both(server, monkeypatch, case, target=rows_order)
    ok, (why,) = got["target"]
    assert ok is False and why.startswith("layers 5: self_attn.wq_b.weight is ")
    assert got["draft"] == (False, [ds.BESIDE])
    assert (got["spans"], got["one_launch"]) == (0, 1)
    assert (got["hosts"], got["asked"], got["draft_steps_routed"]) == ([], [], [])


@pytest.mark.skipif(
    getattr(ls, "draft_blockers", None) is None,
    reason="a tree before the draft's own decision",
)
def test_on_the_one_server_both_models_take_their_kernels(server, monkeypatch, meta):
    (case,) = SPANS
    got = _both(server, monkeypatch, case)
    assert got["target"] == got["draft"] == (True, [])
    assert (got["spans"], got["one_launch"]) == (1, 0)
    assert (got["hosts"], got["draft_steps_routed"]) == ([1], [True])


@pytest.mark.skipif(
    getattr(ls, "draft_blockers", None) is None,
    reason="a tree before the draft's own decision",
)
def test_a_draft_built_before_its_target_keeps_its_own_forward(
    server, monkeypatch, meta
):
    """SGLang builds a target before its draft. A draft asked first has no decision
    of its target to stand beside: its own forward, and the target's build after it
    is as on the one server."""
    from sgl_amd_mono.deepseek_v4 import draft as ds

    (case,) = SPANS
    got = _both(server, monkeypatch, case, draft_first=True)
    assert got["draft"] == (False, [ds.BESIDE]) and got["target"] == (True, [])
    assert (got["spans"], got["one_launch"]) == (1, 0)
    assert (got["hosts"], got["asked"], got["draft_steps_routed"]) == ([], [], [])


@pytest.mark.skipif(
    getattr(ls, "draft_blockers", None) is None,
    reason="a tree before the draft's own decision",
)
def test_the_drafts_decision_names_what_of_the_draft_it_cannot_stand_in_for(
    server, monkeypatch
):
    from sgl_amd_mono.deepseek_v4 import draft as ds

    (case,) = SPANS
    server(case)
    # the target of this server was decided for the span launches
    assert ll.serves(_model(case), PRO) == (True, [])

    def said(change):
        model = _draft(case)
        change(model)
        ok, why = ds.serves(model, PRO)
        assert ok is False
        return why

    assert said(lambda m: setattr(m, "sample_from_anchor", False)) == [
        "the anchor is not sampled: a block of 7 rows a request (the kernels take 6)"
    ]
    assert said(lambda m: setattr(m, "hc_pre_from_prev_sublayer", True)) == [
        "a V4.1 draft (hc_pre_from_prev_sublayer)"
    ]
    assert said(lambda m: m.stages.pop()) == [
        "2 draft stages (the kernels are built for 3)"
    ]

    def each(change):
        def apply(model):
            for stage in model.stages:
                change(stage)

        return apply

    for change, why in (
        (
            lambda s: setattr(s.self_attn, "q_head_norm", False),
            "the query's heads are not normed",
        ),
        (
            lambda s: setattr(s.self_attn, "compress_ratio", 4),
            "the attention is not the draft's sliding window alone",
        ),
        (
            lambda s: setattr(s.self_attn.wo_b, "reduce_results", False),
            "wo_b does not all-reduce over the attention's TP group",
        ),
        (
            lambda s: setattr(s.mlp, "is_hash", True),
            "the MoE is routed by the token id",
        ),
        (
            lambda s: setattr(s.mlp, "reduce_results", False),
            "the MoE's sum over the ranks is not the stage's own",
        ),
        (
            lambda s: setattr(s.mlp.topk, "enable_waterfill", True),
            "the router waterfills its picks",
        ),
        (
            lambda s: setattr(s.self_attn, "_q_lora_quant_e8m0", lambda **kw: True),
            "the q LoRA quant is e8m0",
        ),
    ):
        assert said(each(change)) == [f"stages 0-2: {why}"]
    # a checkpoint that names another router for the draft's stages
    other = NS(**{**vars(PRO), "dspark_num_experts_per_tok": 4})
    ok, (why,) = ds.serves(_draft(case), other)
    assert ok is False and why.startswith("stages 0-2: the draft's router is not")
    # the same router named again is the target's
    same = NS(**{**vars(PRO), "dspark_n_routed_experts": PRO.n_routed_experts})
    assert ds.serves(_draft(case), same) == (True, [])
    # a draft runner on an attention backend the operator named for it: not the one
    # the kernels read (the spec itself requires none: it refuses no server)
    import sglang.srt.runtime_context as rc

    assert _draft_spec().requires.attention_backends == frozenset()
    spec = rc.get_spec()
    for named, ok in (("dsv4", True), ("triton", False)):
        monkeypatch.setattr(
            rc,
            "get_spec",
            lambda named=named: NS(
                **vars(spec), speculative_draft_attention_backend=named
            ),
        )
        got, why = ds.serves(_draft(case), PRO)
        assert got is ok
        assert why == (
            []
            if ok
            else [
                "the draft runs on the triton attention backend "
                "(--speculative-draft-attention-backend): the kernels read the dsv4 "
                "backend's unified KV"
            ]
        )
    monkeypatch.setattr(rc, "get_spec", lambda: spec)
    # the gate's bias in float32 is the other layout the router launch is built for
    model = _draft(case)
    for stage in model.stages:
        stage.mlp.gate.e_score_correction_bias = torch.empty(
            PRO.n_routed_experts, dtype=torch.float32, device="meta"
        )
    assert ds.serves(model, PRO) == (True, [])
    model.stages[2].mlp.gate.e_score_correction_bias = torch.empty(
        PRO.n_routed_experts, dtype=torch.float16, device="meta"
    )
    ok, (why,) = ds.serves(model, PRO)
    assert why == (
        "stages 2: mlp.gate.e_score_correction_bias is float16 (384); the launches "
        "read bfloat16 or float32 (384)"
    )


# ---------------------------------------------------------------------------------
# the environment: every variable the serving recipe sets and every one the spec
# requires, and what keeps a server on which it differs off the span launches
# ---------------------------------------------------------------------------------
LAUNCHER = "SGLang's launcher refuses the server (the spec's Requirements.env)"
BOUND_REFUSED = "the launcher refuses the server (the spec's config_disable_reasons)"
SERVES = "layer_launch.serves answers no"
# The exclusion list: a variable that neither the launcher nor ``serves`` reads, why
# it cannot change a branch of a function the span launches stand in for, and where
# SGLang (the pinned one) reads it -- path prefixes under sglang/, () for nowhere --
# which the test below holds SGLang to
NOT_READ = "SGLang does not read it"
EXCLUDED = {
    "SGLANG_OPT_FP8_WO_A_FUSED_INVROPE": (
        "read once, where the attention decides use_fused_rope_quant, which is off on "
        "HIP whatever the variable says (`not _is_hip`)",
        ("srt/models/deepseek_v4.py",),
    ),
    "SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS": (
        "read where the radix cache frees a request's SWA slots outside its window: "
        "it changes which slots a later step is handed, never a layer's forward (the "
        "launches write the slots the step's metadata gives, as SGLang's kernels do)",
        ("srt/mem_cache/", "srt/arg_groups/"),
    ),
    "SGLANG_USE_ROCM700A": (
        "read by the DP attention's gather alone; attention DP keeps a server off the "
        "span launches (server_blockers)",
        ("srt/layers/dp_attention.py",),
    ),
    "SGLANG_OPT_USE_AITER_BATCHED_GEMM": (NOT_READ, ()),
    "SGLANG_HIP_DSV4_C4_INDEXER_ROWGROUP": (NOT_READ, ()),
    "SGLANG_ENABLE_UNIFIED_RADIX_TREE": (NOT_READ, ()),
    # the BLAS library of torch's own GEMMs and two settings of the ROCm runtime
    "TORCH_BLAS_PREFER_HIPBLASLT": (NOT_READ, ()),
    "HSA_NO_SCRATCH_RECLAIM": (NOT_READ, ()),
    "GPU_MAX_HW_QUEUES": (NOT_READ, ()),
}
ENVIRONMENT = {
    "SGLANG_USE_AITER": SERVES,
    "AITER_BF16_FP8_MOE_BOUND": BOUND_REFUSED,
    "SGLANG_HACK_FLASHMLA_BACKEND": LAUNCHER,
    "SGLANG_DSV4_UNIFIED_KV_FP8": LAUNCHER,
    "SGLANG_DSV4_FP4_EXPERTS": LAUNCHER,
    "SGLANG_DSV4_FP4_DEQUANT": LAUNCHER,
    "SGLANG_USE_AITER_MOE_GU_ITLV": LAUNCHER,
    "SGLANG_DSV4_COMPRESS_STATE_DTYPE": LAUNCHER,
    "SGLANG_SIMULATE_UNIFORM_EXPERTS": LAUNCHER,
    "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": LAUNCHER,
    **{name: why for name, (why, _) in EXCLUDED.items()},
}


def _recipe():
    """The serving tests' recipe (``test/e2e/deepseek_v4_server.py``), by its file."""
    import importlib.util
    from pathlib import Path

    # beside this file's directory in the tree; under the working directory where
    # this file is run from a copy (a comparison of two trees)
    for tests in (Path(__file__).resolve().parents[1], Path.cwd() / "test"):
        path = tests / "e2e" / "deepseek_v4_server.py"
        if path.is_file():
            break
    spec = importlib.util.spec_from_file_location("deepseek_v4_server_recipe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sglang_reads(name):
    """The files under sglang/ (but its tests and command tables) that name ``name``,
    less the declaration of SGLang's variables."""
    from pathlib import Path

    import sglang

    root = Path(sglang.__file__).parent
    found = set()
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(("test/", "cli/")) or rel == "srt/environ.py":
            continue
        if name in path.read_text(errors="replace"):
            found.add(rel)
    return found


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
def test_every_variable_of_the_recipe_and_of_the_spec_is_accounted_for():
    """A variable the recipe sets or the spec requires either keeps a server on which
    it differs off the span launches -- the launcher refuses it, or ``serves`` says no
    -- or is on the exclusion list with its reason. A new one must be placed."""
    named = set(_recipe().ENV) | set(dsv4.SPEC.requires.env)
    assert named == set(ENVIRONMENT), sorted(named ^ set(ENVIRONMENT))
    refused = {n for n, why in ENVIRONMENT.items() if why == LAUNCHER}
    assert refused == set(dsv4.SPEC.requires.env)
    # the recipe sets what the spec requires as the spec requires it
    from sglang.srt.environ import envs

    recipe = _recipe().ENV
    for name, want in dsv4.SPEC.requires.env.items():
        if name in recipe:
            assert recipe[name] == ("1" if want is True else str(want)), name
        assert hasattr(envs, name), name  # the launcher reads it there


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
@pytest.mark.parametrize("name", sorted(dsv4.SPEC.requires.env))
def test_the_launcher_refuses_a_server_on_which_a_required_variable_differs(
    monkeypatch, name
):
    """SGLang's launcher compares each variable of the spec's ``Requirements.env`` as
    its ``envs`` reads it with the required value, and refuses a server on which they
    differ (binding.monokernel_disable_reasons): the same comparison, here."""
    from sglang.srt.environ import envs

    want = dsv4.SPEC.requires.env[name]
    other = {True: "0", False: "1"}.get(want, "another")
    monkeypatch.setenv(name, "1" if want is True else "0" if want is False else want)
    assert getattr(envs, name).get() == want
    monkeypatch.setenv(name, other)
    assert getattr(envs, name).get() != want


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
def test_serves_says_no_where_a_variable_it_reads_differs(server):
    by_serves = {n for n, why in ENVIRONMENT.items() if why == SERVES}
    assert by_serves == {"SGLANG_USE_AITER"}
    # ... and the two variables of SGLang's online c128 compress, which the recipe
    # leaves unset: a case each of CASES
    shown = {
        name
        for case in CASES
        if case.steps and not case.refused and not case.spans
        for name, _ in case.env
    }
    assert shown == by_serves | {
        "SGLANG_OPT_USE_ONLINE_COMPRESS",
        "SGLANG_EXPERIMENTAL_ONLINE_C128_MTP",
    }
    for case in CASES:
        if case.env and case.steps and not case.refused:
            server(case)
            assert ll.serves(_model(case), PRO)[0] is False, case.name
    # the bound of aiter's MoE: the launcher's (the spec's config_disable_reasons)
    assert {n for c in CASES if c.refused for n, _ in c.env} == {
        n for n, why in ENVIRONMENT.items() if why == BOUND_REFUSED
    }


@pytest.mark.skipif(ll is None, reason="a tree before the span launches")
@pytest.mark.parametrize("name", sorted(EXCLUDED))
def test_an_excluded_variable_is_read_where_the_list_says(name):
    """The exclusion list's reasons rest on where SGLang reads a variable; an SGLang
    that reads one elsewhere fails here, and the variable must be placed again."""
    why, where = EXCLUDED[name]
    reads = _sglang_reads(name)
    assert (why == NOT_READ) == (where == ())
    assert all(rel.startswith(where) for rel in reads) if where else not reads, reads
    assert not where or reads, f"{name}: SGLang no longer reads it"
