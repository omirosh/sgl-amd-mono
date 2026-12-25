"""DeepSeek-V4-Pro's DSpark draft spec (``deepseek_v4/draft.py``) on CPU: registered,
routed to a batch's draft host on the server and for the draft its kernels are built
for (the draft's own decision), the draft's own forward everywhere else."""

import logging
import sys
import types
from types import SimpleNamespace as NS
from typing import NamedTuple

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.deepseek_v4 import draft as ds

PATH = "sgl_amd_mono.deepseek_v4.draft:SPEC"
# the module of the steps' metadata launch, which a build that made a host routes the
# draft steps to (the module itself imports AITER's kernels)
META = "sgl_amd_mono.deepseek_v4.verify_meta"
SERVES = ds.serves


@pytest.fixture
def meta(monkeypatch):
    """A stand-in of the metadata launch's module that records its installs."""
    import sgl_amd_mono.deepseek_v4 as package

    module = types.ModuleType(META)
    module.drafts = []
    module.install = lambda draft=False: module.drafts.append(draft)
    monkeypatch.setitem(sys.modules, META, module)
    monkeypatch.setattr(package, "verify_meta", module, raising=False)
    return module


class Key(NamedTuple):  # SGLang's ShapeKey, as the draft forward reads it
    batch_size: int
    tokens_per_request: int


def test_the_draft_spec_is_registered(monkeypatch):
    from sglang.kernels.plugin_kernels.amd import spec as amd_spec

    seen = []
    monkeypatch.setattr(amd_spec, "register", lambda **kw: seen.append(kw["path"]))
    monkeypatch.setattr(
        sgl_amd_mono, "_install_monokernel_resolution_hook", lambda: None
    )
    sgl_amd_mono.register_specs()
    assert sgl_amd_mono.SPECS[("DeepseekV4ForCausalLMDSpark", "deepseek_v4")] == PATH
    assert PATH in seen and "sgl_amd_mono.deepseek_v4.spec:SPEC" in seen


class _Host:
    def __init__(self, batch, decline=False):
        self.batch, self.decline, self.calls = batch, decline, 0
        self.why = "the stages are off"  # what a host that declines says of itself
        self.asked = []  # the batches its reason was asked for

    def forward(self, plan, input_ids, positions, forward_batch, input_embeds):
        self.calls += 1
        return None if self.decline else ("kernel", self.batch)

    def why_not(self, plan, input_ids, positions, input_embeds, forward_batch=None):
        self.asked.append(forward_batch)
        if isinstance(self.why, Exception):
            raise self.why
        return self.why if self.decline else None


@pytest.fixture
def hosts(monkeypatch, meta):
    made = {}
    name = "sgl_amd_mono.deepseek_v4.gfx950.test_t1.draft_host"
    module = types.ModuleType(name)

    def build(model, hf_config, ctx, batch):
        if made.get("refuse"):
            raise NotImplementedError(made["refuse"])
        made[batch] = _Host(batch)
        return made[batch]

    module.build = build
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        ds, "HOST_MODULE", "sgl_amd_mono.deepseek_v4.gfx950.test_{template}.draft_host"
    )
    monkeypatch.setattr(ds, "_tokens_per_request", lambda model: 6)
    # the server and the draft are the ones the draft's kernels are built for
    monkeypatch.setattr(ds, "serves", lambda model, hf_config: (True, []))
    return made


def test_a_batch_runs_its_host_or_the_drafts_own_forward(hosts, meta, caplog):
    calls = []
    model = NS(forward=lambda *a, **k: calls.append(a) or "sglang")
    ctx = NS(widths=(6, 12, 7), isa="gfx950", copies={}, deadline_s=1.0)
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
    assert sorted(draft.hosts) == [1] and sorted(hosts) == [1]
    assert "draft kernels at batches [1]" in caplog.text
    # the build that made a host routes the draft steps' metadata launch, and no other
    assert meta.drafts == [True]

    def step(batch):
        return draft.forward(NS(key=Key(batch, 6)), "ids", "pos", "fb")

    assert step(1) == ("kernel", 1)
    assert step(2) == "sglang"  # two requests a step: no host, the draft's own forward
    hosts[1].decline = True
    assert step(1) == "sglang" and draft.declined == {1: 1}  # the host declined
    assert hosts[1].calls == 2 and len(calls) == 2
    # a host that is not built: the draft's own forward at that batch, and the log says so
    hosts["refuse"] = "the stages are off"
    caplog.clear()
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
    assert draft.hosts == {} and "1: the stages are off" in caplog.text
    assert draft.forward(NS(key=Key(1, 6)), "ids", "pos", "fb") == "sglang"
    assert meta.drafts == [True]  # no host: nothing more routed


def test_the_entry_takes_a_graph_captures_call_and_no_other(hosts, meta, caplog):
    """A graph capture calls the draft's forward with the three positional arguments
    (``input_embeds`` by keyword at most): the step a host runs, and the host gets
    those four. SGLang's eager path also passes ``pp_proxy_tensors=None`` by keyword:
    not a host's step, whatever the keyword's value -- the draft's kernels run in
    captured graphs alone."""
    got, seen = [], []
    model = NS(forward=lambda *a, **k: seen.append((a, k)) or "sglang")
    ctx = NS(widths=(6,), isa="gfx950", copies={}, deadline_s=1.0)
    draft = ds._build(model, NS(), ctx)
    host = hosts[1]
    forward = host.forward
    host.forward = lambda *a: got.append(a) or forward(*a)
    plan, embeds = NS(key=Key(1, 6)), object()
    with caplog.at_level(logging.INFO):
        for args, kwargs, want in (
            (("ids", "pos", "fb"), {}, None),
            (("ids", "pos", "fb"), {"input_embeds": embeds}, embeds),
            (("ids", "pos", "fb", embeds), {}, embeds),
        ):
            got.clear()
            assert draft.forward(plan, *args, **kwargs) == ("kernel", 1), kwargs
            assert got == [(plan, "ids", "pos", "fb", want)], kwargs
    assert draft.declined == {} and not seen
    assert "run the draft's own forward" not in caplog.text
    # the eager path's call: SGLang's forward gets it as it was made, the host is not asked
    got.clear()
    for kwargs in (
        {"pp_proxy_tensors": None},
        {"pp_proxy_tensors": None, "get_embedding": False},
        {"input_embeds": embeds, "pp_proxy_tensors": None},
    ):
        assert draft.forward(plan, "ids", "pos", "fb", **kwargs) == "sglang", kwargs
        assert seen[-1] == (("ids", "pos", "fb"), kwargs)
    assert not got and draft.declined == {1: 3}


def test_a_built_host_that_does_not_take_a_step_says_why_once(hosts, meta, caplog):
    """A host that is built and does not take a step runs the draft's own forward and
    says why at the rank's first such step: the arguments the entry does not take --
    any beside a graph capture's --, else the host's own reason, asked with the
    call's batch."""
    seen = []
    model = NS(forward=lambda *a, **k: seen.append((a, k)) or "sglang")
    ctx = NS(widths=(6,), isa="gfx950", copies={}, deadline_s=1.0)
    plan = NS(key=Key(1, 6))
    head = (
        "monokernel deepseek_v4_dspark_draft_hip on gfx950: draft steps of batch size "
        "1 x 6 tokens run the draft's own forward ("
    )
    tail = "); said at this rank's first such step"

    def said():
        return [
            (r.levelno, r.getMessage())
            for r in caplog.records
            if "run the draft's own forward" in r.getMessage()
        ]

    proxy = object()
    for args, kwargs, names in (
        (("ids", "pos", "fb"), {"pp_proxy_tensors": None}, "pp_proxy_tensors"),
        (("ids", "pos", "fb"), {"pp_proxy_tensors": proxy}, "pp_proxy_tensors"),
        (("ids", "pos", "fb"), {"get_embedding": True}, "get_embedding"),
        (
            ("ids", "pos", "fb"),
            {"more": 1, "pp_proxy_tensors": None, "get_embedding": 1},
            "get_embedding, more, pp_proxy_tensors",
        ),
        (("ids", "pos", "fb", None, "x", "y"), {}, "2 more positional"),
        (("ids", "pos", "fb", None, "x"), {"z": 0}, "1 more positional, z"),
    ):
        caplog.clear()
        seen.clear()
        draft = ds._build(model, NS(), ctx)
        with caplog.at_level(logging.INFO):
            for _ in range(2):
                assert draft.forward(plan, *args, **kwargs) == "sglang"
        # the host was not asked, SGLang's forward got the call as it was made
        assert hosts[1].calls == 0 and draft.declined == {1: 2}
        assert seen == [(args, kwargs)] * 2
        assert said() == [
            (
                logging.WARNING,
                head + "the call has arguments the draft's kernels do not take: "
                f"{names}" + tail,
            )
        ], names
    # the host's own reason, and one that cannot be read
    for why, want in (
        ("input_embeds given", "input_embeds given"),
        (None, "the host declined the step"),
        (RuntimeError("no"), "its reason could not be read: RuntimeError"),
    ):
        caplog.clear()
        draft = ds._build(model, NS(), ctx)
        hosts[1].decline, hosts[1].why = True, why
        with caplog.at_level(logging.INFO):
            assert draft.forward(plan, "ids", "pos", "fb") == "sglang"
            assert draft.forward(plan, "ids", "pos", "fb") == "sglang"
        assert hosts[1].calls == 2
        assert [m for _, m in said()] == [head + want + tail]
        # asked at each declined step, with the call's batch: a new reason is said
        assert hosts[1].asked == ["fb", "fb"]
    # each reason is said once: another one at a later step, the first one again not
    caplog.clear()
    draft = ds._build(model, NS(), ctx)
    hosts[1].decline = True
    with caplog.at_level(logging.INFO):
        for why in (
            "stages off",
            "stages off",
            "other rows",
            "stages off",
            "other rows",
        ):
            hosts[1].why = why
            assert draft.forward(plan, "ids", "pos", "fb") == "sglang"
        assert (
            draft.forward(plan, "ids", "pos", "fb", pp_proxy_tensors=None) == "sglang"
        )
    assert [m for _, m in said()] == [
        head + "stages off" + tail,
        head + "other rows" + tail,
        head
        + "the call has arguments the draft's kernels do not take: pp_proxy_tensors"
        + tail,
    ]
    assert draft.declined == {1: 6}
    # ... up to a number of reasons: one that carried a step's numbers would fill the log
    caplog.clear()
    draft = ds._build(model, NS(), ctx)
    hosts[1].decline = True
    with caplog.at_level(logging.INFO):
        for n in range(ds.REASONS_SAID + 3):
            hosts[1].why = f"reason {n}"
            assert draft.forward(plan, "ids", "pos", "fb") == "sglang"
    assert len(said()) == ds.REASONS_SAID
    hosts[1].decline = False
    # a host that takes the step says nothing
    caplog.clear()
    draft = ds._build(model, NS(), ctx)
    with caplog.at_level(logging.INFO):
        assert draft.forward(plan, "ids", "pos", "fb") == ("kernel", 1)
    assert said() == [] and draft.declined == {}


def _server(monkeypatch, graphs: bool, tp: int = 1):
    """A server the span launches serve, with or without decode graphs, as the draft's
    decision reads it."""
    from sglang.srt import runtime_context

    monkeypatch.setattr(
        runtime_context,
        "get_spec",
        lambda: NS(speculative_draft_attention_backend=None),
    )
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: NS(tp_size=tp))
    monkeypatch.setattr(ds, "no_decode_graph", lambda: not graphs)


def test_a_server_without_decode_graphs_builds_no_draft_host(
    hosts, meta, monkeypatch, caplog
):
    """The draft's kernels run in captured graphs alone: a server that captures no
    decode graph is decided at the build, as one more of the draft's own reasons --
    no host, a line with the reason, every draft step the draft's own forward, and
    never a refused server."""
    _server(monkeypatch, graphs=False, tp=8)
    model = NS(sample_from_anchor=True, stages=[])
    assert ds.model_blockers(model, NS())[0] == ds.NO_GRAPH
    _server(monkeypatch, graphs=True, tp=8)
    assert ds.NO_GRAPH not in ds.model_blockers(model, NS())
    assert "captures no decode CUDA graph" in ds.NO_GRAPH
    assert "captured graphs alone" in ds.NO_GRAPH
    # through the build: the spec's own decision, beside the target's span launches
    _server(monkeypatch, graphs=False)
    monkeypatch.setattr(ds, "serves", SERVES)
    monkeypatch.setattr(ds.layer_launch, "_DECIDED", True)
    calls = []
    model = NS(
        forward=lambda *a, **k: calls.append((a, k)) or "sglang",
        sample_from_anchor=True,
        stages=[],
    )
    ctx = NS(widths=(6,), isa="gfx950", copies={}, deadline_s=1.0)
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
    assert draft.hosts == {} and not hosts and meta.drafts == []
    (line,) = [r.getMessage() for r in caplog.records]
    assert line.startswith(
        "monokernel deepseek_v4_dspark_draft_hip: the draft's own forward (the server "
        "captures no decode CUDA graph: the draft's kernels run in captured graphs alone"
    )
    assert "draft kernels at batches" not in caplog.text
    out = draft.forward(NS(key=Key(1, 6)), "ids", "pos", "fb", pp_proxy_tensors=None)
    assert out == "sglang"
    assert calls == [(("ids", "pos", "fb"), {"pp_proxy_tensors": None})]
    assert ds._model_disable_reasons(model, NS(), {}) == []  # no refusal


def test_whether_the_server_captures_decode_graphs_is_read_as_the_binding_reads_it(
    monkeypatch,
):
    from sglang.srt import runtime_context
    from sglang.srt.model_executor.cuda_graph_config import Backend

    def server(graph):
        monkeypatch.setattr(
            runtime_context, "get_exec", lambda: NS(graph=NS(cuda_graph_config=graph))
        )

    server(None)
    assert ds.no_decode_graph() is True
    server(NS(decode=NS(backend=Backend.DISABLED)))
    assert ds.no_decode_graph() is True
    for backend in (Backend.FULL, Backend.BREAKABLE):
        server(NS(decode=NS(backend=backend)))
        assert ds.no_decode_graph() is False
    # a configuration that cannot be read is no reason
    monkeypatch.setattr(runtime_context, "get_exec", lambda: 1 / 0)
    assert ds.no_decode_graph() is False


@pytest.mark.parametrize("decided", [False, None])
def test_on_another_server_the_draft_builds_nothing(
    hosts, meta, monkeypatch, caplog, decided
):
    # the target of this process was decided for the one-launch layer (another verify
    # width, PD disaggregation, a layer loaded another way, ...), or no target was
    # asked: no host is asked for, every draft step is the draft's own
    monkeypatch.setattr(ds, "serves", SERVES)  # the spec's own, not the fixture's
    monkeypatch.setattr(ds.layer_launch, "_DECIDED", decided)
    calls = []
    model = NS(forward=lambda *a, **k: calls.append((a, k)) or "sglang")
    ctx = NS(widths=(6, 7, 8), isa="gfx950", copies={}, deadline_s=1.0)
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
    assert draft.hosts == {} and not hosts and meta.drafts == []
    assert f"the draft's own forward ({ds.BESIDE})" in caplog.text
    for batch, tokens in ((1, 6), (1, 7), (1, 8)):
        out = draft.forward(NS(key=Key(batch, tokens)), "ids", "pos", "fb", None)
        assert out == "sglang"
    assert calls == [(("ids", "pos", "fb", None), {})] * 3
    assert ds._model_disable_reasons(model, NS(), {}) == []


def test_the_drafts_own_forward_gets_the_call_as_sglang_made_it(monkeypatch):
    """On another server a routed draft step is the draft's forward and nothing else:
    the same argument objects, positional and by name, and its result itself."""
    monkeypatch.setattr(ds.layer_launch, "_DECIDED", False)
    result, seen = object(), []

    def forward(*args, **kwargs):
        seen.append((args, kwargs))
        return result

    ctx = NS(widths=(6, 7, 8), isa="gfx950", copies={}, deadline_s=1.0)
    draft = ds._build(NS(forward=forward), NS(), ctx)
    ids, positions, batch, embeds, extra, named = (object() for _ in range(6))
    # the first is SGLang's call: the embeds left to their default
    for args, kwargs in (
        ((ids, positions, batch), {}),
        ((ids, positions, batch, embeds), {}),
        ((ids, positions), {"forward_batch": batch, "input_embeds": embeds}),
        ((ids, positions, batch, embeds, extra), {"more": named}),
    ):
        seen.clear()
        assert draft.forward(NS(key=Key(1, 7)), *args, **kwargs) is result
        ((got_args, got_kwargs),) = seen
        assert len(got_args) == len(args) and set(got_kwargs) == set(kwargs)
        assert all(a is b for a, b in zip(got_args, args))
        assert all(got_kwargs[name] is value for name, value in kwargs.items())
    assert draft.declined == {} and draft.seen == set()


def test_on_another_server_nothing_of_the_draft_is_made(monkeypatch, caplog):
    """No module of the draft's kernels is imported, no host built or attached, no
    sampler offered, no metadata launch routed and no tensor made: the build keeps
    the draft's forward, alone."""
    monkeypatch.setattr(ds.layer_launch, "_DECIDED", False)

    def never(what):
        def fail(*args, **kwargs):
            raise AssertionError(f"{what} on another server")

        return fail

    monkeypatch.setattr(ds.importlib, "import_module", never("a module was imported"))
    monkeypatch.setattr(ds, "_host_module", never("a draft host was asked for"))
    monkeypatch.setattr(ds, "_tokens_per_request", never("the draft's block was read"))
    for make in ("empty", "zeros", "ones", "full", "tensor", "arange"):
        monkeypatch.setattr(torch, make, never(f"torch.{make}"))
    before = set(sys.modules)
    model = NS(forward=lambda *args, **kwargs: "sglang")
    theirs = model.forward
    ctx = NS(widths=(6, 7, 8), isa="gfx950", copies={}, deadline_s=1.0)
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
        assert draft.forward(NS(key=Key(1, 6)), "ids", "pos", "fb") == "sglang"
    assert draft.hosts == {} and draft.sglang_forward is theirs
    # the model is as SGLang made it: no sampler entry, its forward its own
    assert vars(model) == {"forward": theirs} and ctx.copies == {}
    made = {name for name in set(sys.modules) - before if "deepseek_v4" in name}
    assert made == set(), sorted(made)
    assert caplog.text.count("the draft's own forward") == 1  # the build's one line


def test_every_draft_block_the_target_takes_has_a_width():
    # SGLang routes a spec's widths that hold whole requests and refuses a server it
    # finds none for: the target's spec takes verifies of 5 to 8 tokens a request, a
    # draft block of one row less (or as many, where the anchor is not sampled)
    from sgl_amd_mono.deepseek_v4.gfx950.config import MAX_TOKENS

    widths = ds.SPEC.widths("gfx950")
    assert widths == tuple(range(1, MAX_TOKENS + 1))
    for k in range(MAX_TOKENS // 2 + 1, MAX_TOKENS + 1):
        for rows in (k - 1, k):
            assert [w for w in widths if w % rows == 0], (k, rows)


# ---------------------------------------------------------------------------------
# under the check hook: each stage as SGLang loaded it, for the log
# ---------------------------------------------------------------------------------
class _Stage(torch.nn.Module):
    """A draft stage of real modules, small: a projection aiter shuffled with its
    block scale hung on it, and the MoE of a layer routed by its gate."""

    def __init__(self):
        super().__init__()
        held = dict(requires_grad=False)
        attn, moe = torch.nn.Module(), torch.nn.Module()
        attn.compress_ratio, attn.q_head_norm = 0, True
        attn.wq_b = torch.nn.Linear(4, 4, bias=False)
        attn.wq_b.weight.is_shuffled = True
        attn.wq_b.weight.weight_scale_inv = torch.ones(2)
        attn.wo_b = torch.nn.Linear(4, 4, bias=False)
        attn.wo_b.reduce_results, attn.wo_b.parallel_group = True, "attn_tp"
        attn.freqs_cis = torch.ones(3, dtype=torch.complex64)  # a plain attribute
        moe.is_hash, moe.reduce_results = False, True
        moe.gate = torch.nn.Linear(4, 4, bias=False)
        moe.gate.e_score_correction_bias = torch.nn.Parameter(
            torch.zeros(4, dtype=torch.bfloat16), **held
        )
        moe.topk = torch.nn.Identity()
        moe.experts = torch.nn.Module()
        moe.experts.w13_weight = torch.nn.Parameter(
            torch.zeros(5, 4, 8, dtype=torch.uint8), **held
        )
        moe.experts.w13_weight.is_shuffled = True
        moe.experts.reduce_results = False
        self.self_attn, self.mlp = attn, moe
        self.hc_attn_scale = torch.nn.Parameter(torch.zeros(3), **held)


def _stage_lines(text):
    """{stage: its record} of the build's ``stage <i> as loaded`` lines."""
    import json

    got = {}
    for line in text.splitlines():
        head, mark, said = line.partition(" as loaded: ")
        if mark and f"monokernel {ds.SPEC.name}: stage " in head:
            got[int(head.rsplit("stage ", 1)[1])] = json.loads(said)
    return got


def test_under_the_check_hook_the_build_logs_each_stage_as_loaded(
    hosts, meta, monkeypatch, caplog
):
    from sglang.srt import runtime_context

    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: NS(tp_rank=5, tp_size=8)
    )
    stages = [_Stage(), _Stage(), _Stage()]
    # a stage loaded another way, and one whose MoE cannot be read
    stages[1].mlp.gate.e_score_correction_bias = torch.nn.Parameter(
        torch.zeros(4), requires_grad=False
    )
    stages[1].mlp.experts.w13_weight.is_shuffled = False
    del stages[2].mlp.experts
    model = NS(stages=stages, forward=lambda *a, **k: "sglang")
    ctx = NS(widths=(6,), isa="gfx950", copies={}, deadline_s=1.0)
    before = [
        {k: (tuple(v.shape), v.dtype) for k, v in s.state_dict().items()}
        for s in stages
    ]
    # without the hook: no record
    with caplog.at_level(logging.INFO):
        ds._build(model, NS(), ctx)
    assert _stage_lines(caplog.text) == {}
    caplog.clear()
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
    got = _stage_lines(caplog.text)
    assert sorted(got) == [0, 1, 2]
    # the record decides nothing: the build is the one without it
    assert sorted(draft.hosts) == [1] and meta.drafts == [True, True]
    first = got[0]
    assert (first["stage"], first["rank"]) == (0, 5)
    attn, moe = first["attn"], first["moe"]
    # as a layer of the target is said: shape and dtype by SGLang's name, the
    # loader's marks, the modules' plain facts
    assert attn["shapes"]["self_attn.wq_b.weight"] == [[4, 4], "torch.float32"]
    assert attn["shapes"]["self_attn.wq_b.weight@weight_scale_inv"][0] == [2]
    assert attn["shapes"]["self_attn.@freqs_cis"] == [[3], "torch.complex64"]
    assert attn["shapes"]["hc_attn_scale"] == [[3], "torch.float32"]
    assert attn["param_attrs"] == {"self_attn.wq_b.weight": {"is_shuffled": True}}
    facts = attn["attn_scalars"]
    assert facts["compress_ratio"] == 0 and facts["q_head_norm"] is True
    assert not any(name.startswith("mlp.") for name in attn["shapes"])
    wo_b = first["wo_b"]
    assert wo_b["reduce_results"] is True and wo_b["parallel_group"] == "attn_tp"
    assert moe["shapes"]["gate.e_score_correction_bias"] == [[4], "torch.bfloat16"]
    assert moe["shapes"]["experts.w13_weight"] == [[5, 4, 8], "torch.uint8"]
    assert moe["param_attrs"] == {"experts.w13_weight": {"is_shuffled": True}}
    assert moe["is_hash"] is False and moe["moe"]["reduce_results"] is True
    assert moe["experts"]["reduce_results"] is False
    # the stage loaded another way says so; the one that cannot be read says why,
    # and its attention half is recorded all the same
    other = got[1]["moe"]
    assert other["shapes"]["gate.e_score_correction_bias"] == [[4], "torch.float32"]
    assert other["param_attrs"] == {"experts.w13_weight": {"is_shuffled": False}}
    assert list(got[2]["moe"]) == ["not recorded"]
    assert got[2]["moe"]["not recorded"].startswith("AttributeError: ")
    assert got[2]["attn"]["shapes"] == attn["shapes"]
    # nothing of a stage is changed
    assert before[:2] == [
        {k: (tuple(v.shape), v.dtype) for k, v in s.state_dict().items()}
        for s in stages[:2]
    ]


def test_a_draft_that_cannot_be_recorded_is_built_all_the_same(
    hosts, meta, monkeypatch, caplog
):
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")

    class Stages:  # a model whose stages cannot be walked
        def __iter__(self):
            raise RuntimeError("no stages here")

    model = NS(stages=Stages(), forward=lambda *a, **k: "sglang")
    ctx = NS(widths=(6,), isa="gfx950", copies={}, deadline_s=1.0)
    with caplog.at_level(logging.INFO):
        draft = ds._build(model, NS(), ctx)
    said = "the stages as loaded were not recorded (RuntimeError: no stages here)"
    assert said in caplog.text
    assert sorted(draft.hosts) == [1] and meta.drafts == [True]
    # a process whose TP rank is not written: the stages are recorded without it
    model.stages = [_Stage()]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        ds._build(model, NS(), ctx)
    (got,) = _stage_lines(caplog.text).values()
    assert list(got["rank"]) == ["not recorded"] and "shapes" in got["attn"]


def test_the_draft_spec_declares_the_bounds_of_its_launches():
    """The bounds of the draft launches' outputs are the spec's. The kernel tests read them
    from it (``check_draft_chain.bound``, ``check_ffn``, ``check_draft_markov``) and keep no
    value of a launch's own: the chain test's table holds the chain's gates alone."""
    import ast
    import pathlib

    declared = dict(ds.NUMERICS.bounds)
    assert ds.NUMERICS.kind is ds.NumericsKind.TOLERANCE
    assert declared == {
        "embed.x4.max_abs": 0.0,
        "boundary.out.rel": 1e-3,
        "boundary.unfused_x.rel": 0.0055,
        "boundary.unfused.rel": 1e-4,
        "boundary.unfused_stat.rel": 3e-5,
        "attn.fp8.rel": 1e-3,
        "attn.step.rel": 5e-4,
        "attn.attend.rel": 1e-3,
        "attn.rows.rel": 2e-3,
        "attn.out.rel": 1e-2,
        "tail.attn_out.rel": 2e-3,
        "ffn.moe.cosine": 0.9999,
        "ffn.moe.rel": 0.015,
        "markov.tokens.max_abs": 0.0,
        "markov.step_logits.max_abs": 0.0,
    }
    checks = pathlib.Path(__file__).resolve().parents[1] / "kernels" / "deepseek_v4"
    chain = (checks / "check_draft_chain.py").read_text()
    table = next(
        node.value
        for node in ast.parse(chain).body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "BOUNDS" for target in node.targets)
    )
    own = [key.value for key in table.keys]
    assert own and all(name.startswith("chain.") for name in own)
    assert not set(own) & set(declared)
    # each declared bound is named where a kernel test of the draft reads or derives it
    texts = chain + "".join(
        (checks / name).read_text()
        for name in ("check_draft_markov.py", "check_ffn.py")
    )
    assert [name for name in declared if name not in texts] == []
