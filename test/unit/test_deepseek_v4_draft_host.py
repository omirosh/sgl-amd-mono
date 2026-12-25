"""DeepSeek-V4-Pro's draft host (``gfx950/t1/draft_host.py``) on CPU: which steps the
stages' launches take -- a graph capture's and its warm-up's, never an eager step of real
tokens -- and the first routed step's check at the warm-up, with the launches and the
ring rows stood in for."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

import sgl_amd_mono


def _host_module():
    """``gfx950/t1/draft_host.py`` by its file: the module itself needs no kernel
    (its package's ``__init__`` imports AITER, which a CPU job does not have)."""
    path = Path(sgl_amd_mono.__file__).parent / "deepseek_v4/gfx950/t1/draft_host.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_t1_draft_host", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dh = _host_module()
ROWS, H = dh.ROWS, 16
KEY = NS(batch_size=1, tokens_per_request=ROWS)
GUARD = {"attn_core": [0, 0, 0], "embed": [0, 0, 0], "boundary": 0, "tail": 0, "ffn": 0}


class _Stages:
    """The stages' launches: what they give, and their guard words. ``order``: the
    ranks' agreement on the embedding's shards (``resolve``), SGLang's forward and
    the launches, as a step made them."""

    def __init__(self, out, errors=None):
        self.out, self.calls, self.order = out, 0, []
        self._errors = dict(GUARD) if errors is None else errors

    def resolve(self):
        self.order.append("the shards' agreement")

    def forward(self, input_ids, positions, forward_batch):
        self.calls += 1
        self.order.append("the launches")
        return self.out

    def errors(self):
        return self._errors


def _batch(real=ROWS, cpu=ROWS):
    """A draft step's batch: its counts of real rows on the device and on the host."""
    return NS(
        forward_mode=NS(name="TARGET_VERIFY"),
        batch_size=1,
        num_token_non_padded=torch.tensor(real, dtype=torch.int32),
        global_num_token_non_padded=torch.tensor(real, dtype=torch.int32),
        global_num_token_non_padded_cpu=cpu,
    )


@pytest.fixture
def host(monkeypatch):
    """``host(sglang, ours, errors)``: a draft host whose own forward gives ``sglang``
    and whose launches give ``ours``; every rank is this one, and the ring rows both
    write are the hidden states' first row."""
    monkeypatch.setattr(dh, "_agree", lambda ok: ok)
    monkeypatch.setattr(dh, "_backend_why_not", lambda: None)  # the dsv4 backend
    made = {}

    def build(sglang, ours, errors=None):
        calls = []

        stages = _Stages(ours, errors)

        def stock(input_ids, positions, forward_batch):
            calls.append(forward_batch)
            stages.order.append("SGLang's forward")
            made["ring"] = sglang[:1].clone()
            return NS(hidden_states=sglang)

        real = stages.forward

        def launches(*args):
            made["ring"] = ours[:1].clone()
            return real(*args)

        stages.forward = launches
        monkeypatch.setattr(dh, "_ring_rows", lambda model, rows: [made["ring"]])
        h = dh.DraftHost(NS(forward=stock), stages)
        h.stock_calls = calls
        return h

    return build


def _step(h, batch):
    ids = torch.arange(ROWS)
    return h.forward(NS(key=KEY), ids, torch.arange(ROWS, dtype=torch.int64), batch)


def _unwritten(batch, before):
    """Nothing of SGLang's batch was written: the same tensors, never written in
    place, and the host's count as it was."""
    tensors, versions, cpu = before
    for name, t in tensors.items():
        assert getattr(batch, name) is t and t._version == versions[name], name
    assert batch.global_num_token_non_padded_cpu == cpu


def _before(batch):
    tensors = {n: getattr(batch, n) for n in dh.NON_PADDED_TENSORS}
    versions = {n: t._version for n, t in tensors.items()}
    return tensors, versions, batch.global_num_token_non_padded_cpu


def _capturing(monkeypatch, on=True):
    """As inside a CUDA graph capture (or back outside one)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: on)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: on)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)


def test_an_eager_step_of_real_tokens_is_the_drafts_own_forward(
    host, caplog, monkeypatch
):
    """The launches run in captured graphs alone. An eager step whose rows are real
    tokens is declined with its reason -- before the first-step check and after it --
    and decides nothing: the warm-up that follows is still checked, and the capture
    runs the launches."""
    g = torch.Generator().manual_seed(3)
    sglang = torch.randn(ROWS, H, generator=g)
    h, real = host(sglang, sglang * 1.001), _batch()
    ids, pos = torch.arange(ROWS), torch.arange(ROWS, dtype=torch.int64)
    before = _before(real)
    with caplog.at_level(logging.INFO):
        assert _step(h, real) is None
    # nothing ran, nothing was decided, nothing was said here (the entry says it)
    assert h.stages.calls == 0 and not h.stock_calls and not h.checked
    assert h.stages.order == []  # (no agreement either: the ranks made no collective)
    assert h.stages is not None and not caplog.records
    assert h.why_not(NS(key=KEY), ids, pos, None, real) == dh.EAGER
    assert "captured graphs alone" in dh.EAGER
    _unwritten(real, before)
    # the graph runner's warm-up: checked, agreed
    assert _step(h, _batch(0, 0)).hidden_states is h.stages.out
    assert h.checked and h.stages.calls == 1 and len(h.stock_calls) == 1
    assert h.why_not(NS(key=KEY), ids, pos, None, _batch(0, 0)) is None
    # an eager step of real tokens after it: still the draft's own
    assert _step(h, real) is None and h.stages.calls == 1
    assert h.why_not(NS(key=KEY), ids, pos, None, real) == dh.EAGER
    # the capture itself runs the launches, whatever its batch says
    _capturing(monkeypatch)
    assert h.why_not(NS(key=KEY), ids, pos, None, real) is None
    assert _step(h, real).hidden_states is h.stages.out and h.stages.calls == 2
    _capturing(monkeypatch, on=False)
    # and so does another warm-up, unchecked
    assert _step(h, _batch(0, 0)).hidden_states is h.stages.out
    assert h.stages.calls == 3 and len(h.stock_calls) == 1
    # the ranks agreed on the embedding's shards once, at the first routed step, before
    # anything of it ran; the capture and the later steps asked no rank
    assert h.stages.order == [
        "the shards' agreement",
        "SGLang's forward",
        "the launches",
        "the launches",
        "the launches",
    ]


def test_a_capture_with_no_warm_up_before_it_keeps_the_drafts_own_forward(
    host, caplog, monkeypatch
):
    """Inside a capture nothing can be checked first: the stages are dropped, and said."""
    h = host(torch.zeros(ROWS, H), torch.zeros(ROWS, H))
    stages = h.stages
    _capturing(monkeypatch)
    with caplog.at_level(logging.INFO):
        assert _step(h, _batch(0, 0)) is None
    assert h.stages is None and stages.calls == 0 and not h.stock_calls
    assert stages.order == []  # no launch to come: the shards are not agreed on
    (line,) = [r.getMessage() for r in caplog.records]
    assert line == (
        "monokernel deepseek_v4_dspark_draft_hip: the draft's stages stay SGLang's at "
        "batch 1 (first step on this or another rank: no eager step before the graph "
        "capture)"
    )
    _capturing(monkeypatch, on=False)
    ids, pos = torch.arange(ROWS), torch.arange(ROWS, dtype=torch.int64)
    why = h.why_not(NS(key=KEY), ids, pos, None, _batch(0, 0))
    assert (
        why == "the stages are off (first step: no eager step before the graph capture)"
    )


def test_the_host_compares_no_value_of_a_step():
    """No bound on the launches' values against the draft's own forward lives in the
    host: the kernel tests hold each launch, the acceptance rate the chain."""
    for name in ("X4_COS", "X4_REL", "RING_COS", "_gate"):
        assert not hasattr(dh, name), name


@pytest.mark.parametrize("real, cpu", [(0, 0), (ROWS, None), (0, ROWS)])
def test_a_graph_captures_warm_up_holds_no_value_and_says_so(host, caplog, real, cpu):
    """The batch says that rows of the step are no real tokens and SGLang's side is all
    zero: the check holds finiteness and the guard words, prints no closeness and
    writes nothing of the batch."""
    ours = torch.full((ROWS, H), 3.0)
    h, batch = host(torch.zeros(ROWS, H), ours), _batch(real, cpu)
    before = _before(batch)
    with caplog.at_level(logging.INFO):
        out = _step(h, batch)
    assert out.hidden_states is ours
    (line,) = [r.getMessage() for r in caplog.records]
    assert line.startswith(
        "monokernel deepseek_v4_dspark_draft_hip: the draft's stages run their launches "
        "at batch 1 (first step: values not compared: the batch says that rows of the "
        "step are no real tokens (a graph capture's warm-up), which SGLang's forward "
        "skips; finite True; guard {"
    )
    assert " cos " not in line and " rel " not in line
    assert "|ours| 29.4, |SGLang's| 0)" in line
    _unwritten(batch, before)


@pytest.mark.parametrize("what", ["a guard word", "a value that is not finite"])
def test_a_warm_up_whose_launches_fail_keeps_the_drafts_own_forward(host, caplog, what):
    ours = torch.full((ROWS, H), 3.0)
    errors = None
    if what == "a guard word":
        errors = {**GUARD, "tail": 4}
    else:
        ours[2, 5] = float("nan")
    h = host(torch.zeros(ROWS, H), ours, errors)
    with caplog.at_level(logging.INFO):
        assert _step(h, _batch(0, 0)) is None
    assert "the draft's stages stay SGLang's at batch 1" in caplog.text
    assert "values not compared" in caplog.text
    assert ("finite False" in caplog.text) == (what != "a guard word")


def test_a_launch_that_raises_is_a_disagreement(host, caplog):
    h = host(torch.zeros(ROWS, H), torch.zeros(ROWS, H))
    stages = h.stages

    def fails(*args):
        raise RuntimeError("a launch that does not load")

    h.stages.forward = fails
    with caplog.at_level(logging.INFO):
        assert _step(h, _batch(0, 0)) is None
    assert "RuntimeError: a launch that does not load" in caplog.text
    assert h.stages is None  # dropped for the server's life
    # the shards' agreement is a collective of its own, made before what raised
    assert stages.order == ["the shards' agreement", "SGLang's forward"]


def test_the_shards_agreement_is_made_where_no_rank_can_have_left(host):
    """The agreement on the embedding's shards is a collective: it comes before
    SGLang's forward and the launches, outside what a rank may raise in, so a rank
    whose forward raises at the first routed step has made it like the others."""
    h = host(torch.zeros(ROWS, H), torch.zeros(ROWS, H))
    stages = h.stages

    def fails(*args):
        raise RuntimeError("SGLang's forward fails on this rank")

    h.stock = fails
    assert _step(h, _batch(0, 0)) is None and h.stages is None
    assert stages.order == ["the shards' agreement"] and stages.calls == 0

    def refuses():
        raise RuntimeError("the group is gone")

    # ... and a collective that fails is not a disagreement to vote on: it is raised
    h = host(torch.zeros(ROWS, H), torch.zeros(ROWS, H))
    h.stages.resolve = refuses
    with pytest.raises(RuntimeError, match="the group is gone"):
        _step(h, _batch(0, 0))


def test_any_other_call_is_the_drafts_own(host):
    h = host(torch.zeros(ROWS, H), torch.zeros(ROWS, H))
    ids, pos = torch.arange(ROWS), torch.arange(ROWS, dtype=torch.int64)
    # on a graph capture's warm-up, a step the host takes: what declines each of these
    # calls is the call itself (an eager step of real tokens is declined whatever it is)
    warm = _batch(0, 0)
    assert h.why_not(NS(key=KEY), ids, pos, None, warm) is None
    two = NS(key=NS(batch_size=2, tokens_per_request=ROWS))
    assert (
        h.why_not(two, ids, pos, None, warm)
        == f"2 x {ROWS} rows (built for 1 x {ROWS})"
    )
    assert h.forward(two, ids, pos, warm) is None
    assert h.why_not(NS(key=KEY), ids, pos, ids, warm) == "input_embeds given"
    assert h.forward(NS(key=KEY), ids, pos, warm, input_embeds=ids) is None
    assert h.why_not(NS(key=KEY), ids[:3], pos[:3], None, warm).startswith(
        "input_ids (3,), positions (3,)"
    )
    assert h.forward(NS(key=KEY), ids[:3], pos[:3], warm) is None
    assert h.why_not(NS(key=KEY), ids, pos.to(torch.int32), None, warm) is not None
    assert h.stages.calls == 0 and not h.stock_calls and not h.checked


def test_a_draft_runner_on_another_attention_backend_keeps_its_own_forward(
    host, monkeypatch, caplog
):
    """The backend a draft runner's steps run on is known at a step. Another one than
    the launches read: nothing is launched, no rank is asked, the draft's own forward
    serves for the server's life -- and the server is not refused."""
    h = host(torch.zeros(ROWS, H), torch.zeros(ROWS, H))
    why = (
        "the draft's steps run on the triton attention backend; the launches read the "
        "dsv4 backend's unified KV"
    )
    monkeypatch.setattr(dh, "_backend_why_not", lambda: why)

    def never(ok):
        raise AssertionError("a collective for a step that launches nothing")

    monkeypatch.setattr(dh, "_agree", never)
    stages = h.stages
    with caplog.at_level(logging.INFO):
        assert _step(h, _batch(0, 0)) is None and _step(h, _batch(0, 0)) is None
    assert h.stages is None and stages.calls == 0 and not h.stock_calls
    assert stages.order == []  # (nor asked about the embedding's shards)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "monokernel deepseek_v4_dspark_draft_hip: the draft's stages stay SGLang's at "
        f"batch 1 ({why})"
    ]


@pytest.mark.parametrize(
    "runner, configured, why",
    [
        ("dsv4", "dsv4", None),
        (None, "dsv4", None),  # no backend of the runner's own: the server's
        ("triton", "dsv4", "the triton attention backend"),
        (None, "fa3", "the fa3 attention backend"),
    ],
)
def test_the_steps_backend_is_read_as_sglangs_dispatch_reads_it(
    monkeypatch, runner, configured, why
):
    from sglang.srt import runtime_context
    from sglang.srt.model_executor import forward_context

    backend = NS(decode_attention_backend_str=runner)
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(
        runtime_context, "attention_backends", lambda: (None, configured)
    )
    said = dh._backend_why_not()
    assert (said is None) if why is None else (why in said and "the dsv4" in said)
