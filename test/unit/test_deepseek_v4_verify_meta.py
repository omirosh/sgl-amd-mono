"""CPU tests of sgl_amd_mono.deepseek_v4.verify_meta: the arena layout, the routing install / uninstall, and the
refusals of steps the fused build does not cover (the bitwise checks need a GPU: test/kernels/deepseek_v4/
check_verify_meta.py)."""

import types

import pytest
import torch

from sgl_amd_mono.deepseek_v4.verify_meta import glue, host, layout

CFG = dict(
    page_size=256,
    row_width=1048576 + 256,
    num_slots=9,
    pool_tokens=1 << 22,
    win=128,
    ring=134,
    index_topk=1024,
    ring_c4=16,
    ring_c128=256,
    num_draft=7,
)


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("B", [1, 2, 3, 4])
def test_arena_layout(B, draft):
    p = layout.plan_from_cfg(CFG, B, draft=draft)
    offs, sizes = layout.offsets(p)
    spans = {0: [], 1: []}
    for name, (a, o, dt, shp) in offs.items():
        assert o % layout.ALIGN == 0, name
        n = 1
        for d in shp:
            n *= d
        nbytes = n * torch.empty((), dtype=dt).element_size()
        assert (a == 1) == (dt == torch.int64), name
        spans[a].append((o, o + nbytes, name))
    for a, ss in spans.items():
        ss.sort()
        for (o0, e0, n0), (o1, _, n1) in zip(ss, ss[1:]):
            assert e0 <= o1, (n0, n1)
        if ss:
            assert ss[-1][1] <= sizes[a]
    assert offs["page_table"][3] == (B * p.D, p.num_cols)
    if not draft:
        assert offs["c128_page_indices"][3] == (B * 7, -(-p.num_cols * 2 // 64) * 64)
        assert offs["cta_info"][3] == (max(1024, B * 7), 6)


def test_install_wraps_and_unwraps(monkeypatch):
    import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as hip

    cls = hip.DeepseekV4HipRadixBackend
    # a spec build earlier in the session may have installed it
    was = set(glue._ROUTED) if glue._INSTALLED else None
    while glue._INSTALLED:
        glue.uninstall()
    orig = cls.init_forward_metadata_in_graph
    try:
        glue.install()
        routed = cls.init_forward_metadata_in_graph
        assert routed is not orig and routed.__wrapped__ is orig
        assert glue._ROUTED == {"target verify"}  # the target's build: its steps
        glue.install(draft=True)  # the draft's build; the method is wrapped once
        assert cls.init_forward_metadata_in_graph is routed
        assert glue._ROUTED == {"target verify", "draft"}
        glue.uninstall()
        assert cls.init_forward_metadata_in_graph is orig and glue._ROUTED == set()
    finally:
        while glue._INSTALLED:
            glue.uninstall()
        for kind in was or ():
            glue.install(draft=kind == "draft")


def test_each_models_steps_are_routed_by_its_own_build(monkeypatch):
    """The target's build routes the verify steps and the draft's build the draft
    steps: a model whose build did not install the routing keeps SGLang's method,
    whatever the other model's build did."""
    fused, stock = [], []
    monkeypatch.setattr(glue.mdfused, "why_not", lambda be, fb, raw: None)
    monkeypatch.setattr(
        glue.mdfused, "in_graph", lambda be, fb: fused.append(be.is_draft_worker)
    )
    monkeypatch.setattr(glue, "_served", lambda be, fb: True)
    monkeypatch.setattr(glue, "agreed", lambda piece, why: True)
    monkeypatch.setattr(glue.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(glue, "STATS", {"fused": 0, "sglang": 0, "why": {}})
    monkeypatch.setattr(glue, "_is_raw", lambda raw: True)  # raw verify metadata
    raw = types.SimpleNamespace(seq_lens=torch.ones(1, dtype=torch.int64))

    def orig(be, fb):
        stock.append(be.is_draft_worker)

    def step(draft):
        be = types.SimpleNamespace(forward_metadata=raw, is_draft_worker=draft)
        glue._in_graph(orig, be, types.SimpleNamespace())

    for routed, want_fused, want_stock in (
        (set(), [], [False, True]),
        ({"target verify"}, [False], [True]),
        ({"draft"}, [True], [False]),
        ({"target verify", "draft"}, [False, True], []),
    ):
        monkeypatch.setattr(glue, "_ROUTED", routed)
        fused.clear()
        stock.clear()
        step(False)
        step(True)
        assert (fused, stock) == (want_fused, want_stock), routed
    assert glue.STATS["why"] == {"this model's steps are not routed": 4}


def test_a_verify_step_the_monokernel_forward_does_not_serve_keeps_sglangs_build(
    monkeypatch,
):
    """The target's metadata launch is made for a step the monokernel forward runs: a
    verify step whose graph that forward does not serve keeps SGLang's build, and its
    reason is counted. The draft's steps are not asked that (the draft's own build
    routes them)."""
    fused, stock, served = [], [], [False]
    monkeypatch.setattr(glue.mdfused, "why_not", lambda be, fb, raw: None)
    monkeypatch.setattr(
        glue.mdfused, "in_graph", lambda be, fb: fused.append(be.is_draft_worker)
    )
    monkeypatch.setattr(glue, "_served", lambda be, fb: served[0])
    monkeypatch.setattr(glue, "agreed", lambda piece, why: True)
    monkeypatch.setattr(glue.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(glue, "STATS", {"fused": 0, "sglang": 0, "why": {}})
    monkeypatch.setattr(glue, "_ROUTED", {"target verify", "draft"})
    monkeypatch.setattr(glue, "_is_raw", lambda raw: True)  # raw verify metadata
    raw = types.SimpleNamespace(seq_lens=torch.ones(1, dtype=torch.int64))

    def step(draft):
        be = types.SimpleNamespace(forward_metadata=raw, is_draft_worker=draft)
        glue._in_graph(
            lambda be, fb: stock.append(be.is_draft_worker), be, types.SimpleNamespace()
        )

    step(False)  # a verify step the monokernel forward does not serve
    assert (fused, stock) == ([], [False])
    assert glue.STATS["why"] == {"step not served by the monokernel forward": 1}
    step(True)  # the draft's step: not asked
    assert (fused, stock) == ([True], [False])
    served[0] = True
    step(False)  # ... and a verify step it serves
    assert (fused, stock) == ([True, False], [False])
    assert glue.STATS == {
        "fused": 2,
        "sglang": 1,
        "why": {"step not served by the monokernel forward": 1},
    }


def test_an_eager_verify_step_says_once_that_its_metadata_is_sglangs_build(
    monkeypatch, caplog
):
    """SGLang hands raw verify metadata on its graph path alone: a verify step it runs
    eagerly comes with its metadata built, and the fused build is not asked -- by
    design. Of a model whose steps are routed that is said on the rank, once; any
    other reason at such a step is a fallback, and said as one. A prefill's or a
    decode's eager call, and a model that is not routed, say nothing."""
    import logging

    from sglang.srt.model_executor.forward_mode import ForwardMode

    stock = []
    reason = ["not raw verify metadata"]
    monkeypatch.setattr(glue.mdfused, "why_not", lambda be, fb, raw: reason[0])
    monkeypatch.setattr(glue.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(glue, "STATS", {"fused": 0, "sglang": 0, "why": {}})
    monkeypatch.setattr(glue, "_LOGGED", set())
    monkeypatch.setattr(glue, "_ROUTED", {"target verify"})

    def step(mode, draft=False):
        be = types.SimpleNamespace(forward_metadata=object(), is_draft_worker=draft)
        glue._in_graph(
            lambda be, fb: stock.append(mode),
            be,
            types.SimpleNamespace(forward_mode=mode),
        )

    def said():
        return [
            r.getMessage()
            for r in caplog.records
            if "outside a captured graph" in r.getMessage()
        ]

    tail = "; said at this rank's first such step"
    by_design = (
        "DSV4 verify metadata: %s steps outside a captured graph are SGLang's build by "
        "design (not raw verify metadata: SGLang hands raw verify metadata on its graph "
        "path alone)" + tail
    )
    fallback = (
        "DSV4 verify metadata: a target verify step outside a captured graph keeps "
        "SGLang's build (forward batch out_cache_loc)" + tail
    )
    with caplog.at_level(logging.INFO):
        # a prefill and a decode: the backend's eager calls of other steps
        step(ForwardMode.EXTEND)
        step(ForwardMode.DECODE)
        assert said() == []
        # the target's verify steps: said once
        for _ in range(3):
            step(ForwardMode.TARGET_VERIFY)
        assert said() == [by_design % "target verify"]
        # another reason is no step the build is not made for: a fallback, said as
        # one; the first reason is not said again
        reason[0] = "forward batch out_cache_loc"
        step(ForwardMode.TARGET_VERIFY)
        reason[0] = "not raw verify metadata"
        step(ForwardMode.TARGET_VERIFY)
        assert said() == [by_design % "target verify", fallback]
        # the draft's steps are not routed by this build: SGLang's, without a line
        step(ForwardMode.TARGET_VERIFY, draft=True)
        assert len(said()) == 2
        # once the draft's build routed them, its own line
        monkeypatch.setattr(glue, "_ROUTED", {"target verify", "draft"})
        step(ForwardMode.TARGET_VERIFY, draft=True)
        assert said()[2:] == [by_design % "draft"]
        # under a capture the line is the capture's (raw metadata alone)
        monkeypatch.setattr(
            glue.torch.cuda, "is_current_stream_capturing", lambda: True
        )
        monkeypatch.setattr(glue, "_LOGGED", set())
        step(ForwardMode.TARGET_VERIFY)
        assert len(said()) == 3
    # every one of them ran SGLang's method
    assert len(stock) == 10 and glue.STATS["fused"] == 0


def test_a_graph_that_keeps_sglangs_build_says_whether_by_design(monkeypatch, caplog):
    """At a capture a graph the fused build is not made for -- another batch size, a
    model that is not routed, a step the monokernel forward does not serve -- says so
    as that; a graph it is made for and does not take keeps SGLang's build: a
    fallback."""
    import logging

    reason = [None]
    monkeypatch.setattr(glue.mdfused, "why_not", lambda be, fb, raw: reason[0])
    monkeypatch.setattr(glue.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(glue, "_is_raw", lambda raw: True)
    monkeypatch.setattr(glue, "_served", lambda be, fb: True)
    monkeypatch.setattr(glue, "STATS", {"fused": 0, "sglang": 0, "why": {}})
    monkeypatch.setattr(glue, "_LOGGED", set())
    monkeypatch.setattr(glue, "_ROUTED", {"target verify"})
    monkeypatch.setattr(glue, "_AGREED", {})

    def graph(batch, draft=False):
        raw = types.SimpleNamespace(seq_lens=torch.ones(batch, dtype=torch.int64))
        be = types.SimpleNamespace(forward_metadata=raw, is_draft_worker=draft)
        glue._in_graph(lambda be, fb: None, be, types.SimpleNamespace())

    with caplog.at_level(logging.INFO):
        graph(2)  # past the batch the launch serves
        graph(1, draft=True)  # the draft's steps: not routed by this build
        reason[0] = "pool layout"
        graph(1)
        reason[0] = None
        graph(1)  # no verdict under a capture: SGLang's build is captured
    head = "DSV4 verify metadata: the %s graph of %d requests "
    assert [
        r.getMessage() for r in caplog.records if "SGLang's build" in r.getMessage()
    ] == [
        head % ("target verify", 2) + "is SGLang's build by design (batch 2 > 1)",
        head % ("draft", 1)
        + "is SGLang's build by design (this model's steps are not routed)",
        head % ("target verify", 1) + "keeps SGLang's build (pool layout)",
        head % ("target verify", 1) + "keeps SGLang's build (no verdict yet)",
    ]


def test_refuses_what_it_does_not_cover():
    import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as hip

    be = object.__new__(hip.DeepseekV4HipRadixBackend)
    be.__dict__.update(
        token_to_kv_pool=types.SimpleNamespace(),
        low_ratios=(1, 2),
        is_draft_worker=False,
    )
    fb = types.SimpleNamespace()
    # finished metadata (an eager step): not raw
    assert host.why_not(be, fb, object()) == "not raw verify metadata"
    raw = hip.DSV4RawVerifyMetadata(
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens=torch.ones(1, dtype=torch.int64),
        out_cache_loc=torch.zeros(7, dtype=torch.int32),
    )
    # a V4.1 backend (ratios 1 / 2)
    assert "low-ratio" in host.why_not(be, fb, raw)
