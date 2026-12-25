# SPDX-License-Identifier: Apache-2.0
"""The verify metadata's routing (``verify_meta/glue.py``) on two ranks in lock step: the
agreement of a (target / draft, batch) is a CPU collective, and every rank makes it at
that piece's first eager call whatever the rank found by itself -- a backend the fused
build does not cover, a read that raises, a step its forward does not serve, a build
that differs or raises. A rank that kept SGLang's build without the collective would
leave the other rank waiting in it (a real group hangs; here the test fails, as in
``test_deepseek_v4_check_collectives.py``, whose two-rank group this is).

Each rank has the module to itself (its own verdicts and counts), loaded by its file
beside a stand-in of ``host`` -- the fused build's launch needs a GPU, and its module
AITER; the routing is all that runs here.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
from test_deepseek_v4_check_collectives import GROUP, TwoRanks

import sgl_amd_mono

REAL = Path(sgl_amd_mono.__file__).parent / "deepseek_v4/verify_meta"
VOTE = ["all_reduce[1 x int32]"]
SGLANG, FUSED = "SGLang's build", "the fused build"


class Raw:
    """SGLang's raw verify metadata, as the routing reads it: its type and its batch."""

    def __init__(self, batch=1):
        self.seq_lens = torch.ones(batch, dtype=torch.int64)


class Server:
    """Two ranks of a server whose graph runner makes a verify step's calls: each
    rank's routing module, what each rank finds by itself, and the build each call
    of a rank ran."""

    def __init__(self, monkeypatch):
        self.group = TwoRanks()
        self.capturing = False
        self.found = {0: {}, 1: {}}  # rank -> {what: the reason, exception or value}
        self.ran = {0: [], 1: []}
        self.runtime, self.world = True, 2  # a distributed runtime, a group of two
        monkeypatch.setattr(dist, "is_available", lambda: self.runtime)
        monkeypatch.setattr(dist, "is_initialized", lambda: self.runtime)
        monkeypatch.setattr(dist, "all_reduce", self.group.all_reduce)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", self._capturing)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
        from sglang.srt.layers import dp_attention

        monkeypatch.setattr(dp_attention, "get_dp_tp_group", self._tp_group)
        fake = types.ModuleType("deepseek_v4_verify_meta_ranks_hip")
        fake.DSV4RawVerifyMetadata = Raw
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
        self.glue = {r: self._module(monkeypatch, r, fake.__name__) for r in (0, 1)}

    def _capturing(self):
        return self.capturing

    def _tp_group(self):
        """SGLang's TP group, as the rank that asks reads it."""
        self._found(self.group.rank(), "tp_group")
        return NS(world_size=self.world, cpu_group=GROUP)

    def _found(self, rank, what, default=None):
        got = self.found[rank].get(what, default)
        if isinstance(got, Exception):
            raise got
        return got

    def _why_not(self, rank, raw):
        """``host.why_not``: what the rank finds reading its backend (set by a test:
        a reason, or an exception to raise), then the metadata's type, as the real one
        tells finished metadata; None where the fused build covers the call."""
        found = self._found(rank, "why_not")
        if found is None and type(raw) is not Raw:
            return "not raw verify metadata"
        return found

    def _module(self, monkeypatch, rank, hip):
        name = f"deepseek_v4_verify_meta_rank{rank}"
        package, host = types.ModuleType(name), types.ModuleType(f"{name}.host")
        package.__path__ = [str(REAL)]  # ``.compare`` is the package's own
        host.HIP = hip
        host.why_not = lambda be, fb, raw: self._why_not(rank, raw)
        host.build = lambda be, fb, raw: self._found(rank, "build", SGLANG)
        host.in_graph = lambda be, fb: self.ran[rank].append(FUSED)
        package.host = host
        spec = importlib.util.spec_from_file_location(f"{name}.glue", REAL / "glue.py")
        glue = importlib.util.module_from_spec(spec)
        for module in (package, host, glue):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        spec.loader.exec_module(glue)
        glue._ROUTED.update({"target verify", "draft"})
        glue._served = lambda be, fb: self._found(rank, "served", True)
        glue.compare = lambda want, got: [] if want == got else ["md differs"]
        return glue

    def _sglang(self, be, fb, *args, **kwargs):
        self.ran[be.rank].append(SGLANG)
        be.forward_metadata = SGLANG

    def call(self, draft=False, raw=None, capturing=False, args=(), check=True):
        """Both ranks' call of the routed method at one step: what each rank ran
        (``check`` off: and what each raised)."""
        self.capturing, before = capturing, {r: len(self.ran[r]) for r in (0, 1)}

        def rank(r):
            be = NS(forward_metadata=raw or Raw(), is_draft_worker=draft, rank=r)
            self.glue[r]._in_graph(self._sglang, be, NS(), *args)

        steps = {r: (lambda r=r: rank(r)) for r in (0, 1)}
        _, failed = self.group.run(steps, check=check)
        ran = {r: self.ran[r][before[r] :] for r in (0, 1)}
        if not check:
            return ran, failed
        assert not failed, failed
        return ran


@pytest.fixture
def server(monkeypatch):
    return Server(monkeypatch)


# what a rank may find by itself at a piece's first eager call, and what it then says
FOUND = {
    "a backend the build does not cover": ("why_not", "pool layout", "pool layout"),
    "a read that raises": ("why_not", KeyError("unified"), "KeyError: 'unified'"),
    "a step its forward does not serve": (
        "served",
        False,
        "step not served by the monokernel forward",
    ),
    "a build that differs": ("build", "another build", "md differs"),
    "a build that raises": (
        "build",
        RuntimeError("the kernel does not build"),
        "RuntimeError: the kernel does not build",
    ),
}


@pytest.mark.parametrize("draft", [False, True], ids=["target", "draft"])
def test_two_healthy_ranks_vote_once_and_take_the_fused_build(server, draft):
    assert server.call(draft) == {0: [SGLANG, FUSED], 1: [SGLANG, FUSED]}
    # (the first call runs SGLang's build too: the fused one is held against it)
    assert server.call(draft, capturing=True) == {0: [FUSED], 1: [FUSED]}
    assert server.call(draft) == {0: [FUSED], 1: [FUSED]}
    assert server.group.made == {0: VOTE, 1: VOTE}


# (the draft's steps are not asked whether a forward serves them)
CASES = [
    pytest.param(draft, what, id=f"{'draft' if draft else 'target'}, {what}")
    for draft in (False, True)
    for what in sorted(FOUND)
    if not (draft and FOUND[what][0] == "served")
]


@pytest.mark.parametrize("who", ["one rank", "every rank"])
@pytest.mark.parametrize("draft, what", CASES)
def test_every_rank_votes_once_whatever_a_rank_found_by_itself(
    server, draft, what, who
):
    """The rank that found something votes against the fused build like any other:
    every rank keeps SGLang's build of that (model, batch), at the first eager call,
    at the capture and after it, and no rank makes the collective again."""
    part, found, said = FOUND[what]
    bad = (1,) if who == "one rank" else (0, 1)
    for r in bad:
        server.found[r][part] = found
    first = server.call(draft)
    # a rank that got as far as the comparison ran SGLang's build for it, then again
    # as the call's own; no rank ran the fused build as the call's
    for r in (0, 1):
        compared = r not in bad or part == "build"
        assert first[r] == [SGLANG] * (2 if compared else 1), (r, first)
    assert server.group.made == {0: VOTE, 1: VOTE}
    # the capture, and an eager call after it: the cached answer on every rank
    assert server.call(draft, capturing=True) == {0: [SGLANG], 1: [SGLANG]}
    assert server.call(draft) == {0: [SGLANG], 1: [SGLANG]}
    assert server.group.made == {0: VOTE, 1: VOTE}
    piece = ("draft_meta" if draft else "verify_meta", 1)
    for r in (0, 1):
        glue = server.glue[r]
        assert glue._AGREED == {piece: False} and glue.STATS["fused"] == 0
        # the rank's own reason at each of its calls, or that the ranks disagreed
        mine = said if r in bad and part != "build" else "disagreed at the first call"
        assert glue.STATS["why"] == {mine: 3}


def test_a_capture_before_any_eager_call_makes_no_collective(server):
    """Under a capture no rank asks: SGLang's build is captured, with no verdict."""
    server.found[1]["why_not"] = "pool layout"
    assert server.call(capturing=True) == {0: [SGLANG], 1: [SGLANG]}
    assert server.group.made == {0: [], 1: []}
    assert server.glue[0].STATS["why"] == {"no verdict yet": 1}
    assert server.glue[1].STATS["why"] == {"pool layout": 1}
    assert server.glue[0]._AGREED == server.glue[1]._AGREED == {}


NOT_A_PIECES_CALL = {
    "an argument more": dict(args=("more",)),
    "finished metadata (an eager step)": dict(raw=object()),
    "a step of two requests": dict(raw=Raw(2)),
    "a model whose steps are not routed": dict(draft=True),
}


@pytest.mark.parametrize("what", sorted(NOT_A_PIECES_CALL))
@pytest.mark.parametrize("found", [None, "pool layout", KeyError("unified")], ids=str)
def test_a_call_the_fused_build_is_not_made_for_asks_no_rank(server, what, found):
    """What tells such a call is the same on every rank -- its arguments, the metadata
    SGLang handed, the routed models, the batch --, so no rank makes a collective,
    whatever a rank finds by itself."""
    for r in (0, 1):
        server.glue[r]._ROUTED.discard("draft")
    server.found[1]["why_not"] = found
    assert server.call(**NOT_A_PIECES_CALL[what]) == {0: [SGLANG], 1: [SGLANG]}
    assert server.group.made == {0: [], 1: []}
    assert server.glue[0]._AGREED == server.glue[1]._AGREED == {}


def test_a_rank_that_cannot_read_the_tp_group_raises_and_gives_no_answer(server):
    """The group itself is read unguarded: a rank that answered by itself -- took the
    fused build on its own verdict -- would leave the other waiting in the vote. Its
    call raises, and it keeps no verdict."""
    server.found[1]["tp_group"] = RuntimeError("no parallel state is published")
    ran, failed = server.call(check=False)
    assert isinstance(failed[1], RuntimeError)
    assert str(failed[1]) == "no parallel state is published"
    # rank 1 ran SGLang's build for the comparison and nothing as the call's own
    assert ran[1] == [SGLANG] and server.glue[1]._AGREED == {}
    assert server.glue[1].STATS == {"fused": 0, "sglang": 0, "why": {}}
    assert server.group.made == {0: VOTE, 1: []}


@pytest.mark.parametrize("why", ["no distributed runtime", "a group of one rank"])
def test_a_rank_that_is_alone_answers_by_itself(server, why):
    """A one-GPU check of the module has no distributed runtime, and a group of one
    rank has nobody to ask: the rank's own comparison is the verdict, without a
    collective."""
    if why == "no distributed runtime":
        server.runtime = False
        # (and nothing reads a group there)
        server.found[0]["tp_group"] = server.found[1]["tp_group"] = RuntimeError("read")
    else:
        server.world = 1
    server.found[1]["build"] = "another build"
    assert server.call() == {0: [SGLANG, FUSED], 1: [SGLANG, SGLANG]}
    assert server.group.made == {0: [], 1: []}
    piece = ("verify_meta", 1)
    assert server.glue[0]._AGREED == {piece: True}
    assert server.glue[1]._AGREED == {piece: False}


def test_each_rank_has_the_module_to_itself(server):
    """(The stand-in's ground: a rank's verdicts and counts are its own module's.)"""
    a, b = server.glue.values()
    assert a is not b and a._AGREED is not b._AGREED and a.STATS is not b.STATS
