# SPDX-License-Identifier: Apache-2.0
"""The draft's embedding launch (``gfx950/t1/draft_embed.py``) on a TP group's eight
ranks in lock step: which embedding a step runs is the ranks' agreement, made once,
before any rank launches.

A rank reads the layout of its own shard, and SGLang pads a vocabulary by the shard.
The shards here are SGLang's own (``VocabParallelEmbedding._get_indices``): of 129,280
tokens every rank's shard is whole and every rank launches; of 129,279 the last
rank's shard alone has a padded row, and every rank runs SGLang's embedding -- a rank
on SGLang's embedding, and its all-reduce, would wait beside seven ranks in the
launch's sum.

The launch itself is stood in for (FlyDSL's and AITER's modules, the family's state):
nothing is compiled or launched here, and no AITER is needed. The group is
``test_deepseek_v4_check_collectives.py``'s, with eight ranks.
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

TP, ROWS, H = 8, 6, 7168
BASE = "sgl_amd_mono.deepseek_v4.gfx950"
VOTE = ["all_reduce[1 x int32]"]
LAUNCH, SGLANG = "the launch", "SGLang's embedding"
# the shards' rows: one tensor for the eight stand-in ranks, never read
ROWS_OF_A_SHARD = torch.empty(16160, H, dtype=torch.bfloat16)


def _module(monkeypatch):
    """``draft_embed.py`` by its file, beside stand-ins of the kernel modules it
    imports (the launch's body is not traced here)."""
    fakes = {
        "flydsl": {},
        "flydsl.compiler": dict(jit=lambda f: f),
        "flydsl.expr": dict(range_constexpr=range),
        "flydsl.expr.typing": dict(T=NS()),
        "aiter": {},
        "aiter.ops": {},
        "aiter.ops.flydsl": {},
        "aiter.ops.flydsl.kernels": dict(buffer_ops=NS()),
        "sgl_amd_mono.common.ops": dict(rsrc=lambda x: x),
        f"{BASE}.stages": dict(allreduce=NS()),
        f"{BASE}.t1": dict(span_plan=NS()),
        f"{BASE}.t1.span_runtime": dict(
            FamilyState=lambda *a, **kw: NS(runtime_args=dict, errors=lambda: [0] * 3)
        ),
    }
    for name, members in fakes.items():
        module = types.ModuleType(name)
        module.__path__ = []
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(sgl_amd_mono.__file__).parent / "deepseek_v4/gfx950/t1/draft_embed.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_draft_embed_ranks", path)
    de = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(de)
    return de


def _sglang_shard(vocab: int, rank: int):
    """A rank's shard of a vocabulary of ``vocab`` tokens, as SGLang's
    ``VocabParallelEmbedding`` lays it out at TP 8 (its constructor's own lines)."""
    from sglang.srt.layers.vocab_parallel_embedding import (
        DEFAULT_VOCAB_PADDING_SIZE,
        VocabParallelEmbedding,
        pad_vocab_size,
    )

    pad = DEFAULT_VOCAB_PADDING_SIZE
    if pad_vocab_size(vocab, pad) % TP != 0:
        pad *= TP
    padded = pad_vocab_size(vocab, pad)
    return VocabParallelEmbedding._get_indices(padded, padded, vocab, vocab, rank, TP)


class Ranks:
    """The eight ranks' embedding launches, built and exchanged as the stages do, and
    what each rank's step ran."""

    def __init__(self, monkeypatch):
        from sglang.srt.layers import layer_boundary

        self.group = TwoRanks(ranks=TP)
        monkeypatch.setattr(dist, "all_reduce", self.group.all_reduce)
        monkeypatch.setattr(
            layer_boundary, "get_attn_tp_context", lambda: NS(input_scattered=False)
        )
        self.de = _module(monkeypatch)
        self.ran = {r: [] for r in range(TP)}
        self.launch, self.models = {}, {}
        for r in range(TP):
            self.models[r] = NS(
                embed_tokens=None,
                forward_embed=lambda ids, r=r: self.ran[r].append((SGLANG,)),
            )
        monkeypatch.setattr(self.de, "build_embed", self._built)
        for r in range(TP):
            self.launch[r] = self.de.EmbedLaunch(self.models[r], "cpu", ROWS)
            self.launch[r].exchange(r, TP, GROUP, 1.0)

    def _built(self, cfg):
        def launch(values):
            rank = self.group.rank()
            shard = (values["d_embed_vstart"], values["d_embed_vrows"])
            assert values["d_embed_emb"] == ROWS_OF_A_SHARD.data_ptr()
            self.ran[rank].append((LAUNCH, *shard))

        launch.compile_only = lambda: None
        launch.plan = "the embedding's plan"
        launch.params = [
            f"d_embed_{n}" for n in ("ids", "emb", "vstart", "vrows", "out")
        ]
        return launch

    def attach(self, vocab):
        """SGLang attaches the target's embedding to the draft, after the build."""
        for r in range(TP):
            self.models[r].embed_tokens = NS(
                shard_indices=_sglang_shard(vocab, r),
                weight=ROWS_OF_A_SHARD,
                tp_size=TP,
            )

    def each(self, what):
        """Every rank's ``what(its launch)`` at one point: what each returned."""
        steps = {r: (lambda r=r: what(self.launch[r])) for r in range(TP)}
        out, failed = self.group.run(steps)
        assert not failed, failed
        return out

    def step(self):
        """Every rank's embedding of a draft block."""
        before = {r: len(self.ran[r]) for r in range(TP)}
        self.each(lambda launch: launch(torch.arange(ROWS)))
        return {r: self.ran[r][before[r] :] for r in range(TP)}


@pytest.fixture
def ranks(monkeypatch):
    return Ranks(monkeypatch)


def test_a_vocabulary_of_whole_shards_is_every_ranks_launch(ranks):
    """129,280 tokens at TP 8: 16,160 a shard, no padded row on any rank."""
    ranks.attach(129280)
    assert [_sglang_shard(129280, r).num_org_vocab_padding for r in range(TP)] == [
        0
    ] * TP
    ranks.each(lambda launch: launch.resolve())
    assert ranks.group.made == {r: VOTE for r in range(TP)}
    for r in range(TP):
        launch = ranks.launch[r]
        assert launch.resolved and launch.why == ""
        assert launch.w.data_ptr() == ROWS_OF_A_SHARD.data_ptr()
        assert (launch.vstart, launch.vrows) == (r * 16160, 16160)
    # the step, and the graph capture after it: the launch on its rank's shard, with
    # the one answer -- no rank asks again
    for _ in range(2):
        assert ranks.step() == {r: [(LAUNCH, r * 16160, 16160)] for r in range(TP)}
    assert ranks.group.made == {r: VOTE for r in range(TP)}


def test_a_padded_row_in_one_ranks_shard_is_every_ranks_sglang_embedding(ranks, caplog):
    """129,279 tokens at TP 8 are padded to 129,280: the padded row is in the last
    rank's shard alone, and that rank alone does not read its shard."""
    ranks.attach(129279)
    padding = [_sglang_shard(129279, r).num_org_vocab_padding for r in range(TP)]
    assert padding == [0] * (TP - 1) + [1]
    # a rank asked by itself: seven would launch, the last would not
    for r in range(TP):
        if r < TP - 1:
            assert ranks.de.shard_of(ranks.models[r].embed_tokens)[1:] == (
                r * 16160,
                16160,
            )
        else:
            with pytest.raises(NotImplementedError, match="vocab padding 1"):
                ranks.de.shard_of(ranks.models[r].embed_tokens)
    # asked together: one vote, and no rank reads its shard
    with caplog.at_level("WARNING"):
        ranks.each(lambda launch: launch.resolve())
    assert ranks.group.made == {r: VOTE for r in range(TP)}
    for r in range(TP):
        launch = ranks.launch[r]
        assert launch.resolved and launch.w is None
        assert launch.why == (
            "NotImplementedError: vocab padding 1 / added vocab 0"
            if r == TP - 1
            else "another rank does not read its shard"
        )
    assert len(caplog.records) == TP
    assert all(
        "draft embedding: SGLang's runs on every rank" in r.getMessage()
        for r in caplog.records
    )
    # the step, and the graph capture after it: SGLang's embedding on every rank, with
    # the one answer -- no rank launches, none asks again
    for _ in range(2):
        assert ranks.step() == {r: [(SGLANG,)] for r in range(TP)}
    assert ranks.group.made == {r: VOTE for r in range(TP)}


def test_an_embedding_no_rank_can_read_is_every_ranks_sglang_embedding(ranks):
    """No embedding attached (a draft with its own vocabulary modules): every rank
    votes, with its reason, and SGLang's embedding runs."""
    ranks.each(lambda launch: launch.resolve())
    assert ranks.group.made == {r: VOTE for r in range(TP)}
    assert all(
        ranks.launch[r].why.startswith("NotImplementedError: no embedding attached")
        for r in range(TP)
    )
    assert ranks.step() == {r: [(SGLANG,)] for r in range(TP)}


@pytest.mark.parametrize("vocab, ran", [(129280, LAUNCH), (129279, SGLANG)])
def test_a_first_call_that_was_not_resolved_asks_the_ranks_itself(ranks, vocab, ran):
    """A caller that did not resolve before its first step (a kernel test's chain):
    the first call makes the agreement, on every rank at that call."""
    ranks.attach(vocab)
    first = ranks.step()
    assert all([what[0] for what in first[r]] == [ran] for r in range(TP))
    assert ranks.group.made == {r: VOTE for r in range(TP)}
    assert ranks.step() == first
    assert ranks.group.made == {r: VOTE for r in range(TP)}


def test_a_launch_without_its_peers_makes_no_agreement(ranks):
    """Before its exchange a launch has no group: asked to resolve, it raises and makes
    no collective (the default group's would be another one than the ranks')."""
    alone = ranks.de.EmbedLaunch(NS(embed_tokens=None), "cpu", ROWS)
    with pytest.raises(RuntimeError, match="peers are not set up"):
        alone.resolve()
    assert not alone.resolved
    assert ranks.group.made == {r: [] for r in range(TP)}
