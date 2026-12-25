"""The t1 layer's launches with the TP sum (``gfx950/t1/__init__.py``: the draft's FFN),
compiled before the ranks' vote: ``precompile`` builds the down + sum launch on the
geometry the device's peer buffer will have -- the row class and the TP size give it
(``allreduce.sentinel_layout``) -- and compiles it and the router launches without a
collective; ``attach`` then makes the buffer, holds its geometry to that one and
compiles nothing. A caller that does not precompile is served as before. No GPU,
nothing compiled, no peer buffer: the compile, the peer state and the collectives are
stand-ins. Skipped without FlyDSL; the template's package needs AITER to import."""

import importlib

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("flydsl")

# the template and the stage, imported here: a host without AITER cannot collect
# this file
T1 = importlib.import_module("sgl_amd_mono.deepseek_v4.gfx950.t1")
A = importlib.import_module("sgl_amd_mono.deepseek_v4.gfx950.stages.allreduce")
DS = importlib.import_module("sgl_amd_mono.deepseek_v4.gfx950.t1.draft_stage")
GROUP = "the TP group's CPU group"
TP = 8


@pytest.fixture
def did(monkeypatch):
    """What a rank did, in order: each compile (the launch itself), the peer state made,
    the collectives. The t1 layer's state a device is this test's own."""
    from sgl_amd_mono.common import precompile

    events = []
    monkeypatch.setattr(
        precompile, "compile_only", lambda launch: events.append(("compile", launch))
    )
    monkeypatch.setattr(T1, "_AR_STATE", {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    for name in ("barrier", "broadcast_object_list", "all_reduce"):
        monkeypatch.setattr(
            dist, name, lambda *a, _name=name, **kw: events.append((_name,))
        )
    return events


def _state(monkeypatch, events, geometry=None):
    """The device's peer state, stood in for: made by the first attach, with the
    geometry the real one's peer buffer has (or ``geometry``)."""

    class State:
        def __init__(self, device, rank, tp, group, deadline_s, smax):
            events.append(("state", smax))
            self.geometry = geometry or (*A.sentinel_layout(smax, tp), smax)

    monkeypatch.setattr(T1, "_ArState", State)


def _attach(ffn):
    ffn.attach(tp_rank=0, tp_size=TP, group=GROUP, device="cpu", deadline_s=1.0)


@pytest.mark.parametrize("smax", [9, 16])
def test_the_layout_is_the_peer_buffers_own(monkeypatch, did, smax):
    """``sentinel_layout`` is what ``SentinelPeers`` lays its buffer out by: the launch
    built before the buffer and the buffer made after it have one geometry."""
    from sgl_amd_mono.common import guard, peer

    made = []

    class Buffer:
        def __init__(self, nbytes, group, rank, tp, device):
            made.append(nbytes)
            self.bytes = torch.zeros(nbytes, dtype=torch.uint8)

    monkeypatch.setattr(peer, "PeerBuffer", Buffer)
    sp = A.SentinelPeers("cpu", 0, TP, GROUP, smax=smax)
    half, sent_off, flags_offset = A.sentinel_layout(smax, TP)
    assert (sp.half, sp.sent_off, sp.flags_offset) == (half, sent_off, flags_offset)
    # a parity half holds the sentinel regions of the row class, whole 256 B blocks;
    # the guard's flags follow the two halves
    assert sent_off == 0 and half % 256 == 0
    assert A.sent_bytes(smax, TP) <= half < A.sent_bytes(smax, TP) + 256
    assert flags_offset == 2 * half and made == [2 * half + guard.FLAG_BYTES]
    # both halves' regions were armed, and the set-up ended in its barrier
    assert int(sp.peer.bytes[: A.sent_bytes(smax, TP)].min()) == 255
    assert did == [("barrier",)]


def test_precompile_builds_and_compiles_the_launches_without_a_collective(did):
    ffn = DS.ffn_launch(TP)
    assert not ffn._down2 and not ffn._rug
    ffn.precompile(TP)
    geo = (*A.sentinel_layout(9, TP), 9)  # the draft's 6 rows: the class of up to 9
    assert list(ffn._down2) == [(None, geo)]
    assert sorted(ffn._rug) == [(False, False), (False, True)]
    # the down + sum launch, then the router launch of each bias dtype: compiled, and
    # nothing else done -- no peer state, no collective
    assert did == [
        ("compile", ffn._down2[None, geo]),
        ("compile", ffn._rug[False, False][0]),
        ("compile", ffn._rug[False, True][0]),
    ]


def test_attach_after_precompile_compiles_nothing_and_holds_the_geometry(
    monkeypatch, did
):
    ffn = DS.ffn_launch(TP)
    ffn.precompile(TP)
    compiled = list(did)
    _state(monkeypatch, did)
    _attach(ffn)
    # the peer state is made and the set-up ends in its barrier: no compile between
    assert did[len(compiled) :] == [("state", 9), ("barrier",)]
    # a stage's handle then takes the launch that was compiled, not another build
    geo = (*A.sentinel_layout(9, TP), 9)
    assert ffn._down_for(None) is ffn._down2[None, geo] and len(ffn._down2) == 1
    assert did[len(compiled) :] == [("state", 9), ("barrier",)]


def test_attach_refuses_a_peer_buffer_laid_out_otherwise(monkeypatch, did):
    ffn = DS.ffn_launch(TP)
    ffn.precompile(TP)
    compiled = list(did)
    half, sent_off, flags_offset = A.sentinel_layout(9, TP)
    _state(monkeypatch, did, geometry=(half + 256, sent_off, flags_offset + 512, 9))
    with pytest.raises(RuntimeError, match="the peer buffer's geometry"):
        _attach(ffn)
    # raised inside the set-up, before its barrier: the caller's ``exchanging`` makes
    # it the set-up's failure
    assert did[len(compiled) :] == [("state", 9)]


def test_attach_without_precompile_compiles_as_before(monkeypatch, did):
    """A caller that takes no vote on its build (the kernel checks) attaches without
    ``precompile``: the launches are compiled after the peer state is made and before
    the barrier, the down + sum launch on that state's geometry."""
    ffn = DS.ffn_launch(TP)
    _state(monkeypatch, did)
    _attach(ffn)
    geo = (*A.sentinel_layout(9, TP), 9)
    assert did == [
        ("state", 9),
        ("compile", ffn._down2[None, geo]),
        ("compile", ffn._rug[False, False][0]),
        ("compile", ffn._rug[False, True][0]),
        ("barrier",),
    ]


def test_a_layer_without_the_sum_has_nothing_to_precompile_or_attach(did):
    """Without ``ffn_reduce`` there is no peer buffer: ``attach`` does nothing, and so
    does ``precompile``."""
    from sgl_amd_mono.deepseek_v4.gfx950 import entry

    layer = entry.build_layer(
        entry.LayerKey(
            batch=1,
            tokens=7,
            tp=TP,
            hash_route=False,
            stages=("ffn_route", "ffn_experts"),
        )
    )
    layer.precompile(TP)
    _attach(layer)
    assert did == [] and not layer._down2 and layer._built_on is None


def test_the_sum_is_built_for_tp8(did):
    ffn = DS.ffn_launch(TP)
    with pytest.raises(NotImplementedError, match="built for TP8"):
        ffn.precompile(4)
    assert did == []
