"""The CPU collectives of a layer's first-step check (``layer_launch.LayerForward``) with
one rank failing: two ranks of the stand-in server run a step in lock step, each
collective of one rank waiting for the other's at the same point, as a TP group's does.
A rank that made another collective there, or none, would hang a real group; here it
fails the test.

What a failure on one rank alone comes to: the ranks' launches pair by their count,
so a step in which one rank made other launches than the rest fails on every rank, with
one error (``check_same_launches``; on GPUs the launch that waits on that rank stops
every rank first, at the wait's deadline). It does not hang, and no rank decides on
another collective's answer. A failure every rank shares is a disagreement of the
check: the layer keeps SGLang's own forward (test_deepseek_v4_layer_launch.py)."""

import logging
import threading
from types import SimpleNamespace as NS

import pytest
import test_deepseek_v4_layer_launch as T
import test_deepseek_v4_layer_launch_cross_layer as X
import torch
import torch.distributed as dist
from test_deepseek_v4_layer_launch import world  # noqa: F401 (the fixture)

from sgl_amd_mono.deepseek_v4 import compiled
from sgl_amd_mono.deepseek_v4 import layer_launch as ll

GROUP = "the TP group's CPU group"
LAYERS = 4


class Unpaired(AssertionError):
    """A rank's collective that the other rank did not make."""


class TwoRanks:
    """``torch.distributed``'s all-reduce for a group of threads, two unless ``ranks``
    says more: a rank's n-th collective waits for every other rank's n-th and gives
    them all the group's answer. A rank whose n-th has no pair -- another rank ended
    without one, or did not come in time -- raises ``Unpaired``."""

    def __init__(self, timeout=20.0, ranks=2):
        self.timeout, self.meet, self.ranks = timeout, threading.Condition(), ranks
        self.rank_of, self.slots, self.ended = {}, {}, set()
        self.made = {r: [] for r in range(ranks)}

    def rank(self) -> int:
        return self.rank_of[threading.get_ident()]

    def all_reduce(self, t, op=None, group=None):
        assert group == GROUP and op == dist.ReduceOp.MIN
        rank, n = self.rank(), len(self.made[self.rank()])
        kind = f"all_reduce[{t.numel()} x {str(t.dtype).replace('torch.', '')}]"
        self.made[rank].append(kind)
        with self.meet:
            met = self.slots.setdefault(n, {})
            met[rank] = (kind, t.clone())
            self.meet.notify_all()
            # every rank's n-th is here, or a rank ended without making one
            self.meet.wait_for(
                lambda: len(met) == self.ranks or self.ended - set(met), self.timeout
            )
            if len(met) != self.ranks:
                why = "ended without it" if self.ended - set(met) else "did not come"
                raise Unpaired(
                    f"rank {rank}'s collective #{n} ({kind}): the other {why}"
                )
        mine, low = met[rank]
        for _, (theirs, value) in sorted(met.items()):
            if mine != theirs:
                raise Unpaired(
                    f"collective #{n}: rank {rank} {mine}, the other {theirs}"
                )
            low = torch.minimum(low, value)
        t.copy_(low)

    def run(self, steps, check=True):
        """Each rank's step on its own thread: ({rank: what it returned}, {rank: what
        it raised}). No rank is left waiting for a collective the other did not make
        (``check``; without it the caller holds what each rank raised: a rank that
        stops the server leaves the other in a collective, by design)."""
        out, failed = {}, {}
        self.ended = set()

        def rank(r):
            self.rank_of[threading.get_ident()] = r
            try:
                out[r] = steps[r]()
            except BaseException as e:  # noqa: BLE001 (the test says which rank)
                failed[r] = e
            finally:
                with self.meet:  # the other rank does not wait for this one any more
                    self.ended.add(r)
                    self.meet.notify_all()

        threads = [threading.Thread(target=rank, args=(r,)) for r in range(self.ranks)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        waiting = [n for n, t in enumerate(threads) if t.is_alive()]
        unpaired = {r: e for r, e in failed.items() if isinstance(e, AssertionError)}
        if not check:
            assert not waiting, f"ranks still waiting {waiting}"
            return out, failed
        assert not waiting and not unpaired, (
            f"ranks still waiting {waiting}; a collective without its pair {unpaired}; "
            f"the collectives each rank made: {self.made}"
        )
        return out, failed


@pytest.fixture
def ranks(world, monkeypatch):  # noqa: F811
    """``ranks(fail)``: two ranks of the stand-in server, built alike; ``fail(rank 1's
    model, its layers' forwards)`` breaks something of rank 1. Returns the group and
    each rank's (model, build, launches made, forwards)."""
    group = TwoRanks()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", group.all_reduce)

    def build(fail=None):
        built = {}
        for r in (0, 1):
            lm, b, made, hosts, forwards = X._build(monkeypatch, LAYERS)
            # a family's check is two collectives (span_host.check_family); the
            # stand-in's makes none: one here, where the real one's agreement is
            for h in hosts.values():

                def verify(g, real=h.verify):
                    said = real(g)
                    t = torch.tensor([int(not said)], dtype=torch.int32)
                    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=g)
                    return said

                h.verify = verify
            b._group = GROUP
            for f in forwards.values():
                f.group = GROUP
            built[r] = (lm, b, made, forwards)
        if fail is not None:
            fail(built[1][0], built[1][3])
        return group, built

    return build


def _raises(host, layer, what):
    real = host.run

    def run(name, handle, ins, pools):
        if handle[1] == layer:
            raise RuntimeError(what)
        return real(name, handle, ins, pools)

    host.run = run


def _step(group, built):
    """One step on both ranks: (what each returned, what each raised)."""
    return group.run({r: (lambda r=r: T._step(*built[r][:2])) for r in (0, 1)})


UNPAIRED = "the ranks did not make the same span launches in a step of 1 x 7 rows"


def _verdicts(built):
    return {
        r: {i: (f.verdict, f.pair_verdict) for i, f in built[r][3].items()}
        for r in built
    }


FAILS = {
    # one rank's pre launch does not load: the reviewer's probe
    "the pre launch raises": lambda lm, fw, k: _raises(
        fw[k].hosts["pre"], k, "this rank's pre launch does not load"
    ),
    "the post launch raises": lambda lm, fw, k: _raises(
        fw[k].hosts["post"], k, "this rank's post launch does not load"
    ),
    "the launch with the next layer's pre raises": lambda lm, fw, k: _raises(
        fw[k].pair.host, k, "this rank's cross-layer launch does not load"
    ),
    # SGLang's attention keeps its own wo_a on this rank: no post launch
    "the attention hands wo_a no fused output": lambda lm, fw, k: setattr(
        lm.model.layers[k].self_attn, "fused", False
    ),
}


@pytest.mark.parametrize("layer", [0, 2, 3])
@pytest.mark.parametrize("what", sorted(FAILS))
def test_the_ranks_make_the_same_collectives_when_one_ranks_launch_fails(
    ranks, caplog, what, layer
):
    if "next layer's pre" in what and layer == LAYERS - 1:
        pytest.skip("the last layer has no next layer")
    group, built = ranks(lambda lm, fw: FAILS[what](lm, fw, layer))
    with caplog.at_level(logging.INFO):
        out, failed = _step(group, built)
    # the same collectives in the same order on both ranks, to the step's last one
    # (a rank that made another, or none, would have failed ``run``)
    assert group.made[0] == group.made[1] and len(group.made[0]) >= 3 * LAYERS
    assert group.made[0][-1] == "all_reduce[8 x int64]"  # check_same_launches
    # one verdict a layer on both ranks: a launch that raised is the layer's
    # disagreement on every rank, the launch with the next layer's pre its pair's
    said = _verdicts(built)
    assert said[0] == said[1]
    verdict, pair = said[0][layer]
    if "raises" in what and "next layer's pre" not in what:
        assert verdict is False
    else:
        assert verdict is True
    if layer < LAYERS - 1:
        assert pair is False
    others = [v for i, v in said[0].items() if i != layer and i != layer - 1]
    assert all(v in ((True, True), (True, None)) for v in others), said[0]
    # ... and the step fails on both, with the one error: the ranks made other
    # launches than each other in it
    assert not out and sorted(failed) == [0, 1]
    assert all(
        isinstance(e, RuntimeError) and UNPAIRED in str(e) for e in failed.values()
    ), failed


@pytest.mark.parametrize("layer", [0, 1, 3])
def test_a_rank_without_a_plan_for_the_step_keeps_every_rank_on_the_layers_forward(
    ranks, monkeypatch, caplog, layer
):
    """One rank's step has no plan for a layer's launches: no rank launches that
    layer (the rank without the plan runs the layer's own forward, whose sums wait on
    every rank), every rank says so, and no verdict comes from the step."""
    want = X._ref(LAYERS)
    group, built = ranks()
    real = ll.step_inputs

    def step_inputs(attn, backend, forward_batch, rows):
        if group.rank() == 1 and attn.layer_id == layer:
            return None, None, "no compress plan of the step's rows (a test)"
        return real(attn, backend, forward_batch, rows)

    monkeypatch.setattr(ll, "step_inputs", step_inputs)
    with caplog.at_level(logging.INFO):
        out, failed = _step(group, built)
    assert group.made[0] == group.made[1] and not failed
    for r in (0, 1):
        T._same(out[r], want)
        assert (layer, "pre") not in built[r][2] and (layer, "post") not in built[r][2]
        assert built[r][3][layer].verdict is None
    lines = [
        r.getMessage()
        for r in caplog.records
        if "the ranks differ on whether the step has a plan" in r.getMessage()
    ]
    assert len(lines) == 2 and sorted(
        line.split("(this rank: ")[1] for line in lines
    ) == [
        "it has): no rank launches; the layer's own forward, and no verdict from this step",
        "no compress plan of the step's rows (a test)): no rank launches; the layer's "
        "own forward, and no verdict from this step",
    ]
    declined = [built[r][1]._stats[1].declined for r in (0, 1)]
    assert declined[0] == {"another rank has no plan for the step": 1}
    assert declined[1] == {"no compress plan of the step's rows (a test)": 1}


@pytest.mark.parametrize("layer", [0, 2])
@pytest.mark.parametrize("who", ["one rank", "every rank"])
def test_inputs_that_cannot_be_read_keep_every_rank_on_the_layers_forward(
    ranks, monkeypatch, caplog, who, layer
):
    """Reading a layer's step inputs raises, on one rank or on every rank: it is no
    plan for the step, said in the collective every rank makes before any launch. No
    rank launches that layer, the step does not fail, and no verdict comes from it."""
    want = X._ref(LAYERS)
    group, built = ranks()
    real = ll.step_inputs

    def step_inputs(attn, backend, forward_batch, rows):
        if attn.layer_id == layer and (who == "every rank" or group.rank() == 1):
            raise AttributeError("the pool has no get_state_pool")
        return real(attn, backend, forward_batch, rows)

    monkeypatch.setattr(ll, "step_inputs", step_inputs)
    with caplog.at_level(logging.INFO):
        out, failed = _step(group, built)
    assert group.made[0] == group.made[1] and not failed
    said = "the step's inputs: AttributeError: the pool has no get_state_pool"
    for r in (0, 1):
        T._same(out[r], want)
        assert (layer, "pre") not in built[r][2] and (layer, "post") not in built[r][2]
        assert built[r][3][layer].verdict is None
    differ = [
        r.getMessage()
        for r in caplog.records
        if "the ranks differ on whether the step has a plan" in r.getMessage()
    ]
    declined = [built[r][1]._stats[1].declined for r in (0, 1)]
    if who == "every rank":
        assert not differ and declined[0] == declined[1] == {said: 1}
    else:
        assert len(differ) == 2 and any(f"(this rank: {said})" in d for d in differ)
        assert declined[0] == {"another rank has no plan for the step": 1}
        assert declined[1] == {said: 1}
    # the layer before it asked for the same inputs, for its post launch with this
    # layer's pre: no rank made that launch (the plain post on both), and the layer
    # before it is served
    verdicts = _verdicts(built)
    assert verdicts[0] == verdicts[1]
    if layer:
        assert verdicts[0][layer - 1] == (True, False)
        assert all((layer - 1, "post") in built[r][2] for r in (0, 1))


@pytest.mark.parametrize("layer", [0, 2])
@pytest.mark.parametrize("who", ["one rank", "every rank"])
@pytest.mark.parametrize("what", ["a reason", "raises"])
def test_a_calls_conditions_are_said_in_the_checks_first_collective(
    ranks, caplog, what, who, layer
):
    """What a rank reads of a call before the first-step check -- here a layer's q
    LoRA quant, which gives a reason or raises, on one rank or on every rank -- is no
    plan for the step, said in the collective every rank makes before any launch.
    The ranks make the same collectives, no rank launches that layer, the step does
    not fail, and no verdict comes from it."""
    want = X._ref(LAYERS)

    def e8m0(with_indexer):
        if what == "raises":
            raise AttributeError("no quant of the q LoRA")
        return True

    def breaks(lm, forwards=None):
        lm.model.layers[layer].self_attn._q_lora_quant_e8m0 = e8m0

    group, built = ranks(breaks)  # rank 1's layer
    if who == "every rank":
        breaks(built[0][0])
    with caplog.at_level(logging.INFO):
        out, failed = _step(group, built)
    assert group.made[0] == group.made[1] and not failed
    said = (
        "the call's conditions: AttributeError: no quant of the q LoRA"
        if what == "raises"
        else "the q LoRA quant is e8m0"
    )
    for r in (0, 1):
        T._same(out[r], want)
        assert (layer, "pre") not in built[r][2] and (layer, "post") not in built[r][2]
        assert built[r][3][layer].verdict is None
    differ = [
        r.getMessage()
        for r in caplog.records
        if "the ranks differ on whether the step has a plan" in r.getMessage()
    ]
    declined = [built[r][1]._stats[1].declined for r in (0, 1)]
    if who == "every rank":
        assert not differ and declined[0] == declined[1] == {said: 1}
    else:
        assert len(differ) == 2 and any(f"(this rank: {said})" in d for d in differ)
        assert declined[0] == {"another rank has no plan for the step": 1}
        assert declined[1] == {said: 1}
    # the layer before it asked the same of this layer, for its post launch with
    # this layer's pre: no rank made that launch, and the layer before is served
    verdicts = _verdicts(built)
    assert verdicts[0] == verdicts[1]
    if layer:
        assert verdicts[0][layer - 1] == (True, False)
        assert all((layer - 1, "post") in built[r][2] for r in (0, 1))


def test_two_healthy_ranks_agree_and_serve(ranks, caplog):
    want = X._ref(LAYERS)
    group, built = ranks()
    out, failed = _step(group, built)
    assert group.made[0] == group.made[1] and not failed
    said = _verdicts(built)
    assert (
        said[0]
        == said[1]
        == {
            0: (True, True),
            1: (True, True),
            2: (True, True),
            3: (True, None),
        }
    )
    made = len(group.made[0])
    # served: the step's end compares the launches, once
    out, failed = _step(group, built)
    assert len(group.made[0]) == len(group.made[1]) == made + 1 and not failed
    for r in (0, 1):
        T._same(out[r], want)
        assert X._launches(built[r][2][-5:]) == X.SERVED


LEAVES = {
    "a condition of the call raises": "e8m0",
    "a condition of the call gives a reason": "e8m0",
    "the step's inputs cannot be read": "inputs",
    "the attention hands wo_a no fused output": "fused",
}


@pytest.mark.parametrize("layer", [0, 2])
@pytest.mark.parametrize("what", sorted(LEAVES))
def test_a_rank_that_leaves_a_paired_layer_in_a_capture_makes_its_collective(
    ranks, monkeypatch, caplog, what, layer
):
    """Inside a graph capture the ranks agree before each paired layer's post launch
    whether it runs the next layer's pre: one collective a paired layer, on every
    rank. A rank that alone leaves such a layer before that launch -- a condition
    that raises or gives a reason, inputs that cannot be read, an attention that
    keeps its own wo_a -- makes that collective all the same. The ranks' collectives
    stay paired to the step's end, which finds that their launches differ: the
    captured step fails on every rank with that one error, and no rank is left in a
    collective another did not make."""
    group, built = ranks()
    out, failed = _step(group, built)  # the first step: every layer and pair agreed
    assert not failed
    before = len(group.made[0])
    X._capturing(monkeypatch)
    lm = built[1][0]  # rank 1's model
    real = ll.step_inputs
    if LEAVES[what] == "e8m0":

        def e8m0(with_indexer):
            if "raises" in what:
                raise AttributeError("no quant of the q LoRA")
            return True

        lm.model.layers[layer].self_attn._q_lora_quant_e8m0 = e8m0
    elif LEAVES[what] == "inputs":

        def step_inputs(attn, backend, forward_batch, rows):
            if group.rank() == 1 and attn.layer_id == layer:
                raise AttributeError("the pool has no get_state_pool")
            return real(attn, backend, forward_batch, rows)

        monkeypatch.setattr(ll, "step_inputs", step_inputs)
    else:
        lm.model.layers[layer].self_attn.fused = False
    with caplog.at_level(logging.INFO):
        out, failed = _step(group, built)
    # the captured step's collectives: one a paired layer, then the launches' digest
    # -- the same on both ranks, in one order (a rank that made another, or none,
    # would have failed ``run``)
    captured = [group.made[r][before:] for r in (0, 1)]
    assert captured[0] == captured[1]
    assert captured[0] == ["all_reduce[2 x int32]"] * (LAYERS - 1) + [
        "all_reduce[8 x int64]"
    ]
    # ... and the step fails on both, with the one error: a graph whose launches
    # differ between the ranks is not captured
    assert not out and sorted(failed) == [0, 1]
    assert all(
        isinstance(e, RuntimeError) and UNPAIRED in str(e) for e in failed.values()
    ), failed
    # rank 1 did not launch the layer (or not its post); rank 0 did
    assert (layer, "post") not in built[1][2][-2 * LAYERS :]


# ---------------------------------------------------------------------------------
# the decision which forward a server's steps run (``layer_launch.serves`` for the
# target's verify steps, ``draft.serves`` for the draft's). On a server of verify
# steps: one vote a rank, whatever the rank found. On a plain decode server: none
# ---------------------------------------------------------------------------------
DSPARK = NS(speculative_algorithm="DSPARK", speculative_num_draft_tokens=7)
PLAIN = NS(speculative_algorithm=None, speculative_num_draft_tokens=None)


@pytest.fixture
def load(world, monkeypatch):  # noqa: F811
    """``load(spec)``: two ranks of a server's TP group deciding in lock step; the
    server's speculative decoding as ``spec`` says (DSpark at 7 tokens a request)."""
    from sglang.srt import runtime_context as rc

    group = TwoRanks()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", group.all_reduce)
    parallel = NS(tp_rank=0, tp_size=2, tp_group=NS(cpu_group=GROUP))
    monkeypatch.setattr(rc, "get_parallel", lambda: parallel)
    monkeypatch.setattr(ll, "_DECIDED", None)

    def server(spec=DSPARK):
        monkeypatch.setattr(rc, "get_spec", lambda: spec)
        return group

    return server


VOTE = ["all_reduce[1 x int32]"]
FOUND = {
    "its server's conditions raise": (
        "server_blockers",
        RuntimeError("no configuration is published"),
        "the server's configuration cannot be read: RuntimeError: no configuration "
        "is published",
    ),
    "its model's conditions raise": (
        "model_blockers",
        KeyError("wq_b"),
        "the model's conditions cannot be read: KeyError: 'wq_b'",
    ),
    "its server has a reason": (
        "server_blockers",
        ["attention DP gathers the MoE's rows"],
        "attention DP gathers the MoE's rows",
    ),
    "its model has a reason": (
        "model_blockers",
        ["layers 5: self_attn.wq_b.weight is not shuffled"],
        "layers 5: self_attn.wq_b.weight is not shuffled",
    ),
}


def _finds(group, ranks, found):
    """A rank's read of its conditions: ``found`` (raised, or returned) on ``ranks``,
    no reason on the others."""

    def read(*args):
        if group.rank() not in ranks:
            return []
        if isinstance(found, Exception):
            raise found
        return list(found)

    return read


@pytest.mark.parametrize("who", ["one rank", "every rank"])
@pytest.mark.parametrize("what", sorted(FOUND))
def test_every_rank_votes_once_on_the_span_launches_whatever_a_rank_found(
    load, monkeypatch, what, who
):
    """A DSpark server: a rank that raised or found a reason -- of its server or of
    its model -- votes like any other, the answer is no on every rank, and nothing
    is raised: the server builds the one-launch layer."""
    group = load()
    part, found, said = FOUND[what]
    bad = (1,) if who == "one rank" else (0, 1)
    for name in ("server_blockers", "model_blockers"):
        monkeypatch.setattr(ll, name, _finds(group, bad if name == part else (), found))
    out, failed = group.run({r: (lambda: ll.serves(NS(), NS())) for r in (0, 1)})
    # no rank raised, none skipped its vote, none made another collective
    assert not failed and group.made == {0: VOTE, 1: VOTE}
    # one answer on every rank, and each rank's own reason
    for r in (0, 1):
        own = said if r in bad else "another rank does not take the span launches"
        assert out[r] == (False, [own])
    assert ll.serving() is False


def test_two_healthy_ranks_vote_once_and_take_the_span_launches(load, monkeypatch):
    group = load()
    for name in ("server_blockers", "model_blockers"):
        monkeypatch.setattr(ll, name, lambda *a: [])
    out, failed = group.run({r: (lambda: ll.serves(NS(), NS())) for r in (0, 1)})
    assert not failed and group.made == {0: VOTE, 1: VOTE}
    assert out == {0: (True, []), 1: (True, [])} and ll.serving()


@pytest.mark.parametrize(
    "spec", [PLAIN, NS(speculative_algorithm="DSPARK", speculative_num_draft_tokens=1)]
)
@pytest.mark.parametrize("raises", [(), (1,), (0, 1)], ids=str)
def test_no_rank_of_a_plain_decode_server_makes_a_collective(
    load, monkeypatch, spec, raises
):
    """A server without verify steps of more than one token (as ``spec.py`` reads the
    server's step): no vote, on no rank, whatever a rank reads or raises -- nothing of
    such a server differs from one without the span launches."""
    group = load(spec)
    monkeypatch.setattr(
        ll, "model_blockers", lambda *a: pytest.fail("the model was read")
    )
    if raises:
        broken = _finds(group, raises, RuntimeError("no configuration"))
        real = ll.server_blockers
        monkeypatch.setattr(
            ll,
            "server_blockers",
            lambda: broken() or real(),
        )
    out, failed = group.run({r: (lambda: ll.serves(NS(), NS())) for r in (0, 1)})
    assert not failed and group.made == {0: [], 1: []}
    for r in (0, 1):
        ok, why = out[r]
        assert ok is False and why
        if r in raises:
            assert why[0].startswith("the server's configuration cannot be read: ")
        elif spec is PLAIN:
            assert why == ["a plain decode server"]
    assert ll.serving() is False


@pytest.mark.parametrize("who", ["one rank", "every rank"])
@pytest.mark.parametrize("what", ["raise", "a reason"])
def test_every_rank_votes_once_on_the_drafts_kernels_whatever_a_rank_found(
    load, monkeypatch, what, who
):
    from sgl_amd_mono.deepseek_v4 import draft

    group = load()
    bad = (1,) if who == "one rank" else (0, 1)
    found = KeyError("stages") if what == "raise" else ["a V4.1 draft"]
    said = (
        "the draft's conditions cannot be read: KeyError: 'stages'"
        if what == "raise"
        else "a V4.1 draft"
    )
    monkeypatch.setattr(ll, "_DECIDED", True)  # the target's, as the ranks agreed
    monkeypatch.setattr(draft, "model_blockers", _finds(group, bad, found))
    out, failed = group.run({r: (lambda: draft.serves(NS(), NS())) for r in (0, 1)})
    assert not failed and group.made == {0: VOTE, 1: VOTE}
    other = "another rank's draft does not take the draft's kernels"
    for r in (0, 1):
        assert out[r] == (False, [said if r in bad else other])


@pytest.mark.parametrize("which", ["the target's", "the draft's"])
def test_a_rank_that_cannot_read_the_tp_group_raises_and_gives_no_answer(
    load, monkeypatch, which
):
    """The TP group itself is read unguarded: a rank that answered "no" without the
    vote would build another forward than the ranks waiting for it in the vote. (No
    rank of a server gets there: SGLang gathers over the same group just before.)"""
    from sglang.srt import runtime_context as rc

    from sgl_amd_mono.deepseek_v4 import draft

    group = load()
    for name in ("server_blockers", "model_blockers"):
        monkeypatch.setattr(ll, name, lambda *a: [])
    monkeypatch.setattr(draft, "model_blockers", lambda *a: [])

    def no_group():
        raise RuntimeError("no parallel state is published")

    monkeypatch.setattr(rc, "get_parallel", no_group)
    if which == "the draft's":
        monkeypatch.setattr(ll, "_DECIDED", True)  # the target's, as the ranks agreed
    decide = draft.serves if which == "the draft's" else ll.serves
    with pytest.raises(RuntimeError, match="no parallel state is published"):
        decide(NS(), NS())
    assert group.made == {0: [], 1: []}
    if which == "the target's":
        assert ll._DECIDED is None  # no answer is kept for the draft


@pytest.mark.parametrize("target", [None, False])
def test_beside_another_target_no_rank_votes_on_the_draft(load, monkeypatch, target):
    """The target's decision is the ranks' agreed one: where it is not the span
    launches, every rank keeps the draft's forward and none makes a collective."""
    from sgl_amd_mono.deepseek_v4 import draft

    group = load()
    monkeypatch.setattr(ll, "_DECIDED", target)
    monkeypatch.setattr(
        draft, "model_blockers", lambda *a: pytest.fail("the draft was read")
    )
    out, failed = group.run({r: (lambda: draft.serves(NS(), NS())) for r in (0, 1)})
    assert not failed and group.made == {0: [], 1: []}
    assert out == {0: (False, [draft.BESIDE]), 1: (False, [draft.BESIDE])}


# ---------------------------------------------------------------------------------
# the draft stages' build: what a rank fails at alone -- its checks, its launches
# built and compiled, its buffers -- is agreed before any set-up that exchanges with
# the other ranks; a rank that fails inside such a set-up is not voted on
# ---------------------------------------------------------------------------------
VOTE = ["all_reduce[1 x int32]"]  # (the votes: one flag)
EXCHANGE = "all_reduce[2 x int32]"  # a peer set-up's collective, told from a vote


def _exchange():
    """A peer set-up's collective (a peer buffer's handshake): the ranks meet in it."""
    dist.all_reduce(
        torch.tensor([1, 1], dtype=torch.int32), op=dist.ReduceOp.MIN, group=GROUP
    )


def _draft_stage_module(
    monkeypatch, events, fails, refused=None, everywhere=False, differs=None
):
    """``gfx950/t1/draft_stage.py`` by its file, with the kernels' modules it imports
    at its build stood in for: each records what a rank did (``events[rank]``), and
    the step named by ``fails`` raises on rank 1 (``everywhere``: on both ranks).
    ``refused``: a peer set-up whose handshake the peer buffer refuses, on both ranks
    (its own agreement). ``differs``: a peer set-up that finds its buffer laid out
    otherwise than its launches were compiled for, on both ranks."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    import sgl_amd_mono

    def did(name):
        """A rank's step ``name``: raises on rank 1 (``everywhere``: on each rank)
        where the test fails it."""
        rank = GROUPS[-1].rank()
        if fails == name and (everywhere or rank == 1):
            raise RuntimeError(f"rank {rank}'s {name} fails")
        events[rank].append(name)

    def exchanged(name):
        """A peer set-up: a rank that fails in it fails before its collective, with
        the other rank in it."""
        from sgl_amd_mono.common.peer import PeerMemoryError

        rank = GROUPS[-1].rank()
        if fails == name and rank == 1:
            raise RuntimeError(f"rank 1's {name} fails")
        _exchange()
        if refused == name:  # after the handshake's vote: every rank raises it
            raise PeerMemoryError("peer memory handshake failed on another rank")
        if differs == name:  # what the t1 layer's attach raises, alike on every rank
            raise RuntimeError(
                "t1: the peer buffer's geometry (512, 0, 1024, 9) is not the one the "
                "launches were compiled on, (256, 0, 512, 9)"
            )
        events[rank].append(name)

    def step(name):
        def make(*args, **kwargs):
            did(name)

            def prepare(*a):
                did(f"{name}.prepare")
                # a handle as the FFN's: the two launchers a stage's steps call
                return NS(rug=(LAUNCHER, "the route's layout"), down=LAUNCHER)

            return NS(
                plan="plan",
                prepare=prepare,
                attach=attach,
                # (the FFN's: its launches compiled by the rank alone, before the vote)
                precompile=lambda tp: did(f"{name}'s compile"),
            )

        return make

    def attach(**kw):
        exchanged("the FFN's attach")

    def two_steps(name):
        """A launch that sums over the ranks: made by the rank alone (built, compiled,
        its output allocated), then its peer set-up."""

        def agreement():  # the embedding's, on its shards: a vote of the ranks
            dist.all_reduce(
                torch.tensor([1], dtype=torch.int32), op=dist.ReduceOp.MIN, group=GROUP
            )
            did(f"{name}'s agreement")

        def make(*args, **kwargs):
            did(name)
            return NS(
                k=LAUNCHER,
                exchange=lambda *a, **kw: exchanged(f"{name}'s exchange"),
                resolve=agreement,
            )

        return make

    base = "sgl_amd_mono.deepseek_v4.gfx950"
    fakes = {
        f"{base}.stages.mhc_boundary": dict(MhcBoundary=step("the boundary")),
        f"{base}.t1.draft_attn": dict(
            build_dattn=step("the attention core"), DattnCfg=lambda rows: rows
        ),
        f"{base}.t1.span_runtime": dict(FamilyState=step("the core's state")),
        f"{base}.t1.draft_embed": dict(EmbedLaunch=two_steps("the embedding")),
    }
    # the two packages the modules live in, stood in for as well (their own
    # ``__init__`` imports AITER's kernels, which a CPU job does not have)
    packages = {}
    for name in (f"{base}.stages", f"{base}.t1"):
        packages[name] = types.ModuleType(name)
        packages[name].__path__ = []
        monkeypatch.setitem(sys.modules, name, packages[name])
    for name, members in fakes.items():
        module = types.ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        setattr(packages[parent], child, module)
    path = Path(sgl_amd_mono.__file__).parent / "deepseek_v4/gfx950/t1/draft_stage.py"
    spec = importlib.util.spec_from_file_location(f"{base}.t1.draft_stage", path)
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    # (the draft host's build imports it by this name)
    monkeypatch.setitem(sys.modules, f"{base}.t1.draft_stage", ds)
    packages[f"{base}.t1"].draft_stage = ds
    monkeypatch.setattr(ds, "DraftTail", two_steps("the tail"))
    monkeypatch.setattr(ds, "ffn_launch", step("the FFN"))
    monkeypatch.setattr(
        ds.DraftStages, "precompile", lambda self: did("the launches' compile")
    )

    def weights(st):
        rank = GROUPS[-1].rank()
        if fails == "a stage's tensors" and rank == 1:
            raise ValueError("draft stage 1 wq_b.weight: (4, 4) torch.float32")
        z = torch.zeros(2)
        b = {
            k: z
            for k in (
                "hc_ffn_fn",
                "hc_ffn_scale",
                "hc_ffn_base",
                "post_attention_layernorm.weight",
            )
        }
        return b, {}, (z, z)

    monkeypatch.setattr(ds, "_stage_weights", weights)
    return ds


GROUPS = []  # the group of the test in flight (the stand-ins above ask it the rank)
LAUNCHER = NS(func=None)  # a FlyDSL launcher's place in a stand-in's handle
# what a rank does by itself, in the build's order; then the three peer set-ups
LOCAL = [
    "the boundary",
    "the attention core",
    "the core's state",
    "the FFN",
    "the embedding",
    "the tail",
    "the launches' compile",
    "the FFN's compile",
]
EXCHANGES = ["the embedding's exchange", "the tail's exchange", "the FFN's attach"]


@pytest.fixture
def stages(monkeypatch):
    """``stages(fails)``: (the group, what each rank did, ``build(rank)`` of the
    draft's stages on a rank) with the step ``fails`` failing on rank 1."""
    from sgl_amd_mono.deepseek_v4 import layer_state as ls

    def make(fails=None, refused=None, everywhere=False, differs=None):
        group = TwoRanks()
        GROUPS.append(group)
        monkeypatch.setattr(dist, "all_reduce", group.all_reduce)
        events = {0: [], 1: []}
        ds = _draft_stage_module(
            monkeypatch, events, fails, refused, everywhere, differs
        )

        def blockers(stage, hf_config, tp):
            if fails == "a stage's code path" and group.rank() == 1:
                return ["the query's heads are not normed"]
            return []

        def moe_state(mlp, **kw):
            if fails == "a stage's MoE" and group.rank() == 1:
                raise KeyError("experts.w13_weight")
            kw["copies"]["a copy of the MoE's", kw["layer"]] = "kept"
            return {}, {}

        monkeypatch.setattr(ls, "draft_blockers", blockers)
        monkeypatch.setattr(ls, "moe_state", moe_state)
        stage = NS(
            self_attn=NS(wq_a=NS(weight=torch.zeros(1)), layer_id=0),
            mlp=NS(),
            stage_id=0,
        )
        model = NS(stages=[stage, stage, stage], forward=lambda *a: None)
        copies = {0: {}, 1: {}}

        def build(r):
            return ds.DraftStages(model, NS(), 1.0, copies[r], r, 2, GROUP)

        return NS(group=group, events=events, build=build, copies=copies, model=model)

    yield make
    GROUPS.clear()


def test_two_healthy_ranks_build_the_draft_stages_in_one_order(stages):
    s = stages()
    built, failed = s.group.run({r: (lambda r=r: s.build(r)) for r in (0, 1)})
    assert not failed and sorted(built) == [0, 1]
    # one vote on what the ranks did alone, then the three peer set-ups
    assert s.group.made[0] == s.group.made[1] == VOTE + [EXCHANGE] * 3
    for r in (0, 1):
        did = s.events[r]
        # everything a rank does by itself comes before the first exchange ...
        assert did[: len(LOCAL)] == LOCAL
        before = did[: did.index(EXCHANGES[0])]
        assert before[len(LOCAL) :] == ["the boundary.prepare"] * 3
        # ... the set-ups in one order, and after them the FFN's handles alone
        assert [e for e in did if e in EXCHANGES] == EXCHANGES
        assert did[did.index(EXCHANGES[-1]) + 1 :] == ["the FFN.prepare"] * 3
        # the build hears of the stages' copies -- the boundaries' weights in another
        # precision, the MoE's -- once the ranks agreed
        kept = set(s.copies[r])
        assert {k for k in kept if "MoE" in k[0]} == {
            ("a copy of the MoE's", 1000 + i) for i in range(3)
        }
        assert {k[:2] for k in kept if "MoE" not in k[0]} == {
            ("draft stage weight copy", i) for i in range(3)
        }
        # each stage's FFN launches are held compiled (compiled.Launch): a step
        # calls them through the layer's own ``run_ffn``
        assert len(built[r].st) == 3
        for st in built[r].st:
            launch, layout = st["hf"].rug
            assert layout == "the route's layout"
            for held in (launch, st["hf"].down):
                assert isinstance(held, compiled.Launch)
                assert held.launch is LAUNCHER


def test_the_stages_resolve_is_the_embedding_launchs_agreement(stages):
    """``DraftStages.resolve``, which the draft host calls at the first routed step
    before any launch (test_deepseek_v4_draft_host.py), is the embedding launch's
    agreement on its shards (test_deepseek_v4_draft_embed_ranks.py): one vote of the
    ranks, and nothing else."""
    s = stages()
    built, failed = s.group.run({r: (lambda r=r: s.build(r)) for r in (0, 1)})
    assert not failed
    before = {r: (len(s.events[r]), len(s.group.made[r])) for r in (0, 1)}
    _, failed = s.group.run({r: (lambda r=r: built[r].resolve()) for r in (0, 1)})
    assert not failed
    for r in (0, 1):
        events, made = before[r]
        assert s.events[r][events:] == ["the embedding's agreement"]
        assert s.group.made[r][made:] == VOTE


@pytest.mark.parametrize(
    "fails", ["a stage's code path", "a stage's tensors", "a stage's MoE"] + LOCAL
)
def test_a_draft_stage_that_one_rank_cannot_build_stops_every_rank_before_an_exchange(
    stages, fails
):
    """What a rank fails at by itself -- a check, a launch it builds, the embedding
    launch's or another launch's compile, a weight copy -- is voted before anything
    is exchanged: no rank enters a peer set-up, and the build is told of no copy."""
    s = stages(fails)
    built, failed = s.group.run({r: (lambda r=r: s.build(r)) for r in (0, 1)})
    assert not built and sorted(failed) == [0, 1]
    assert s.group.made == {0: VOTE, 1: VOTE}
    assert not set(s.events[0] + s.events[1]) & set(EXCHANGES)
    # the rank says its reason, the other that another rank did not build; and the
    # build is told of no copy of stages that are not the ranks'
    assert isinstance(failed[0], NotImplementedError)
    assert str(failed[0]) == "the draft's stages do not build on another rank"
    assert s.copies == {0: {}, 1: {}}
    said = str(failed[1])
    if fails == "a stage's code path":
        assert said == "draft stage 0: the query's heads are not normed"
    elif fails == "a stage's tensors":
        assert said.startswith("draft stage 1 wq_b.weight")
    elif fails == "a stage's MoE":
        assert said == "'experts.w13_weight'"
    else:
        assert said == f"rank 1's {fails} fails"


def test_an_ffn_compile_that_fails_on_every_rank_stops_every_rank_before_an_exchange(
    stages,
):
    """The FFN's launches are compiled by each rank alone, before the vote, as the
    other launches are: where no rank can compile them (an AITER or a FlyDSL they do
    not trace on), each rank fails with its own error, the ranks still vote, and no
    rank enters a peer set-up."""
    s = stages("the FFN's compile", everywhere=True)
    built, failed = s.group.run({r: (lambda r=r: s.build(r)) for r in (0, 1)})
    assert not built and sorted(failed) == [0, 1]
    assert s.group.made == {0: VOTE, 1: VOTE}
    assert not set(s.events[0] + s.events[1]) & set(EXCHANGES)
    for r in (0, 1):
        assert type(failed[r]) is RuntimeError
        assert str(failed[r]) == f"rank {r}'s the FFN's compile fails"
        # everything a rank does alone before it was done, the other compiles too
        assert s.events[r] == LOCAL[:-1]
    assert s.copies == {0: {}, 1: {}}


def test_a_peer_buffer_laid_out_otherwise_than_the_ffn_was_compiled_for_is_raised(
    stages,
):
    """The FFN's attach compiles nothing: it holds the peer buffer it made to the
    geometry its down launch was built on. A buffer laid out otherwise is found
    inside the set-up, by every rank alike, and is raised as a failure of the set-up
    (``ExchangeFailed``), not voted on."""
    from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed

    s = stages(differs="the FFN's attach")
    built, failed = s.group.run({r: (lambda r=r: s.build(r)) for r in (0, 1)})
    assert not built and sorted(failed) == [0, 1]
    for r in (0, 1):
        assert isinstance(failed[r], ExchangeFailed)
        assert isinstance(failed[r].__cause__, RuntimeError)
        assert "the peer buffer's geometry" in str(failed[r])
        assert "the server stops" in str(failed[r])
        # the two set-ups before it and its own collective were made, and no vote after
        assert s.group.made[r] == VOTE + [EXCHANGE] * 3
        assert [e for e in s.events[r] if e in EXCHANGES] == EXCHANGES[:2]
    assert s.copies == {0: {}, 1: {}}


@pytest.mark.parametrize("fails", EXCHANGES)
def test_a_rank_that_fails_inside_a_peer_set_up_is_raised_and_not_voted_on(
    stages, fails
):
    """Inside a set-up the other rank is in the set-up's collective: the failing rank
    makes no vote there (it would be another collective than the other rank's) and
    raises ``ExchangeFailed``, which stops the server."""
    from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed

    s = stages(fails)
    built, failed = s.group.run(
        {r: (lambda r=r: s.build(r)) for r in (0, 1)}, check=False
    )
    done = EXCHANGES.index(fails)  # the set-ups both ranks finished before it
    assert not built
    assert isinstance(failed[1], ExchangeFailed)
    assert f"rank 1's {fails} fails" in str(failed[1])
    assert "the server stops" in str(failed[1])
    assert isinstance(failed[1].__cause__, RuntimeError)
    # rank 1 made no collective after its failure; rank 0 is in the set-up's own,
    # which no vote of rank 1 pairs with (a server's teardown ends it; here the
    # stand-in's group does, and the set-up raises that as its own failure)
    assert s.group.made[1] == VOTE + [EXCHANGE] * done
    assert s.group.made[0] == VOTE + [EXCHANGE] * (done + 1)
    left = failed[0].__cause__
    assert isinstance(left, Unpaired) and "the other ended without it" in str(left)


@pytest.mark.parametrize("refused", EXCHANGES)
def test_a_handshake_the_peer_buffer_refuses_is_every_ranks_refusal(stages, refused):
    """The peer buffer votes on a handshake that failed, and every rank raises its
    refusal at the same point: it comes out of the build as itself, not as a failure
    inside an exchange, and the ranks refuse together (the build's agreement)."""
    from sgl_amd_mono.common.peer import PeerMemoryError
    from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed

    s = stages(refused=refused)
    built, failed = s.group.run({r: (lambda r=r: s.build(r)) for r in (0, 1)})
    done = EXCHANGES.index(refused) + 1  # the set-ups both ranks went through
    assert not built and sorted(failed) == [0, 1]
    for r in (0, 1):
        assert type(failed[r]) is PeerMemoryError
        assert not isinstance(failed[r], ExchangeFailed)
    assert s.group.made[0] == s.group.made[1] == VOTE + [EXCHANGE] * done
    # stages that were not built to the end hand their caller no copy
    assert s.copies == {0: {}, 1: {}}


# ---------------------------------------------------------------------------------
# the draft host's build (``draft_host.build``): the stages' build, then the ranks'
# agreement on it -- the collective a rank that failed by itself goes to, and the
# one a rank that failed inside a peer set-up must not
# ---------------------------------------------------------------------------------
@pytest.fixture
def host(stages, monkeypatch):
    """``host(fails, refused)``: the stand-in stages of ``stages`` with ``built(rank)``,
    the draft host's own build on a rank."""
    import importlib.util
    from pathlib import Path

    from sglang.srt import runtime_context as rc

    import sgl_amd_mono

    def make(fails=None, refused=None, everywhere=False):
        s = stages(fails, refused, everywhere)
        path = (
            Path(sgl_amd_mono.__file__).parent / "deepseek_v4/gfx950/t1/draft_host.py"
        )
        spec = importlib.util.spec_from_file_location(
            "deepseek_v4_draft_host_ranks", path
        )
        dh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dh)

        class Parallel:  # the TP group, as the rank (the thread) that asks sees it
            tp_size, attn_cp_size, tp_group = 2, 1, NS(cpu_group=GROUP)
            tp_rank = property(lambda self: s.group.rank())

        monkeypatch.setattr(rc, "get_parallel", Parallel)

        def built(r):
            ctx = NS(deadline_s=1.0, copies=s.copies[r])
            return dh.build(s.model, NS(), ctx, batch=1)

        s.built, s.DraftHost = built, dh.DraftHost
        return s

    return make


def _build(s, check=True):
    return s.group.run({r: (lambda r=r: s.built(r)) for r in (0, 1)}, check=check)


def test_two_healthy_ranks_build_the_draft_host(host):
    s = host()
    hosts, failed = _build(s)
    assert not failed
    assert all(isinstance(hosts[r], s.DraftHost) for r in (0, 1))
    # the stages' vote, their three peer set-ups, the build's vote
    assert s.group.made[0] == s.group.made[1] == VOTE + [EXCHANGE] * 3 + VOTE
    # the ranks agreed: the build's context is told of each rank's copies
    for r in (0, 1):
        assert {k[:2] for k in s.copies[r] if "MoE" not in k[0]} == {
            ("draft stage weight copy", i) for i in range(3)
        }
        assert {k for k in s.copies[r] if "MoE" in k[0]} == {
            ("a copy of the MoE's", 1000 + i) for i in range(3)
        }


@pytest.mark.parametrize(
    "fails",
    ["the embedding", "the tail", "the launches' compile", "the FFN's compile"],
)
@pytest.mark.parametrize("everywhere", [False, True])
def test_a_launch_that_does_not_compile_is_every_ranks_fallback_before_an_exchange(
    host, fails, everywhere
):
    """The embedding launch's compile (it is built, compiled and its output allocated
    in one step of the rank's own), the tail's build, the other launches' compile,
    the FFN's launches' compile: a rank that fails there has exchanged nothing.
    Whether one rank fails or every rank does, every rank refuses the draft's stages
    -- the draft's own forward runs -- and no rank enters a peer set-up."""
    s = host(fails, everywhere=everywhere)
    hosts, failed = _build(s)
    assert not hosts and sorted(failed) == [0, 1]
    assert s.group.made == {0: VOTE + VOTE, 1: VOTE + VOTE}
    assert not set(s.events[0] + s.events[1]) & set(EXCHANGES)
    for r in (0, 1):
        assert isinstance(failed[r], NotImplementedError)
        assert str(failed[r]).startswith(
            "the draft stages did not build on this or another rank ("
        )
    assert f"rank 1's {fails} fails" in str(failed[1])
    # the other rank says its own failure where it failed too, and else that another
    # rank did not build
    theirs = f"rank 0's {fails} fails" in str(failed[0])
    assert theirs == everywhere
    assert s.copies == {0: {}, 1: {}}


def test_a_rank_that_fails_after_the_last_set_up_is_every_ranks_fallback(host):
    """What is left for a rank to do by itself after the last set-up -- a stage's FFN
    handle -- is followed by the build's vote on every rank: a failure there is
    every rank's refusal too. The other rank built its stages to the end, copies
    and all; the build's context is told of none, on either rank: the copies are
    registered after the vote, not when a rank's stages are built."""
    s = host("the FFN.prepare")
    hosts, failed = _build(s)
    assert not hosts and sorted(failed) == [0, 1]
    assert s.group.made[0] == s.group.made[1] == VOTE + [EXCHANGE] * 3 + VOTE
    assert all(isinstance(failed[r], NotImplementedError) for r in (0, 1))
    assert "rank 1's the FFN.prepare fails" in str(failed[1])
    # rank 0 did everything a healthy rank does, the stages' FFN handles included
    assert s.events[0][-3:] == ["the FFN.prepare"] * 3
    assert s.copies == {0: {}, 1: {}}


@pytest.mark.parametrize("fails", EXCHANGES)
def test_the_build_makes_no_vote_for_a_rank_that_failed_inside_a_peer_set_up(
    host, fails
):
    """The build's vote is a collective too: a rank that failed inside a set-up does
    not make it (the other rank is in the set-up's own), and the failure leaves the
    build as it is. The server stops with it."""
    from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed

    s = host(fails)
    hosts, failed = _build(s, check=False)
    done = EXCHANGES.index(fails)
    assert not hosts and isinstance(failed[1], ExchangeFailed)
    assert f"rank 1's {fails} fails" in str(failed[1])
    # rank 1: the stages' vote, the set-ups before the one it failed in, and no
    # collective after it. Rank 0 is in that set-up's collective, never in a vote
    assert s.group.made[1] == VOTE + [EXCHANGE] * done
    assert s.group.made[0] == VOTE + [EXCHANGE] * (done + 1)


@pytest.mark.parametrize("refused", EXCHANGES)
def test_a_refused_handshake_is_every_ranks_fallback(host, refused):
    s = host(refused=refused)
    hosts, failed = _build(s)
    done = EXCHANGES.index(refused) + 1
    assert not hosts and sorted(failed) == [0, 1]
    assert s.group.made[0] == s.group.made[1] == VOTE + [EXCHANGE] * done + VOTE
    for r in (0, 1):
        assert isinstance(failed[r], NotImplementedError)
        assert "PeerMemoryError: peer memory handshake failed" in str(failed[r])
    assert s.copies == {0: {}, 1: {}}


def test_the_draft_stages_register_what_is_no_tensor_of_sglangs(monkeypatch):
    """A weight a draft launch reads in another precision is a copy the build is told
    of; the stage's own tensor, and a view of one, is not."""
    ds = _draft_stage_module(monkeypatch, {0: [], 1: []}, None)
    stage = torch.nn.Module()
    stage.self_attn = torch.nn.Module()
    stage.hc_ffn_fn = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    stage.hc_ffn_scale = torch.nn.Parameter(
        torch.zeros(3, dtype=torch.bfloat16), requires_grad=False
    )
    stage.self_attn.freqs_cis = torch.zeros(4, 2, dtype=torch.complex64)
    made = {
        "hc_ffn_fn": stage.hc_ffn_fn.data.float().contiguous(),
        "hc_ffn_scale": stage.hc_ffn_scale.data.float().contiguous(),
        "freqs": torch.view_as_real(stage.self_attn.freqs_cis).flatten(1).contiguous(),
        "not a tensor": 3,
    }
    copies = {}
    ds._keep_copies(copies, 2, ds._own(stage), made)
    assert list(copies) == [("draft stage weight copy", 2, "hc_ffn_scale")]
    assert copies["draft stage weight copy", 2, "hc_ffn_scale"] is made["hc_ffn_scale"]


# ---------------------------------------------------------------------------------
# the sampled Markov block's factory (``draft_sampler._factory``): what a rank can
# refuse by itself is voted before a runner's peer set-up
# ---------------------------------------------------------------------------------
class DSparkV4MarkovHead:
    """SGLang's Markov head, as ``draft_sampler.why_not`` and the sampler read it: a
    shard of 8 tokens on a rank of a group of 8."""

    step_logits_activation = step_softcap = step_vocab_limit = None
    vocab_shard, vocab_size = "the lm head's", 64

    def __init__(self, rank, w1):
        self._tp_shard = NS(org_vocab_start=0, org_vocab_end=8)
        self._shard_group = NS(rank_in_group=rank, world_size=8, cpu_group=GROUP)
        self.markov_w1 = NS(weight=w1)
        self.markov_w2 = NS(weight=torch.zeros(8, 512, dtype=torch.bfloat16))

    def step_logits_dtype(self, dtype):
        return torch.float32


@pytest.fixture
def factory(monkeypatch):
    """``factory(fails, refused)``: (the group, what each rank did, ``made(rank)`` --
    SGLang's call of the draft's sampler factory on a rank)."""
    from sgl_amd_mono.common.peer import PeerMemoryError
    from sgl_amd_mono.deepseek_v4 import draft_sampler as sampler

    def make(fails=None, refused=False):
        group = TwoRanks()
        monkeypatch.setattr(dist, "all_reduce", group.all_reduce)
        events = {0: [], 1: []}

        def did(name):
            rank = group.rank()
            if fails == name and rank == 1:
                raise RuntimeError(f"rank 1's {name} fails")
            events[rank].append(name)

        class Runner:  # ``draft_markov.MarkovRunner``: its constructor is its set-up
            def __init__(self, *args):
                if fails == "the runner's peer set-up" and group.rank() == 1:
                    raise RuntimeError("rank 1's the runner's peer set-up fails")
                _exchange()
                if refused:  # after the handshake's vote: every rank raises it
                    raise PeerMemoryError(
                        "peer memory handshake failed on another rank"
                    )
                events[group.rank()].append("the runner's peer set-up")
                self.kernel = lambda b: LAUNCHER

            def precompile(self, b):
                did("the launch's compile")

        def template(t):
            if fails == "a template's module that does not import":
                if group.rank() == 1:
                    raise ImportError("rank 1's template does not import")
            return NS(MarkovRunner=Runner)

        monkeypatch.setattr(sampler, "_markov", template)
        monkeypatch.setattr(sampler._Sampler, "disagrees", lambda self, t, top: None)

        def made(r):
            w1 = torch.zeros(4, 512, dtype=torch.bfloat16)
            if fails == "a weight that is not contiguous" and r == 1:
                w1 = torch.zeros(4, 1024, dtype=torch.bfloat16)[:, ::2]
            if fails == "a head that cannot be read" and r == 1:
                w1 = None  # (the first thing ``why_not`` reads of it raises)
            model = NS(
                markov_head=DSparkV4MarkovHead(r, w1),
                sample_from_anchor=True,
                lm_head=NS(
                    num_embeddings_per_partition=8,
                    weight=torch.zeros(1, dtype=torch.bfloat16),
                ),
            )
            noise = NS(key=9)
            if fails == "a noise key that cannot be read" and r == 1:
                noise = NS()
            pick = sampler._factory(
                model,
                1.0,
                gamma=6,
                max_bs=8,
                greedy_draft=False,
                noise=noise,
                draft_tokens=None,
                step_logits=torch.zeros(8, 6, 8),
                step_temperatures=None,
            )
            return pick(1), pick(2)

        return NS(group=group, events=events, made=made)

    return make


def _factories(f, check=True):
    return f.group.run({r: (lambda r=r: f.made(r)) for r in (0, 1)}, check=check)


def test_two_healthy_ranks_take_the_markov_launch_at_one_request(factory):
    f = factory()
    out, failed = _factories(f)
    assert not failed
    for r in (0, 1):
        one, two = out[r]
        assert one is not None and two is None  # (two requests: SGLang's block)
        assert f.events[r] == ["the runner's peer set-up", "the launch's compile"]
    # the vote on what a rank reads by itself, the runner's set-up, the vote on the
    # build, the vote on the template's blocks
    assert f.group.made[0] == f.group.made[1] == VOTE + [EXCHANGE] + VOTE + VOTE


@pytest.mark.parametrize(
    "fails",
    [
        "a weight that is not contiguous",
        "a head that cannot be read",
        "a noise key that cannot be read",
        "a template's module that does not import",
    ],
)
def test_a_weight_one_rank_cannot_read_is_every_ranks_fallback_before_a_runner(
    factory, fails
):
    """A Markov weight that is not contiguous on one rank, a head whose read raises
    there, anything else the sampler reads of the model or imports: found with what
    the rank does by itself, before the first vote, so both ranks keep SGLang's block
    after that one vote and no rank makes a runner -- none enters a peer set-up."""
    f = factory(fails)
    out, failed = _factories(f)
    assert not failed and out == {0: (None, None), 1: (None, None)}
    assert f.group.made == {0: VOTE, 1: VOTE}
    assert f.events == {0: [], 1: []}


def test_a_launch_one_rank_cannot_compile_is_every_ranks_fallback(factory):
    """The compile comes after the runners' set-ups and before the next vote, which
    every rank makes: both ranks keep SGLang's block."""
    f = factory("the launch's compile")
    out, failed = _factories(f)
    assert not failed and out == {0: (None, None), 1: (None, None)}
    assert f.group.made[0] == f.group.made[1] == VOTE + [EXCHANGE] + VOTE


def test_a_runner_whose_handshake_is_refused_is_every_ranks_fallback(factory):
    f = factory(refused=True)
    out, failed = _factories(f)
    assert not failed and out == {0: (None, None), 1: (None, None)}
    assert f.group.made[0] == f.group.made[1] == VOTE + [EXCHANGE] + VOTE


def test_the_factory_makes_no_vote_for_a_rank_that_failed_inside_a_runners_set_up(
    factory,
):
    from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed

    f = factory("the runner's peer set-up")
    out, failed = _factories(f, check=False)
    assert not out and isinstance(failed[1], ExchangeFailed)
    assert "the sampled Markov block's peer set-up (t1) failed on this rank" in str(
        failed[1]
    )
    # rank 1 made its first vote and nothing after its failure; rank 0 is in the
    # runner's set-up, with no vote of rank 1 to pair with
    assert f.group.made == {0: VOTE + [EXCHANGE], 1: VOTE}
