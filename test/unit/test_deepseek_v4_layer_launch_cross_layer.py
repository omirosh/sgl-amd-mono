# SPDX-License-Identifier: Apache-2.0
"""layer_launch's cross-layer launch: a layer's post launch that runs the next layer's pre.

The stand-in of SGLang and the span hosts are ``test_deepseek_v4_layer_launch``'s; the
hosts here also write a pre's cache rows (the ring rows of the step, a state row), and a
``post`` host built for ``key.next_pre`` runs the next layer's pre on its own outputs,
with that layer's step inputs and pools under ``next.``. A routed step must reproduce
the layers' own forwards; what a layer does where the next layer does not take a step,
and what the first-step check holds of a pair, are the cases below.
"""

import logging
import sys
import types
from types import SimpleNamespace as NS

import pytest
import test_deepseek_v4_layer_launch as T
import torch
from test_deepseek_v4_layer_launch import world  # noqa: F401 (the fixture)

from sgl_amd_mono.deepseek_v4 import layer_launch as ll

PAD = 3  # (the "pad" knob) columns of a q_lora_norm buffer no launch writes
SHARED_SLOT = (
    40  # the compressed slot of a served step's rows that end no block (none writes it)
)
BLOCK_SLOT = 41  # the compressed slot of the stand-in step's row that ends a block
LEFT = "more left out as written by two or more of the step's rows"


class Handle(tuple):
    """A host's handle with its output buffers (span_host.Handle.outs): allocated at
    prepare, uninitialized, written in place by every launch."""

    outs: dict


class XHost(T.Host):
    """The stand-in host with a pre that writes its layer's cache rows; for a key with
    ``next_pre``, the post launch and the next layer's pre in one."""

    def __init__(self, key, made, knobs, **kw):
        super().__init__(key, made, **kw)
        self.knobs = knobs
        self.family = ("x", key.preset, key.next_pre)
        self.verified = 0
        self.states = {}  # layer -> the state it was prepared with
        self.dropped = False
        if key.next_pre:
            # as span_host.SpanHost: the built kernel's plan, the launch's own variant check among its groups,
            # and, with the "built" knob, the kernel's name (its build's key: a dict)
            self.built = NS(
                plan=NS(
                    groups=[
                        NS(name="wob"),
                        NS(name="down"),
                        NS(name="variant"),
                        NS(name="next.fronta"),
                    ]
                )
            )
            if "built" in knobs:
                self.built.name = (
                    f"dsv4_x_r{key.ratio}_n{key.next_ratio}_h{int(key.hash_route)}"
                )
                self.built.key = {"family": "x", "tp": 8}
        self.outs = {}  # layer -> its output tensors (the same objects at every step)
        self.given = []  # (layer, ins, pools) of each run

    def drop(
        self,
    ):  # as span_host.SpanHost: the host leaves its family before any attach
        self.dropped = True

    def prepare(self, state, meta):
        handle = Handle(super().prepare(state, meta))
        handle.outs = self.outs.setdefault(meta["layer"], {})
        self.states[meta["layer"]] = state
        name = {("pre", 4): "q_lora_norm", ("post", 4): "next.q_lora_norm"}.get(
            (
                self.key.preset,
                self.key.next_ratio if self.key.next_pre else self.key.ratio,
            )
        )
        if (
            self.knobs.get("pad")
            and name
            and (self.key.next_pre or self.key.preset == "pre")
        ):
            # a buffer wider than what the launch writes, holding what the allocation held
            # (every host's own garbage): the launch writes its first H columns
            g = torch.Generator().manual_seed(id(self) % (1 << 31))
            handle.outs[name] = torch.randn(T.ROWS, T.H + PAD, generator=g).to(T.BF16)
        if self.key.next_pre:  # the next layer's whole state and meta, under "next."
            assert meta["next_layer"] == meta["layer"] + 1 == meta["next"]["layer"]
            assert meta["next"]["ratio"] == self.key.next_ratio
            assert {"next.hc_attn_fn", "next.self_attn.w", "hc_attn_fn"} <= set(state)
        else:
            assert not [n for n in state if n.startswith("next.")]
        return handle

    def bad(self):
        return self.knobs.get("pair_off") if self.key.next_pre else None

    def verify(self, group):
        self.verified += 1
        if self.key.next_pre and self.knobs.get("pair_verify"):
            return [self.knobs["pair_verify"]]
        return []

    @staticmethod
    def _write(x, ins, pools, at=""):
        """A pre's cache rows: the step's ring rows and the write plan's state row."""
        pools[at + "pool:unified_kv"][ins[at + "swa_loc"].long()] = x
        pools[at + "pool:attn_state"][0] = x.float()[0, :6]

    def _kept(self, layer, out):
        """As span_host.SpanHost: a layer's outputs are its handle's tensors, written in
        place, the same objects at every step."""
        kept = self.outs.setdefault(layer, {})
        for k, v in out.items():
            if k not in kept:
                kept[k] = v.clone()
            elif (
                kept[k].shape != v.shape
            ):  # (the "pad" knob) the columns the launch writes
                kept[k][:, : v.shape[1]].copy_(v)
            else:
                kept[k].copy_(v)
        return {k: kept[k] for k in out}

    def run(self, name, handle, ins, pools):
        key = self.key
        if key.next_pre and self.knobs.get("fail_pair"):
            raise RuntimeError("a pair launch that fails")
        self.given.append((handle[1], ins, pools))
        out = super().run(name, handle, ins, pools)
        if key.preset == "pre":
            self._write(out.get("A.x", ins.get("A.x")), ins, pools)
            self._race(ins, pools)
        if not key.next_pre:
            assert not [k for k in ins if k.startswith("next.")]
            return self._kept(handle[1], out)
        self.made[-1] = (handle[1], "post+nextPre")
        r = key.next_ratio
        assert {"next.metadata", "next.swa_loc", "next.swa_pages", "next.positions",
                f"next.plan_w.c{r}", f"next.plan_c.c{r}", f"next.out_loc.c{r}"} <= set(ins)  # fmt: skip
        assert {"next.pool:unified_kv", "next.pool:attn_state"} <= set(pools)
        assert (
            ("next.idx.k_slot" in ins)
            == (r == 4)
            == ("next.pool:index_k_payload" in pools)
        )
        # the next layer's pre on this launch's own outputs
        a = T.boundary_a(
            out["ffn_out"], out["B.residual"], out["B.post"], out["B.comb"]
        )
        x = a[1]
        nxt = {
            "A.residual": a[0],
            "A.x": x,
            "A.post": a[2],
            "A.comb": a[3],
            "q_out": T.q_out_of(x),
            "q_rope": T.q_rope_of(x),
        }
        if r == 4:
            q4, qs = T.idx_q_of(T.q_lora_of(x))
            nxt.update({"idx.q_fp4": q4, "idx.q_scale": qs, "idx.weights": T.idx_weights_of(x),
                        "q_lora_norm": T.q_lora_of(x)})  # fmt: skip
        flip = self.knobs.get("flip")  # an output of the launch off by one bit
        if flip in nxt:
            t = nxt[flip].clone()
            t.view(torch.uint8).view(-1)[0] ^= 1
            nxt[flip] = t
        elif flip in out:
            t = out[flip].clone()
            t.view(torch.uint8).view(-1)[0] ^= 1
            out[flip] = t
        for k in self.knobs.get("lacks", ()):
            nxt.pop(k, None)
        # its cache rows: the next layer's pools (a wrong binding: this layer's)
        self._write(x, ins, pools, "" if self.knobs.get("wrong_pool") else "next.")
        if self.knobs.get("wrong_pool"):
            assert pools["pool:unified_kv"] is not pools["next.pool:unified_kv"]
        self._race(ins, pools, "next.")
        out.update({"next." + k: v for k, v in nxt.items()})
        return self._kept(handle[1], out)

    def _race(self, ins, pools, at=""):
        """(the "race" knob: a row of the rope pool) Whichever of a step's rows wrote a shared slot last: other
        bytes at each launch of a pre -- another number, or ("race_zero") the other sign of a zero."""
        row = self.knobs.get("race")
        if row is not None:
            self.knobs["raced"] = n = self.knobs.get("raced", 0) + 1
            value = (
                (0.0 if n % 2 else -0.0) if self.knobs.get("race_zero") else float(n)
            )
            pools[at + "pool:unified_kv_rope"][row] = value


def _build(monkeypatch, layers=4, check="first", knobs=None, **kw):
    """T._build with the hosts above and a pool a layer (the stand-in's backend has one
    ring for all); (lm, built, the launches made, the hosts by key, the layers' forwards).
    The ``no_pair`` knob: a template that does not build the cross-layer launch."""
    knobs = knobs if knobs is not None else {}
    made, hosts = [], {}

    def host_build(key):
        if key.next_pre and knobs.get("no_pair"):
            raise NotImplementedError(
                "no post launch with the next layer's pre (a test)"
            )
        h = XHost(
            key,
            made,
            knobs,
            noise=knobs.get("noise", {}).get(key.preset, 0.0)
            if not key.next_pre
            else 0.0,
            fail_prepare=knobs.get("fail_prepare", ()) if key.next_pre else (),
        )
        hosts[key] = h
        return h

    lm, built, _, _ = T._build(
        monkeypatch, layers, check=check, host_build=host_build, **kw
    )
    _pools(lm, layers, knobs)
    batch = sorted(built._switches)[0]
    forwards = {owner.layer_id: v for owner, name, v in built._switches[batch]}
    return lm, built, made, hosts, forwards


def _pools(lm, layers, knobs=None):
    rows = T.ROWS
    z = lambda: {i: torch.zeros(64, T.H, dtype=T.BF16) for i in range(layers)}  # noqa: E731
    kv, rope, ikp, iks = z(), z(), z(), z()
    pool = lm.backend.token_to_kv_pool
    pool.get_unified_kv = lambda i: kv[i]
    pool.get_unified_kv_rope = lambda i: rope[i]
    pool.get_index_k_fp4_payload_buffer = lambda i: ikp[i]
    pool.get_index_k_fp4_scale_buffer = lambda i: iks[i]
    ring = (knobs or {}).get("ring", {4: 16, 128: 256})
    if ring is not None:
        pool.get_ring_size = lambda ratio: ring[ratio]
    assert rows <= 64
    if not (knobs or {}).get("warmup"):
        # A served step's shape. (The stand-in's own plans are all zero -- every row "ends a block" at compressed
        # slot 0, writes state row 0 and index-K slot 0: the shape of a graph capture's warmup step, the "warmup"
        # knob.) Each row has its state row; row 3 ends a block (its own compressed slot, its index-K slot), the
        # other rows share one compressed slot that none writes; "two_writers": row 5 ends one at row 3's slot.
        md = lm.backend.forward_metadata
        two = (knobs or {}).get("two_writers")
        plan_w = torch.zeros(rows, 8, dtype=torch.uint8)
        plan_w.view(torch.int32).reshape(-1, 2)[:, 0] = torch.arange(
            rows, dtype=torch.int32
        )
        plan_w.view(torch.int32).reshape(-1, 2)[:, 1] = torch.arange(
            rows, dtype=torch.int32
        )
        plan_c = torch.full(
            (rows, 16), 255, dtype=torch.uint8
        )  # (seq -1: the entry ends no block)
        plan_c.view(torch.int32).reshape(-1, 4)[0] = torch.tensor(
            [4, 3 | (4 << 16), 0, 0], dtype=torch.int32
        )
        out_loc = torch.full((rows,), SHARED_SLOT, dtype=torch.int64)
        out_loc[3] = BLOCK_SLOT
        k_slot = torch.full((rows,), -1, dtype=torch.int64)
        k_slot[3] = 3
        if two:
            plan_c.view(torch.int32).reshape(-1, 4)[1] = torch.tensor(
                [8, 5 | (4 << 16), 0, 0], dtype=torch.int32
            )
            out_loc[5] = BLOCK_SLOT
        for r in (4, 128):
            getattr(md, f"c{r}_compress_metadata").plan_w = plan_w.clone()
            getattr(md, f"c{r}_compress_metadata").plan_c = plan_c.clone()
            setattr(md.core_attn_metadata.unified, f"c{r}_out_loc", out_loc.clone())
        md.fp4_k_write_metadata.slots = k_slot
    return kv


def _ref(layers=4, prep=None):
    """SGLang's own forward of the step (the stand-in model, nothing switched), on pools
    of a served step's shape."""
    lm = T.LM(layers)
    _pools(lm, layers)
    if prep is not None:
        prep(lm)
    return lm.forward(*T._inputs(), T._fb())


def _capturing(monkeypatch, on=True):
    state = {"on": on}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["on"])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    return state


def _launches(made):
    return sorted(made)


def _rows_left_out(ins, pools, ratio, rows) -> int:
    """The cache rows ``layer_launch.pool_rows`` leaves out: those two or more of the
    step's rows write (``pool_row_index``)."""
    return sum(
        int(more.numel())
        for _, _, more in ll.pool_row_index(ins, pools, ratio, rows).values()
    )


def _warnings(caplog):
    """The span glue's own warnings."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and r.name == ll.__name__
    ]


SERVED = [
    (0, "post+nextPre"),
    (0, "pre"),
    (1, "post+nextPre"),
    (2, "post+nextPre"),
    (3, "post"),
]
V1 = sorted((i, p) for i in range(4) for p in ("pre", "post"))  # the plain launches


# ---------------------------------------------------------------------------------
# the keys and the plain launches
# ---------------------------------------------------------------------------------
def test_a_pairs_key_is_a_post_key_with_the_next_layers_ratio():
    key = ll.SpanKey(batch=1, preset="post", ratio=4)
    assert (key.next_pre, key.next_ratio) == (False, 0) and key.span == (60, 109)
    pair = ll.SpanKey(batch=1, preset="post", ratio=4, next_pre=True, next_ratio=128)
    assert pair != key and pair.span == key.span and pair.rows == 7
    assert ll.SpanKey(batch=1, preset="pre", ratio=128).span == (10, 39)


def test_without_the_pairs_the_layers_make_their_plain_launches(
    world, monkeypatch, caplog
):  # noqa: F811
    want = _ref()
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts, fw = _build(monkeypatch, knobs={"no_pair": True})
        T._same(T._step(lm, built), want)
    assert not [k for k in hosts if k.next_pre] and all(
        f.pair is None for f in fw.values()
    )
    assert sorted((k.preset, k.ratio, k.hash_route, k.first) for k in hosts) == sorted(
        [("pre", 4, True, True), ("pre", 128, True, False), ("pre", 4, False, False), ("pre", 128, False, False),
         ("post", 4, True, False), ("post", 128, True, False), ("post", 4, False, False), ("post", 128, False, False)]
    )  # fmt: skip
    assert (
        "verify steps of 1 x 7 rows: pre and post launches in layers 0-3 (4 of 4), the "
        "post launch with the next layer's pre in layers none (0); check: first"
        in caplog.text
    )
    assert (
        "the first eager step of 1 x 7 rows made span launches post 4 of 4, pre 4 of 4"
        in caplog.text
    )
    assert "nextPre" not in caplog.text and "next-pre" not in caplog.text
    stats = built._stats[1]
    assert (
        stats.launches == {"pre": 4, "post": 4}
        and not stats.unpaired
        and not stats.paired
    )
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == V1


# ---------------------------------------------------------------------------------
# served
# ---------------------------------------------------------------------------------
def test_next_pre_runs_the_layers_as_their_own_forwards_do(world, monkeypatch, caplog):  # noqa: F811
    want = _ref()
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    # the plain keys, then one post launch a (ratio, hash, next ratio) of the pairs
    pair = [k for k in hosts if k.next_pre]
    assert list(hosts)[-len(pair) :] == pair
    assert sorted(
        (k.preset, k.ratio, k.hash_route, k.next_ratio, k.first) for k in pair
    ) == [
        ("post", 4, False, 128, False),
        ("post", 4, True, 128, False),
        ("post", 128, True, 4, False),
    ]
    assert len(hosts) == 8 + 3 and all(h.compiled == 1 for h in hosts.values())
    assert [i for i, f in fw.items() if f.pair is not None] == [0, 1, 2]
    assert all(fw[i].pair.next is fw[i + 1] for i in range(3))
    assert (
        "verify steps of 1 x 7 rows: pre and post launches in layers 0-3 (4 of 4), the "
        "post launch with the next layer's pre in layers 0-2 (3); check: first"
        in caplog.text
    )
    assert not _warnings(caplog)
    for _ in range(3):
        made.clear()
        T._same(T._step(lm, built), want)
        # one pre launch (layer 0's); every other layer runs on what it was handed
        assert _launches(made) == SERVED
        log = lm.log
        assert "front" not in log and "boundary_a" not in log and "ffn" not in log
        assert "compress" not in log and "idx.compress" not in log
        assert log.count("sparse_attention") == 4 and log.count("idx.weights") == 0
    stats = built._stats[1]
    assert stats.launches == {"pre": 3, "post": 12, "nextPre": 9}
    assert not stats.declined and not stats.unpaired
    # nothing is left of the step: handed, armed or switched
    assert not built._stats[1].agreed
    step = fw[0].step
    assert not step.next_pre and not step.cleanups
    for layer in lm.model.layers:
        assert "forward" not in vars(layer) and "_forward_prepare" not in vars(
            layer.self_attn
        )
        assert "hc_post" not in vars(layer)
    assert "forward" not in vars(lm.backend)


def test_the_handed_pre_is_the_launchs_and_taken_by_identity(world, monkeypatch):  # noqa: F811
    """What a post launch hands on: the 4-tuple it returns and the next layer's pre outputs
    (the launch's "next." outputs); the next layer takes them where its inputs are those
    very tensors."""
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    seen = {}
    run = ll.LayerForward._run

    def spy(self, *args, **kw):
        seen[self.layer_id] = dict(self.step.next_pre)
        return run(self, *args, **kw)

    monkeypatch.setattr(ll.LayerForward, "_run", spy)
    outs = T._step(lm, built)
    assert seen[0] == {} and all(list(seen[i]) == [i] for i in (1, 2, 3))
    for i in (1, 2, 3):
        tup, pre = seen[i][i]
        assert all(a is b for a, b in zip(tup, outs[i - 1]))  # layer i - 1's own return
        want = {"A.residual", "A.x", "A.post", "A.comb", "q_out", "q_rope"}
        if lm.model.layers[i].self_attn.compress_ratio == 4:
            want |= {"idx.q_fp4", "idx.q_scale", "idx.weights", "q_lora_norm"}
        assert set(pre) == want


def test_dsparks_capture_between_the_layers_runs_sglangs_hc_post(world, monkeypatch):  # noqa: F811
    """The model's loop reads a captured layer's tuple (``layer.hc_post``) between two
    layers: the hand-off is by the tuple's tensors, which the read leaves; the launch's
    own hc_post of the layer (the next boundary A's residual) is not put in its place
    (the plain pre + post does not either)."""
    import test_deepseek_v4_layer_launch_dspark_capture as capture

    monkeypatch.setattr(T.LM, "forward", capture._forward_with_capture)
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    T._same(T._step(lm, built), want)
    assert _launches(made) == SERVED
    assert lm.log.count("hc_post") == 3  # the two captured layers, the model's tail


# ---------------------------------------------------------------------------------
# the first-step check
# ---------------------------------------------------------------------------------
def test_the_first_step_check_holds_the_pair_bit_for_bit(world, monkeypatch, caplog):  # noqa: F811
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch)
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)  # the first eager step: every layer checked
    stats = built._stats[1]
    assert stats.agreed == {0: True, 1: True, 2: True, 3: True}
    assert stats.paired == {0: True, 1: True, 2: True}
    assert all(fw[i].pair_verdict is True for i in range(3)) and fw[3].pair is None
    # a checked layer: its pre, the post with the next layer's pre, then the two launches
    # that stands in for; the reference's tuple goes on, so the next layer runs its own pre
    assert _launches(made) == sorted(
        [(i, "pre") for i in range(4)] + [(i + 1, "pre") for i in range(3)]
        + [(i, "post+nextPre") for i in range(3)] + [(i, "post") for i in range(4)]
    )  # fmt: skip
    text = caplog.text
    assert text.count("first-step check agrees on every rank") == 4
    for i, held in (
        # (the step's plans name 7 ring rows and a block's compressed row in each unified pool, 7 state rows a
        # state pool, and at a CSA layer an index-K page; the launch writes the ring rows and a state row)
        (0, f"4 + 6 tensors, 23 cache rows of which the launch changed 8, 0 {LEFT})"),
        (1, f"4 + 10 tensors, 32 cache rows of which the launch changed 8, 0 {LEFT})"),
        (2, f"4 + 6 tensors, 23 cache rows of which the launch changed 8, 0 {LEFT})"),
    ):
        assert (
            f"layer {i}, 1 x 7 rows: next-pre check: the post launch with layer {i + 1}'s pre is "
            f"the plain post and that layer's pre launch bit for bit on every rank ({held}"
        ) in text
    assert "DIFFERS" not in text and "DISAGREES" not in text
    assert "made span launches nextPre 3 of 3, post 7 of 4, pre 7 of 1" in text
    assert not _warnings(caplog)
    # the pair's family was checked with the layer's (a collective a paired layer)
    assert [h.verified for k, h in hosts.items() if k.next_pre] == [1, 1, 1]
    assert not fw[0].step.next_pre
    made.clear()
    T._same(T._step(lm, built), want)  # served
    assert _launches(made) == SERVED and not stats.unpaired


def test_a_captured_step_reports_the_pairs(world, monkeypatch, caplog):  # noqa: F811
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch)
    T._step(lm, built)
    T._step(lm, built)
    _capturing(monkeypatch)
    made.clear()
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert _launches(made) == SERVED
    line = "the first captured in a graph step of 1 x 7 rows made span launches nextPre 3 of 3, post 4 of 4, pre 1 of 1"
    assert line in caplog.text and caplog.text.rstrip().endswith("pre 1 of 1")
    assert not _warnings(caplog)


@pytest.mark.parametrize("flip", ["q_out", "A.x", "idx.q_fp4", "A.comb"])
def test_a_pair_whose_pre_differs_by_a_bit_is_off_and_the_layer_keeps_pre_post(
    world,
    monkeypatch,
    caplog,
    flip,  # noqa: F811
):
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"flip": flip})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    stats = built._stats[1]
    off = (
        [1] if flip == "idx.q_fp4" else [0, 1, 2]
    )  # layer 2 is the CSA layer handed a pre
    assert stats.agreed == {
        0: True,
        1: True,
        2: True,
        3: True,
    }  # the layers: the plain launches
    assert stats.paired == {i: i not in off for i in range(3)}
    assert (
        f"next-pre check DIFFERS: the post launch with layer {off[0] + 1}'s pre"
        in caplog.text
    )
    # loud, and it says where: the pair, the output, how many bytes, the first of them
    assert f"(this rank: next.{flip}: 1 of " in caplog.text
    assert "bytes differ, the first at byte 0 (row 0, byte 0 of its " in caplog.text
    assert "); the layer makes the plain post launch" in caplog.text
    assert "keeps SGLang's own forward" not in caplog.text
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == sorted(
        [(i, "pre") for i in range(4) if i == 0 or i - 1 in off]
        + [(i, "post") for i in range(4) if i in off or i == 3]
        + [(i, "post+nextPre") for i in range(3) if i not in off]
    )
    assert stats.unpaired == {"the pair's check differed": len(off)}
    # a captured step of a tree whose pairs are off says so: a warning, with the reason
    _capturing(monkeypatch)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    (rec,) = [r for r in caplog.records if "made span launches" in r.getMessage()]
    assert rec.levelno == logging.WARNING
    assert (
        f"nextPre {3 - len(off)} of 3, post 4 of 4, pre {1 + len(off)} of 1"
        in rec.getMessage()
    )
    assert (
        "; post launches without the next layer's pre: {\"the pair's check differed\": "
        in rec.getMessage()
    )


def test_a_pair_whose_post_differs_by_a_bit_is_off(world, monkeypatch, caplog):  # noqa: F811
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"flip": "B.residual"})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    stats = built._stats[1]
    # one bit of the residual is far inside the check's bounds against the layer's forward:
    # it is the bit-for-bit comparison with the plain post that sees it
    assert stats.agreed == {0: True, 1: True, 2: True, 3: True}
    assert stats.paired == {0: False, 1: False, 2: False}
    assert "(this rank: B.residual: 1 of " in caplog.text


def test_a_pair_that_writes_another_layers_rows_is_off(world, monkeypatch, caplog):  # noqa: F811
    """The pre's outputs are right and its cache rows are in the wrong pool: the rows the
    next layer's own pre then writes were not there after the launch."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"wrong_pool": True})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    stats = built._stats[1]
    assert stats.agreed == {0: True, 1: True, 2: True, 3: True}
    assert stats.paired == {0: False, 1: False, 2: False}
    assert "(this rank: the next layer's rows of pool:unified_kv: " in caplog.text
    assert "the next layer's rows of pool:attn_state: " in caplog.text
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == V1


def test_a_pair_launch_that_fails_or_lacks_an_output_is_the_pairs_alone(
    world, monkeypatch, caplog
):  # noqa: F811
    want = _ref()
    for knobs, said in (
        (
            {"fail_pair": True},
            "the launch failed: RuntimeError: a pair launch that fails",
        ),
        (
            {"lacks": ("q_rope",)},
            "the launch failed: KeyError: \"the post launch with the next layer's pre gave no next.q_rope",
        ),
    ):
        caplog.clear()
        lm, built, made, hosts, fw = _build(monkeypatch, knobs=knobs)
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
        stats = built._stats[1]
        assert stats.agreed == {0: True, 1: True, 2: True, 3: True}, knobs
        assert stats.paired == {0: False, 1: False, 2: False}
        assert (
            said in caplog.text
            and "the layer makes the plain post launch" in caplog.text
        )
        made.clear()
        T._same(T._step(lm, built), want)
        assert _launches(made) == V1


def test_a_pairs_family_whose_check_fails_is_the_pairs_alone(
    world, monkeypatch, caplog
):  # noqa: F811
    want = _ref()
    knobs = {"pair_verify": "launch epochs differ between the ranks"}
    lm, built, made, hosts, fw = _build(monkeypatch, knobs=knobs)
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    stats = built._stats[1]
    assert stats.agreed == {0: True, 1: True, 2: True, 3: True}
    assert stats.paired == {0: False, 1: False, 2: False}
    assert (
        "(this rank: launch epochs differ between the ranks); the layer makes the plain post launch"
        in caplog.text
    )
    # a family that is off (span_host's BAD: every rank alike) pairs no layer from then on
    knobs = {"pair_off": "launch epochs differ between the ranks"}
    lm, built, made, hosts, fw = _build(monkeypatch, check="off", knobs=knobs)
    T._same(T._step(lm, built), want)
    assert _launches(made) == V1
    # ... and keeps every layer on its form: the layers' own families are not off
    assert not built._stats[1].declined
    assert built._stats[1].unpaired == {
        "the family of the post launch with the next layer's pre is off": 3
    }


def test_a_layer_that_disagrees_keeps_sglangs_forward_and_its_pair_goes_with_it(
    world, monkeypatch, caplog
):  # noqa: F811
    """A layer's verdict is its plain launches' against the layer's forward. A post launch that
    is off (plain and paired alike here) leaves the layers on SGLang's own forward, and no
    pair is launched."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"noise": {"post": 0.5}})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    stats = built._stats[1]
    assert stats.agreed == {0: False, 1: False, 2: False, 3: False}
    assert all(f.pair_verdict is False for f in fw.values() if f.pair is not None)
    assert caplog.text.count("first-step check DISAGREES") == 4
    made.clear()
    T._same(T._step(lm, built), want)
    assert not made and stats.declined == {"the first-step check disagreed": 4}


def test_the_ranks_agree_on_the_pair(world, monkeypatch, caplog):  # noqa: F811
    """Another rank's check differs, or another rank did not run the launch: off here too."""
    want = _ref()
    real = ll._agree_each
    for other, said in (
        ([True, True, False, False], "(this rank: bit for bit; another rank differs)"),
        (
            [True, False, False, False],
            "(this rank: the ranks differ on whether the launch ran: this rank ran it)",
        ),
    ):
        monkeypatch.setattr(ll, "_agree_each", real)
        caplog.clear()
        lm, built, made, hosts, fw = _build(monkeypatch)
        # (after the build, whose own collectives pass flags too) the pair's four flags
        monkeypatch.setattr(
            ll, "_agree_each",
            lambda flags, group, other=other: [a and b for a, b in zip(flags, other)] if len(flags) == 4 else real(flags, group),
        )  # fmt: skip
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
        assert built._stats[1].paired == {0: False, 1: False, 2: False}
        assert said in caplog.text
        made.clear()
        T._same(T._step(lm, built), want)
        assert _launches(made) == V1
    monkeypatch.setattr(ll, "_agree_each", real)


def test_check_every_holds_every_step_and_hands_nothing(world, monkeypatch, caplog):  # noqa: F811
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, check="every")
    for _ in range(3):
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
    stats = built._stats[1]
    assert stats.checks == {(i, True): 3 for i in range(4)}
    assert stats.pair_checks == {(i, True): 3 for i in range(3)}
    assert caplog.text.count("bit for bit on every rank") == 9
    assert (
        sorted(made).count((1, "post+nextPre")) == 3
        and sorted(made).count((1, "pre")) == 6
    )
    # a pair that differs: logged and counted at every step, never switched off
    caplog.clear()
    lm, built, made, hosts, fw = _build(
        monkeypatch, check="every", knobs={"flip": "q_rope"}
    )
    for _ in range(3):
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
    stats = built._stats[1]
    assert stats.pair_checks == {(i, False): 3 for i in range(3)}
    assert stats.checks == {(i, True): 3 for i in range(4)}
    assert caplog.text.count("next-pre check DIFFERS") == 9
    assert (
        caplog.text.count("every-call check: logged only") == 9
        and "makes the plain post launch" not in caplog.text
    )
    assert all(fw[i].pair_verdict is True for i in range(3)) and not stats.unpaired
    assert sorted(made).count((0, "post+nextPre")) == 3


def test_check_every_says_nothing_of_a_pair_no_rank_ran(world, monkeypatch, caplog):  # noqa: F811
    """A post launch that no rank ran with the next layer's pre -- that layer does not
    take the step, for a reason every rank shares -- is no pair that was checked: it is
    not counted among the pairs' checks and no next-pre line is written of it (the
    serving test takes those lines for a fallback); the post launch that ran without
    the next layer's pre says so, as on a server."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, check="every")
    lm.model.layers[2].self_attn._q_lora_quant_e8m0 = lambda with_indexer: True
    for _ in range(2):
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
    stats = built._stats[1]
    why = "the q LoRA quant is e8m0"
    assert stats.declined == {why: 2} and stats.unpaired == {
        f"the next layer: {why}": 2
    }
    # layer 0's pair is checked at both steps; layer 1's was run by no rank; layer 2
    # runs its own forward and is in no pair
    assert stats.pair_checks == {(0, True): 2}
    assert stats.checks == {(0, True): 2, (1, True): 2, (3, True): 2}
    lines = [
        r.getMessage() for r in caplog.records if "next-pre check" in r.getMessage()
    ]
    assert len(lines) == 2 and all(" layer 0, " in line for line in lines)
    assert all("bit for bit on every rank" in line for line in lines)
    assert fw[1].pair_verdict is True  # (the every-call check leaves a pair on)
    assert sorted(made).count((1, "post")) == 2 and (1, "post+nextPre") not in made


def test_check_every_does_not_check_inside_a_capture(world, monkeypatch):  # noqa: F811
    lm, built, made, hosts, fw = _build(monkeypatch, check="every")
    T._step(lm, built)
    _capturing(monkeypatch)

    def no_check(self, *a, **k):
        raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(ll.LayerForward, "_checked", no_check)
    monkeypatch.setattr(ll.LayerForward, "_pair_checked", no_check)
    made.clear()
    T._step(lm, built)
    assert _launches(made) == SERVED


# ---------------------------------------------------------------------------------
# what a pair does not take: decided before the launch
# ---------------------------------------------------------------------------------
def test_a_pair_that_is_not_built_leaves_the_plain_launches(world, monkeypatch, caplog):  # noqa: F811
    want = _ref()
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts, fw = _build(monkeypatch, knobs={"no_pair": True})
        T._same(T._step(lm, built), want)
    assert all(f.pair is None for f in fw.values()) and len(hosts) == 8
    assert (
        "post launches without the next layer's pre: layers 0-2 at 1 x 7 rows (no post launch with the next "
        "layer's pre (a test))"
    ) in caplog.text
    assert "SGLang's own forward" not in caplog.text
    assert "pre and post launches in layers 0-3 (4 of 4)" in caplog.text
    assert "made span launches post 4 of 4, pre 4 of 4" in caplog.text
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == V1
    # a pair whose prepare fails on a layer: that pair alone
    caplog.clear()
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts, fw = _build(
            monkeypatch, check="off", knobs={"fail_prepare": (1,)}
        )
        T._same(T._step(lm, built), want)
    assert [i for i, f in fw.items() if f.pair is not None] == [0, 2]
    assert (
        "post launches without the next layer's pre: layers 1 at 1 x 7 rows (the prepare failed: ValueError"
        in caplog.text
    )
    assert _launches(made) == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post"),
        (2, "post+nextPre"),
        (2, "pre"),
        (3, "post"),
    ]


def test_a_layer_on_sglangs_forward_is_in_no_pair(world, monkeypatch, caplog):  # noqa: F811
    """Layer 2's own launches are not all built: it keeps SGLang's forward, layer 1 has nothing
    to hand a pre to, and layer 2 has no pair with layer 3."""
    want = _ref()
    made, hosts = [], {}

    def host_build(key):
        if (
            key.preset == "pre"
            and key.ratio == 4
            and not key.hash_route
            and not key.next_pre
        ):
            raise NotImplementedError("pre not built")
        hosts[key] = XHost(key, made, {})
        return hosts[key]

    with caplog.at_level(logging.INFO):
        lm, built, _, _ = T._build(monkeypatch, check="off", host_build=host_build)
    _pools(lm, 4)
    fw = {o.layer_id: v for o, n, v in built._switches[1]}
    assert sorted(fw) == [0, 1, 3] and [
        i for i, f in fw.items() if f.pair is not None
    ] == [0]
    assert (
        "layers on SGLang's own forward: layer 2 at 1 x 7 rows (pre: pre not built)"
        in caplog.text
    )
    assert (
        "pre and post launches in layers 0-1,3 (3 of 4), the post launch with the next "
        "layer's pre in layers 0 (1)" in caplog.text
    )
    assert "post launches without the next layer's pre" not in caplog.text
    T._same(T._step(lm, built), want)
    assert _launches(made) == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post"),
        (3, "post"),
        (3, "pre"),
    ]


def test_the_host_module_says_whether_it_builds_pairs(monkeypatch):
    mod = types.ModuleType("xh_fake_span_host")
    mod.build = lambda key: ("host", key)
    monkeypatch.setitem(sys.modules, "xh_fake_span_host", mod)
    monkeypatch.setattr(ll, "HOST_MODULE", "xh_fake_span_host")
    plain = ll.SpanKey(batch=1, preset="post", ratio=4)
    pair = ll.SpanKey(batch=1, preset="post", ratio=4, next_pre=True, next_ratio=128)
    assert ll.host_build(plain) == ("host", plain)
    with pytest.raises(
        NotImplementedError, match="no post launch with the next layer's pre"
    ):
        ll.host_build(pair)
    mod.NEXT_PRE = True
    assert ll.host_build(pair) == ("host", pair)


def _served(monkeypatch, prep=None, knobs=None, loop=None):
    """A served step (no check) of the form on 4 layers after ``prep(lm, forwards)``:
    (the step equals the reference's, the launches, the stats)."""
    if loop is not None:
        monkeypatch.setattr(T.LM, "forward", loop)
    want = _ref(prep=(lambda lm: prep(lm, None)) if prep else None)
    lm, built, made, hosts, fw = _build(monkeypatch, check="off", knobs=knobs)
    if prep:
        prep(lm, fw)
    T._same(T._step(lm, built), want)
    return _launches(made), built._stats[1], lm


def test_the_next_layers_verdict_is_asked_before_the_launch(world, monkeypatch):  # noqa: F811
    def prep(lm, fw):
        if fw:
            fw[2].verdict = False  # layer 2's first-step check disagreed

    made, stats, lm = _served(monkeypatch, prep)
    # layer 1 launches the plain post; layer 2 its own forward; layer 3 its own pre
    assert made == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post"),
        (3, "post"),
        (3, "pre"),
    ]
    assert stats.unpaired == {"the next layer's first-step check disagreed": 1}
    assert stats.declined == {"the first-step check disagreed": 1}


def test_a_capture_pairs_only_what_has_its_verdicts(world, monkeypatch):  # noqa: F811
    want = _ref()
    # the first call of the batch is a capture: no verdict, the layers' own forwards
    lm, built, made, hosts, fw = _build(monkeypatch)
    state = _capturing(monkeypatch)
    T._same(T._step(lm, built), want)
    assert not made
    assert built._stats[1].declined == {"no first-step verdict yet (a capture)": 4}
    # checked eagerly, then a capture in which layer 2 has no verdict: layer 1's post is the
    # plain one (the graph holds the plain launches there), layer 2 its own forward
    state["on"] = False
    T._same(T._step(lm, built), want)
    fw[2].verdict = None
    state["on"] = True
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post"),
        (3, "post"),
        (3, "pre"),
    ]
    assert built._stats[1].unpaired == {
        "the next layer has no first-step verdict yet (a capture)": 1
    }
    # ... and a pair without its own verdict is not launched in a capture either
    fw[2].verdict = True
    fw[0].pair_verdict = None
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == [
        (0, "post"),
        (0, "pre"),
        (1, "post+nextPre"),
        (1, "pre"),
        (2, "post+nextPre"),
        (3, "post"),
    ]
    assert built._stats[1].unpaired["no verdict of the pair yet (a capture)"] == 1


def _unread_pairs(caplog) -> list:
    """The (level, layer, the next layer) of each line a rank logs where it could not
    read whether its post launch runs the next layer's pre."""
    out = []
    for r in caplog.records:
        said = r.getMessage()
        if "this rank could not read whether its post launch runs" in said:
            layer = int(said.split(": layer ")[1].split(",")[0])
            nxt = int(said.split("post launch runs layer ")[1].split("'s pre")[0])
            out.append((r.levelname, layer, nxt))
    return out


def test_the_next_layers_own_conditions_are_asked_before_the_launch(
    world,  # noqa: F811
    monkeypatch,
    caplog,
):
    def e8m0(lm, fw):
        lm.model.layers[2].self_attn._q_lora_quant_e8m0 = lambda with_indexer: True

    with caplog.at_level(logging.INFO):
        made, stats, lm = _served(monkeypatch, e8m0)
    # a reason every rank shares: counted, and no rank says it could not read
    assert not [r for r in caplog.records if "could not read" in r.getMessage()]
    assert made == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post"),
        (3, "post"),
        (3, "pre"),
    ]
    assert stats.unpaired == {"the next layer: the q LoRA quant is e8m0": 1}
    assert stats.declined == {"the q LoRA quant is e8m0": 1}


def test_the_next_layers_step_inputs_are_asked_before_the_launch(
    world,  # noqa: F811
    monkeypatch,
    caplog,
):
    def no_plan(lm, fw):
        lm.backend.forward_metadata.c128_compress_metadata = None

    with caplog.at_level(logging.INFO):
        made, stats, lm = _served(monkeypatch, no_plan)
    assert not [r for r in caplog.records if "could not read" in r.getMessage()]
    # the HCA layers 1 and 3 have no plan: the CSA layers 0 and 2 launch pre + plain post
    assert made == [(0, "post"), (0, "pre"), (2, "post"), (2, "pre")]
    why = "no compress plan of the step's rows (ratio 128)"
    assert stats.unpaired == {f"the next layer: {why}": 2} and stats.declined == {
        why: 2
    }
    # each said at the rank's first one: the post launch that ran without the next
    # layer's pre, and the call that layer's launches did not take
    assert [
        r.getMessage()
        for r in caplog.records
        if "said at this rank's first such" in r.getMessage()
    ] == [
        "monokernel deepseek_v4_hip: layer 0, 1 x 7 rows: a post launch ran without "
        f"the next layer's pre (the next layer: {why}); said at this rank's first such "
        "launch, each one is counted",
        "monokernel deepseek_v4_hip: layer 1, 1 x 7 rows: the launches did not take a "
        f"call, and the layer's own forward ran for it ({why}); said at this rank's "
        "first such call, each one is counted",
    ]


@pytest.mark.parametrize("what", ["the next layer's conditions", "the KV pool"])
def test_a_pairs_question_that_cannot_be_read_costs_the_pair_not_the_layer(
    world,  # noqa: F811
    monkeypatch,
    caplog,
    what,
):
    """Inside the first-step check, the question whether a layer's post launch runs
    the next layer's pre cannot be read -- that layer's own conditions raise, or the
    pool's ring cannot be asked: no pair at that launch, as where the next layer's
    inputs cannot be read, and the layer keeps its own launches."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch)
    if what == "the KV pool":

        def ring(ratio):
            raise RuntimeError("the pool does not answer")

        lm.backend.token_to_kv_pool.get_ring_size = ring
        said, off = "the KV pool: RuntimeError: the pool does not answer", [0, 1, 2]
    else:
        asked = []

        def e8m0(with_indexer):  # layer 2's: first read in layer 1's question
            asked.append(with_indexer)
            if len(asked) == 1:
                raise AttributeError("no quant of the q LoRA")
            return False

        lm.model.layers[2].self_attn._q_lora_quant_e8m0 = e8m0
        said = (
            "the next layer: the call's conditions: AttributeError: no quant of the "
            "q LoRA"
        )
        off = [1]
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    # (inside the check the ranks agree on the question: no rank is alone in it)
    assert _unread_pairs(caplog) == []
    # every layer keeps its own launches; a pair that could not be asked is off
    assert {i: f.verdict for i, f in fw.items()} == {i: True for i in range(4)}
    pairs = {i: (i not in off if i < 3 else None) for i in range(4)}
    assert {i: f.pair_verdict for i, f in fw.items()} == pairs
    assert built._stats[1].unpaired == {said: len(off)}
    assert not built._stats[1].declined


@pytest.mark.parametrize(
    "what", ["the next layer's conditions", "the KV pool", "the next layer's inputs"]
)
def test_a_served_pairs_question_that_cannot_be_read_is_said_once_a_layer(
    world,  # noqa: F811
    monkeypatch,
    caplog,
    what,
):
    """On a served eager step no vote is made on whether a post launch runs the next
    layer's pre. A rank that could not read the question -- that layer's conditions,
    the pool's ring or that layer's step inputs raised -- makes the plain post launch
    and says so: one WARNING a layer, with the reason; the same step again is
    counted alone."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    real = ll.step_inputs
    if what == "the KV pool":

        def ring(ratio):
            raise RuntimeError("the pool does not answer")

        lm.backend.token_to_kv_pool.get_ring_size = ring
        said, layers = "the KV pool: RuntimeError: the pool does not answer", [0, 1, 2]
    elif what == "the next layer's inputs":
        reads = []

        # layer 2's inputs: read in layer 1's question, then in layer 2's own call
        def step_inputs(attn, backend, forward_batch, rows):
            if attn.layer_id == 2:
                reads.append(rows)
                if len(reads) % 2:
                    raise AttributeError("no state pool")
            return real(attn, backend, forward_batch, rows)

        monkeypatch.setattr(ll, "step_inputs", step_inputs)
        said = "the next layer: its step inputs: AttributeError: no state pool"
        layers = [1]
    else:
        asked = []

        def e8m0(with_indexer):  # layer 2's: read in layer 1's question, then its own
            asked.append(with_indexer)
            if len(asked) % 2:
                raise AttributeError("no quant of the q LoRA")
            return False

        lm.model.layers[2].self_attn._q_lora_quant_e8m0 = e8m0
        said = (
            "the next layer: the call's conditions: AttributeError: no quant of the "
            "q LoRA"
        )
        layers = [1]
    assert said.startswith(ll.PAIR_UNREAD)
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
        assert _unread_pairs(caplog) == [("WARNING", i, i + 1) for i in layers]
        lines = [
            r.getMessage() for r in caplog.records if "could not read" in r.message
        ]
        assert all(
            f"({said}) and makes the plain post launch, without a vote" in line
            for line in lines
        ) and len(lines) == len(layers)
        assert built._stats[1].unpaired == {said: len(layers)}
        # the same step again: counted, and nothing more is logged
        T._same(T._step(lm, built), want)
        assert built._stats[1].unpaired == {said: 2 * len(layers)}
        assert len(_unread_pairs(caplog)) == len(layers)
    # the layers themselves are served: no rank says it declined a call
    assert not built._stats[1].declined
    assert not [r for r in caplog.records if "could not read a call" in r.getMessage()]


def test_a_step_no_layer_takes_pairs_nothing(world, monkeypatch):  # noqa: F811
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    T._same(T._step(lm, built, fb=T._fb(padded=True)), want)
    T._same(T._step(lm, built, fb=T._fb(verify=False)), want)
    assert not made and not built._stats[1].unpaired
    assert built._stats[1].declined == {
        "padded rows": 4,
        "not a target verify step": 4,
    }


@pytest.mark.parametrize("ring", [{4: 8, 128: 256}, {4: 16, 128: 128}, None])
def test_a_ring_that_a_step_can_wrap_pairs_nothing(world, monkeypatch, ring):  # noqa: F811
    """The state rows a step's block end reads are not rows the step writes only on a ring
    wider than the window by the step's other rows (SGLang's speculative rings: 16, 256);
    on a narrower one -- or a pool that does not say -- a pre is not run twice in a step,
    so its launch is not the previous layer's."""
    made, stats, lm = _served(monkeypatch, knobs={"ring": ring})
    assert not stats.declined  # the layers serve pre + post
    narrow = {0: [0, 2], 1: [1], None: [0, 1, 2]}[
        None if ring is None else (0 if ring[128] == 128 else 1)
    ]
    # (the next layer's ratio decides: layers 1, 3 are HCA (128), layer 2 CSA (4))
    assert stats.unpaired == {
        "the compress state ring is not wider than a step's window": len(narrow)
    }
    assert made == sorted(
        [(i, "pre") for i in range(4) if i == 0 or i - 1 in narrow]
        + [(i, "post") for i in range(4) if i in narrow or i == 3]
        + [(i, "post+nextPre") for i in range(3) if i not in narrow]
    )


def test_a_layer_whose_attention_gives_no_fused_output_hands_nothing(
    world, monkeypatch
):  # noqa: F811
    """Layer 1's attention does not hand wo_a the decode's output: the layer was handed its
    pre (and ran on it), makes no post launch, so layer 2 is handed nothing."""

    def forward(
        self, x, positions, forward_batch, x_quant=None, defer_all_reduce=False
    ):
        be = self.world.backend
        q_out = torch.zeros(x.shape[0], T.HEADS, T.D, dtype=T.BF16)
        q_rope = torch.zeros(x.shape[0], T.HEADS, 2, dtype=T.BF16)
        q, kv = self._forward_prepare(x, positions, forward_batch, be, q_out, x_quant=x_quant, q_rope_out=q_rope,
                                      k_nope_out=None, k_rope_out=None)  # fmt: skip
        o = be.forward(q=q_out, k=q, v=q, layer=None, forward_batch=forward_batch, compress_ratio=self.compress_ratio,
                       attn_sink=None, save_kv_cache=kv is not None, q_rope=q_rope)  # fmt: skip
        o = self._project_wo_a(
            o,
            positions=positions,
            forward_batch=forward_batch,
            inv_rope=None,
            wo_a_quant_freqs=None,
        )
        return self._project_wo_b(o, defer_all_reduce)

    def prep(lm, fw):
        attn = lm.model.layers[1].self_attn
        attn.forward = types.MethodType(forward, attn)

    made, stats, lm = _served(monkeypatch, prep)
    assert made == [
        (0, "post+nextPre"),
        (0, "pre"),
        (2, "post+nextPre"),
        (2, "pre"),
        (3, "post"),
    ]
    assert stats.declined == {"post: no fused decode output": 1} and not stats.unpaired


def _loop(change):
    """The model's loop with ``change(i, h, res, post, comb)`` between the layers."""

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        torch.manual_seed(0)
        h = torch.randn(T.ROWS, T.HC, T.H).to(T.BF16)
        res = post = comb = None
        outs = []
        for i, layer in enumerate(self.model.layers):
            h, res, post, comb = layer(positions=positions, hidden_states=h, input_ids=input_ids,
                                       forward_batch=forward_batch, input_ids_global=input_ids,
                                       prev_residual=res, prev_post=post, prev_comb=comb)  # fmt: skip
            outs.append((h, res, post, comb))
            h, res, post, comb = change(i, h, res, post, comb)
        m, last = self.model, self.model.layers[-1]
        stream = last.hc_post(h, res, post, comb)
        x = m.norm(m.hc_head(stream, m.hc_head_fn, m.hc_head_scale, m.hc_head_base))
        outs.append((stream.flatten(1), x))
        return outs

    return forward


def test_a_layer_handed_a_pre_of_other_tensors_runs_its_own(world, monkeypatch):  # noqa: F811
    """Not foreseen before the launch: the tensors layer 2 is called with are not the ones
    layer 1's launch returned (a copy here). Layer 2 runs its own pre -- the same rows
    again, the same values -- and the step is the reference's; counted."""
    copy = _loop(
        lambda i, h, res, post, comb: (
            (h.clone(), res, post, comb) if i == 1 else (h, res, post, comb)
        )
    )
    made, stats, lm = _served(monkeypatch, loop=copy)
    assert made == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post+nextPre"),
        (2, "post+nextPre"),
        (2, "pre"),
        (3, "post"),
    ]
    assert stats.unpaired == {ll.NOT_TAKEN: 1} and not stats.declined


def test_a_layer_handed_a_pre_that_declines_its_call_runs_its_own_forward(
    world, monkeypatch
):  # noqa: F811
    """Not foreseen either: what layer 2 is called with is not what its launches take (its
    hidden states are not bf16 here). Its own forward runs, the handed pre is dropped."""
    wide = _loop(
        lambda i, h, res, post, comb: (
            (h.float(), res, post, comb) if i == 1 else (h, res, post, comb)
        )
    )
    made, stats, lm = _served(monkeypatch, loop=wide)
    assert made == [
        (0, "post+nextPre"),
        (0, "pre"),
        (1, "post+nextPre"),
        (3, "post"),
        (3, "pre"),
    ]
    assert stats.unpaired == {ll.NOT_TAKEN: 1}
    assert stats.declined == {"hidden states not the step's bf16 rows": 1}


def test_a_step_that_fails_leaves_nothing_handed(world, monkeypatch):  # noqa: F811
    boom = RuntimeError("the model's loop fails after layer 1")

    def fail(i, h, res, post, comb):
        if i == 1:
            raise boom
        return h, res, post, comb

    monkeypatch.setattr(T.LM, "forward", _loop(fail))
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    with pytest.raises(RuntimeError, match="after layer 1"):
        T._step(lm, built)
    assert not fw[0].step.next_pre  # layer 2's hand-off went with the step


# ---------------------------------------------------------------------------------
# the check's tools
# ---------------------------------------------------------------------------------
def test_differs_is_by_bits_whatever_the_dtype():
    a = {
        "x": torch.tensor([1.0, -0.0, float("nan")], dtype=T.BF16),
        "n": torch.arange(4),
    }
    same = {k: v.clone() for k, v in a.items()}
    assert ll.differs(("x", "n"), a, same) == []  # a NaN is its bits; -0.0 is not +0.0
    b = {
        "x": torch.tensor([1.0, 0.0, float("nan")], dtype=T.BF16),
        "n": torch.arange(4),
    }
    assert ll.differs(("x", "n"), a, b) == [
        "x: 1 of 6 bytes differ, the first at byte 3 (row 1, byte 1 of its 2)"
    ]
    two = {"x": torch.zeros(4, 2, 8, dtype=torch.uint8)}
    off = {"x": two["x"].clone()}
    off["x"][2, 1, 5] = 1
    off["x"][3, 0, 0] = 1
    assert ll.differs(("x",), off, two) == [
        "x: 2 of 64 bytes differ, the first at byte 45 (row 2, byte 13 of its 16)"
    ]
    assert ll.differs(("x",), a, {"x": a["x"].float()}) == [
        "x: (3,) torch.bfloat16 against (3,) torch.float32"
    ]
    assert ll.differs(("x", "y"), a, {"x": a["x"]}) == ["y: one side gave none"]


def test_pool_rows_reads_the_rows_a_pre_writes():
    rows = 7
    kv = torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
    rope = kv + 1000
    state = torch.arange(32 * 3, dtype=torch.float32).reshape(
        8, 4, 3
    )  # [pages, ratio, width]
    payload = torch.arange(5 * 8, dtype=torch.float32).reshape(5, 8)
    plan_w = torch.full(
        (rows, 8), 255, dtype=torch.uint8
    )  # all invalid (ragged_id -1, write_loc -1)
    plan_w.view(torch.int32).reshape(-1, 2)[2] = torch.tensor([2, 9], dtype=torch.int32)
    plan_w.view(torch.int32).reshape(-1, 2)[5] = torch.tensor(
        [5, 30], dtype=torch.int32
    )
    out_loc = torch.full(
        (rows,), 0, dtype=torch.int64
    )  # (a row that ends no block: slot 0, which it does not write)
    out_loc[3] = 40
    plan_c = torch.full((rows, 16), 255, dtype=torch.uint8)  # all invalid (seq -1)
    plan_c.view(torch.int32).reshape(-1, 4)[1] = torch.tensor(
        [24, 3 | (4 << 16), 7, 7], dtype=torch.int32
    )  # row 3 ends a block
    ins = {
        "swa_loc": torch.arange(10, 10 + rows, dtype=torch.int32),
        "out_loc.c4": out_loc,
        "plan_c.c4": plan_c,
        "plan_w.c4": plan_w,
        "idx.k_slot": torch.tensor([-1, -1, -1, 130, -1, -1, 1000], dtype=torch.int64),
    }
    pools = {"pool:unified_kv": kv, "pool:unified_kv_rope": rope, "pool:attn_state": state,
             "pool:indexer_state": state + 5, "pool:index_k_payload": payload, "pool:index_k_scale": payload * 2}  # fmt: skip
    got = ll.pool_rows(ins, pools, 4, rows)

    def raw(t):
        return t.contiguous().view(torch.uint8)

    # the rows come as bytes (a row of the pool along dim 0, whatever its dtype)
    assert torch.equal(got["pool:unified_kv"], raw(kv[list(range(10, 17)) + [40]]))
    assert torch.equal(
        got["pool:unified_kv_rope"], raw(rope[list(range(10, 17)) + [40]])
    )
    assert torch.equal(got["pool:attn_state"], raw(state.reshape(-1, 3)[[9, 30]]))
    assert torch.equal(
        got["pool:indexer_state"], raw((state + 5).reshape(-1, 3)[[9, 30]])
    )
    assert torch.equal(
        got["pool:index_k_payload"], raw(payload[[2]])
    )  # slot 130 -> page 2; -1 and past the pool: none
    # the served pools are FP8 / FP4 bytes, dtypes without a gather: read through their bytes
    for name in ("float8_e4m3fn", "float4_e2m1fn_x2"):
        dtype = getattr(torch, name, None)
        if dtype is None:
            continue
        odd = dict(pools)
        codes = torch.arange(5 * 8, dtype=torch.uint8).reshape(5, 8)
        odd["pool:index_k_payload"] = codes.clone().view(dtype)
        odd["pool:unified_kv"] = (
            (torch.arange(64 * 4) % 251).to(torch.uint8).reshape(64, 4).view(dtype)
        )
        got = ll.pool_rows(ins, odd, 4, rows)
        assert torch.equal(got["pool:index_k_payload"], codes[[2]])
        assert got["pool:unified_kv"].dtype == torch.uint8 and got[
            "pool:unified_kv"
        ].shape == (8, 4)
        assert ll.rows_changed(got, got) == (8 + 8 + 2 + 2 + 1 + 1, 0)
    assert (
        _rows_left_out(ins, pools, 4, rows) == 0
    )  # (a served step: every row written is one row's)
    assert not ll.made_up_step(ins, 4, rows)
    # an HCA layer: no indexer pools, its own ratio's plan
    ins128 = {
        "swa_loc": ins["swa_loc"],
        "out_loc.c128": out_loc,
        "plan_c.c128": plan_c,
        "plan_w.c128": plan_w,
    }
    got = ll.pool_rows(
        ins128,
        {
            k: pools[k]
            for k in ("pool:unified_kv", "pool:unified_kv_rope", "pool:attn_state")
        },
        128,
        rows,
    )
    assert sorted(got) == ["pool:attn_state", "pool:unified_kv", "pool:unified_kv_rope"]
    # a copy: a later write does not reach it
    kv[10] = -1
    assert not torch.equal(got["pool:unified_kv"][0], raw(kv[10]))


# ---------------------------------------------------------------------------------
# what the launch is given of the next layer: that layer's own, by identity
# ---------------------------------------------------------------------------------
def test_the_launch_gets_the_next_layers_own_state_step_inputs_and_pools(
    world, monkeypatch
):  # noqa: F811
    """The pre half of the launch must read and write the NEXT layer's weights, plans, slots
    and pools: bound to this layer's, the launch's outputs can still be right while the rows
    land in another layer's cache. Every ``next.`` entry is the object the next layer's own
    ``layer_state`` / ``step_inputs`` gives."""
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    T._step(lm, built)
    pair = {i: f.pair.host for i, f in fw.items() if f.pair is not None}
    assert sorted(pair) == [0, 1, 2]
    for i, host in pair.items():
        nxt = fw[i + 1]
        # prepare: the next layer's whole state, the very tensors its own pre was prepared with
        own = nxt.hosts["pre"].states[i + 1]
        state = host.states[i]
        assert {n for n in state if n.startswith("next.")} == {"next." + n for n in own}
        assert all(state["next." + n] is t for n, t in own.items())
        assert all(state[n] is t for n, t in fw[i].hosts["post"].states[i].items())
        # run: the next layer's step inputs and pools, as its own step_inputs gives them
        (given,) = [(ins, pools) for layer, ins, pools in host.given if layer == i]
        ins, pools = given
        nins, npools, why = ll.step_inputs(nxt.attn, lm.backend, T._fb(), T.ROWS)
        assert why is None
        for k, v in nins.items():
            got = ins["next." + k]
            assert (
                got is v
                or (isinstance(v, torch.Tensor) and torch.equal(got, v))
                or got == v
            ), k
        ratio = nxt.attn.compress_ratio
        md = lm.backend.forward_metadata
        assert (
            ins[f"next.plan_w.c{ratio}"]
            is getattr(md, f"c{ratio}_compress_metadata").plan_w
        )
        assert (
            ins[f"next.plan_c.c{ratio}"]
            is getattr(md, f"c{ratio}_compress_metadata").plan_c
        )
        assert ins["next.positions"] is ins["positions"]
        other = (
            4 if ratio == 128 else 128
        )  # (the two layers' ratios differ: not this layer's plan)
        assert f"next.plan_w.c{other}" not in ins
        assert set(npools) == {
            k[len("next.") :] for k in pools if k.startswith("next.")
        }
        for k, v in npools.items():
            assert pools["next." + k] is v, k
        pool = lm.backend.token_to_kv_pool
        assert pools["next.pool:unified_kv"] is pool.get_unified_kv(i + 1)
        assert pools["next.pool:unified_kv"] is not pool.get_unified_kv(i)
        assert pools["pool:unified_kv"] is pool.get_unified_kv(i)
        assert pools["next.pool:attn_state"] is nxt.attn.compressor.pool
        assert pools["next.pool:attn_state"] is not fw[i].attn.compressor.pool
        if ratio == 4:
            assert pools["next.pool:indexer_state"] is nxt.attn.indexer.compressor.pool
            assert pools[
                "next.pool:index_k_payload"
            ] is pool.get_index_k_fp4_payload_buffer(i + 1)
        # ... and the launch wrote that layer's rows, not this one's
        assert bool(torch.count_nonzero(pool.get_unified_kv(i + 1)[: T.ROWS]))


def test_the_checks_rows_say_when_they_hold_nothing(world, monkeypatch, caplog):  # noqa: F811
    """Where the rows a launch writes are what the pools already had (a graph capture's
    all-zero warmup rows on fresh pools; here: the same step again), their comparison does
    not see a pre bound to another layer's pools. The log says how many rows the launch
    changed, and that the comparison holds nothing where it changed none."""
    want = _ref()

    def lines(caplog, layer=0):
        return [
            r.getMessage()
            for r in caplog.records
            if f"layer {layer}, 1 x 7 rows" in r.getMessage()
            and "next-pre" in r.getMessage()
        ]

    lm, built, made, hosts, fw = _build(monkeypatch, check="every")
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert f"of which the launch changed 8, 0 {LEFT})" in lines(caplog)[0]
    caplog.clear()
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)  # the same rows again: nothing changes
    (line,) = lines(caplog)
    assert "bit for bit" in line
    assert (
        f"23 cache rows of which the launch changed 0, 0 {LEFT}: the rows' comparison holds nothing on this step"
        in line
    )
    # the blind spot itself: the rows in the wrong pool are seen on the step that changes
    # them, and not on the step that does not -- which the line says
    caplog.clear()
    lm, built, made, hosts, fw = _build(
        monkeypatch, check="every", knobs={"wrong_pool": True}
    )
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert (
        "DIFFERS" in lines(caplog, 2)[0]
        and "the next layer's rows of pool:unified_kv" in lines(caplog, 2)[0]
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    # (layer 2's is the last pair: no later launch of this tree overwrites layer 3's rows,
    # which the first step's check left right)
    (line,) = lines(caplog, 2)
    assert (
        "DIFFERS" not in line
        and f"changed 0, 0 {LEFT}: the rows' comparison holds nothing on this step"
        in line
    )


def test_a_handed_pre_does_not_outlive_its_step(world, monkeypatch):  # noqa: F811
    """The launch's outputs are its handle's tensors, the same objects at every step: by
    identity alone a hand-off left from one step would be the next step's. A step's end
    clears it, whatever ended the step."""
    state = {"fail": True}

    def maybe(i, h, res, post, comb):
        if i == 1 and state["fail"]:
            raise RuntimeError("the model's loop fails after layer 1")
        return h, res, post, comb

    monkeypatch.setattr(T.LM, "forward", _loop(maybe))
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    with pytest.raises(RuntimeError, match="after layer 1"):
        T._step(lm, built)
    assert not fw[0].step.next_pre and not fw[0].step.cleanups
    state["fail"] = False
    want = _ref()
    # the same objects again at the next step (as a real host's): taken, as this step's
    first = T._step(lm, built)
    T._same(first, want)
    held = [t for t in first[1]]
    made.clear()
    second = T._step(lm, built)
    assert all(a is b for a, b in zip(second[1], held))
    assert _launches(made) == SERVED
    # a step in which layer 1 does not pair: layer 2 is handed nothing and runs its own pre
    fw[1].pair_verdict = False
    made.clear()
    T._same(T._step(lm, built), want)
    assert (2, "pre") in made and (1, "post") in made and not fw[0].step.next_pre


def test_the_pairs_check_verifies_each_family_once(world, monkeypatch):  # noqa: F811
    """A paired layer's check made launches of three families: the layer's pre and post
    (plain) and the pair's; the next layer's pre launch is of the layer's own pre family.
    Each family is verified once, in one order."""
    lm, built, made, hosts, fw = _build(monkeypatch, layers=2)
    order = []
    for k, h in hosts.items():
        h.verify = lambda group, k=k: order.append((k.preset, k.next_pre)) or []
    T._step(lm, built)
    # layer 0 (paired): its pre family, its post family, then the pair's
    assert order[:3] == [("pre", False), ("post", False), ("post", True)]
    # layer 1 (the last layer, not paired): its own two
    assert order[3:] == [("pre", False), ("post", False)]


# ---------------------------------------------------------------------------------
# the bytes a launch does not write; what the question before the launch reads
# ---------------------------------------------------------------------------------
def test_bytes_no_launch_writes_are_not_a_difference(world, monkeypatch, caplog):  # noqa: F811
    """A host's output buffers are allocated uninitialized and a launch writes part of some
    (the pad of a packed FP8 row). The check's three launches start from the same byte in
    every output buffer: what no launch writes is then the same on both sides, and the pair
    holds -- with buffers left as allocated it would differ on bytes that mean nothing, a
    pair switched off at one start of the server and not at the next."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"pad": True})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert built._stats[1].paired == {0: True, 1: True, 2: True}
    assert "DIFFERS" not in caplog.text
    # the buffers of layer 1's launch (its next layer is the CSA layer 2) and of layer 2's pre:
    # the written columns are the launches', the pad is the check's byte in both
    pair = fw[1].pair.handle.outs["next.q_lora_norm"]
    plain = fw[2].handles["pre"].outs["q_lora_norm"]
    assert pair.shape == plain.shape == (T.ROWS, T.H + PAD) and pair is not plain
    assert torch.equal(pair[:, : T.H], plain[:, : T.H])
    raw = lambda t: t[:, T.H :].contiguous().view(torch.uint8)  # noqa: E731
    assert bool((raw(pair) == ll.SAME_START).all()) and bool(
        (raw(plain) == ll.SAME_START).all()
    )
    # without the same start the pad is each allocation's own: the comparison this check must not make
    monkeypatch.setattr(ll, "same_start", lambda *handles: 0)
    caplog.clear()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"pad": True})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert built._stats[1].paired == {0: True, 1: False, 2: True}
    assert "next.q_lora_norm: " in caplog.text


def test_same_start_fills_every_output_buffer_whatever_its_dtype():
    h = Handle(("handle", 0, "pre"))
    h.outs = {"f32": torch.randn(3, 5), "bf16": torch.randn(2, 4).to(T.BF16), "u8": torch.zeros(7, dtype=torch.uint8),
              "empty": torch.zeros(0), "none": None}  # fmt: skip
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is not None:
        h.outs["fp8"] = torch.zeros(4, 16, dtype=torch.uint8).view(fp8)
    n = ll.same_start(h, ("a handle without buffers",), None)
    assert n == len(h.outs) - 2
    for name, t in h.outs.items():
        if isinstance(t, torch.Tensor) and t.numel():
            assert bool((t.view(torch.uint8) == ll.SAME_START).all()), name


def test_the_question_before_the_launch_reads_none_of_the_next_layers_inputs(
    world, monkeypatch
):  # noqa: F811
    """``why_not(..., handed=True)`` is asked before the launch that will make the next
    layer's inputs: it is handed None for them, and must not read them (a condition added
    on them later would otherwise pass unseen, or fail the step)."""
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    seen = []
    real = ll.LayerForward.why_not

    def spy(self, positions, hidden, ids, fb, ids_g, res, post, comb, handed=False):
        seen.append(
            (
                self.layer_id,
                handed,
                hidden is None,
                res is None,
                post is None,
                comb is None,
            )
        )
        return real(
            self, positions, hidden, ids, fb, ids_g, res, post, comb, handed=handed
        )

    monkeypatch.setattr(ll.LayerForward, "why_not", spy)
    T._step(lm, built)
    asked = [s for s in seen if s[1]]
    # layers 1, 2 and 3 were asked by the layer before them, without their inputs
    assert asked == [(i, True, True, True, True, True) for i in (1, 2, 3)]
    # ... and the layer's own call still asks with them: a call whose inputs are not the
    # launch's is declined there (test_a_layer_handed_a_pre_that_declines_its_call...)
    assert [s[:2] for s in seen if not s[1]] == [(i, False) for i in range(4)]

    class Unread:
        def __getattr__(self, name):
            raise AssertionError(f"why_not(handed=True) read .{name} of an input")

    pos, ids = (
        torch.arange(T.ROWS, dtype=torch.int64),
        torch.arange(T.ROWS, dtype=torch.int64),
    )
    for i in (1, 2, 3):
        assert (
            real(
                fw[i],
                pos,
                Unread(),
                ids,
                T._fb(),
                ids,
                Unread(),
                Unread(),
                Unread(),
                handed=True,
            )
            is None
        )
        assert (
            real(
                fw[i],
                pos,
                Unread(),
                ids,
                T._fb(padded=True),
                ids,
                Unread(),
                Unread(),
                Unread(),
                handed=True,
            )
            == "padded rows"
        )


def test_a_signature_stop_is_named_in_the_pairs_line():
    """The cross-layer family's variant check (the launch's ``sig`` group) stops every rank where
    the ranks launched different kernels of the family; the family's error then reads as a
    wait that ran out at the site "<kernel>: variant in-body" (span_host.describe_errors). The
    pair's line says what that means."""
    f = ll.LayerForward._pair_reasons
    assert f([]) == "bit for bit; another rank differs"
    assert f(
        [
            "next.q_out: 1 of 8 bytes differ, the first at byte 0 (row 0, byte 0 of its 8)"
        ]
    ).endswith("of its 8)")
    said = f(
        [
            "this rank: a wait ran out of time at site 31 (dsv4_t1_post_pre_bc528085: variant in-body)"
        ]
    )
    assert said.endswith(
        "(dsv4_t1_post_pre_bc528085: variant in-body) -- the ranks did not launch the same kernel of the family"
    )
    assert "same kernel" not in f(
        [
            "this rank: a wait ran out of time at site 3 (dsv4_t1_post_pre_bc528085: wob ar)"
        ]
    )


# ---------------------------------------------------------------------------------
# the ranks make the same launches: agreed before a pair's launch, held at the step's end
# ---------------------------------------------------------------------------------
def test_a_steps_launches_have_one_digest_a_sequence():
    a = [
        (0, "dsv4_t1_pre_1a6c644b"),
        (0, "dsv4_t1_post_pre_bc528085"),
        (1, "dsv4_t1_post_pre_cc16ecc1"),
    ]
    assert ll.launches_digest(a) == ll.launches_digest(list(a))
    assert len(ll.launches_digest(a)) == 4 and all(
        0 <= w < 2**32 for w in ll.launches_digest(a)
    )
    plain = a[:1] + [(0, "dsv4_t1_post_af6d593e")] + a[2:]  # one rank on the plain post
    other = a[:2] + [
        (1, "dsv4_t1_post_pre_7385eaf6")
    ]  # one rank on another kernel of the family
    assert (
        len(
            {
                tuple(ll.launches_digest(t))
                for t in (a, plain, other, a[::-1], a[:2], [])
            }
        )
        == 6
    )

    class K:  # a host names its launch by its kernel, else by its key
        built = NS(name="dsv4_t1_post_pre_bc528085")
        key = "a key"

    assert ll.launched(K()) == "dsv4_t1_post_pre_bc528085"
    assert ll.launched(NS(key=ll.SpanKey(batch=1, preset="post", ratio=4))).startswith(
        "SpanKey(batch=1, preset='post'"
    )


def test_the_ranks_words_are_compared_in_one_collective(monkeypatch):
    import torch.distributed as dist

    assert ll._same_on_every_rank([1, 2, 3, 4], None) is True  # one process: itself
    others = {}

    def all_reduce(t, op=None, group=None):  # the least over this rank's and another's
        assert op == dist.ReduceOp.MIN and group == "group" and t.dtype == torch.int64
        t.copy_(torch.minimum(t, others["t"]))

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    mine = [7, 2**32 - 1, 0, 123456]
    for theirs, same in (
        (mine, True),
        ([7, 2**32 - 1, 0, 123457], False),
        ([8] + mine[1:], False),
        ([6] + mine[1:], False),
    ):
        others["t"] = torch.tensor(theirs + [-w for w in theirs], dtype=torch.int64)
        assert ll._same_on_every_rank(mine, "group") is same, theirs


def test_a_step_records_its_launches_and_a_step_with_pairs_compares_them(
    world, monkeypatch
):  # noqa: F811
    seen = []
    real = ll._same_on_every_rank

    def spy(words, group):
        seen.append(tuple(words))
        return real(words, group)

    monkeypatch.setattr(ll, "_same_on_every_rank", spy)
    trails = []
    end = ll.Step.end
    monkeypatch.setattr(
        ll.Step, "end", lambda self: (trails.append(list(self.trail)), end(self))[1]
    )
    # no pair: no comparison (no collective is added to the step), the launches recorded all the same
    lm, built, made, hosts, fw = _build(
        monkeypatch, check="off", knobs={"no_pair": True}
    )
    T._step(lm, built)
    assert (
        not seen
        and [i for i, _ in trails[-1]] == [0, 0, 1, 1, 2, 2, 3, 3]
        and not fw[0].step.trail
    )
    # with pairs: one comparison a step, of the step's launches by layer and kernel
    lm, built, made, hosts, fw = _build(monkeypatch, check="off")
    T._step(lm, built)
    assert len(seen) == 1 and seen[0] == tuple(ll.launches_digest(trails[-1]))
    assert [i for i, _ in trails[-1]] == [0, 0, 1, 2, 3]
    names = [n for _, n in trails[-1]]
    assert (
        "next_pre=True" in names[1]
        and "next_pre=True" in names[2]
        and "next_pre=False" in names[4]
    )
    T._step(lm, built)
    assert len(seen) == 2 and seen[1] == seen[0]  # the same step: the same launches


def test_a_step_whose_launches_differ_between_the_ranks_fails(
    world, monkeypatch, caplog
):  # noqa: F811
    """Another rank made other launches (a kernel of another key, a plain post): the step
    fails on every rank -- eager, or as a graph capture, which is then not captured."""
    lm, built, made, hosts, fw = _build(monkeypatch)
    T._step(lm, built)
    T._step(lm, built)
    monkeypatch.setattr(ll, "_same_on_every_rank", lambda words, group: False)
    for capturing in (False, True):
        _capturing(monkeypatch, on=capturing)
        caplog.clear()
        with (
            caplog.at_level(logging.INFO),
            pytest.raises(
                RuntimeError, match="the ranks did not make the same span launches"
            ),
        ):
            T._step(lm, built)
        (err,) = [r for r in caplog.records if r.levelno == logging.ERROR]
        how = "captured in a graph" if capturing else "eager"
        assert (
            f"in a step of 1 x 7 rows ({how}; this rank: 5 launches" in err.getMessage()
        )
        assert "the step fails on every rank" in err.getMessage()
        assert (
            not fw[0].step.trail and not fw[0].step.next_pre
        )  # the step's end still ran
    # a step without pairs has no such comparison to fail
    lm, built, made, hosts, fw = _build(
        monkeypatch, check="off", knobs={"no_pair": True}
    )
    T._step(lm, built)


def test_the_ranks_agree_on_a_pair_before_a_captured_launch(world, monkeypatch, caplog):  # noqa: F811
    """In a graph capture the launches are fixed for good: before a paired layer's post
    launch the ranks agree whether it runs the next layer's pre. Where another rank would
    not (or this one alone would not), no rank does: the plain post, on every rank."""
    want = _ref()
    real = ll._agree_each
    for mine_would, others in ((True, [False, True]), (False, [True, False])):
        lm, built, made, hosts, fw = _build(monkeypatch)
        T._step(lm, built)
        T._step(lm, built)
        calls = []

        def agree(flags, group, others=others):
            if len(flags) != 2:
                return real(flags, group)
            calls.append(tuple(flags))
            return [a and b for a, b in zip(flags, others)]  # this rank's and another's

        monkeypatch.setattr(ll, "_agree_each", agree)
        if not mine_would:  # this rank alone sees layer 2 otherwise
            fw[1].pair_verdict = False
        _capturing(monkeypatch)
        made.clear()
        caplog.clear()
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
        if mine_would:  # another rank does not run any of the three: none does here
            assert calls == [(True, False)] * 3 and _launches(made) == V1
            assert built._stats[1].unpaired == {ll.RANKS_DIFFER: 3}
            errors = [
                r.getMessage() for r in caplog.records if r.levelno == logging.ERROR
            ]
            assert (
                len(errors) == 3
                and "(this rank: it would): no rank runs it at this launch" in errors[0]
            )
        else:  # the others run all three; this rank would not run layer 1's: none runs that one
            assert calls == [(True, False), (False, True), (True, False)]
            assert _launches(made) == [
                (0, "post+nextPre"),
                (0, "pre"),
                (1, "post"),
                (2, "post+nextPre"),
                (2, "pre"),
                (3, "post"),
            ]
            assert built._stats[1].unpaired == {ll.RANKS_DIFFER: 1}
            (err,) = [
                r.getMessage() for r in caplog.records if r.levelno == logging.ERROR
            ]
            assert (
                "layer 1, 1 x 7 rows" in err
                and "(this rank: not -- the pair's check differed)" in err
            )
        (rec,) = [r for r in caplog.records if "made span launches" in r.getMessage()]
        assert (
            rec.levelno == logging.WARNING
            and "post launches without the next layer's pre" in rec.getMessage()
        )
        monkeypatch.setattr(ll, "_agree_each", real)
        _capturing(monkeypatch, on=False)


def test_a_served_eager_step_makes_one_collective_and_a_check_agrees_first(
    world, monkeypatch
):  # noqa: F811
    """Outside a capture and a check the pair's decision adds no collective to a step (the
    step's end compares the launches, once); inside the first-step check each layer agrees
    on the step's plan before any launch, and each paired layer again before its post launch."""
    two, real = [], ll._agree_each

    def agree(flags, group):
        if len(flags) == 2:
            two.append(tuple(flags))
        return real(flags, group)

    monkeypatch.setattr(ll, "_agree_each", agree)
    lm, built, made, hosts, fw = _build(monkeypatch)
    # the checks: layers 0, 1, 2 agree on the plan and before their paired launch, the
    # last layer (no pair) on the plan
    T._step(lm, built)
    assert two == [(True, False)] * 7
    two.clear()
    T._step(lm, built)  # served, eager
    assert two == []


# ---------------------------------------------------------------------------------
# a graph capture's warmup step: its rows write one and the same cache rows
# ---------------------------------------------------------------------------------
def _plans(rows, ends, write_loc):
    """(plan_c with the rows ``ends`` ending a block, plan_w with each row's state row)."""
    plan_c = torch.full((rows, 16), 255, dtype=torch.uint8)
    for k, r in enumerate(ends):
        plan_c.view(torch.int32).reshape(-1, 4)[k] = torch.tensor(
            [4 * (k + 1), r | (4 << 16), 0, 0], dtype=torch.int32
        )
    plan_w = torch.zeros(rows, 8, dtype=torch.uint8)
    plan_w.view(torch.int32).reshape(-1, 2)[:, 0] = torch.arange(
        rows, dtype=torch.int32
    )
    plan_w.view(torch.int32).reshape(-1, 2)[:, 1] = torch.tensor(
        write_loc, dtype=torch.int32
    )
    return plan_c, plan_w


def test_pool_rows_holds_the_rows_one_row_writes_and_leaves_out_the_rows_two_write():
    """What a pre writes is read off the step's plans: the ring rows, the compressed row of each row that ends a
    block, the state rows, the index-K slots. A served step's rows that end no block point at one slot (SGLang's
    metadata kernel gives them slot 0 of the compressed rows) and do not write it: it is not read. A row that two
    of the step's rows write -- a warmup step's every row -- is left out, and counted."""
    rows = 7
    kv = torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
    state = torch.arange(32 * 3, dtype=torch.float32).reshape(8, 4, 3)
    payload = torch.arange(5 * 8, dtype=torch.float32).reshape(5, 8)

    def raw(t):
        return t.contiguous().view(torch.uint8)

    pools = {"pool:unified_kv": kv, "pool:unified_kv_rope": kv + 1000, "pool:attn_state": state,
             "pool:indexer_state": state + 5, "pool:index_k_payload": payload, "pool:index_k_scale": payload * 2}  # fmt: skip
    # a served step: rows 3 and 6 end a block (slots 41, 42), the others point at slot 40 and write nothing there
    plan_c, plan_w = _plans(rows, (3, 6), [8, 9, 10, 11, 12, 13, 14])
    ins = {
        "swa_loc": torch.arange(10, 10 + rows, dtype=torch.int32),
        "out_loc.c4": torch.tensor([40, 40, 40, 41, 40, 40, 42], dtype=torch.int64),
        "plan_c.c4": plan_c,
        "plan_w.c4": plan_w,
        "idx.k_slot": torch.tensor([-1, -1, -1, 130, -1, -1, 131], dtype=torch.int64),
    }
    got = ll.pool_rows(ins, pools, 4, rows)
    assert torch.equal(got["pool:unified_kv"], raw(kv[list(range(10, 17)) + [41, 42]]))
    assert torch.equal(
        got["pool:attn_state"], raw(state.reshape(-1, 3)[list(range(8, 15))])
    )
    assert torch.equal(
        got["pool:index_k_payload"], raw(payload[[2]])
    )  # two slots of one page: the page, once
    assert _rows_left_out(ins, pools, 4, rows) == 0 and not ll.made_up_step(
        ins, 4, rows
    )
    assert all(
        v.shape[0] == 0 for v in ll.pool_rows(ins, pools, 4, rows, shared=True).values()
    )
    index = ll.pool_row_index(ins, pools, 4, rows)
    assert index["pool:unified_kv"][1].tolist() == list(range(10, 17)) + [41, 42]
    assert (
        index["pool:unified_kv"][2].tolist() == []
        and index["pool:attn_state"][2].tolist() == []
    )
    # a warmup step: every row ends a block at one compressed slot, writes one state row and one index-K slot
    plan_c, plan_w = _plans(rows, range(rows), [9] * rows)
    warm = {
        "swa_loc": ins["swa_loc"],
        "out_loc.c4": torch.full((rows,), 40, dtype=torch.int64),
        "plan_c.c4": plan_c,
        "plan_w.c4": plan_w,
        "idx.k_slot": torch.full((rows,), 130, dtype=torch.int64),
    }
    got = ll.pool_rows(warm, pools, 4, rows)
    assert torch.equal(got["pool:unified_kv"], raw(kv[list(range(10, 17))]))
    assert (
        got["pool:attn_state"].shape[0] == 0
        and got["pool:index_k_payload"].shape[0] == 0
    )
    assert _rows_left_out(warm, pools, 4, rows) == 2 + 2 + 2 and ll.made_up_step(
        warm, 4, rows
    )
    assert ll.rows_changed(got, got) == (7 + 7, 0)
    shared = ll.pool_rows(warm, pools, 4, rows, shared=True)
    assert torch.equal(shared["pool:unified_kv"], raw(kv[[40]])) and torch.equal(
        shared["pool:index_k_payload"], raw(payload[[2]])
    )
    # two rows that end a block at one slot: that row, and nothing else
    plan_c, plan_w = _plans(rows, (3, 6), [8, 9, 10, 11, 12, 13, 14])
    two = dict(
        ins,
        **{
            "out_loc.c4": torch.tensor([40, 40, 40, 41, 40, 40, 41], dtype=torch.int64),
            "plan_c.c4": plan_c,
        },
    )
    index = ll.pool_row_index(two, pools, 4, rows)
    assert index["pool:unified_kv"][1].tolist() == list(range(10, 17)) and index[
        "pool:unified_kv"
    ][2].tolist() == [41]
    assert not ll.made_up_step(
        two, 4, rows
    )  # (two block ends in 7 positions: a served step's count)


def test_rows_apart_counts_the_rows_and_knows_the_sign_of_a_zero():
    a = {
        "p": torch.zeros(3, 4, dtype=torch.bfloat16).view(torch.uint8),
        "q": torch.ones(2, 2).view(torch.uint8),
    }
    assert ll.rows_apart(a, a) == (5, 0, True)
    b = {k: v.clone() for k, v in a.items()}
    b["p"].view(torch.bfloat16)[1, 2] = -0.0
    assert ll.rows_apart(a, b) == (5, 1, True) and ll.rows_apart(b, a) == (5, 1, True)
    b["p"].view(torch.bfloat16)[2, 0] = 1.0
    assert ll.rows_apart(a, b) == (5, 2, False)
    b = {k: v.clone() for k, v in a.items()}
    b["q"].view(torch.float32)[0, 0] = -1.0  # (a sign, of no zero)
    assert ll.rows_apart(a, b) == (5, 1, False)
    assert ll.rows_apart({}, {}) == (0, 0, True)
    assert (
        ll._all_zero(torch.zeros(2, 3))
        and not ll._all_zero(torch.tensor([0.0, 1.0]))
        and not ll._all_zero(None)
    )


@pytest.mark.parametrize("zero", [True, False])
def test_a_warmup_steps_race_on_a_shared_slot_is_not_a_difference(
    world, monkeypatch, caplog, zero
):  # noqa: F811
    """A capture's warmup step puts every row's compressed output at one slot, and
    which row's bytes stay there differs from launch to launch (a plain pre launched twice does it too). The pair's
    check launches the next layer's pre twice; the shared row is not held, and the line says so -- how many such
    rows, how many the two launches left different, and whether in the sign of zeros alone. The pairs stay on."""
    want = _ref()
    knobs = {
        "warmup": True,
        "race": 0,
        "race_zero": zero,
    }  # (the warmup's slot 0: every row's compressed slot)
    lm, built, made, hosts, fw = _build(monkeypatch, knobs=knobs)
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert (
        knobs["raced"] >= 6
    )  # (each pair: the launch with the pre, then the pre itself)
    assert built._stats[1].paired == {0: True, 1: True, 2: True}
    assert "DIFFERS" not in caplog.text
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if "layer 0, 1 x 7 rows" in r.getMessage() and "next-pre" in r.getMessage()
    ]
    # ring rows 1 .. 6 of the two unified pools; row 0 of both and the one state row are every row's
    how = "in the sign of zeros alone" if zero else "and not in the sign of zeros alone"
    assert (
        f"bit for bit on every rank (4 + 6 tensors, 12 cache rows of which the launch changed 6, 3 {LEFT} (1 of them differ after the two launches, {how}))"
        in line
    )
    # (a made-up step -- every row ends a block --: no word of a served step's race)
    assert not [r for r in caplog.records if r.levelno == logging.ERROR]
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == SERVED
    # ... in a captured graph too
    _capturing(monkeypatch)
    made.clear()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert _launches(made) == SERVED
    assert "made span launches nextPre 3 of 3, post 4 of 4, pre 1 of 1" in caplog.text


@pytest.mark.parametrize("shape", ["served", "warmup"])
def test_a_row_that_differs_and_is_one_rows_alone_is_still_a_difference(
    world, monkeypatch, caplog, shape
):  # noqa: F811
    """What the check leaves out is the rows two of the step's rows write, and no other: the same race on a row that
    one row writes (ring row 3) is a difference, in a served step's shape and in the warmup's."""
    want = _ref()
    lm, built, made, hosts, fw = _build(
        monkeypatch, knobs={"warmup": shape == "warmup", "race": 3}
    )
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert built._stats[1].paired == {0: False, 1: False, 2: False}
    assert caplog.text.count("next-pre check DIFFERS") == 3
    assert "the next layer's rows of pool:unified_kv_rope: " in caplog.text
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == V1


def test_a_served_step_holds_the_blocks_row_and_not_the_slot_nobody_writes(
    world, monkeypatch, caplog
):  # noqa: F811
    """A served step: the compressed row of the row that ends a block is held (the race knob on it is a
    difference); the slot the other rows point at is written by none, and a launch that changes it wrote where the
    step's plans do not say: an ERROR, and the pair differs (the layer makes the plain post launch)."""
    want = _ref()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"race": SHARED_SLOT})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert built._stats[1].paired == {0: False, 1: False, 2: False}
    assert caplog.text.count("next-pre check DIFFERS") == 3
    assert (
        "(this rank: the launch changed 1 cache rows of layer 1 that none of the step's rows writes); the layer "
        "makes the plain post launch"
    ) in caplog.text
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 3 and errors[0] == (
        "monokernel deepseek_v4_hip: layer 0, 1 x 7 rows: the post launch with layer 1's pre changed 1 cache rows "
        "of that layer that the step's rows point at and none of them writes (the compressed slot of the rows "
        "that end no block), on a step that is no graph capture's warmup"
    )
    # from then on the layers make their own pre and post launches
    made.clear()
    T._same(T._step(lm, built), want)
    assert _launches(made) == V1
    caplog.clear()
    lm, built, made, hosts, fw = _build(monkeypatch, knobs={"race": BLOCK_SLOT})
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
    assert built._stats[1].paired == {0: False, 1: False, 2: False}
    assert (
        caplog.text.count("next-pre check DIFFERS") == 3
        and "pool:unified_kv_rope" in caplog.text
    )


_ALL_ZERO = getattr(ll, "_all_zero", None)


@pytest.mark.parametrize("check", ["first", "every"])
def test_a_served_step_that_writes_a_row_twice_is_an_error(
    world, monkeypatch, caplog, check
):  # noqa: F811
    """The tripwire: a step that is no graph capture's warmup (rows that are not all zero and a served step's
    plan; any step of the every-call check) where two rows write one cache row -- the plain launches would race
    there. The row is not held (the pair's verdict is the other rows'), and each layer says it once, as an ERROR."""
    want = _ref()
    lm, built, made, hosts, fw = _build(
        monkeypatch, check=check, knobs={"two_writers": True}
    )
    with caplog.at_level(logging.INFO):
        T._same(T._step(lm, built), want)
        T._same(T._step(lm, built), want)
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    # (a layer says it once. Under the first-step check a plan with two rows that end a block is a served step's
    # at a CSA layer alone -- layer 2 --: no 7 positions end two blocks of 128)
    assert len(errors) == (3 if check == "every" else 1)
    n = 0 if check == "every" else 1
    assert errors[0] == (
        f"monokernel deepseek_v4_hip: layer {n}, 1 x 7 rows: 2 cache rows of layer {n + 1} are written by two or more "
        "of the step's rows, on a step that is no graph capture's warmup (every call is checked, or its rows are not "
        "all zero and its plan is a served step's): what such a row holds after a launch is not defined, with or "
        "without the next layer's pre in the post launch"
    )
    assert f"21 cache rows of which the launch changed 8, 2 {LEFT})" in caplog.text
    assert "DIFFERS" not in caplog.text
    # a warmup's step under the every-call check (graphs on, every call checked) says it too; under the first-step
    # check it is the capture's warmup, and silent -- as are all-zero rows on a served step's plan
    for chk, knobs, zero, n in (("every", {"warmup": True}, False, 3), ("first", {"warmup": True}, False, 0),
                                ("first", {"two_writers": True}, True, 0)):  # fmt: skip
        caplog.clear()
        monkeypatch.setattr(ll, "_all_zero", (lambda t: True) if zero else _ALL_ZERO)
        lm, built, made, hosts, fw = _build(monkeypatch, check=chk, knobs=knobs)
        with caplog.at_level(logging.INFO):
            T._same(T._step(lm, built), want)
        assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == n, (
            chk,
            knobs,
            zero,
        )
    monkeypatch.setattr(ll, "_all_zero", _ALL_ZERO)


def test_the_build_says_the_cross_layer_kernels(world, monkeypatch, caplog):  # noqa: F811
    """A line a rank and batch: the kernels by name and their family (what a session's log check reads the served
    form's kernels from)."""
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts, fw = _build(monkeypatch, knobs={"built": "group"})
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if "cross-layer kernels at" in r.getMessage()
    ]
    assert line == (
        "monokernel deepseek_v4_hip: cross-layer kernels at 1 x 7 rows: dsv4_x_r128_n4_h1, dsv4_x_r4_n128_h0, "
        "dsv4_x_r4_n128_h1 (3); family ('x', 'post', True)"
    )
    # a host that names no kernel: its key stands in
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _build(monkeypatch)
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if "cross-layer kernels at" in r.getMessage()
    ]
    assert "SpanKey(batch=1, preset='post'" in line and line.endswith(
        "(3); family ('x', 'post', True)"
    ), line
    # a build without pairs has no such line
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _build(monkeypatch, knobs={"no_pair": True})
    assert "cross-layer kernels" not in caplog.text


# ---------------------------------------------------------------------------------
# what a rank says it serves
# ---------------------------------------------------------------------------------
def test_the_build_says_what_it_serves(world, monkeypatch, caplog):  # noqa: F811
    ref = _ref()
    monkeypatch.setenv("SGLANG_AMD_MONO_TIMELINE", "0")
    # a variable of the package that is no hook of this model (the CI harness sets
    # the kernel cache's directory for every check): a server's own setting, not said
    monkeypatch.setenv("SGLANG_AMD_MONO_CACHE_DIR", "/tmp/sgl-amd-mono-cache-pr")
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts, fw = _build(monkeypatch)
    (line,) = [
        r.getMessage() for r in caplog.records if "verify steps of" in r.getMessage()
    ]
    assert line == (
        "monokernel deepseek_v4_hip: verify steps of 1 x 7 rows: pre and post launches in layers 0-3 (4 of 4), "
        "the post launch with the next layer's pre in layers 0-2 (3); check: first; hooks set: "
        "SGLANG_AMD_MONO_TIMELINE=0; rank 0"
    )
    T._same(T._step(lm, built), ref)
    made.clear()
    T._same(T._step(lm, built), ref)
    assert _launches(made) == SERVED


# ---------------------------------------------------------------------------------
# the kernels' line on the template's own hosts (with FlyDSL; no GPU: a host is built, not launched)
# ---------------------------------------------------------------------------------
def test_the_kernels_line_of_the_templates_own_hosts():
    pytest.importorskip("flydsl")
    cross_layer_host = pytest.importorskip(
        "sgl_amd_mono.deepseek_v4.gfx950.t1.cross_layer_host"
    )
    import re

    keys = [
        ll.SpanKey(
            batch=1,
            preset="post",
            ratio=128,
            hash_route=h,
            next_pre=True,
            next_ratio=n,
        )
        for h in (True, False)
        for n in (128, 4)
    ]
    hosts = [cross_layer_host.build(k) for k in keys]
    try:
        line = ll.kernels_line(1, hosts)
        m = re.fullmatch(
            r"monokernel deepseek_v4_hip: cross-layer kernels at 1 x 7 rows: ((?:dsv4_t1_post_pre_[0-9a-f]{8}(?:, )?){4}) "
            r"\(4\); family \(\((60), (\d+)\), 1, False\)",
            line,
        )
        assert m, line
        names = m.group(1).split(", ")
        # four kernels of one family, each named by that family's span
        assert len(set(names)) == 4 and all(
            n.startswith("dsv4_t1_post_pre_") for n in names
        ), line
        assert {repr(h.family) for h in hosts} == {f"((60, {m.group(3)}), 1, False)"}
        assert all(ll.launched(h) == h.built.name for h in hosts)
        # the template builds every cross-layer launch with its own check that every rank launched the same kernel
        # of the family: the variant group is in each built plan (a launch without it would not see a rank that
        # replays another graph than the rest)
        XL = sys.modules[
            cross_layer_host.__name__.rsplit(".", 1)[0] + ".cross_layer_groups"
        ]
        assert all(XL.VARIANT in [g.name for g in h.built.plan.groups] for h in hosts)
        # the glue's own way to the same host
        hosts.append(ll.host_build(keys[0]))
        assert (
            ll.launched(hosts[-1]) == ll.launched(hosts[0])
            and hosts[-1].family == hosts[0].family
        )
    finally:
        for h in (
            hosts
        ):  # (the families of this process are every test's: leave them as they were)
            h.drop()
