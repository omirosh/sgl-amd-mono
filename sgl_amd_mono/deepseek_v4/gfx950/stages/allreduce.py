# SPDX-License-Identifier: Apache-2.0
"""The FFN's TP all-reduce inside the launch: push, then a rank-order sum.

Every rank holds a partial ``[S, 7168]`` bf16; every rank must end with the
f32 rank-order sum of the eight partials rounded to bf16 once (so all ranks
get the same bits). Three generations live here, all exact:

- one-shot, tagged pairs (``push_quad`` / ``sum_quad``): each 4-bf16 quad goes
  to every rank as two (word, tag) pairs in one 16 B system-scope store,
  ``[source][row][word]`` (or tile-major with ``c["tile"]``, ``tile_pair``).
- two-shot, tagged pairs (``push_owner`` / ``reduce_owned`` / ``gather_quad``):
  reduce-scatter to the quad's owner rank, the owner sums, all-gather.
- **sentinel words, two-shot (recommended; the API at the end: ``tile_allreduce``
  in one call, or ``rs_push_oct`` / ``owner_reduce_oct`` / ``gather_oct``; the host's
  ``SentinelPeers`` and the launch's ``bind``)**: untagged words in a region the
  host fills with SENT; a 16 B store carries 8 bf16; the reader polls words off
  SENT and writes SENT back. 32-column tiles, tile-major
  (``[source][tile][row][16 words]``) so a wave's stores are whole cache lines.

The tag / parity: the peer buffer has two halves by the launch epoch's parity,
so a rank one launch ahead never writes a region a peer still reads.

Push after the CTA's down work, not while the down stage still streams its
weights: pushes in mid-stream slow the stream (also when one dedicated wave
pushes) by far more than the whole all-reduce after down costs.
"""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_SYS, bf2_f32, bf16_pair, rsrc
from sgl_amd_mono.common.sync import _spin

from .compat import traced

HIDDEN = 7168
WORDS = HIDDEN // 2  # bf16 pairs a row
QUADS = HIDDEN // 4  # 4-bf16 quads a row: one 16 B tagged store each


# tile-major layouts (``c["tile"]``): a CTA's 7 quads (28 columns) of all its rows are
# one contiguous run, so a wave's 16 B pushes cover whole cache lines (the row-major
# layout makes 112 B runs, partial lines over XGMI)
QPC = 7  # quads a column tile
TILES = QUADS // QPC  # 256
CHUNKS = 224 // QPC  # tiles an owner slice (two-shot, TP8)


# ---------------------------------------------------------------- two-shot (reduce-scatter, all-gather)
# Rank r owns quads [r * SLICE, (r + 1) * SLICE) of every row. A rank pushes each
# quad only to its owner (``rs``), the owner sums the eight sources in rank order,
# rounds to bf16 and pushes the result to every rank (``ag``). Per XGMI link that
# is a quarter of the one-shot's bytes, for a second hop.


# ---------------------------------------------------------------- sentinel (untagged) regions
# A sentinel word is SENT (all ones, a bf16 -NaN pair) until pushed; a pushed word
# never is (``_unsent``). The reader polls words off SENT and re-arms them, so a
# region needs no tag: half a tagged pair's bytes, and a 16 B store carries 8 bf16.
# A word must not be pushed again before its reader re-armed it: the launch
# epoch's parity alternates two copies. The host fills the regions with SENT once.
# Tiles are 32 columns (4 octs of 8 bf16 a row): 224 tiles; TP8 two-shot owners
# hold 28 tiles each.
SENT = -1
SENT_NAN = -4128832  # 0xFFC0FFC0: what a pushed SENT word becomes
STILES = HIDDEN // 32  # 224
SCHUNKS = STILES // 8  # 28


def sent_bytes(s: int, tp: int) -> int:
    """One parity's sentinel regions (the one-shot's, which the two-shot's fit in)."""
    return tp * STILES * s * 16 * 4


def s2_word(src, chunk, t, s, o):
    """Two-shot word (``rs``: [src][chunk], ``ag``: [owner][chunk]) of row t, oct o."""
    return ((src * SCHUNKS + chunk) * s + t) * 16 + 4 * o


def _unsent(w):
    w = fx.Int32(w)
    return fx.Int32((w == fx.Int32(SENT)).select(fx.Int32(SENT_NAN), w))


def push_oct(base, word, ws):
    """Words ``word`` .. +3 of the sentinel region at ``base`` := ws (system scope)."""
    bo.buffer_store(
        fx.Vector.from_elements([_unsent(w) for w in ws], fx.Int32),
        rsrc(base),
        word,
        cache_modifier=CM_SYS,
    )


def poll_octs(base, words):
    """The octs at ``words`` of this rank's sentinel region ``base`` once none of their
    words is SENT, then re-armed (one thread an oct)."""

    def load_all():
        ws = []
        for w in words:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(base), w, vec_width=4, dtype=T.i32, cache_modifier=CM_SYS
                )
            )
            ws += [v[e] for e in range(4)]
        return fx.Vector.from_elements(ws, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(SENT)
        for e in range_constexpr(1, 4 * len(words)):
            bad = bad | (v[e] == fx.Int32(SENT))
        return bad

    v = _spin(load_all, pending)
    for w in words:
        bo.buffer_store(
            fx.Vector.from_elements([fx.Int32(SENT)] * 4, fx.Int32),
            rsrc(base),
            w,
            cache_modifier=CM_SYS,
        )
    return [[v[4 * k + e] for e in range(4)] for k in range(len(words))]


def sum_octs(octs):
    """The octs (rank order) summed per bf16 in f32, rounded once: 4 words."""
    acc = []
    for e in range_constexpr(4):
        lo, hi = bf2_f32(octs[0][e])
        acc += [lo, hi]
    for k in range_constexpr(1, len(octs)):
        for e in range_constexpr(4):
            lo, hi = bf2_f32(octs[k][e])
            acc[2 * e] = acc[2 * e] + lo
            acc[2 * e + 1] = acc[2 * e + 1] + hi
    return [bf16_pair(acc[2 * e], acc[2 * e + 1]).bitcast(fx.Int32) for e in range(4)]


# ---------------------------------------------------------------- the stage API (two-shot, sentinel)
# For the FFN templates: ``c`` carries ``S``, ``tid``, ``rank``, ``tp`` (8), ``peer(p)`` and
# ``own`` (this parity's peer buffer bases, Int64) and ``sent_off`` (the sentinel
# regions' byte offset in a parity half, filled with SENT when the buffer was made;
# ``sent_bytes(S_max, 8)`` bytes). A down task that owns 32-column tile ``tile``
# calls ``rs_push_oct`` for each (row, oct) of its final partial; the CTAs whose tile
# this rank owns (``tile // SCHUNKS == rank``) call ``owner_reduce_oct`` for each
# (row, oct); every tile's CTA then ``gather_oct``s the reduced octs into ``out``.
def _owner_base(c, tile):
    owner = tile // SCHUNKS
    base = c["peer"](0)
    for p in range_constexpr(1, c["tp"]):
        base = (owner == p).select(c["peer"](p), base)
    return base


def rs_push_oct(c, tile, t, o, words):
    """This rank's oct o (8 bf16: 4 words) of row t of tile ``tile`` -> the tile's owner."""
    base = _owner_base(c, tile) + fx.Int64(c["sent_off"])
    push_oct(base, s2_word(c["rank"], tile % SCHUNKS, t, c["S"], o), words)


def owner_reduce_oct(c, tile, t, o):
    """On the tile's owner: oct (t, o) of the eight sources summed in rank order, rounded
    once, pushed to every rank's all-gather region."""
    s, tp = c["S"], c["tp"]
    own = c["own"] + fx.Int64(c["sent_off"])
    ag = c["sent_off"] + sent_bytes(s, tp) // 2
    octs = poll_octs(own, [s2_word(src, tile % SCHUNKS, t, s, o) for src in range(tp)])
    red = sum_octs(octs)
    for p in range_constexpr(tp):
        push_oct(
            c["peer"](p) + fx.Int64(ag),
            s2_word(c["rank"], tile % SCHUNKS, t, s, o),
            red,
        )


def gather_oct(c, tile, t, o):
    """The reduced oct (t, o) of tile ``tile`` from its owner: 4 bf16-pair words."""
    s, tp = c["S"], c["tp"]
    ag = c["own"] + fx.Int64(c["sent_off"] + sent_bytes(s, tp) // 2)
    (got,) = poll_octs(ag, [s2_word(tile // SCHUNKS, tile % SCHUNKS, t, s, o)])
    return got


@traced
def tile_allreduce(c, tile, load, store):
    """The whole two-shot sum of one 32-column tile, on the CTA that holds this rank's
    partial of it (e.g. the down task of the tile, after its last expert): threads
    0 .. 4 S - 1 take (row t = tid // 4, oct o = tid % 4). ``load(t, o)``: this rank's
    partial words (4 Int32 = 8 bf16, columns 32 tile + 8 o ..) - from registers, LDS or
    memory; ``store(t, o, words)``: the sum's words (to ``out``, or on to the next stage).
    Every tile of the 224 must go through one CTA of every rank in the launch."""
    s, tid, rank = c["S"], c["tid"], c["rank"]
    if tid < 4 * s:
        rs_push_oct(c, tile, tid // 4, tid % 4, load(tid // 4, tid % 4))
    if tile // SCHUNKS == rank:
        if tid < 4 * s:
            owner_reduce_oct(c, tile, tid // 4, tid % 4)
    if tid < 4 * s:
        store(tid // 4, tid % 4, gather_oct(c, tile, tid // 4, tid % 4))


# ---------------------------------------------------------------- binding a launch to the peer buffer
def bind(c, sym, peers, rank, ep, half, sent_off, tp=8):
    """Put in ``c`` what the stage API reads, for the launch of epoch ``ep``: ``rank``,
    ``tp``, ``sent_off`` and this parity's ``own`` / ``peer(p)`` bases. ``sym``: this
    rank's peer buffer (``SentinelPeers.sym``), ``peers``: the table of the ranks' bases
    (``SentinelPeers.peers``), ``half`` / ``sent_off``: ``SentinelPeers.half`` /
    ``.sent_off`` (compile-time ints)."""
    from sgl_amd_mono.common.ops import peer_bases

    par = fx.Int64(ep & 1) * fx.Int64(half)
    bases = [b + par for b in peer_bases(peers, tp)]
    c.update(
        rank=rank, tp=tp, sent_off=sent_off, own=sym + par, peer=lambda p: bases[p]
    )
    return c


def sentinel_layout(smax: int, tp: int, head: int = 0) -> tuple:
    """``(half, sent_off, flags_offset)`` of a rank's peer buffer for up to ``smax`` rows
    at ``tp`` ranks: a parity half's bytes, the sentinel regions' offset in a half, the
    guard's flags' offset. The row class and the TP size give it, so a launch can be
    built on it before any peer buffer is made (``SentinelPeers`` lays its buffer out
    by it)."""
    sent_off = -(-head // 256) * 256
    half = -(-(sent_off + sent_bytes(smax, tp)) // 256) * 256
    return half, sent_off, 2 * half


class SentinelPeers:
    """Host side: one rank's peer buffer for the two-shot sentinel all-reduce of up to
    ``smax`` rows. Two parity halves, each ``[head bytes for the caller | the sentinel
    regions]``, then the guard's flags at ``flags_offset``. Make it once a kernel (e.g. in
    the template's ``attach``), in the same order on every rank: the IPC handles go over
    ``group`` (a CPU / gloo group of the ``tp`` ranks), and it ends with a barrier, so no
    rank pushes before every rank has armed its regions. Never closed (MI355X hands a
    freed uncached page back with stale data). Kernel side::

        with guard.scope(guard.Guard(epoch, own=sym, peers=peers, rank=rank, npes=8,
                                     flags_offset=sp.flags_offset)):
            A.bind(c, sym, peers, rank, ep, sp.half, sp.sent_off)
            ... A.rs_push_oct / A.owner_reduce_oct / A.gather_oct ...
    """

    def __init__(self, device, rank: int, tp: int, group, smax: int, head: int = 0):
        import torch
        import torch.distributed as dist

        from sgl_amd_mono.common import guard as _guard
        from sgl_amd_mono.common.peer import PeerBuffer

        self.device = torch.device(device)
        self.rank, self.tp, self.smax, self.group = rank, tp, smax, group
        self.half, self.sent_off, self.flags_offset = sentinel_layout(smax, tp, head)
        self.peer = PeerBuffer(
            2 * self.half + _guard.FLAG_BYTES, group, rank, tp, self.device
        )
        self.rearm(barrier=False)
        if tp > 1:
            dist.barrier(group=group)

    @property
    def sym(self) -> int:
        """This rank's buffer (the kernel's ``sym`` / the guard's ``own``)."""
        return self.peer.local

    @property
    def peers(self) -> int:
        """The device table of the ranks' buffer bases (the kernel's ``peers``)."""
        return self.peer.addresses.data_ptr()

    def rearm(self, barrier: bool = True) -> None:
        """Zero the buffer, fill both parities' sentinel regions with SENT. After a launch
        the guard stopped, every rank calls this (no launch in flight) before the next."""
        import torch
        import torch.distributed as dist

        self.peer.bytes.zero_()
        for h in range(2):
            a = h * self.half + self.sent_off
            self.peer.bytes[a : a + sent_bytes(self.smax, self.tp)].fill_(255)
        torch.cuda.synchronize(self.device)
        if barrier and self.tp > 1:
            dist.barrier(group=self.group)
