# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm#67421 at 28f094565b (Apache-2.0):
# vllm/models/qwen3_5/amd/specialized_decode/wide/stages/exchange.py
"""The tensor-parallel all-reduce of a block's output `y_r [rows, HIDDEN]`
over peer mailboxes, in lines: every rank ends with the same bf16 sum of the
ranks' partials, added in rank order.

Lines: a partial is stored as lines ordered by (column group, token block):
group `g` is columns `64 g .. 64 g + 63` (one row group of the producing
GEMM, whose last arriving unit pushes it), a line eight tokens of one group,
256 dwords of bf16. Lane `l` of the wave that writes a line holds token
`l // 8` of the block, columns `8 (l % 8) ..`. A step whose rows are not
a multiple of eight ends each group with a partial line: only its rows'
tokens are stored and read, at the same addresses as in a whole line.

Two-shot: group `g`'s owner is rank `g // OWNED`; in the `scatter`
every rank pushes `g` to its owner only, the owner adds the copies in rank
order (`reduce_lines`) and pushes the sum, rounded to bf16, to every rank in
the `gather`. A link carries an eighth of the tensor each way, two hops.

Each payload dword is stored next to the use's tag, a (value, tag) pair a
64-bit half of a 16-byte store (as `tagged.put`, over the peer links); a
reader re-loads the pairs it needs until every tag is the use's. A hop then
has no store drain, no flag and no payload load after a poll. A line's pairs
are two halves of `LINE_DWORDS` words: half `h` holds dwords `2 h, 2 h + 1`
of each lane's four, so each store of a wave writes one contiguous half.

A rank's mailbox (uncached, peer-mapped): a region per (exchange kind of a
layer, mode, layer parity), a row per source rank in each, sized for the
widest step. A tag carries the step's epoch, so a pair of an earlier step,
or of another width's layout, never passes. A rank can be at most one layer
ahead of a peer, so a region is never rewritten before every reader of its
previous use is done.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from sgl_amd_mono.common.sync import _spin
from sgl_amd_mono.qwen38_a95b_mxfp4.gfx950.mono.layout import (
    HIDDEN,
    MAX_TOKENS,
    TP,
    WAVES,
)
from sgl_amd_mono.qwen38_a95b_mxfp4.gfx950.mono.ops import (
    CM_SYS,
    ld_i32x4,
    lds_ld,
    lds_st,
    pack_bf16x8,
    st,
    traced,
    unpack_bf16x8,
)
from sgl_amd_mono.qwen38_a95b_mxfp4.gfx950.wide.grid import TraceInvariant

COLS = 64  # columns of a line group
TOKENS = 8  # tokens of a line
LINE_DWORDS = 256  # a bf16 line
GROUPS = HIDDEN // COLS  # 128
OWNED = GROUPS // TP  # groups a rank owns: 16
MODES = ("scatter", "gather")
KINDS = 2  # a layer's exchanges: the attention / GDN output, the MLP's
PARITIES = 2


def lines_per_group(rows: int) -> int:
    return -(-rows // TOKENS)


PAIR = 2  # a payload dword and its tag
# a source rank's row of a region: the pairs, padded to 64 dwords
ROW_WORDS = (OWNED * lines_per_group(MAX_TOKENS) * LINE_DWORDS * PAIR + 63) // 64 * 64


def region_base(kind: int, mode: str, parity, tp: int = TP):
    """Word offset of region (kind, mode, parity) in a mailbox; `parity` may
    be traced."""
    region = tp * ROW_WORDS
    index = (kind * len(MODES) + MODES.index(mode)) * PARITIES
    return fx.Int32(index * region) + fx.Int32(parity) * fx.Int32(region)


def mailbox_words(tp: int = TP) -> int:
    return KINDS * len(MODES) * PARITIES * tp * ROW_WORDS


def mailbox_bytes(tp: int = TP) -> int:
    return mailbox_words(tp) * 4


def owner(group):
    return fx.Int32(group) // fx.Int32(OWNED)


class Exchange(TraceInvariant):
    """One use of a mailbox region: exchange `kind` of the layer in `mode`,
    this rank `rank` of `tp`, layer parity `parity`, tagged `tag`.
    `bases`: every rank's mailbox base (wave-uniform Int64, rank order),
    `own`: this rank's."""

    def __init__(
        self, bases, own, rank, tp: int, kind: int, mode: str, parity, tag, rows
    ):
        if mode not in MODES:
            raise ValueError(f"exchange mode {mode!r}: one of {MODES}")
        if rows > MAX_TOKENS:
            raise ValueError(f"{rows} rows past the regions' {MAX_TOKENS}")
        self.bases, self.own, self.rank, self.tp = (
            bases,
            fx.Int64(own),
            fx.Int32(rank),
            tp,
        )
        self.kind, self.mode, self.rows = kind, mode, rows
        self.region = region_base(kind, mode, parity, tp)
        self.tag = fx.Int32(tag)
        self.lpg = lines_per_group(rows)
        self.partial = rows % TOKENS != 0

    def _row(self, src):
        return self.region + fx.Int32(src) * fx.Int32(ROW_WORDS)

    def line(self, group, blk):
        """The (group, token block) line's index in a source row."""
        local = fx.Int32(group) % fx.Int32(OWNED)
        return local * fx.Int32(self.lpg) + blk

    def _word(self, src, group, token, seg):
        """The word of half 0 of `src`'s four dwords of `token`, segment
        `seg` of its group's line; half 1 is `LINE_DWORDS` words on."""
        blk = fx.Int32(token) // fx.Int32(TOKENS)
        line = self.line(group, blk) * fx.Int32(LINE_DWORDS * PAIR)
        at = (fx.Int32(token) % fx.Int32(TOKENS)) * fx.Int32(32) + fx.Int32(seg) * 4
        return self._row(src) + line + at

    def dests(self, group):
        """`(base, live)` of every rank this rank pushes `group` to (live
        None: always)."""
        if const_expr(self.mode == "scatter"):
            own = owner(group)
            return [(b, own == fx.Int32(r)) for r, b in enumerate(self.bases)]
        return [(b, None) for b in self.bases]

    def sources(self, group):
        """The ranks a reader takes `group` from, in rank order."""
        if const_expr(self.mode == "gather"):
            return [owner(group)]
        return [fx.Int32(r) for r in range(self.tp)]

    def put_words(self, group, token, seg, words):
        """The lane's four packed bf16 dwords of `token`, columns `64 group +
        8 seg ..`, as (value, tag) pairs into its destinations' rows of this
        rank; a token past the step's rows stores nothing."""
        at = self._word(self.rank, group, token, seg)
        live = fx.Int32(token) < fx.Int32(self.rows) if self.partial else None
        pairs = [
            fx.Vector.from_elements(
                [words[2 * h], self.tag, words[2 * h + 1], self.tag], fx.Int32
            )
            for h in range(2)
        ]
        for base, to in self.dests(group):
            ok = live if to is None else (to if live is None else to & live)
            if const_expr(ok is None):
                for h in range_constexpr(2):
                    st(base, at + LINE_DWORDS * h, pairs[h], cm=CM_SYS)
            else:
                _st_if(base, at, pairs, ok)

    def put(self, group, token, seg, vals):
        self.put_words(group, token, seg, pack_bf16x8(vals))


@traced
def _st_if(base, at, pairs, ok):
    if ok:
        for h in range_constexpr(len(pairs)):
            st(base, at + LINE_DWORDS * h, pairs[h], cm=CM_SYS)


@traced
def poll(g, ex, group, token, segs):
    """The 8 values (f32) of `token` at each segment of `segs` of `group`,
    from every source `ex.sources(group)`: the pairs of all re-loaded
    together until every tag is the use's, under the guard. Returns them a
    source (rank order), then a segment."""
    ats = [ex._word(s, group, token, seg) for s in ex.sources(group) for seg in segs]
    own, tag = ex.own, ex.tag

    def load_all():
        words = []
        for at in ats:
            for h in range_constexpr(2):
                w = ld_i32x4(own, at + LINE_DWORDS * h, cm=CM_SYS)
                words += [w[e] for e in range(4)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        pend = v[1] != tag
        for e in range(3, v.numel, 2):
            pend = pend | (v[e] != tag)
        return pend

    seen = _spin(load_all, pending)
    vals = [
        unpack_bf16x8(
            fx.Vector.from_elements([seen[8 * i + 2 * e] for e in range(4)], fx.Int32)
        )
        for i in range(len(ats))
    ]
    n = len(segs)
    return [vals[i : i + n] for i in range(0, len(vals), n)]


def source_sum(parts, k):
    """The f32 sum in rank order of segment `k` of `poll`'s sources."""
    acc = list(parts[0][k])
    for p in parts[1:]:
        acc = [acc[e] + p[k][e] for e in range(8)]
    return acc


class GroupTile(TraceInvariant):
    """An LDS `[rows, 64]` bf16 tile (i32 words, a 16-byte pad a row) that a
    producer gathers one column group of every token in before it pushes the
    group's lines (`push_tile`)."""

    STRIDE = COLS // 2 + 4

    def __init__(self, ptr, rows: int):
        self.ptr, self.rows = ptr, rows

    @staticmethod
    def words(rows: int) -> int:
        return rows * GroupTile.STRIDE

    def put_vals(self, token, col, vals4):
        """Four f32 of `token` at columns `col ..` of the group, rounded to
        bf16."""
        w = fx.Vector.from_elements(list(vals4), fx.Float32)
        lds_st(
            self.ptr + token * self.STRIDE + col // 2,
            w.to(fx.BFloat16).bitcast(fx.Int32),
        )

    def put_acc(self, col0, lane, acc, tiles: int, scale=None):
        """A wave's GEMM accumulators (16 columns from `col0` within the
        group, the epilogue layout: lane `l` holds columns `col0 + 4 (l //
        16) ..` of token `16 t + l % 16`), each times `scale(token, col)`
        (4 f32) when given, rounded to bf16."""
        for t in range(tiles):
            token = fx.Int32(t * 16) + lane % 16
            tk = (token < self.rows).select(token, fx.Int32(self.rows - 1))
            col = col0 + lane // 16 * 4
            vals = [acc[t][e] for e in range(4)]
            if scale is not None:
                s = scale(tk, col)
                vals = [vals[e] * s[e] for e in range(4)]
            self.put_vals(tk, col, vals)


@traced
def push_tile(g, xch, tile, group):
    """The tile (column group `group` of every token) as exchange lines to
    the group's destinations: wave `w` pushes lines `w, w + 4, ..`."""
    lpg = lines_per_group(tile.rows)
    seg = g.lane % 8
    for k in range_constexpr(-(-lpg // WAVES)):
        blk = g.wave + fx.Int32(k * WAVES)
        if blk < lpg:
            token = blk * TOKENS + g.lane // 8
            tk = token
            if const_expr(xch.partial):
                tk = fx.min(token, fx.Int32(tile.rows - 1))  # a partial line's tail
            words = lds_ld(tile.ptr + tk * GroupTile.STRIDE + seg * 4, 4)
            xch.put_words(group, token, seg, words)


@traced
def reduce_lines(g, sc, ga, wave_id, waves: int, mark=None):
    """The owner half of a two-shot all-reduce: wave `wave_id` (of `waves`
    over the grid) takes lines `wave_id, wave_id + waves, ..` of this rank's
    owned groups, adds the scatter `sc`'s copies in rank order and pushes
    the bf16 sum to every rank through the gather `ga`. `mark(name)` (a
    traced build's stamp) marks the end of the poll and of the push."""
    lines = OWNED * sc.lpg
    for i in range(wave_id, fx.Int32(lines), waves):
        group = sc.rank * fx.Int32(OWNED) + i // fx.Int32(sc.lpg)
        blk = i % fx.Int32(sc.lpg)
        token = blk * fx.Int32(TOKENS) + g.lane // 8
        tk = fx.min(token, fx.Int32(sc.rows - 1))
        parts = poll(g, sc, group, tk, [g.lane % 8])
        if const_expr(mark is not None):
            mark("reduce_poll")
        ga.put(group, token, g.lane % 8, source_sum(parts, 0))
        if const_expr(mark is not None):
            mark("reduce_push")
