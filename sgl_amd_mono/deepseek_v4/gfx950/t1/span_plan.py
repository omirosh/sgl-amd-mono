# SPDX-License-Identifier: Apache-2.0
"""The span assembler's plan: the contract of a span's launch.

A kernel is a *span* of the segment table. Each segment is one or more ``Group``s
(a task list with an LDS struct, kernel arguments and a traced ``body(c, u)``);
the assembler (``assembler.py``) places the groups' tasks on CTAs (``Placement``:
resident rotation over 256 CTAs), overlays their
LDS (``fx.union``), merges their arguments, and adds the one hand-off between
segments (a per-task done mark), one launch epoch and one guard
(``span_runtime.py``).

This module is plain Python (no FlyDSL at import): the description, the plan
(where every task runs, the scratch / peer / timeline layouts, the argument list)
and the static checks the group modules run on their groups (``check``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable, Optional

BLOCKS = (
    256  # the resident grid: one CTA a CU (MI355X; common/arch.py fixes it for gfx9)
)
THREADS = 512
WAVES = THREADS // 64
LDS_LIMIT = 160 * 1024  # bytes a CU (gfx950)
KARG_LIMIT = 2048  # bytes of kernel arguments this contract allows (a choice; the runtime's own limit is not checked here)
VGPR_LIMIT = (
    256  # 512 threads = 2 waves a SIMD: half of the 512-entry unified file each
)
MARK_ALIGN = 64  # words: a group's done marks start on their own 256-byte line
REGION_ALIGN = 256  # bytes: scratch / peer regions
TL_RING = 64  # timeline slots (slot = epoch % TL_RING)
TL_CTA_COLS = 8
TL_TASK_COLS = 8
TL_SITE_MAX = 256  # wait sites a kernel may have in a timeline build
USER_STAMPS = (
    5,
    6,
    7,
)  # task-row columns a group may stamp itself (``Group.stamps`` names them)

# runtime words of the family's epoch buffer (int32): the guard block of common/guard.py
# (0 epoch, 1-2 deadline, 3-5 error words), the arrival counter on its own line
EPOCH_WORD = 0
ARRIVE_WORD = 64
EPOCH_WORDS = 128

# ---------------------------------------------------------------- the segment table
SEG = {
    "bndA": 10,  # mHC boundary A
    "frontA": 20,  # x quant + wqkv_a
    "compP": 25,  # the compressor's projection (needs A.x only)
    "frontB": 30,  # q_norm, wq_b (+ idx.q), step 4 (q_out / q_rope, kv -> SWA ring)
    "compT": 35,  # the compressor's state rows + block tails (CSA: 5c waits on idx.q)
    # 40 (CSA: indexer scores + top-k + compress tail) and 50 (sparse attention + inverse RoPE + MXFP8 -> xq / xs)
    # are SGLang's own calls between a layer's pre and post launches: no group of this package
    "index": 40,
    "attn": 50,
    "woa": 60,  # wo_a -> o
    "wob": 70,  # wo_b + TP8 sum + boundary B
    "router": 80,
    "ug": 90,
    "down": 100,  # down + TP8 sum (+ the next layer's boundary A)
}
SPANS = {
    "pre@1": (10, 39),
    "post@1": (60, 109),
}
# the draft's persistent kernel (DSpark, 3 stages): order 1000 on
DRAFT_SEG = {"d.meta": 1000, "d.embed": 1010, "d.head": 1400, "d.conf": 1420}
for _s in range(3):
    for _n, _o in (
        ("hcA", 0),
        ("attn", 10),
        ("hcF", 40),
        ("router", 50),
        ("ug", 60),
        ("down", 70),
    ):
        DRAFT_SEG[f"d{_s}.{_n}"] = 1100 + 100 * _s + _o
for _k in range(6):
    DRAFT_SEG[f"d.markov{_k}"] = 1410 + _k
DRAFT_SPANS = {"draft@1": (1000, 1499)}
for _s in range(3):
    DRAFT_SPANS[f"draft_stage{_s}@1"] = (1100 + 100 * _s, 1199 + 100 * _s)


def span_range(span) -> tuple:
    """A span's (lo, hi) orders, both inclusive: a preset name or a pair."""
    if isinstance(span, str):
        if span in SPANS:
            return SPANS[span]
        if span in DRAFT_SPANS:
            return DRAFT_SPANS[span]
        raise KeyError(f"unknown span {span!r}: {sorted(SPANS) + sorted(DRAFT_SPANS)}")
    lo, hi = span
    return int(lo), int(hi)


# ---------------------------------------------------------------- the description
@dataclass(frozen=True)
class Arg:
    """A kernel argument of a group: ``ptr`` (Int64 address) or ``i32``. ``shared``: one
    parameter named ``name`` for every group that declares it (same type)."""

    name: str
    ty: str = "ptr"
    shared: bool = False

    def __post_init__(self):
        if self.ty not in ("ptr", "i32"):
            raise ValueError(f"arg {self.name}: type {self.ty!r}, want ptr | i32")
        if not self.name.isidentifier():
            raise ValueError(f"arg {self.name!r} is not an identifier")


@dataclass(frozen=True)
class Need:
    """A wait of every task of the group on tasks of ``src`` (their done marks).

    ``tasks``: "all" | "same" (task u of src) | f(u) -> (lo, hi), a half-open range of src's
    tasks; f takes a Python int (the checker) or a traced Int32 (the kernel), so it uses only
    + - * // % and plan.imin / plan.sel. ``span``: the most tasks f(u) covers (it sizes the
    poll; default: src's task count). ``poll_wave``: the wave that polls (others wait at the
    CTA barrier) -- one that has no weight loads in flight."""

    src: str
    tasks: object = "all"
    label: str = ""
    poll_wave: int = 0
    span: Optional[int] = None
    optional: bool = (
        False  # dropped when ``src`` is not in the span (its LR.wait is then a no-op)
    )
    # an earlier group of the same launch whose own wait on ``src`` already covers this need on every CTA that runs
    # this group (compP after frontA, both on boundary A's row tasks). The assembler checks the
    # cover on the plan (``implied_needs``) and then skips this poll (the CTA barrier stays); where it does not
    # hold (big grid, another span) the poll stays. The owner asserts the implying wait is not under a runtime
    # condition in its body (the plan cannot see that).
    implied_by: str = ""


@dataclass(frozen=True)
class Give:
    """Something the group hands to other groups (or to itself across CTAs) in the launch.

    kind: "buffer" (scratch the runtime allocates, ``nbytes``; or a tensor of the group's
    argument ``arg``, nbytes 0): written with CM_DEV stores before the done mark, read with
    CM_DEV loads after the wait; "mbox": tagged pairs (common/sync.Mailbox) in scratch, the
    readers poll the payload itself; "pool": rows of a cache / pool this launch writes and
    reads (SWA ring, compressed KV, index-K pages): CM_DEV both ways too; "persist": scratch
    that keeps its words from one launch of the family to the next (a counter never cleared):
    placed by the family-wide table (``family_layout``) at the same offset in every kernel of
    the family and never shared. A "buffer" / "mbox" region may be another kernel's region in
    the next launch (a family's HCA and CSA kernels lay scratch out differently): no state in
    them may outlive the launch."""

    name: str
    kind: str = "buffer"
    nbytes: int = 0
    readers: tuple = ()
    arg: Optional[str] = None

    def __post_init__(self):
        if self.kind not in ("buffer", "mbox", "pool", "persist"):
            raise ValueError(f"give {self.name}: kind {self.kind!r}")


@dataclass(frozen=True)
class Carry:
    """LDS state that stays on a CTA from the writer group's task ``task_map(u)`` to the
    reader groups' task u: its own LDS block, not overlaid."""

    name: str
    lds: object  # an @fx.struct class
    writer: str
    readers: tuple
    task_map: Callable = lambda u: u


@dataclass(frozen=True)
class Group:
    name: str
    order: int
    n_cta: int
    lds: object  # @fx.struct class or None
    args: tuple
    body: Callable  # traced body(c, u)
    needs: tuple = ()
    gives: tuple = ()
    resident: bool = False
    peer_bytes: int = 0  # bytes a parity half of the family's peer buffer
    peer_init: str = "sent"  # "sent" (0xFF words) | "zero"
    carry: tuple = ()  # Carry's this group writes (as ``writer``)
    stamps: tuple = ()  # names of the task-row columns 5, 6, 7 (LR.stamp(c, k))
    module: str = ""  # the body's module (kernel_sources), default body.__module__

    def __post_init__(self):
        if (
            not self.name.replace("_", "a").isalnum()
            or not self.name[0].isalpha()
            or self.name != self.name.lower()
        ):
            raise ValueError(
                f"group name {self.name!r}: lower-case letters, digits, '_'"
            )
        if self.n_cta < 1:
            raise ValueError(f"group {self.name}: n_cta {self.n_cta}")
        if self.peer_init not in ("sent", "zero"):
            raise ValueError(f"group {self.name}: peer_init {self.peer_init!r}")
        if len(self.stamps) > len(USER_STAMPS):
            raise ValueError(
                f"group {self.name}: at most {len(USER_STAMPS)} own stamps"
            )


@dataclass(frozen=True)
class Placement:
    """Resident rotation: 256 CTAs walk the segments, task u of group g on CTA (base[g] + u) % 256.
    ``base``: "chain" (each group from the CTA after the previous group's last task), "zero", or
    {group: base}."""

    base: object = "chain"


# ---------------------------------------------------------------- the build key (batch 1)
@dataclass(frozen=True)
class BuildKey:
    """A batch-1 layer build's compile-time constants (what the group factories read)."""

    batch: int = 1
    tokens: int = 7  # rows a request (6 drafts + 1)
    tp: int = 8
    ratio: int = 128  # 4: CSA, 128: HCA
    hash_route: bool = False  # layers 0-2
    first: bool = False  # layer 0's entry (mhc_pre + input norm)
    layer: int = -1  # informative only (not a build constant)
    next_a: bool = False  # the down group also runs the next layer's boundary A (the cross-layer launch)

    @property
    def rows(self) -> int:
        return self.batch * self.tokens

    def tag(self) -> str:
        return f"b{self.batch}_r{self.ratio}_h{int(self.hash_route)}{'_first' if self.first else ''}{'_nA' if self.next_a else ''}"


# ---------------------------------------------------------------- the registry
_FACTORIES: list = []


def register(lo: int, hi: int, factory: Callable) -> None:
    """A module's groups for orders lo .. hi: ``factory(key) -> list[Group]`` (key: the build's
    LayerKey). The assembler keeps the groups whose order is in the span."""
    _FACTORIES.append((int(lo), int(hi), factory))


def groups_for(key, span, factories=None) -> list:
    lo, hi = span_range(span)
    out = []
    for flo, fhi, fac in factories if factories is not None else _FACTORIES:
        if fhi < lo or flo > hi:
            continue
        out += [g for g in fac(key) if lo <= g.order <= hi]
    return out


# ---------------------------------------------------------------- task maps
def need_range(need: Need, u, n_src: int):
    """The producer tasks [lo, hi) a consumer task u waits on (Python ints or traced)."""
    t = need.tasks
    if t == "all":
        return 0, n_src
    if t == "same":
        return u, u + 1
    if callable(t):
        return t(u)
    raise ValueError(f"need on {need.src}: tasks {t!r}")


def need_span(need: Need, n_src: int, n_dst: int) -> int:
    """The most producer tasks one consumer task polls (sizes the poll)."""
    if need.tasks == "all":
        return n_src
    if need.tasks == "same":
        return 1
    if need.span is not None:
        return int(need.span)
    return max(hi - lo for lo, hi in (need.tasks(u) for u in range(n_dst)))


def implied_needs(plan) -> dict:
    """{group: (src, ...)}: the needs declared ``implied_by`` whose cover holds on this plan --
    the implying group earlier in the launch with its own need on ``src``, and on every CTA the producer tasks
    the implying group's tasks there waited for include every one this group's tasks there need."""
    out = {}
    by = {g.name: g for g in plan.groups}
    seq = None
    for g in plan.groups:
        for nd in g.needs:
            imp = by.get(nd.implied_by) if nd.implied_by else None
            if imp is None or imp.order >= g.order or nd.src not in by:
                continue
            ind = next((x for x in imp.needs if x.src == nd.src), None)
            if ind is None:
                continue
            seq = seq if seq is not None else plan.tasks_of_cta()
            n_src = by[nd.src].n_cta
            ok = True
            for tasks in seq:
                mine = [u for gn, u in tasks if gn == g.name]
                if not mine:
                    continue
                have = set()
                for gn, u in tasks:
                    if gn == imp.name:
                        lo, hi = need_range(ind, u, n_src)
                        have.update(range(lo, hi))
                for u in mine:
                    lo, hi = need_range(nd, u, n_src)
                    if any(t not in have for t in range(lo, hi)):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                out.setdefault(g.name, []).append(nd.src)
    return {k: tuple(v) for k, v in out.items()}


# ---------------------------------------------------------------- the plan
@dataclass
class Plan:
    groups: list
    placement: Placement
    grid: int
    base: dict  # group -> base CTA
    first_row: dict  # group -> first task row (timeline rows, marks)
    marks: (
        dict  # group -> word offset of its done marks in scratch (None: nobody waits)
    )
    scratch: dict  # give name -> (byte offset, bytes) in scratch
    scratch_bytes: int
    peers: dict  # group -> byte offset of its region in a parity half
    peer_half: int
    params: list  # [(param name, ty, group or None, local name)]
    lds: dict = field(
        default_factory=dict
    )  # sizes (bytes): union, header, carries, groups
    family: str = ""

    def cta_of(self, g: str, u: int) -> int:
        return (self.base[g] + u) % BLOCKS

    def tasks_of_cta(self) -> list:
        """Every CTA's task sequence [(group, u)] in the order it runs them."""
        seq = [[] for _ in range(self.grid)]
        for g in self.groups:
            for u in range(g.n_cta):
                seq[self.cta_of(g.name, u)].append((g.name, u))
        return seq

    def _n(self, name):
        return next((g.n_cta for g in self.groups if g.name == name), 0)

    def summary(self) -> dict:
        return {
            "family": self.family,
            "grid": self.grid,
            "groups": [
                {
                    "name": g.name,
                    "order": g.order,
                    "n_cta": g.n_cta,
                    "base": self.base.get(g.name),
                    "first_row": self.first_row[g.name],
                    "marks": self.marks.get(g.name),
                    "resident": g.resident,
                    "peer_off": self.peers.get(g.name),
                    "stamps": list(g.stamps),
                    "needs": [
                        {
                            "src": n.src,
                            "label": n.label,
                            "poll_wave": n.poll_wave,
                            "tasks": n.tasks if isinstance(n.tasks, str) else "f(u)",
                            "ranges": [
                                list(need_range(n, u, self._n(n.src)))
                                for u in range(g.n_cta)
                            ]
                            if self._n(n.src)
                            else None,
                        }
                        for n in g.needs
                    ],
                }
                for g in self.groups
            ],
            "rows": sum(g.n_cta for g in self.groups),
            "scratch": self.scratch,
            "scratch_bytes": self.scratch_bytes,
            "peer_half": self.peer_half,
            "params": [p[:2] for p in self.params],
            "shared_params": sorted(
                {a.name for g in self.groups for a in g.args if a.shared}
            ),
            "gives": {
                g.name: [
                    {
                        "name": gv.name,
                        "kind": gv.kind,
                        "arg": gv.arg,
                        "readers": list(gv.readers),
                    }
                    for gv in g.gives
                ]
                for g in self.groups
            },
            "lds": self.lds,
        }

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.summary(), sort_keys=True, default=str).encode()
        ).hexdigest()[:12]


RUNTIME_PARAMS = (
    ("epoch", "ptr"),
    ("scratch", "ptr"),
    ("sym", "ptr"),
    ("peers", "ptr"),
    ("rank", "i32"),
    ("tl", "ptr"),
)


def _align(n: int, a: int) -> int:
    return -(-n // a) * a


def lds_bytes(struct) -> int:
    """An @fx.struct class's bytes (FlyDSL's size, with its padding); 0 for None."""
    if struct is None:
        return 0
    from flydsl.compiler.protocol import dsl_size_of

    return int(dsl_size_of(struct))


def peer_table(groups) -> dict:
    """A family's peer regions: group name -> byte offset in a parity half (by order, then
    name), and the half's bytes. Every kernel of the family must use the same table."""
    off, table = 0, {}
    for g in sorted(groups, key=lambda g: (g.order, g.name)):
        if g.peer_bytes:
            table[g.name] = off
            off = _align(off + g.peer_bytes, REGION_ALIGN)
    return table, _align(off, REGION_ALIGN)


def family_keys(key) -> list:
    """The batch-1 builds that share one FamilyState with ``key``'s (the 61 layers' variants)."""
    ks = []
    for ratio in (128, 4):
        for hr in (False, True):
            ks.append(
                dataclasses.replace(
                    key, ratio=ratio, hash_route=hr, first=False, layer=-1
                )
            )
    ks.append(
        dataclasses.replace(key, ratio=128, hash_route=True, first=True, layer=-1)
    )
    return ks


def persist_table(groups) -> tuple:
    """A family's persistent scratch regions: give name -> (byte offset, bytes), from offset 0 of
    scratch, by (order, group, give) over every kernel's groups; and their total bytes."""
    seen, out, off = {}, {}, 0
    for g in sorted(groups, key=lambda g: (g.order, g.name)):
        for gv in g.gives:
            if gv.kind != "persist":
                continue
            if gv.name in seen:
                if seen[gv.name] != (g.name, gv.nbytes):
                    raise ValueError(
                        f"persist give {gv.name}: {seen[gv.name]} and ({g.name}, {gv.nbytes}) in one family"
                    )
                continue
            seen[gv.name] = (g.name, gv.nbytes)
            out[gv.name] = (off, gv.nbytes)
            off = _align(off + gv.nbytes, REGION_ALIGN)
    return out, off


def scratch_table(groups) -> dict:
    """A family's scratch, every word with ONE meaning across all its kernels (a word a kernel polls
    for its tag must never have been another kernel's data -- a stale activation that happens to equal the tag lets
    a reader through early, silently). From the groups of all the family's kernels: persist regions first, then a
    done-mark block a group (any kernel waits on it; its largest task count), then every scratch buffer / mbox
    region (its largest size). Names are the keys: a group / give of the same name shares its block across kernels."""
    allg = sorted(groups, key=lambda g: (g.order, g.name))
    ptab, pbytes = persist_table(allg)
    waited = {n.src for g in allg for n in g.needs}
    n_max = {}
    for g in allg:
        n_max[g.name] = max(n_max.get(g.name, 0), g.n_cta)
    marks, w = {}, _align(pbytes, REGION_ALIGN) // 4
    for g in allg:
        if g.name in waited and g.name not in marks:
            marks[g.name] = w
            w = _align(w + n_max[g.name], MARK_ALIGN)
    sizes = {}
    for g in allg:
        for gv in g.gives:
            if gv.kind in ("buffer", "mbox") and gv.arg is None and gv.nbytes:
                sizes[gv.name] = max(sizes.get(gv.name, 0), gv.nbytes)
    regions, b = dict(ptab), _align(4 * w, REGION_ALIGN)
    for name in sorted(
        sizes,
        key=lambda n: min(
            (g.order, g.name) for g in allg for gv in g.gives if gv.name == n
        ),
    ):
        regions[name] = (b, sizes[name])
        b = _align(b + sizes[name], REGION_ALIGN)
    return {"marks": marks, "regions": regions, "bytes": b, "persist": (ptab, pbytes)}


def family_layout(group_lists) -> dict:
    """The family-wide layout from the groups of all its kernels: {"peer": (table, half), "persist": (table, bytes),
    "scratch": scratch_table(...)} -- every kernel of the family gets the same offsets for the same names."""
    allg = [g for gs in group_lists for g in gs]
    return {
        "peer": peer_table(allg),
        "persist": persist_table(allg),
        "scratch": scratch_table(allg),
    }


def make_plan(
    groups,
    placement: Placement = Placement(),
    family: str = "",
    peer_layout=None,
    sizes=True,
    layout=None,
) -> Plan:
    """Place ``groups`` (any order; sorted by order, stable) and lay out the launch.

    ``peer_layout``: the family's (table, half) from ``peer_table`` over all its kernels'
    groups (default: this kernel's own groups). ``sizes``: measure the LDS structs (needs
    FlyDSL)."""
    gs = sorted(groups, key=lambda g: g.order)
    names = [g.name for g in gs]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"group names repeat: {dup}")
    # optional needs on a group outside the span are dropped (the body's LR.wait on it is then a no-op)
    present = set(names)
    gs = [
        dataclasses.replace(
            g,
            needs=tuple(
                n for n in g.needs if not (n.optional and n.src not in present)
            ),
        )
        if any(n.optional and n.src not in present for n in g.needs)
        else g
        for g in gs
    ]
    base, acc = {}, 0
    for g in gs:
        if isinstance(placement.base, dict) and g.name in placement.base:
            base[g.name] = int(placement.base[g.name]) % BLOCKS
        elif placement.base == "zero":
            base[g.name] = 0
        else:
            base[g.name] = acc % BLOCKS
        acc = base[g.name] + g.n_cta
    grid = BLOCKS
    first_row, acc = {}, 0
    for g in gs:
        first_row[g.name] = acc
        acc += g.n_cta
    waited = {n.src for g in gs for n in g.needs}
    marks, w = {}, 0
    for g in gs:
        if g.name in waited:
            marks[g.name] = w
            w = _align(w + g.n_cta, MARK_ALIGN)
        else:
            marks[g.name] = None
    if layout is not None and peer_layout is None:
        peer_layout = layout["peer"]
    st = layout.get("scratch") if layout is not None else None
    if st is None:
        # no family table given: this kernel's own (a family of one kernel)
        st = scratch_table(gs)
    for g in gs:
        if marks[g.name] is not None:
            if g.name not in st["marks"]:
                raise ValueError(
                    f"marks of {g.name} are not in the family's scratch table (pass the family layout of all its kernels)"
                )
            marks[g.name] = st["marks"][g.name]
    scratch, b = {}, st["bytes"]
    for g in gs:
        for gv in g.gives:
            if (
                gv.kind in ("buffer", "mbox") and gv.arg is None and gv.nbytes
            ) or gv.kind == "persist":
                if gv.name not in st["regions"]:
                    raise ValueError(
                        f"give {gv.name} of {g.name} is not in the family's scratch table"
                    )
                scratch[gv.name] = st["regions"][gv.name]
    table, half = peer_layout if peer_layout is not None else peer_table(gs)
    peers = {g.name: table[g.name] for g in gs if g.peer_bytes and g.name in table}
    params, seen = [], {}
    for name, ty in RUNTIME_PARAMS:
        params.append((name, ty, None, name))
        seen[name] = ty
    for g in gs:
        for a in g.args:
            pname = a.name if a.shared else f"{g.name}_{a.name}"
            if a.shared and pname in seen:
                if seen[pname] != a.ty:
                    raise ValueError(f"shared arg {pname}: {seen[pname]} and {a.ty}")
                continue
            if pname in seen:
                raise ValueError(f"kernel parameter {pname} repeats (group {g.name})")
            seen[pname] = a.ty
            params.append((pname, a.ty, g.name, a.name))
    plan = Plan(
        gs,
        placement,
        grid,
        base,
        first_row,
        marks,
        scratch,
        b,
        peers,
        half,
        params,
        family=family,
    )
    if sizes:
        plan.lds = lds_summary(gs)
    return plan


HEADER_BYTES = 32  # the runtime's LDS words: the epoch slot and a spare


def lds_summary(gs) -> dict:
    per = {g.name: lds_bytes(g.lds) for g in gs}
    carries = {}
    for g in gs:
        for cr in g.carry:
            carries[cr.name] = lds_bytes(cr.lds)
    union = max(per.values()) if per else 0
    total = (
        HEADER_BYTES + sum(_align(v, 16) for v in carries.values()) + _align(union, 16)
    )
    return {
        "groups": per,
        "union": union,
        "carries": carries,
        "header": HEADER_BYTES,
        "total_est": total,
    }


# ---------------------------------------------------------------- the static checks
def check(plan: Plan, family_plans=None) -> list:
    """Every violation of the contract the plan shows (empty: it passes). ``family_plans``:
    the other kernels of the family (HCA / CSA / hash variants): their peer tables must agree."""
    errs = []
    by = {g.name: g for g in plan.groups}
    order = {g.name: g.order for g in plan.groups}
    # 1. every wait points to an earlier segment, a lower task of its own group, or within a
    #    resident group; it names a group of the span
    for g in plan.groups:
        for nd in g.needs:
            if nd.src not in by:
                errs.append(f"{g.name}: needs {nd.src!r}, which is not in this span")
                continue
            src = by[nd.src]
            if not 0 <= nd.poll_wave < WAVES:
                errs.append(f"{g.name}: need on {nd.src}: poll_wave {nd.poll_wave}")
            for u in range(g.n_cta):
                lo, hi = need_range(nd, u, src.n_cta)
                if not (0 <= lo <= hi <= src.n_cta):
                    errs.append(
                        f"{g.name}[{u}]: need on {nd.src} -> [{lo}, {hi}) outside 0..{src.n_cta}"
                    )
                    break
                if hi - lo > need_span(nd, src.n_cta, g.n_cta):
                    errs.append(
                        f"{g.name}[{u}]: need on {nd.src} covers {hi - lo} tasks > its span"
                    )
                    break
                if nd.src == g.name:
                    if not g.resident and hi > u:
                        errs.append(
                            f"{g.name}[{u}]: waits on its own task(s) [{lo}, {hi}) not below u (and the group is not resident)"
                        )
                        break
                elif src.order >= g.order:
                    errs.append(
                        f"{g.name} (order {g.order}): waits on {nd.src} (order {src.order}), not an earlier segment"
                    )
                    break
        if g.resident and g.n_cta > BLOCKS:
            errs.append(
                f"{g.name}: resident with {g.n_cta} tasks > {BLOCKS} CTAs (two tasks on one CTA would wait on each other)"
            )
    # 2. one writer a give; every reader waits on the writer (an mbox is its own wait)
    writers = {}
    for g in plan.groups:
        for gv in g.gives:
            if gv.name in writers:
                errs.append(
                    f"give {gv.name}: written by {writers[gv.name]} and {g.name}"
                )
            writers[gv.name] = g.name
    for g in plan.groups:
        for gv in g.gives:
            for r in gv.readers:
                if r not in by:
                    continue  # read by a later launch: no wait in this one
                if gv.kind == "mbox" or r == g.name:
                    continue
                if not any(nd.src == g.name for nd in by[r].needs):
                    errs.append(
                        f"give {gv.name} of {g.name}: reader {r} has no need on {g.name}"
                    )
    # 3. carries: resident rotation, the reader's task on the writer's task's CTA, writer earlier
    for g in plan.groups:
        for cr in g.carry:
            if cr.writer != g.name:
                errs.append(
                    f"carry {cr.name}: declared by {g.name} but written by {cr.writer}"
                )
            for r in cr.readers:
                if r not in by:
                    errs.append(f"carry {cr.name}: reader {r} not in the span")
                    continue
                if order[r] <= g.order:
                    errs.append(
                        f"carry {cr.name}: reader {r} not after its writer {g.name}"
                    )
                for u in range(by[r].n_cta):
                    w = cr.task_map(u)
                    if not 0 <= w < g.n_cta or plan.cta_of(g.name, w) != plan.cta_of(
                        r, u
                    ):
                        errs.append(
                            f"carry {cr.name}: {r}[{u}] on CTA {plan.cta_of(r, u)}, its writer {g.name}[{w}] elsewhere"
                        )
                        break
    # 4. LDS
    if plan.lds:
        if plan.lds["total_est"] > LDS_LIMIT:
            errs.append(
                f"LDS {plan.lds['total_est']} B > {LDS_LIMIT} (union {plan.lds['union']}, carries {plan.lds['carries']})"
            )
    # 5. arguments
    karg = 0
    for _, ty, _, _ in plan.params:
        size = 8 if ty == "ptr" else 4
        karg = _align(karg, size) + size
    if karg > KARG_LIMIT:
        errs.append(f"kernel arguments {karg} B > {KARG_LIMIT}")
    # 6. stamps: own stamp names unique a group (the rows are structural)
    for g in plan.groups:
        if len(set(g.stamps)) != len(g.stamps):
            errs.append(f"{g.name}: stamp names repeat {g.stamps}")

    # 7. scratch: across the family's kernels a byte has one meaning -- a block named X in one kernel never overlaps
    #    a block of another name in another (a polled tag word must never have held another kernel's data)
    def blocks(p):
        out = [
            (
                f"mark:{g}",
                4 * w,
                4 * (w + next(gg.n_cta for gg in p.groups if gg.name == g)),
            )
            for g, w in p.marks.items()
            if w is not None
        ]
        out += [(f"region:{n}", o, o + nb) for n, (o, nb) in p.scratch.items()]
        return out

    mine = blocks(plan)
    for other in family_plans or ():
        for n1, a1, b1 in mine:
            for n2, a2, b2 in blocks(other):
                if n1 != n2 and a1 < b2 and a2 < b1:
                    errs.append(
                        f"scratch: {n1} [{a1}, {b1}) here overlaps {n2} [{a2}, {b2}) in another kernel of the family "
                        "(build every kernel of a family with the same LA.family_layout)"
                    )
    # 8. peers: the family's kernels place each region at the same offset
    for other in family_plans or ():
        for name, offv in plan.peers.items():
            if name in other.peers and other.peers[name] != offv:
                errs.append(
                    f"peer region {name}: offset {offv} here, {other.peers[name]} in another kernel of the family"
                )
        if other.peer_half != plan.peer_half and plan.peers and other.peers:
            errs.append(
                f"peer half {plan.peer_half} here, {other.peer_half} in another kernel of the family"
            )
    return errs
