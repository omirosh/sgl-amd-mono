# SPDX-License-Identifier: Apache-2.0
"""The span assembler's runtime (contract: ``span_plan.py``).

Device side, the pieces of the stage launches put together once:
- the launch epoch read once a workgroup: thread 0 of each CTA reads it once, device
  coherent, as the CTA's first global load, hands it over in LDS after a barrier
  (``t1/experts.py: launch_epoch``); it moves on by an arrival counter, the last CTA
  to arrive writes epoch + 1 (``t1/experts.py: epoch_arrive``);
- the one hand-off between segments: a task's done mark (its stores drained, a CTA
  barrier, thread 0 stores the launch tag, CM_DEV; ``common/sync.publish``), polled by
  one wave of the consumer with CM_DEV loads under the launch's guard (``_spin``);
- the guard (``common/guard.py``): one scope over the whole launch; every wait a
  group traces lands in it; the runtime records site -> (group, label);
- timeline stamps (a separate build).

Host side: ``FamilyState`` (a family's epoch buffer, scratch, peer buffer, timeline).
"""

from __future__ import annotations

import contextlib
import os
import random

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import guard as _guard
from sgl_amd_mono.common import sync as _sync
from sgl_amd_mono.common.ops import CM_DEV, clock, fresh, rsrc, uniform, wait_vmem

from . import span_plan as LA

traced = flyc.jit
MASK_OOB = _sync.MASK_OOB  # a masked load's buffer size: its skipped loads read nothing


def gptr(addr, ty=None, align=4):
    return fx.inttoptr(
        fx.PointerType.get(ty or T.i32, fx.AddressSpace.Global, align), addr
    )


def gptr64(addr):
    return fx.inttoptr(fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type, addr)


# ---------------------------------------------------------------- trace-time state
class Trace:
    """What the runtime records while one kernel traces: the guard sites' owners."""

    def __init__(self):
        self.waited = {}  # group -> the producer groups its body waited on (trace time)
        self.sites = {}  # site number -> {"group", "label"}
        self.stack = [("runtime", "")]
        self.tl = None  # timeline: {"slot": Int64 slot base, "bid": Int32}

    def owner(self):
        return self.stack[-1]

    @contextlib.contextmanager
    def at(self, group, label=""):
        self.stack.append((group, label))
        try:
            yield
        finally:
            self.stack.pop()


_TRACE: list = []


def current_trace():
    return _TRACE[-1] if _TRACE else None


def fault_spec():
    """The test fault injection of a span launch from ``SGLANG_AMD_MONO_FAULT_INJECT`` (``rank:site[:after]``, as
    ``common.guard.fault_injection`` reads it): (rank, site, after), or None. A span's kernel is one build for
    every rank (the rank is a kernel argument), so the stall is in every rank's kernel and armed on ``rank`` alone,
    once ``after`` launches of the family have run."""
    spec = os.environ.get("SGLANG_AMD_MONO_FAULT_INJECT", "")
    if not spec:
        return None
    r, site, after = (spec.split(":") + ["0", "0"])[:3]
    return (int(r), int(site or 0), int(after or 0))


# a build constant (in the key and the kernel's name): serving never sets it
FAULT = fault_spec()
# word of a family's epoch buffer: the family's first epoch, written by the host of a fault-injection build alone
# (a family's epochs start at a random value; the injected stall counts the family's launches from this one)
FAULT_E0_WORD = 8


class LayerGuard(_guard.Guard):
    """The launch's guard: as ``common.guard.Guard``, and every site it hands out is
    recorded with the group (and wait label) being traced at the time. ``fault_rank`` (with the guard's
    ``fault_site`` / ``fault_after``; ``rank_now``: the launch's rank argument): the injected stall is armed on
    that rank alone, once ``fault_after`` launches of the family have run."""

    def __init__(self, *args, fault_rank=None, rank_now=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._fault_rank, self._rank_now = fault_rank, rank_now

    def armed(self):
        if self._fault_rank is None:
            return super().armed()
        words = rsrc(self.epoch)
        ep = fx.Int32(
            bo.buffer_load(
                words, LA.EPOCH_WORD, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
            )
        )
        e0 = fx.Int32(
            bo.buffer_load(
                words, FAULT_E0_WORD, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
            )
        )
        return ((ep - e0) >= fx.Int32(self.fault_after)) & (
            fx.Int32(self._rank_now) == fx.Int32(self._fault_rank)
        )

    def next_site(self) -> int:
        s = super().next_site()
        tr = current_trace()
        if tr is not None:
            g, lab = tr.owner()
            tr.sites[s] = {"group": g, "label": lab or "in-body"}
        return s


# ---------------------------------------------------------------- epoch and arrival
@traced
def read_epoch_c(tid, epoch, slot):
    """This launch's epoch, the same in every wave of the CTA (``slot``: an LDS word): thread 0
    loads it once, device coherent; a CTA barrier; every wave reads the LDS word."""
    if tid == 0:
        v = fx.Int32(
            bo.buffer_load(
                rsrc(epoch),
                LA.EPOCH_WORD,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        fx.ptr_store(v, slot)
    gpu.barrier()
    return fx.Int32(fx.ptr_load(slot))


@traced
def arrive(tid, epoch, ep, ncta):
    """The launch's last CTA to get here (an agent-scope add) re-arms the counter and moves the
    epoch on; nobody waits on it."""
    if tid == 0:
        old = fx.llvm.atomic_add(
            gptr(epoch + fx.Int64(4 * LA.ARRIVE_WORD)), fx.Int32(1), syncscope="agent"
        )
        if fx.Int32(old) == ncta - 1:
            bo.buffer_store(
                fx.Int32(0), rsrc(epoch), LA.ARRIVE_WORD, cache_modifier=CM_DEV
            )
            # skip the epoch whose even tag (ep << 1) + 2 wraps to 0 (ep = 2**31 - 1 or -1): a
            # mailbox slot nobody has written yet (family scratch starts all zeros) would match that tag. ep + 3
            # keeps the parity alternating launch to launch.
            nxt = ep + 1
            nxt = ((nxt & fx.Int32(0x7FFFFFFF)) == fx.Int32(0x7FFFFFFF)).select(
                ep + 3, nxt
            )
            bo.buffer_store(nxt, rsrc(epoch), LA.EPOCH_WORD, cache_modifier=CM_DEV)


# ---------------------------------------------------------------- the hand-off
@traced
def done_mark(tid, scratch, word, tag):
    """Task done: every wave's stores drained, a CTA barrier, thread 0 stores the tag at mark
    ``word`` (device scope)."""
    wait_vmem()
    gpu.barrier()
    if tid == 0:
        bo.buffer_store(fx.Int32(tag), rsrc(scratch), word, cache_modifier=CM_DEV)


def _mark_loads(scratch, specs, lane):
    """The loads of one poll of the marks ``specs`` = [(base word, lo, hi, chunks)]: lane l reads marks lo + l,
    lo + l + 64, ... below hi; a lane past hi reads nothing (the buffer's range skips it)."""
    ws = []
    for spec in specs:
        base_word, lo, hi, k_loads = spec
        for k in range_constexpr(k_loads):
            i = lo + lane + 64 * k
            off = (i < hi).select(base_word + i, fx.Int32(MASK_OOB // 4))
            ws.append(
                fx.Int32(
                    bo.buffer_load(
                        rsrc(scratch, MASK_OOB),
                        off,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
            )
    return fx.Vector.from_elements(ws, fx.Int32)


def _mark_pending(v, specs, lane, tag):
    bad, e = None, 0
    for spec in specs:
        _base, lo, hi, k_loads = spec
        for k in range_constexpr(k_loads):
            i = lo + lane + 64 * k
            b = (i < hi) & (v[e] != tag)
            bad = b if bad is None else bad | b
            e += 1
    return bad


@traced
def _poll_marks(tid, scratch, specs, tag, pw, first):
    lane = tid % 64
    if tid // 64 == pw:

        def load_all():
            return _mark_loads(scratch, specs, lane)

        def pending(v):
            return _mark_pending(v, specs, lane, tag)

        _ = _sync._spin(load_all, pending, first=first)
    gpu.barrier()


def _optional_dropped(rt, src):
    """Whether ``src`` was an optional need of this group that the plan dropped (not in the span)."""
    return src in rt.get("dropped", ())


@traced
def _poll_marks_all(tid, scratch, specs, tag, first):
    """``_poll_marks`` with every wave polling (``wait_done``: the first poll was issued by every thread)."""
    lane = tid % 64

    def load_all():
        return _mark_loads(scratch, specs, lane)

    def pending(v):
        return _mark_pending(v, specs, lane, tag)

    _ = _sync._spin(load_all, pending, first=first)
    gpu.barrier()


def _need_of(c, src):
    rt = c["rt"]
    for nd in rt["group"].needs:
        if nd.src == src:
            return nd
    raise KeyError(
        f"group {rt['group'].name} declared no need on {src!r} (add it to Group.needs)"
    )


def _resolve(c, src, u):
    rt = c["rt"]
    nd = _need_of(c, src)
    n_src = rt["n"][src]
    lo, hi = LA.need_range(nd, u, n_src)
    span = LA.need_span(nd, n_src, rt["group"].n_cta)
    base = rt["marks"][src]
    if base is None:
        raise RuntimeError(f"{src} publishes no marks (nobody declared a need on it?)")
    return nd, lo, hi, -(-span // 64), base


def _resolve_all(c, srcs, u):
    """[(need, spec)] for one or several producer groups (one poll: one round trip for all of them). A source
    outside the span whose need is optional is skipped (its need was dropped by the plan)."""
    srcs = [srcs] if isinstance(srcs, str) else list(srcs)
    rt = c["rt"]
    srcs = [s_ for s_ in srcs if s_ in rt["n"] or not _optional_dropped(rt, s_)]
    imp = [s_ for s_ in srcs if s_ in rt.get("implied", ())]
    if imp:
        # covered by an earlier group's wait on this CTA (Need.implied_by, checked on the plan): no poll; it
        # still counts as waited for the "every declared need is waited on" check
        tr = current_trace()
        if tr is not None:
            tr.waited.setdefault(rt["group"].name, set()).update(imp)
        srcs = [s_ for s_ in srcs if s_ not in imp]
    out = []
    for src in srcs:
        nd, lo, hi, k, base = _resolve(c, src, u)
        out.append((nd, (base, lo, hi, k)))
    pws = {nd.poll_wave for nd, _ in out}
    if (
        len(pws) > 1
    ):  # (nothing left to poll -- every source dropped or implied -- is fine: the caller keeps the barrier)
        raise ValueError(
            f"one wait on {srcs}: their needs name different poll waves {sorted(pws)}"
        )
    return out


def wait(c, src, u, label=None):
    """Wait until the tasks of ``src`` (a group name, or several: one poll for all) this task needs (its
    ``Need``s) are done; returns after a CTA barrier. Call it where the body needs src's output (after issuing its
    own weight loads, when the polling wave has none in flight; see ``wait_issue``)."""
    if c["rt"].get("alone"):
        return  # a group built alone (the byte-identical check) has no other segment
    got = _resolve_all(c, src, u)
    if not got:
        # every source was an optional need outside the span: no poll, but keep the CTA barrier a wait ends with
        # (a body may rely on it between its LDS writes and reads)
        gpu.barrier()
        return
    tr = current_trace()
    lab = label or "+".join(nd.label or nd.src for nd, _ in got)
    if tr is not None:
        tr.waited.setdefault(c["rt"]["group"].name, set()).update(
            nd.src for nd, _ in got
        )
    _stamp_task(c, 1)
    with (
        tr.at(c["rt"]["group"].name, f"wait {lab}") if tr else contextlib.nullcontext()
    ):
        _poll_marks(
            c["tid"],
            c["scratch"],
            [sp for _, sp in got],
            c["tag"],
            got[0][0].poll_wave,
            None,
        )
    _stamp_task(c, 2)


def wait_issue(c, src, u):
    """The first poll of ``wait(c, src, u)`` issued now (every thread; loads return in issue
    order, so issue it ahead of the weight loads); ``wait_done`` checks it."""
    if c["rt"].get("alone"):
        return None
    got = _resolve_all(c, src, u)
    if not got:
        return (
            "none",
        )  # nothing to poll (optional needs outside the span); wait_done keeps the barrier
    first = _mark_loads(c["scratch"], [sp for _, sp in got], c["tid"] % 64)
    rocdl.sched_barrier(
        0
    )  # keep the poll ahead of the loads the body issues next (they complete in issue order)
    return (src, u, first)


def wait_done(c, h, label=None):
    if h is None:
        return  # built alone: no other segment
    if len(h) == 1:
        gpu.barrier()  # nothing was polled, but the barrier the wait ends with stays
        return
    src, u, first = h
    got = _resolve_all(c, src, u)
    tr = current_trace()
    lab = label or "+".join(nd.label or nd.src for nd, _ in got)
    if tr is not None:
        tr.waited.setdefault(c["rt"]["group"].name, set()).update(
            nd.src for nd, _ in got
        )
    _stamp_task(c, 1)
    with (
        tr.at(c["rt"]["group"].name, f"wait {lab}") if tr else contextlib.nullcontext()
    ):
        # every wave polls (with one polling wave the first poll's result is used only inside that
        # wave's branch, so LLVM sinks those loads below the weight loads issued in between)
        _poll_marks_all(c["tid"], c["scratch"], [sp for _, sp in got], c["tag"], first)
    _stamp_task(c, 2)


def buf(c, name):
    """The scratch address (Int64) of a ``Give(kind="buffer"/"mbox")`` the runtime allocated."""
    off = c["rt"]["scratch"][name][0]
    return c["scratch"] + fx.Int64(off)


# ---------------------------------------------------------------- timeline
def tl_layout(plan) -> dict:
    """Byte offsets in one timeline slot: CTA rows, task rows, site rows."""
    rows = sum(g.n_cta for g in plan.groups)
    cta = 0
    task = cta + plan.grid * LA.TL_CTA_COLS * 8
    site = task + rows * LA.TL_TASK_COLS * 8
    slot = site + plan.grid * LA.TL_SITE_MAX * 16
    slot = -(-slot // 256) * 256
    return {
        "cta": cta,
        "task": task,
        "site": site,
        "slot": slot,
        "rows": rows,
        "ring": LA.TL_RING,
    }


# A stamp's "thread 0" test goes through an opaque copy of tid (``fresh``): two plain ``tid == 0`` branches with a
# group body between them and no barrier are the same condition to LLVM, which then jump-threads them and copies
# the body into both arms (an inline asm counts as one instruction) -- wave 0 runs it twice (lanes 1..63, then
# lane 0 between its stamps) and the task's start stamp lands after the first copy. Seen in a probe's
# ISA; the opaque test makes each stamp's branch unrelated to the next.
@traced
def _tl_store(tid, addr):
    if fresh(tid) == 0:
        fx.generic_store(gptr64(addr), clock())


@traced
def _tl_store_val(tid, addr, val):
    if fresh(tid) == 0:
        fx.generic_store(gptr64(addr), fx.Int64(val))


def _stamp_task(c, col):
    if c.get("tl") is None:
        return
    rt = c["rt"]
    row = rt["first_row"] + c["u"]
    addr = (
        c["tl"]
        + fx.Int64(rt["tl"]["task"])
        + fx.Int64(row * (LA.TL_TASK_COLS * 8) + col * 8)
    )
    _tl_store(c["tid"], addr)


def stamp(c, k):
    """A group's own mark: task-row column k (5, 6 or 7; named in ``Group.stamps``)."""
    assert k in LA.USER_STAMPS, k
    _stamp_task(c, k)


def hw_word():
    """(XCC id << 32) | HW_REG_HW_ID of this wave (CU, SIMD, SE ...)."""
    hw = fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_HW_ID)",
            "=s",
            has_side_effects=True,
        )
    )
    xcc = fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)",
            "=s",
            has_side_effects=True,
        )
    )
    return (fx.Int64(xcc) << 32) | (fx.Int64(hw) & fx.Int64(0xFFFFFFFF))


@traced
def _site_store(tid, addr):
    lead = uniform(tid) == tid
    if lead:
        fx.generic_store(gptr64(addr), clock())


def _spin_tl(orig):
    """``_spin`` with a timeline stamp on entry and exit of its site (timeline builds)."""

    def spin(load_all, pending, guarded=True, first=None, **kw):
        g = _guard.current()
        tr = current_trace()
        if g is None or not guarded or tr is None or tr.tl is None:
            return (
                orig(load_all, pending, guarded, first, **kw)
                if kw
                else orig(load_all, pending, guarded, first)
            )
        site = g._sites + 1
        if site >= LA.TL_SITE_MAX:
            return orig(load_all, pending, guarded, first)
        tid = fx.Int32(fx.thread_idx.x)
        at = (
            tr.tl["slot"]
            + fx.Int64(tr.tl["site"])
            + (fx.Int64(tr.tl["bid"]) * fx.Int64(LA.TL_SITE_MAX) + fx.Int64(site))
            * fx.Int64(16)
        )
        _site_store(tid, at)
        v = orig(load_all, pending, guarded, first)
        _site_store(tid, at + fx.Int64(8))
        return v

    spin.__wrapped_spin__ = orig
    return spin


@contextlib.contextmanager
def timeline_spins():
    """While a timeline build traces: every module's ``_spin`` stamps its site."""
    import sys

    orig = _sync._spin
    wrapped = _spin_tl(orig)
    patched = []
    for name, mod in list(sys.modules.items()):
        if not name.startswith("sgl_amd_mono") or mod is None:
            continue
        if getattr(mod, "_spin", None) is orig:
            mod._spin = wrapped
            patched.append(mod)
    try:
        yield
    finally:
        for mod in patched:
            mod._spin = orig


# ---------------------------------------------------------------- host side
# a family built without a deadline (a kernel test: a server's build hands SGLang's wait deadline on)
DEFAULT_DEADLINE_S = 60.0


def deadline_seconds(deadline_s=None) -> float:
    return DEFAULT_DEADLINE_S if deadline_s is None else float(deadline_s)


def arm_epoch(epoch, e0: int, deadline_s=None):
    """A family's epoch buffer (int32 x EPOCH_WORDS): epoch e0, the deadline, clean error words,
    the arrival counter 0."""
    s = deadline_seconds(deadline_s)
    ticks = _guard.deadline_ticks(s)
    lo = ticks & 0xFFFFFFFF
    epoch.zero_()
    epoch[LA.EPOCH_WORD] = e0
    if FAULT is not None:
        epoch[FAULT_E0_WORD] = e0
    epoch[_guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[_guard.GUARD_DEADLINE + 1] = ticks >> 32
    return s


class FamilyPeers:
    """One rank's peer buffer of a family: two parity halves of ``half`` bytes (the family's
    regions, ``span_plan.peer_table``), the guard's flags at ``2 * half``. Uncached, IPC over
    ``group`` (a gloo group of the TP ranks), never freed (``common/peer.PeerBuffer``)."""

    def __init__(
        self, device, rank: int, tp: int, group, table: dict, half: int, inits: dict
    ):
        import torch
        import torch.distributed as dist

        from sgl_amd_mono.common.peer import PeerBuffer

        self.rank, self.tp, self.group = rank, tp, group
        self.table, self.half, self.inits = table, half, inits
        self.sizes = {}
        self.flags_offset = 2 * half
        self.peer = PeerBuffer(
            2 * half + _guard.FLAG_BYTES, group, rank, tp, torch.device(device)
        )
        self.rearm(barrier=False)
        if tp > 1:
            dist.barrier(group=group)

    @property
    def sym(self) -> int:
        return self.peer.local

    @property
    def peers(self) -> int:
        return self.peer.addresses.data_ptr()

    def rearm(self, barrier=True):
        """Zero the buffer, fill the "sent" regions of both halves with 0xFF (no launch in flight)."""
        import torch
        import torch.distributed as dist

        self.peer.bytes.zero_()
        names = sorted(self.table, key=lambda n: self.table[n])
        ends = [self.table[n] for n in names[1:]] + [self.half]
        for n, end in zip(names, ends):
            if self.inits.get(n, "sent") == "sent":
                for h in range(2):
                    a = h * self.half + self.table[n]
                    self.peer.bytes[a : h * self.half + end].fill_(255)
        torch.cuda.synchronize()
        if barrier and self.tp > 1:
            dist.barrier(group=self.group)


class FamilyState:
    """A family's device state (one a family a device, shared by its kernels: the 61 layers'):
    epoch buffer, scratch (marks + buffers), optional peers, optional timeline ring."""

    def __init__(
        self,
        device,
        plans,
        rank=0,
        tp=1,
        group=None,
        deadline_s=None,
        timeline=False,
        peers=True,
    ):
        import torch
        import torch.distributed as dist

        self.device = torch.device(device)
        self.plans = list(plans)
        self.epoch = torch.zeros(LA.EPOCH_WORDS, dtype=torch.int32, device=self.device)
        e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
        if tp > 1 and group is not None:
            dist.broadcast_object_list(
                e0, src=dist.get_global_rank(group, 0), group=group
            )
        self.e0 = e0[0]
        self.deadline_s = arm_epoch(self.epoch, self.e0, deadline_s)
        nbytes = max(p.scratch_bytes for p in self.plans)
        self.scratch = torch.zeros(
            max(nbytes, 256), dtype=torch.uint8, device=self.device
        )
        self.peer = None
        half = max(p.peer_half for p in self.plans)
        if peers and half:
            table, inits = {}, {}
            for p in self.plans:
                for g in p.groups:
                    if g.peer_bytes:
                        table[g.name] = p.peers[g.name]
                        inits[g.name] = g.peer_init
            self.peer = FamilyPeers(self.device, rank, tp, group, table, half, inits)
        self.peer_table, self.peer_half = (table, half) if (peers and half) else ({}, 0)
        self.rank = rank
        self.tl = None
        if timeline:
            slot = max(tl_layout(p)["slot"] for p in self.plans)
            self.tl_slot = slot
            self.tl = torch.zeros(
                LA.TL_RING * slot // 8, dtype=torch.int64, device=self.device
            )

    def check(self, plan) -> None:
        """Raise if ``plan`` (a kernel about to run on this state) needs more than the state was made for: a larger
        scratch, a peer region the state did not set up (or at another offset), a larger peer half or timeline slot.
        Build every variant of the family first and pass all their plans to the state (a CSA kernel
        attached to a state sized by the HCA plan would write past its scratch)."""
        errs = []
        if plan.scratch_bytes > self.scratch.numel():
            errs.append(
                f"scratch {plan.scratch_bytes} B > the state's {self.scratch.numel()} B"
            )
        for g in plan.groups:
            if g.peer_bytes:
                if self.peer is None:
                    errs.append(
                        f"{g.name} sums across ranks, the state has no peer buffer"
                    )
                elif self.peer_table.get(g.name) != plan.peers[g.name]:
                    errs.append(
                        f"peer region of {g.name}: {plan.peers[g.name]} here, {self.peer_table.get(g.name)} in the state"
                    )
        if plan.peer_half > self.peer_half and any(g.peer_bytes for g in plan.groups):
            errs.append(f"peer half {plan.peer_half} > the state's {self.peer_half}")
        if self.tl is not None and tl_layout(plan)["slot"] > self.tl_slot:
            errs.append(
                f"timeline slot {tl_layout(plan)['slot']} B > the state's {self.tl_slot} B"
            )
        if errs:
            raise ValueError(
                "FamilyState.check: "
                + "; ".join(errs)
                + " (build every variant of the family before making the state)"
            )

    def runtime_args(self) -> dict:
        return {
            "epoch": self.epoch.data_ptr(),
            "scratch": self.scratch.data_ptr(),
            "sym": self.peer.sym if self.peer else 0,
            "peers": self.peer.peers if self.peer else 0,
            "rank": self.rank,
            "tl": self.tl.data_ptr() if self.tl is not None else 0,
        }

    def errors(self) -> list:
        """The guard's error words (3 deadline site + 1, 4 peer, 5 fault)."""
        return [int(x) for x in self.epoch[3:6].tolist()]

    def dump_timeline(self, prefix, builts):
        """A timing session's end: the ring (``<prefix>.r<rank>.npz``) and every kernel's meta
        (``<prefix>.<kernel name>.meta.json``; the report picks a slot's kernel by the id in CTA row column 4).
        Syncs the device."""
        import json as _json

        import numpy as np
        import torch

        if self.tl is None:
            raise RuntimeError(
                "this FamilyState has no timeline (FamilyState(..., timeline=True))"
            )
        torch.cuda.synchronize(self.device)
        np.savez_compressed(
            f"{prefix}.r{self.rank}.npz",
            tl=self.tl.cpu().numpy(),
            slot_bytes=self.tl_slot,
            ring=LA.TL_RING,
            ep_end=int(self.epoch[LA.EPOCH_WORD].item()),
            rank=self.rank,
        )
        if self.rank == 0:
            for b in builts:
                with open(f"{prefix}.{b.name}.meta.json", "w") as f:
                    _json.dump(b.meta(), f, indent=1, default=str)
