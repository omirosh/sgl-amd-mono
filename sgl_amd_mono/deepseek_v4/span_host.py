# SPDX-License-Identifier: Apache-2.0
"""A span's one launch behind the glue's host protocol (``layer_launch.py``):
the template's assembler (``build_span``: the groups the group modules registered for the span, placed
on the resident grid, one epoch, one guard) and its family runtime (``FamilyState``: the epoch
buffer, the scratch, the peer buffer the 61 layers' launches of the family share), with each
group's kernel arguments bound by its module's binder. The calls, as the assembler takes them:
one family state a (span, batch, timeline) and device, made from every variant built for it
(``attach``); each kernel compiled (``compile``: ``compile_only``) on every rank at load, before
any launch (a launch waits on the other ranks in its sums); the launch counts and the guard's
error words checked across the ranks (``verify``) where the glue already syncs.

A binder (``register_binder(group_name, binder)``, by the module that owns the group) says what
its arguments are on SGLang's side::

    binder.outputs(key) -> {boundary name: (arg, shape, torch dtype)}
        # tensors this host allocates once a layer (at prepare) and hands the group as ``arg``;
        # run returns them under the boundary name (layer_launch.SPAN_IO)
    binder.static(key, state, meta) -> {arg: value}
        # once a layer: the weights and tables (``state`` by SGLang's names, layer_state)
    binder.step(key, ins, pools, outs) -> {arg: value}
        # each launch: the step's tensors (``ins`` / ``pools`` as the glue hands them)

``value``: a tensor (its address), an int, or None (0). The runtime's own arguments (epoch,
scratch, sym, peers, rank, tl) come from the family state. An argument nobody binds fails the
launch with its group and name (the glue's first-step check then keeps the layer's own forward).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

# group name -> binder (the group modules register theirs at import)
BINDERS: dict = {}
# (span, batch, timeline) -> the hosts of that family built in this process, in build order
FAMILIES: dict = {}
# (span, batch, timeline, device) -> the family's runtime state
STATES: dict = {}
# id(built) -> built: the kernels compiled ahead of their first launch
COMPILED: dict = {}
# (span, batch, timeline) -> why the family no longer launches (agreed by every rank)
BAD: dict = {}


class AttachRefused(RuntimeError):
    """A host's own refusal at ``attach``, once its family's state stands: this variant
    needs more than the state was made for. Nothing was exchanged with another rank for
    it, so the glue can agree on it across the ranks and leave the host out."""


def register_binder(group_name: str, binder) -> None:
    BINDERS[group_name] = binder


# the layer assembler's modules (each template holds its own copy of them)
ASSEMBLER = ("assembler", "span_plan", "span_runtime")


def register_groups(package: str, modules, registered: list) -> None:
    """Import the group modules of a template (``<package>.<module>``) and call their
    ``register()`` (groups into the assembler's registry, binders here), once;
    ``registered`` keeps their names."""
    import importlib

    if registered:
        return
    for name in modules:
        module = importlib.import_module(f"{package}.{name}")
        register = getattr(module, "register", None)
        if register is not None:
            register()
        registered.append(name)


def group_fits(package: str, registered: list) -> list:
    """The registered group modules' ``fit`` functions, in their order."""
    import importlib

    out = []
    for name in registered:
        fit = getattr(importlib.import_module(f"{package}.{name}"), "fit", None)
        if callable(fit):
            out.append(fit)
    return out


def fitted(layer, LA, fits):
    """``layer.build_span`` over the registry's groups of the span with every module's
    ``fit`` applied to the launch's whole list (for the span's key and each variant of its
    family: the assembler takes the same factories for both)."""

    def build_span(key1, span, timeline=False):
        lo, hi = LA.span_range(span)

        def groups(key):
            gs = LA.groups_for(key, span)
            for fit in fits:
                gs = fit(gs)
            return gs

        return layer.build_span(
            key1, span, timeline=timeline, factories=[(lo, hi, groups)]
        )

    return build_span


def assembler_of(package: str):
    """(assembler, span_plan, span_runtime) of a template."""
    import importlib

    return tuple(importlib.import_module(f"{package}.{m}") for m in ASSEMBLER)


def _value(v) -> int:
    if v is None:
        return 0
    if isinstance(v, torch.Tensor):
        return v.data_ptr()
    return int(v)


def _all_agree(ok: bool, group) -> bool:
    """``ok`` on every rank of ``group`` (a CPU all-reduce of the minimum); ``ok`` alone
    without a process group."""
    import torch.distributed as dist

    if group is None or not dist.is_available() or not dist.is_initialized():
        return ok
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def _capacity(st) -> tuple:
    """(scratch bytes, peer half bytes) a family state has (``FamilyState``: ``scratch``,
    ``peer.half``; no peer buffer: 0); None where the state does not say."""
    scratch = getattr(st, "scratch", None)
    if hasattr(st, "peer"):
        half = getattr(st.peer, "half", 0) if st.peer is not None else 0
    else:
        half = None
    return (scratch.numel() if scratch is not None else None), half


@dataclass
class Handle:
    """A layer's prepared launch: its static arguments by kernel parameter (addresses), its
    output tensors, and every tensor those addresses point at (``held``: a binder's copy,
    such as a norm weight made bf16, lives as long as the launch that reads it, whatever
    the binder keeps; a layer can be prepared for more than one variant)."""

    static: dict = field(default_factory=dict)
    outs: dict = field(default_factory=dict)
    extra_bytes: int = 0
    held: list = field(default_factory=list)
    bound_by: dict = field(
        default_factory=dict
    )  # parameter -> the binding that set it (run checks step's against it)


class SpanHost:
    """One SpanKey's launch (layer_launch.SpanKey): built at construction, attached once a
    process, prepared once a layer, run once a step."""

    def __init__(self, key, *, build_span, LA, LR, binders=None):
        self.key, self.LA, self.LR = key, LA, LR
        self.binders = BINDERS if binders is None else binders
        self.key1 = LA.BuildKey(
            batch=key.batch,
            tokens=key.tokens,
            tp=key.tp,
            ratio=key.ratio,
            hash_route=key.hash_route,
            first=key.first,
        )
        self.span = tuple(key.span)
        try:
            # the family layout (peer and persist regions) comes from every variant of the
            # family (LA.family_keys), the same for all the hosts of it
            self.built = build_span(self.key1, self.span, timeline=key.timeline)
        except LookupError as e:  # no module registered groups for this span
            raise NotImplementedError(str(e)) from None
        plan = self.built.plan
        self.groups = list(plan.groups)
        missing = sorted({g.name for g in self.groups} - set(self.binders))
        if missing:
            raise NotImplementedError(f"no binder for the groups {missing}")
        # (group, its argument) -> the kernel's parameter; a shared argument: by its name
        self.pmap = {(grp, local): pname for pname, _, grp, local in plan.params}
        self.pnames = {p[0] for p in plan.params}
        self.reduces = any(getattr(g, "peer_bytes", 0) for g in self.groups)
        # one family a span and batch (and timeline build): a template lays the family's
        # regions out for its own variants, and no two families share a state
        self.family = (self.span, int(key.batch), bool(key.timeline))
        FAMILIES.setdefault(self.family, []).append(self)
        self.state = None

    # the protocol ------------------------------------------------------------------
    def attach(self, *, tp_rank, tp_size, group, device, deadline_s):
        """The family's runtime, once a process and device for all its hosts (every
        variant built so far sizes its scratch and peer regions); collectives (the
        epoch's seed, the peer buffer's exchange) run the first time, in the same order
        on every rank: a rank that fails inside them leaves the others waiting, and
        ends the server's start (fail-stop). Then this host's own check of the state
        it found, which raises ``AttachRefused``: no collective is behind it."""
        k = self.family + (str(device),)
        if k not in STATES:
            plans = [h.built.plan for h in FAMILIES[self.family]]
            STATES[k] = self.LR.FamilyState(
                device,
                plans,
                rank=tp_rank,
                tp=tp_size,
                group=group,
                deadline_s=deadline_s,
                timeline=bool(self.key.timeline),
            )
        st = STATES[k]
        # a family's state is sized by the variants built before its first attach: a
        # variant built later may need more (its own marks and buffers) than it has
        plan = self.built.plan
        check = getattr(st, "check", None)
        if check is not None:  # FamilyState.check (also the peer regions' offsets)
            try:
                check(plan)
            except ValueError as e:
                raise AttachRefused(
                    f"{self.built.name}: {e}: build every variant of the family "
                    "before the first attach"
                ) from None
        scratch, half = _capacity(st)
        for what, need, have in (
            ("scratch", getattr(plan, "scratch_bytes", 0), scratch),
            ("peer half", getattr(plan, "peer_half", 0), half),
        ):
            if have is not None and int(need or 0) > int(have):
                raise AttachRefused(
                    f"{self.built.name}: the family's {what} is {int(have)} B, this "
                    f"variant needs {int(need)} B: build every variant of the family "
                    "before the first attach"
                )
        self.state = st

    def compile(self):
        """The kernel compiled without a launch (once a kernel), at load on every rank:
        no rank compiles while the others wait on it inside a launch's sums."""
        compile_only = getattr(self.built, "compile_only", None)
        if compile_only is not None and id(self.built) not in COMPILED:
            compile_only()
            COMPILED[id(self.built)] = self.built

    def _param(self, grp: str, local: str) -> str:
        p = self.pmap.get((grp, local))
        if p is None and local in self.pnames:
            return local  # a shared argument
        if p is None:
            raise KeyError(
                f"{self.built.name}: group {grp} binds {local}, which is not its argument"
            )
        return p

    def _bind(self, values, by, param, value, who):
        """``values[param] = value``; a parameter (a shared one: several groups name it) already bound to another
        value by another binding is an error naming both -- one dict update would let the later group win
        silently (a binder's None over another group's table)."""
        old = values.get(param)
        if param in by and old != value:
            raise ValueError(
                f"{self.built.name}: {param} bound twice with different values ({by[param]}: {old:#x}, "
                f"{who}: {value:#x})"
            )
        values[param] = value
        by[param] = who

    def prepare(self, state, meta):
        h = Handle()
        dev = next(
            (t.device for t in state.values() if isinstance(t, torch.Tensor)),
            torch.device("cpu"),
        )
        by = {}
        for g in self.groups:
            b = self.binders[g.name]
            for name, (local, shape, dtype) in (
                getattr(b, "outputs", lambda key: {})(self.key) or {}
            ).items():
                t = torch.empty(shape, dtype=dtype, device=dev)
                h.outs[name] = t
                self._bind(
                    h.static,
                    by,
                    self._param(g.name, local),
                    _value(t),
                    f"{g.name} output {name}",
                )
            for local, v in (b.static(self.key, state, meta) or {}).items():
                self._bind(
                    h.static,
                    by,
                    self._param(g.name, local),
                    _value(v),
                    f"{g.name} static {local}",
                )
                if isinstance(v, torch.Tensor):
                    h.held.append(v)
            h.extra_bytes += int(getattr(b, "extra_bytes", 0) or 0)
        h.bound_by = by
        return h

    def drop(self) -> None:
        """Leave the family before its first attach (the glue drops a host another rank
        did not build: the family's state is then sized alike on every rank). After the
        attach (a compile that failed somewhere) the state stands as every rank made it."""
        if self.state is not None:
            return
        hosts = FAMILIES.get(self.family, [])
        if self in hosts:
            hosts.remove(self)

    def bad(self) -> str | None:
        """Why the family no longer launches (a failed ``verify``), or None."""
        return BAD.get(self.family)

    def run(self, preset, handle, ins, pools):
        if self.state is None:
            raise RuntimeError(f"{self.built.name}: run before attach")
        why = self.bad()
        if why is not None:
            raise RuntimeError(f"{self.built.name}: the family is off ({why})")
        values = dict(self.state.runtime_args())
        values.update(handle.static)
        by = dict(getattr(handle, "bound_by", {}))
        for g in self.groups:
            for local, v in (
                self.binders[g.name].step(self.key, ins, pools, handle.outs) or {}
            ).items():
                self._bind(
                    values,
                    by,
                    self._param(g.name, local),
                    _value(v),
                    f"{g.name} step {local}",
                )
        missing = [p for p in self.built.params if p not in values]
        if missing:
            owners = {pname: grp for pname, _, grp, _ in self.built.plan.params}
            raise KeyError(
                f"{self.built.name}: nothing binds "
                + ", ".join(f"{owners.get(p, '?')}.{p}" for p in missing)
            )
        stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        self.built(values, stream=stream)
        return dict(handle.outs)

    def errors(self) -> list[str]:
        """The family's guard error words that are set, described (``span_runtime``:
        word 3 = 1 + the site of a wait that ran out of time, 4 = a peer's flag, 5 = a
        fault; a site is named by the kernels of the family that have it). It reads the
        device."""
        if self.state is None:
            return []

        def sites(site):
            return sorted(
                {
                    f"{h.built.name}: {s.get('group', '?')} {s.get('label', '')}".rstrip()
                    for h in FAMILIES.get(self.family, [self])
                    for s in [getattr(h.built, "sites", {}).get(site)]
                    if s
                }
            )

        return describe_errors(self.state.errors(), sites)

    def verify(self, group) -> list[str]:
        """The family's launches so far, checked on every rank of ``group`` (collective:
        every rank calls it at the same point, in the same order; it reads the device):
        the same launch count on every rank (the epoch words, stages/rank_epoch_check) and
        no guard error word set. [] when all is well; otherwise the reasons, and the
        family is off on every rank from here on (its launches would pair one apart)."""
        if self.state is None:
            return []
        label = f"{self.span[0]}..{self.span[1]} b{self.key.batch}"
        return check_family(self.family, label, self.state.epoch, self.errors, group)


def describe_errors(words, sites=lambda site: []) -> list[str]:
    """A family's guard error words [3, 4, 5] that are set, described: 3 = 1 + the site of a
    wait that ran out of time (``sites(site)``: what has it), 4 = a peer's flag, 5 = a fault."""
    out = []
    for i, w in enumerate(list(words)[:3]):
        if not w:
            continue
        if i == 0:
            at = sites(w - 1)
            out.append(
                f"a wait ran out of time at site {w - 1}"
                + (f" ({'; '.join(at)})" if at else "")
            )
        elif i == 1:
            out.append(f"a peer flagged an error (word {w})")
        else:
            out.append(f"a fault (word {w})")
    return out


def check_family(family, label: str, epoch, errors, group) -> list[str]:
    """A family runtime's launches so far, checked on every rank of ``group`` (collective):
    the same launch count (``epoch``'s word 0 on every rank: stages/rank_epoch_check) and no
    error word set on any rank (``errors()``: this rank's, described). [] when all is
    well; otherwise the reasons, and ``family`` is off on every rank (``BAD``)."""
    if family in BAD:
        return [BAD[family]]
    reasons = []
    import torch.distributed as dist

    if group is not None and dist.is_available() and dist.is_initialized():
        from sgl_amd_mono.deepseek_v4.gfx950.stages import rank_epoch_check as XC

        reasons += XC.check({label: epoch}, group)
    reasons += [f"this rank: {e}" for e in errors()]
    if not _all_agree(not reasons, group):
        if not reasons:
            reasons = ["another rank's launches of the family failed"]
        BAD[family] = "; ".join(reasons)[:500]
    return reasons if family in BAD else []


def dump_timelines(prefix: str) -> list[str]:
    """Every timeline family's ring and its kernels' meta (through
    ``FamilyState.dump_timeline``), as ``<prefix>.<span>_b<batch>.r<rank>.npz`` and
    ``...<kernel>.meta.json``; the families' labels. It syncs the device."""
    out = []
    for k, st in sorted(STATES.items(), key=lambda kv: str(kv[0])):
        family = k[:-1]  # (span, batch, timeline), then the device
        span, batch, timeline = family
        if not timeline or getattr(st, "tl", None) is None:
            continue
        label = f"span{span[0]}_{span[1]}_b{batch}"
        builts = [h.built for h in FAMILIES.get(family, [])]
        st.dump_timeline(f"{prefix}.{label}", builts)
        out.append(label)
    return out


def reset() -> None:
    """Forget the hosts and family states of this process (tests)."""
    FAMILIES.clear()
    STATES.clear()
    COMPILED.clear()
    BAD.clear()
