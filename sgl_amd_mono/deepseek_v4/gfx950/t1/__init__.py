# SPDX-License-Identifier: Apache-2.0
"""The t1 template (see entry): build(key) returns the layer's launches.

t1 serves batch 1: one request's ``tokens`` (7) rows. The stages built so far:

- ``ffn_experts``: given the 7 rows and the top-k ids / weights SGLang hands
  ``aiter.fused_moe``, this rank's partial sum of the routed experts and the
  fused shared expert (``experts.py``): ``run(handle, x, topk_ids, topk_weights, out)``.
- ``ffn_route`` + ``ffn_experts``: the router too (its stages in the first launch),
  from the layer's rows and token ids: ``run_ffn(handle, x, input_ids, out)``. ``out``
  is the MoE module's output before the TP all-reduce, a hash layer's
  routed_scaling_factor included (stock's forward applies it after the experts).
- ``+ ffn_reduce``: the TP8 sum too (the sentinel stages in the down launch's tail):
  ``run_ffn`` then hands out the sum over the ranks. Needs ``attach`` first.
"""

from __future__ import annotations

import torch

from . import experts as ex

_EX = {ex.ROWS: ex}


def experts_for(rows: int):
    """The experts module built for ``rows`` (7: ``experts``; 6, the draft's: ``experts_6rows``)."""
    m = _EX.get(rows)
    if m is None and rows == 6:
        from . import experts_6rows as m

        _EX[6] = m
    if m is None:
        raise NotImplementedError(
            f"t1 builds the experts for 7 and for 6 rows, got {rows}"
        )
    return m


# the names of a layer's MoE tensors in SGLang's FusedMoE (suffixes of the state keys)
W13 = "w13_weight"
W13_S = "w13_weight_scale_inv"
W2 = "w2_weight"
W2_S = "w2_weight_scale_inv"
GATE_W = "gate.weight"
GATE_BIAS = "gate.e_score_correction_bias"
TID2EID = "tid2eid"


def _find(state: dict, suffix: str) -> torch.Tensor:
    hits = [k for k in state if k == suffix or k.endswith("." + suffix)]
    if len(hits) != 1:
        raise KeyError(f"t1: want one state tensor named *{suffix}, found {hits}")
    return state[hits[0]]


class Handle:
    """One layer's tensors as the t1 launches read them (SGLang's own, no copies)."""

    extra_bytes = 0

    def __init__(
        self, w13, w13_s, w2, w2_s, gate_w=None, bias=None, tid2eid=None, rug=None
    ):
        self.w13, self.w13_s, self.w2, self.w2_s = w13, w13_s, w2, w2_s
        self.gate_w, self.bias, self.tid2eid, self.rug = gate_w, bias, tid2eid, rug


# the 8-rank sum's state a device, shared by every t1 layer object of the process: one
# peer buffer (``SentinelPeers``) and one launch epoch, so the parity halves of the
# buffer alternate strictly over all the down + sum launches (the sentinel protocol's rule)
_AR_STATE: dict = {}
SCALE = 2.5  # V4-Pro's routed_scaling_factor (checked against the layer's meta)
# the up / gate and down bodies of ``experts.py`` a launch runs: bf16 intermediates
VARIANT = 15


class _ArState:
    def __init__(self, device, rank, tp, group, deadline_s, smax=9):
        import random

        import torch.distributed as dist

        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.epoch import EPOCH_MARKS
        from sgl_amd_mono.common.plan import BLOCKS

        from ..stages import allreduce as A

        self.rank = rank
        self.sp = A.SentinelPeers(
            device, rank, tp, group, smax=smax
        )  # the row counts of a class
        self.epoch = torch.zeros(
            -(-(EPOCH_MARKS + BLOCKS) // 64) * 64, dtype=torch.int32, device=device
        )
        # the same first epoch on every rank (the halves' parity must agree)
        e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
        if tp > 1:
            dist.broadcast_object_list(
                e0, src=dist.get_global_rank(group, 0), group=group
            )
        self.epoch[0] = e0[0]
        ticks = guard.deadline_ticks(deadline_s)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.geometry = (self.sp.half, self.sp.sent_off, self.sp.flags_offset, smax)


class T1Layer:
    """The t1 build of a layer: ``prepare`` once a layer, ``run`` once a step (graph safe)."""

    def __init__(self, key):
        self.ex = experts_for(key.rows)
        unknown = set(key.stages) - {"ffn_experts", "ffn_route", "ffn_reduce"}
        if unknown or "ffn_experts" not in key.stages:
            raise NotImplementedError(
                f"t1: stages {sorted(key.stages)} are not built yet"
            )
        if "ffn_reduce" in key.stages and "ffn_route" not in key.stages:
            raise NotImplementedError("t1: ffn_reduce is built with ffn_route only")
        self.key = key
        self.route = "ffn_route" in key.stages
        self.reduce = "ffn_reduce" in key.stages
        self._ar = None  # the device's _ArState once attached
        self._built_on = None  # the peer buffer's geometry ``precompile`` built on
        self._down2 = {}  # (post scale, ar geometry) -> the down launch
        self._rug = {}  # (hash, bias bf16) -> (router + ug launch, its mailbox layout)
        self._ug, self._down = self.ex.build(VARIANT, False)
        self._scratch = {}

    def _scratch_for(self, device):
        s = self._scratch.get(device)
        if s is None:
            s = (
                # the intermediate between the two launches (bf16)
                torch.zeros(
                    max(self.ex.MID_BYTES, self.ex.MIDB_BYTES),
                    dtype=torch.uint8,
                    device=device,
                ),
                # its codes (and the room a build with stamps would write them in)
                torch.zeros(
                    self.ex.MIDS_BYTES // 4 + 3 * self.ex.PROF_WORDS,
                    dtype=torch.int32,
                    device=device,
                ),
            )
            self._scratch[device] = s
        return s

    def _route_scratch(self, device, layout):
        key = ("route", device)
        r = self._scratch.get(key)
        if r is None:
            from sgl_amd_mono.common import guard
            from sgl_amd_mono.common.epoch import EPOCH_MARKS
            from sgl_amd_mono.common.plan import BLOCKS

            n = max(o + b for o, b in layout.values())
            epoch = torch.zeros(
                -(-(EPOCH_MARKS + BLOCKS) // 64) * 64, dtype=torch.int32, device=device
            )
            ticks = guard.deadline_ticks(10.0)
            lo = ticks & 0xFFFFFFFF
            epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
            epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
            r = {
                "mb": torch.zeros(
                    n, dtype=torch.uint8, device=device
                ),  # the router's mailbox
                "epoch": epoch,
                "ids": torch.zeros(
                    self.ex.ROWS, self.ex.TOPK, dtype=torch.int32, device=device
                ),
                "wts": torch.zeros(
                    self.ex.ROWS, self.ex.TOPK, dtype=torch.float32, device=device
                ),
                "zero": torch.zeros(64, dtype=torch.int32, device=device),
            }
            self._scratch[key] = r
        return r

    def prepare(self, state: dict, meta: dict) -> Handle:
        w13, w13_s = _find(state, W13), _find(state, W13_S)
        w2, w2_s = _find(state, W2), _find(state, W2_S)
        e, h, i = self.ex.EXPERTS, self.ex.HIDDEN, self.ex.INTER
        want = {
            "w13": (w13, 2 * i * h // 2),
            "w13_s": (w13_s, 2 * i * h // 32),
            "w2": (w2, h * i // 2),
            "w2_s": (w2_s, h * self.ex.W2S_COLS),
        }
        for name, (t, per_expert) in want.items():
            nbytes = t.numel() * t.element_size()
            if not t.is_contiguous() or nbytes != e * per_expert or not t.is_cuda:
                raise RuntimeError(
                    f"t1 {name}: {tuple(t.shape)} {t.dtype} {nbytes} B, want {e} x {per_expert} B contiguous"
                )
        self._scratch_for(w13.device)
        if not self.route:
            return Handle(w13, w13_s, w2, w2_s)
        gate_w = _find(state, GATE_W)
        hits = [k for k in state if k == GATE_BIAS or k.endswith("." + GATE_BIAS)]
        bias = state[hits[0]].contiguous() if hits else None  # hash layers have none
        if bias is None and not self.key.hash_route:
            raise KeyError(
                "t1: a top-k layer needs gate.e_score_correction_bias in the state"
            )
        hits = [k for k in state if k.endswith(TID2EID)]
        tid2eid = state[hits[0]] if hits else None
        if self.key.hash_route and tid2eid is None:
            raise KeyError("t1: a hash layer needs topk.tid2eid in the state")
        copied = 0
        if tid2eid is not None and (
            tid2eid.dtype != torch.int32 or not tid2eid.is_contiguous()
        ):
            tid2eid = tid2eid.to(
                torch.int32
            ).contiguous()  # one-time copy (counted below)
            copied = tid2eid.numel() * 4
        rk = (
            bool(self.key.hash_route),
            bias is not None and bias.dtype == torch.bfloat16,
        )
        if rk not in self._rug:
            self._rug[rk] = self._build_rug(*rk)
        h = Handle(
            w13, w13_s, w2, w2_s, gate_w.contiguous(), bias, tid2eid, self._rug[rk]
        )
        h.extra_bytes = copied
        # stock's forward scales a hash layer's experts output by routed_scaling_factor
        # (its top-k leaves the factor out); run_ffn stands for the whole MoE, so it does too
        scale = float((meta.get("moe") or {}).get("routed_scaling_factor", SCALE))
        h.post_scale = scale if self.key.hash_route else None
        h.down = self._down_for(h.post_scale)
        return h

    def _build_rug(self, hash_route: bool, bias_bf16: bool):
        """The router + up / gate launch of a route and a bias dtype (int64 token ids)."""
        return self.ex.build_rug(hash_route, bias_bf16, True, False, VARIANT == 15)

    def _down_for(self, post_scale):
        if self.reduce and self._ar is None:
            raise RuntimeError(
                "t1: a build with ffn_reduce needs attach(...) before prepare"
            )
        geo = self._ar.geometry if self.reduce else None
        k = (post_scale, geo)
        if k not in self._down2:
            self._down2[k] = self.ex.build_down2(post_scale, geo, False, VARIANT == 15)
        return self._down2[k]

    def _smax(self) -> int:
        """The device's peer buffer's row class (up to 9 rows: 7 / 6; up to 16: 14)."""
        return 9 if self.ex.ROWS <= 9 else 16

    def _compile_routers(self) -> None:
        """The router launches, compiled (the bias dtype is known at prepare: both are
        built)."""
        from sgl_amd_mono.common.precompile import compile_only

        hr = bool(self.key.hash_route)
        for bb in (False,) if hr else (False, True):
            if (hr, bb) not in self._rug:
                self._rug[hr, bb] = self._build_rug(hr, bb)
            compile_only(self._rug[hr, bb][0])

    def precompile(self, tp_size) -> None:
        """With ``ffn_reduce``: every launch of the first step built and compiled by this
        rank alone -- no collective, no peer buffer. The down + sum launch is built on the
        geometry the device's peer buffer will have, which the row class and the TP size
        give (``allreduce.sentinel_layout``); ``attach`` then makes the buffer, holds its
        geometry to this one and compiles nothing. For a caller whose ranks vote on what
        each did alone: called before that vote, a rank whose compile fails has exchanged
        nothing."""
        if not self.reduce:
            return
        if tp_size != 8:
            raise NotImplementedError(f"t1: ffn_reduce is built for TP8, got {tp_size}")
        from sgl_amd_mono.common.precompile import compile_only

        from ..stages import allreduce as A

        smax = self._smax()
        geo = (*A.sentinel_layout(smax, tp_size), smax)
        k = (SCALE if self.key.hash_route else None, geo)
        if k not in self._down2:
            self._down2[k] = self.ex.build_down2(k[0], geo, False, VARIANT == 15)
        compile_only(self._down2[k])
        self._compile_routers()
        self._built_on = geo

    def attach(self, tp_rank, tp_size, group, device, deadline_s=20.0):
        """Once an object, in the same order on every rank (the glue's hook): with
        ``ffn_reduce``, the device's peer buffer (made by the first object, collective over
        ``group``, a CPU / gloo group of the TP ranks). After ``precompile`` nothing is
        compiled here: the buffer's geometry is held to the one the launches were built
        on. Without it the down + sum launch and the router launches are compiled here,
        before any rank's first launch waits on its peers."""
        if not self.reduce:
            return
        import torch.distributed as dist

        if tp_size != 8:
            raise NotImplementedError(f"t1: ffn_reduce is built for TP8, got {tp_size}")
        device = torch.device(device)
        # one peer buffer + epoch a device and row class
        smax = self._smax()
        st = _AR_STATE.get((device, smax))
        if st is None:
            st = _AR_STATE[device, smax] = _ArState(
                device, tp_rank, tp_size, group, deadline_s, smax
            )
        self._ar = st
        if self._built_on is None:
            from sgl_amd_mono.common.precompile import compile_only

            # every launch of the first step compiled before any rank's down waits on a
            # peer
            compile_only(self._down_for(SCALE if self.key.hash_route else None))
            self._compile_routers()
        elif st.geometry != self._built_on:
            raise RuntimeError(
                f"t1: the peer buffer's geometry {st.geometry} is not the one the "
                f"launches were compiled on, {self._built_on}"
            )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def run_ffn(self, h: Handle, x, input_ids, out) -> None:
        """The router and the experts from the layer's rows (``ffn_route``): two launches,
        router + ug, then down (which reads the route the first wrote)."""
        if not self.route:
            raise RuntimeError("t1: run_ffn needs a build with the ffn_route stage")
        if (
            tuple(x.shape) != (self.ex.ROWS, self.ex.HIDDEN)
            or x.dtype != torch.bfloat16
        ):
            raise ValueError(f"t1: x {tuple(x.shape)} {x.dtype}")
        if not out.is_contiguous():
            raise ValueError("t1: run_ffn needs a contiguous out")
        x = x.contiguous()
        if input_ids is not None and input_ids.dtype != torch.int64:
            input_ids = input_ids.to(torch.int64)
        launch, layout = h.rug
        mid, mids = self._scratch_for(x.device)
        r = self._route_scratch(x.device, layout)
        z = r["zero"].data_ptr()
        stream = torch.cuda.current_stream()
        launch(
            x.data_ptr(),
            h.gate_w.data_ptr(),
            h.bias.data_ptr() if h.bias is not None else z,
            h.tid2eid.data_ptr() if h.tid2eid is not None else z,
            input_ids.contiguous().data_ptr() if input_ids is not None else z,
            r["ids"].data_ptr(),
            r["wts"].data_ptr(),
            h.w13.data_ptr(),
            h.w13_s.data_ptr(),
            mid.data_ptr(),
            mids.data_ptr(),
            r["mb"].data_ptr(),
            r["epoch"].data_ptr(),
            stream=stream,
        )
        ar = self._ar
        h.down(
            r["ids"].data_ptr(),
            r["wts"].data_ptr(),
            h.w2.data_ptr(),
            h.w2_s.data_ptr(),
            mid.data_ptr(),
            mids.data_ptr(),
            out.data_ptr(),
            ar.sp.sym if self.reduce else 0,
            ar.sp.peers if self.reduce else 0,
            ar.rank if self.reduce else 0,
            ar.epoch.data_ptr() if self.reduce else 0,
            stream=stream,
        )

    def last_route(self, device):
        """The ids / weights the last ``run_ffn`` routed (tests)."""
        r = self._scratch.get(("route", device))
        return (r["ids"], r["wts"]) if r is not None else None

    def run(self, h: Handle, x, topk_ids, topk_weights, out) -> None:
        if self.reduce:
            raise RuntimeError("t1: a build with ffn_reduce runs run_ffn only")
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.to(torch.int32)
        if topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.to(torch.float32)
        ids, wts = topk_ids.contiguous(), topk_weights.contiguous()
        if tuple(x.shape) != (self.ex.ROWS, self.ex.HIDDEN) or tuple(ids.shape) != (
            self.ex.ROWS,
            self.ex.TOPK,
        ):
            raise ValueError(f"t1: x {tuple(x.shape)}, topk {tuple(ids.shape)}")
        if x.dtype != torch.bfloat16:
            raise TypeError(f"t1: x must be bf16, got {x.dtype}")
        x = x.contiguous()
        if not out.is_contiguous():
            # strided out (not SGLang's case): run into a dense buffer, then copy
            dense = torch.empty_like(out, memory_format=torch.contiguous_format)
            self.run(h, x, ids, wts, dense)
            out.copy_(dense)
            return
        mid, mids = self._scratch_for(x.device)
        stream = torch.cuda.current_stream()
        self._ug(
            x.data_ptr(),
            ids.data_ptr(),
            h.w13.data_ptr(),
            h.w13_s.data_ptr(),
            mid.data_ptr(),
            mids.data_ptr(),
            stream=stream,
        )
        self._down(
            ids.data_ptr(),
            wts.data_ptr(),
            h.w2.data_ptr(),
            h.w2_s.data_ptr(),
            mid.data_ptr(),
            mids.data_ptr(),
            out.data_ptr(),
            stream=stream,
        )


def build(key):
    return T1Layer(key)
