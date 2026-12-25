# SPDX-License-Identifier: Apache-2.0
"""The host side of ``attn_comp`` (the launches are in ``attn_comp.py``): the stage object.

    obj = build(key)                                # attn_comp.build; key: batch, tokens, ratio (+ switches)
    handle = obj.prepare(state, meta)               # once a layer, before graph capture; outputs allocated here
    outs = obj.run("attn_comp", handle, ins, pools)

Build switches (key entry / attribute, else the default of the caller: the glue's ``build`` = configuration A,
the UT adapter's = the bare GEMM):
  state   write the step's compress-state rows (stock: compress_forward's write kernel)
  q4      CSA: 5c, the indexer query's RoPE + Hadamard + FP4 (stock: aiter_q_indexer_fp4)
  comp    the attention compressor's block ends (stock: compress_forward + compress_norm_rope_store)
  icomp   CSA, with comp: the indexer compressor's block ends (its compress_forward + FP4 K write)
  opts    ``attn_comp.CompConfig.opts``: "shuf" (a pre-shuffled weight copy made in prepare, HCA 14.7 MB / CSA
          37.6 MB a layer), on by default
``obj.covers`` names the stock call sites a build replaces; ``extra_bytes`` the weight copy a layer.

ins: ``A.x`` [S, 7168] bf16; ``plan_w.c{r}`` [S, 8] u8 (state); ``idx.q`` [S, 8192] bf16 and ``positions`` [S]
int64 (q4); ``plan_c.c{r}`` [S, 16] u8 and ``out_loc.c{r}`` [S] int64 (comp); ``idx.k_pos`` / ``idx.k_slot``
[S] int64 = the backend's FP4 K-write metadata (icomp). Entries a UT case carries are looked up in it when
missing (``ins["case"]``). pools: ``pool:attn_state`` [-1, 1024 | 2048] f32 (+ CSA ``pool:indexer_state``
[-1, 512]), ``pool:unified_kv`` / ``pool:unified_kv_rope`` (comp), ``pool:index_k_payload`` /
``pool:index_k_scale`` (icomp).
"""

import weakref

import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp as AC

W0 = "self_attn.compressor.wkv_gate.weight"
W1 = "self_attn.indexer.compressor.wkv_gate.weight"
W2 = "self_attn.indexer.weights_proj.weight"


class CompRunner:
    """Host side shared by every build in the process: the epoch / guard words, the stamps, the scratch."""

    def __init__(self, device, deadline_s: float = 5.0):
        self.device = torch.device(device)
        self.epoch = torch.zeros(AC.EPOCH_WORDS, dtype=torch.int32, device=self.device)
        ticks = guard.deadline_ticks(deadline_s)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.stamps = torch.zeros(
            AC.NREC * AC.BLOCKS * 8, dtype=torch.int32, device=self.device
        )
        self._scratch = None
        self._k = {}
        self.zero = torch.zeros(64, dtype=torch.int32, device=self.device)

    def kernel(self, cfg):
        if cfg not in self._k:
            self._k[cfg] = AC.build_comp(cfg)
        return self._k[cfg]

    def scratch(self, nbytes):
        if self._scratch is None or self._scratch.numel() < nbytes:
            # sized once for the largest build (S = 32, CSA); never reallocated under a graph
            nbytes = max(nbytes, AC.scratch_bytes(AC.CompConfig(rows=32, ratio=4)))
            self._scratch = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
        return self._scratch

    def error_words(self):
        return [int(v) for v in self.epoch[: guard.GUARD_WORDS].tolist()]

    def phases_us(self, last_n=16):
        """Median over the last launches: (mark1 = waves summed in LDS, mark2 = partials published, end), max over CTAs, us after the first CTA start."""
        ep = int(self.epoch[0].item())
        st = self.stamps.view(AC.NREC, AC.BLOCKS, 8).to(torch.int64).cpu()
        ts = [
            (st[..., 2 * k] & 0xFFFFFFFF) | (st[..., 2 * k + 1] << 32) for k in range(4)
        ]
        rows = []
        for e in range(max(0, ep - min(last_n, AC.NREC)), ep):
            i = e % AC.NREC
            base = ts[0][i].min()
            row = []
            for k in (1, 2, 3):
                v = (ts[k][i] - base).double() * 1e6 / guard.CLOCK_HZ
                row += [v.min().item(), v.median().item(), v.max().item()]
            rows.append(row)
        if not rows:
            return None
        m = torch.tensor(rows).median(dim=0).values.tolist()
        return {
            n: [round(x, 2) for x in m[3 * k : 3 * k + 3]]
            for k, n in enumerate(("lds_sum", "published", "end"))
        }


_RUNNER = {}


def runner(dev, deadline_s: float = 5.0):
    key = str(dev)
    if key not in _RUNNER:
        _RUNNER[key] = CompRunner(dev, deadline_s)
    return _RUNNER[key]


def _case_attn_call(ins, op):
    """The attention compressor's (head_dim 512) stock call ``op`` in a UT case (``ins["case"]``)."""
    c = ins.get("case")
    if c is None:
        return None
    for n in range(4):
        ev = c.event(op, n, ins.get("resolve"))
        if ev is None:
            return None
        kw = ev["kwargs"]
        if op == "compress_forward" and int(kw.get("head_dim", 0)) != 512:
            continue
        if op == "compress_norm_rope_store" and kw.get("use_fp4"):
            continue
        return ev
    return None


def _case_idx_store(ins):
    """The indexer compressor's ``compress_norm_rope_store`` (use_fp4) in a UT case: its kwargs, or None."""
    c = ins.get("case")
    if c is None:
        return None
    for n in range(4):
        ev = c.event("compress_norm_rope_store", n, ins.get("resolve"))
        if ev is None:
            return None
        if ev["kwargs"].get("use_fp4"):
            return ev["kwargs"]
    return None


def _plan_w(ins, ratio):
    """The prefill write plan [S, 8] u8 of this step for the compressor of ``ratio``."""
    pw = ins.get(f"plan_w.c{ratio}")
    if pw is not None:
        return pw
    ev = _case_attn_call(ins, "compress_forward")
    if ev is not None:
        return ev["kwargs"]["plan"][2]
    md = ins.get("metadata")
    plan = getattr(md, f"c{ratio}_compress_metadata", None) if md is not None else None
    if plan is None and isinstance(md, dict):
        plan = md.get(f"c{ratio}_compress_metadata")
    if plan is None:
        return None
    return plan[2] if isinstance(plan, (tuple, list)) else getattr(plan, "plan_w", None)


# the pre-shuffled weight copies a source weight tensor has: id(tensor) -> (weakref, {layout: copies}); the entry
# goes when the tensor does. (Not a WeakKeyDictionary: a tensor's == is elementwise, so a second lookup of the
# same tensor would raise.)
_SHUF = {}


def _shuf_slot(w):
    ent = _SHUF.get(id(w))
    if ent is not None and ent[0]() is w:
        return ent[1]
    per = {}
    _SHUF[id(w)] = (weakref.ref(w, lambda _r, k=id(w): _SHUF.pop(k, None)), per)
    return per


class _Handle(dict):
    """prepare's handle: a dict, plus ``extra_bytes`` (the weight copy this prepare made; 0 when it reused one) for
    the glue's accounting."""

    @property
    def extra_bytes(self):
        return self.get("extra_bytes", 0)


def _kget(key, name):
    """A build switch from a key that is a dict or an object (the glue's LayerKey)."""
    if isinstance(key, dict):
        return key.get(name)
    return getattr(key, name, None)


def _switch(key, name, default):
    v = _kget(key, name)
    return default if v is None else v


class CompStage:
    writes_state = True  # (configuration A on) the launch writes the step's rows of the state pools

    def __init__(self, key, defaults=None, deadline_s: float = 5.0):
        d = {"state": False, "q4": False, "opts": ()}
        d.update(defaults or {})
        self.deadline_s = deadline_s
        tokens = int(_kget(key, "tokens") or 7)
        self.S = int(_kget(key, "batch")) * tokens
        self.ratio = int(_kget(key, "ratio"))
        st = _switch(key, "state", d["state"])
        opts = _kget(key, "opts")
        if opts is None:
            opts = tuple(d["opts"])
        opts = tuple(
            sorted(set(opts) - {"split"})
        )  # ("split" is the default design; kept as a no-op name)
        prof = _switch(key, "prof", False)
        q4 = _switch(key, "q4", d["q4"])
        self.q4 = bool(q4) and self.ratio == 4
        self.comp = bool(_switch(key, "comp", d.get("comp", False)))
        # v4 (CSA): the indexer compressor's block ends in the launch too (needs v3's plan handling)
        self.icomp = (
            bool(_switch(key, "icomp", d.get("icomp", False)))
            and self.comp
            and self.ratio == 4
        )
        if self.comp:
            st = True  # the in-kernel compress replaces stock's compress_forward: the state rows are ours too
        npf = AC.comp_npf(self.S, tokens, self.ratio) if self.comp else 0
        self.cfg = AC.CompConfig(
            rows=self.S,
            ratio=self.ratio,
            state=bool(st),
            prof=bool(prof),
            q4=self.q4,
            comp=self.comp,
            opts=opts,
            npf=npf,
            icomp=self.icomp,
        )
        # what the glue must still call after this launch (the stock call sites this build does not cover)
        self.covers = {
            "attn_gemm": True,  # comp.kv_score (bf16 GEMM + .float())
            "attn_state_write": bool(
                st
            ),  # compress_forward's write kernel -> call it with plan_w[:0]
            "attn_compress": self.comp,  # compress_forward (both kernels) + compress_norm_rope_store: not called
            "idx_gemm": self.ratio == 4,  # idx.weights_proj + idx.comp.kv_score
            "idx_state_write": bool(st) and self.ratio == 4,
            "idx_q_fp4": self.q4,  # aiter_q_indexer_fp4
            "idx_compress": self.icomp,  # the indexer's compress_forward (both kernels) + its FP4 K write: not called
        }
        self.writes_state = bool(st)
        # the weight copy prepare makes a layer ("shuf"): the group weights, bf16
        self.extra_bytes = (
            ((1024 if self.ratio == 128 else 2048 + 512 + 64) * AC.HIDDEN * 2)
            if "shuf" in opts
            else 0
        )

    def prepare(self, state, meta):
        dev = state[W0].device
        R = runner(dev, self.deadline_s)
        h = _Handle(R=R, k=R.kernel(self.cfg))
        h["w0"] = state[W0].contiguous()
        h["o0"] = torch.empty(self.S, h["w0"].shape[0], dtype=torch.float32, device=dev)
        if self.ratio == 4:
            h["w1"] = state[W1].contiguous()
            h["w2"] = state[W2].contiguous()
            h["o1"] = torch.empty(
                self.S, h["w1"].shape[0], dtype=torch.float32, device=dev
            )
            h["o2"] = torch.empty(
                self.S, h["w2"].shape[0], dtype=torch.bfloat16, device=dev
            )
        h["scratch"] = R.scratch(AC.scratch_bytes(self.cfg))
        h["extra_bytes"] = 0
        if "shuf" in self.cfg.opts:
            # the weights pre-shuffled into the launch's load order (a copy: HCA 14.7 MB, CSA 37.6 MB a layer). The
            # layout does not depend on the width, so builds of several batch sizes share one copy a layer
            ws = {"w0": h["w0"]}
            if self.ratio == 4:
                ws["w1"], ws["w2"] = h["w1"], h["w2"]
            # what the layout depends on: the interleaves of v3 / v4
            lay = ("split", self.cfg.comp, self.cfg.icomp)
            ptrs = tuple(int(w.data_ptr()) for w in ws.values())
            per = _shuf_slot(h["w0"])
            got = per.get((lay, ptrs))
            if got is None:
                got = AC.shuffle_split(self.cfg, ws)
                per[(lay, ptrs)] = got
                h["extra_bytes"] = sum(t.numel() * t.element_size() for t in got)
            h["shuf"] = got
            h["shuf_bytes"] = sum(t.numel() * t.element_size() for t in got)
        if self.comp:
            h["ape"] = state["self_attn.compressor.ape"].contiguous()
            h["normw"] = state["self_attn.compressor.norm.weight"].contiguous().float()
            fc = state["self_attn.freqs_cis"]
            h["freqs"] = torch.view_as_real(fc).contiguous() if fc.is_complex() else fc
        if self.icomp:
            h["iape"] = state["self_attn.indexer.compressor.ape"].contiguous().float()
            nw = state.get("self_attn.indexer.compressor.norm.fp4_weight_bf16")
            if nw is None:
                nw = state["self_attn.indexer.compressor.norm.weight"]
            h["inormw"] = nw.to(torch.bfloat16).contiguous()
        if self.q4 or self.icomp:
            h["qcos"] = state["self_attn.cos_cache"].reshape(-1, 32)
            h["qsin"] = state["self_attn.sin_cache"].reshape(-1, 32)
            assert h["qcos"].is_contiguous() and h["qcos"].dtype == torch.bfloat16
            h["q4o"] = torch.empty(self.S, 64, 64, dtype=torch.uint8, device=dev)
            h["qso"] = torch.empty(self.S, 1, 4, 16, 4, dtype=torch.uint8, device=dev)
        return h

    def launch(
        self,
        h,
        x,
        st0=None,
        st1=None,
        planw=None,
        iq=None,
        pos=None,
        planc=None,
        oloc=None,
        ukv=None,
        ukvr=None,
        ikv=None,
        iks=None,
        ipos=None,
        islot=None,
    ):
        R = h["R"]
        z = R.zero.data_ptr()
        p = lambda t: t.data_ptr() if t is not None else z  # noqa: E731
        w0, w1, w2 = h.get("w0"), h.get("w1"), h.get("w2")
        if "shuf" in h:
            w0 = h["shuf"][0]
            w1 = h["shuf"][1] if len(h["shuf"]) > 1 else None
        h["k"](
            x.data_ptr(),
            p(w0),
            p(w1),
            p(w2),
            p(h.get("o0")),
            p(h.get("o1")),
            p(h.get("o2")),
            p(st0),
            p(st1),
            p(planw),
            h["scratch"].data_ptr(),
            R.epoch.data_ptr(),
            R.stamps.data_ptr(),
            p(iq),
            p(pos),
            p(h.get("qcos")),
            p(h.get("qsin")),
            p(h.get("q4o")),
            p(h.get("qso")),
            p(planc),
            p(oloc),
            p(h.get("ape")),
            p(h.get("normw")),
            p(h.get("freqs")),
            p(ukv),
            p(ukvr),
            p(h.get("iape")),
            p(h.get("inormw")),
            p(ikv),
            p(iks),
            p(ipos),
            p(islot),
            stream=torch.cuda.current_stream(),
        )

    def run(self, stage, h, ins, pools):
        x = ins.get("A.x")
        if x is None:
            x = ins["x"]
        assert (
            x.is_contiguous()
            and x.shape == (self.S, AC.HIDDEN)
            and x.dtype == torch.bfloat16
        ), (x.shape, x.dtype)
        st0 = st1 = planw = None
        if self.cfg.state:
            planw = _plan_w(ins, self.ratio)
            assert planw is not None and planw.shape == (self.S, 8), (
                "state write needs this step's plan_w [S, 8]"
            )
            st0 = pools["pool:attn_state"]
            if self.ratio == 4:
                st1 = pools["pool:indexer_state"]
        iq = pos = None
        if self.q4:
            iq = ins["idx.q"]
            pos = ins.get("positions")
            if pos is None:
                pos = ins.get("in.positions")
            assert (
                iq.is_contiguous()
                and iq.shape == (self.S, 64 * 128)
                and iq.dtype == torch.bfloat16
            ), (iq.shape, iq.dtype)
            assert (
                pos.dtype == torch.int64
                and pos.is_contiguous()
                and pos.numel() == self.S
            )
        planc = oloc = ukv = ukvr = None
        if self.comp:
            planc = ins.get(f"plan_c.c{self.ratio}")
            oloc = ins.get(f"out_loc.c{self.ratio}")
            if planc is None:
                planc = _case_attn_call(ins, "compress_forward")["kwargs"]["plan"][1]
            if oloc is None:
                oloc = _case_attn_call(ins, "compress_norm_rope_store")["kwargs"][
                    "out_loc"
                ]
            assert (
                planc.shape == (self.S, 16)
                and oloc.dtype == torch.int64
                and oloc.numel() >= self.S
            )
            ukv = pools["pool:unified_kv"]
            ukvr = pools["pool:unified_kv_rope"]
        ikv = iks = ipos = islot = None
        if self.icomp:
            ipos = ins.get("idx.k_pos")
            islot = ins.get("idx.k_slot")
            if ipos is None or islot is None:
                md = (_case_idx_store(ins) or {}).get("fp4_k_write_metadata")
                ipos, islot = (
                    (md["positions"], md["slots"])
                    if isinstance(md, dict)
                    else (md[0], md[1])
                )
            assert (
                ipos.dtype == torch.int64
                and islot.dtype == torch.int64
                and ipos.numel() == self.S == islot.numel()
            )
            ikv = pools["pool:index_k_payload"]
            iks = pools["pool:index_k_scale"]
        self.launch(
            h,
            x,
            st0,
            st1,
            planw,
            iq,
            pos,
            planc,
            oloc,
            ukv,
            ukvr,
            ikv,
            iks,
            ipos,
            islot,
        )
        out = {"kv_score": h["o0"]}
        if self.ratio == 4:
            out["idx.kv_score"] = h["o1"]
            out["idx.weights"] = h["o2"]
        if self.q4:
            fp4 = getattr(torch, "float4_e2m1fn_x2", None)
            out["idx.q_fp4"] = h["q4o"].view(fp4) if fp4 is not None else h["q4o"]
            out["idx.q_scale"] = h["qso"]
        return out


# configuration A (v2 + 5c) unless the key asks for more; "shuf" on
SERVED_OPTIONS = {
    "state": True,
    "q4": True,
    "comp": False,
    "icomp": False,
    "opts": ("shuf",),
}


def build(key, deadline_s: float = 5.0) -> CompStage:
    """The stage object for the glue (configuration A by default; "comp" / "icomp" in the key for B / C)."""
    return CompStage(key, SERVED_OPTIONS, deadline_s)
