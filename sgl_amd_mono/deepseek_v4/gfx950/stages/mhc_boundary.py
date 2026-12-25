# SPDX-License-Identifier: Apache-2.0
"""Stage ``mhc_boundary``: the mHC boundary of DeepSeek-V4-Pro (TP8) as one launch.

A layer has two boundaries with the same math and different weights:

- A (layer entry): the previous layer's FFN hc_post + this layer's attention hc_pre + input RMSNorm
  (``hc_attn_fn / hc_attn_scale / hc_attn_base``, ``input_layernorm.weight``);
- B (after the attention all-reduce): the attention's hc_post + the FFN's hc_pre + post-attention
  RMSNorm (``hc_ffn_*``, ``post_attention_layernorm.weight``).

Stock: ``aiter.ops.mhc.mhc_fused_post_pre`` (2 launches). The kernel is in
``mhc_boundary_kernel.py``; numerics there.

    obj = build(key)                    # key.batch (or dict) -> rows S = batch * 7 (compile-time)
    h = obj.prepare(state, meta)        # a layer's weights (no copies) and its output buffers
    outs = obj.run("mhc_boundary", h, ins, pools)          # both boundaries from stock inputs (UT)
    res, x, post, comb = obj.boundary(h, "A", x, residual, post, comb)   # one boundary (glue)

``run`` stages: "mhc_boundary" (A and B), "mhc_boundary.A", "mhc_boundary.B". Inputs by BOUNDARY name:
A: ``in.hidden_states, in.prev_residual, in.prev_post, in.prev_comb``; B: ``attn_out, A.residual,
A.post, A.comb``. Outputs: ``A.residual, A.x, A.post, A.comb`` / ``B.*``.
"""

import torch

from sgl_amd_mono.deepseek_v4 import compiled

from . import mhc_boundary_kernel as KM

STAGES = ("mhc_boundary", "mhc_boundary.A", "mhc_boundary.B")
WEIGHTS = {
    "A": ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "input_layernorm.weight"),
    "B": (
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "post_attention_layernorm.weight",
    ),
}
INPUTS = {
    "A": ("in.hidden_states", "in.prev_residual", "in.prev_post", "in.prev_comb"),
    "B": ("attn_out", "A.residual", "A.post", "A.comb"),
}


def _opts():
    """Build options (none: the shipped build)."""
    return {}


def _key_rows(key):
    if isinstance(key, dict):
        return int(key.get("batch", 1)) * int(key.get("tokens", 7))
    return int(key.batch) * int(getattr(key, "tokens", 7))


class MhcHandle:
    def __init__(self, w, outs):
        self.w = w  # "A" / "B" -> (fn, scale, base, norm_w)
        self.outs = outs  # "A" / "B" -> (residual, x, post, comb)
        self.extra_bytes = 0  # no reordered weight copies


class MhcBoundary:
    """One build: S rows (compile-time), one launch (``two=True``: the slice and row stages as two launches)."""

    def __init__(self, rows: int, device=None, opts=None, deadline_s=None):
        self.S = rows
        self.opts = dict(_opts() if opts is None else opts)
        if "rd" not in self.opts and not int(self.opts.get("dist", 0)) and rows >= 14:
            # 14+ rows: the row CTAs sum their row's records themselves (no red2 hand-off); single GPU, us
            # 14 / 21 / 28 rows: rd 9.13 / 10.70 / 11.31, red2 10.33 / 11.95 / 14.39
            self.opts["rd"] = 1
        self.two = bool(self.opts.pop("two", 0))
        self.dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        self.NB = KM.slices_of(self.opts)
        self.epoch = torch.zeros(KM.EPOCH_WORDS, dtype=torch.int32, device=self.dev)
        self.epoch[KM.EPOCH_WORD] = 1
        # the launch's waits run under the guard (no peers: a single-GPU launch); its deadline lives here
        self.deadline_s = KM.arm_epoch(self.epoch, deadline_s)
        self.mbox = torch.zeros(
            KM.mbox_pairs(rows, self.NB, self.opts) * 2,
            dtype=torch.int32,
            device=self.dev,
        )
        self.prof = bool(self.opts.get("prof", 0))
        self.stamps = torch.zeros(
            KM.NREC * (self.NB + rows) * KM.NSTAMP * 2 if self.prof else 2,
            dtype=torch.int32,
            device=self.dev,
        )
        self._k = {}

    # ---- builds
    def kernels(self):
        """The launches, each compiled once (a step calls them: ``compiled.Launch``)."""
        if not self._k:
            roles = (
                {"s": KM.ROLE_SLICES, "r": KM.ROLE_ROWS}
                if self.two
                else {"b": KM.ROLE_BOTH}
            )
            for name, role in roles.items():
                self._k[name] = compiled.Launch(KM.build_mhc(self.S, self.opts, role))
        return self._k

    def scratch_bytes(self) -> int:
        return self.epoch.numel() * 4 + self.mbox.numel() * 4

    # ---- the stage interface
    def prepare(self, state: dict, meta: dict | None = None) -> MhcHandle:
        ls = (meta or {}).get("layer_scalars") or {}
        for name, want in (
            ("rms_norm_eps", KM.EPS),
            ("hc_eps", KM.EPS),
            ("hc_sinkhorn_iters", KM.SINKHORN),
            ("hc_mult", KM.HC),
        ):
            if name in ls and abs(float(ls[name]) - want) > 1e-12:
                raise ValueError(
                    f"mhc_boundary is built for {name} = {want}, the layer has {ls[name]}"
                )
        w = {}
        for side, names in WEIGHTS.items():
            fn, sc, ba, nw = (state[n] for n in names)
            if fn.dtype != torch.float32 or tuple(fn.shape) != (KM.MIX, KM.K):
                raise ValueError(f"{names[0]}: {fn.dtype} {tuple(fn.shape)}")
            if nw.dtype != torch.bfloat16:
                nw = nw.to(torch.bfloat16)
            w[side] = tuple(t.contiguous() for t in (fn, sc.float(), ba.float(), nw))
        outs = {side: self._alloc() for side in WEIGHTS}
        return MhcHandle(w, outs)

    def _alloc(self):
        S, d = self.S, self.dev
        return (
            torch.empty(S, KM.HC, KM.H, dtype=torch.bfloat16, device=d),
            torch.empty(S, KM.H, dtype=torch.bfloat16, device=d),
            torch.empty(S, KM.HC, dtype=torch.float32, device=d),
            torch.empty(S, KM.HC, KM.HC, dtype=torch.float32, device=d),
        )

    def boundary(self, h: MhcHandle, side: str, x, residual, post, comb, out=None):
        """One boundary: (x [S, H] bf16, residual [S, 4, H] bf16, post [S, 4] f32, comb [S, 4, 4] f32)
        -> (residual', x', post', comb') in ``out`` (default: the handle's buffers for ``side``)."""
        S = self.S
        post = post.reshape(S, KM.HC)
        for t, shape, dt in (
            (x, (S, KM.H), torch.bfloat16),
            (residual, (S, KM.HC, KM.H), torch.bfloat16),
            (post, (S, KM.HC), torch.float32),
            (comb, (S, KM.HC, KM.HC), torch.float32),
        ):
            if tuple(t.shape) != shape or t.dtype != dt or not t.is_contiguous():
                raise ValueError(
                    f"mhc_boundary input {tuple(t.shape)} {t.dtype} contiguous={t.is_contiguous()}, want {shape} {dt}"
                )
        fn, sc, ba, nw = h.w[side]
        ro, xo, po, co = h.outs[side] if out is None else out
        args = [
            t.data_ptr()
            for t in (
                x,
                residual,
                post,
                comb,
                fn,
                sc,
                ba,
                nw,
                ro,
                xo,
                po,
                co,
                self.mbox,
                self.epoch,
                self.stamps,
            )
        ]
        ks = self.kernels()
        st = torch.cuda.current_stream()
        if self.two:
            ks["s"](*args, stream=st)
            ks["r"](*args, stream=st)
        else:
            ks["b"](*args, stream=st)
        return ro, xo, po, co

    def run(
        self, stage: str, h: MhcHandle, ins: dict, pools: dict | None = None
    ) -> dict:
        if stage not in STAGES:
            raise KeyError(f"mhc_boundary: unknown stage {stage}")
        sides = ("A", "B") if stage == "mhc_boundary" else (stage[-1],)
        out = {}
        for side in sides:
            x, r, p, c = (ins[n] for n in INPUTS[side])
            res = self.boundary(
                h, side, x.contiguous(), r.contiguous(), p.contiguous(), c.contiguous()
            )
            for n, t in zip(("residual", "x", "post", "comb"), res):
                out[f"{side}.{n}"] = t
        return out

    def phases_us(self, last_n: int):
        """prof=1: per phase, (median over the last launches of) the max over CTAs of each stamp, us after the
        launch's first CTA start. Slices: start, mfma done, published; rows: start, phase A, polled, gates,
        y stored, sinkhorn stored."""
        NB, S = self.NB, self.S
        ep = int(self.epoch[KM.EPOCH_WORD].item())
        st = self.stamps.view(KM.NREC, NB + S, KM.NSTAMP, 2).to(torch.int64).cpu()
        clk = (st[..., 0] & 0xFFFFFFFF) | (st[..., 1] << 32)
        rows = []
        for e in range(max(1, ep - min(last_n, KM.NREC)), ep):
            i = e % KM.NREC
            base = clk[i, :, 0].min()
            sl = (clk[i, :NB] - base).double() * 1e6 / 1e8
            rw = (clk[i, NB:] - base).double() * 1e6 / 1e8
            rows.append(
                [
                    sl[:, 0].max(),
                    sl[:, 1].min(),
                    sl[:, 1].max(),
                    sl[:, 2].max(),
                    sl[:, 4].max(),
                    sl[:, 5].max(),
                    sl[:, 3].max(),
                    rw[:, 0].max(),
                    rw[:, 1].max(),
                    rw[:, 2].max(),
                    rw[:, 3].max(),
                    rw[:, 4].max(),
                    rw[:, 5].max(),
                ]
            )
        if not rows:
            return None
        m = torch.tensor(rows).median(dim=0).values.tolist()
        names = [
            "slice_start_max",
            "slice_mfma_min",
            "slice_mfma_max",
            "slice_pub_max",
            "slice_tasks_max",
            "slice_gl_max",
            "slice_y_max",
            "row_start_max",
            "row_phaseA_max",
            "row_polled_max",
            "row_gates_max",
            "row_y_max",
            "row_sink_max",
        ]
        return {n: round(v, 3) for n, v in zip(names, m)}

    def errors(self) -> int:
        """The guard's error words (1 + the site of a wait that timed out, a failure seen elsewhere, the fault
        injection): 0 when every launch got its data. With the guard's stop (always in serving) a failed wait
        faults the launch, so a live process reads 0."""
        w = self.epoch[3:6].tolist()
        return int(w[0] or w[1] or w[2])


def build(key, deadline_s=None) -> MhcBoundary:
    return MhcBoundary(_key_rows(key), deadline_s=deadline_s)
