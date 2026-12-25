# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft forward at one request a step (6 rows): five launches a stage
instead of about 32, from the stage launches built for 6 rows and the draft's own
attention core:

    pending = (0, x4 = repeat(embed(input_ids), 4), post 0, comb I)        # stage 0: no sublayer before
    for each stage:
      A  = boundary A (stages/mhc_boundary_kernel, 6 rows):   hc_post(pending) + hc_pre(attn) + norm
      o  = draft_attn (t1/draft_attn.py):                      wq_a / wkv / q_norm / wq_b / RoPE / ring /
                                                               SWA attention / inverse RoPE / wo_a
      B  = tail (stages/attn_back_mhc.build_wob_mhc, 6 rows):  wo_b + TP8 sum + hc_post + hc_pre(ffn) + norm
      f  = FFN (the t1 experts at 6 rows):                     router + experts (+ ug) ; down + TP8 sum
      pending = (f, B.residual, B.post, B.comb)
    x4 = SGLang's mhc.post(pending)                                         # the sampler reads x4

The embedding is a launch of its own (t1/draft_embed.py).

stage 0's boundary takes post = 0, comb = I as "no sublayer before": R' = 0 * x + sum_j comb[j][i] R[j]
is R exactly in fp32. The boundaries round where the stage launch's fused boundary does, not where the
draft's unfused four steps do (a numerics change, gated on acceptance).

Each piece keeps its own device state, as in the stage launches: the boundary its epoch (no peers), the
attention core an assembler family state (no peers), the tail an MhcArB (peer buffer + epoch), the FFN
the device's t1 _ArState (its two launches alternate strictly, every rank issues the same
sequence).
"""

import torch

from sgl_amd_mono.deepseek_v4 import compiled

ROWS = 6
HC = 4
H = 7168

SGLANG_READS = {
    "srt/models/deepseek_v4_dspark.py": ("stages", "stage_id"),
    "srt/models/deepseek_v4.py": (
        "self_attn",
        "mlp",
        "wq_a",
        "wkv",
        "wq_b",
        "wo_a",
        "wo_b",
        "q_norm",
        "kv_norm",
        "weight_scale_inv",
        "_local_attn_sink",
        "n_local_heads",
        "freqs_cis",
        "layer_id",
        "hc_cfg",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "input_layernorm",
        "post_attention_layernorm",
    ),
    "srt/models/deepseek_v4_mhc.py": ("post",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "forward_metadata",
        "core_attn_metadata",
        "unified",
        "swa_indices",
        "swa_indptr",
        "swa_loc",
        "token_to_kv_pool",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": ("get_unified_kv",),
}


def _stage_weights(st):
    """(boundary state, attention core tensors, wo_b tensors) of one draft stage, checked."""
    a = st.self_attn
    bstate = {
        "hc_attn_fn": st.hc_attn_fn.data,
        "hc_attn_scale": st.hc_attn_scale.data,
        "hc_attn_base": st.hc_attn_base.data,
        "input_layernorm.weight": st.input_layernorm.weight.data,
        "hc_ffn_fn": st.hc_ffn_fn.data,
        "hc_ffn_scale": st.hc_ffn_scale.data,
        "hc_ffn_base": st.hc_ffn_base.data,
        "post_attention_layernorm.weight": st.post_attention_layernorm.weight.data,
    }
    w = {
        "wq_a.weight": a.wq_a.weight.data,
        "wq_a.weight_scale_inv": a.wq_a.weight_scale_inv.data,
        "wkv.weight": a.wkv.weight.data,
        "wkv.weight_scale_inv": a.wkv.weight_scale_inv.data,
        "wq_b.weight": a.wq_b.weight.data,
        "wq_b.weight_scale_inv": a.wq_b.weight_scale_inv.data,
        "wo_a.weight": a.wo_a.weight.data,
        "q_norm.weight": a.q_norm.weight.data,
        "kv_norm.weight": a.kv_norm.weight.data,
        "attn_sink_local": a._local_attn_sink(None)[: a.n_local_heads].contiguous(),
        "freqs": torch.view_as_real(a.freqs_cis).flatten(1).contiguous(),
    }
    want = {
        "wq_a.weight": ((1536, 7168), 1),
        "wkv.weight": ((512, 7168), 1),
        "wq_b.weight": ((8192, 1536), 1),
        "wq_a.weight_scale_inv": ((12, 56), 4),
        "wkv.weight_scale_inv": ((4, 56), 4),
        "wq_b.weight_scale_inv": ((64, 12), 4),
        "wo_a.weight": ((2048, 4096), 2),
        "q_norm.weight": ((1536,), 2),
        "kv_norm.weight": ((512,), 2),
    }
    for k, (shape, isz) in want.items():
        t = w[k]
        if tuple(t.shape) != shape or t.element_size() != isz or not t.is_contiguous():
            raise ValueError(
                f"draft stage {st.stage_id} {k}: {tuple(t.shape)} {t.dtype}, want {shape} x {isz} B contiguous"
            )
    if a.wo_a.weight.dtype != torch.bfloat16:
        raise ValueError(
            f"draft wo_a {a.wo_a.weight.dtype}: the attention core reads bf16 wo_a"
        )
    wob = (a.wo_b.weight.data, a.wo_b.weight_scale_inv.data)
    if (
        tuple(wob[0].shape) != (7168, 2048)
        or wob[0].element_size() != 1
        or wob[1].dtype != torch.float32
    ):
        raise ValueError(
            f"draft wo_b {tuple(wob[0].shape)} {wob[0].dtype} / {wob[1].dtype}"
        )
    return bstate, w, wob


def ffn_launch(tp: int):
    """A stage's FFN launches: the t1 layer built for the draft's rows with the router,
    the experts and the TP sum (the kernel check builds its launch here too)."""
    from sgl_amd_mono.deepseek_v4.gfx950 import entry

    return entry.build_layer(
        entry.LayerKey(
            batch=1,
            tokens=ROWS,
            tp=tp,
            hash_route=False,
            stages=("ffn_route", "ffn_experts", "ffn_reduce"),
        )
    )


def ffn_handle(ffn, state: dict, meta: dict):
    """A stage's FFN handle (``ffn.prepare``) with its two launches compiled once each:
    ``run_ffn`` calls what the handle carries, the layer's own launchers."""
    hf = ffn.prepare(state, meta)
    launch, layout = hf.rug
    hf.rug = (compiled.Launch(launch), layout)
    hf.down = compiled.Launch(hf.down)
    return hf


def ffn_errors(ffn):
    """The guard's error words of the FFN's sum state (words 3..5, as the other
    launches'): 0 where none is set; None before ``attach`` made the state."""
    ar = getattr(ffn, "_ar", None)
    if ar is None:
        return None
    w = ar.epoch[3:6].tolist()
    return int(w[0] or w[1] or w[2])


class DraftTail:
    """The tail launch alone (wo_b + TP8 sum + boundary B) for the draft's rows, fed
    the draft's wo_a output.

    Made in two steps, as the embedding launch (``deepseek_v4/peer_setup.py``):
    ``__init__`` builds the launch, a rank's own work; ``exchange`` makes its peer
    buffer and epoch (``MhcArB``), which every rank does in the same order."""

    def __init__(self, rows, tp):
        from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_back_mhc as BM
        from sgl_amd_mono.deepseek_v4.gfx950.stages import mhc_boundary_ar as MA

        self.rows = rows
        # the launch is built for the peer buffer's half, a size the rows and the TP fix
        self.half = MA.ar_half_bytes(rows, tp)
        self.k = compiled.Launch(BM.build_wob_mhc(rows, tp, self.half, None))
        self.mb = None  # the peer buffer, the epoch and the mailbox: ``exchange``

    def exchange(self, device, rank, tp, group, deadline_s):
        from sgl_amd_mono.deepseek_v4.gfx950.stages import mhc_boundary_ar as MA

        self.mb = MA.MhcArB(device, rank, tp, group, self.rows, deadline_s=deadline_s)
        if self.mb.half != self.half:
            raise RuntimeError(
                f"the tail launch is built for a peer half of {self.half} B, its "
                f"peer buffer has {self.mb.half} B"
            )

    def run(self, o, wob, wob_s, residual, post, comb, w, out):
        mb = self.mb
        fn, sc, ba, nw = w
        ro, xo, po, co, ao = out
        self.k(
            o.data_ptr(), wob.data_ptr(), wob_s.data_ptr(), mb.peer.local, mb.peer.addresses.data_ptr(), mb.rank,
            residual.data_ptr(), post.data_ptr(), comb.data_ptr(), fn.data_ptr(), sc.data_ptr(), ba.data_ptr(),
            nw.data_ptr(), ro.data_ptr(), xo.data_ptr(), po.data_ptr(), co.data_ptr(), ao.data_ptr(),
            mb.mbox.data_ptr(), mb.epoch.data_ptr(), mb.stamps.data_ptr(), mb.xrow.data_ptr(),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def errors(self) -> int:
        return self.mb.errors()


def _own(stage) -> set:
    """The storages of the tensors SGLang's stage owns: its parameters and buffers, and the tensors its attention
    keeps as plain attributes."""
    own = [
        *getattr(stage, "parameters", lambda: ())(),
        *getattr(stage, "buffers", lambda: ())(),
    ]
    own += [v for v in vars(stage.self_attn).values() if isinstance(v, torch.Tensor)]
    return {t.untyped_storage().data_ptr() for t in own}


def _keep_copies(copies: dict, stage: int, own: set, made: dict) -> None:
    """Register with the build (``copies``: SGLang keeps them alive and logs them by kind) each tensor of ``made``
    that is none of the stage's own: a weight a launch reads in another layout or precision."""
    for name, t in made.items():
        if (
            isinstance(t, torch.Tensor)
            and t.numel()
            and t.untyped_storage().data_ptr() not in own
        ):
            copies["draft stage weight copy", stage, name] = t


def _everywhere(ok: bool, group) -> bool:
    """``ok`` on every rank of ``group`` (one CPU all-reduce of the minimum; every rank calls it at the same point)."""
    import torch.distributed as dist

    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


class DraftStages:
    """The three stages' launches on one rank (built collectively: every rank, one order)."""

    def __init__(self, model, hf_config, deadline_s, copies, rank, tp, group):
        from sgl_amd_mono.deepseek_v4.peer_setup import exchanging

        self.model = model
        # First what a rank can refuse or fail at by itself, all of it: the kernel modules' import, the local
        # checks -- what SGLang's stage would run and the layout of every tensor a launch reads
        # (layer_state.draft_blockers), then the tensors themselves --, every launch that is built without the
        # peers, compiled, and every buffer and weight copy a step uses. The ranks agree on it (one CPU
        # collective), so that a rank that stops here has exchanged nothing and leaves no other rank waiting
        # inside a set-up below
        failed, mine = None, {}
        try:
            from sgl_amd_mono.deepseek_v4.gfx950.stages import mhc_boundary as MB
            from sgl_amd_mono.deepseek_v4.gfx950.t1 import draft_attn as DA
            from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR
            from sgl_amd_mono.deepseek_v4.gfx950.t1.draft_embed import EmbedLaunch
            from sgl_amd_mono.deepseek_v4.layer_state import draft_blockers

            if len(model.stages) != 3:
                raise NotImplementedError(
                    f"{len(model.stages)} draft stages (built for 3)"
                )
            checked = []
            for i, st in enumerate(model.stages):
                why = draft_blockers(st, hf_config, tp)
                if why:
                    raise NotImplementedError(f"draft stage {i}: {'; '.join(why)}")
                checked.append(_stage_weights(st))
            dev = model.stages[0].self_attn.wq_a.weight.device
            self.dev = dev
            self.bnd = MB.MhcBoundary(ROWS, dev, deadline_s=deadline_s)
            self.da = DA.build_dattn(DA.DattnCfg(rows=ROWS))
            self.fs = LR.FamilyState(
                dev, [self.da.plan], rank=0, tp=1, peers=False, deadline_s=deadline_s
            )
            self.ffn = ffn_launch(tp)
            # the two launches that sum over the ranks, as far as a rank makes them alone
            self.embed = EmbedLaunch(model, dev, ROWS)
            self.tail = DraftTail(ROWS, tp)
            self.precompile()
            # the FFN's launches too, on the geometry its peer buffer will have (the row class and the TP size
            # give it): its attach below makes that buffer and compiles nothing
            self.ffn.precompile(tp)
            self._buffers(dev)
            local = [
                self._stage(i, st, checked[i], mine, rank)
                for i, st in enumerate(model.stages)
            ]
        except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
            failed = e
        if not _everywhere(failed is None, group):
            raise failed or NotImplementedError(
                "the draft's stages do not build on another rank"
            )
        # ... then the three set-ups that exchange with the other ranks (a peer buffer each), one after the
        # other in one order. No vote can be taken inside one -- the other ranks are in its next collective
        # --, so a rank's failure there is raised as it is and the server stops (peer_setup.exchanging); a
        # handshake the peer buffer itself refuses is refused on every rank together. The FFN's attach
        # compiles nothing (its launches were compiled above, before the vote): it makes the peer buffer and
        # holds its geometry to the one the down launch was built on
        with exchanging("the draft embedding's peer set-up"):
            self.embed.exchange(rank, tp, group, deadline_s)
        with exchanging("the draft tail's peer set-up"):
            self.tail.exchange(dev, rank, tp, group, deadline_s)
        with exchanging("the draft FFN's peer set-up"):
            self.ffn.attach(
                tp_rank=rank, tp_size=tp, group=group, device=dev, deadline_s=deadline_s
            )
        # ... and, the last exchange done, a stage's FFN handle (its down launch is the attached one's). A
        # rank that fails here has left no exchange unfinished: every rank's next collective is the
        # agreement of the build (draft_host.build)
        self.st = [
            {**stage, "hf": ffn_handle(self.ffn, state, meta)}
            for stage, state, meta in local
        ]
        # the caller hears of the stages' copies once the stages are built, and the host's build registers
        # them once the ranks agreed on the stages (draft_host.build): stages that are refused keep none
        copies.update(mine)
        self.launches = 0

    def _stage(self, i, st, checked, copies, rank):
        """Stage ``i`` as a step reads it, but for the FFN's handle: (the boundaries' handle and the stage's
        tensors, the MoE's state, its facts). A rank's own work; ``copies`` takes what is no tensor of
        SGLang's stage."""
        from sgl_amd_mono.deepseek_v4.layer_state import moe_state

        bstate, w, wob = checked
        # boundary B's weights as the tail launch reads them: float32, and the norm's weight in bf16
        wB = (
            bstate["hc_ffn_fn"].float().contiguous(),
            bstate["hc_ffn_scale"].float().contiguous(),
            bstate["hc_ffn_base"].float().contiguous(),
            bstate["post_attention_layernorm.weight"].to(torch.bfloat16).contiguous(),
        )
        # what of these is no tensor of SGLang's stage is a copy the launches keep: the boundary's
        # weights in another precision, the heads' sinks, the RoPE table (the MoE's: moe_state's)
        names = (
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
            "post_attention_layernorm.weight",
        )
        _keep_copies(
            copies,
            i,
            _own(st),
            {**w, **{f"boundary B {n}": t for n, t in zip(names, wB)}},
        )
        state, meta = moe_state(st.mlp, layer=1000 + i, rank=rank, copies=copies)
        stage = {
            "hb": self.bnd.prepare(bstate),
            "w": w,
            "wob": wob,
            "wB": wB,
            "layer_id": int(st.self_attn.layer_id),
        }
        return stage, state, meta

    def _buffers(self, dev):
        """What a step's launches write, allocated once (a rank's own work)."""
        S = ROWS
        z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        # boundary A's "nothing before" inputs (stage 0)
        self.zero_x = z(S, H)
        self.zero_post = z(S, HC, dt=torch.float32)
        self.eye_comb = (
            torch.eye(HC, dtype=torch.float32, device=dev)
            .expand(S, HC, HC)
            .contiguous()
        )
        # the attention core's buffers
        self.qlora, self.kv = z(S, 1536), z(S, 512)
        self.q, self.o, self.woa = z(S, 8192), z(S, 8192), z(S, 2048)
        # the tail's and the FFN's outputs, per stage (a later stage's boundary reads the earlier's)
        self.B = [
            (
                z(S, HC, H),
                z(S, H),
                z(S, HC, dt=torch.float32),
                z(S, HC, HC, dt=torch.float32),
                z(S, H),
            )
            for _ in range(3)
        ]
        self.f = [z(S, H) for _ in range(3)]

    def precompile(self):
        """Every launch this runner builds without the peers compiled now, on every rank (FlyDSL's compile-only
        mode; the first real call then only loads the code): nothing is compiled inside a step or a graph
        capture, and a rank whose compile fails has exchanged nothing yet."""
        from sgl_amd_mono.common.precompile import compile_only

        self.da.compile_only()
        for k in self.bnd.kernels().values():
            compile_only(k)
        compile_only(self.tail.k)
        # the embedding launch compiled itself where it was built; the FFN compiles its own (its precompile,
        # the build's next call: it takes the TP size)

    def resolve(self) -> None:
        """What the stages can decide at their first routed step alone, agreed by the ranks before any launch of
        it: the embedding's shards (SGLang attaches the embedding to the draft after the build). A collective:
        the host calls it once, on every rank, at that step (``draft_host.DraftHost._check``)."""
        self.embed.resolve()

    def _vals(self, i, x, positions, ring, loc, idx, ptr):
        """The attention core launch's arguments at stage ``i``: the family state's own, then each parameter's
        tensor by its local name (the ``d{s}_`` prefix off)."""
        by = self._by(i, x, positions, ring, loc, idx, ptr)
        v = dict(self.fs.runtime_args())
        for p in self.da.params:
            if p not in v:
                key = p.split("_", 1)[1] if p[0] == "d" and p[1].isdigit() else p
                v[p] = by[key].data_ptr()
        return v

    def _by(self, i, x, positions, ring, loc, idx, ptr):
        """Stage ``i``'s tensors by the attention core launch's local parameter names."""
        w = self.st[i]["w"]
        qlora, kv, q, o, woa = self.qlora, self.kv, self.q, self.o, self.woa
        return {
            "qkv_x": x,
            "qkv_wqa": w["wq_a.weight"],
            "qkv_wqa_s": w["wq_a.weight_scale_inv"],
            "qkv_wkv": w["wkv.weight"],
            "qkv_wkv_s": w["wkv.weight_scale_inv"],
            "qkv_qlora": qlora,
            "qkv_kv": kv,
            "qb_qlora": qlora,
            "qb_qnw": w["q_norm.weight"],
            "qb_wqb": w["wq_b.weight"],
            "qb_wqb_s": w["wq_b.weight_scale_inv"],
            "qb_q": q,
            "kv_kv": kv,
            "kv_kvw": w["kv_norm.weight"],
            "kv_ring": ring,
            "kv_loc": loc,
            "swa_q": q,
            "swa_ring": ring,
            "swa_idx": idx,
            "swa_ptr": ptr,
            "swa_sink": w["attn_sink_local"],
            "swa_o": o,
            "woa_o": o,
            "woa_woa": w["wo_a.weight"],
            "woa_out": woa,
            "freqs": w["freqs"],
            "pos": positions,
            # the stage's shared (cross-group) tensors: d{s}_qlora / _kvlat / _q / _ring / _o
            "qlora": qlora,
            "kvlat": kv,
            "q": q,
            "ring": ring,
            "o": o,
        }

    def forward(self, input_ids, positions, forward_batch):
        """The draft model's forward for a 6-row block: returns x4 [6, 4, 7168] bf16 (the hidden
        states the sampler reads)."""
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.deepseek_v4_mhc import (
            post,  # SGLang's hc_post (its TileLang kernel on the recipe's server)
        )

        be = get_attn_backend()
        u = (
            be.forward_metadata.core_attn_metadata.unified
        )  # rebuilt every step: read at call time
        idx, ptr = u.swa_indices, u.swa_indptr
        loc = (
            u.swa_loc[:ROWS].to(torch.int32)
            if u.swa_loc.dtype != torch.int32
            else u.swa_loc[:ROWS]
        )
        pool = be.token_to_kv_pool
        x4 = self.embed(input_ids)
        pend = (self.zero_x, x4.contiguous(), self.zero_post, self.eye_comb)
        for i in range(3):
            s = self.st[i]
            ring = pool.get_unified_kv(s["layer_id"])
            rb, xb, pb, cb, _ = self.B[i]
            ra, xa, pa, ca = self.bnd.boundary(s["hb"], "A", *pend)
            self.da(self._vals(i, xa, positions, ring, loc, idx, ptr))
            self.tail.run(
                self.woa, s["wob"][0], s["wob"][1], ra, pa, ca, s["wB"], self.B[i]
            )
            self.ffn.run_ffn(s["hf"], xb.contiguous(), None, self.f[i])
            pend = (self.f[i], rb, pb, cb)
        self.launches += 1
        return post(self.model.stages[-1].hc_cfg, pend[0], pend[1], pend[2], pend[3])

    def errors(self) -> dict:
        out = {
            "attn_core": self.fs.errors(),
            "embed": self.embed.errors(),
            "boundary": self.bnd.errors(),
            "tail": self.tail.errors(),
        }
        ffn = ffn_errors(self.ffn)
        if ffn is not None:
            out["ffn"] = ffn
        return out
