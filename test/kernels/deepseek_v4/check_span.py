# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro ``pre`` span launch (segments 10-39 of a layer in one
launch, the glue's ``layer_launch`` / ``span_host``) on gfx950, against SGLang's ops and the
stages' own launches of the same segments.

``pre`` is a layer's mHC boundary A (the previous layer's deferred hc_post, this layer's hc_pre
and input norm: SGLang's ``apply_mhc_post_pre_boundary``), front A / B (``attn_front``: the
query and the step's KV rows), and the compressor's projections with its state rows and block
tails (``attn_comp`` built with both tails), on one TP8 rank. One GPU, one process; for an HCA
and a CSA layer and 7 rows (one request a step):

1. the launch as the glue builds and calls it: ``layer_launch.host_build`` (the batch's
   template, ``gfx950/t1/layer_host.build`` -> ``span_host.SpanHost`` over the group modules' groups and
   binders), ``attach`` on a family state of this rank alone (``pre`` has no sum across the
   ranks), ``compile``, ``prepare`` on the layer's tensors (SGLang's names), ``run`` on the
   step's inputs and pools as ``LayerForward`` hands them; then, each step:
   - boundary A against SGLang's ``apply_mhc_post_pre_boundary`` (aiter's fused post + pre +
     input norm, what a gfx950 server runs) on the same inputs: the four tensors within the
     bounds of a floating tensor (``attn_ref.within``), and whether they are equal;
   - the rest against the stages' own launches (``gfx950/stages``: ``attn_front``, ``attn_comp``
     with both tails; their checks against plain torch and SGLang are ``check_attn_front.py`` /
     ``check_attn_comp.py``) fed the span's own ``A.x``, on a copy of the pools as they were:
     the outputs both have and every pool, byte for byte -- the span's groups run those
     launches' bodies; ``--numerics bounded`` holds the outputs to the
     floating / packed bounds instead (for a group whose arithmetic was changed on purpose);
2. the launch in a device graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers and pools, bit for bit
   against the eager launches on those steps (outputs and pools).

The layer, the steps and the pools are made here (``attn_ref.make_layer`` and the mHC
parameters below; the plans of ``check_attn_comp.make_tail_step``), so the check needs no served
model and no captured step. Exit 0: all pass; 1: a check failed; 3: the tree has no ``pre``
span for the batch (the reason is printed).

    python3 test/kernels/deepseek_v4/check_span.py [--ratios 128,4] [--trials 3] [--replays 30]
"""

import argparse
import sys
from types import SimpleNamespace

import attn_ref as ref
import check_attn_comp as cc
import torch

from sgl_amd_mono.deepseek_v4 import layer_launch as ll

PRESET = "pre"
HC = 4
MIX = HC * (HC + 2)  # 24: pre 4 | post 4 | comb 16
SINKHORN = 20  # the V4-Pro config's hc_sinkhorn_iters (stages/mhc_boundary_kernel.py)
POST_MULT = 2.0  # SGLang's MHC_POST_MULT_VALUE
BOUNDARY = ("A.residual", "A.x", "A.post", "A.comb")
# the span's outputs -> the stage launch's names for the same tensor
SAME_AS_STAGE = {
    "q_out": ("attn_front", "q_out"),
    "q_rope": ("attn_front", "q_rope"),
    "q_lora_norm": ("attn_front", "q_lora_norm"),
    "frontb.q": ("attn_front", "q"),
    "idx.q": ("attn_front", "idx.q"),
    "kv_score": ("attn_comp", "kv_score"),
    "idx.kv_score": ("attn_comp", "idx.kv_score"),
    "idx.weights": ("attn_comp", "idx.weights"),
    "idx.q_fp4": ("attn_comp", "idx.q_fp4"),
    "idx.q_scale": ("attn_comp", "idx.q_scale"),
}
PACKED = ("q_out",)  # FP8 rows with E8M0 scales: held to the packed bounds when bounded


def mhc_params(g, dev) -> dict:
    """A layer's mHC parameters of the attention sublayer and its input norm, as SGLang loads
    them: fn fp32 [24, 4 x 7168] (rows: pre 4 | post 4 | comb 16), scale fp32 [3], base fp32
    [24], the norm weight bf16 [7168]; magnitudes that keep the mixes inside the sigmoid's
    and sinkhorn's working range."""
    return {
        "hc_attn_fn": (
            torch.randn(MIX, HC * ref.HIDDEN, generator=g, device=dev) * 0.006
        ).contiguous(),
        "hc_attn_scale": (
            0.3 + 0.7 * torch.rand(3, generator=g, device=dev)
        ).contiguous(),
        "hc_attn_base": (torch.randn(MIX, generator=g, device=dev) * 0.3).contiguous(),
        "input_layernorm.weight": (
            0.8 + 0.4 * torch.rand(ref.HIDDEN, generator=g, device=dev)
        )
        .to(ref.BF16)
        .contiguous(),
    }


def make_boundary_inputs(g, rows: int, dev) -> dict:
    """The previous layer's handover as a served step's: its FFN output (bf16 [rows, 7168]),
    the residual stream (bf16 [rows, 4, 7168]), its post weights (fp32 [rows, 4], in (0, 2))
    and its comb (fp32 [rows, 4, 4], rows and columns summing to about one)."""
    hidden = torch.randn(rows, ref.HIDDEN, generator=g, device=dev) * 0.08
    loud = torch.randint(0, ref.HIDDEN, (8,), generator=g, device=dev)
    hidden[:, loud] *= 15.0
    residual = torch.randn(rows, HC, ref.HIDDEN, generator=g, device=dev) * 0.3
    post = POST_MULT * torch.sigmoid(torch.randn(rows, HC, generator=g, device=dev))
    comb = torch.rand(rows, HC, HC, generator=g, device=dev) + 0.05
    for _ in range(SINKHORN):
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    return {
        "in.hidden_states": hidden.to(ref.BF16).contiguous(),
        "in.prev_residual": residual.to(ref.BF16).contiguous(),
        "in.prev_post": post.float().contiguous(),
        "in.prev_comb": comb.float().contiguous(),
    }


def make_step(g, rows: int, ratio: int, dev, ending: str) -> dict:
    """A step as a server's (``check_attn_comp.make_tail_step``: each request's 7 consecutive
    positions, SGLang's write and compress plans, the block ends' KV rows and index-K slots),
    the previous layer's handover, and the step's rows of the SWA ring (int32, each once, none
    of them a block end's KV row)."""
    step = cc.make_tail_step(g, rows, ratio, dev, ending)
    step.pop("A.x")  # the span makes its own
    step.pop("idx.q", None)
    step.update(make_boundary_inputs(g, rows, dev))
    taken = set(step[f"out_loc.c{ratio}"].tolist())
    free = torch.tensor(
        [r for r in range(16, cc.KV_ROWS) if r not in taken], device=dev
    )
    pick = torch.randperm(free.numel(), generator=g, device=dev)[:rows]
    step["swa_loc"] = free[pick].to(torch.int32).contiguous()
    step["in.input_ids"] = torch.zeros(rows, dtype=torch.int64, device=dev)
    return step


def span_inputs(step: dict, ratio: int) -> dict:
    """What ``LayerForward._run`` hands a span (``layer_launch.step_inputs`` and the layer's
    inputs), from a step's tensors."""
    ins = {k: v for k, v in step.items() if not k.startswith("_")}
    ins.update(
        {
            "in.positions": ins["positions"],
            "metadata": SimpleNamespace(),  # pre reads no attention metadata
            "swa_pages": 0,
        }
    )
    return ins


def sglang_boundary(state: dict, step: dict) -> dict:
    """SGLang's boundary A on gfx950 (``NonCudaDecoderMixin.forward``: the fused post + pre and,
    where the fused op leaves it, the input norm)."""
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
        apply_mhc_post_pre_boundary,
    )

    w = state["input_layernorm.weight"]
    fused = apply_mhc_post_pre_boundary(
        step["in.hidden_states"],
        step["in.prev_residual"],
        step["in.prev_post"],
        step["in.prev_comb"],
        state["hc_attn_fn"],
        state["hc_attn_scale"],
        state["hc_attn_base"],
        HC,
        ref.EPS,
        ref.EPS,
        POST_MULT,
        SINKHORN,
        w,
        ref.EPS,
        fn_transpose=False,
    )
    if fused is None:
        raise RuntimeError("SGLang's fused mHC boundary did not run on this device")
    residual, x, post, comb, norm_fused = fused
    if not norm_fused:  # the input norm SGLang runs after it (bf16 rows)
        xf = x.float()
        x = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + ref.EPS)).to(ref.BF16)
        x = (x.float() * w.float()).to(ref.BF16)
    return {
        "A.residual": residual,
        "A.x": x,
        "A.post": post.reshape(post.shape[0], HC).float(),
        "A.comb": comb.reshape(comb.shape[0], HC, HC).float(),
    }


def stages(kernels: dict, step: dict, x: torch.Tensor, pools: dict) -> dict:
    """The stages' own launches of the span's segments on ``pools`` (typed, changed in place),
    fed the span's boundary output ``x``: ``attn_front`` then ``attn_comp`` (both tails)."""
    pos = step["positions"]
    front, fh = kernels["attn_front"]
    f = front.run(
        "attn_front",
        fh,
        {"A.x": x, "positions": pos, "in.positions": pos, "swa_loc": step["swa_loc"]},
        pools,
    )
    f = ref.snapshot(f)
    comp, ch = kernels["attn_comp"]
    ins = {
        k: v
        for k, v in step.items()
        if k.startswith(("plan_", "out_loc", "idx.k_")) and not k.startswith("_")
    }
    ins.update({"A.x": x, "positions": pos, "in.positions": pos})
    if "idx.q" in f:
        ins["idx.q"] = f["idx.q"].view(ref.BF16)
    c = ref.snapshot(comp.run("attn_comp", ch, ins, pools))
    return {"attn_front": f, "attn_comp": c}


def same_flat(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Byte for byte, whatever the two launches' shapes of the same tensor."""
    x, y = ref.as_bytes(a).reshape(-1), ref.as_bytes(b).reshape(-1)
    if x.numel() != y.numel():
        return {"ok": False, "bytes": [x.numel(), y.numel()]}
    return {"ok": bool(torch.equal(x, y)), "bytes_differ": int((x != y).sum())}


def same_packed(a: torch.Tensor, b: torch.Tensor) -> dict:
    """A packed query (``q_out``: rows like the unified KV pool's, 448 codes + 7 scale pairs + 50
    bytes of padding) byte for byte on the bytes a writer writes: the padding is nobody's (SGLang
    allocates its own ``q_out`` with ``new_empty`` and its kernels never read it; the span's output
    is ``torch.empty`` too, the stage launches' ``torch.zeros``), so garbage there is not a difference."""
    x, y = ref.as_bytes(a).reshape(-1), ref.as_bytes(b).reshape(-1)
    if x.numel() != y.numel() or x.numel() % ref.KV_ROW:
        return same_flat(a, b)
    x, y = x.reshape(-1, ref.KV_ROW), y.reshape(-1, ref.KV_ROW)
    w = ref.KV_ROW_USED
    return {
        "ok": bool(torch.equal(x[:, :w], y[:, :w])),
        "bytes_differ": int((x[:, :w] != y[:, :w]).sum()),
        "padding_bytes_differ": int((x[:, w:] != y[:, w:]).sum()),
    }


def compare(outs: dict, want_b: dict, st: dict, numerics: str) -> dict:
    """A step's outputs: boundary A against SGLang's, the rest against the stage launches'."""
    res = {}
    for name in BOUNDARY:
        if name not in outs:
            res[name] = {"ok": False, "missing": True}
        else:
            mine, want = outs[name], want_b[name]
            res[f"{name} vs SGLang"] = ref.within(
                mine.float().reshape(mine.shape[0], -1),
                want.float().reshape(want.shape[0], -1),
            )
    for name, (stage, theirs) in SAME_AS_STAGE.items():
        if name not in outs or theirs not in st[stage]:
            continue
        mine, want = outs[name], st[stage][theirs]
        if numerics == "bitwise" and name in PACKED:
            res[f"{name} vs its stage"] = same_packed(mine, want)
        elif numerics == "bitwise" or name in ("idx.q_fp4", "idx.q_scale"):
            res[f"{name} vs its stage"] = same_flat(mine, want)
        elif name in PACKED:
            res[f"{name} vs its stage"] = ref.packed_query(
                mine.reshape(-1, mine.shape[-1]), want.reshape(-1, want.shape[-1])
            )
        else:
            res[f"{name} vs its stage"] = ref.within(
                mine.float().reshape(mine.shape[0], -1),
                want.float().reshape(mine.shape[0], -1),
            )
    for name in ("q_out", "q_rope"):  # what the glue reads after the span
        if name not in outs:
            res[name] = {"ok": False, "missing": True}
    return res


def dry(args) -> int:
    """The harness without a GPU: what the span is handed and binds, on CPU."""
    dev, rows, bad = torch.device("cpu"), args.batch * ref.TOKENS, 0
    for ratio in [int(x) for x in args.ratios.split(",")]:
        key = ll.SpanKey(batch=args.batch, preset=PRESET, ratio=ratio, tp=ref.TP)
        try:
            host = ll.host_build(key)
        except NotImplementedError as e:
            print(f"{PRESET} ratio {ratio}: no span in this tree ({e})", flush=True)
            return 3
        g = torch.Generator(device=dev).manual_seed(900 + 131 * ratio + args.seed)
        state, meta = ref.make_layer(ratio, args.rank, dev, args.seed)
        state.update(mhc_params(g, dev))
        meta.update({"ratio": ratio, "hash_route": False, "first": False})
        handle = host.prepare(state, meta)
        host.state = SimpleNamespace(
            runtime_args=lambda: dict.fromkeys(
                ("epoch", "scratch", "sym", "peers", "rank", "tl"), 1
            ),
            errors=lambda: [0, 0, 0],
        )
        seen = {}

        class Recorder:
            def __init__(self, built):
                self._b = built

            def __getattr__(self, n):
                return getattr(self._b, n)

            def __call__(self, values, stream=None):
                seen.update(values)

        host.built = Recorder(host.built)
        gate_rows = state["self_attn.compressor.wkv_gate.weight"].shape[0]
        for n in range(max(1, args.trials)):
            step = make_step(g, rows, ratio, dev, ("all", "none", "some")[n % 3])
            pools = cc.typed(cc.make_pools(g, ratio, gate_rows, True, dev))
            outs = host.run(PRESET, handle, span_inputs(step, ratio), pools)
            lack = [k for k in BOUNDARY + ("q_out", "q_rope") if k not in outs]
            print(
                f"{PRESET} ratio {ratio} step {n} (dry): {len(seen)} parameters bound, "
                f"{step['_ends']} block ends, outputs {sorted(outs)}"
                + (f"; MISSING {lack}" if lack else ""),
                flush=True,
            )
            bad += bool(lack)
    print(f"span {PRESET} DRY {'OK' if not bad else 'FAILED'}", flush=True)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default="128,4", help="128: an HCA layer, 4: a CSA one")
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        choices=(1,),
        help="requests (x 7 rows): the batch's template (one request a step)",
    )
    ap.add_argument("--trials", type=int, default=3, help="steps a layer")
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=20.0, help="the guard's, seconds")
    ap.add_argument("--numerics", choices=("bitwise", "bounded"), default="bitwise")
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no GPU: build, prepare and bind the span on CPU (the launch replaced by a "
        "recorder), make the steps; no reference, no launch",
    )
    args = ap.parse_args()
    if args.dry:
        return dry(args)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    rows = args.batch * ref.TOKENS
    fails, launches, worst = [], 0, {}
    for ratio in [int(x) for x in args.ratios.split(",")]:
        csa = ratio == 4
        name = f"{PRESET} ratio {ratio} rows {rows}"
        key = ll.SpanKey(batch=args.batch, preset=PRESET, ratio=ratio, tp=ref.TP)
        try:
            host = ll.host_build(key)
        except NotImplementedError as e:
            print(f"{name}: no span in this tree ({e})", flush=True)
            return 3
        g = torch.Generator(device=dev).manual_seed(
            900 + 131 * ratio + args.seed + 7 * args.rank
        )
        state, meta = ref.make_layer(ratio, args.rank, dev, args.seed)
        state.update(mhc_params(g, dev))
        meta.update({"ratio": ratio, "hash_route": False, "first": False})
        gate_rows = state["self_attn.compressor.wkv_gate.weight"].shape[0]
        host.attach(
            tp_rank=args.rank,
            tp_size=ref.TP,
            group=None,
            device=dev,
            deadline_s=args.deadline,
        )
        getattr(host, "compile", lambda: None)()
        handle = host.prepare(state, meta)
        # the stages' own launches of the same segments
        switches = {
            ref.TAILS[t][0]: True for t in (("attn", "idx") if csa else ("attn",))
        }
        kernels = {
            "attn_front": ref.stage_kernel("attn_front", rows, ratio),
            "attn_comp": ref.stage_kernel("attn_comp", rows, ratio, switches),
        }
        kernels = {k: (v, v.prepare(state, meta)) for k, v in kernels.items()}
        steps = [
            make_step(g, rows, ratio, dev, ("all", "none", "some")[n % 3])
            for n in range(max(1, args.trials))
        ]
        before = cc.make_pools(g, ratio, gate_rows, True, dev)
        pools = {k: v.clone() for k, v in before.items()}
        given = cc.typed(pools)

        def reset_pools():
            for k, v in before.items():
                pools[k].copy_(v)

        def run(step):
            return host.run(PRESET, handle, span_inputs(step, ratio), given)

        eager = []
        for n, step in enumerate(steps):
            reset_pools()
            outs = ref.snapshot(run(step))
            torch.cuda.synchronize()
            launches += 1
            errors = getattr(host, "errors", lambda: [])()
            want_b = sglang_boundary(state, step)
            theirs = {k: v.clone() for k, v in before.items()}
            x = outs["A.x"].view(ref.BF16) if "A.x" in outs else want_b["A.x"]
            st = stages(kernels, step, x, cc.typed(theirs))
            torch.cuda.synchronize()
            res = compare(outs, want_b, st, args.numerics)
            for k in pools:
                res[f"{k.split(':')[1]} vs its stage"] = cc.check_pool(
                    pools[k], theirs[k], before[k]
                )
            res["guard error words"] = {"ok": not errors, "errors": errors}
            ref.tally(worst, res)
            bad = [k for k, m in res.items() if not m["ok"]]
            print(
                f"{name} step {n}: {'PASS' if not bad else 'FAIL ' + ','.join(bad)} | "
                + "; ".join(f"{k}: {ref.brief(m)}" for k, m in res.items()),
                flush=True,
            )
            fails += [f"{name} step {n}: {k} {ref.brief(res[k])}" for k in bad]
            eager.append((outs, {k: v.clone() for k, v in pools.items()}))

        # the launch in one graph, the other steps through the same buffers and pools
        bufs = {
            k: v.clone() for k, v in steps[0].items() if isinstance(v, torch.Tensor)
        }

        def load(step):
            reset_pools()
            for k, v in bufs.items():
                v.copy_(step[k])

        replay = ref.Replay(lambda: run(bufs), load, steps[0])
        bad = 0
        for i in range(max(args.replays, len(steps))):
            n = i % len(steps)
            outs = replay(steps[n])
            want_outs, want_pools = eager[n]
            bad += not (
                all(ref.same_bytes(outs[k], want_outs[k]) for k in want_outs)
                and all(ref.same_bytes(pools[k], want_pools[k]) for k in pools)
            )
        print(
            f"{name} replay check: {max(args.replays, len(steps))} replays over "
            f"{len(steps)} steps, outputs and pools against the eager launch on each "
            f"step: {bad} mismatching replays",
            flush=True,
        )
        if bad:
            fails.append(f"{name}: {bad} replays differ from the eager launches")
    print(ref.worst_line(PRESET, worst), flush=True)
    if fails:
        print(f"span {PRESET} FAILED ({len(fails)}): {fails}", flush=True)
        return 1
    print(f"span {PRESET} ALL PASS ({launches} eager launches checked)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
