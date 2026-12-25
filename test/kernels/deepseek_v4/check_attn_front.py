# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro ``attn_front`` launches against a plain-torch reference on gfx950.

``attn_front`` is steps 1-4 of the attention half on one TP8 rank (``MQALayer._forward_prepare``
up to the fused store): the rows' per-128 FP8 quant, wqkv_a, q_norm with its FP8 quant, wq_b,
the per-head norm + RoPE + FP8 pack of the query, and the same pack of the step's KV rows,
stored into the layer's two KV pools at the step's ring rows; on a CSA layer the indexer's
wq_b as well. One GPU, one process; at one request a step (7 rows) and for both kinds
of layer:

1. the launches built from the stage's own module (``attn_ref.stage_kernel``),
   ``prepare`` on the layer's tensors, ``run`` on the rows, their positions, the step's ring
   rows and the pools) against the reference (``attn_ref.front``: every GEMM exact in float64,
   rounded once), twice:
   - step by step, each rule on the launch's own output of the step before it (wqkv_a on the
     rows; q_norm with its quant and the KV pack on the launch's ``qkv_a``; the two wq_b on
     its quantized q_lora; the query pack on its ``q``): the floating outputs within the
     bounds of a floating tensor, whole and worst row; the quantized q_lora by its
     dequantized rows; the packed query by its dequantized worst row; the rows stored into
     the KV pool by their worst row, their codes more than one step off and their scale
     bytes, their rotated tails as floating rows;
   - from the rows alone: the same outputs, the floating ones and the packed query as whole
     tensors (a last bit of wqkv_a that moves a group's largest magnitude moves the scale and
     the codes of that group, and the row a percent downstream: the rows are judged step by
     step);
   - and every other row of both pools byte for byte as it was;
2. the launches in a device graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers and pools, bit for bit
   against the eager launches on those steps (outputs and pools).

The layer, the steps and the pools are made here (``attn_ref.make_layer``: random tensors in
SGLang's loaded layouts), so the check needs no served model and no captured step.
"""

import argparse
import sys

import attn_ref as ref
import torch

STAGE = "attn_front"
WIDTHS = (7,)
POOL_ROWS = 4096  # rows of the two KV pools made here (the launch takes any)
FLOATS = ("qkv_a", "q_lora_norm", "q_lora_scale", "q", "q_rope", "idx.q")
END_TO_END = ("q_lora_norm", "q", "q_rope", "idx.q")  # behind the q_norm quant


def make_step(g, rows: int, dev) -> dict:
    """A step: the layer's normed rows, their positions and the step's rows of the ring
    (int32, each one once: the fused store's ``swa_loc``)."""
    loc = torch.randperm(POOL_ROWS, generator=g, device=dev)[:rows]
    return {
        "A.x": ref.make_rows(g, rows, dev),
        "positions": ref.make_positions(g, rows, dev),
        "swa_loc": loc.to(torch.int32).contiguous(),
    }


def dequantized(codes, scale):
    """q_lora's FP8 rows by their group scales: [rows, 1536] float64."""
    return ref.fp8_decode(codes).double() * scale.double().repeat_interleave(128, 1)


def check_step(
    outs: dict, kv, kv_rope, before: tuple, step: dict, want: dict, stepwise: dict
) -> dict:
    """Every output of one launch against the reference: name -> its numbers (``ok``).
    ``stepwise``: the rules step by step on the launch's own outputs (rows and all held to
    the bounds); ``want``: from the rows alone (the whole tensor held to the bounds)."""
    loc = step["swa_loc"].long()
    res = {}
    for name in FLOATS:
        if name in want:
            if name not in outs:
                res[name] = {"ok": False, "missing": True}
            else:
                res[name] = ref.within(outs[name], stepwise[name])
    res["q_lora_fp8"] = ref.within(
        dequantized(outs["q_lora_fp8"], outs["q_lora_scale"]),
        dequantized(stepwise["q_lora_fp8"], stepwise["q_lora_scale"]),
    )
    res["q_out"] = ref.packed_query(outs["q_out"], stepwise["q_out"])
    res["kv rows"] = ref.kv_rows(kv[loc], stepwise["kv"])
    res["kv rope rows"] = ref.within(kv_rope[loc], stepwise["kv_rope"])
    for name in END_TO_END:
        if name in want:
            res[f"{name} from the rows"] = ref.within(
                outs[name], want[name], rows=False
            )
    res["q_out from the rows"] = ref.packed_query(
        outs["q_out"], want["q_out"], rows=False
    )
    res["kv rows from the rows"] = ref.kv_rows(kv[loc], want["kv"])
    others = torch.ones(kv.shape[0], dtype=torch.bool, device=kv.device)
    others[loc] = False
    changed = sum(
        int((ref.as_bytes(now)[others] != ref.as_bytes(was)[others]).any(1).sum())
        for now, was in zip((kv, kv_rope), before)
    )
    res["other pool rows"] = {"ok": changed == 0, "changed": changed}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--ratios", default="128,4", help="128: an HCA layer, 4: a CSA one")
    ap.add_argument("--trials", type=int, default=3, help="steps a width and layer")
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    fails, launches, worst = [], 0, {}
    for ratio in [int(x) for x in args.ratios.split(",")]:
        csa = ratio == 4
        state, meta = ref.make_layer(ratio, args.rank, dev, args.seed)
        for rows in [int(x) for x in args.widths.split(",")]:
            name = f"{STAGE} ratio {ratio} rows {rows}"
            g = torch.Generator(device=dev).manual_seed(
                500 + 131 * ratio + 17 * rows + args.seed
            )
            kernel = ref.stage_kernel(STAGE, rows, ratio)
            handle = kernel.prepare(state, meta)
            steps = [make_step(g, rows, dev) for _ in range(max(1, args.trials))]
            # the layer's pools before the step: whatever earlier steps left in them
            kv0 = torch.randint(
                0, 256, (POOL_ROWS, ref.KV_ROW), generator=g, device=dev
            ).to(torch.uint8)
            rope0 = torch.randn(POOL_ROWS, ref.ROPE, generator=g, device=dev).to(
                ref.BF16
            )
            kv, kv_rope = kv0.clone(), rope0.clone()
            # the launch is handed the pools as SGLang types them: FP8 rows, bf16 tails
            pools = {
                "pool:unified_kv": kv.view(ref.FP8),
                "pool:unified_kv_rope": kv_rope,
            }

            def run(ins):
                return kernel.run(
                    STAGE, handle, {**ins, "in.positions": ins["positions"]}, pools
                )

            def reset_pools():
                kv.copy_(kv0)
                kv_rope.copy_(rope0)

            eager = []
            for n, step in enumerate(steps):
                reset_pools()
                outs = run(step)
                torch.cuda.synchronize()
                outs = ref.snapshot(outs)
                launches += 1
                want = ref.front(state, step["A.x"], step["positions"], csa)
                stepwise = ref.front(
                    state, step["A.x"], step["positions"], csa, given=outs
                )
                res = check_step(outs, kv, kv_rope, (kv0, rope0), step, want, stepwise)
                ref.tally(worst, res)
                bad = [k for k, m in res.items() if not m["ok"]]
                print(
                    f"{name} step {n}: {'PASS' if not bad else 'FAIL ' + ','.join(bad)} | "
                    + "; ".join(f"{k}: {ref.brief(m)}" for k, m in res.items()),
                    flush=True,
                )
                fails += [f"{name} step {n}: {k} {ref.brief(res[k])}" for k in bad]
                eager.append((outs, kv.clone(), kv_rope.clone()))

            # the launches in one graph, the other steps through the same buffers and pools
            bufs = {k: v.clone() for k, v in steps[0].items()}

            def load(step):
                reset_pools()
                for k, v in step.items():
                    bufs[k].copy_(v)

            replay = ref.Replay(lambda: run(bufs), load, steps[0])
            bad = 0
            for i in range(max(args.replays, len(steps))):
                n = i % len(steps)
                outs = replay(steps[n])
                want_outs, want_kv, want_rope = eager[n]
                bad += not (
                    all(ref.same_bytes(outs[k], want_outs[k]) for k in want_outs)
                    and ref.same_bytes(kv, want_kv)
                    and ref.same_bytes(kv_rope, want_rope)
                )
            print(
                f"{name} replay check: {max(args.replays, len(steps))} replays over "
                f"{len(steps)} steps, outputs and pools against the eager launch on each "
                f"step: {bad} mismatching replays",
                flush=True,
            )
            if bad:
                fails.append(f"{name}: {bad} replays differ from the eager launches")
    print(ref.worst_line(STAGE, worst), flush=True)
    if fails:
        print(f"{STAGE} FAILED ({len(fails)}): {fails}", flush=True)
        return 1
    print(f"{STAGE} ALL PASS ({launches} eager launches checked)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
