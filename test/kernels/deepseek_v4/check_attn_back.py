# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro ``attn_back`` launches against a plain-torch reference on gfx950.

``attn_back`` is the attention's projection chain on one TP8 rank (``MQALayer._project_wo_a``
on the fused decode's MXFP8 output and ``_project_wo_b``'s GEMM): wo_a a group, the per-128 FP8
quant of its bf16 rows, wo_b; its output is this rank's partial sum, which SGLang's all-reduce
sums over the ranks. One GPU, one process; at one request a step (7 rows) and for both
kinds of layer:

1. the launches built from the stage's own module (``attn_ref.stage_kernel``),
   ``prepare`` on the layer's tensors, ``run`` on the decode's codes and scales, against the
   reference (``attn_ref.back``: every GEMM exact in float64, rounded once) within the bounds
   of a floating tensor (cosine and relative error, whole tensor and worst row);
2. the launches in a device graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers, bit for bit against the
   eager launches on those steps.

The layer and the steps are made here (``attn_ref.make_layer``: random tensors in SGLang's
loaded layouts; the decode's output as MXFP8 codes of unit-scale rows), so the check needs no
served model and no captured step.
"""

import argparse
import sys

import attn_ref as ref
import torch

STAGE = "attn_back"
WIDTHS = (7,)


def make_step(g, rows: int, dev) -> dict:
    """The sparse attention's output as its fused decode returns it: inverse-RoPE'd rows of
    16 heads x 512 in two groups, MXFP8 (codes [rows, 8192], E8M0 bytes [rows, 64])."""
    width = ref.HEADS // ref.GROUPS * ref.HEAD_DIM
    o = torch.randn(rows, ref.GROUPS, width, generator=g, device=dev) * 0.5
    codes, scale = ref.mxfp8_quant(o)
    return {  # as bytes: the launch is handed the codes as SGLang types them (``run``)
        "xq": codes.reshape(rows, -1).contiguous(),
        "xs": scale.reshape(rows, -1).contiguous(),
        "positions": ref.make_positions(g, rows, dev),
    }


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
        state, meta = ref.make_layer(ratio, args.rank, dev, args.seed)
        for rows in [int(x) for x in args.widths.split(",")]:
            name = f"{STAGE} ratio {ratio} rows {rows}"
            g = torch.Generator(device=dev).manual_seed(
                900 + 131 * ratio + 17 * rows + args.seed
            )
            kernel = ref.stage_kernel(STAGE, rows, ratio)
            handle = kernel.prepare(state, meta)
            steps = [make_step(g, rows, dev) for _ in range(max(1, args.trials))]

            def run(ins):
                return kernel.run(
                    STAGE,
                    handle,
                    {
                        "xq": ins["xq"].view(ref.FP8),
                        "xs": ins["xs"],
                        "positions": ins["positions"],
                        "in.positions": ins["positions"],
                    },
                    {},
                )

            eager = []
            for n, step in enumerate(steps):
                out = run(step)["partial"]
                torch.cuda.synchronize()
                out = out.clone()
                launches += 1
                want = ref.back(state, step["xq"], step["xs"])["partial"]
                m = ref.within(out, want)
                ref.tally(worst, {"partial": m})
                print(
                    f"{name} step {n}: {'PASS' if m['ok'] else 'FAIL'} partial "
                    f"{ref.brief(m)}",
                    flush=True,
                )
                if not m["ok"]:
                    fails.append(f"{name} step {n}: partial {ref.brief(m)}")
                eager.append(out)

            # the launches in one graph, the other steps through the same buffers
            bufs = {k: v.clone() for k, v in steps[0].items()}

            def load(step):
                for k, v in step.items():
                    bufs[k].copy_(v)

            replay = ref.Replay(lambda: run(bufs), load, steps[0])
            bad = 0
            for i in range(max(args.replays, len(steps))):
                n = i % len(steps)
                bad += not ref.same_bytes(replay(steps[n])["partial"], eager[n])
            print(
                f"{name} replay check: {max(args.replays, len(steps))} replays over "
                f"{len(steps)} steps, each against the eager launch on its step: {bad} "
                "mismatching outputs",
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
