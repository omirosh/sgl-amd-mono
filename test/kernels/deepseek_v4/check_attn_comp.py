# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro ``attn_comp`` launches against a plain-torch reference and
SGLang's own compress on gfx950.

``attn_comp`` is the projections of a layer's compressor and indexer on one TP8 rank
(``Compressor._compute_wkv_gate`` of both, ``C4Indexer.compute_weights``, and the indexer q's
RoPE + Hadamard + FP4 pack) with the step's rows of the compress-state pools: one launch on
an HCA layer (the compressor's ``kv_score`` and its state rows), one on a CSA layer (that,
the indexer compressor's ``idx.kv_score`` and state rows, ``idx.weights``, ``idx.q_fp4`` and
``idx.q_scale``). With ``--tails attn,idx`` the launch is built with the compressors' block
tails as well (as the ``pre`` span of a served layer runs them): the compress of the blocks
the step completes, its norm + RoPE and the store into the layer's KV pool, and on a CSA
layer the indexer compressor's FP4 K write. One GPU, one process; at one request a step (7
rows) and for both kinds of layer:

1. the launch built from the stage's own module (``attn_ref.stage_kernel``),
   ``prepare`` on the layer's tensors, ``run`` on the rows, the step's plans, the indexer's q
   rows with their positions and the pools):
   - the projections against the reference (``attn_ref.comp``: each GEMM exact in float64,
     rounded once to bf16) within the bounds of a floating tensor, and as bf16 values (SGLang's
     state pools hold bf16 values in fp32); the kv | score rows also to the bound the target
     spec declares for them (``attn_ref.KV_SCORE_REL``), with the share of their elements that
     differ from the exact product rounded once and by how many bf16 steps. Printed and not
     held: SGLang's own product for the same rows (``Compressor._compute_wkv_gate``: AITER's
     tuned GEMM with a bf16 result) against the launch's, against the exact one, and against
     itself called a second time -- a verify step's rows are not a function of its inputs
     there;
   - the state pools: each entry of the write plan put its row of the launch's own projection
     into its state row, byte for byte, and no other row changed (an empty entry writes
     nothing);
   - the indexer's packed q against SGLang's own op on the same rows
     (``aiter_q_indexer_fp4``): the share of FP4 codes and of scale bytes that differ;
   - with the block tails: every pool against SGLang's own compress
     (``CompressorBackendMixin._forward_compress_all_in_one``, the method a server's backend
     runs) on the launch's projections and a copy of the pools as they were: the state pools,
     the KV pool's rows and their rotated tails and, on a CSA layer, the index-K pages, byte
     for byte. The steps complete blocks as a served step does (each request's 7 consecutive
     positions; on an HCA layer some steps complete a block and some none);
2. the launch in a device graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers and pools, bit for bit
   against the eager launches on those steps (outputs and pools).

The layer, the steps and the pools are made here (``attn_ref.make_layer``: random tensors in
SGLang's loaded layouts; the plans in SGLang's formats), so the check needs no served model
and no captured step.
"""

import argparse
import sys
from types import SimpleNamespace

import attn_ref as ref
import torch

STAGE = "attn_comp"
WIDTHS = (7,)
EMPTY = -1  # a plan entry without a row
# The pools made here (the launch takes any size). A request slot's rows of a state pool are
# a ring of pages of ``ratio`` rows (4 pages on a CSA layer, 2 on an HCA one), the pool one
# page longer than its slots, as SGLang's.
SLOTS = 10
RING_PAGES = {4: 4, 128: 2}
# The rows a block end pools: on a CSA layer the block before it too (the overlap)
WINDOW = {4: 8, 128: 128}
KV_ROWS = 4096  # rows of the two KV pools
K_PAGES = 64  # pages of the index-K pools, 64 entries a page
K_PAGE = 64


def make_plans(positions: torch.Tensor, slots: list, ratio: int):
    """SGLang's plans of a step whose requests sit in the state pools' ``slots``: the write
    plan, an entry a row ({u32 row of this step, i32 state row}), and the compress plan, an
    entry a block the step completes, packed ahead of the empty ones ({i32 length of the
    sequence at the block's end, u32 row | rows of the block held in the pool << 16, i32 page
    of the block before it (CSA; -1 on an HCA layer), i32 page of the block}); and the rows
    that end a block."""
    rows, pages = positions.numel(), RING_PAGES[ratio]
    ring = pages * ratio
    write = torch.empty(rows, 2, dtype=torch.int32)
    comp = torch.tensor([[EMPTY, 0, EMPTY, EMPTY]] * rows, dtype=torch.int32)
    ends = []
    for i, p in enumerate(positions.tolist()):
        slot, row_of_request = slots[i // ref.TOKENS], i % ref.TOKENS
        write[i, 0], write[i, 1] = i, slot * ring + p % ring
        if (p + 1) % ratio:
            continue
        held = WINDOW[ratio] - min(row_of_request + 1, WINDOW[ratio])
        block = p // ratio
        page = slot * pages + block % pages
        before = slot * pages + (block - 1) % pages if ratio == 4 else EMPTY
        comp[len(ends)] = torch.tensor([p + 1, i | (held << 16), before, page])
        ends.append(i)
    dev = positions.device
    return (
        write.view(torch.uint8).reshape(rows, 8).to(dev),
        comp.view(torch.uint8).reshape(rows, 16).to(dev),
        ends,
    )


def make_step(g, rows: int, ratio: int, dev, empties: int = 0) -> dict:
    """A step without block tails: the layer's normed rows and the compressor's write plan,
    an entry a row ({u32 row of this step, i32 state row}; ``empties`` of them empty); on a
    CSA layer the indexer's q rows (wq_b's output) and the rows' positions."""
    state_rows = (SLOTS * RING_PAGES[ratio] + 1) * ratio
    row = torch.arange(rows, device=dev, dtype=torch.int32)
    # state row 0 is no entry's: an empty entry must leave it (and every other row) alone
    loc = 1 + torch.randperm(state_rows - 1, generator=g, device=dev)[:rows]
    loc = loc.to(torch.int32)
    if empties:
        gone = torch.randperm(rows, generator=g, device=dev)[:empties]
        row[gone], loc[gone] = EMPTY, 0
    step = {
        "A.x": ref.make_rows(g, rows, dev),
        f"plan_w.c{ratio}": torch.stack([row, loc], 1).contiguous().view(torch.uint8),
    }
    if ratio == 4:
        q = torch.randn(rows, ref.IDX_HEADS * ref.IDX_DIM, generator=g, device=dev)
        step["idx.q"] = q.to(ref.BF16).contiguous()
        step["positions"] = ref.make_positions(g, rows, dev)
    return step


def make_tail_step(g, rows: int, ratio: int, dev, ending: str) -> dict:
    """A step as a server's: each request's 7 consecutive positions in its own slot of the
    state pools, SGLang's write and compress plans of those positions, where the completed
    blocks go in the KV pool (``out_loc``, a row a block end) and, on a CSA layer, in the
    index-K pool (the FP4 K write's positions and slots, as SGLang derives them from the plan).
    On an HCA layer ``ending`` places the requests: "all" complete a block in this step,
    "none", or "some" (every other request); a CSA request always completes one or two."""
    from sglang.kernels.ops.attention.dsv4.compress import CompressorPrefillPlan

    def pick(lo, hi):
        return int(torch.randint(lo, hi, (1,), generator=g, device=dev))

    requests = rows // ref.TOKENS
    slots = torch.randperm(SLOTS, generator=g, device=dev)[:requests].tolist()
    starts = []
    for r in range(requests):
        base = pick(8, 4096) * 128  # a block boundary of both ratios
        if ratio == 4:
            starts.append(base + pick(0, 128))
        elif ending == "all" or (ending == "some" and r % 2 == 0):
            starts.append(
                base - 1 - pick(0, ref.TOKENS)
            )  # a row's position + 1 is base
        else:
            starts.append(base + 8)
    steps = torch.arange(ref.TOKENS, device=dev)
    positions = (torch.tensor(starts, device=dev)[:, None] + steps[None, :]).reshape(-1)
    plan_w, plan_c, ends = make_plans(positions, slots, ratio)
    # row 0 of the KV pool is no block's: a row that ends none points at it
    out_loc = torch.zeros(rows, dtype=torch.int64, device=dev)
    out_loc[ends] = (
        16 + torch.randperm(KV_ROWS - 16, generator=g, device=dev)[: len(ends)]
    )
    step = {
        "A.x": ref.make_rows(g, rows, dev),
        f"plan_w.c{ratio}": plan_w,
        f"plan_c.c{ratio}": plan_c,
        f"out_loc.c{ratio}": out_loc,
        "positions": positions.contiguous(),
        "_plan": CompressorPrefillPlan(ratio, plan_c, plan_w, None),
        "_ends": len(ends),
    }
    if ratio == 4:
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            prepare_fp4_k_write_metadata,
        )

        q = torch.randn(rows, ref.IDX_HEADS * ref.IDX_DIM, generator=g, device=dev)
        step["idx.q"] = q.to(ref.BF16).contiguous()
        # the index-K entries of the blocks: entry 0 .. 63 of page 0 are no block's
        slot_of = torch.zeros(rows, dtype=torch.int64, device=dev)
        free = K_PAGE + torch.randperm((K_PAGES - 1) * K_PAGE, generator=g, device=dev)
        slot_of[ends] = free[: len(ends)]
        write = prepare_fp4_k_write_metadata(step["_plan"], slot_of, ref.ROPE_POSITIONS)
        step["idx.k_pos"], step["idx.k_slot"] = write.positions, write.slots
        step["_idx_out_loc"], step["_k_write"] = slot_of, write
    return step


def make_pools(g, ratio: int, gate_rows: int, tails: bool, dev) -> dict:
    """The layer's pools before a step, as plain bytes / floats: whatever earlier steps left
    in them (the launch is handed them as SGLang types them: ``typed``)."""
    state_rows = (SLOTS * RING_PAGES[ratio] + 1) * ratio
    pools = {
        "pool:attn_state": torch.randn(state_rows, gate_rows, generator=g, device=dev)
    }
    if ratio == 4:
        pools["pool:indexer_state"] = torch.randn(
            state_rows, 4 * ref.IDX_DIM, generator=g, device=dev
        )
    if tails:

        def some_bytes(*shape):
            return torch.randint(0, 256, shape, generator=g, device=dev).to(torch.uint8)

        pools["pool:unified_kv"] = some_bytes(KV_ROWS, ref.KV_ROW)
        pools["pool:unified_kv_rope"] = torch.randn(
            KV_ROWS, ref.ROPE, generator=g, device=dev
        ).to(ref.BF16)
        if ratio == 4:
            pools["pool:index_k_payload"] = some_bytes(K_PAGES, 1, 4, K_PAGE, 16)
            pools["pool:index_k_scale"] = some_bytes(K_PAGES, 1, 4, K_PAGE)
    return pools


def typed(pools: dict) -> dict:
    """The pools as SGLang hands them to a launch: FP8 KV rows, FP4 index-K pages."""
    as_type = {
        "pool:unified_kv": ref.FP8,
        "pool:index_k_payload": torch.float4_e2m1fn_x2,
    }
    return {k: v.view(as_type[k]) if k in as_type else v for k, v in pools.items()}


def sglang_q_fp4(state: dict, q: torch.Tensor, positions: torch.Tensor):
    """SGLang's pack of the indexer's q rows (RoPE, Hadamard rotation, FP4 with E8M0 scales)."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import aiter_q_indexer_fp4

    half = ref.ROPE // 2
    return aiter_q_indexer_fp4(
        q.view(q.shape[0], ref.IDX_HEADS, ref.IDX_DIM).contiguous(),
        state["self_attn.cos_cache"].reshape(-1, half),
        state["self_attn.sin_cache"].reshape(-1, half),
        positions,
    )


def sglang_compress(
    state: dict, ratio: int, step: dict, outs: dict, pools: dict
) -> None:
    """SGLang's compress of a step on ``pools`` (as they were before the step), from the
    launch's projections: the method a server's attention backend runs for a compressor on
    the unified FP8 KV cache (its state write, the compress of the completed blocks, their
    norm + RoPE and the store), then for the indexer's compressor (its FP4 K write)."""
    from sglang.srt.layers.attention.dsv4.compressor_v2 import CompressorBackendMixin

    backend = CompressorBackendMixin.__new__(CompressorBackendMixin)
    backend.forward_metadata = SimpleNamespace(
        **{f"c{ratio}_compress_metadata": step["_plan"]},
        fp4_k_write_metadata=step.get("_k_write"),
    )
    half = ref.ROPE // 2
    backend._forward_compress_all_in_one(
        kv_score_buffer=pools["pool:attn_state"],
        kv_score_input=outs["kv_score"],
        ape=state["self_attn.compressor.ape"],
        head_dim=ref.HEAD_DIM,
        norm=SimpleNamespace(
            weight=state["self_attn.compressor.norm.weight"], variance_epsilon=ref.EPS
        ),
        freqs_cis_cache=state["self_attn.freqs_cis"],
        kv_cache=pools["pool:unified_kv"],
        is_indexer=False,
        rotate=False,
        compress_ratio=ratio,
        page_size=1,
        out_loc=step[f"out_loc.c{ratio}"],
        fp8_2buff=True,
        kv_cache_rope=pools["pool:unified_kv_rope"].view(torch.uint8),
    )
    if "pool:index_k_payload" not in pools:
        return
    backend._forward_compress_all_in_one(
        kv_score_buffer=pools["pool:indexer_state"],
        kv_score_input=outs["idx.kv_score"],
        ape=state["self_attn.indexer.compressor.ape"],
        head_dim=ref.IDX_DIM,
        norm=SimpleNamespace(
            weight=state["self_attn.indexer.compressor.norm.weight"],
            fp4_weight_bf16=state["self_attn.indexer.compressor.norm.fp4_weight_bf16"],
            variance_epsilon=ref.EPS,
        ),
        freqs_cis_cache=state["self_attn.freqs_cis"],
        kv_cache=pools["pool:index_k_payload"].view(torch.float4_e2m1fn_x2),
        is_indexer=True,
        rotate=True,
        compress_ratio=ratio,
        page_size=K_PAGE,
        out_loc=step["_idx_out_loc"],
        use_fp4_indexer=True,
        kv_scale_cache=pools["pool:index_k_scale"],
        rope_cache=(
            state["self_attn.cos_cache"].reshape(-1, half),
            state["self_attn.sin_cache"].reshape(-1, half),
        ),
    )


def codes_differ(mine, want) -> float:
    """The share of FP4 codes (two a byte) that differ."""
    a, b = ref.as_bytes(mine).reshape(-1), ref.as_bytes(want).reshape(-1)
    if a.shape != b.shape:
        return 1.0
    return float(torch.cat([(a & 15) != (b & 15), (a >> 4) != (b >> 4)]).float().mean())


KV_SCORE_WEIGHT = {
    "kv_score": "self_attn.compressor.wkv_gate.weight",
    "idx.kv_score": "self_attn.indexer.compressor.wkv_gate.weight",
}


def sglang_kv_score(state: dict, name: str, x, mine, exact) -> dict:
    """Printed, not held: SGLang's own product for these rows -- as its compressor makes it
    on gfx950, bf16 values held in fp32 -- against the launch's, against the exact product
    rounded once, and against itself called again. Whatever goes wrong in here, the op or a
    comparison, is said in the line and is never the check's verdict."""
    try:
        from aiter.tuned_gemm import tgemm

        weight = state[KV_SCORE_WEIGHT[name]]
        first = tgemm.mm(x, weight, otype=x.dtype).float()
        second = tgemm.mm(x, weight, otype=x.dtype).float()
        torch.cuda.synchronize()
        ours, own = ref.within(mine, first), ref.within(first, exact)
        steps = ref.bf16_steps(first, exact)
        return {
            "ok": True,
            "launch_rel": ours.get("rel", "not comparable"),
            "launch_differ": ref.bf16_steps(mine, first)["differ"],
            "own_rel_to_exact": own.get("rel", "not comparable"),
            "own_differ_from_exact": steps["differ"],
            "own_steps_from_exact": steps["steps"],
            "repeats_its_bytes": bool(torch.equal(first, second)),
        }
    except Exception as e:  # noqa: BLE001 (a printed figure: never the check's verdict)
        return {"ok": True, "not run": f"{type(e).__name__}: {e}"[:120]}


def check_state(pool, before, plan, rows_out) -> dict:
    """A state pool after the launch: each plan entry's state row holds its row of the
    launch's projection, byte for byte; the other rows are as they were."""
    entries = plan.view(torch.int32).reshape(-1, 2).long()
    live = entries[:, 0] != EMPTY
    row, loc = entries[live, 0], entries[live, 1]
    wrong = int((ref.as_bytes(pool[loc]) != ref.as_bytes(rows_out[row])).any(1).sum())
    others = torch.ones(pool.shape[0], dtype=torch.bool, device=pool.device)
    others[loc] = False
    changed = int(
        (ref.as_bytes(pool)[others] != ref.as_bytes(before)[others]).any(1).sum()
    )
    return {
        "ok": wrong == 0 and changed == 0,
        "entries": int(live.sum()),
        "rows_not_the_projection": wrong,
        "other_rows_changed": changed,
    }


def check_pool(mine, want, before) -> dict:
    """A pool after the launch against SGLang's compress on a copy of it: byte for byte."""
    a, b, was = (ref.as_bytes(t).reshape(t.shape[0], -1) for t in (mine, want, before))
    differ = (a != b).any(1)
    return {
        "ok": not bool(differ.any()),
        "rows_sglang_wrote": int((b != was).any(1).sum()),
        "rows_differ": int(differ.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--ratios", default="128,4", help="128: an HCA layer, 4: a CSA one")
    ap.add_argument("--trials", type=int, default=3, help="steps a width and layer")
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument(
        "--tails",
        default="",
        help="the compressors' block tails the launch is built with: attn, or attn,idx",
    )
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    asked = [t for t in args.tails.split(",") if t]
    if set(asked) - set(ref.TAILS) or (asked and "attn" not in asked):
        sys.exit(f"check_attn_comp: --tails {args.tails!r} (attn, or attn,idx)")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    fails, launches, worst = [], 0, {}
    for ratio in [int(x) for x in args.ratios.split(",")]:
        csa = ratio == 4
        state, meta = ref.make_layer(ratio, args.rank, dev, args.seed)
        gate_rows = state["self_attn.compressor.wkv_gate.weight"].shape[0]
        tails = [t for t in asked if t != "idx" or csa]
        for rows in [int(x) for x in args.widths.split(",")]:
            name = f"{STAGE} ratio {ratio} rows {rows}" + (
                f" tails {'+'.join(tails)}" if tails else ""
            )
            g = torch.Generator(device=dev).manual_seed(
                700 + 131 * ratio + 17 * rows + args.seed
            )
            # the tails as a build is asked for them
            switches = {ref.TAILS[t][0]: True for t in tails}
            kernel = ref.stage_kernel(STAGE, rows, ratio, switches or None)
            covers = getattr(kernel, "covers", None) or {}
            missing = [t for t in tails if not covers.get(ref.TAILS[t][1])]
            if missing:
                fails.append(f"{name}: the kernel does not take the tails {missing}")
                print(f"{name}: FAIL the kernel does not take the tails {missing}")
                continue
            handle = kernel.prepare(state, meta)
            trials = max(1, args.trials)
            if tails:
                steps = [
                    make_tail_step(g, rows, ratio, dev, ("all", "none", "some")[n % 3])
                    for n in range(trials)
                ]
            else:  # the last step with two empty entries in its plan
                steps = [
                    make_step(
                        g, rows, ratio, dev, empties=2 if n and n == trials - 1 else 0
                    )
                    for n in range(trials)
                ]
            before = make_pools(g, ratio, gate_rows, bool(tails), dev)
            pools = {k: v.clone() for k, v in before.items()}
            given = typed(pools)

            def run(ins):
                ins = {k: v for k, v in ins.items() if not k.startswith("_")}
                if "positions" in ins:
                    ins["in.positions"] = ins["positions"]
                return kernel.run(STAGE, handle, ins, given)

            def reset_pools():
                for k, v in before.items():
                    pools[k].copy_(v)

            eager = []
            for n, step in enumerate(steps):
                reset_pools()
                outs = run(step)
                torch.cuda.synchronize()
                outs = ref.snapshot(outs)
                launches += 1
                want = ref.comp(state, step["A.x"], csa)
                plan = step[f"plan_w.c{ratio}"]
                res = {k: ref.within(outs[k], v) for k, v in want.items()}
                for k in ("kv_score", "idx.kv_score"):
                    if k in outs:
                        as_bf16 = outs[k].to(ref.BF16).to(ref.F32)
                        res[f"{k} bf16 values"] = {
                            "ok": bool(torch.equal(as_bf16, outs[k]))
                        }
                        # the bound the spec declares for these rows, and how the
                        # elements stand to the exact product rounded once
                        res[f"{k} to the exact product"] = {
                            "ok": res[k].get("equal", False)
                            or res[k].get("rel", 1.0) <= ref.KV_SCORE_REL,
                            **ref.bf16_steps(outs[k], want[k]),
                        }
                        res[f"{k}, SGLang's own product (printed)"] = sglang_kv_score(
                            state, k, step["A.x"], outs[k], want[k]
                        )
                res["state rows"] = check_state(
                    pools["pool:attn_state"],
                    before["pool:attn_state"],
                    plan,
                    outs["kv_score"],
                )
                if csa:
                    res["indexer state rows"] = check_state(
                        pools["pool:indexer_state"],
                        before["pool:indexer_state"],
                        plan,
                        outs["idx.kv_score"],
                    )
                    q_fp4, q_scale = sglang_q_fp4(
                        state, step["idx.q"], step["positions"]
                    )
                    torch.cuda.synchronize()
                    codes = codes_differ(outs["idx.q_fp4"], q_fp4)
                    scales = float(
                        (
                            ref.as_bytes(outs["idx.q_scale"]).reshape(-1)
                            != ref.as_bytes(q_scale).reshape(-1)
                        )
                        .float()
                        .mean()
                    )
                    res["idx.q_fp4"] = {
                        "ok": max(codes, scales) <= ref.CODE_DIFFER_MAX,
                        "codes_differ": codes,
                        "scales_differ": scales,
                    }
                if tails:
                    # SGLang's compress on the pools as they were, from the launch's projections
                    theirs = {k: v.clone() for k, v in before.items()}
                    sglang_compress(state, ratio, step, outs, theirs)
                    torch.cuda.synchronize()
                    res["block ends"] = {"ok": True, "in this step": step["_ends"]}
                    for k in pools:
                        res[f"{k.split(':')[1]} as SGLang's"] = check_pool(
                            pools[k], theirs[k], before[k]
                        )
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
            bufs = {k: v.clone() for k, v in steps[0].items() if not k.startswith("_")}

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
    print(ref.worst_line(STAGE, worst), flush=True)
    if fails:
        print(f"{STAGE} FAILED ({len(fails)}): {fails}", flush=True)
        return 1
    print(f"{STAGE} ALL PASS ({launches} eager launches checked)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
