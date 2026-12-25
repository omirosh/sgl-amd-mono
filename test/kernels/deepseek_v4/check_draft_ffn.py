# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro draft's FFN launches (a DSpark draft stage's MoE at 6 rows: the
router, the experts and the TP8 sum in two launches) on gfx950 at TP8, against SGLang's routing
rule and SGLang's experts.

A draft step is one request's block of 6 rows, and each of the draft's three stages runs its MoE
as the t1 template's FFN built for 6 rows with every FFN stage (``gfx950/t1/draft_stage.py``):
``run_ffn(handle, x, None, out)`` is a router + up / gate launch and a down launch that also sums
the ranks, and ``out`` the MoE's output after the TP8 sum. ``check_ffn.py`` checks the experts'
launch alone, on a top-k handed to it, at 7 rows; this one checks what a draft step runs: the
launch ``draft_stage.ffn_launch`` builds, attached, prepared and called as ``DraftStages`` does.

Under torchrun at TP8 (a process a rank), on three stages made here -- the experts of
``check_ffn.make_layer`` (a rank's shard each), and a gate with the bias of its choice that the
ranks share, the bias bf16 on two stages and fp32 on one (the two router launches ``attach``
compiles) -- and on steps of 6 rows a stage that the ranks share:

1. the route the launches took (``last_route``) against SGLang's rule (``biased_topk_impl`` with
   ``scoring_func="sqrtsoftplus"``, which a gfx950 server runs as ``aiter.topk_gating``),
   evaluated here in float64 on the same rows:

   - an expert's score is ``sqrt(softplus(logit))``, the logits the rows times the gate's weight;
   - the routed picks are the 6 largest of score + bias;
   - their weights are the picks' scores over their sum, times ``routed_scaling_factor``;
   - the fused shared expert follows as the 7th, at weight 1.

   SGLang's gate and the launches both round their logits to bf16, each after a sum of its own
   order, so of two experts whose scores are closer than that rounding either may be the pick.
   A row's picks are to be a best six within ``BAND``: the best exact choice among the experts
   they leave out no more than ``BAND`` over the worst among the picked (how far the worst
   pick is under the exact 6th would not do: a route that drops the row's best expert for
   the 7th passes it; the report counts the rows whose picks are the exact ones), the weights within
   ``WEIGHT_REL`` of the rule on the launch's own picks, and the route the same bytes on every
   rank;
2. the output against SGLang's experts (``aiter.fused_moe`` as a DeepSeek-V4-Pro server calls
   it) on the route the launches took, each rank's partial sum summed over the ranks, within
   the draft spec's bounds (``ffn.moe``); SGLang's experts repeat that sum within the same
   bounds; the output is the same bytes on every rank and holds no NaN or infinity; no guard
   error word is set;
3. the three stages' launches of a step in one graph (a draft step's, back to back), captured
   on a side stream as SGLang captures its decode graphs and replayed on the other steps
   through the same buffers, bit for bit against the eager launches on those steps.

Every output buffer is filled with one byte before a launch: what an earlier launch left cannot
stand in for a value this one did not write.

``--dry``: no GPU, one process: the gates, the biases and the steps made on CPU, and check 1 run
on a route made by the rule itself in fp32 on bf16 logits, which it must pass, and on that route
with a pick, a weight or the shared expert's slot changed, each of which it must fail. No launch
and no experts.

Exit 0: all pass; 1: a check failed.

    torchrun --nproc-per-node 8 test/kernels/deepseek_v4/check_draft_ffn.py [--steps 4] [--replays 60]
    python3 test/kernels/deepseek_v4/check_draft_ffn.py --dry
"""

import argparse
import hashlib
import os
import sys
import time

import attn_ref as ref
import check_ffn as cf
import torch
import torch.distributed as dist
import torch.nn.functional as F

# a draft block's rows a request (``draft_stage.ROWS``: checked before a launch)
ROWS = 6
# each stage's gate bias: bf16 as SGLang keeps the checkpoint's, and fp32
BIASES = (torch.bfloat16, torch.bfloat16, torch.float32)
FIRST_LAYER = 1000  # ``DraftStages`` numbers its stages' MoE from here
POISON = 0xA5  # the byte an output buffer is filled with before a launch
# The best exact choice among the experts a row's picks leave out may be this far over the worst
# among the picked. A bf16 logit of 4 to 8 is up to 1/64 off the sum it rounds, which moves
# sqrt(softplus) by up to 0.004; SGLang's gate and the launches each round a sum of their own
# order, and a route that ranks by scores each within that of the exact ones is within twice it.
BAND = 0.02
# A weight against the rule on the exact logits, relative to the rule's: the same rounding over
# a pick's score.
WEIGHT_REL = 0.03
# logits of std 2 on unit rows; a bias near 8.5 (bf16 steps of 1/16 there) with std 0.08
GATE_STD = 2.0 / cf.HIDDEN**0.5
BIAS_MEAN, BIAS_STD = 8.5, 0.08


def make_router(stage: int, dev, bias_dtype) -> dict:
    """What the ranks share of a stage's MoE, under SGLang's names: the gate's weight (bf16) and
    the bias of its choice in ``bias_dtype``."""
    g = torch.Generator(device=dev).manual_seed(4242 + 97 * stage)
    gate = torch.randn(cf.ROUTED, cf.HIDDEN, generator=g, device=dev) * GATE_STD
    bias = BIAS_MEAN + BIAS_STD * torch.randn(cf.ROUTED, generator=g, device=dev)
    return {
        "gate.weight": gate.to(torch.bfloat16).contiguous(),
        "gate.e_score_correction_bias": bias.to(bias_dtype).contiguous(),
    }


def make_stage(stage: int, rank: int, dev) -> tuple:
    """A draft stage's MoE on this rank as ``layer_state.moe_state`` hands it to the launch's
    ``prepare``: the experts in SGLang's loaded layout (``check_ffn.make_layer``: this rank's
    shard), the gate and its bias."""
    state, meta = cf.make_layer(FIRST_LAYER + stage, rank, dev)
    state.update(make_router(stage, dev, BIASES[stage]))
    meta = dict(meta, moe=dict(meta["moe"], routed_scaling_factor=cf.SCALE))
    return state, meta


def make_steps(count: int, dev) -> list:
    """``count`` draft steps: each stage's rows of the step (unit-scale, as the stage's input
    norm hands them), the same on every rank."""
    g = torch.Generator(device=dev).manual_seed(99 + 31 * ROWS)
    return [
        [
            torch.randn(ROWS, cf.HIDDEN, generator=g, device=dev).to(torch.bfloat16)
            for _ in BIASES
        ]
        for _ in range(count)
    ]


# ---------------------------------------------------------------- the route
def route_by_rule(state: dict, x: torch.Tensor) -> tuple:
    """A route made by SGLang's rule in fp32 on logits rounded to bf16, as a gate hands them:
    (ids int32 [rows, 7], weights fp32 [rows, 7])."""
    logits = (x.float() @ state["gate.weight"].float().T).to(torch.bfloat16)
    score = F.softplus(logits.float()).sqrt()
    choice = score + state["gate.e_score_correction_bias"].float()
    picks = choice.topk(cf.PICKS, dim=1).indices
    w = score.gather(1, picks)
    w = cf.SCALE * w / w.sum(1, keepdim=True)
    shared = torch.full_like(picks[:, :1], cf.ROUTED)
    return (
        torch.cat([picks, shared], 1).to(torch.int32),
        torch.cat([w, torch.ones_like(w[:, :1])], 1),
    )


def check_route(state: dict, x: torch.Tensor, ids, weights) -> tuple:
    """A route against SGLang's rule in float64 on the same rows ``x``: (what failed, the
    numbers for the report)."""
    slots = (x.shape[0], cf.PICKS + 1)
    if tuple(ids.shape) != slots or tuple(weights.shape) != slots:
        return [
            f"a route of {tuple(ids.shape)} ids, {tuple(weights.shape)} weights"
        ], {}
    score = F.softplus(x.double() @ state["gate.weight"].double().T).sqrt()
    choice = score + state["gate.e_score_correction_bias"].double()
    picks, fails = ids[:, : cf.PICKS].long(), []
    routed = int(picks.min()) >= 0 and int(picks.max()) < cf.ROUTED
    if not routed or any(len(set(row)) != cf.PICKS for row in picks.tolist()):
        return ["picks: not 6 different routed experts a row"], {}
    top = choice.topk(cf.PICKS, dim=1)
    exact = (picks.sort(1).values == top.indices.sort(1).values).all(1)
    taken = torch.zeros_like(choice, dtype=torch.bool).scatter_(1, picks, True)
    far = torch.full_like(choice, float("inf"))
    left_out = torch.where(taken, -far, choice).max(dim=1).values
    worst_in = torch.where(taken, choice, far).min(dim=1).values
    gap = max(0.0, float((left_out - worst_in).max()))
    if gap > BAND:
        fails.append(f"picks: an expert left out is {gap:.4f} over one that is picked")
    picked = score.gather(1, picks)
    rule = cf.SCALE * picked / picked.sum(1, keepdim=True)
    off = float(((weights[:, : cf.PICKS].double() - rule).abs() / rule).max())
    if not off <= WEIGHT_REL:
        fails.append(f"weights: {off:.4f} off the rule")
    if not (
        bool((ids[:, cf.PICKS :] == cf.ROUTED).all())
        and float((weights[:, cf.PICKS :].double() - 1.0).abs().max()) < 1e-6
    ):
        fails.append("the shared expert's slot")
    return fails, dict(exact=int(exact.sum()), gap=gap, weights=off)


def changed_routes(state: dict, x: torch.Tensor, ids, weights) -> dict:
    """Routes the check must not pass, each with how the check's reasons for it begin:
    ``ids`` / ``weights`` with one thing changed in the first row. A route with another
    pick carries the rule's weights for its own picks, so that who is picked is all that
    is wrong with it and the rule on the picks is what has to refuse it."""
    score = F.softplus(x.double() @ state["gate.weight"].double().T).sqrt()
    choice = score + state["gate.e_score_correction_bias"].double()

    def by_rule(i):  # the rule's weights on a route's own picks
        w = weights.clone()
        picked = score.gather(1, i[:, : cf.PICKS].long())
        w[:, : cf.PICKS] = (cf.SCALE * picked / picked.sum(1, keepdim=True)).to(w.dtype)
        return w

    out = {}
    i = ids.clone()
    i[0, 0] = int(choice[0].argmin())  # the expert the row's choice ranks last
    out["a pick changed"] = (i, by_rule(i), "picks:")
    # the row's best expert dropped for its 7th: every pick is then at or over the exact 6th
    # score, so a rule on the worst pick alone passes it. (Where the best leads the 7th by
    # less than the band the route is within it, and is no route to refuse.)
    top = choice[0].topk(cf.PICKS + 1)
    if float(top.values[0] - top.values[cf.PICKS]) > BAND:
        i = ids.clone()
        at = (i[0, : cf.PICKS] == int(top.indices[0])).nonzero()
        if at.numel():
            i[0, int(at[0])] = int(top.indices[cf.PICKS])
            out["the best expert dropped for the 7th"] = (i, by_rule(i), "picks:")
    i, w = ids.clone(), weights.clone()
    i[0, 1] = i[0, 0]
    out["a pick twice"] = (i, w, "picks:")
    i, w = ids.clone(), weights.clone()
    w[0, 0] *= 1.1
    out["a weight changed"] = (i, w, "weights:")
    i, w = ids.clone(), weights.clone()
    i[0, cf.PICKS] = 0
    out["the shared expert's slot changed"] = (i, w, "the shared expert's slot")
    return out


def dry(args) -> int:
    """The route check without a GPU: on the rule's own route, and on changed ones."""
    dev, bad = torch.device("cpu"), []
    worst = dict(rows=0, exact=0, gap=0.0, weights=0.0)
    tried = {}  # a changed route -> the steps it was tried on
    steps = make_steps(max(1, args.steps), dev)
    for stage, bias in enumerate(BIASES):
        state = make_router(stage, dev, bias)
        for n, step in enumerate(steps):
            name = f"stage {stage} step {n}"
            ids, weights = route_by_rule(state, step[stage])
            fails, got = check_route(state, step[stage], ids, weights)
            if fails:
                bad.append(f"{name}: the rule's own route fails ({'; '.join(fails)})")
                continue
            worst["rows"] += ROWS
            worst["exact"] += got["exact"]
            worst["gap"] = max(worst["gap"], got["gap"])
            worst["weights"] = max(worst["weights"], got["weights"])
            changed = changed_routes(state, step[stage], ids, weights)
            for what, (i, w, how) in changed.items():
                tried[what] = tried.get(what, 0) + 1
                said = check_route(state, step[stage], i, w)[0]
                if not said:
                    bad.append(f"{name}: a route with {what} passes")
                elif not all(reason.startswith(how) for reason in said):
                    bad.append(
                        f"{name}: a route with {what} is refused for something else "
                        f"({'; '.join(said)})"
                    )
    if not tried.get("the best expert dropped for the 7th"):
        bad.append("no step tried a route with the best expert dropped for the 7th")
    print(
        f"draft FFN route check (dry): the rule's own route in fp32 on bf16 logits over "
        f"{worst['rows']} rows: picks the exact ones on {worst['exact']}, worst "
        f"{worst['gap']:.5f} over the worst pick (bound {BAND}); weights "
        f"{worst['weights']:.2e} off the rule (bound {WEIGHT_REL}); routes with one thing "
        f"changed, each to be refused for that thing alone: "
        + ", ".join(f"{what} ({n} steps)" for what, n in tried.items()),
        flush=True,
    )
    for line in bad:
        print(f"draft FFN route check (dry): {line}", flush=True)
    print(f"draft FFN DRY {'OK' if not bad else 'FAILED'}", flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------- at TP8
def summed(partial: torch.Tensor, group) -> torch.Tensor:
    """A rank's partial sum summed over the ranks, in fp32 on the CPU (a collective: every rank
    calls it at the same point)."""
    total = partial.float().cpu()
    dist.all_reduce(total, group=group)
    return total


def differ_between_ranks(tensors: dict, group, world: int) -> list:
    """The names of ``tensors`` whose bytes are not the same on every rank (a collective)."""
    mine = {
        k: hashlib.sha256(ref.as_bytes(v).cpu().numpy().tobytes()).hexdigest()
        for k, v in tensors.items()
    }
    every = [None] * world
    dist.all_gather_object(every, mine, group=group)
    return sorted(k for k in mine if any(e.get(k) != mine[k] for e in every))


def guard_errors(ffn) -> list:
    """The guard's error words of the launches' sum state, as ``DraftStages.errors`` reads
    them: [] where none is set."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import draft_stage

    words = draft_stage.ffn_errors(ffn)
    return [words] if words else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--steps", type=int, default=4, help="draft steps (each: the three stages)"
    )
    ap.add_argument("--replays", type=int, default=60)
    ap.add_argument("--deadline", type=float, default=20.0, help="the guard's, seconds")
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no GPU: the route check on the rule's own route and on changed ones; no "
        "launch, no experts",
    )
    args = ap.parse_args()
    if args.dry:
        return dry(args)
    if "RANK" not in os.environ:
        sys.exit(
            "check_draft_ffn: run it under torchrun at TP8 (the launch sums over the ranks)"
        )
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != ref.TP:
        sys.exit(f"check_draft_ffn: {world} ranks, the launch is built for TP{ref.TP}")
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    from sgl_amd_mono.deepseek_v4.gfx950.t1 import draft_stage

    if draft_stage.ROWS != ROWS:
        sys.exit(
            f"check_draft_ffn: a draft block of {draft_stage.ROWS} rows, not {ROWS}"
        )
    cf.serve_like_sglang()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl")
    # the launches' CPU collectives (the peer buffer's exchange), as SGLang's TP CPU group
    group = dist.new_group(backend="gloo")

    def say(text):
        if rank == 0:
            print(text, flush=True)

    # ---- one launch object for the three stages, as DraftStages builds, attaches and
    # prepares it (its handles carry the two launches compiled once each, as a served
    # step's do); every rank in one order
    ffn = draft_stage.ffn_launch(ref.TP)
    ffn.attach(
        tp_rank=rank, tp_size=ref.TP, group=group, device=dev, deadline_s=args.deadline
    )
    stages = []
    for stage in range(len(BIASES)):
        state, meta = make_stage(stage, rank, dev)
        handle = draft_stage.ffn_handle(ffn, state, meta)
        stages.append((state, handle, cf.Experts.served(state)))
    steps = make_steps(max(1, args.steps), dev)
    torch.cuda.synchronize()
    dist.barrier(group=group)

    fails, eager = [], []
    host = []  # the host's time inside each stage's two launches, in call order
    worst = dict(rows=0, exact=0, gap=0.0, weights=0.0, cos=1.0, rel=0.0)
    for n, step in enumerate(steps):
        outs = {}
        for stage, (state, handle, experts) in enumerate(stages):
            name = (
                f"draft FFN step {n} stage {stage} "
                f"(bias {str(BIASES[stage]).replace('torch.', '')})"
            )
            x = step[stage]
            out = torch.empty_like(x)
            ref.as_bytes(out).fill_(POISON)
            dist.barrier(group=group)  # the ranks enter the launches together
            entered = time.perf_counter()
            ffn.run_ffn(handle, x, None, out)
            host.append(time.perf_counter() - entered)
            torch.cuda.synchronize()
            ids, weights = (t.clone() for t in ffn.last_route(dev))
            route_fails, got = check_route(state, x, ids, weights)
            # SGLang's experts on the route the launches took, summed over the ranks; twice
            top = StandardTopKOutput(weights, ids, None)
            want = summed(experts(x, top), group)
            again = summed(experts(x, top), group)
            mine = out.float().cpu()
            res = {
                "route": route_fails,
                "moe": [] if cf.close(mine, want) else ["-"],
                "SGLang's experts repeat the step": []
                if cf.close(again, want)
                else ["-"],
                "not the same on every rank": differ_between_ranks(
                    {"route ids": ids, "route weights": weights, "output": out},
                    group,
                    world,
                ),
                "a NaN or an infinity in the output": []
                if bool(torch.isfinite(mine).all())
                else ["-"],
                "guard error words": guard_errors(ffn),
            }
            bad = [k for k, found in res.items() if found]
            say(
                f"{name}: {'FAIL' if bad else 'PASS'} | picks the exact ones on "
                f"{got.get('exact', 0)} of {ROWS} rows, the best expert left out "
                f"{got.get('gap', 0):.5f} over the worst pick; weights "
                f"{got.get('weights', 0):.2e} off the rule; "
                f"moe cos {cf.cos(mine, want):.6f} rel {cf.rel(mine, want):.5f} (SGLang's "
                f"experts again: rel {cf.rel(again, want):.2e})"
                + "".join(f"; {k}: {res[k][:6]}" for k in bad)
            )
            if bad:
                fails.append(
                    f"{name} (rank {rank}): "
                    + "; ".join(f"{k} {res[k][:6]}" for k in bad)
                )
            worst["rows"] += ROWS
            worst["exact"] += got.get("exact", 0)
            worst["gap"] = max(worst["gap"], got.get("gap", 0.0))
            worst["weights"] = max(worst["weights"], got.get("weights", 0.0))
            worst["cos"] = min(worst["cos"], cf.cos(mine, want))
            worst["rel"] = max(worst["rel"], cf.rel(mine, want))
            outs[f"stage {stage}"] = out
        eager.append(ref.snapshot(outs))
    say(
        f"draft FFN worst over {worst['rows']} rows: picks the exact ones on "
        f"{worst['exact']}, {worst['gap']:.5f} over the worst pick (bound {BAND}); weights "
        f"{worst['weights']:.2e} off the rule (bound {WEIGHT_REL}); moe cos "
        f"{worst['cos']:.6f} rel {worst['rel']:.5f} (bounds {cf.COS_MIN} / {cf.REL_MAX})"
    )
    # a launcher's first call compiles it; from then on its compiled function is
    # dispatched (a launch FlyDSL traces again costs tenths of a second of Python)
    first, later = host[: len(stages)], sorted(host[len(stages) :])
    if later:
        say(
            f"draft FFN host time in a stage's two launches: "
            f"{' / '.join(f'{t * 1e3:.0f}' for t in first)} ms at the first step, then "
            f"median {later[len(later) // 2] * 1e3:.2f} ms, worst "
            f"{later[-1] * 1e3:.2f} ms over {len(later)} calls"
        )

    if args.replays:
        # a step's three launches in one graph: the other steps through the same buffers
        bufs = [x.clone() for x in steps[0]]
        out_bufs = [torch.empty_like(x) for x in bufs]

        def load(step):
            for buf, x in zip(bufs, step):
                buf.copy_(x)
            for out in out_bufs:
                ref.as_bytes(out).fill_(POISON)
            torch.cuda.synchronize()

        def run():
            for (_, handle, _), buf, out in zip(stages, bufs, out_bufs):
                ffn.run_ffn(handle, buf, None, out)
            return {f"stage {stage}": out for stage, out in enumerate(out_bufs)}

        dist.barrier(group=group)
        # a warm-up step and the capture: the ranks in step
        replay = ref.Replay(run, load, steps[0])
        differ = 0
        count = max(args.replays, len(steps))
        for i in range(count):
            n = i % len(steps)
            dist.barrier(group=group)
            replayed = replay(steps[n])
            differ += not all(
                ref.same_bytes(replayed[k], eager[n][k]) for k in eager[n]
            )
        errors = guard_errors(ffn)
        say(
            f"draft FFN replay check: {count} replays of a step's {len(stages)} launches "
            f"in one graph over {len(steps)} steps, outputs against the eager launches on "
            f"each step: {differ} mismatching replays; guard error words: {errors}"
        )
        if differ or errors:
            fails.append(
                f"replay (rank {rank}): {differ} replays differ from the eager "
                f"launches, guard error words {errors}"
            )

    # every rank's verdict to every rank
    flag = torch.tensor([len(fails)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
    if fails:
        print(f"draft FFN FAILED on rank {rank} ({len(fails)}): {fails}", flush=True)
    if int(flag.item()):
        return 1
    say(
        f"draft FFN ALL PASS ({len(steps) * len(stages)} eager launches a rank, "
        f"{len(stages)} stages)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
