# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro ``post`` span launch (a layer's back half in one launch, the
glue's ``layer_launch`` / ``span_host``) on gfx950 at TP8, against SGLang's ops.

``post`` starts at wo_a, on the MXFP8 output the sparse attention hands it, and runs wo_b with
the attention's sum over the ranks, boundary B (the attention's deferred hc_post, the FFN's
hc_pre and its input norm: SGLang's ``_prepare_ffn_input``), the router, the experts and the
FFN's sum over the ranks. Under torchrun at TP8 (a process a rank), for a layer routed by the
gate and one routed by the token id, each before an HCA and a CSA layer, and 7 rows (one
request a step) of made-up, non-zero steps:

1. the launch as the glue builds and calls it (``layer_launch.host_build``, ``attach`` on the
   TP group, ``compile``, ``prepare`` on the layer's tensors under SGLang's names, ``run`` on
   the step's inputs as ``LayerForward`` hands them); then, each step, against a chain of
   SGLang's ops on the same inputs:
   - the attention's output: this rank's wo_a and wo_b in float64, rounded once
     (``attn_ref.back``: the reference ``check_attn_back.py`` holds the stage launch to),
     summed over the ranks;
   - boundary B: SGLang's ``apply_mhc_post_pre_boundary`` (aiter's fused post + pre + norm,
     what a gfx950 server runs, with the FFN sublayer's parameters as
     ``_prepare_ffn_input`` passes them) on that output and the step's residual stream: the
     launch's ``B.residual``, ``B.post`` and ``B.comb`` within the bounds of a floating
     tensor (``attn_ref.within``);
   - the route the launch took (its ``route.ids`` / ``route.weights``) against SGLang's rule
     on SGLang's boundary's rows: a gate layer's picks a best six within the router's own
     rounding -- the best expert they leave out no more than the band over the worst one
     picked -- and its weights by the rule (``check_draft_ffn.check_route``); a token-id
     layer's picks the table's, its weights the rule's;
   - the MoE's output: ``aiter.fused_moe`` as a server calls it, on SGLang's boundary's rows
     and the route the launch took, summed over the ranks (a token-id layer's times the
     routed scale, which SGLang applies after its experts there);
   - and what the spec bounds: the residual streams the layer's 4-tuple stands for
     (``layer_launch.streams_out``: SGLang's deferred hc_post) of the launch's tuple against
     the chain's, within the target spec's ``layer.x_out`` bounds, the MoE's output within
     them too;
   the outputs made from sums over the ranks the same bytes on every rank, no NaN, the launch
   counts the same on every rank and no guard error word;
2. the launch in a device graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers, bit for bit against the
   eager launches on those steps.

The layers and the steps are made here from the makers of the other checks
(``check_cross_layer.make_layer`` / ``make_post_step``): no served model, no captured step.

``--dry``: no GPU, one process: the host built, prepared and bound on CPU (the launch replaced
by a recorder), the steps made, and this file's own comparisons run on a route and a tuple made
by the rule (they must pass) and on changed ones (they must fail). No reference op, no launch.

Exit 0: all pass; 1: a check failed; 3: the tree has no ``post`` span (the reason is printed).

    torchrun --nproc-per-node 8 test/kernels/deepseek_v4/check_span_post.py \\
        [--variants 128,4,128h,4h] [--trials 3] [--replays 30]
    python3 test/kernels/deepseek_v4/check_span_post.py --dry
"""

import argparse
import os
import sys
from types import SimpleNamespace

import attn_ref as ref
import check_cross_layer as cl
import check_draft_ffn as cdf
import check_ffn as cf
import check_span as cs
import torch
import torch.distributed as dist
import torch.nn.functional as F

from sgl_amd_mono.deepseek_v4 import layer_launch as ll
from sgl_amd_mono.deepseek_v4 import spec

PRESET = "post"
NO_SPAN = 3
# a variant: (this layer routes by the token id, its compress ratio)
VARIANTS = {"128": (False, 128), "4": (False, 4), "128h": (True, 128), "4h": (True, 4)}
TUPLE = ("ffn_out", "B.residual", "B.post", "B.comb")  # what the layer goes on with
BOUNDARY = TUPLE[1:]
ROUTE = ("route.ids", "route.weights")
# the target spec's bounds on what a layer hands on (its metric: the residual streams)
X_OUT_COS = spec.NUMERICS.bound("layer.x_out.cosine")
X_OUT_REL = spec.NUMERICS.bound("layer.x_out.rel")


def post_key(ratio: int, hashed: bool):
    return ll.SpanKey(batch=1, preset=PRESET, ratio=ratio, hash_route=hashed, tp=ref.TP)


def mlp_of(state: dict) -> dict:
    """The layer's MoE tensors under the MoE's own names (``gate.weight``, ...)."""
    return {k[len("mlp.") :]: v for k, v in state.items() if k.startswith("mlp.")}


# ---------------------------------------------------------------- SGLang's side
def sglang_boundary_b(state: dict, attn: torch.Tensor, step: dict) -> dict:
    """SGLang's boundary B on gfx950 (``_prepare_ffn_input``: the fused post + pre and, where
    the fused op leaves it, the FFN's input norm) on the attention's output ``attn``."""
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
        apply_mhc_post_pre_boundary,
    )

    w = state["post_attention_layernorm.weight"]
    fused = apply_mhc_post_pre_boundary(
        attn,
        step["A.residual"],
        step["A.post"],
        step["A.comb"],
        state["hc_ffn_fn"],
        state["hc_ffn_scale"],
        state["hc_ffn_base"],
        cs.HC,
        ref.EPS,
        ref.EPS,
        cs.POST_MULT,
        cs.SINKHORN,
        w,
        ref.EPS,
        fn_transpose=True,  # as _prepare_ffn_input passes it (aiter takes fn as it is)
    )
    if fused is None:
        raise RuntimeError("SGLang's fused mHC boundary did not run on this device")
    residual, x, post, comb, norm_fused = fused
    if not norm_fused:  # the norm SGLang runs after it (bf16 rows)
        xf = x.float()
        x = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + ref.EPS)).to(ref.BF16)
        x = (x.float() * w.float()).to(ref.BF16)
    return {
        "B.residual": residual,
        "B.x": x,
        "B.post": post.reshape(post.shape[0], cs.HC).float(),
        "B.comb": comb.reshape(comb.shape[0], cs.HC, cs.HC).float(),
    }


def table_route(mlp: dict, x: torch.Tensor, input_ids: torch.Tensor) -> tuple:
    """A token-id layer's route by SGLang's rule in float64: the table's six experts of each
    row's token id, their ``sqrt(softplus(logit))`` scores renormalized to one, and the shared
    expert at 1 / the routed scale (SGLang scales the experts' output by it afterwards):
    (ids int64 [rows, 7], weights float64 [rows, 7])."""
    score = F.softplus(x.double() @ mlp["gate.weight"].double().T).sqrt()
    picks = mlp["topk.tid2eid"][input_ids.long()].long()
    w = score.gather(1, picks)
    w = w / w.sum(1, keepdim=True)
    shared = torch.full_like(picks[:, :1], cf.ROUTED)
    return (
        torch.cat([picks, shared], 1),
        torch.cat([w, torch.full_like(w[:, :1], 1.0 / cf.SCALE)], 1),
    )


def check_table_route(mlp: dict, x, input_ids, ids, weights) -> tuple:
    """A token-id layer's route against the rule: (what failed, the numbers for the report)."""
    want_ids, want_w = table_route(mlp, x, input_ids)
    if tuple(ids.shape) != tuple(want_ids.shape) or ids.shape != weights.shape:
        return [
            f"a route of {tuple(ids.shape)} ids, {tuple(weights.shape)} weights"
        ], {}
    fails = []
    exact = (ids.long().sort(1).values == want_ids.sort(1).values).all(1)
    if not bool(exact.all()):
        fails.append(
            f"picks: not the table's on {int((~exact).sum())} of {ids.shape[0]} rows"
        )
    # the weights by expert, whatever the order of a row's picks
    mine = torch.zeros(
        ids.shape[0], cf.ROUTED + 1, dtype=torch.float64, device=ids.device
    )
    rule = torch.zeros_like(mine)
    mine.scatter_(1, ids.long(), weights.double())
    rule.scatter_(1, want_ids, want_w)
    off = float(((mine - rule).abs() / rule.clamp_min(1e-12))[rule > 0].max())
    if not off <= cdf.WEIGHT_REL:
        fails.append(f"weights: {off:.4f} off the rule")
    return fails, dict(exact=int(exact.sum()), gap=0.0, weights=off)


def check_route(mlp: dict, hashed: bool, x, input_ids, ids, weights) -> tuple:
    """The launch's route against SGLang's rule on the rows ``x``."""
    if hashed:
        return check_table_route(mlp, x, input_ids, ids, weights)
    return cdf.check_route(mlp, x, ids, weights)


def x_out(tup: dict):
    """The residual streams a layer's 4-tuple stands for (the spec's ``layer.x_out``)."""
    return ll.streams_out(tuple(tup[k] for k in TUPLE))


def judge(mine: dict, want: dict) -> dict:
    """The launch's 4-tuple against the chain's: boundary B's tensors within the bounds of a
    floating tensor, the MoE's output and the residual streams within the spec's."""
    res = {}
    for name in BOUNDARY:
        a, b = mine[name], want[name]
        res[f"{name} vs SGLang"] = ref.within(
            a.float().reshape(a.shape[0], -1), b.float().reshape(b.shape[0], -1)
        )
    for name, a, b in (
        ("ffn_out", mine["ffn_out"], want["ffn_out"]),
        ("x_out", x_out(mine), x_out(want)),
    ):
        if a is None or b is None or a.shape != b.shape:
            res[f"{name} vs SGLang"] = {"ok": False, "shape": True}
            continue
        m = ref.within(
            a.float().reshape(a.shape[0], -1), b.float().reshape(b.shape[0], -1), False
        )
        # the spec's bounds, on the whole tensor
        m["ok"] = bool(
            m.get("equal")
            or (m.get("cos", 0.0) >= X_OUT_COS and m.get("rel", 1.0) <= X_OUT_REL)
        )
        res[f"{name} vs SGLang"] = m
    return res


# ---------------------------------------------------------------- the launch
def dry_layer(ratio: int, hashed: bool, rank: int, dev, seed: int) -> tuple:
    """The layer of a ``--dry`` run: ``check_cross_layer.make_layer``'s, with the experts' bank
    all zero in the served shapes. (Its values come through aiter's weight shuffles, which a
    host without AITER does not have; a dry run launches nothing and runs no experts.)"""
    state, meta = cl.make_layer(ratio, hashed, rank, dev, seed, moe=False)
    g = torch.Generator(device=dev).manual_seed(
        5300 + 7919 * ratio + 13 * hashed + seed
    )
    e, i, h, u8 = cf.EXPERTS, cf.INTER, cf.HIDDEN, torch.uint8
    mlp = {
        "gate.weight": (torch.randn(cf.ROUTED, h, generator=g, device=dev) * 0.05).to(
            ref.BF16
        ),
        "gate.e_score_correction_bias": (
            torch.randn(cf.ROUTED, generator=g, device=dev) * 0.01
        ).to(ref.BF16),
        "experts.w13_weight": torch.zeros(e, 2 * i, h // 2, dtype=u8, device=dev),
        "experts.w2_weight": torch.zeros(e, h, i // 2, dtype=u8, device=dev),
        "experts.w13_weight_scale_inv": torch.zeros(
            e * 2 * i, h // 32, dtype=u8, device=dev
        ),
        "experts.w2_weight_scale_inv": torch.zeros(e * h, 16, dtype=u8, device=dev),
    }
    if hashed:  # six different experts a token id
        picks = torch.rand(cl.VOCAB, cf.ROUTED, generator=g, device=dev)
        mlp["topk.tid2eid"] = picks.topk(cf.PICKS, dim=1).indices.to(torch.int32)
    for name, t in mlp.items():
        state["mlp." + name] = t.contiguous()
    for name in ("mlp.experts.w13_weight", "mlp.experts.w2_weight"):
        state[name].is_shuffled = True
    meta["moe"] = {
        "layer": meta.get("layer", 0),
        "rank": rank,
        "is_hash": hashed,
        "shapes": {k: [list(v.shape), str(v.dtype)] for k, v in mlp.items()},
        "moe": {"num_fused_shared_experts": 1, "reduce_results": True},
        "experts": {"intermediate_pad": 0, "hidden_pad": 0, "reduce_results": False},
        "topk": {},
        "gate": {},
    }
    return state, meta


def make_variant(
    label: str, host, rank: int, dev, seed: int, trials: int, layer=cl.make_layer
) -> dict:
    """A variant's layer (``layer``: its maker) prepared on its host, and its steps."""
    hashed, ratio = VARIANTS[label]
    state, meta = layer(ratio, hashed, rank, dev, seed)
    meta["layer"] = 60 + list(VARIANTS).index(label)  # a number of its own a variant
    # what the ranks share: one generator a variant, the same on every rank
    g = torch.Generator(device=dev).manual_seed(1700 + 131 * ratio + 17 * hashed + seed)
    return {
        "name": f"post {label} (ratio {ratio}{', token-id route' if hashed else ''})",
        "hashed": hashed,
        "state": state,
        "handle": host.prepare(state, meta),
        "steps": [cl.make_post_step(g, ref.TOKENS, dev) for _ in range(max(1, trials))],
    }


def build_hosts(labels: list) -> dict:
    """{label: its host}, one host a key, in one order on every rank."""
    made, out = {}, {}
    for label in labels:
        hashed, ratio = VARIANTS[label]
        if (ratio, hashed) not in made:
            made[ratio, hashed] = ll.host_build(post_key(ratio, hashed))
        out[label] = made[ratio, hashed]
    return out


def dry(args) -> int:
    """The harness without a GPU: what the launch is handed and binds, on CPU, and this file's
    comparisons on a route and a tuple made by the rule and on changed ones."""
    dev, bad = torch.device("cpu"), 0
    labels = [v for v in args.variants.split(",") if v]
    try:
        hosts = build_hosts(labels)
    except NotImplementedError as e:
        print(f"{PRESET}: no span in this tree ({e})", flush=True)
        return NO_SPAN
    for label in labels:
        host = hosts[label]
        v = make_variant(
            label, host, args.rank, dev, args.seed, args.trials, layer=dry_layer
        )
        seen = {}
        host.state = SimpleNamespace(
            runtime_args=lambda: dict.fromkeys(
                ("epoch", "scratch", "sym", "peers", "rank", "tl"), 1
            ),
            errors=lambda: [0, 0, 0],
        )
        if not isinstance(host.built, cl.Recorder):
            host.built = cl.Recorder(host.built, seen)
        else:  # a host two variants share
            host.built._into = seen
        mlp = mlp_of(v["state"])
        for n, step in enumerate(v["steps"]):
            outs = host.run(PRESET, v["handle"], step, {})
            lack = [k for k in TUPLE + ROUTE if k not in outs]
            # this file's own comparisons, on rows made here: a route by the rule passes,
            # one with a pick or a weight changed does not; a tuple against itself passes,
            # against one with a row off does not
            g = torch.Generator(device=dev).manual_seed(31 + n)
            x = torch.randn(ref.TOKENS, ref.HIDDEN, generator=g).to(ref.BF16)
            ids_in = step["in.input_ids"]
            if v["hashed"]:
                ids, w = table_route(mlp, x, ids_in)
            else:
                ids, w = cdf.route_by_rule(mlp, x)
            ids, w = ids.to(torch.int32), w.float()
            own, _ = check_route(mlp, v["hashed"], x, ids_in, ids, w)
            other = ids.clone()
            other[2, 0] = (other[2, 0] + 1) % cf.ROUTED
            heavy = w.clone()
            heavy[3, 1] *= 1.2
            caught = [
                bool(check_route(mlp, v["hashed"], x, ids_in, i, ww)[0])
                for i, ww in ((other, w), (ids, heavy))
            ]
            tup = {
                "ffn_out": x,
                "B.residual": torch.randn(
                    ref.TOKENS, cs.HC, ref.HIDDEN, generator=g
                ).to(ref.BF16),
                "B.post": torch.rand(ref.TOKENS, cs.HC, generator=g),
                "B.comb": torch.rand(ref.TOKENS, cs.HC, cs.HC, generator=g),
            }
            off = dict(tup)
            off["ffn_out"] = (x.float() * 1.3).to(ref.BF16)
            same = all(m["ok"] for m in judge(tup, tup).values())
            differs = not judge(off, tup)["ffn_out vs SGLang"]["ok"]
            ok = not lack and not own and all(caught) and same and differs
            print(
                f"{v['name']} step {n} (dry): {len(seen)} parameters bound, outputs "
                f"{sorted(outs)}; the rule's own route passes: {not own}; a changed pick "
                f"and a changed weight are caught: {caught}; a tuple against itself "
                f"passes: {same}; a tuple with the MoE's output 30% off fails: {differs}"
                + (f"; MISSING {lack}" if lack else ""),
                flush=True,
            )
            bad += not ok
    print(f"span {PRESET} DRY {'OK' if not bad else 'FAILED'}", flush=True)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="128 / 4: the layer's compress ratio; h: routed by the token id",
    )
    ap.add_argument("--trials", type=int, default=3, help="steps a variant")
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--rank", type=int, default=0, help="--dry: the rank the layer is of"
    )
    ap.add_argument("--deadline", type=float, default=20.0, help="the guard's, seconds")
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no GPU: build, prepare and bind the launch on CPU (the launch replaced by "
        "a recorder), make the steps, run this file's comparisons on made-up routes and "
        "tuples; no reference op, no launch",
    )
    args = ap.parse_args()
    if args.dry:
        return dry(args)
    if "RANK" not in os.environ:
        sys.exit(
            "check_span_post: run it under torchrun at TP8 (the launch sums over the ranks)"
        )
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != ref.TP:
        sys.exit(f"check_span_post: {world} ranks, the launch is built for TP{ref.TP}")
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    cf.serve_like_sglang()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl")
    # the hosts' CPU collectives (the peer buffers' exchange, verify)
    group = dist.new_group(backend="gloo")
    labels = [v for v in args.variants.split(",") if v]

    def say(text):
        if rank == 0:
            print(text, flush=True)

    # ---- every host built, then attached, then compiled, in one order on every rank
    try:
        hosts = build_hosts(labels)
    except NotImplementedError as e:
        say(f"{PRESET}: no span in this tree ({e})")
        return NO_SPAN
    every = list(dict.fromkeys(hosts.values()))
    for h in every:
        h.attach(
            tp_rank=rank,
            tp_size=ref.TP,
            group=group,
            device=dev,
            deadline_s=args.deadline,
        )
    for h in every:
        getattr(h, "compile", lambda: None)()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    fails = []
    worst = dict(cos=1.0, rel=0.0, moe_cos=1.0, moe_rel=0.0, rows=0, exact=0)
    for label in labels:
        host = hosts[label]
        v = make_variant(label, host, rank, dev, args.seed, args.trials)
        name, hashed, state, handle = v["name"], v["hashed"], v["state"], v["handle"]
        mlp = mlp_of(state)
        experts = cf.Experts.served(mlp)
        say(f"{name}: the kernel {host.built.name}")
        eager = []
        for n, step in enumerate(v["steps"]):
            cl.poison(handle)
            dist.barrier(group=group)  # the ranks enter the launch together
            got = ref.snapshot(cl.tensors(host.run(PRESET, handle, step, {})))
            torch.cuda.synchronize()
            lack = [k for k in TUPLE + ROUTE if k not in got]
            if lack:
                fails.append(f"{name} step {n} (rank {rank}): no {lack}")
                say(f"{name} step {n}: FAIL | the launch gave no {lack}")
                continue
            ids, weights = got["route.ids"], got["route.weights"]
            # ---- the chain of SGLang's ops on the same inputs
            partial = ref.back(state, step["xq"], step["xs"])["partial"]
            attn = cdf.summed(partial, group).to(dev).to(ref.BF16)
            want = sglang_boundary_b(state, attn, step)
            route_fails, route = check_route(
                mlp, hashed, want["B.x"], step["in.input_ids"], ids, weights
            )
            top = StandardTopKOutput(weights.float(), ids.to(torch.int32), None)
            moe = cdf.summed(experts(want["B.x"], top), group)
            if hashed:  # SGLang scales a token-id layer's experts output afterwards
                moe = moe * cf.SCALE
            want["ffn_out"] = moe.to(dev).to(ref.BF16)
            mine = {k: got[k] for k in TUPLE}
            res = judge(mine, want)
            checks = {
                "outside the bounds": [k for k, m in res.items() if not m["ok"]],
                "route": route_fails,
                "outputs with a NaN or an infinity": cl.not_finite(mine),
                "summed outputs not the same on every rank": cl.not_same_on_every_rank(
                    got, group, world
                ),
                "guard error words": list(getattr(host, "errors", lambda: [])()),
                "launch counts or errors across the ranks": host.verify(group),
            }
            bad = [k for k, found in checks.items() if found]
            x = res["x_out vs SGLang"]
            m = res["ffn_out vs SGLang"]
            say(
                f"{name} step {n}: {'FAIL' if bad else 'PASS'} | x_out cos "
                f"{x.get('cos', float('nan')):.6f} rel {x.get('rel', float('nan')):.5f} "
                f"(the spec: {X_OUT_COS} / {X_OUT_REL}); moe cos "
                f"{m.get('cos', float('nan')):.6f} rel {m.get('rel', float('nan')):.5f}; "
                + "; ".join(
                    f"{k}: {ref.brief(res[k + ' vs SGLang'])}" for k in BOUNDARY
                )
                + f"; picks the rule's on {route.get('exact', 0)} of {ref.TOKENS} rows, "
                f"weights {route.get('weights', 0):.2e} off the rule"
                + "".join(f"; {k}: {checks[k][:6]}" for k in bad)
            )
            if bad:
                fails.append(
                    f"{name} step {n} (rank {rank}): "
                    + "; ".join(f"{k} {checks[k][:6]}" for k in bad)
                )
            worst["cos"] = min(worst["cos"], x.get("cos", 0.0))
            worst["rel"] = max(worst["rel"], x.get("rel", float("inf")))
            worst["moe_cos"] = min(worst["moe_cos"], m.get("cos", 0.0))
            worst["moe_rel"] = max(worst["moe_rel"], m.get("rel", float("inf")))
            worst["rows"] += ref.TOKENS
            worst["exact"] += route.get("exact", 0)
            eager.append(got)

        if args.replays and len(eager) == len(v["steps"]):
            # the launch in one graph: the other steps through the same input buffers
            first = v["steps"][0]
            buf = {k: t.clone() for k, t in cl.tensors(first).items()}
            fixed = {k: t for k, t in first.items() if not isinstance(t, torch.Tensor)}

            def load(step):
                for k, t in buf.items():
                    t.copy_(step[k])
                cl.poison(handle)
                torch.cuda.synchronize()

            def run():
                return cl.tensors(host.run(PRESET, handle, {**fixed, **buf}, {}))

            dist.barrier(group=group)
            # a warm-up launch and the capture: the ranks in step
            replay = ref.Replay(run, load, first)
            bad = 0
            count = max(args.replays, len(v["steps"]))
            for i in range(count):
                n = i % len(v["steps"])
                dist.barrier(group=group)
                outs = replay(v["steps"][n])
                bad += not all(ref.same_bytes(outs[k], eager[n][k]) for k in eager[n])
            errors = host.verify(group)
            say(
                f"{name} replay check: {count} replays over {len(v['steps'])} steps, "
                f"outputs against the eager launch on each step: {bad} mismatching "
                f"replays; launch counts or errors across the ranks: {errors}"
            )
            if bad or errors:
                fails.append(
                    f"{name} (rank {rank}): {bad} replays differ from the eager "
                    f"launches, {errors}"
                )

    say(
        f"span {PRESET} worst over {worst['rows']} rows: x_out cos {worst['cos']:.6f} rel "
        f"{worst['rel']:.5f} (the spec: {X_OUT_COS} / {X_OUT_REL}); moe cos "
        f"{worst['moe_cos']:.6f} rel {worst['moe_rel']:.5f}; picks the rule's on "
        f"{worst['exact']} rows"
    )
    # every rank's verdict to every rank
    flag = torch.tensor([len(fails)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
    for f in fails:
        print(f"span {PRESET} FAILED on rank {rank}: {f}", flush=True)
    if int(flag.item()):
        say(f"span {PRESET} FAILED ({int(flag.item())} failures over the ranks)")
        return 1
    say(f"span {PRESET} ALL PASS ({len(labels)} variants, {world} ranks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
