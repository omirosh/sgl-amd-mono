# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro cross-layer launch (a layer's back half and the next layer's front
half in ONE launch: a ``post`` launch that runs the next layer's ``pre``, ``gfx950/t1/cross_layer_groups.py``) on gfx950 at
TP8, against the two launches it replaces.

The launch runs layer N's ``post`` span (wo_a, wo_b with the attention's TP8 sum and boundary
B, the router, the experts, the FFN's TP8 sum) and layer N + 1's ``pre`` span (boundary A,
front A / B, the compressor with its state rows and block tails); the next layer's boundary A
reads this launch's own FFN sum. Under torchrun at TP8 (a process a rank), for each of the
launch's four kernels -- this layer routed by the gate or by the token id, the next layer HCA
or CSA -- and 7 rows:

1. the reference: the ``post`` span of layer N, then the ``pre`` span of layer N + 1 fed what
   ``post`` returned (its FFN sum and boundary B's residual / post / comb), both as the glue
   builds and calls them (``layer_launch.host_build``); ``pre``'s own check against SGLang's
   boundary and the stages' own launches is ``check_span.py``;
2. the cross-layer launch through the same glue path (the key ``layer_launch.build`` gives
   it; the next layer's state, step inputs and pools under ``next.``) on the same inputs and a
   copy of the pools as they were: every output of both halves and every pool of the next
   layer, byte for byte; the outputs made from sums over the ranks the same bytes on every
   rank; the launch counts the same on every rank and no guard error word. Every output
   buffer is filled with one byte before each launch: a byte no launch writes compares equal,
   and what an earlier launch left cannot stand in for a value this one did not wait for;
3. the launch in a device graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers and pools, bit for bit
   against the eager launches on those steps (outputs and pools).

``--neg nowait`` runs 2 and 3 on a negative control (``cross_layer_control.py``, beside this
file: the launch built without the front groups' wait for the next layer's A.x; the package
builds no such launch) and exits 0 only if the comparison FAILS on every kernel: a comparison
that passes that build cannot see a missing wait.

The layers, the steps and the pools are made here from the makers of the other checks
(``attn_ref.make_layer``, ``check_ffn.make_layer``, ``check_attn_back.make_step``,
``check_span.make_step``, ``check_attn_comp.make_pools``): no served model, no captured step.
What the ranks share in a served step (the rows, the residual stream, the token ids, the plans
and slots, the replicated weights) is made from seeds without the rank; a rank's shard of the
experts and of the attention's weights from its own.

``--dry``: no GPU, one process: every host built, prepared and bound on CPU (the launch
replaced by a recorder), the steps made; no reference, no launch.

Exit 0: all pass; 1: a check failed; 3: the tree has no cross-layer launch (the reason is
printed).

    torchrun --nproc-per-node 8 test/kernels/deepseek_v4/check_cross_layer.py [--variants 128,4,128h,4h] \
        [--trials 3] [--replays 40] [--neg nowait]
    python3 test/kernels/deepseek_v4/check_cross_layer.py --dry
"""

import argparse
import hashlib
import os
import sys
from types import SimpleNamespace

import attn_ref as ref
import check_attn_back as cb
import check_attn_comp as cc
import check_ffn as cf
import check_span as cs
import torch
import torch.distributed as dist

from sgl_amd_mono.deepseek_v4 import layer_launch as ll

NEXT = "next."
NO_SPAN = 3
POISON = 0xA5  # the byte an output buffer is filled with before a launch
VOCAB = 129280  # the token-id route table's rows (config.vocab_size)
# a variant: (this layer routes by the token id, the next layer's compress ratio)
VARIANTS = {"128": (False, 128), "4": (False, 4), "128h": (True, 128), "4h": (True, 4)}
# outputs made from sums over the ranks: the same bytes on every rank
SUMMED = (
    "ffn_out",
    "B.residual",
    "B.x",
    "B.post",
    "B.comb",
    "next.A.residual",
    "next.A.x",
    "next.A.post",
    "next.A.comb",
)
# what the next layer's pre takes from the previous launch in the two-launch form: this
# launch's own here
HANDED = ("in.hidden_states", "in.prev_residual", "in.prev_post", "in.prev_comb")
# what the glue reads of each half after the launch
READ_AFTER = ("ffn_out", "B.residual", "B.post", "B.comb", "next.A.x", "next.q_out")


class NoLaunch(Exception):
    """The tree has no cross-layer launch to check."""


def ffn_mhc_params(g, dev) -> dict:
    """A layer's mHC parameters of the FFN sublayer and its input norm (``check_span.mhc_params``
    for the attention sublayer: the same shapes and magnitudes under the FFN's names)."""
    a = cs.mhc_params(g, dev)
    return {
        "hc_ffn_fn": a["hc_attn_fn"],
        "hc_ffn_scale": a["hc_attn_scale"],
        "hc_ffn_base": a["hc_attn_base"],
        "post_attention_layernorm.weight": a["input_layernorm.weight"],
    }


def make_layer(
    ratio: int, hashed: bool, rank: int, dev, seed: int, moe: bool = True
) -> tuple:
    """A whole layer on this rank under SGLang's names, as ``layer_launch.layer_state`` hands a
    span: the attention's tensors (``attn_ref.make_layer``), both sublayers' mHC parameters, the
    MoE under ``mlp.`` (``check_ffn.make_layer``: the experts in SGLang's loaded layout) with a
    gate, its bias and -- on a layer routed by the token id -- the route table. ``moe`` False:
    without the MoE (the next layer of a pair: its front half reads none of it)."""
    state, meta = ref.make_layer(ratio, rank, dev, seed)
    shared = torch.Generator(device=dev).manual_seed(
        5200 + 7919 * ratio + 13 * hashed + seed
    )
    state.update(cs.mhc_params(shared, dev))
    state.update(ffn_mhc_params(shared, dev))
    meta = dict(meta)
    meta.update(
        {"ratio": ratio, "hash_route": hashed, "first": False, "attn": dict(meta)}
    )
    if not moe:
        return state, meta
    # check_ffn's seeds and meta: a token-id layer, a gate layer
    mlp, moe_meta = cf.make_layer(1 if hashed else 30, rank, dev)
    mlp["gate.weight"] = (
        torch.randn(cf.ROUTED, cf.HIDDEN, generator=shared, device=dev) * 0.05
    ).to(ref.BF16)
    mlp["gate.e_score_correction_bias"] = (
        torch.randn(cf.ROUTED, generator=shared, device=dev) * 0.01
    ).to(ref.BF16)
    if hashed:  # six different experts a token id
        picks = torch.rand(VOCAB, cf.ROUTED, generator=shared, device=dev)
        mlp["topk.tid2eid"] = picks.topk(cf.PICKS, dim=1).indices.to(torch.int32)
    for name, t in mlp.items():
        state["mlp." + name] = t.contiguous()
    for name in ("mlp.experts.w13_weight", "mlp.experts.w2_weight"):
        # as SGLang marks the experts it loaded through aiter's shuffles
        state[name].is_shuffled = True
    meta["moe"] = moe_meta
    return state, meta


def make_post_step(g, rows: int, dev) -> dict:
    """What ``post`` is handed at a step: the sparse attention's output (MXFP8 rows:
    ``check_attn_back.make_step``), this layer's boundary A handover (the residual stream, post
    and comb, as ``check_span.make_boundary_inputs`` makes the previous layer's) and the rows'
    token ids."""
    step = cb.make_step(g, rows, dev)
    b = cs.make_boundary_inputs(g, rows, dev)
    ids = torch.randint(0, VOCAB, (rows,), generator=g, device=dev, dtype=torch.int64)
    return {
        "xq": step["xq"],
        "xs": step["xs"],
        "positions": step["positions"],
        "wo_a.kwargs": {},
        "A.residual": b["in.prev_residual"],
        "A.post": b["in.prev_post"],
        "A.comb": b["in.prev_comb"],
        "in.input_ids": ids,
    }


def tensors(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, torch.Tensor)}


def cross_inputs(post_ins: dict, pre_ins: dict) -> dict:
    """The cross-layer launch's step inputs: ``post``'s, and the next layer's under ``next.``
    without what the two-launch form hands over (this launch makes it itself)."""
    ins = dict(post_ins)
    skip = HANDED + ("in.input_ids",)
    ins.update({NEXT + k: v for k, v in pre_ins.items() if k not in skip})
    return ins


def this_ratio(hashed: bool, next_ratio: int) -> int:
    """The compress ratio of the layer before a layer of ``next_ratio``: HCA and CSA layers
    alternate; the model's first two layers, routed by the token id, are both HCA."""
    return 4 if next_ratio == 128 and not hashed else 128


def cross_key(ratio: int, hashed: bool, next_ratio: int):
    """The key of a ``post`` launch that runs the next layer's ``pre``, as the glue's build
    makes it."""
    return ll.SpanKey(
        batch=1,
        preset="post",
        ratio=ratio,
        hash_route=hashed,
        tp=ref.TP,
        next_pre=True,
        next_ratio=next_ratio,
    )


def build_hosts(labels: list, neg: str = "") -> tuple:
    """Every host of the variants ``labels``, one a key (two variants can share a ``post`` or a
    ``pre`` kernel), in one order on every rank: ({label: (ratio, hashed, next ratio, (post,
    pre, cross))}, the hosts in build order). ``NoLaunch``: the tree's glue cannot ask for the
    launch (its span key has no ``next_pre``: a tree before the cross-layer form). A tree whose
    glue asks for it and whose template does not build it, or builds it without its variant
    check, is not skipped: the error is raised. ``neg``: the cross-layer launch is the
    negative control's (``cross_layer_control.py``), built here and not by the glue."""
    if "next_pre" not in ll.SpanKey.__dataclass_fields__:
        raise NoLaunch("the glue's span key has no next_pre")
    built, made = {}, {}

    def host_of(what, key):
        if what not in made:
            try:
                if neg and what[0] == "cross":
                    import cross_layer_control

                    made[what] = cross_layer_control.host(key)
                else:
                    made[what] = ll.host_build(key)
            except NotImplementedError as e:
                raise RuntimeError(
                    f"{what}: the glue asks for the launch and the template does not "
                    f"build it ({e})"
                ) from None
        return made[what]

    for label in labels:
        hashed, next_ratio = VARIANTS[label]
        ratio = this_ratio(hashed, next_ratio)
        hosts = (
            host_of(
                ("post", ratio, hashed),
                ll.SpanKey(
                    batch=1, preset="post", ratio=ratio, hash_route=hashed, tp=ref.TP
                ),
            ),
            host_of(
                ("pre", next_ratio),
                ll.SpanKey(batch=1, preset="pre", ratio=next_ratio, tp=ref.TP),
            ),
            host_of(
                ("cross", ratio, hashed, next_ratio),
                cross_key(ratio, hashed, next_ratio),
            ),
        )
        # the launch a server builds: with its own variant check across the ranks (what the glue
        # asks of a build before it serves the form)
        groups = [g.name for g in hosts[2].built.plan.groups]
        if "variant" not in groups:
            raise RuntimeError(
                f"cross-layer {label}: {hosts[2].built.name} is not the launch a server "
                f"builds (no variant check among its groups {groups})"
            )
        built[label] = (ratio, hashed, next_ratio, hosts)
    return built, list(made.values())


def make_variant(
    label: str, built: dict, rank: int, dev, seed: int, trials: int
) -> dict:
    """A variant's two layers prepared on its three hosts, its steps and the next layer's pools
    as they are before a step."""
    ratio, hashed, next_ratio, (hp, hq, hx) = built[label]
    state0, meta0 = make_layer(ratio, hashed, rank, dev, seed)
    state1, meta1 = make_layer(next_ratio, False, rank, dev, seed + 1, moe=False)
    # two layers a variant, each with its own number: the binders keep what they hand over by it
    meta0["layer"] = 40 + 2 * list(VARIANTS).index(label)
    meta1["layer"] = meta0["layer"] + 1
    both = dict(state0)
    both.update({NEXT + k: v for k, v in state1.items()})
    # what the ranks share: one generator a variant, the same on every rank
    g = torch.Generator(device=dev).manual_seed(
        900 + 131 * next_ratio + 17 * hashed + seed
    )
    steps = []
    for n in range(max(1, trials)):
        s0 = make_post_step(g, ref.TOKENS, dev)
        s1 = cs.make_step(
            g, ref.TOKENS, next_ratio, dev, ("all", "none", "some")[n % 3]
        )
        steps.append((s0, s1))
    gate_rows = state1["self_attn.compressor.wkv_gate.weight"].shape[0]
    own = torch.Generator(device=dev).manual_seed(
        77 + 131 * next_ratio + 7 * rank + seed
    )
    return {
        "name": f"cross-layer {label} (this layer ratio {ratio}"
        f"{', token-id route' if hashed else ''}; next ratio {next_ratio})",
        "next_ratio": next_ratio,
        "hosts": (hp, hq, hx),
        "handles": (
            hp.prepare(state0, meta0),
            hq.prepare(state1, meta1),
            hx.prepare(both, dict(meta0, next=meta1)),
        ),
        "steps": steps,
        "before": cc.make_pools(own, next_ratio, gate_rows, True, dev),
    }


def poison(handle) -> None:
    """Every output buffer of a prepared launch filled with ``POISON``."""
    for t in handle.outs.values():
        ref.as_bytes(t).fill_(POISON)


def not_finite(outs: dict) -> list:
    """The floating outputs that hold a NaN or an infinity: a step made here has none (a
    comparison of such bytes says little)."""
    return sorted(
        k
        for k, v in outs.items()
        if v.is_floating_point() and v.dtype.itemsize > 1
        if not bool(torch.isfinite(v.float()).all())
    )


def not_same_on_every_rank(outs: dict, group, world: int) -> list:
    """The outputs made from sums over the ranks whose bytes differ between the ranks."""
    mine = {
        k: hashlib.sha256(ref.as_bytes(outs[k]).cpu().numpy().tobytes()).hexdigest()
        for k in SUMMED
        if k in outs
    }
    every = [None] * world
    dist.all_gather_object(every, mine, group=group)
    return sorted(k for k in mine if any(e.get(k) != mine[k] for e in every))


class Recorder:
    """A built launch that records the parameters it is called with instead of launching."""

    def __init__(self, real, into):
        self._b, self._into = real, into

    def __getattr__(self, n):
        return getattr(self._b, n)

    def __call__(self, values, stream=None):
        self._into.update(values)


def dry(args) -> int:
    """The harness without a GPU: what the three launches are handed and bind, on CPU."""
    dev, bad = torch.device("cpu"), 0
    labels = [v for v in args.variants.split(",") if v]
    try:
        built, _ = build_hosts(labels)
    except NoLaunch as e:
        print(f"cross-layer: no such launch in this tree ({e})", flush=True)
        return NO_SPAN
    for label in labels:
        v = make_variant(label, built, args.rank, dev, args.seed, args.trials)
        seen = {}
        for what, host in zip(("post", "pre", "cross"), v["hosts"]):
            host.state = SimpleNamespace(
                runtime_args=lambda: dict.fromkeys(
                    ("epoch", "scratch", "sym", "peers", "rank", "tl"), 1
                ),
                errors=lambda: [0, 0, 0],
            )
            seen[what] = {}
            if not isinstance(host.built, Recorder):
                host.built = Recorder(host.built, seen[what])
            else:  # a host two variants share
                host.built._into = seen[what]
        hp, hq, hx = v["hosts"]
        handle_p, handle_q, handle_x = v["handles"]
        nr = v["next_ratio"]
        for n, (s0, s1) in enumerate(v["steps"]):
            pools = cc.typed({k: t.clone() for k, t in v["before"].items()})
            o0 = hp.run("post", handle_p, s0, {})
            ins1 = cs.span_inputs(s1, nr)
            ins1.update(
                {
                    "in.hidden_states": o0["ffn_out"],
                    "in.prev_residual": o0["B.residual"],
                    "in.prev_post": o0["B.post"],
                    "in.prev_comb": o0["B.comb"],
                }
            )
            o1 = hq.run("pre", handle_q, ins1, pools)
            ox = hx.run(
                "post",
                handle_x,
                cross_inputs(s0, cs.span_inputs(s1, nr)),
                {NEXT + k: t for k, t in pools.items()},
            )
            want = set(tensors(o0)) | {NEXT + k for k in tensors(o1)}
            lack = sorted(want - set(ox)) + [k for k in READ_AFTER if k not in ox]
            print(
                f"{v['name']} step {n} (dry): parameters bound: post "
                f"{len(seen['post'])}, pre {len(seen['pre'])}, cross "
                f"{len(seen['cross'])}; {s1['_ends']} block ends; {len(ox)} outputs "
                f"of the cross-layer launch for the two launches' {len(want)}"
                + (f"; MISSING {lack}" if lack else ""),
                flush=True,
            )
            bad += bool(lack)
    print(f"cross-layer DRY {'OK' if not bad else 'FAILED'}", flush=True)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="128 / 4: the next layer HCA / CSA; h: this layer routed by the token id",
    )
    ap.add_argument("--trials", type=int, default=3, help="steps a variant")
    ap.add_argument("--replays", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--rank", type=int, default=0, help="--dry: the rank the layers are of"
    )
    ap.add_argument("--deadline", type=float, default=20.0, help="the guard's, seconds")
    ap.add_argument(
        "--neg",
        default="",
        choices=("", "nowait"),
        help="check the negative control (cross_layer_control.py) instead: the "
        "comparison must fail on every kernel",
    )
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no GPU: build, prepare and bind the three launches on CPU (the launch "
        "replaced by a recorder), make the steps; no reference, no launch",
    )
    args = ap.parse_args()
    if args.dry:
        return dry(args)
    if "RANK" not in os.environ:
        sys.exit(
            "check_cross_layer: run it under torchrun at TP8 (the launch sums over the ranks)"
        )
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != ref.TP:
        sys.exit(
            f"check_cross_layer: {world} ranks, the launch is built for TP{ref.TP}"
        )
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
        built, every = build_hosts(labels, args.neg)
    except NoLaunch as e:
        say(f"cross-layer: no such launch in this tree ({e})")
        return NO_SPAN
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
    for label in labels:
        say(
            f"cross-layer {label}: the kernels "
            + ", ".join(h.built.name for h in built[label][3])
        )

    fails, launches, caught = [], 0, {}
    for label in labels:
        v = make_variant(label, built, rank, dev, args.seed, args.trials)
        name, next_ratio, before = v["name"], v["next_ratio"], v["before"]
        (hp, hq, hx), (handle_p, handle_q, handle_x) = v["hosts"], v["handles"]
        steps = v["steps"]
        pools_ref = {k: t.clone() for k, t in before.items()}
        pools_x = {k: t.clone() for k, t in before.items()}
        given_ref = cc.typed(pools_ref)
        given_x = {NEXT + k: t for k, t in cc.typed(pools_x).items()}
        differs = 0  # steps and replays whose bytes differ from the reference's

        def reset(pools):
            for k, t in before.items():
                pools[k].copy_(t)

        def two_launches(s0, s1):
            poison(handle_p)
            poison(handle_q)
            o0 = hp.run("post", handle_p, s0, {})
            ins1 = cs.span_inputs(s1, next_ratio)
            ins1.update(
                {
                    "in.hidden_states": o0["ffn_out"],
                    "in.prev_residual": o0["B.residual"],
                    "in.prev_post": o0["B.post"],
                    "in.prev_comb": o0["B.comb"],
                }
            )
            o1 = hq.run("pre", handle_q, ins1, given_ref)
            out = tensors(o0)
            out.update({NEXT + k: t for k, t in tensors(o1).items()})
            return out

        def one_launch(s0, s1):
            ins = cross_inputs(s0, cs.span_inputs(s1, next_ratio))
            return tensors(hx.run("post", handle_x, ins, given_x))

        eager = []
        for n, (s0, s1) in enumerate(steps):
            reset(pools_ref)
            reset(pools_x)
            dist.barrier(group=group)
            want = ref.snapshot(two_launches(s0, s1))
            torch.cuda.synchronize()
            poison(handle_x)
            dist.barrier(group=group)
            got = ref.snapshot(one_launch(s0, s1))
            torch.cuda.synchronize()
            launches += 1
            differ = sorted(
                k for k in want if k not in got or not ref.same_bytes(got[k], want[k])
            )
            pools_differ = sorted(
                k for k in before if not ref.same_bytes(pools_x[k], pools_ref[k])
            )
            written = {
                k: int((ref.as_bytes(pools_x[k]) != ref.as_bytes(before[k])).sum())
                for k in before
            }
            res = {
                "outputs that differ": differ,
                "pools that differ": pools_differ,
                "a launch that wrote no pool byte": []
                if sum(written.values())
                else ["-"],
                "outputs with a NaN or an infinity": not_finite(want),
                "summed outputs not the same on every rank": not_same_on_every_rank(
                    got, group, world
                ),
                "guard error words": [
                    e for h in (hp, hq, hx) for e in getattr(h, "errors", lambda: [])()
                ],
                "launch counts or errors across the ranks": [
                    r for h in (hp, hq, hx) for r in h.verify(group)
                ],
            }
            if args.neg:  # the control: only whether the comparison sees it
                res = {k: res[k] for k in ("outputs that differ", "pools that differ")}
            bad = [k for k, found in res.items() if found]
            differs += bool(differ or pools_differ)
            say(
                f"{name} step {n}: {'FAIL' if bad else 'PASS'} | {len(want)} outputs "
                f"against the two launches; bytes the launch wrote to the pools {written}"
                + "".join(f"; {k}: {res[k][:6]}" for k in bad)
            )
            if bad and not args.neg:
                fails.append(
                    f"{name} step {n} (rank {rank}): "
                    + "; ".join(f"{k} {res[k][:6]}" for k in bad)
                )
            eager.append((got, {k: t.clone() for k, t in pools_x.items()}))

        if args.replays:
            # the launch in one graph: the other steps through the same input buffers and pools
            buf0, buf1 = (
                {k: t.clone() for k, t in tensors(steps[0][i]).items()} for i in (0, 1)
            )
            fixed0, fixed1 = (
                {
                    k: t
                    for k, t in steps[0][i].items()
                    if not isinstance(t, torch.Tensor)
                }
                for i in (0, 1)
            )

            def load(step):
                reset(pools_x)
                for k, t in buf0.items():
                    t.copy_(step[0][k])
                for k, t in buf1.items():
                    t.copy_(step[1][k])
                poison(handle_x)
                torch.cuda.synchronize()

            def run():
                return one_launch({**fixed0, **buf0}, {**fixed1, **buf1})

            dist.barrier(group=group)
            # a warm-up launch and the capture: the ranks in step
            replay = ref.Replay(run, load, steps[0])
            bad = 0
            count = max(args.replays, len(steps))
            for i in range(count):
                n = i % len(steps)
                dist.barrier(group=group)
                outs = replay(steps[n])
                want_outs, want_pools = eager[n]
                bad += not (
                    all(ref.same_bytes(outs[k], want_outs[k]) for k in want_outs)
                    and all(ref.same_bytes(pools_x[k], want_pools[k]) for k in pools_x)
                )
            errors = [] if args.neg else hx.verify(group)
            differs += bool(bad)
            say(
                f"{name} replay check: {count} replays over {len(steps)} steps, outputs "
                f"and pools against the eager launch on each step: {bad} mismatching "
                f"replays; launch counts or errors across the ranks: {errors}"
            )
            if (bad or errors) and not args.neg:
                fails.append(
                    f"{name} (rank {rank}): {bad} replays differ from the eager "
                    f"launches, {errors}"
                )
        caught[label] = differs

    if args.neg:
        # every rank's verdict to every rank: the check fails where any rank's comparison does
        seen = torch.tensor([caught[lb] > 0 for lb in labels], dtype=torch.int32)
        dist.all_reduce(seen, op=dist.ReduceOp.MAX, group=group)
        missed = [lb for lb, s in zip(labels, seen.tolist()) if not s]
        say(
            f"cross-layer negative control {args.neg}: the comparison failed on "
            f"{len(labels) - len(missed)} of {len(labels)} kernels"
            + (f"; NOT SEEN on {missed}" if missed else " (as it must)")
        )
        return 1 if missed else 0
    # every rank's verdict to every rank
    flag = torch.tensor([len(fails)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
    if fails:
        print(f"cross-layer FAILED on rank {rank} ({len(fails)}): {fails}", flush=True)
    if int(flag.item()):
        return 1
    say(f"cross-layer ALL PASS ({launches} eager steps a rank, {len(labels)} kernels)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
