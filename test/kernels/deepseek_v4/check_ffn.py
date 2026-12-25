"""Check the DeepSeek-V4-Pro ``ffn_experts`` launches against SGLang's experts on gfx950.

The launch is the t1 template's experts alone (``gfx950/t1``: the routed experts and the fused shared
expert on a given top-k, a rank's partial sum), whose bodies the post span and the draft's FFN launch run.
The reference is ``aiter.fused_moe`` as a DeepSeek-V4-Pro server calls it, on the same GPU. Each rank
checks, on its own GPU, at one request a step (7 rows):

1. SGLang's experts repeat themselves on the step within the spec's bounds: aiter sums the picks with bf16
   atomic adds, so two runs differ by about 3e-3 (the report says where a repeat is bit for bit);
2. the launch, on the rows, ids and weights SGLang's aiter runner hands ``aiter.fused_moe``, against
   SGLang's partial sum within the spec's bounds (``ffn.moe``);
3. the launches of every step in one graph, captured on a side stream as SGLang captures its decode graphs
   and replayed on other rows through the same buffers, bit for bit against the eager launches (a launch
   the graph did not record would leave its capture-time output in place).

The steps are either made here (the default: random MXFP4 experts in SGLang's loaded layout, random rows,
and a top-k whose rows share experts as real routing does) or captured from a served model (``--cases``, or
``DEEPSEEK_V4_FFN_CASES``): per layer and rank the MoE module's tensors as SGLang loaded them, and per step
the rows, the top-k and the arguments SGLang handed ``aiter.fused_moe``, with its partial sum, which then is
the reference of 1 and 2.

    <cases>/weights/L{layer}/rank{r}.pt          {"state": {name: tensor}, "meta": {...}}
    <cases>/L{layer}/rows{S}/c{step}/rank{r}.pt  {"x", "partial", "fused_moe_kwargs", ...}

Run it under torchrun at TP8 (a process a rank), or as one process on one GPU for one rank (``--rank``).
"""

import argparse
import glob
import os
import sys

import torch
import torch.nn.functional as F

from sgl_amd_mono.deepseek_v4.draft import NUMERICS
from sgl_amd_mono.deepseek_v4.gfx950 import entry
from sgl_amd_mono.deepseek_v4.gfx950.config import V4_PRO_CONFIG as HF_CONFIG

# aiter quantizes a MoE's activations to MXFP8 from this many rows up (A8W4, what the
# kernels compute); below it, it keeps them bf16
A8W4_BOUND_ENV = "AITER_BF16_FP8_MOE_BOUND"
WIDTHS = tuple(b * entry.TOKENS for b in entry.BATCHES)  # a step's rows: 7
COS_MIN, REL_MAX = NUMERICS.bound("ffn.moe.cosine"), NUMERICS.bound("ffn.moe.rel")
HIDDEN = HF_CONFIG["hidden_size"]
INTER = HF_CONFIG["moe_intermediate_size"] // entry.TP  # a rank's shard
ROUTED, PICKS = HF_CONFIG["n_routed_experts"], HF_CONFIG["num_experts_per_tok"]
EXPERTS = (
    ROUTED + HF_CONFIG["n_shared_experts"]
)  # the shared expert fused in as the last
SCALE = 2.5  # config.routed_scaling_factor, which SGLang's top-k folds into the weights
HASH_LAYERS = 3  # config.num_hash_layers: layers 0-2 route by the token id


def close(a, b) -> bool:
    """Within the spec's ``ffn.moe`` bounds."""
    return cos(a, b) > COS_MIN and rel(a, b) < REL_MAX


def cos(a, b):
    return F.cosine_similarity(
        a.float().reshape(-1), b.float().reshape(-1), dim=0
    ).item()


def rel(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


# ---------------------------------------------------------------- SGLang's experts
def serve_like_sglang() -> None:
    """aiter as a DeepSeek-V4-Pro server runs it: MXFP8 activations from the first row (the recipe's
    ``AITER_BF16_FP8_MOE_BOUND=0``, which the spec requires), and SGLang's small-batch sort in aiter's place
    (``AiterRunnerCore`` installs it at startup)."""
    from sglang.kernels.ops.moe.moe_sorting_small import (
        apply_aiter_small_moe_sort_patch,
    )

    os.environ.setdefault(A8W4_BOUND_ENV, "0")
    apply_aiter_small_moe_sort_patch()


class Experts(torch.nn.Module):
    """A layer's experts as SGLang's FusedMoE runs them on gfx950: ``aiter.fused_moe`` on the layer's tensors
    with the arguments SGLang's aiter runner hands it; the rows, ids and weights are each call's own."""

    PER_CALL = ("hidden_states", "topk_weight", "topk_ids")

    def __init__(self, kwargs: dict):
        super().__init__()
        self.kwargs = kwargs

    @classmethod
    def served(cls, state: dict) -> "Experts":
        """With the arguments of a DeepSeek-V4-Pro server (Fp8MoEMethod's MXFP4 experts: per-32 scales,
        the gate / up interleaved layout, SwiGLU clamped at 10, SGLang's sort dispatch policy)."""
        from aiter import ActivationType, QuantType
        from sglang.srt.environ import envs

        w1, w2 = state["experts.w13_weight"], state["experts.w2_weight"]
        w1.is_shuffled = w2.is_shuffled = True  # the marker SGLang tags them with
        return cls(
            dict(
                w1=w1,
                w2=w2,
                quant_type=QuantType.per_1x32,
                activation=ActivationType.Silu,
                w1_scale=state["experts.w13_weight_scale_inv"],
                w2_scale=state["experts.w2_weight_scale_inv"],
                a1_scale=None,
                a2_scale=None,
                bias1=None,
                bias2=None,
                expert_mask=None,
                doweight_stage1=False,
                hidden_pad=0,
                intermediate_pad=0,
                gate_mode="interleave",
                swiglu_limit=10.0,
                moe_sorting_dispatch_policy=(
                    envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get()
                ),
            )
        )

    @classmethod
    def recorded(cls, state: dict, recorded: dict) -> "Experts":
        """With the arguments a served step recorded."""
        return cls(
            {
                name: cls._argument(name, arg, state)
                for name, arg in recorded.items()
                if name not in cls.PER_CALL and name != "nargs"
            }
        )

    @staticmethod
    def _argument(name, arg, state):
        if "py" in arg:
            return arg["py"]
        if "shape" in arg:
            if arg.get("tensor"):  # one of the module's tensors, as SGLang passes it
                t = state[arg["tensor"]]
                dtype = getattr(torch, arg["dtype"].replace("torch.", ""))
                if t.dtype != dtype:
                    t = t.view(dtype)
                if name in ("w1", "w2"):  # the marker SGLang re-tags on its views
                    t.is_shuffled = True
                return t
            if "value" in arg:
                return arg["value"].to(next(iter(state.values())).device)
            raise RuntimeError(
                f"fused_moe {name}: a {arg['shape']} tensor not captured"
            )
        if arg.get("int") is not None and "type" in arg:  # an aiter enum, by its name
            import aiter

            return getattr(aiter, arg["type"])(arg["int"])
        raise RuntimeError(f"fused_moe {name}: cannot rebuild {arg}")

    def forward(self, hidden_states, topk_output, pre_quant_input=None):
        from aiter.fused_moe import fused_moe

        return fused_moe(
            hidden_states=hidden_states,
            topk_weight=topk_output.topk_weights.to(torch.float32),
            topk_ids=topk_output.topk_ids.to(torch.int32),
            **self.kwargs,
        )


# ---------------------------------------------------------------- steps made here
def make_layer(layer: int, rank: int, dev):
    """One layer's MoE tensors on this rank under SGLang's names, the experts in SGLang's loaded layout:
    random MXFP4 values and per-32 E8M0 scales through aiter's shuffles, as Fp8MoEMethod processes the
    checkpoint on gfx950 (gate / up interleaved; 385 experts, the last the fused shared one)."""
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    g = torch.Generator(device=dev).manual_seed(1000 + 7919 * layer + rank)
    u8, fp4, e8m0 = torch.uint8, torch.float4_e2m1fn_x2, torch.float8_e8m0fnu

    def nibbles(*shape):
        return torch.randint(0, 256, shape, generator=g, device=dev, dtype=u8)

    def scales(*shape):  # 2^-9 .. 2^-5: pre-activations of a few units on unit rows
        return torch.randint(118, 123, shape, generator=g, device=dev, dtype=u8)

    w13, s13 = (
        nibbles(EXPERTS, 2 * INTER, HIDDEN // 2),
        scales(EXPERTS, 2 * INTER, HIDDEN // 32),
    )
    w2, s2 = nibbles(EXPERTS, HIDDEN, INTER // 2), scales(EXPERTS, HIDDEN, INTER // 32)
    state = {
        "gate.weight": torch.zeros(ROUTED, HIDDEN, dtype=torch.bfloat16, device=dev),
        "experts.w13_weight": shuffle_weight(
            w13.view(fp4), is_guinterleave=True, gate_up=True
        ),
        "experts.w2_weight": shuffle_weight(
            w2.view(fp4), is_guinterleave=True, gate_up=False
        ),
        "experts.w13_weight_scale_inv": shuffle_scale(
            s13.view(-1, s13.shape[-1]), EXPERTS, True, True
        ).view(e8m0),
        "experts.w2_weight_scale_inv": shuffle_scale(
            s2.view(-1, s2.shape[-1]), EXPERTS, True, False
        ).view(e8m0),
    }
    state = {k: v.contiguous() for k, v in state.items()}
    meta = {  # as layer_state.moe_state gives a launch's prepare
        "layer": layer,
        "rank": rank,
        "is_hash": layer < HASH_LAYERS,
        "shapes": {k: [list(v.shape), str(v.dtype)] for k, v in state.items()},
        "moe": {"num_fused_shared_experts": 1, "reduce_results": True},
        "experts": {"intermediate_pad": 0, "hidden_pad": 0, "reduce_results": False},
        "topk": {},
        "gate": {},
    }
    return state, meta


def make_cases(layer: int, rows: int, rank: int, count: int, dev) -> list:
    """Steps of ``rows`` rows: unit-scale rows, and a top-k as SGLang's router hands the experts (6 routed
    picks a row from a few popular experts, weights summing to the routed scale, then the shared expert at
    weight 1)."""
    g = torch.Generator(device=dev).manual_seed(77 + 131 * layer + 17 * rows + rank)
    popular = torch.rand(ROUTED, generator=g, device=dev) ** 4
    out = []
    for n in range(count):
        x = torch.randn(rows, HIDDEN, generator=g, device=dev).to(torch.bfloat16)
        picks = torch.multinomial(popular.expand(rows, -1), PICKS, generator=g)
        shared = torch.full((rows, 1), ROUTED, device=dev)
        w = torch.rand(rows, PICKS, generator=g, device=dev) + 0.2
        w = w * (SCALE / w.sum(1, keepdim=True))
        out.append(
            dict(
                name=f"L{layer} rows{rows} made{n}",
                x=x,
                ids=torch.cat([picks, shared], 1).to(torch.int32),
                weights=torch.cat([w, torch.ones_like(w[:, :1])], 1),
                partial=None,
            )
        )
    return out


# ---------------------------------------------------------------- steps captured from a server
def load_layer(cases: str, layer: int, rank: int, dev):
    # the captures pickle SGLang's own enums beside the tensors
    d = torch.load(
        f"{cases}/weights/L{layer}/rank{rank}.pt",
        map_location="cpu",
        weights_only=False,
    )
    state = {k: v.to(dev).contiguous() for k, v in d["state"].items()}
    return state, d["meta"]


def load_cases(cases: str, layer: int, rows: int, rank: int, limit: int, dev):
    out = []
    for path in sorted(glob.glob(f"{cases}/L{layer}/rows{rows}/c*/rank{rank}.pt"))[
        :limit
    ]:
        c = torch.load(path, map_location="cpu", weights_only=False)
        rec = c["fused_moe_kwargs"]
        out.append(
            dict(
                name=f"L{layer} rows{rows} {os.path.basename(os.path.dirname(path))}",
                layer=layer,
                rows=rows,
                x=c["x"].to(dev),
                ids=rec["topk_ids"]["value"].to(dev),
                weights=rec["topk_weight"]["value"].to(dev),
                partial=c["partial"].to(dev),
                recorded=rec,
            )
        )
    return out


def kernel_of(batch: int, hashed: bool):
    """The experts' launch of a step shape."""
    key = entry.LayerKey(batch=batch, hash_route=hashed, stages=("ffn_experts",))
    return entry.build_layer(key)


def launch(kernel, handle, x, top):
    """The experts' launch on a step: the rows, ids and weights as SGLang's aiter runner hands
    them to ``aiter.fused_moe``; this rank's partial sum in a new tensor, as SGLang's experts
    return it."""
    x = x.contiguous()
    out = torch.empty_like(x)
    kernel.run(
        handle,
        x,
        top.topk_ids.to(torch.int32).contiguous(),
        top.topk_weights.to(torch.float32).contiguous(),
        out,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.environ.get("DEEPSEEK_V4_FFN_CASES"))
    ap.add_argument("--layers", help="default: 1,30 made here; 1,2,30,31 captured")
    ap.add_argument("--rows", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--max-cases", type=int, default=2, help="per layer and width")
    ap.add_argument("--replays", type=int, default=100)
    ap.add_argument("--rank", type=int, default=0, help="without torchrun")
    args = ap.parse_args()
    captured = bool(args.cases)
    if captured and not os.path.isdir(args.cases):
        sys.exit(f"check_ffn: no captured steps at {args.cases}")
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    serve_like_sglang()
    under_torchrun = "RANK" in os.environ
    rank = int(os.environ["RANK"]) if under_torchrun else args.rank
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    # a hash-routed layer and a learned-routing one: the two keys the entry builds
    layers = [
        int(x)
        for x in (args.layers or ("1,2,30,31" if captured else "1,30")).split(",")
    ]
    widths = [int(x) for x in args.rows.split(",")]

    fails, steps = [], []
    states = {
        L: load_layer(args.cases, L, rank, dev)
        if captured
        else make_layer(L, rank, dev)
        for L in layers
    }
    for rows in widths:
        for L in layers:
            state, meta = states[L]
            if captured:
                cases = load_cases(args.cases, L, rows, rank, args.max_cases, dev)
                if not cases:
                    continue
                experts = Experts.recorded(state, cases[0]["recorded"])
            else:
                cases = make_cases(L, rows, rank, args.max_cases, dev)
                experts = Experts.served(state)
            kernel = kernel_of(rows // entry.TOKENS, bool(meta.get("is_hash")))
            handle = kernel.prepare(state, meta)
            for c in cases:
                # the top-k as SGLang's router hands it to the experts
                top = StandardTopKOutput(c["weights"], c["ids"], None)
                ref = experts(c["x"], top)
                # the reference: the server's own partial sum, else SGLang's experts just now
                want = c["partial"] if captured else experts(c["x"], top)
                out = launch(kernel, handle, c["x"], top)
                torch.cuda.synchronize()
                checks = {
                    "SGLang's experts repeat the step": close(ref, want),
                    "moe": close(out, want),
                }
                bad = [k for k, v in checks.items() if not v]
                print(
                    f"rank {rank} {c['name']}: {'PASS' if not bad else 'FAIL ' + ','.join(bad)} "
                    f"moe cos {cos(out, want):.6f} rel {rel(out, want):.5f} "
                    f"(SGLang's experts again: rel {rel(ref, want):.2e}; exact: "
                    f"{torch.equal(ref, want)})",
                    flush=True,
                )
                fails += [f"{c['name']} {k}" for k in bad]
                steps.append((kernel, handle, c["x"], top))
    if not steps:
        sys.exit(f"check_ffn: no steps for rank {rank}")

    # Every step's launch in one graph, back to back, reading static buffers. A replay round rolls each
    # step's rows (with their top-k) through the buffers and must match the eager launches on those rows.
    bufs = [
        (
            x.clone(),
            StandardTopKOutput(top.topk_weights.clone(), top.topk_ids.clone(), None),
        )
        for _, _, x, top in steps
    ]

    def feed(shift):
        for (xb, tb), (_, _, x, top) in zip(bufs, steps):
            xb.copy_(torch.roll(x, shift, 0))
            tb.topk_weights.copy_(torch.roll(top.topk_weights, shift, 0))
            tb.topk_ids.copy_(torch.roll(top.topk_ids, shift, 0))

    def run_all():
        outs = []
        for (kernel, handle, *_), (xb, tb) in zip(steps, bufs):
            outs.append(launch(kernel, handle, xb, tb))
        return outs

    run_all()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # torch captures on a side stream, as SGLang does: not the default one
    with torch.cuda.graph(graph):
        captured_outs = run_all()
    bad_replays, rounds = 0, 0
    for i in range(args.replays):
        if i % 25 == 0:  # other rows from here on
            feed(1 + i // 25)
            want = [o.clone() for o in run_all()]
        graph.replay()
        if i % 25 in (0, 24) or i == args.replays - 1:
            torch.cuda.synchronize()
            rounds += 1
            bad_replays += sum(
                not torch.equal(a, b) for a, b in zip(captured_outs, want)
            )
    print(
        f"rank {rank} replay check: {args.replays} replays of {len(steps)} launches in one graph, other rows "
        f"every 25 replays, outputs compared {rounds} times with the eager launches: {bad_replays} "
        f"mismatching outputs",
        flush=True,
    )
    if bad_replays:
        fails.append("replay")
    source = f"captured ({args.cases})" if captured else "made here"
    print(f"rank {rank} steps {source}", flush=True)
    if fails:
        print(f"rank {rank} FAILED: {fails}", flush=True)
        sys.exit(1)
    print(f"rank {rank} ALL PASS", flush=True)


if __name__ == "__main__":
    main()
