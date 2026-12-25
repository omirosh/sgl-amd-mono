# SPDX-License-Identifier: Apache-2.0
"""One rank's worker for ``test_deepseek_v4_span_guard.py``: a DeepSeek-V4-Pro span launch that
sums over the ranks, in a loop.

With ``SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after`` every rank's kernel carries the stall at
guard site ``site`` (a span's kernel is one build for every rank) and it is armed on that rank
alone, once ``after`` launches of the family have run: its wait there times out, stops its
launch and flags every peer, so each peer's next guarded wait stops too. Each completed launch
appends a line to this rank's progress file. The first launch runs under the default deadline
and ends in a barrier, so the short deadline times a steady state, not a rank that traces its
kernel later than the others. ``--launch cross``: the cross-layer launch (a layer's back half
and the next layer's front half); ``--launch post``: the ``post`` span alone. ``--expect
group:label`` names the wait the injected site must be (the kernel's sites are numbered in
trace order: ``Built.sites``); another wait there exits 4 before any launch. The layers and the
step are ``check_cross_layer.py``'s (random tensors in SGLang's loaded layouts: this test checks the
fail-stop at a wait, not numerics).
"""

import argparse
import os
import sys

import attn_ref as ref
import check_attn_comp as cc
import check_cross_layer as cx
import check_span as cs
import torch
import torch.distributed as dist

from sgl_amd_mono.common import guard
from sgl_amd_mono.deepseek_v4 import layer_launch as ll

FAULT_ENV = "SGLANG_AMD_MONO_FAULT_INJECT"
# the guard floor is 5 s; a short wait so an injected fault fires fast
SHORT_DEADLINE_S = 6.0
WRONG_SITE = 4


def _no_core():
    """Keep this rank's deliberate GPU fault from dumping a core, whatever the host's
    ``core_pattern``; refuse to run where that fails."""
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE = 4
        raise SystemExit(
            f"prctl(PR_SET_DUMPABLE, 0) failed: errno {ctypes.get_errno()}"
        )


def set_deadline(host, seconds: float) -> None:
    """The deadline of the family's waits from the next launch on: the guard's words of the
    family's epoch buffer (``common/guard.py``), between two launches."""
    ticks = guard.deadline_ticks(seconds)
    lo = ticks & 0xFFFFFFFF
    epoch = host.state.epoch
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", default="cross", choices=("cross", "post"))
    ap.add_argument("--variant", default="128", choices=tuple(cx.VARIANTS))
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--init-file", required=True)
    ap.add_argument("--launches", type=int, required=True)
    ap.add_argument("--progress-dir", required=True)
    ap.add_argument("--expect", default="", help="group:label of the injected site")
    args = ap.parse_args()
    _no_core()
    rank, tp = args.rank, args.world_size
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    # a file init method: a port picked in advance can be taken before rank 0 listens on it
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{args.init_file}",
        rank=rank,
        world_size=tp,
    )
    cpu = dist.new_group(backend="gloo")
    hashed, next_ratio = cx.VARIANTS[args.variant]
    ratio = cx.this_ratio(hashed, next_ratio)
    if args.launch == "cross":
        key = cx.cross_key(ratio, hashed, next_ratio)
    else:
        key = ll.SpanKey(batch=1, preset="post", ratio=ratio, hash_route=hashed, tp=tp)
    host = ll.host_build(key)
    # the default deadline covers the first launch (a rank that traces later than the others)
    host.attach(tp_rank=rank, tp_size=tp, group=cpu, device=dev, deadline_s=None)
    host.compile()
    fault = os.environ.get(FAULT_ENV, "")
    if fault and args.expect:
        site = int(fault.split(":")[1])
        owner = host.built.sites.get(site) or {}
        found = f"{owner.get('group')}:{owner.get('label')}"
        if found != args.expect:
            print(
                f"rank {rank}: site {site} of {host.built.name} is {found}, not "
                f"{args.expect}; its waits: "
                + ", ".join(
                    f"{s} {o['group']}:{o['label']}"
                    for s, o in sorted(host.built.sites.items())
                    if o["label"].startswith("wait")
                ),
                flush=True,
            )
            sys.exit(WRONG_SITE)
    torch.cuda.synchronize()
    dist.barrier(group=cpu)  # every rank built and compiled its launch

    rows = ref.TOKENS
    state0, meta0 = cx.make_layer(ratio, hashed, rank, dev, 0)
    meta0["layer"] = 40
    g = torch.Generator(device=dev).manual_seed(900 + 131 * next_ratio + 17 * hashed)
    s0 = cx.make_post_step(g, rows, dev)
    if args.launch == "cross":
        state1, meta1 = cx.make_layer(next_ratio, False, rank, dev, 1, moe=False)
        meta1["layer"] = 41
        both = dict(state0)
        both.update({cx.NEXT + k: v for k, v in state1.items()})
        handle = host.prepare(both, dict(meta0, next=meta1))
        s1 = cs.make_step(g, rows, next_ratio, dev, "some")
        gate_rows = state1["self_attn.compressor.wkv_gate.weight"].shape[0]
        own = torch.Generator(device=dev).manual_seed(77 + 131 * next_ratio + 7 * rank)
        pools = cc.typed(cc.make_pools(own, next_ratio, gate_rows, True, dev))
        ins = cx.cross_inputs(s0, cs.span_inputs(s1, next_ratio))
        given = {cx.NEXT + k: v for k, v in pools.items()}
    else:
        handle = host.prepare(state0, meta0)
        ins, given = s0, {}

    # a flushed line a launch, so the count survives the process's own stop
    path = os.path.join(args.progress_dir, f"rank{rank}.log")
    with open(path, "a", buffering=1) as progress:
        for i in range(args.launches):
            host.run("post", handle, ins, given)
            torch.cuda.synchronize()
            errors = host.errors()
            if errors:
                raise SystemExit(f"rank {rank}: the launch's guard reports {errors}")
            progress.write(f"{i}\n")
            if i == 0:
                # every rank traced and ran its launch under the default deadline
                dist.barrier(group=cpu)
                # time the rest under the short deadline
                set_deadline(host, SHORT_DEADLINE_S)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
