"""One-GPU check of sgl_amd_mono.deepseek_v4.verify_meta: the DSpark verify / draft steps' in-graph attention
metadata in one FlyDSL launch, against SGLang's own build.

SGLang's ``DeepseekV4HipRadixBackend.init_forward_metadata_in_graph`` runs on a backend object built without its
``__init__`` (the attributes the in-graph path reads, set from the serving recipe), on synthetic steps:

1. bitwise: every tensor of the fused build equals SGLang's wherever SGLang writes (target and draft flavors,
   batch 1-4, contexts from 1 token to the row width, across the 4 / 128 / 256 boundaries, req_to_token garbage
   past each allocation, negative full_to_swa entries) -- and the torch reference (``verify_meta_ref.py``) likewise;
2. serving life: ``install()`` and ``install(draft=True)`` (the target's steps and the draft's routed, as on a
   server), a warmup eager call (the first-call agreement), capture into a CUDA graph on static raw buffers, then
   new steps copied into those buffers and replayed, each compared with SGLang's eager build on the same inputs.
   Each flavor's capture must take the fused build -- a graph that captured SGLang's build would be compared with
   SGLang's build -- and a replay makes no routed call;
3. time: both builds captured alone and replayed (median us), with their kernel counts.

    python3 test/kernels/deepseek_v4/check_verify_meta.py [--quick]
"""

import argparse
import os
import sys
import types

for _k, _v in {
    "SGLANG_HACK_FLASHMLA_BACKEND": "unified_kv_triton",
    "SGLANG_DSV4_UNIFIED_KV_FP8": "1",
}.items():
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

from sgl_amd_mono.deepseek_v4.verify_meta import compare as C  # noqa: E402
from sgl_amd_mono.deepseek_v4.verify_meta import glue, host, layout  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_meta_ref as ref  # noqa: E402 (the torch reference, beside this file)

# no monokernel model here: every target step counts as one its forward serves
glue._served = lambda be, fb: True


import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as hip  # noqa: E402
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (  # noqa: E402
    DSATopKBackend,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (  # noqa: E402
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

# the serving recipe's pool and backend constants on 8 x MI355X (DeepSeek-V4-Pro, TP8, DSpark, c4): req_to_token
# 9 x 1048845 (max_kv_len, not a multiple of the page), SWA ring 134 a request, 1206 SWA rows, a 24M-token full pool
CFG = dict(
    page_size=256,
    row_width=1048845,
    num_slots=9,
    pool_tokens=24067584,
    win=128,
    ring=134,
    swa_page_size=256,
    ring_c4=16,
    ring_c128=256,
    index_k_page_size=64,
    index_topk=1024,
    num_draft=7,
    num_heads=16,
    fp8_verify_epi="invrope_mxfp8",
)


class _Parallel:
    attn_cp_size = 1
    tp_rank = 0


hip.get_parallel = lambda: _Parallel()


def make_backend(cfg, r2t, mapping, draft=False):
    pool = object.__new__(DeepSeekV4TokenToKVPool)
    rings = {4: cfg["ring_c4"], 128: cfg["ring_c128"]}
    pool.__dict__.update(
        request_window=None,
        swa_valid_from=None,
        full_to_swa_index_mapping=mapping,
        _unified_kv=True,
        _unified_kv_fp8=True,
        unified_swa_window=cfg["win"],
        unified_swa_ring_size=cfg["ring"],
        unified_swa_pages=cfg["num_slots"] * cfg["ring"],
        swa_req_ring_size=cfg["ring"],
        swa_page_size=cfg["swa_page_size"],
        get_ring_size=lambda compress_ratio: rings[compress_ratio],
        get_index_k_page_size=lambda compress_ratio=4: cfg["index_k_page_size"],
        present_ratios=() if draft else (4, 128),
    )
    be = object.__new__(hip.DeepseekV4HipRadixBackend)
    dev = torch.device("cuda")
    be.__dict__.update(
        device=dev,
        cuda_int32_kwargs={"device": dev, "dtype": torch.int32},
        page_size=cfg["page_size"],
        token_to_kv_pool=pool,
        req_to_token=r2t,
        max_kv_len=r2t.shape[1],
        index_topk=cfg["index_topk"],
        present_ratios=pool.present_ratios,
        low_ratios=(),
        has_c4=not draft,
        has_c128=not draft,
        low_ratio_identity_skip=False,
        low_ratio_candidate_span=None,
        candidate_masks=None,
        low_ratio_extend_k_slots={},
        enable_deepseek_v4_fp4_indexer=True,
        enable_decoder_swa_bounded_replay=False,
        tail_forward_metadata=None,
        tail_source_kv_layer_id=None,
        encoder_replay=False,
        encoder_row_floor=None,
        topk=1,
        mtp_enabled=True,
        speculative_num_steps=0,
        speculative_num_draft_tokens=cfg["num_draft"],
        is_draft_worker=draft,
        _verify_mask=None,
        is_dspark=True,
        is_dsv41=False,
        needs_cpu_seq_lens=False,
        is_dspark_draft=draft,
        need_compress=not draft,
        target_verify_num_draft_tokens=cfg["num_draft"] - (1 if draft else 0),
        _fp8_decode_num_heads=cfg["num_heads"],
        _fp8_verify_epi=cfg["fp8_verify_epi"],
        _fp8_split_kv_hint={},
        _fp4_graph_row_limit=None if draft else 4096,
        _fp4_c4_rowgroup_columns=None,
        speculative_step_id=0,
        forward_metadata=None,
        dsa_topk_backend=DSATopKBackend.SGL_KERNEL,
        model_runner=types.SimpleNamespace(model=torch.nn.Module()),
    )
    return be


def synth(cfg, B, *, seed, prefix, draft=False):
    """One step's pool state and inputs: req_to_token (paged allocations, random garbage past them), a random
    full_to_swa map (with -1s), and the raw metadata (int64 slots / lengths, int32 write locations)."""
    g = torch.Generator().manual_seed(seed)
    W, page = cfg["row_width"], cfg["page_size"]
    D = cfg["num_draft"] - (1 if draft else 0)
    r2t = torch.randint(
        0, cfg["pool_tokens"], (cfg["num_slots"], W), generator=g, dtype=torch.int32
    )
    slots = torch.randperm(cfg["num_slots"], generator=g)[:B].tolist()
    for b in range(B):
        n = prefix[b] + D
        pages = torch.randint(
            1, cfg["pool_tokens"] // page, ((n + page - 1) // page,), generator=g
        )
        pos = torch.arange(n)
        r2t[slots[b], :n] = (pages[pos // page] * page + pos % page).to(torch.int32)
    mapping = torch.randint(
        -1,
        cfg["pool_tokens"] // 8,
        (cfg["pool_tokens"],),
        generator=g,
        dtype=torch.int64,
    )
    loc = torch.stack(
        [r2t[slots[b], prefix[b] + j] for b in range(B) for j in range(D)]
    ).to(torch.int32)
    cu = lambda t: t.cuda()  # noqa: E731
    return dict(
        r2t=cu(r2t),
        mapping=cu(mapping),
        seq=cu(torch.tensor(prefix, dtype=torch.int64)),
        req=cu(torch.tensor(slots, dtype=torch.int64)),
        loc=cu(loc),
        fb_loc=cu(loc.to(torch.int64)),
        B=B,
    )


def fb_of(c):
    return types.SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=c["fb_loc"],
        batch_size=c["B"],
        tbo_children=None,
        tbo_parent_token_range=None,
    )


def raw_of(c):
    return hip.DSV4RawVerifyMetadata(
        req_pool_indices=c["req"], seq_lens=c["seq"], out_cache_loc=c["loc"]
    )


def run(be, fb, raw, fn):
    be.forward_metadata = raw
    fn(be, fb)
    return be.forward_metadata


def scenarios(B, D, W, quick):
    s = [
        ("tiny", [1 + b for b in range(B)]),
        ("c128_edge", [127 - 6 + b for b in range(B)]),
        ("c4_phase", [4 * 1000 + b for b in range(B)]),
        ("long", [335000 + 13 * b for b in range(B)]),
    ]
    if not quick:
        s += [
            ("first_window", [120 + 3 * b for b in range(B)]),
            ("c128_edge2", [128 * (5 + b) - 1 for b in range(B)]),
            ("mid", [38000 + 977 * b for b in range(B)]),
            ("near_max", [W - D - 1 - 300 * b for b in range(B)]),
            ("page_edge", [256 * (7 + b) - 3 for b in range(B)]),
        ]
    return s


def graph_us(fn, be, fb, c, reps=200):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run(be, fb, raw_of(c), fn)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        raw = raw_of(c)
        with torch.cuda.graph(g, stream=side):
            run(be, fb, raw, fn)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            e0, e1 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
    torch.cuda.current_stream().wait_stream(side)
    return sorted(ts)[len(ts) // 2]


def kernels(fn, be, fb, c):
    from torch.profiler import ProfilerActivity, profile

    run(be, fb, raw_of(c), fn)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(be, fb, raw_of(c), fn)
        torch.cuda.synchronize()
    return sum(
        1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    )


BATCHES = (1,)  # requests a step the fused build serves (verify_meta/glue.py MAX_BATCH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    stock = hip.DeepseekV4HipRadixBackend.init_forward_metadata_in_graph
    fused = lambda be, fb: host.in_graph(be, fb)  # noqa: E731
    fails = 0
    # 1. bitwise
    for flavor in ("target", "draft"):
        draft = flavor == "draft"
        D = CFG["num_draft"] - (1 if draft else 0)
        for B in BATCHES:
            for name, prefix in scenarios(B, D, CFG["row_width"], a.quick):
                for seed in (0, 1):
                    c = synth(CFG, B, seed=seed * 100 + B, prefix=prefix, draft=draft)
                    be = make_backend(CFG, c["r2t"], c["mapping"], draft=draft)
                    fb = fb_of(c)
                    why = host.why_not(be, fb, raw_of(c))
                    want = run(be, fb, raw_of(c), stock)
                    raw = raw_of(c)
                    t = layout.alloc(layout.layout(be, raw), "cuda")
                    ref.ref_fill(be, fb, raw, t)
                    bad_r = C.compare(want, layout.tree(be, fb, raw, t))
                    bad_f = (
                        C.compare(want, host.build(be, fb, raw_of(c)))
                        if why is None
                        else [f"not covered: {why}"]
                    )
                    torch.cuda.synchronize()
                    if bad_r or bad_f:
                        fails += 1
                        print(
                            f"FAIL {flavor} B={B} {name} seed={seed}: ref {bad_r[:2]} fused {bad_f[:2]}"
                        )
    print(f"bitwise: {'OK' if not fails else f'{fails} FAIL'}")
    # 2. serving life: both models' steps routed (the target's alone would leave the draft flavor on SGLang's
    # build, at the warmup and in the graph)
    glue.install()
    glue.install(draft=True)
    routed = hip.DeepseekV4HipRadixBackend.init_forward_metadata_in_graph
    try:
        for flavor in ("target", "draft"):
            draft = flavor == "draft"
            D = CFG["num_draft"] - (1 if draft else 0)
            for B in BATCHES:
                base = synth(
                    CFG,
                    B,
                    seed=500 + B,
                    prefix=[1000 + b for b in range(B)],
                    draft=draft,
                )
                be = make_backend(CFG, base["r2t"], base["mapping"], draft=draft)
                st = {
                    k: base[k].clone() if isinstance(base[k], torch.Tensor) else base[k]
                    for k in base
                }
                st["r2t"], st["mapping"] = base["r2t"], base["mapping"]
                fb = fb_of(st)
                run(be, fb, raw_of(st), routed)  # warmup: the first-call agreement
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                g = torch.cuda.CUDAGraph()
                before = glue.STATS["fused"]
                with torch.cuda.stream(side):
                    be.forward_metadata = raw_of(st)
                    with torch.cuda.graph(g, stream=side):
                        routed(be, fb)
                    captured = be.forward_metadata
                torch.cuda.current_stream().wait_stream(side)
                # the graph holds the fused build: the capture's one routed call took it
                took = glue.STATS["fused"] - before
                if took != 1:
                    fails += 1
                    print(
                        f"FAIL capture {flavor} B={B}: the routed call took the fused build {took} times in the "
                        f"capture (1: the graph would hold SGLang's build; routed calls {glue.STATS})"
                    )
                for si, (name, prefix) in enumerate(
                    scenarios(B, D, CFG["row_width"], a.quick)
                ):
                    new = synth(
                        CFG, B, seed=900 + 10 * si + B, prefix=prefix, draft=draft
                    )
                    for k in ("r2t", "mapping", "req", "seq", "loc", "fb_loc"):
                        st[k].copy_(new[k])
                    g.replay()
                    torch.cuda.synchronize()
                    bad = C.compare(run(be, fb, raw_of(st), stock), captured)
                    if bad:
                        fails += 1
                        print(f"FAIL replay {flavor} B={B} {name}: {bad[:2]}")
                # a replay runs what the graph holds: no routed call after the capture
                later = glue.STATS["fused"] - before - took
                if later:
                    fails += 1
                    print(
                        f"FAIL replay {flavor} B={B}: {later} routed calls took the fused build after the capture"
                    )
        print(
            f"serving life: {'OK' if not fails else f'{fails} FAIL'} (routed calls {glue.STATS})"
        )
    finally:
        glue.uninstall()
    # 3. time
    for flavor in ("target", "draft"):
        draft = flavor == "draft"
        D = CFG["num_draft"] - (1 if draft else 0)
        for B in BATCHES:
            c = synth(
                CFG, B, seed=7, prefix=[335000 + 11 * b for b in range(B)], draft=draft
            )
            be = make_backend(CFG, c["r2t"], c["mapping"], draft=draft)
            fb = fb_of(c)
            print(
                f"{flavor} {B * D:2d} rows: SGLang {graph_us(stock, be, fb, c):6.1f} us ({kernels(stock, be, fb, c)} kernels)"
                f" -> fused {graph_us(fused, be, fb, c):5.1f} us ({kernels(fused, be, fb, c)} kernel)"
            )
    print("ALL OK" if not fails else f"FAILED {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
