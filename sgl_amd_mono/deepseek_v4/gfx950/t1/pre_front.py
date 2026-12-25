# SPDX-License-Identifier: Apache-2.0
"""t1 (batch 1) phase groups: front A (x quant + wqkv_a) and front B (q_norm + quant + wq_b, CSA also the
indexer's wq_b = 5b, then step 4 by each head's last CTA), the stage launch's ``attn_front`` plan k3 + LASTC.

The bodies are the stage launch's ``stages/attn_front.build_front`` closures ``body_a`` / ``body_b`` moved to module level;
what they closed over (``cfg``) is read from ``c["cfg"]`` (the stage launch's ``_ctx`` puts it there). The helpers they call
are imported from ``stages/attn_front.py`` (the stage launch's file, as it is). ``build_single(cfg, ...)`` wraps a
body in the stage launch's shell so that the machine code can be checked against the stage launch's kernel byte for byte.

Group contract (layer launch):
  - front A: ``n_cta`` 256, task u = the stage launch's ``bid`` (token group u // 128, wqkv_a tile u % 128); no wait;
    gives ``qkv_a`` (plain stores, ``cm_out`` 0). In a layer launch its readers (front B) are later phases: the
    hand-off is the layer's phase completion marks (device-scope stores + mark).
  - front B: ``n_cta`` 256, task u = the stage launch's ``bid`` (wq_b rows 32 u .. 32 u + 31, head u // 16); reads all of
    ``qkv_a`` (every front A task) -- needs front A complete; no wait of its own: each head's 16 tasks count in at
    a monotonic counter (``scratch`` word 64 + 16 h, +16 a launch, never reset) and the one that sees
    ``old % 16 == 15`` runs the head's step 4 (q re-read at device scope); task 255 - t's wave 7 writes token t's
    SWA ring row. Not resident (no wait).
"""

import hashlib
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common.ops import CM_DEV
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_front as AF
from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_front import (
    BLOCKS,
    THREADS,
    FrontConfig,
    _ctx,
    a_prefetch_b,
    a_prefetch_fold,
    a_prefetch_sink,
    a_scale_loads,
    a_weight_loads,
    a_weight_loads_tg,
    a_x_issue,
    a_x_issue16,
    a_x_issue_tg,
    b_dense_ct,
    b_qlora_loads,
    b_qnorm_w,
    b_scale_loads,
    b_weight_loads,
    bd_qlora_loads,
    bd_qnorm_w,
    bd_units,
    head_last,
    head_last_run,
    lastc_pos_issue,
    lds_layout,
    rope_pos_issue,
    rope_rows_issue,
    rope_table_store,
    run_a,
    run_a_tg,
    run_b,
    stamp,
    stamps_out_k3,
)

_STREAM = fx.Stream(None)
SOURCES = kernel_sources(__name__)

ARGS = (
    "x",
    "w1",
    "ws1",
    "qnw",
    "w2",
    "ws2",
    "kvw",
    "cos",
    "sin",
    "pos",
    "loc",
    "kv_pool",
    "kv_rope",
    "qkv",
    "q",
    "qln",
    "ql8",
    "qls",
    "q_out",
    "q_rope",
    "swa_rows",
    "scratch",
    "w2i",
    "ws2i",
    "idxq",
)  # the stage launch's kernel arguments, in its order (``build_front``'s ``names``)


def front_cfg(rows: int, ratio: int, max_pos: int = 1 << 20) -> FrontConfig:
    """The configuration the stage launch's glue builds (``AttnFront._launches``, plan k3, rows <= 14: A | B + step 4)."""
    return FrontConfig(
        rows=rows,
        plan="k3",
        max_pos=max_pos,
        eps_q=1e-6,
        eps_qk=1e-6,
        idx=(ratio == 4),
        prof=False,
        xfirst=False,
        prep4=False,
        now=False,
        xq16=True,
        bdense=True,
        noclamp=True,
        pfb=False,
        early=False,
        tg2=True,
        tg_cm=0,
        tg4=(rows >= 21) and rows >= 8,
        lastc=(rows <= 14),
        lastc_pf=False,
    )


def front_body_a(c):
    """The stage launch's ``body_a``: launch A (x quant + wqkv_a -> qkv_a) on task ``c["bid"]``."""
    cfg = c["cfg"]
    stamp(c, 0)
    if const_expr(cfg.tg2):
        xl = a_x_issue_tg(c)
        w1 = a_weight_loads_tg(c)
        run_a_tg(c, w1, xl)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 2)
            stamps_out_k3(c)
        return
    xl = a_x_issue16(c, 0) if cfg.xq16 else a_x_issue(c, 0)
    rp = rope_pos_issue(c) if cfg.early else None
    wsl = a_scale_loads(c) if cfg.early else None
    w1 = a_weight_loads(c)
    pf = a_prefetch_b(c) if cfg.pfb else None
    rr = []
    run_a(
        c,
        w1,
        xl,
        wsl=wsl,
        after_quant=(lambda: rr.append(rope_rows_issue(c, rp))) if cfg.early else None,
    )
    if const_expr(cfg.early):
        rope_table_store(c, rr[0])
    if const_expr(cfg.pfb):
        a_prefetch_sink(c, a_prefetch_fold(pf))
    if const_expr(cfg.prof):
        gpu.barrier()
        stamp(c, 2)
        stamps_out_k3(c)


def front_body_b(c):
    """The stage launch's ``body_b``: launch B (q_norm + quant + wq_b [+ 5b]) then, with ``lastc``, step 4 by each head's
    last CTA, on task ``c["bid"]``."""
    cfg = c["cfg"]
    poss = None
    if const_expr(cfg.lastc):
        c["cm_out"] = (
            CM_DEV  # q / idx.q device-coherent: the head's last CTA re-reads q
        )
        if const_expr(cfg.lastc_pf):
            poss = lastc_pos_issue(c)
    if const_expr(b_dense_ct(c, 0)):
        units = bd_units(c, 0)
        qv = bd_qlora_loads(c, 0, units)
        qw = bd_qnorm_w(c, units)
    else:
        qv = b_qlora_loads(c, 0)
        qw = b_qnorm_w(c)
    wsl = b_scale_loads(c) if cfg.early else None
    w2 = b_weight_loads(c)
    if const_expr(cfg.prof):
        c["stamps"] = {}
        stamp(c, 3)
    run_b(c, w2, qv, qw, wsl)
    if const_expr(cfg.lastc):
        ropes = head_last(c, poss)
        c["cm_in"] = CM_DEV
        head_last_run(c, ropes)
    if const_expr(cfg.prof):
        gpu.barrier()
        stamp(c, 5)
        stamps_out_k3(c)


BODIES = {"a": front_body_a, "bl": front_body_b}


def front_ctx(cfg, args, lds_base, lay, qnw_f32, kvw_f32):
    """The bodies' ``c`` (the stage launch's ``_ctx``; ``args``: name -> value for ``ARGS``)."""
    d = dict(args)
    d["swa_rows"] = fx.Int32(d["swa_rows"])
    d["_qnw_f32"] = qnw_f32
    d["_kvw_f32"] = kvw_f32
    return _ctx(cfg, d, lds_base, lay)


def front_lds(cfg):
    """(layout: name -> word offset, words): the stage launch's ``lds_layout`` for the build."""
    return lds_layout(cfg.rows, cfg.idx, red_tiles=2 if (cfg.tg2 and cfg.tg4) else 1)


@dataclass(frozen=True)
class FrontGroup:
    """A front phase as a group of a layer launch (see the module docstring)."""

    name: str  # "front_a" | "front_b"
    tag: str  # "a" | "bl"
    n_cta: int
    lds_words: int
    resident: bool
    needs: tuple
    gives: tuple


def groups(cfg, qnw_f32=False, kvw_f32=False):
    lay, words = front_lds(cfg)
    need_b = ("qkv_a", "positions", "swa_loc")
    give_b = (
        "q_lora_norm",
        "q_lora_fp8",
        "q_lora_scale",
        "q",
        "q_out",
        "q_rope",
        "swa_ring_rows",
    ) + (("idx.q",) if cfg.idx else ())
    return (
        FrontGroup("front_a", "a", BLOCKS, words, False, ("A.x",), ("qkv_a",)),
        FrontGroup("front_b", "bl", BLOCKS, words, False, need_b, give_b),
    )


# ---------------------------------------------------------------- one group alone = the stage launch
def build_single(cfg, qnw_f32, kvw_f32, tag, stem="dsv4_ka_front"):
    """The stage launch's ``build_front(cfg, ...)`` launch ``tag`` ("a" | "bl") with the module-level body."""
    S = cfg.rows
    assert cfg.plan == "k3" and cfg.lastc and tag in BODIES
    lay, words = front_lds(cfg)
    keyed = (cfg, qnw_f32, kvw_f32, tag, stem, SOURCES)
    vtag = hashlib.sha256(repr(keyed).encode()).hexdigest()[:6]
    body = BODIES[tag]
    grid = BLOCKS

    @fx.struct
    class Lds:
        w: fx.Array[fx.Int32, words, 16]

    names = ARGS

    def mkargs(vals):
        d = dict(zip(names, vals))
        d["swa_rows"] = fx.Int32(d["swa_rows"])
        d["_qnw_f32"] = qnw_f32
        d["_kvw_f32"] = kvw_f32
        return d

    keyed2 = (keyed, SOURCES, tag, body, grid)

    @flyc.kernel(name=f"{stem}_{tag}_s{S}_{vtag}", known_block_size=[THREADS, 1, 1])
    def kern(
        x: Int64,
        w1: Int64,
        ws1: Int64,
        qnw: Int64,
        w2: Int64,
        ws2: Int64,
        kvw: Int64,
        cos: Int64,
        sin: Int64,
        pos: Int64,
        loc: Int64,
        kv_pool: Int64,
        kv_rope: Int64,
        qkv: Int64,
        q: Int64,
        qln: Int64,
        ql8: Int64,
        qls: Int64,
        q_out: Int64,
        q_rope: Int64,
        swa_rows: Int64,
        scratch: Int64,
        w2i: Int64,
        ws2i: Int64,
        idxq: Int64,
    ):
        _ = keyed2
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds).peek()
        c = _ctx(
            cfg,
            mkargs(
                (
                    x,
                    w1,
                    ws1,
                    qnw,
                    w2,
                    ws2,
                    kvw,
                    cos,
                    sin,
                    pos,
                    loc,
                    kv_pool,
                    kv_rope,
                    qkv,
                    q,
                    qln,
                    ql8,
                    qls,
                    q_out,
                    q_rope,
                    swa_rows,
                    scratch,
                    w2i,
                    ws2i,
                    idxq,
                )
            ),
            lds.w.ptr,
            lay,
        )
        body(c)

    @flyc.jit
    def launch(
        x: Int64,
        w1: Int64,
        ws1: Int64,
        qnw: Int64,
        w2: Int64,
        ws2: Int64,
        kvw: Int64,
        cos: Int64,
        sin: Int64,
        pos: Int64,
        loc: Int64,
        kv_pool: Int64,
        kv_rope: Int64,
        qkv: Int64,
        q: Int64,
        qln: Int64,
        ql8: Int64,
        qls: Int64,
        q_out: Int64,
        q_rope: Int64,
        swa_rows: Int64,
        scratch: Int64,
        w2i: Int64,
        ws2i: Int64,
        idxq: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed2
        _ = keyed
        kern(
            x,
            w1,
            ws1,
            qnw,
            w2,
            ws2,
            kvw,
            cos,
            sin,
            pos,
            loc,
            kv_pool,
            kv_rope,
            qkv,
            q,
            qln,
            ql8,
            qls,
            q_out,
            q_rope,
            swa_rows,
            scratch,
            w2i,
            ws2i,
            idxq,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- the groups of a layer launch
try:  # the assembler's runtime (the layer launch's groups below need it)
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR  # noqa: F401
except ImportError:  # the single-launch builds above do not need it
    LR = None

from aiter.ops.flydsl.kernels import buffer_ops as _bo  # noqa: E402
from flydsl.expr import gpu as _gpu  # noqa: E402,F401

from sgl_amd_mono.common.ops import rsrc as _rsrc  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_front import (  # noqa: E402
    CTR_HEAD,
    HEADS,
    ctiles,
    traced,
)
from sgl_amd_mono.deepseek_v4.gfx950.t1 import (  # noqa: E402  (the shared-argument tables)
    pre_boundary as PM,
)

# the norm weights the service hands the layer are bf16 (the stage launch's glue builds with qnw_f32 = kvw_f32 = False)
QNW_F32 = False
KVW_F32 = False


def front_ctx_k1(c, u, cfg, group):
    """The stage launch's ``_ctx`` from a layer launch's context ``c``: task u in place of the hardware CTA number,
    the group's arguments ``c["a"]``, its LDS struct view ``c["lds"]`` (one i32 array, the stage launch's word layout)."""
    lay, _words = front_lds(cfg)
    a = PM.local_args(group, c["a"], ARGS)
    cc = {
        "cfg": cfg,
        "S": cfg.rows,
        "CT": ctiles(cfg.rows),
        "tid": c["tid"],
        "bid": u,
        "lane": c["lane"],
        "wave": c["wave"],
        "cm_in": 0,
        "cm_out": 0,
        "cm_x": 0,
        "IDX": cfg.idx,
        "QNW_F32": QNW_F32,
        "KVW_F32": KVW_F32,
    }
    for n in ARGS:
        if n in a:
            cc[n] = fx.Int32(a[n]) if n == "swa_rows" else a[n]
        else:  # an argument of the other front group: never read on this group's path
            cc[n] = fx.Int64(0)
    cc["scratch"] = LR.buf(
        c, "frontb_ctr"
    )  # front A clears it, front B counts in it (the only scratch use)
    base = c["lds"].w.ptr
    for k, off in lay.items():
        cc[k] = base + off
    return cc


@traced
def _ctr_clear(tid, scratch, u):
    """Task u < 16 of front A: head u's counter := 0, an agent-scope atomic like front B's increments (the same
    coherence point; the CTA's done mark drains it: gfx9 counts atomics in vmcnt)."""
    if (u < HEADS) & (tid == 0):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            scratch + fx.Int64(4 * CTR_HEAD) + fx.Int64(u) * 64,
        )
        fx.llvm.atomic_xchg(ptr, fx.Int32(0), syncscope="agent")


# ---------------------------------------------------------------- layer 0: front A's FP8 operand from the fp32 x
# SGLang's layer 0 hands wqkv_a the operand aiter's Triton fused_rms_fp8_group_quant made from the fp32 normed x (see
# pre_boundary.L0_X32): per 128 columns m = max(max |x|, 1e-10), scale = m / 448 (IEEE division), q = clamp(x (1 / scale),
# -448, 448) -> E4M3 (RNE), the fp32 scale beside it. The first build's front A reads that fp32 x (boundary A's row
# tasks wrote it to the scratch buffer) instead of quantizing the bf16 A.x: same units, lanes, LDS rows and MFMAs as
# the tg path (a_x_issue_tg / a_x_quant_tg / run_a_tg), only the x words (16 fp32 a unit) and the scale's division.
def a_x_issue_tg32(c, x32):
    """tg, layer 0: the group's x units as 16 fp32 (64 B) each, at device scope (written by this launch)."""
    S, tid = c["S"], c["tid"]
    t0, _nloc, nmax, _nmin = AF.tg_ctx(c)
    r = _rsrc(x32, S * AF.HIDDEN * 4)
    out = []
    for k in range(AF.cdiv(nmax * AF.XU, THREADS)):
        u = tid + THREADS * k
        w = (t0 + u // AF.XU) * AF.HIDDEN + (u % AF.XU) * 16
        out.append(tuple(AF.gld(r, w + 4 * q, 4, CM_DEV) for q in range(4)))
    return out


def a_x_quant_tg32(c, loads):
    """tg, layer 0: the Triton quant of the fp32 x into the stage launch's LDS rows (codes) and scales."""
    tid, lane = c["tid"], c["lane"]
    _t0, nloc, _nmax, nmin = AF.tg_ctx(c)
    for k, ld in enumerate(loads):
        u = tid + THREADS * k
        tl_ = u // AF.XU
        uc = u % AF.XU
        vals = [
            fx.Int32(ld[q][d]).bitcast(fx.Float32) for q in range(4) for d in range(4)
        ]
        amax = abs(vals[0])
        for v in vals[1:]:
            amax = fx.max(amax, abs(v))
        amax = AF.butterfly(amax, (1, 2, 4), fx.max)
        amax = fx.max(amax, fx.Float32(1e-10))
        scale = amax / fx.Float32(
            448.0
        )  # IEEE divisions, as the Triton kernel's (v_div_scale / fmas / fixup)
        inv = fx.Float32(1.0) / scale
        q = [AF.med448(v * inv) for v in vals]
        ws = [
            AF.fp8_pack4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3])
            for i in range(4)
        ]
        live = tl_ < nloc
        tlc = fx.min(tl_, nloc - 1)
        dst = c["xq"] + tlc * AF.X_ROW_W + uc * 4
        if const_expr((k + 1) * THREADS <= nmin * AF.XU):  # full in every group
            fx.ptr_store(fx.Vector.from_elements(ws, fx.Int32), dst)
        else:
            AF.lds_masked_put4(c, live, ws, dst)
        AF.lds_sel_put(
            c, live & (lane % 8 == 0), scale, c["xs"] + tlc * AF.K1 + uc // 8
        )


def run_a_tg32(c, w1, xl):
    """The stage launch's run_a_tg with the layer-0 quant."""
    a_x_quant_tg32(c, xl)
    gpu.barrier()
    AF.stamp(c, 1)
    AF.a_mfma_tg(c, w1)
    gpu.barrier()
    AF.a_store_wave7_tg(c)


@traced
def fronta_body(c, u):
    """Group ``fronta`` (order frontA): wait for A.x (bnda's row tasks), then the stage's launch A on task u, x read
    and qkv_a written at device scope (both are this launch's)."""
    cfg = front_cfg(c["S"], c["key"].ratio)
    cc = front_ctx_k1(c, u, cfg, "fronta")
    cc["cm_x"] = CM_DEV
    cc["cm_out"] = CM_DEV
    if const_expr(cfg.tg2 and not cfg.prof):
        # the wqkv_a tile's loads go out before the wait for A.x. A.x comes from boundary A's 7 row tasks,
        # later than a CTA reaches front A (after its boundary slice); with the weights (114 KB tile, 57 KB a
        # CTA) requested only after the wait, the HBM stream sat behind the hand-off. Same loads, same arithmetic
        # and summation order (the stage launch's run_a_tg on them), only issued earlier: the bits are the stage launch's.
        w1 = a_weight_loads_tg(cc)
        if const_expr(
            PM.in_launch(c, "frontb")
            and c["key"].ratio == 128
            and PM.in_launch(c, "bnda")
        ):
            # front B's task u runs on this CTA later (chained bases, every group 256 tasks, resident
            # rotation: each group's body is straight-line code, so a value made here dominates front B's body).
            # Its wq_b rows (CSA: and the indexer's) are read now, while the CTA waits for A.x with the HBM idle,
            # and front B uses these registers instead of loading them after its own wait.
            pa = PM.local_args("fronta", c["a"], ("pw2", "pw2i"))
            ccb = dict(cc)
            ccb["w2"], ccb["w2i"] = pa["pw2"], pa["pw2i"]
            _STASH.clear()  # nothing from another kernel's trace
            _STASH["w2"] = b_weight_loads(ccb)
        rocdl.sched_barrier(
            0
        )  # keep them ahead of the poll (a wave's loads complete in issue order)
        if const_expr(PM.in_launch(c, "bnda")):
            LR.wait(c, "bnda", u)
        # layer 0 quantizes the fp32 x boundary A's row tasks left in the scratch (SGLang's layer-0 operand)
        x32 = bool(getattr(c["key"], "first", False)) and PM.in_launch(c, "bnda")
        if const_expr(x32):
            xl = a_x_issue_tg32(cc, PM.local_args("fronta", c["a"], ("x32",))["x32"])
        else:
            xl = a_x_issue_tg(cc)
        if const_expr(_fa_comp_stash_on(c)):
            _stash_compp_a(c, u)
        if const_expr(
            PM.in_launch(c, "frontb")
            and c["key"].ratio == 128
            and not PM.in_launch(c, "bnda")
        ):
            # a span that starts at front A (A.x handed in, no wait to hide the loads behind): front B's
            # weights after front A's x, so front A's quantize does not queue behind them
            pa = PM.local_args("fronta", c["a"], ("pw2", "pw2i"))
            ccb = dict(cc)
            ccb["w2"], ccb["w2i"] = pa["pw2"], pa["pw2i"]
            _STASH.clear()
            _STASH["w2"] = b_weight_loads(ccb)
        if const_expr(x32):
            run_a_tg32(cc, w1, xl)
        else:
            run_a_tg(cc, w1, xl)
    else:
        # no boundary A in this span (the need is optional and was dropped): skip the wait (LR.wait
        # raises when every source of a wait was dropped)
        if const_expr(PM.in_launch(c, "bnda")):
            LR.wait(c, "bnda", u)
        front_body_a(cc)
    # front B's head counters start this launch at 0: task h < 16 clears head h's (device scope, before the
    # done mark front B waits for), so ``old % 16 == 15`` finds the head's last task with nothing kept from an
    # earlier launch (the stage launches kept a monotonic counter in a private buffer; a family's scratch is shared)
    _ctr_clear(c["tid"], cc["scratch"], u)


def _gst_dev(r, off, v, cm=0, mask=None):
    """``stages/attn_front.gst`` with device scope where the call gave the default policy."""
    _bo.buffer_store(v, r, off, mask=mask, cache_modifier=cm if cm else CM_DEV)


def swap_gst(fn):
    """Trace time: point attn_front's store helper at ``fn``; returns the previous one."""
    prev = AF.gst
    AF.gst = fn
    return prev


@traced
def frontb_body(c, u):
    """Group ``frontb`` (order frontB): wait for all of qkv_a, then the stage's launch B + step 4 (LASTC) on task u;
    q_lora read at device scope (q / idx.q are written at device scope by the stage launch's LASTC already)."""
    cfg = front_cfg(c["S"], c["key"].ratio)
    cc = front_ctx_k1(c, u, cfg, "frontb")
    cc["cm_in"] = CM_DEV
    # every store of front B at device scope: q_out / q_rope and this step's SWA ring rows are read by the sparse
    # attention in the same launch (attn_half / layer spans); q / idx.q are already (LASTC)
    prev = swap_gst(_gst_dev)
    if const_expr(
        cfg.lastc
        and not cfg.lastc_pf
        and not cfg.early
        and not cfg.prof
        and b_dense_ct(cc, 0)
    ):
        # the stage launch's body_b with the wq_b (CSA: + the indexer's wq_b) loads issued before the wait for
        # front A (they do not depend on it); q_lora and q_norm's weight after it. The same loads and arithmetic
        # (the stage launch's run_b / head_last / head_last_run): the bits are the stage launch's.
        cc["cm_out"] = (
            CM_DEV  # q / idx.q device-coherent: the head's last CTA re-reads q (body_b's lastc)
        )
        w2 = _STASH.pop("w2", None)  # HCA: front A's task on this CTA read them
        if w2 is None:
            # CSA: issued here, ahead of the wait (not behind a poll of every wave: the assembler's wait_issue /
            # wait_done)
            w2 = b_weight_loads(cc)
        rocdl.sched_barrier(0)  # keep them ahead of the poll
        LR.wait(c, "fronta", u)
        units = bd_units(cc, 0)
        qv = bd_qlora_loads(cc, 0, units)
        qw = bd_qnorm_w(cc, units)
        # with compP's weights read below, front B's weight scales are read here, ahead of them (the stage launch's
        # early-path ``b_scale_loads``: the same loads phase_b_mfma makes in its loop). Loaded in the loop they came
        # back only after compP's 36 MB (a wave's loads complete in issue order): front B waited on them.
        wsl = b_scale_loads(cc) if _comp_stash_on(c) else None
        _stash_compp(c, u)
        run_b(cc, w2, qv, qw, wsl)
        ropes = head_last(cc, None)
        cc["cm_in"] = CM_DEV
        if const_expr(_fc_here(c)):
            # the head's step 4 runs in ``frontc`` (after compT on this CTA), not here: the head's last
            # CTA's compP then does not start late (compT's block tails wait for those CTAs' compP). The flag goes
            # there in the carry; the ring rows stay here.
            _lastc_to_carry(c, cc)
            AF.kv_tail(cc)
        else:
            head_last_run(cc, ropes)
    else:
        LR.wait(c, "fronta", u)
        front_body_b(cc)
    swap_gst(prev)


def _fa_comp_stash_on(c):
    """Trace time: front A reads compP's weights for compP's task on this CTA: HCA, resident rotation,
    boundary A and compP in this launch, no attention (the pre spans: the layer / attn_half spans have no VGPRs to
    spare)."""
    rt = c.get("rt") or {}
    n = rt.get("n", {})
    return bool(
        c["key"].ratio == 128
        and "compp" in n
        and "bnda" in n
        and "attn" not in n
        and not rt.get("alone")
    )


def _stash_compp_a(c, u):
    """HCA: compP's 57 KB of weights a task (14.7 MB a launch, HBM-bound) are read here -- after front A's
    own weights came in (its wait for A.x returns behind them) and after its x loads -- while front A
    quantizes x and runs its MFMAs with the HBM idle. compP is
    the next group on this CTA (order compP, task u: chained bases, every group 256 tasks) and uses these registers:
    the same loads (``compp_weight_loads``: instructions, addresses, sizes, cache policy) and arithmetic, so the
    bits are the stage launch's. The CSA counterpart is front B's."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_compressor as PC

    PC._STASH_C.clear()  # nothing from another kernel's trace
    key = c["key"]
    K = PC.comp_consts(PC.comp_cfg(c["S"], key.ratio, key.tokens))
    pa = PM.local_args("fronta", c["a"], FRONT_ARGS_APC)
    rocdl.sched_barrier(
        0
    )  # after front A's x loads (a wave's loads complete in issue order)
    PC._STASH_C["wc"] = PC.compp_weight_loads(u, c["wave"], c["lane"], [pa["pcw0"]], K)
    rocdl.sched_barrier(0)


def _comp_stash_on(c):
    """Trace time: front B reads compP's weights for compP's task on this CTA: CSA, resident rotation,
    compP in this launch right after front B (order frontB + 2: the same task index on the same CTA)."""
    return bool(
        c["key"].ratio == 4 and PM.in_launch(c, "compp") and PM.in_launch(c, "frontb")
    )


def _stash_compp(c, u):
    """CSA: compP's 147 KB of weights a task (HBM-bound) are read here,
    after front B's own loads, while front B computes; compP then uses these registers (the same loads, addresses
    and arithmetic: the bits are the stage launch's)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_compressor as PC

    PC._STASH_C.clear()  # nothing from another kernel's trace
    if const_expr(not _comp_stash_on(c)):
        return
    key = c["key"]
    K = PC.comp_consts(PC.comp_cfg(c["S"], key.ratio, key.tokens))
    pa = PM.local_args("frontb", c["a"], ("pcw0", "pcw1"))
    rocdl.sched_barrier(
        0
    )  # after front B's q_lora / q_norm loads (a wave's loads complete in issue order)
    # only the first 5 of the wave's 18 loads (~10.4 MB over the launch): about what
    # lands while front B computes; the rest compP reads itself. All 18 made front B's LASTC (its vmcnt(0)
    # before the head counter) wait for the whole 37.6 MB.
    PC._STASH_C["wc"] = PC.compp_weight_loads(
        u, c["wave"], c["lane"], [pa["pcw0"], pa["pcw1"]], K, n_first=5
    )
    rocdl.sched_barrier(0)


# ---------------------------------------------------------------- front B's step 4 after compT (CSA, pre spans)
def _fc_here(c):
    """Trace time: front B hands step 4 to ``frontc`` -- CSA, the resident stash path, ``frontc`` in the launch, and
    no attention in it (attention reads q_out in the same launch: there front B keeps its LASTC)."""
    rt = c.get("rt") or {}
    n = rt.get("n", {})
    return bool(
        c["key"].ratio == 4
        and "frontc" in n
        and "attn" not in n
        and not rt.get("alone")
    )


@fx.struct
class LastcCarry:
    flag: fx.Array[fx.Int32, 4, 16]


@traced
def _lastc_to_carry(c, cc):
    """Thread 0: the head-last flag head_last left in LDS misc[0] -> the carry (the task boundary's barrier comes
    before frontc reads it on this CTA)."""
    if c["tid"] == 0:
        fx.ptr_store(fx.ptr_load(cc["misc"]), c["carry"]["lastc"].flag.ptr)


FRONTC_ARGS = ("q", "q_out", "q_rope", "pos", "cos", "sin")


@traced
def frontc_body(c, u):
    """Group ``frontc`` (order compT + 1, 256 tasks, task u on front B's task u's CTA): if front B's task u was its head's
    last (the carry), the head's step 4 (LASTC: ``q_head_wave`` for every token, q re-read at device scope)."""
    if const_expr(_fc_here(c)):
        cfg = front_cfg(c["S"], c["key"].ratio)
        a = PM.local_args("frontc", c["a"], FRONTC_ARGS)
        cc = {
            "cfg": cfg,
            "S": c["S"],
            "tid": c["tid"],
            "lane": c["lane"],
            "wave": c["wave"],
            "bid": u,
            "cm_in": CM_DEV,
            "cm_out": CM_DEV,
            "IDX": cfg.idx,
            "QNW_F32": QNW_F32,
            "KVW_F32": KVW_F32,
        }
        for n in FRONTC_ARGS:
            cc[n] = a[n]
        flag = fx.ptr_load(c["carry"]["lastc"].flag.ptr)
        prev = swap_gst(_gst_dev)
        _frontc_run(cc, flag, u)
        swap_gst(prev)


@traced
def _frontc_run(cc, flag, u):
    S = cc["S"]
    h = u // CTAS_PER_HEAD_B
    if flag == 1:
        for k in range_constexpr(-(-S // 8)):
            t = cc["wave"] + 8 * k
            if t < S:
                AF.q_head_wave(cc, t, h, t < S, None)


CTAS_PER_HEAD_B = BLOCKS // HEADS  # 16 front B tasks a head


def frontc_groups(key):
    """``frontc`` for CSA keys with the resident stash path (else nothing: front B keeps its LASTC)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    if key.ratio != 4:
        return []
    return [
        LA.Group(
            name="frontc",
            order=LA.SEG["compT"] + 1,
            n_cta=BLOCKS,
            lds=None,
            args=PM.decl_args("frontc", FRONTC_ARGS),
            body=frontc_body,
            needs=(),
            gives=(),
            resident=False,
        )
    ]


class FrontcBinder:
    """``frontc``'s arguments: front B's q (an output of front B's binder) -- the rest are shared names."""

    extra_bytes = 0

    def outputs(self, key):
        return {}

    def static(self, key, state, meta):
        return {}

    def step(self, key, ins, pools, outs):
        return {"q": outs.get("frontb.q")}


def front_lds_struct(cfg):
    _lay, words = front_lds(cfg)

    @fx.struct
    class FrontLds:
        w: fx.Array[fx.Int32, words, 16]

    return FrontLds


FRONT_ARGS_A = ("x", "w1", "ws1", "qkv")
# front A's own copies of the wq_b pointers (kernel parameters fronta_pw2 / fronta_pw2i, bound by the
# fronta binder wrapper registered below; pre_binders / SHARED untouched)
FRONT_ARGS_APF = FRONT_ARGS_A + ("pw2", "pw2i")
# values one group's trace hands a later group's trace on the same CTA (the resident placement, the one the hosts
# build: task u of every group runs on the same CTA)
_STASH: dict = {}
FRONT_ARGS_B = tuple(n for n in ARGS if n not in ("scratch", "x", "w1", "ws1"))
# front B's own pointers to compP's pre-shuffled weight copies (CSA; bound by the frontb binder wrapper)
FRONT_ARGS_BPC = ("pcw0", "pcw1")
# front A's own pointer to compP's pre-shuffled weight copy (HCA; bound by the fronta binder wrapper)
FRONT_ARGS_APC = ("pcw0",)


def front_groups(key):
    """``fronta`` (256 tasks: token group u // 128, wqkv_a tile u % 128) and ``frontb`` (256 tasks: wq_b rows
    32 u .. 32 u + 31, head u // 16; step 4 by each head's last task). Neither is resident (no wait inside)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    S = key.batch * key.tokens
    cfg = front_cfg(S, key.ratio)
    lds = front_lds_struct(cfg)
    # front A's path reads x, w1, ws1, qkv (tg2: a_x_issue_tg, a_weight_loads_tg, a_mfma_tg, phase_a_store_tg);
    # front B's reads the rest (bdense + lastc: q_lora prep, wq_b (+ 5b), q / idx.q, step 4, the ring rows)
    # layer 0's front A reads the fp32 x boundary A's row tasks wrote (pre_boundary.L0_X32)
    l0 = bool(getattr(key, "first", False)) and not bool(
        getattr(key, "skip_bnd_a", False)
    )
    args_a = PM.decl_args(
        "fronta",
        FRONT_ARGS_APF
        + (("x32",) if l0 else ())
        + (FRONT_ARGS_APC if key.ratio == 128 else ()),
    )
    args_b = PM.decl_args(
        "frontb",
        FRONT_ARGS_B + (FRONT_ARGS_BPC if key.ratio == 4 else ()),
        i32=("swa_rows",),
    )
    gives_b = [
        LA.Give("q_out", "buffer", nbytes=0, arg="q_out", readers=("attn",)),
        LA.Give("q_rope", "buffer", nbytes=0, arg="q_rope", readers=("attn",)),
        LA.Give("swa_ring", "pool", nbytes=0, arg="kv_pool", readers=("attn",)),
    ]
    if cfg.idx:
        gives_b.append(
            LA.Give("idx.q", "buffer", nbytes=0, arg="idxq", readers=("comp", "compt"))
        )
    return [
        LA.Group(
            name="fronta",
            order=LA.SEG["frontA"],
            n_cta=BLOCKS,
            lds=lds,
            args=args_a,
            body=fronta_body,
            # optional: a span that starts at front A (the next layer of a cross-layer launch) has no
            # boundary A -- A.x is then an input written by the previous launch, the need is dropped, the wait a no-op
            needs=(LA.Need("bnda", PM.bnda_rows(key), label="A.x", optional=True),),
            gives=(
                LA.Give("qkv_a", "buffer", nbytes=0, arg="qkv", readers=("frontb",)),
                # front B's head counters (words 64 + 16 h), cleared here every launch, counted by front B
                LA.Give(
                    "frontb_ctr",
                    "buffer",
                    nbytes=4 * (CTR_HEAD + 16 * HEADS),
                    readers=("frontb",),
                ),
            ),
            resident=False,
        ),
        LA.Group(
            name="frontb",
            order=LA.SEG["frontB"],
            n_cta=BLOCKS,
            lds=lds,
            args=args_b,
            body=frontb_body,
            needs=(LA.Need("fronta", "all", label="qkv_a"),),
            gives=tuple(gives_b),
            resident=False,
            # the head-last flag to frontc (CSA, the stash path)
            carry=(
                (
                    LA.Carry(
                        "lastc",
                        lds=LastcCarry,
                        writer="frontb",
                        readers=("frontc",),
                        task_map=lambda u: u,
                    ),
                )
                if key.ratio == 4
                else ()
            ),
        ),
    ]


class _FrontaPrefetchBinder:
    """Pre's fronta binder plus the wq_b pointers front A reads front B's rows from (``pw2`` / ``pw2i``:
    the same tensors front B's binder binds as w2 / w2i)."""

    def __init__(self, inner):
        self.inner = inner
        self.extra_bytes = getattr(inner, "extra_bytes", 0)

    def outputs(self, key):
        return self.inner.outputs(key)

    def static(self, key, state, meta):
        d = dict(self.inner.static(key, state, meta) or {})
        d["pw2"] = state["self_attn.wq_b.weight"]
        d["pw2i"] = (
            state["self_attn.indexer.wq_b.weight"]
            if key.ratio == 4
            else state["self_attn.wq_b.weight"]
        )
        made = 0
        if key.ratio == 128:
            # compP's weight copy (HCA) -- the tensor compP's binder binds as w0
            sh, made = _comp_shuf(key, state)
            d["pcw0"] = sh[0]
        self.extra_bytes = int(getattr(self.inner, "extra_bytes", 0) or 0) + made
        return d

    def step(self, key, ins, pools, outs):
        return self.inner.step(key, ins, pools, outs)


def _comp_shuf(key, state):
    """compP's pre-shuffled weight copies of this layer (``stages/attn_comp_stage.CompStage.prepare``'s, looked up in
    the same per-tensor slot under the same layout key, made there if front B's binder runs first: one copy a layer).
    Returns (copies, bytes made here: 0 when the copy already existed)."""
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp as AC
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp_stage as ACS
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_binders

    st = pre_binders._comp_stage(key)
    ws = {"w0": state[ACS.W0].contiguous()}
    if st.ratio == 4:
        ws["w1"], ws["w2"] = state[ACS.W1].contiguous(), state[ACS.W2].contiguous()
    lay = ("split", st.cfg.comp, st.cfg.icomp)
    ptrs = tuple(int(w.data_ptr()) for w in ws.values())
    per = ACS._shuf_slot(ws["w0"])
    got = per.get((lay, ptrs))
    made = 0
    if got is None:
        got = AC.shuffle_split(st.cfg, ws)
        per[(lay, ptrs)] = got
        made = sum(t.numel() * t.element_size() for t in got)
    return got, made


class _FrontbPrefetchBinder:
    """Pre's frontb binder plus compP's weight copies (``pcw0`` / ``pcw1``, CSA: the tensors compP's
    binder binds as w0 / w1)."""

    def __init__(self, inner):
        self.inner = inner
        self.extra_bytes = getattr(inner, "extra_bytes", 0)

    def outputs(self, key):
        return self.inner.outputs(key)

    def static(self, key, state, meta):
        d = dict(self.inner.static(key, state, meta) or {})
        made = 0
        if key.ratio == 4:
            sh, made = _comp_shuf(key, state)
            d["pcw0"], d["pcw1"] = sh[0], sh[1]
        # span_host adds a binder's extra_bytes after its static(): the copy is counted by whichever binder made it
        # (compP's CompStage.prepare then finds it and reports 0)
        self.extra_bytes = int(getattr(self.inner, "extra_bytes", 0) or 0) + made
        return d

    def step(self, key, ins, pools, outs):
        return self.inner.step(key, ins, pools, outs)


def register():
    """Register front A / front B with the assembler (``span_plan.register``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import pre_binders

    pre_binders.register_binders()
    try:
        from sgl_amd_mono.deepseek_v4 import span_host

        b = span_host.BINDERS.get("fronta")
        if b is not None and not isinstance(b, _FrontaPrefetchBinder):
            span_host.register_binder("fronta", _FrontaPrefetchBinder(b))
        b = span_host.BINDERS.get("frontb")
        if b is not None and not isinstance(b, _FrontbPrefetchBinder):
            span_host.register_binder("frontb", _FrontbPrefetchBinder(b))
    except ImportError:
        pass
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA

    LA.register(LA.SEG["frontA"], LA.SEG["frontB"], front_groups)
    LA.register(LA.SEG["compT"] + 1, LA.SEG["compT"] + 1, frontc_groups)
    try:
        from sgl_amd_mono.deepseek_v4 import span_host

        span_host.register_binder("frontc", FrontcBinder())
    except ImportError:
        pass


__all__ = [
    "front_cfg",
    "front_body_a",
    "front_body_b",
    "front_ctx",
    "front_lds",
    "groups",
    "build_single",
    "AF",
]
