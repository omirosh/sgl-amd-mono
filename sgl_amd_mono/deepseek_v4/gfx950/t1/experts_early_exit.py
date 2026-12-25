# SPDX-License-Identifier: Apache-2.0
"""The ug and down groups without their dead iterations ("early exit").

The stage launch's ug (``experts.ug_body_15``) unrolls MAXT15 = 5 pair tasks a CTA and masks the ones past the step's task
count; down (``post_ffn.down_tab_rest``) unrolls MAXS = 7 slots a wave the same way. A masked task still waits for
its (out-of-range, zero) loads, runs its MFMAs and, in ug, two CTA barriers, and a step routes about 31 experts,
so most CTAs run 2-3 live ug tasks of 5 and most waves 4 live down slots of 7. Here a live task's or slot's code is exactly round
1's (same loads, same MFMAs in the same order, same epilogue), and the ones after the last live one are not run:
``mid`` / ``out`` are the same bits. The ug's condition is CTA-uniform (the task index), down's wave-uniform (the slot
index; ``down_compute_lds`` has no barrier).
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from sgl_amd_mono.common.ops import uniform
from sgl_amd_mono.common.plan import kernel_sources

from ..stages import route as R
from ..stages.compat import traced
from . import experts as EX
from . import post_ffn as PF

SOURCES = kernel_sources(__name__)


@traced
def ug_chain(c, m, n_tasks, k):
    """Pair task k of this CTA (live): its MFMAs, the next task's loads, its epilogue; then the next task if it is
    live (``EX.ug_body_15``'s order: the next loads go out after this task's MFMAs, before its epilogue)."""
    accs = EX.ug15_mfma(c, m)
    for gu in range_constexpr(2):
        fx.ptr_store(accs[gu], c["red"] + ((c["wave"] * 2 + gu) * 64 + c["lane"]) * 4)
    if const_expr(k + 1 < EX.MAXT15):
        nxt = EX.ug15_meta(c, c["bid"] + EX.BLOCKS * (k + 1), n_tasks)
    gpu.barrier()
    EX.ug15_epilogue(c, m)
    gpu.barrier()
    if const_expr(k + 1 < EX.MAXT15):
        if nxt["live"]:
            ug_chain(c, nxt, n_tasks, k + 1)


@traced
def ug_body_15e(c, n_tasks):
    """``EX.ug_body_15`` with the dead tasks not run."""
    bid = c["bid"]
    if bid < n_tasks:
        m = EX.ug15_meta(c, bid, n_tasks)
        EX.x_quant_store(c["xw"], c["tid"], c["x8l"], c["xsl"])
        gpu.barrier()
        ug_chain(c, m, n_tasks, 0)


def ug_body_e(rcx, tid, u, lane, lv, a, x_cm=0, mid_cm=0):
    """``PF.ug_body`` with ``ug_body_15e``."""
    if const_expr(x_cm):
        xw = PF.x_loads_cm(a["x"], tid, x_cm)
    else:
        xw = EX.x_loads(a["x"], tid)
    R.load_route_table(rcx, lv["rid"], lv["rw"], u % rcx["rc"].copies)
    eid0 = EX.lds_picks(lv["rid"], lane)
    eid, slot, first, n_u = EX.route_lds(eid0, tid, lane, lv["rt"])
    c = {
        "tid": tid,
        "bid": u,
        "lane": lane,
        "wave": uniform(tid // 64),
        "x8l": lv["x8"],
        "xsl": lv["xs"],
        "red": lv["red"],
        "w13": a["w13"],
        "w13s": a["w13s"],
        "mid": a["mid"],
        "mids": a["mids"],
        "x": a["x"],
        "xw": xw,
        "late_h1": True,
        "eid": eid,
        "slot": slot,
        "first": first,
    }
    if const_expr(mid_cm):
        c["mcm"] = mid_cm
    ug_body_15e(c, n_u * EX.PAIRS)


@traced
def _slot(c, ld):
    if ld["live"]:
        EX.down_compute_lds(c, ld)


@traced
def down_tab_rest_e(c, n_u, lds):
    """``PF.down_tab_rest`` with a wave's dead slots (past the step's slot count) not computed."""
    wave = c["wave"]
    ahead = min(EX.DOWN_AHEAD13, EX.MAXS)
    mc = {"tid": c["tid"], "mid": c["mid"]}
    if const_expr("mcm" in c):
        mc["mcm"] = c["mcm"]
    bq = EX.b15_issue(mc)
    EX.b15_store(c, bq)
    gpu.barrier()
    for i in range_constexpr(EX.MAXS):
        j = i + ahead
        if const_expr(j < EX.MAXS):
            lds.append(EX.down_issue_w(c, wave + EX.WAVES * j, n_u))
        _slot(c, lds[i])
        lds[i] = None
    gpu.barrier()
    EX.down_out(c)
