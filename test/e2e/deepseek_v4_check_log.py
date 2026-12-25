# SPDX-License-Identifier: Apache-2.0
"""What the check server's log has to show (``TestMonokernelCheck``): no server, no GPU.

Under ``SGLANG_AMD_MONO_CHECK=1`` every eager verify step is checked: each layer's
launches, then the layer's own forward on the same inputs, and every rank logs a line
with what it measured (``layer_launch.LayerForward._checked``). A *call* here is one
layer of one verify step: the k-th such line of a layer on each rank.

What can be held, and what cannot. SGLang's own router's picks are not a function of
the layer's input: on a row whose sixth and seventh scores are close its ranks pick
differently from each other and from the launch's router (the model's README,
Numerics, has what was measured), and the two MoE outputs then differ by an expert,
far more than rounding. So:

  1. Values are held where the reference is defined: the residual (no routing in it)
     and ``x_out`` of a call that every rank's two routers routed alike -- a call in
     which no rank's line names a row in ``rows routed differently``. There the
     bounds the spec declares hold, on the call's tensor as the spec declares them
     (tier 2). The rows routed alike of the other calls are counted, not bounded
     (S1, S8): by row the tail is long.
  2. A row routed differently is not compared in value. Its route is held instead:
     the launch's picks are a best six of SGLang's rule in float64 on the launch's own
     router rows, within what the launch's arithmetic can move a score by (R).
  3. The rest is a guard on a rate or on a median, against the pooled rate of the
     check runs so far (tier 3): a count's cap is the smallest c with
     P(count > c) <= FALSE_ALARM for a count whose mean is the pooled rate times the
     size of the run that is judged and whose variance is wider than a Poisson
     count's by what the runs differ by among themselves and by what the pooled
     rate, a count itself, is uncertain by (``guard_cap``). The guards are regression
     guards and bound no numerics. Extremes are in the facts, not judged.

The levels are read in two tiers. A check server's medians follow the context's
length: up to 4,096 tokens the layers with the ratio-4 compressor and the indexer
attend to every compressed position, past it to the INDEX_TOPK 1024 their indexer
selects, and in those layers the launches' distance from the layer's own forward
steps up there -- as that forward's distance from itself does, run a second time on
the same inputs (the model's README, Numerics, has what was measured). So the serving
test notes where each request's lines are in the log
(``<log>.requests.json``: the segments, each with its tier), ``tiered`` reads the
lines with their segment and tier, and S2, S3's median and S9 are computed and held
for the steps up to 4,096 tokens and for those past it apart. The hard conditions hold
every call; the counts and the two shares are over the whole run (the steps past
4,096 tokens are four of the test's twenty-two requests': too few events for caps of
their own). Lines without a tier -- a log read whole with ``parse`` -- are of the
first tier.

``parse(log)`` reads the check lines. ``judge(lines, bounds, layers, ranks,
token_routed)`` holds them and returns ``(failures, facts)``: the failures as sentences
that begin with the condition's name (none: the log is what the test wants), the facts
for the record. ``log_failures(log, ...)`` holds what is not a check line (N, W).

Tier 1, hard, no number to tune
  A   every layer has lines, of every rank, as many of each; a call's lines say one
      verdict; every line carries all its figures
  B   every figure is finite
  D   a layer the model routes by the token id has no row routed differently
  G1  a check that disagrees gives one of two reasons: rows of the MoE's output, or
      ``post`` / ``comb`` over the first-step threshold
  R   every row of every call of a layer the gate routes: the launch's route gap at
      most ROUTE_GAP, and its picks a row's routed picks and the shared slot
  N   (the log) no ``next-pre check DIFFERS``, and a ``next-pre check`` that says
      ``bit for bit`` for every pair of layers, call and rank
  W   (the log) none of the fall-back lines
Tier 2, hard, the declared bounds
  T1  the residual of every call within the spec's bounds
  T2  ``x_out`` of every call that every rank routed alike within the spec's bounds
Tier 3, guards
  S1  rows of the MoE's output outside the first-step bounds, of the rows routed alike
  S2  the median relative error of the MoE's output over the calls routed alike; the
      largest layer's such median (a tier at a time)
  S3  calls with ``post`` over POST_HIGH; the median ``post`` (a tier at a time)
  S4  of the calls with a row some rank routed differently, those whose check
      disagrees or whose ``x_out``, as a tensor, is outside the spec's bounds: what
      the two routers' differences show (in a call routed alike the same events are
      T2's, S1's and S3's)
  S6  the largest rank's share of rows routed differently, in the gate's layers
  S7  the share of calls routed alike; every layer has one
  S8  rows of ``x_out`` over X_TAIL in relative error, of the rows routed alike
  S9  the median and the 99th percentile of the residual's relative error (a tier at
      a time)

What a failure of the launches trips:
  a layer not on its launches, a rank that did not check, a cut log        A
  a NaN                                                                    B
  a wrong shape, a guard word, a launch that raised, a family's verify,
  the residual or the pair out of bounds at the check (the line's reason)  G1
  the attention, a boundary, the compressor, the front                     T1, S9; S3
  the MoE on every row: a layout, weights, a scale, a rank's partial sum   T2 where it is large; S2, S1
  the MoE on some rows of many steps                                       S1, S8
  the route by the token id                                                D
  the gate router: a pick it should not make                               R; grossly S6, S7
  the cross-layer launch off its two launches, or not run                  N
  a call that fell back to SGLang's forward                                W, A

What it cannot see: an error confined to rows whose route differs from every rank's
SGLang while the route itself is legitimate (the launch has no such path: its experts
do not know that a row's route is contested); an error of the experts under about half
of S1's rate, or one that moves S2's median by less than a tenth (a third in the tier
past 4,096); the route's weights
(the kernel tests hold them); whatever shows only on a server with decode graphs,
where no check runs.

A row *routed alike* is a row no rank names; a call routed alike has no named row.
``legacy=True`` reads a log written before the lines named their rows (before
``rows routed differently``): the rows routed alike are then the rows of the calls in
which every rank says ``route rows differ 0/7``, a line's ``rows off`` stands for S1's
rows, and S8 and R (which need the rows and the route's gaps) are not held. The
serving test never asks for it.
"""

from __future__ import annotations

import math
import re

# R: the launch's route gap, a row. The band the kernel tests declare
# (check_draft_ffn.BAND); a row's own bound, which the line prints beside the gap, reached
# 0.0111 on one of the test's requests and 0.0077 on the others in the eight calibration runs
ROUTE_GAP = 0.02
# the first-step bounds a line's "rows off" counts against (layer_launch.CHECK_BOUNDS)
FIRST_STEP = {"cos": 0.999, "rel": 0.05}
# S3: a call's ``post`` over this is counted
POST_HIGH = 0.008
# S8: a row of ``x_out`` routed alike over this relative error is counted
X_TAIL = 0.02
# a guard's false-alarm probability on a server that is as the pooled runs were
FALSE_ALARM = 1e-4

# Tier 3's figures, all in this one place. They are of the eight whole runs of
# this test's own requests there were on 12-17 (MI355X, TP8, the kernels this
# tree's; 410 to 427 checked steps a run, 204,167 calls of 7 rows, 26,474 of them
# in the steps past 4,096 tokens of context) and are recomputed when there are
# more: from whole runs alone, a sample of a run shows a mechanism and sets no
# number. A count and a level follow a request's length, so they are of these
# requests and of no others (the model's README, Numerics, has what a prompt's
# length does).
#
# A count: the pooled events O, the pooled exposure N (rows or calls) and the
# dispersion d, how many times a Poisson count's variance a run's count varies by.
# d is the larger of two readings, each at its upper 80 % bound. By request: the
# steps of a request are Poisson and a request's rate moves from run to run (S1
# 1.10, S8 1.21, S3 1.03, S4 1.65). By whole run: Pearson's chi-square of the eight
# runs' counts over the 20 % point of a chi-square with 7 degrees of freedom (S1
# 1.54, S8 3.63, S3 2.46, S4 1.28) -- the reading by request does not see a run
# whose requests are all high or all low together. ``guard_cap`` makes a run's cap
# from the three.
RATES = {
    # S1: rows of ffn_out outside the first-step bounds, of the rows routed alike on
    # every rank (157 to 190 a run of 162,446 to 169,196 rows: 0.106 %)
    "ffn_rows_outside": (1401, 1325585, 1.6),
    # S3: calls with post over POST_HIGH, of all calls (20 to 41 a run of 25,010 to
    # 26,047: 0.131 %)
    "post_high": (267, 204167, 2.5),
    # S4: calls whose check disagrees or whose x_out, as a tensor, is outside the
    # spec's bounds, of the calls with a row some rank routed differently (125 to 150
    # a run of 9,500 to 10,031 such calls: 1.43 %)
    "route_shown": (1117, 78180, 1.7),
    # S8: rows of x_out over X_TAIL, of the rows routed alike on every rank (186 to
    # 244 a run: 0.130 %)
    "x_rows_tail": (1720, 1325585, 3.7),
}
# A level: the eight runs' mean and 7.49 of their standard deviations -- the 1e-4 point
# of a t distribution with 7 degrees of freedom (7.06) times sqrt(1 + 1/8), a new run
# against the mean of eight -- rounded up to the unit a check line prints in. A
# median is over its level only when fewer than half of its calls are at or under
# the level (a 99th percentile: fewer than 99 %; the largest layer's median: half of
# one layer's calls), so that share is held to the same rule -- 7.49 of its own
# standard deviations over the runs away from that point -- and a level that leaves
# less is raised to the first printed value that leaves it: three levels of the tier
# past 4,096 were. And no level is under the largest run and one printed unit: a
# reading is a median or a percentile of printed figures, and eight runs can read the
# same (they did not here).
LEVELS = {
    # S6: the largest rank's share of rows routed differently, gate layers (3.12 to
    # 3.24 %)
    "routed_share": 0.0349,
    # S7: the calls routed alike on every rank, of all calls: at least (60.8 to
    # 62.4 %)
    "alike_share": 0.577,
}
# The tiers the levels below are read in: the side of the indexer's selection a step's
# context is on (``deepseek_v4_check_requests.tier`` gives a request's, the serving
# test writes it with the request's segment of the log)
TIERS = ("up to 4,096", "past 4,096")
# A tier's levels, over the tier's calls (177,693 and 26,474 in the eight runs); a
# level a tier's table leaves out is not held in that tier
TIER_LEVELS = {
    "up to 4,096": {
        # S2: the median relative error of ffn_out over the calls routed alike
        # (measured 0.0120 to 0.0124), and the largest layer's (0.0265 to 0.02705)
        "ffn_median": 0.0134,
        "ffn_layer_median": 0.0286,
        # S3: the median post (0.00034 to 0.00035)
        "post_median": 0.00039,
        # S9: the residual's relative error: the median (0.0009 to 0.0010) and the
        # 99th percentile (0.0059 to 0.0061)
        "residual_median": 0.0014,
        "residual_p99": 0.0066,
    },
    "past 4,096": {
        # S2 (0.01185 to 0.0132; the largest layer's 0.0327 to 0.0334, layer 20's in
        # every run): both raised by the shares
        "ffn_median": 0.0170,
        "ffn_layer_median": 0.0353,
        # S3 (0.00048 to 0.00053)
        "post_median": 0.00063,
        # S9 (the median 0.0015 to 0.0016; the 99th percentile 0.0093 to 0.0095, its
        # level raised by the shares)
        "residual_median": 0.0020,
        "residual_p99": 0.0102,
    },
}

NUM = r"([0-9.eE+-]+|nan|inf)"
LINE = re.compile(
    r"TP(\d+) PID\d+\] monokernel deepseek_v4_hip: layer (\d+), 1 x 7 rows: "
    r"first-step check (agrees on every rank|DISAGREES)(.*)"
)
# (a name with a suffix -- ffn_out_same_route -- is another figure)
CLOSE = {
    name: re.compile(rf"(?:: |; ){name} cos {NUM} rel {NUM}(?: rows off (\d+)/(\d+))?")
    for name in ("ffn_out", "residual", "x_out")
}
ABS = {name: re.compile(rf"(?:: |; ){name} max abs {NUM}") for name in ("post", "comb")}
ROUTE = re.compile(r"route rows differ (\d+)/(\d+)")
UNSEEN = "route not seen"
# the rows a rank's two routers picked differently, then a tensor row by row: every
# row's cosine, then every row's relative error
OTHER_ROWS = re.compile(r"; rows routed differently (none|\d+(?:,\d+)*)")
EACH = rf"((?:{NUM[1:-1]})(?:,(?:{NUM[1:-1]}))*)"
ROWS_OF = {
    name: re.compile(rf"; {name}_rows cos {EACH} rel {EACH}")
    for name in ("ffn_out", "x_out")
}
# the route held to SGLang's rule: each row's gap of the launch's picks, of this rank's
# SGLang picks, and the launch's row's own bound; whether the launch's picks are a
# row's routed picks and the shared slot
GAPS = re.compile(rf"; route_gap_rows ours {EACH} ref {EACH} bound {EACH}")
GAP_NONE = "; route_gap_rows none (a layer routed by the token id)"
GAP_UNSEEN = "; route_gap_rows not seen"
PICKS = re.compile(r"; route_picks ours (ok|rows [0-9,]+: [^;)]*)")
# what a rank that disagrees says of itself, before "; measured:"
LOCAL = re.compile(r"^ \(this rank: (.*?)\); (?:measured: |every-call check: )")
ROWS = re.compile(
    r"ffn_out: rows within bounds \d+/\d+ \(need \d+\), "
    r"worst row cos ([0-9.]+) rel [0-9.]+"
)
# G1: the two reasons a check may disagree for
REASONS = (
    ROWS,
    re.compile(rf"(?:post|comb): max abs {NUM}"),
)
OTHER_RANK = "agrees; another rank does not"
# N, W: what is not a check line
NEXT_PRE = re.compile(r"next-pre check: [^\n]* bit for bit")
NEXT_PRE_DIFFERS = "next-pre check DIFFERS"
FALLBACKS = (
    "the launches did not take a call",
    "a post launch ran without the next layer's pre",
    "keeps SGLang's build (",
)


def parse(log: str) -> list[dict]:
    """The log's check lines, in the log's order. Of each: ``rank``, ``layer``, ``ok``
    (the verdict), ``why`` (what a rank that disagrees says of itself), ``unseen``
    (the line says the route was not seen) and what the rank measured -- ``ffn``,
    ``residual``, ``x`` as (cosine, relative error, rows outside the first-step
    bounds), ``post``, ``comb`` (largest difference), ``routed`` and ``rows`` (the
    rows its two routers picked differently, of the step's), ``other`` (which rows
    those are), ``ffn_rows`` and ``x_rows`` (the two tensors row by row: every row's
    cosine, every row's relative error), ``gap``, ``gap_ref``, ``gap_bound`` (a row's
    route gap of the launch's picks, of this rank's SGLang picks, the launch's row's
    own bound), ``picks`` (True: the launch's picks are a row's routed picks and the
    shared slot; else what the line says of them), ``gap_none`` (the line says the
    layer is routed by the token id and has no scores) and ``gap_unseen`` (it says a
    side's rows were not seen). A figure the line does not carry is None."""
    lines = []
    for rank, layer, verdict, rest in LINE.findall(log):
        line = {"rank": int(rank), "layer": int(layer), "ok": verdict != "DISAGREES"}
        local = LOCAL.match(rest)
        line["why"] = local.group(1) if local else None
        for key, name in (("ffn", "ffn_out"), ("residual", "residual"), ("x", "x_out")):
            m = CLOSE[name].search(rest)
            line[key] = (
                (float(m.group(1)), float(m.group(2)), int(m.group(3) or 0))
                if m
                else None
            )
        for name in ("post", "comb"):
            m = ABS[name].search(rest)
            line[name] = float(m.group(1)) if m else None
        route = ROUTE.search(rest)
        line["routed"] = int(route.group(1)) if route else None
        line["rows"] = int(route.group(2)) if route else None
        line["unseen"] = UNSEEN in rest
        other = OTHER_ROWS.search(rest)
        line["other"] = (
            None
            if other is None
            else [int(row) for row in other.group(1).split(",") if row != "none"]
        )
        for key, name in (("ffn_rows", "ffn_out"), ("x_rows", "x_out")):
            m = ROWS_OF[name].search(rest)
            line[key] = (
                tuple([float(v) for v in group.split(",")] for group in m.groups())
                if m
                else None
            )
        gaps = GAPS.search(rest)
        for key, at in (("gap", 1), ("gap_ref", 2), ("gap_bound", 3)):
            line[key] = [float(v) for v in gaps.group(at).split(",")] if gaps else None
        picks = PICKS.search(rest)
        line["picks"] = (
            None if picks is None else (picks.group(1) == "ok" or picks.group(1))
        )
        line["gap_none"] = GAP_NONE in rest
        line["gap_unseen"] = GAP_UNSEEN in rest
        lines.append(line)
    return lines


def segment_text(log: bytes, saved: dict, segment: dict) -> str:
    """A segment's stretch of the saved log: the server's stderr and then its stdout
    between the segment's two marks (``saved``: the serving test's
    ``<log>.requests.json``; the log is stderr's bytes followed by stdout's)."""
    err = saved["err_bytes"]
    (e0, o0), (e1, o1) = segment["begin"], segment["end"]
    return (log[e0:e1] + log[err + o0 : err + o1]).decode(errors="replace")


def tiered(log: bytes, saved: dict) -> list[dict]:
    """``parse`` of the log a segment at a time: each line with the ``segment`` that
    holds it (a request's name) and that segment's ``tier``. The segments tile both
    files, so the lines are the log's, each (rank, layer)'s in the log's order."""
    lines = []
    for segment in saved["segments"]:
        for line in parse(segment_text(log, saved, segment)):
            line["segment"], line["tier"] = segment["name"], segment["tier"]
            lines.append(line)
    return lines


def cap(mean: float, dispersion: float = 1.0, p: float = FALSE_ALARM) -> int:
    """The smallest c with P(count > c) <= p, for a count of mean ``mean``: Poisson,
    or with ``dispersion`` > 1 a negative binomial whose variance is that many times
    its mean. The terms are made in log space: a mean in the thousands has a P(0)
    that no float holds, and a sum begun there never arrives."""
    if not mean > 0:
        return 0
    if dispersion - 1.0 > 1e-6:
        r, log_q = mean / (dispersion - 1.0), math.log(1.0 - 1.0 / dispersion)
        start = -r * math.log(dispersion) - math.lgamma(r)

        def log_term(k):
            return start + math.lgamma(k + r) - math.lgamma(k + 1) + k * log_q
    else:
        log_mean = math.log(mean)

        def log_term(k):
            return k * log_mean - mean - math.lgamma(k + 1)

    total, c = math.exp(log_term(0)), 0
    while 1.0 - total > p:
        c += 1
        total += math.exp(log_term(c))
    return c


def guard_cap(name: str, size: int) -> int:
    """A count's cap in a run of ``size`` rows or calls: ``cap`` for a mean of the
    pooled rate times the size and a variance of ``d (1 + size / N)`` times that mean
    -- d the count's dispersion between runs; size / N what the pooled rate adds,
    being a count of O events itself (a new count of mean m then has the variance
    m + m^2 / O)."""
    events, exposure, dispersion = RATES[name]
    return cap(events / exposure * size, dispersion * (1.0 + size / exposure))


def _rate(name: str) -> float:
    events, exposure, _ = RATES[name]
    return events / exposure


def _inside(figure, bounds) -> bool:
    return figure[0] >= bounds["cos"] and figure[1] <= bounds["rel"]


def _some(items, n=5) -> str:
    more = f" and {len(items) - n} more" if len(items) > n else ""
    return "; ".join(items[:n]) + more


def _median(values) -> float:
    v = sorted(values)
    if not v:
        return 0.0
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def _percentile(values, share) -> float:
    """The smallest value with at least ``share`` of the values at or under it."""
    v = sorted(values)
    if not v:
        return 0.0
    return v[min(len(v) - 1, max(0, math.ceil(share * len(v)) - 1))]


def _numbers(line: dict):
    """Every figure of a line, flat."""
    for key in ("ffn", "residual", "x"):
        yield from (line[key] or ())[:2]
    for key in ("post", "comb"):
        if line[key] is not None:
            yield line[key]
    for key in ("ffn_rows", "x_rows"):
        for part in line[key] or ():
            yield from part
    for key in ("gap", "gap_ref", "gap_bound"):
        yield from line[key] or ()


def judge(
    lines: list[dict],
    bounds: dict,
    layers,
    ranks: int,
    token_routed,
    legacy: bool = False,
    tiers=(),
) -> tuple[list[str], dict]:
    """``lines``: ``tiered`` or ``parse`` of the check server's log. ``bounds``: the
    spec's ``layer.x_out`` (cos, rel). ``layers``: the layers that have to be there.
    ``ranks``: the ranks that have to write. ``token_routed``: the layers the model
    routes by the token id. ``legacy``: lines written before they named their rows
    (the module's docstring). ``tiers``: the tiers that have to have calls (the
    serving test: both)."""
    layers, token_routed = sorted(layers), set(token_routed)
    bad: list[str] = []
    facts: dict = {"lines": len(lines)}

    # ---- A: the lines as calls
    per: dict = {}
    for line in lines:
        per.setdefault(line["layer"], {}).setdefault(line["rank"], []).append(line)
    seen_ranks = sorted({line["rank"] for line in lines})
    facts["ranks"] = len(seen_ranks)
    if len(seen_ranks) != ranks:
        bad.append(f"A: check lines of {len(seen_ranks)} rank(s), not of {ranks}")
    if sorted(per) != layers:
        missing = [la for la in layers if la not in per]
        extra = [la for la in per if la not in layers]
        bad.append(f"A: the layers checked: {missing} without a line, {extra} unasked")
    uneven = [
        f"layer {la}: {sorted(len(v) for v in by.values())}"
        for la, by in sorted(per.items())
        if len(by) != len(seen_ranks) or len({len(v) for v in by.values()}) != 1
    ]
    if uneven:
        bad.append(
            "A: the ranks did not write as many lines of a layer: " + _some(uneven)
        )
    steps = {len(v) for by in per.values() for v in by.values()}
    if not uneven and len(steps) > 1:
        bad.append(f"A: the layers did not write as many lines: {sorted(steps)}")
    facts["calls"] = 0
    if bad:
        return bad, facts  # (no calls to judge)
    calls = [
        ((la, k), [per[la][r][k] for r in seen_ranks])
        for la in layers
        for k in range(len(per[la][seen_ranks[0]]))
    ]
    facts["calls"], facts["steps"] = len(calls), max(steps) if steps else 0
    split = [
        f"layer {la} call {k}"
        for (la, k), c in calls
        if len({ln["ok"] for ln in c}) != 1
    ]
    if split:
        bad.append("A: a call's lines do not say one verdict: " + _some(split))
    # a call's tier: its lines' (a line read without one is of the first tier)
    tier_of = {key: c[0].get("tier", TIERS[0]) for key, c in calls}
    torn = [
        f"layer {la} call {k}"
        for (la, k), c in calls
        if len({ln.get("tier", TIERS[0]) for ln in c}) != 1
    ]
    if torn:
        bad.append(
            "A: a call's lines are in two tiers of the log (a mark between the lines "
            "of one step): " + _some(torn)
        )
    other = sorted(set(tier_of.values()) - set(TIERS))
    if other:
        bad.append(f"A: lines of a tier that is not one of {TIERS}: {other}")
    empty = [t for t in tiers if t not in set(tier_of.values())]
    if empty:
        bad.append(f"A: no checked call in the steps of the tier(s) {empty}")
    if torn or other:
        return bad, facts  # (no tier to read the levels in)

    def lacks(la, ln) -> bool:
        """Whether a line lacks a figure it has to carry."""
        if ln["unseen"] or ln["gap_unseen"] or ln["routed"] is None:
            return True
        if any(ln[key] is None for key in ("ffn", "residual", "x", "post", "comb")):
            return True
        if legacy:
            return False
        rows = ln["rows"]
        if ln["other"] is None or ln["ffn_rows"] is None or ln["x_rows"] is None:
            return True
        if any(len(part) != rows for key in ("ffn_rows", "x_rows") for part in ln[key]):
            return True
        if len(ln["other"]) != ln["routed"] or any(r >= rows for r in ln["other"]):
            return True
        if la in token_routed:
            return not ln["gap_none"]
        return ln["picks"] is None or any(
            ln[key] is None or len(ln[key]) != rows
            for key in ("gap", "gap_ref", "gap_bound")
        )

    bare = [
        f"layer {la} call {k}" for (la, k), c in calls if any(lacks(la, ln) for ln in c)
    ]
    if bare:
        bad.append(
            f"A: {len(bare)} call(s) with a line that does not carry all its figures: "
            + _some(bare)
        )
        return bad, facts  # (nothing to hold the numbers to)

    # ---- B: every figure finite
    wild = [
        f"layer {la} call {k}"
        for (la, k), c in calls
        if any(not math.isfinite(v) for ln in c for v in _numbers(ln))
    ]
    if wild:
        bad.append(
            f"B: A FIGURE THAT IS NOT FINITE in {len(wild)} call(s): " + _some(wild)
        )
        return bad, facts

    def worst(c, key):
        """A call's figure of the summed tensor ``key``: the worst any rank printed
        (the ranks print the same)."""
        return (
            min(ln[key][0] for ln in c),
            max(ln[key][1] for ln in c),
            max(ln[key][2] for ln in c),
        )

    # ---- D: the layers routed by the token id
    by_token = [
        f"layer {la} call {k}: {[ln['routed'] for ln in c]}"
        for (la, k), c in calls
        if la in token_routed and any(ln["routed"] for ln in c)
    ]
    if by_token:
        bad.append(
            f"D: A LAYER ROUTED BY THE TOKEN ID HAS ROWS ROUTED DIFFERENTLY in "
            f"{len(by_token)} call(s): " + _some(by_token)
        )

    # ---- G1: what a check that disagrees says
    g1, disagree = [], 0
    facts["worst_row_cos"] = 1.0
    for (la, k), c in calls:
        if all(ln["ok"] for ln in c):
            continue
        disagree += 1
        for ln in c:
            if ln["ok"] or ln["why"] == OTHER_RANK:
                continue
            for reason in (ln["why"] or "").split("; "):
                if not any(r.fullmatch(reason) for r in REASONS):
                    g1.append(
                        f"layer {la} call {k} rank {ln['rank']}: {str(ln['why'])[:160]}"
                    )
                    break
                m = ROWS.fullmatch(reason)
                if m:
                    facts["worst_row_cos"] = min(
                        facts["worst_row_cos"], float(m.group(1))
                    )
    facts["disagree"] = disagree
    if g1:
        bad.append(
            f"G1: A CHECK DISAGREES ON MORE THAN ROWS OF THE MOE'S OUTPUT OR POST / "
            f"COMB in {len(g1)} line(s): " + _some(g1)
        )

    # ---- R: the route's legitimacy, every row of every call of a gate layer
    if not legacy:
        r_gap, r_picks = [], []
        facts["gap_worst"], facts["gap_ref_worst"] = -math.inf, -math.inf
        facts["gap_over_bound_worst"] = -math.inf
        for (la, k), c in calls:
            if la in token_routed:
                continue
            for ln in c:
                top = max(ln["gap"])
                facts["gap_worst"] = max(facts["gap_worst"], top)
                facts["gap_ref_worst"] = max(facts["gap_ref_worst"], max(ln["gap_ref"]))
                facts["gap_over_bound_worst"] = max(
                    facts["gap_over_bound_worst"],
                    max(
                        g / b if b > 0 else math.inf
                        for g, b in zip(ln["gap"], ln["gap_bound"])
                    ),
                )
                if top > ROUTE_GAP:
                    r_gap.append(
                        f"layer {la} call {k} rank {ln['rank']}: row "
                        f"{ln['gap'].index(top)} gap {top}"
                    )
                if ln["picks"] is not True:
                    r_picks.append(
                        f"layer {la} call {k} rank {ln['rank']}: {ln['picks']}"
                    )
        if r_gap:
            bad.append(
                f"R: THE LAUNCH'S ROUTE LEAVES OUT AN EXPERT MORE THAN {ROUTE_GAP} "
                f"OVER ONE IT TAKES in {len(r_gap)} line(s): " + _some(r_gap)
            )
        if r_picks:
            bad.append(
                f"R: THE LAUNCH'S PICKS ARE NOT A ROW'S ROUTED PICKS AND THE SHARED "
                f"SLOT in {len(r_picks)} line(s): " + _some(r_picks)
            )

    # ---- which rows every rank routed alike
    def alike_rows(c) -> list:
        named = {row for ln in c for row in (ln["other"] or ())}
        return [row for row in range(c[0]["rows"]) if row not in named]

    alike = [(key, c) for key, c in calls if all(ln["routed"] == 0 for ln in c)]
    facts["alike"], facts["others"] = len(alike), len(calls) - len(alike)

    # ---- T1: the residual, every call
    t1 = []
    residual_rel = []
    facts["residual_worst"] = [1.0, 0.0]
    for (la, k), c in calls:
        res = worst(c, "residual")
        residual_rel.append(res[1])
        w = facts["residual_worst"]
        w[0], w[1] = min(w[0], res[0]), max(w[1], res[1])
        if not _inside(res, bounds):
            t1.append(f"layer {la} call {k}: residual cos {res[0]} rel {res[1]}")
    if t1:
        bad.append(
            f"T1: THE RESIDUAL OUTSIDE THE SPEC'S BOUNDS in {len(t1)} call(s) "
            f"({bounds}): " + _some(t1)
        )

    # ---- T2: x_out of every call that every rank routed alike, as a tensor
    t2 = []
    facts["x_alike_worst"] = [1.0, 0.0]
    for (la, k), c in alike:
        x = worst(c, "x")
        w = facts["x_alike_worst"]
        w[0], w[1] = min(w[0], x[0]), max(w[1], x[1])
        if not _inside(x, bounds):
            t2.append(f"layer {la} call {k}: x_out cos {x[0]} rel {x[1]}")
    if t2:
        bad.append(
            f"T2: X_OUT OF A CALL THAT EVERY RANK ROUTED ALIKE IS OUTSIDE THE SPEC'S "
            f"BOUNDS in {len(t2)} call(s) ({bounds}): " + _some(t2)
        )

    # ---- tier 3: the guards
    n = len(calls)
    # S1, S8: the rows routed alike; S2: the calls routed alike
    rows = ffn_off = x_tail = 0
    facts["x_row_worst"], facts["ffn_row_worst"] = [1.0, 0.0], [1.0, 0.0]
    if legacy:
        for _, c in alike:
            rows += c[0]["rows"]
            ffn_off += worst(c, "ffn")[2]
    else:
        for _, c in calls:
            for row in alike_rows(c):
                rows += 1
                ffn = (
                    min(ln["ffn_rows"][0][row] for ln in c),
                    max(ln["ffn_rows"][1][row] for ln in c),
                )
                x = (
                    min(ln["x_rows"][0][row] for ln in c),
                    max(ln["x_rows"][1][row] for ln in c),
                )
                ffn_off += not _inside(ffn, FIRST_STEP)
                x_tail += not x[1] <= X_TAIL
                for name, figure in (("ffn_row_worst", ffn), ("x_row_worst", x)):
                    w = facts[name]
                    w[0], w[1] = min(w[0], figure[0]), max(w[1], figure[1])
    ffn_rel, by_layer = [], {}
    facts["alike_ffn_worst"] = [1.0, 0.0]
    for (la, k), c in alike:
        ffn = worst(c, "ffn")
        ffn_rel.append(ffn[1])
        by_layer.setdefault(la, []).append(ffn[1])
        w = facts["alike_ffn_worst"]
        w[0], w[1] = min(w[0], ffn[0]), max(w[1], ffn[1])
    facts["alike_rows"], facts["alike_ffn_rows_off"] = rows, ffn_off
    s1 = guard_cap("ffn_rows_outside", rows)
    facts["s1_cap"] = s1
    if ffn_off > s1:
        bad.append(
            f"S1: {ffn_off} of the {rows} rows routed alike on every rank have the "
            f"MoE's output outside the first-step bounds (more than {s1}: the pooled "
            f"rate {_rate('ffn_rows_outside'):.4%})"
        )
    # (over the whole run for the record; held a tier at a time)
    facts["ffn_median"] = _median(ffn_rel)
    layer_medians = {la: _median(v) for la, v in by_layer.items()}
    facts["ffn_layer_median"] = max(layer_medians.values(), default=0.0)
    facts["tiers"] = {t: {"calls": 0} for t in TIERS}
    for t in TIERS:
        mine = [(key, c) for key, c in alike if tier_of[key] == t]
        f = facts["tiers"][t]
        f["calls"] = sum(1 for key, _ in calls if tier_of[key] == t)
        f["alike"] = len(mine)
        if not f["calls"]:
            continue
        ffn_of, by = [], {}
        for (la, _), c in mine:
            rel = worst(c, "ffn")[1]
            ffn_of.append(rel)
            by.setdefault(la, []).append(rel)
        medians = {la: _median(v) for la, v in by.items()}
        f["ffn_median"] = _median(ffn_of)
        f["ffn_layer_median"] = max(medians.values(), default=0.0)
        if f["ffn_median"] > TIER_LEVELS[t].get("ffn_median", math.inf):
            bad.append(
                f"S2: in the steps {t} tokens of context the median relative error "
                f"of the MoE's output over the calls routed alike is "
                f"{f['ffn_median']} (more than {TIER_LEVELS[t]['ffn_median']})"
            )
        if f["ffn_layer_median"] > TIER_LEVELS[t].get("ffn_layer_median", math.inf):
            la = max(medians, key=medians.get)
            bad.append(
                f"S2: in the steps {t} tokens of context layer {la}'s median relative "
                f"error of the MoE's output over its calls routed alike is "
                f"{f['ffn_layer_median']} (more than "
                f"{TIER_LEVELS[t]['ffn_layer_median']})"
            )
    if not legacy:
        facts["x_rows_tail"] = x_tail
        s8 = guard_cap("x_rows_tail", rows)
        facts["s8_cap"] = s8
        if x_tail > s8:
            bad.append(
                f"S8: {x_tail} of the {rows} rows of x_out routed alike on every rank "
                f"are over a relative error of {X_TAIL} (more than {s8}: the pooled "
                f"rate {_rate('x_rows_tail'):.4%})"
            )
    # S3: post
    posts = [max(ln["post"] for ln in c) for _, c in calls]
    facts["post_high"] = sum(p > POST_HIGH for p in posts)
    facts["post_median"] = _median(posts)
    facts["post_worst"] = max(posts, default=0.0)
    facts["comb_worst"] = max(
        (max(ln["comb"] for ln in c) for _, c in calls), default=0
    )
    s3 = guard_cap("post_high", n)
    facts["s3_cap"] = s3
    if facts["post_high"] > s3:
        bad.append(
            f"S3: post is over {POST_HIGH} in {facts['post_high']} of {n} calls (more "
            f"than {s3}: the pooled rate {_rate('post_high'):.4%})"
        )
    for t in TIERS:
        f = facts["tiers"][t]
        if not f["calls"]:
            continue
        f["post_median"] = _median(
            [p for ((key, _), p) in zip(calls, posts) if tier_of[key] == t]
        )
        if f["post_median"] > TIER_LEVELS[t].get("post_median", math.inf):
            bad.append(
                f"S3: in the steps {t} tokens of context the median post difference "
                f"is {f['post_median']} (more than {TIER_LEVELS[t]['post_median']})"
            )
    # S4: what the routers' differences show. Of the calls with a row some rank routed
    # differently, those whose check disagrees or whose x_out, as a tensor, is outside
    # the spec's bounds: one count against those calls (so that it does not move with
    # S7's share). In a call routed alike x_out outside the bounds is T2, rows of the
    # MoE's output are S1's, and a check that disagrees on post is S3's
    outside = shown = 0
    facts["any_x_worst"], facts["any_ffn_cos_worst"] = [1.0, 0.0], 1.0
    for _, c in calls:
        x, ffn = worst(c, "x"), worst(c, "ffn")
        w = facts["any_x_worst"]
        w[0], w[1] = min(w[0], x[0]), max(w[1], x[1])
        facts["any_ffn_cos_worst"] = min(facts["any_ffn_cos_worst"], ffn[0])
        outside += not _inside(x, bounds)
        if any(ln["routed"] for ln in c):
            shown += not _inside(x, bounds) or not all(ln["ok"] for ln in c)
    facts["x_outside"], facts["route_shown"] = outside, shown
    others = n - len(alike)
    s4 = guard_cap("route_shown", others)
    facts["s4_cap"] = s4
    if shown > s4:
        bad.append(
            f"S4: {shown} of the {others} calls with a row routed differently have a "
            f"check that disagrees or x_out, as a tensor, outside the spec's bounds "
            f"(more than {s4}: the pooled rate {_rate('route_shown'):.4%})"
        )
    # S6: the routers as a whole, in the gate's layers
    shares = {}
    for i, rank in enumerate(seen_ranks):
        mine = [c[i] for (la, _), c in calls if la not in token_routed]
        shares[rank] = sum(ln["routed"] for ln in mine) / max(
            sum(ln["rows"] for ln in mine), 1
        )
    facts["routed_share"] = [min(shares.values()), max(shares.values())]
    over = {
        rank: round(s, 4) for rank, s in shares.items() if s > LEVELS["routed_share"]
    }
    if over:
        bad.append(
            f"S6: THE TWO ROUTERS ROUTE TOO MANY ROWS DIFFERENTLY: on rank(s) {over} "
            f"(share of the rank's rows in the gate's layers; more than "
            f"{LEVELS['routed_share']:.2%})"
        )
    # S7: the calls routed alike
    if len(alike) < LEVELS["alike_share"] * n:
        bad.append(
            f"S7: only {len(alike)} of {n} calls were routed alike on every rank "
            f"(fewer than {LEVELS['alike_share']:.1%})"
        )
    without = sorted(set(layers) - {la for (la, _), _ in alike})
    if without:
        bad.append(f"S7: layers without a call routed alike on every rank: {without}")
    # S9: the residual below T1
    facts["residual_median"] = _median(residual_rel)
    facts["residual_p99"] = _percentile(residual_rel, 0.99)
    for t in TIERS:
        f = facts["tiers"][t]
        if not f["calls"]:
            continue
        mine = [r for ((key, _), r) in zip(calls, residual_rel) if tier_of[key] == t]
        f["residual_median"] = _median(mine)
        f["residual_p99"] = _percentile(mine, 0.99)
        for name, what in (
            ("residual_median", "median"),
            ("residual_p99", "99th percentile"),
        ):
            if f[name] > TIER_LEVELS[t].get(name, math.inf):
                bad.append(
                    f"S9: in the steps {t} tokens of context the {what} of the "
                    f"residual's relative error over the calls is {f[name]} (more "
                    f"than {TIER_LEVELS[t][name]})"
                )
    return bad, facts


def log_failures(log: str, layers, ranks: int, steps: int) -> list[str]:
    """What the log has to show beside its check lines. N: no cross-layer launch that
    differs from the two launches it stands in for, and one that is them bit for bit
    for every pair of layers, checked step and rank. W: no call that fell back.
    ``steps``: the checked steps (a layer's check lines a rank: ``facts["steps"]``)."""
    bad = []
    differs = log.count(NEXT_PRE_DIFFERS)
    if differs:
        bad.append(f"N: {differs} line(s) say '{NEXT_PRE_DIFFERS}'")
    same = len(NEXT_PRE.findall(log))
    want = (len(list(layers)) - 1) * steps * ranks
    if same != want:
        bad.append(
            f"N: {same} next-pre checks say 'bit for bit', not {want} (a pair of "
            f"layers, a checked step and a rank each)"
        )
    for text in FALLBACKS:
        n = log.count(text)
        if n:
            bad.append(f"W: {n} line(s) say '{text}'")
    return bad
