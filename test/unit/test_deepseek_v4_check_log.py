# SPDX-License-Identifier: Apache-2.0
"""What the serving test asks of the check server's log (``test/e2e/deepseek_v4_check_log.py``):
no server, no GPU.

The judgement is a function of the log's lines, so it is tried on lines. Those of
``data/deepseek_v4_check_log_eight_calls.txt`` are a check server's own (this tree's
kernels and check line on MI355X, TP8, as they were written): the 8 ranks' lines of
eight calls -- two of layer 0, which the model routes by the token id, two of layer
3, two of layer 34, one of them with a row that every rank's two routers picked
differently and whose check disagrees on rows of the MoE's output, and two of layer
57, one of them with ``post`` over the level the guards count from.
``..._a_call_far_off.txt`` is a call of layer 8 of the same log: a row routed
differently on three ranks, at cosine 0.88 in the MoE's output, and ``x_out`` of the
call outside the spec's bounds. The lines carry the route's items as the server
wrote them. The judgement has to pass the eight calls, and to refuse them with one
thing changed, for that thing's reason.
``..._six_calls.txt`` and ``..._a_call_that_disagrees.txt`` are lines of an earlier
server, written before a line named its rows: the judgement reads them as legacy.
"""

import copy
import importlib.util
import math
from pathlib import Path

import pytest

BOUNDS = {"cos": 0.999, "rel": 0.05}  # the spec's layer.x_out
LAYERS, RANKS, TOKEN_ROUTED = (0, 3, 34, 57), 8, (0,)
OLD_LAYERS = (0, 3, 27)
DATA = Path(__file__).resolve().parent / "data"
# what a rank whose check disagrees on rows of the MoE's output says of itself
ROWS_OFF = "ffn_out: rows within bounds 3/7 (need 4), worst row cos 0.989159 rel 0.1468"
# a figure outside the spec's bounds (cosine, relative error, rows off)
OUTSIDE = (0.9985, 0.0600, 1)


@pytest.fixture(scope="module")
def cl():
    path = Path(__file__).resolve().parents[1] / "e2e/deepseek_v4_check_log.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_check_log", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def text():
    return (DATA / "deepseek_v4_check_log_eight_calls.txt").read_text()


@pytest.fixture(scope="module")
def old_text():
    return (DATA / "deepseek_v4_check_log_six_calls.txt").read_text()


@pytest.fixture()
def eight(cl, text):
    return cl.parse(text)


@pytest.fixture()
def far(cl):
    return cl.parse((DATA / "deepseek_v4_check_log_a_call_far_off.txt").read_text())


@pytest.fixture()
def old(cl, old_text):
    return cl.parse(old_text)


def call(lines, layer, k):
    """The lines of a layer's k-th call, by rank (to change in place)."""
    seen, out = {}, []
    for line in lines:
        if line["layer"] != layer:
            continue
        n = seen.get(line["rank"], 0)
        seen[line["rank"]] = n + 1
        if n == k:
            out.append(line)
    assert sorted(line["rank"] for line in out) == list(range(RANKS))
    return sorted(out, key=lambda line: line["rank"])


def refused(cl, lines, layers=LAYERS, legacy=False) -> set:
    """The conditions the judgement refuses the lines for."""
    bad, _ = cl.judge(lines, BOUNDS, layers, RANKS, TOKEN_ROUTED, legacy=legacy)
    return {sentence.split(":")[0] for sentence in bad}


def quiet(lines, n=50):
    """Each layer's first call (nothing far off, every row routed alike), n times
    over: 4 n calls of 7 rows."""
    first = [ln for la in LAYERS for ln in call(lines, la, 0)]
    return [copy.deepcopy(ln) for _ in range(n) for ln in first]


def gate_calls(lines):
    """The calls of the layers the gate routes, in the lines' order: (layer, k)."""
    return [
        (la, k)
        for la in LAYERS
        if la not in TOKEN_ROUTED
        for k in range(sum(1 for ln in lines if ln["layer"] == la) // RANKS)
    ]


def over(cl, name, by=1.01):
    """A figure just over the first tier's level ``name`` (lines without a tier are
    of the first tier)."""
    return round(cl.TIER_LEVELS[cl.TIERS[0]][name] * by, 6)


def other_route(lines, layer, k, rank, row=0):
    """A row of a call that one rank's two routers picked differently."""
    line = call(lines, layer, k)[rank]
    line["routed"], line["other"] = 1, [row]


# ---------------------------------------------------------------------- real lines
def test_the_eight_calls_of_a_check_server_pass(cl, eight):
    bad, facts = cl.judge(eight, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == []
    assert (facts["lines"], facts["ranks"]) == (64, 8)
    assert (facts["calls"], facts["steps"]) == (8, 2)
    # the call with a row every rank routed differently is the one not routed alike,
    # and the one whose check disagrees
    assert (facts["alike"], facts["others"], facts["disagree"]) == (7, 1, 1)
    assert facts["worst_row_cos"] == 0.892766
    # T1, T2: where the reference is defined
    assert facts["residual_worst"] == [0.999998, 0.0021]
    assert facts["x_alike_worst"] == [0.999989, 0.0048]
    # the rows routed alike: 7 of each of the 7 calls, 6 of the other
    assert facts["alike_rows"] == 55 and facts["alike_ffn_rows_off"] == 0
    assert facts["x_rows_tail"] == 0 and facts["x_row_worst"] == [0.999938, 0.0126]
    # (printed, not held) the call with the row routed differently, and the tails
    assert facts["any_x_worst"] == [0.999623, 0.0274]
    assert facts["any_ffn_cos_worst"] == 0.989667
    assert (facts["post_high"], facts["post_worst"]) == (1, 0.013)
    assert facts["routed_share"] == [1 / 42, 1 / 42]  # (a rank's rows in gate layers)
    # R: every row's picks of these calls are the exact best six, the launch's and
    # SGLang's: no gap above 0
    assert (facts["gap_worst"], facts["gap_ref_worst"]) == (-0.00225, -0.00225)
    assert facts["gap_over_bound_worst"] < -1.0


def test_a_line_is_read_as_it_was_written(cl, text):
    lines = cl.parse(text)
    off = call(lines, 34, 1)  # the row that every rank's routers picked differently
    assert [ln["routed"] for ln in off] == [1] * 8 and off[0]["rows"] == 7
    line = off[0]
    assert not line["ok"] and not line["unseen"] and line["other"] == [6]
    assert line["why"] == (
        "ffn_out: rows within bounds 6/7 (need 4), worst row cos 0.892766 rel 0.4515"
    )
    # the figures after "measured:", not the reason's
    assert line["ffn"] == (0.989667, 0.1434, 1) and line["x"] == (0.999623, 0.0274, 1)
    assert line["residual"] == (0.999998, 0.0021, 0)
    assert (line["post"], line["comb"]) == (0.0014, 6.6e-05)
    # row by row: every row's cosine, then every row's relative error
    assert [len(part) for part in line["ffn_rows"] + line["x_rows"]] == [7] * 4
    assert (line["ffn_rows"][0][6], line["ffn_rows"][1][6]) == (0.892766, 0.4515)
    assert min(line["ffn_rows"][0][:6]) > 0.9995
    assert max(line["x_rows"][1]) == line["x_rows"][1][6] > 0.05
    # the route held to SGLang's rule, a figure a row: the launch's gap, this rank's
    # SGLang's, the row's own bound; the launch's picks a row's six and the shared slot
    assert line["gap"] == [
        -0.09564,
        -0.00454,
        -0.0507,
        -0.00319,
        -0.21931,
        -0.08257,
        -0.00297,
    ]
    assert (line["gap_ref"][6], line["gap_bound"][6]) == (-0.00238, 0.00174)
    assert line["picks"] is True and not line["gap_none"] and not line["gap_unseen"]
    # a line that agrees, of a layer routed by the token id: it has no scores
    line = call(lines, 0, 0)[0]
    assert line["ok"] and line["why"] is None and line["other"] == []
    assert line["ffn"] == (0.99999, 0.0046, 0) and line["routed"] == 0
    assert line["gap_none"] and line["gap"] is None and line["picks"] is None
    # a call with post over the level the guards count from, whose check agrees
    line = call(lines, 57, 1)[5]
    assert line["ok"] and line["post"] == 0.013 and line["routed"] == 0
    # a rank whose check disagrees on post says that for its reason
    said = text.splitlines()[40].replace(off[0]["why"], "post: max abs 0.0219")
    assert cl.parse(said)[0]["why"] == "post: max abs 0.0219"


def test_a_figure_is_the_whole_tensors_and_a_line_is_one_requests(cl, text):
    first = text.splitlines()[40]  # the call of layer 34 with a row routed differently
    whole = "; x_out cos 0.999623 rel 0.0274 rows off 1/7"
    assert " layer 34, " in first and whole in first
    assert "; x_out_same_route cos " in first and "; x_out_rows cos " in first
    # without the whole tensor's figure the line has none: a name with a suffix
    # (x_out_same_route, x_out_other_route, x_out_rows) is another figure
    line = cl.parse(first.replace(whole, ""))[0]
    assert line["x"] is None and line["x_rows"] is not None
    assert line["ffn"] == (0.989667, 0.1434, 1)
    whole = "measured: ffn_out cos 0.989667 rel 0.1434 rows off 1/7; "
    assert whole in first
    line = cl.parse(first.replace(whole, "measured: "))[0]
    assert line["ffn"] is None and line["residual"] == (0.999998, 0.0021, 0)
    # a check line of a step of two requests is not one of these
    assert cl.parse(first.replace(", 1 x 7 rows: ", ", 2 x 7 rows: ")) == []
    assert len(cl.parse(first)) == 1


def test_the_routes_gaps_are_read_where_the_line_carries_them(cl, text):
    first = text.splitlines()[32]  # a line of layer 34, as the server wrote it
    said = (
        "; route_gap_rows ours "
        "-0.03897,-0.01958,-0.02592,-0.06009,-0.00668,-0.03021,-0.10939 ref "
        "-0.03897,-0.01944,-0.02604,-0.06398,-0.00679,-0.03219,-0.11111 bound "
        "0.00109,0.00150,0.00085,0.00183,0.00182,0.00186,0.00138; route_picks ours ok)"
    )
    assert " layer 34, " in first and first.endswith(said)
    line = cl.parse(first)[0]
    assert line["gap"][:3] == [-0.03897, -0.01958, -0.02592] and len(line["gap"]) == 7
    assert (line["gap_ref"][1], line["gap_bound"][1]) == (-0.01944, 0.0015)
    assert line["picks"] is True and not line["gap_none"] and not line["gap_unseen"]
    # picks that are not a row's six and the shared slot: what the line says
    wrong = "rows 3: not 6 different routed experts and then the shared expert's slot"
    line = cl.parse(first[: -len("ok)")] + wrong + ")")[0]
    assert line["picks"] == wrong and line["gap"] is not None
    # a side that was not seen; a layer routed by the token id, whose lines say so
    bare = first[: -len(said)]
    line = cl.parse(bare + "; route_gap_rows not seen (SGLang: no rows))")[0]
    assert line["gap_unseen"] and line["gap"] is None and not line["gap_none"]
    # (the other figures are the ones they were)
    assert line["ffn"] == cl.parse(first)[0]["ffn"]
    assert line["x_rows"] == cl.parse(first)[0]["x_rows"]
    none = "; route_gap_rows none (a layer routed by the token id))"
    assert text.splitlines()[0].endswith(none)
    line = cl.parse(bare + none)[0]
    assert line["gap_none"] and line["gap"] is None and line["picks"] is None


def test_lines_written_before_they_named_their_rows_are_read_as_legacy(cl, old):
    assert all(ln["other"] is None and ln["x_rows"] is None for ln in old)
    # as the serving test asks, they lack figures
    assert refused(cl, old, OLD_LAYERS) == {"A"}
    bad, facts = cl.judge(old, BOUNDS, OLD_LAYERS, RANKS, TOKEN_ROUTED, legacy=True)
    # (six calls are no run: the one row that seven ranks routed differently is 1 of
    # a rank's 28 in the gate's layers, 3.57 %. Where that is over the level a run's
    # share is held to, it is the one thing these lines are refused for)
    expect = ["S6"] if 1 / 28 > cl.LEVELS["routed_share"] else []
    assert [b.split(":")[0] for b in bad] == expect
    assert not expect or "0.0357" in bad[0]
    assert (facts["lines"], facts["calls"]) == (48, 6)
    assert (facts["alike"], facts["others"], facts["disagree"]) == (5, 1, 0)
    assert facts["alike_rows"] == 35 and facts["alike_ffn_rows_off"] == 0
    assert facts["x_alike_worst"] == [0.999992, 0.004]
    # (the route's gaps and the rows' tail are not held there)
    assert "gap_worst" not in facts and "x_rows_tail" not in facts
    # the earlier server's call that disagrees: its reason is rows of the MoE's output
    off = cl.parse(
        (DATA / "deepseek_v4_check_log_a_call_that_disagrees.txt").read_text()
    )
    assert len(off) == 8 and not any(ln["ok"] for ln in off)
    assert cl.ROWS.fullmatch(off[0]["why"])


def test_a_real_call_far_off_is_counted_not_bounded(cl, eight, far):
    """Layer 8, call 19 of the same server: a row routed differently on three ranks,
    at cosine 0.88 in the MoE's output, and x_out of the call outside the spec's
    bounds. T2 does not hold a call with a row routed differently; R holds its route;
    the guards count it."""
    assert [ln["routed"] for ln in far].count(1) == 3
    assert far[0]["x"] == (0.998492, 0.0556, 1) and not far[0]["ok"]
    lines = quiet(eight)
    for line in far:
        line["layer"] = 34
    for line in call(lines, 34, 7):
        line.update(copy.deepcopy(far[line["rank"]]))
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == []
    assert (facts["x_outside"], facts["disagree"], facts["others"]) == (1, 1, 1)
    assert facts["worst_row_cos"] == 0.881087
    assert facts["x_alike_worst"] == [0.999989, 0.0048]  # (not this call's)


# ------------------------------------------------------- tier 1, one thing changed
def test_a_rank_that_did_not_check_is_refused(cl, eight):
    assert refused(cl, [ln for ln in eight if ln["rank"] != 5]) == {"A"}


def test_a_layer_without_lines_is_refused(cl, eight):
    assert refused(cl, [ln for ln in eight if ln["layer"] != 34]) == {"A"}
    assert refused(cl, eight, layers=(0, 3, 34)) == {"A"}  # (and one unasked)


def test_a_rank_with_a_line_fewer_is_refused(cl, eight):
    gone = call(eight, 3, 1)[2]
    assert refused(cl, [ln for ln in eight if ln is not gone]) == {"A"}


def test_a_layer_with_a_call_fewer_is_refused(cl, eight):
    gone = call(eight, 57, 1)
    assert refused(cl, [ln for ln in eight if not any(ln is g for g in gone)]) == {"A"}


def test_a_call_whose_lines_say_two_verdicts_is_refused(cl, eight):
    call(eight, 3, 0)[4]["ok"] = False
    assert "A" in refused(cl, eight)


@pytest.mark.parametrize("key", ["ffn", "residual", "x", "post", "comb", "routed"])
def test_a_line_without_a_figure_is_refused(cl, eight, key):
    call(eight, 3, 1)[6][key] = None
    assert refused(cl, eight) == {"A"}


def test_a_line_that_did_not_see_the_route_is_refused(cl, eight, text):
    call(eight, 34, 0)[1]["unseen"] = True
    assert refused(cl, eight) == {"A"}
    first = text.splitlines()[0]
    said = first.split("; route rows differ")[0]
    said += "; route not seen (the launch gave no picks))"
    line = cl.parse(said)[0]
    assert line["unseen"] and line["routed"] is None and line["other"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda ln: ln.update(other=None),
        lambda ln: ln.update(ffn_rows=None),
        lambda ln: ln.update(x_rows=None),
        lambda ln: ln.update(x_rows=(ln["x_rows"][0][:6], ln["x_rows"][1])),
        lambda ln: ln.update(ffn_rows=(ln["ffn_rows"][0], ln["ffn_rows"][1] + [0.0])),
        lambda ln: ln.update(other=[2]),  # (a row named, and none counted)
        lambda ln: ln.update(routed=1, other=[7]),  # (a row the step does not have)
        lambda ln: ln.update(gap=None),
        lambda ln: ln.update(gap_ref=None),
        lambda ln: ln.update(gap_bound=[0.002] * 6),
        lambda ln: ln.update(picks=None),
        lambda ln: ln.update(gap_unseen=True),
    ],
)
def test_a_line_that_lacks_a_rows_figure_is_refused(cl, eight, change):
    change(call(eight, 34, 0)[3])
    assert refused(cl, eight) == {"A"}


def test_a_token_routed_layers_line_says_that_it_has_no_scores(cl, eight):
    call(eight, 0, 1)[0]["gap_none"] = False
    assert refused(cl, eight) == {"A"}


@pytest.mark.parametrize(
    "change",
    [
        lambda ln: ln.update(x=(math.nan, 0.01, 0)),
        lambda ln: ln.update(post=math.inf),
        lambda ln: ln.update(
            x_rows=([math.nan] + ln["x_rows"][0][1:], ln["x_rows"][1])
        ),
        lambda ln: ln.update(ffn_rows=(ln["ffn_rows"][0], [math.inf] * 7)),
        lambda ln: ln.update(gap=[-0.004] * 6 + [math.nan]),
        lambda ln: ln.update(gap_bound=[math.inf] * 7),
    ],
)
def test_a_figure_that_is_not_finite_is_refused(cl, eight, change):
    change(call(eight, 3, 0)[7])
    assert refused(cl, eight) == {"B"}


def test_a_token_routed_layer_has_no_row_routed_differently(cl, eight):
    other_route(eight, 0, 1, rank=3, row=2)
    assert refused(cl, eight) == {"D"}


def test_a_check_may_disagree_on_rows_of_the_moes_output_or_on_post_and_comb(cl, eight):
    # the real call that disagrees gives the first reason; a call that disagrees on
    # post, and one on both at once, pass too
    for line in call(eight, 57, 1):
        line["ok"], line["why"] = False, "post: max abs 0.0219"
    assert refused(cl, eight) == set()
    for line in call(eight, 57, 1):
        line["why"] = ROWS_OFF + "; post: max abs 0.0219"
    assert refused(cl, eight) == set()
    for line in call(eight, 57, 1):
        line["why"] = "comb: max abs 0.031"
    assert refused(cl, eight) == set()
    # a rank that agrees while another does not says so, and that passes
    call(eight, 57, 1)[2]["why"] = cl.OTHER_RANK
    assert refused(cl, eight) == set()


@pytest.mark.parametrize(
    "why",
    [
        "residual: cos 0.971000 rel 0.2400",
        ROWS_OFF + "; residual: cos 0.971000 rel 0.2400",
        "ffn_out: the launches' values are not finite",
        "residual: SGLang's values are not finite",
        "comb: shape (7, 4, 4) against (7, 4)",
        "RuntimeError: a launch that fails",
        "the family's launches: 3 of 4 ran",
        "",
        None,
    ],
)
def test_a_check_that_disagrees_for_another_reason_is_refused(cl, eight, why):
    call(eight, 34, 1)[4]["why"] = why
    assert refused(cl, eight) == {"G1"}


def test_the_launchs_route_gap_is_held_on_every_row_of_a_gate_layer(cl, eight):
    line = call(eight, 3, 1)[5]
    line["gap"][2] = 0.02  # (at the bound: a best six within the band)
    assert refused(cl, eight) == set()
    line["gap"][2] = 0.0201
    bad, facts = cl.judge(eight, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["R"]
    assert "layer 3 call 1 rank 5: row 2 gap 0.0201" in bad[0]
    assert facts["gap_worst"] == 0.0201
    assert facts["gap_over_bound_worst"] == pytest.approx(0.0201 / line["gap_bound"][2])


def test_sglangs_own_route_gap_and_the_rows_bound_are_printed_not_held(cl, eight):
    line = call(eight, 3, 1)[5]
    line["gap_ref"][4] = 0.3  # (SGLang's gate reads its own boundary's row)
    line["gap"][1], line["gap_bound"][1] = 0.004, 0.001  # (over the row's own bound)
    bad, facts = cl.judge(eight, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == []
    assert facts["gap_ref_worst"] == 0.3 and facts["gap_worst"] == 0.004
    assert facts["gap_over_bound_worst"] == 4.0


def test_the_launchs_picks_are_a_rows_six_and_the_shared_slot(cl, eight):
    said = "rows 3: not 6 different routed experts and then the shared expert's slot"
    call(eight, 57, 0)[0]["picks"] = said
    bad, _ = cl.judge(eight, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["R"] and said in bad[0]


# ------------------------------------------------------- tier 2, one thing changed
def test_the_residual_is_held_on_every_call(cl, eight):
    lines = quiet(eight)
    for line in call(lines, 3, 17):
        line["residual"] = OUTSIDE
    assert refused(cl, lines) == {"T1"}
    # of a call with a row routed differently too: the residual has no routing in it
    # (among so few calls the one call is the residual's 99th percentile as well)
    for line in call(eight, 34, 1):
        line["residual"] = OUTSIDE
    assert refused(cl, eight) == {"T1", "S9"}


@pytest.mark.parametrize("figure", [(0.9985, 0.001, 0), (0.9999, 0.0501, 0)])
def test_the_residual_is_held_by_cosine_and_by_relative_error(cl, eight, figure):
    lines = quiet(eight)
    call(lines, 57, 30)[6]["residual"] = figure  # (on one rank's line)
    assert refused(cl, lines) == {"T1"}


def test_x_out_is_held_on_every_call_routed_alike(cl, eight):
    for line in call(eight, 57, 0):
        line["x"] = OUTSIDE
    assert refused(cl, eight) == {"T2"}


@pytest.mark.parametrize("figure", [(0.99899, 0.01, 0), (0.9999, 0.0501, 0)])
def test_x_out_is_held_by_cosine_and_by_relative_error(cl, eight, figure):
    for line in call(eight, 0, 1):
        line["x"] = figure
    assert refused(cl, eight) == {"T2"}


def test_x_out_of_a_call_with_a_row_routed_differently_is_not_bounded(cl, eight):
    # the same figure on a call one rank of which names a row: counted (S4), and one
    # such call is within what the pooled rate allows
    lines = quiet(eight)
    other_route(lines, 57, 0, rank=6, row=4)
    for line in call(lines, 57, 0):
        line["x"] = OUTSIDE
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["x_outside"] == 1 and facts["alike"] == 199
    assert (facts["route_shown"], facts["others"]) == (1, 1)
    # a row's own figure is not bounded either: it is counted (S8)
    call(lines, 3, 0)[0]["x_rows"][1][5] = 0.09
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["x_rows_tail"] == 1
    assert facts["x_row_worst"][1] == 0.09


# ------------------------------------------------------------------ tier 3: guards
def test_a_counts_cap_is_the_pooled_rates_1e_4_point(cl):
    # the calibration's first run: 25,071 calls with 163,009 rows routed alike
    assert cl.guard_cap("ffn_rows_outside", 163009) == 243
    assert cl.guard_cap("post_high", 25071) == 79
    assert cl.guard_cap("x_rows_tail", 163009) == 338
    # ... of which 9,500 calls with a row some rank routed differently
    assert cl.guard_cap("route_shown", 9500) == 202
    # a guard's count: its mean the pooled rate times the run's size, its variance
    # the dispersion times (1 + the run's size over the pooled one) of that mean
    for name, size in (("route_shown", 9500), ("x_rows_tail", 1400), ("post_high", 7)):
        events, exposure, dispersion = cl.RATES[name]
        assert cl.guard_cap(name, size) == cl.cap(
            events / exposure * size, dispersion * (1 + size / exposure)
        )
    # (so a run as large as the pooled ones gets a wider cap than their rate alone)
    events, exposure, _ = cl.RATES["post_high"]
    assert cl.guard_cap("post_high", exposure) > cl.cap(float(events))
    # Poisson: P(count > cap) <= 1e-4 < P(count > cap - 1)
    for mean in (0.01, 0.3, 2.0, 25.6, 130.0):
        c = cl.cap(mean)
        tail = 1.0 - sum(
            math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1))
            for k in range(c + 1)
        )
        below = tail + math.exp(-mean + c * math.log(mean) - math.lgamma(c + 1))
        assert tail <= 1e-4 < below, mean
    # a count that varies more between runs than a Poisson count: a negative binomial
    # whose variance is that many times its mean, and a higher cap
    for mean, d in ((0.3, 1.5), (20.0, 1.17), (155.0, 2.55)):
        r = mean / (d - 1.0)

        def term(k):
            return math.exp(
                math.lgamma(k + r)
                - math.lgamma(k + 1)
                - math.lgamma(r)
                - r * math.log(d)
                + k * math.log(1.0 - 1.0 / d)
            )

        c = cl.cap(mean, d)
        tail = 1.0 - sum(term(k) for k in range(c + 1))
        assert tail <= 1e-4 < tail + term(c), (mean, d)
        assert c > cl.cap(mean)
    assert cl.cap(23.7, 1.0) == cl.cap(23.7)
    # a mean in the hundreds and thousands: a sum that starts from exp(-mean) loses
    # its digits above 700 and never arrives above 745
    assert [cl.cap(m) for m in (1, 20, 155, 740, 750, 1000, 5000)] == [
        6,
        39,
        203,
        843,
        854,
        1120,
        5265,
    ]
    assert (cl.cap(155, 2.55), cl.cap(1000, 2.0), cl.cap(5000, 2.5)) == (
        238,
        1173,
        5424,
    )
    # (a count that is next to never there: none allowed; a little likelier: one)
    assert cl.cap(0.0) == 0 and cl.cap(9e-5) == 0 and cl.cap(1.1e-4) == 1
    # every rate and level is in the two tables; a rate is the pooled events, the
    # pooled rows or calls, and the dispersion
    assert set(cl.RATES) == {
        "ffn_rows_outside",
        "post_high",
        "route_shown",
        "x_rows_tail",
    }
    for events, exposure, dispersion in cl.RATES.values():
        assert 0 < events < exposure and dispersion >= 1.0
    # the shares over the whole run; the five levels a tier at a time
    assert set(cl.LEVELS) == {"routed_share", "alike_share"}
    assert cl.TIERS == ("up to 4,096", "past 4,096") and set(cl.TIER_LEVELS) == set(
        cl.TIERS
    )
    for levels in cl.TIER_LEVELS.values():
        assert set(levels) == {
            "ffn_median",
            "ffn_layer_median",
            "post_median",
            "residual_median",
            "residual_p99",
        }
    # (past the selection every level is the higher one)
    up, past = (cl.TIER_LEVELS[tier] for tier in cl.TIERS)
    assert all(up[name] < past[name] for name in up)


def test_the_quiet_calls_pass_at_any_size(cl, eight):
    for n in (1, 50):
        bad, facts = cl.judge(quiet(eight, n), BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
        assert bad == [] and facts["calls"] == 4 * n and facts["alike"] == 4 * n


def test_rows_of_the_moes_output_outside_are_rare_among_the_rows_routed_alike(
    cl, eight
):
    lines = quiet(eight)
    rows = 200 * 7
    s1 = cl.guard_cap("ffn_rows_outside", rows)
    assert 2 <= s1 < 20
    for k in range(s1):  # (a row's figure is the worst any rank's line says)
        call(lines, 3, k)[k % 8]["ffn_rows"][1][k % 7] = 0.0501
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and (facts["alike_ffn_rows_off"], facts["s1_cap"]) == (s1, s1)
    call(lines, 34, 9)[3]["ffn_rows"][0][6] = 0.9989  # (by the cosine, on any rank)
    assert refused(cl, lines) == {"S1"}
    # a row some rank routed differently is not one of them
    other_route(lines, 34, 9, rank=1, row=6)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["alike_rows"] == rows - 1


def test_the_bulk_of_the_moes_output_is_where_it_was(cl, eight):
    lines = quiet(eight)
    for line in lines:
        line["ffn"] = (0.9999, over(cl, "ffn_median"), 0)
    assert refused(cl, lines) == {"S2"}
    # one layer's median alone (layer 34: of the four the one whose MoE output is the
    # furthest off as it is, 0.0259)
    lines = quiet(eight)
    high = over(cl, "ffn_layer_median", 1.02)
    for line in lines:
        if line["layer"] == 34:
            line["ffn"] = (0.9994, high, 0)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["S2"] and "layer 34" in bad[0]
    assert facts["ffn_layer_median"] == high
    assert facts["ffn_median"] < cl.TIER_LEVELS[cl.TIERS[0]]["ffn_median"]


def test_calls_with_post_over_the_level_are_rare_and_its_median_is_low(cl, eight):
    lines = quiet(eight)
    s3 = cl.guard_cap("post_high", 200)
    assert 1 <= s3 < 20
    for k in range(s3):
        for line in call(lines, 57, k):
            line["post"] = 0.0081
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and (facts["post_high"], facts["s3_cap"]) == (s3, s3)
    call(lines, 57, s3)[2]["post"] = 0.0081  # (one rank's line is enough)
    assert refused(cl, lines) == {"S3"}
    # a post or comb far over the first-step threshold is not held by itself
    lines = quiet(eight)
    for line in call(lines, 57, 3):
        line["post"], line["comb"] = 0.04, 0.03
    assert refused(cl, lines) == set()
    # the median
    lines = quiet(eight)
    for line in lines:
        line["post"] = over(cl, "post_median", 1.02)
    assert refused(cl, lines) == {"S3"}


def test_what_the_routers_differences_show_is_rare(cl, eight):
    """S4: of the calls with a row some rank routed differently, those whose check
    disagrees or whose x_out, as a tensor, is outside the spec's bounds."""
    lines = quiet(eight)
    routed = [(la, k) for la in (3, 34) for k in range(30)]
    for i, (la, k) in enumerate(routed):
        other_route(lines, la, k, rank=i % 8)
    s4 = cl.guard_cap("route_shown", len(routed))
    assert 2 <= s4 < 20
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == []
    assert (facts["others"], facts["route_shown"], facts["s4_cap"]) == (60, 0, s4)
    # a check that disagrees and an x_out outside the bounds count alike, and a call
    # with both counts once
    for i, (la, k) in enumerate(routed[:s4]):
        for line in call(lines, la, k):
            if i % 2:
                line["x"] = OUTSIDE
            else:
                line["ok"], line["why"] = False, ROWS_OFF
    for line in call(lines, *routed[0]):
        line["x"] = OUTSIDE
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and (facts["route_shown"], facts["s4_cap"]) == (s4, s4)
    assert facts["disagree"] == (s4 + 1) // 2 and facts["x_outside"] == s4 // 2 + 1
    # the same events in a call every rank routed alike are not this guard's: a check
    # that disagrees there is held by what it disagrees on (S1's rows, S3's post), and
    # x_out outside the bounds there is T2
    for k in range(40, 50):
        for line in call(lines, 34, k):
            line["ok"], line["why"] = False, ROWS_OFF
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["route_shown"] == s4
    assert facts["disagree"] == (s4 + 1) // 2 + 10
    # one more call with a row routed differently
    for line in call(lines, *routed[s4]):
        line["x"] = OUTSIDE
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["S4"]
    assert bad[0].startswith(
        f"S4: {s4 + 1} of the 60 calls with a row routed differently have a check "
        "that disagrees or x_out, as a tensor, outside the spec's bounds (more than "
        f"{s4}: the pooled rate "
    )
    # the count is against the calls with a row routed differently, not all calls:
    # the same events among more such calls are within the cap
    lines = quiet(eight)
    routed = [(la, k) for la in (3, 34, 57) for k in range(28)]
    for i, (la, k) in enumerate(routed):
        other_route(lines, la, k, rank=i % 8)
    for la, k in routed[: s4 + 1]:
        for line in call(lines, la, k):
            line["x"] = OUTSIDE
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["others"] == 84
    assert s4 < facts["route_shown"] == s4 + 1 <= facts["s4_cap"]


def test_a_level_the_table_leaves_out_of_a_tier_is_not_held(cl, eight, monkeypatch):
    up, past = cl.TIERS
    lines = in_tiers(quiet(eight))
    over = round(cl.TIER_LEVELS[past]["residual_p99"] * 1.01, 6)
    for line in call(lines, 57, 45):
        line["residual"] = (0.9999, over, 0)
    args = (lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in cl.judge(*args, tiers=cl.TIERS)[0]] == ["S9"]
    levels = {t: dict(v) for t, v in cl.TIER_LEVELS.items()}
    del levels[past]["residual_p99"]
    monkeypatch.setattr(cl, "TIER_LEVELS", levels)
    bad, facts = cl.judge(*args, tiers=cl.TIERS)
    assert bad == [] and facts["tiers"][past]["residual_p99"] == over
    # ... in that tier alone
    for line in call(lines, 57, 5):
        line["residual"] = (0.9999, over, 0)
    for line in call(lines, 57, 6):
        line["residual"] = (0.9999, over, 0)
    bad, _ = cl.judge(*args, tiers=cl.TIERS)
    assert (
        len(bad) == 1
        and "in the steps up to 4,096 tokens of context the 99th" in bad[0]
    )


def test_a_ranks_routers_differ_on_few_rows_of_the_gates_layers(cl, eight):
    lines = quiet(eight)
    calls = gate_calls(lines)
    assert len(calls) == 150  # (1,050 rows a rank)
    # (a row a call: the most rows of the 1,050 that are within the level)
    most = int(cl.LEVELS["routed_share"] * 1050)
    assert 0 < most < 149
    for la, k in calls[:most]:
        other_route(lines, la, k, rank=2)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["routed_share"] == [0.0, most / 1050]
    la, k = calls[most]
    other_route(lines, la, k, rank=2)
    bad, _ = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["S6"]
    assert f"rank(s) {{2: {round((most + 1) / 1050, 4)}}}" in bad[0]
    # the rows of a layer routed by the token id are not in the share: one row more
    # of the gate's layers' 1,050 is over, of all 1,400 it would not be
    assert (most + 1) / 1400 < cl.LEVELS["routed_share"] < (most + 1) / 1050


def test_the_calls_routed_alike_are_a_large_share_and_every_layer_has_one(cl, eight):
    lines = quiet(eight)
    # (the three gate layers' calls in turn: every layer keeps calls routed alike)
    calls = sorted(gate_calls(lines), key=lambda c: c[1])
    # a row on one rank or another in about half of the calls: no rank's share is
    # high, and too few calls are left that every rank routed alike
    need = math.ceil(cl.LEVELS["alike_share"] * 200)  # (the fewest that are enough)
    assert 60 < need <= 150
    for i, (la, k) in enumerate(calls[: 200 - need + 1]):
        other_route(lines, la, k, rank=i % 8)
    bad, _ = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["S7"]
    assert f"only {need - 1} of 200 call" in bad[0]
    lines = quiet(eight)
    for i, (la, k) in enumerate(calls[: 200 - need]):
        other_route(lines, la, k, rank=i % 8)
    assert refused(cl, lines) == set()
    # every call of one layer has a row routed differently: the layer is never held
    lines = quiet(eight)
    for k in range(50):
        other_route(lines, 57, k, rank=k % 8)
    bad, _ = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["S7"] and bad[0].endswith(": [57]")


def test_rows_of_x_out_over_the_tails_level_are_rare(cl, eight):
    lines = quiet(eight)
    s8 = cl.guard_cap("x_rows_tail", 1400)
    assert 3 <= s8 < 50
    for k in range(s8):
        call(lines, 34, k)[k % 8]["x_rows"][1][k % 7] = 0.0201
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and (facts["x_rows_tail"], facts["s8_cap"]) == (s8, s8)
    call(lines, 3, 0)[0]["x_rows"][1][0] = 0.0201
    assert refused(cl, lines) == {"S8"}


def test_the_residuals_bulk_is_where_it_was(cl, eight):
    lines = quiet(eight)
    for line in lines:
        line["residual"] = (0.99999, over(cl, "residual_median", 1.05), 0)
    assert refused(cl, lines) == {"S9"}
    # its 99th percentile: three calls of two hundred, each well inside T1's bounds
    lines = quiet(eight)
    high = over(cl, "residual_p99")
    assert high < 0.5 * BOUNDS["rel"]
    for k in range(3):
        for line in call(lines, 57, k):
            line["residual"] = (0.9999, high, 0)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert [b.split(":")[0] for b in bad] == ["S9"] and "99th percentile" in bad[0]
    assert facts["residual_p99"] == high
    lines = quiet(eight)
    for k in range(2):
        for line in call(lines, 57, k):
            line["residual"] = (0.9999, high, 0)
    assert refused(cl, lines) == set()


# ------------------------------------------------------------ what is not a check line
def test_the_log_shows_every_cross_layer_launch_and_no_fallback(cl):
    said = (
        "[2026-12-16 18:31:18 TP{r} PID1] monokernel deepseek_v4_hip: layer {la}, 1 x 7 "
        "rows: next-pre check: the post launch with layer {nx}'s pre is the plain post "
        "and that layer's pre launch bit for bit on every rank (4 + 7 tensors)\n"
    )
    log = "".join(
        said.format(r=r, la=la, nx=la + 1)
        for _ in range(5)
        for la in range(3)
        for r in range(8)
    )
    assert cl.log_failures(log, range(4), 8, 5) == []
    # a pair, a step or a rank whose launch was not held against its two launches
    bad = cl.log_failures(log, range(4), 8, 6)
    assert [b.split(":")[0] for b in bad] == ["N"] and "120 next-pre checks" in bad[0]
    assert [b[0] for b in cl.log_failures(log, range(5), 8, 5)] == ["N"]
    assert [b[0] for b in cl.log_failures(log, range(4), 7, 5)] == ["N"]
    # one that differs
    more = log + "layer 2, 1 x 7 rows: next-pre check DIFFERS (this rank: q_out)\n"
    assert [b.split(":")[0] for b in cl.log_failures(more, range(4), 8, 5)] == ["N"]
    # a call that fell back
    for text in cl.FALLBACKS:
        bad = cl.log_failures(log + f"WARNING ... {text} ...\n", range(4), 8, 5)
        assert [b.split(":")[0] for b in bad] == ["W"] and text in bad[0]
    assert cl.FALLBACKS == (
        "the launches did not take a call",
        "a post launch ran without the next layer's pre",
        "keeps SGLang's build (",
    )
    # (a line that says a build is SGLang's by design is no fallback)
    by_design = "steps outside a captured graph are SGLang's build by design (not raw"
    assert cl.log_failures(log + by_design, range(4), 8, 5) == []


# ------------------------------------------------------------------ the two tiers
def in_tiers(lines, past=range(40, 50)):
    """The lines with a tier (changed in place): each layer's calls ``past`` are of
    steps past 4,096 tokens of context, the others of steps up to it."""
    seen = {}
    for line in lines:
        key = (line["layer"], line["rank"])
        k = seen[key] = seen.get(key, -1) + 1
        line["tier"] = "past 4,096" if k in past else "up to 4,096"
    return lines


def test_the_log_is_read_a_segment_at_a_time(cl, text):
    """``tiered``: the saved log is stderr's bytes then stdout's, a segment the bytes
    of each between two marks; every line comes with its segment's name and tier."""
    rows = text.splitlines(keepends=True)
    assert len(rows) == 64  # eight calls of eight ranks
    # stderr: the server's own lines (one of several bytes a character) and the first
    # 48 check lines; stdout: the other 16
    head = "a line of the server's start-up: 12 \u00b5s \u2264 13 \u00b5s\n".encode()
    err = [head] + [row.encode() for row in rows[:48]]
    out = [b"stdout's first line\n"] + [row.encode() for row in rows[48:]]

    def at(parts, n):  # the file's length after its first n parts
        return sum(len(part) for part in parts[:n])

    saved = {
        "err_bytes": at(err, len(err)),
        "out_bytes": at(out, len(out)),
        "segments": [
            {
                "name": "start",
                "tier": "up to 4,096",
                "begin": [0, 0],
                "end": [at(err, 17), 0],
            },  # fmt: skip
            {
                "name": "single 1",
                "tier": "up to 4,096",
                "begin": [at(err, 17), 0],
                "end": [at(err, 33), at(out, 1)],
            },  # fmt: skip
            {
                "name": "past 1",
                "tier": "past 4,096",
                "begin": [at(err, 33), at(out, 1)],
                "end": [at(err, 49), at(out, 9)],
            },  # fmt: skip
            {
                "name": "pair, the second alone",
                "tier": "up to 4,096",
                "begin": [at(err, 49), at(out, 9)],
                "end": [at(err, 49), at(out, 17)],
            },  # fmt: skip
        ],
    }
    log = b"".join(err) + b"".join(out)
    assert len(log) == saved["err_bytes"] + saved["out_bytes"]
    lines = cl.tiered(log, saved)
    # the log's lines, each once, in the files' order
    plain = [
        {k: v for k, v in line.items() if k not in ("segment", "tier")}
        for line in lines
    ]
    assert plain == cl.parse(text)
    assert [(line["segment"], line["tier"]) for line in lines] == (
        [("start", "up to 4,096")] * 16
        + [("single 1", "up to 4,096")] * 16
        + [("past 1", "past 4,096")] * 24
        + [("pair, the second alone", "up to 4,096")] * 8
    )
    # a segment's stretch: stderr's part, then stdout's
    third = cl.segment_text(log, saved, saved["segments"][2])
    assert third == "".join(rows[32:48]) + "".join(rows[48:56])
    assert cl.segment_text(log, saved, saved["segments"][0]).startswith(
        "a line of the server's start-up: 12 \u00b5s \u2264 13 \u00b5s\n"
    )


@pytest.mark.parametrize("tier", ["up to 4,096", "past 4,096"])
@pytest.mark.parametrize(
    "name, said, change, which",
    [
        (
            "ffn_median",
            "S2: in the steps {tier} tokens of context the median relative error of "
            "the MoE's output over the calls routed alike is {value} (more than "
            "{level})",
            lambda line, value: line.update(ffn=(0.9999, value, 0)),
            lambda layer, k: True,
        ),
        (
            "post_median",
            "S3: in the steps {tier} tokens of context the median post difference is "
            "{value} (more than {level})",
            lambda line, value: line.update(post=value),
            lambda layer, k: True,
        ),
        (
            "residual_median",
            "S9: in the steps {tier} tokens of context the median of the residual's "
            "relative error over the calls is {value} (more than {level})",
            lambda line, value: line.update(residual=(0.99999, value, 0)),
            lambda layer, k: True,
        ),
        (
            "ffn_layer_median",
            "S2: in the steps {tier} tokens of context layer 34's median relative "
            "error of the MoE's output over its calls routed alike is {value} (more "
            "than {level})",
            lambda line, value: line.update(ffn=(0.9994, value, 0)),
            # (one layer's calls: the median over all the tier's calls stays)
            lambda layer, k: layer == 34,
        ),
        (
            "residual_p99",
            "S9: in the steps {tier} tokens of context the 99th percentile of the "
            "residual's relative error over the calls is {value} (more than {level})",
            lambda line, value: line.update(residual=(0.9999, value, 0)),
            # (a twentieth of a tier's calls: its median stays)
            lambda layer, k: layer == 57 and k % 10 < 2,
        ),
    ],
)
def test_a_level_is_held_in_its_own_tier(cl, eight, tier, name, said, change, which):
    other = next(t for t in cl.TIERS if t != tier)
    level = cl.TIER_LEVELS[tier][name]
    args = (BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)

    def changed(where, value):
        """The judgement of the quiet calls with the figure ``value`` in the calls
        ``which`` of the tier ``where``."""
        lines, seen = in_tiers(quiet(eight)), {}
        for line in lines:
            key = (line["layer"], line["rank"])
            k = seen[key] = seen.get(key, -1) + 1
            if line["tier"] == where and which(line["layer"], k):
                change(line, value)
        return cl.judge(lines, *args, tiers=cl.TIERS)

    # a figure over both tiers' levels, in this tier's calls alone: it is held to
    # this tier's level, and the other tier's own figure is as it was
    value = round(max(level, cl.TIER_LEVELS[other][name]) * 1.01, 6)
    bad, facts = changed(tier, value)
    assert bad == [said.format(tier=tier, value=value, level=level)]
    assert facts["tiers"][tier][name] == value
    assert facts["tiers"][other][name] < cl.TIER_LEVELS[other][name]
    # ... and a figure between the two tiers' levels, where they differ, is over in
    # the tier with the lower level alone: neither tier is held to the other's
    low, high = sorted(cl.TIERS, key=lambda t: cl.TIER_LEVELS[t][name])
    between = round((cl.TIER_LEVELS[low][name] + cl.TIER_LEVELS[high][name]) / 2, 6)
    if cl.TIER_LEVELS[low][name] < between < cl.TIER_LEVELS[high][name]:
        assert changed(high, between)[0] == []
        bad, _ = changed(low, between)
        assert len(bad) == 1 and f"in the steps {low} tokens of context" in bad[0]


def test_the_tier_past_the_selection_is_held_where_the_runs_median_is_not(cl, eight):
    """A fifth of the run's calls are past 4,096 tokens: a median of theirs over its
    level leaves the run's own median far under any level."""
    up, past = cl.TIERS
    lines = in_tiers(quiet(eight))
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)
    assert bad == []
    assert {t: (f["calls"], f["alike"]) for t, f in facts["tiers"].items()} == {
        up: (160, 160),
        past: (40, 40),
    }
    quiet_median = facts["residual_median"]
    assert facts["tiers"][up]["residual_median"] == quiet_median
    value = round(cl.TIER_LEVELS[past]["residual_median"] * 1.5, 6)
    for line in lines:
        if line["tier"] == past:
            line["residual"] = (0.99999, value, 0)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)
    assert len(bad) == 1 and bad[0].startswith(
        "S9: in the steps past 4,096 tokens of context the median of the residual's"
    )
    assert facts["residual_median"] < 0.5 * cl.TIER_LEVELS[up]["residual_median"]
    assert facts["tiers"][up]["residual_median"] == quiet_median
    assert facts["tiers"][past]["residual_median"] == value
    # the largest layer's median of the MoE's output is a tier's own too (layer 34: of
    # the four the one whose MoE output is the furthest off as it is)
    lines = in_tiers(quiet(eight))
    level = cl.TIER_LEVELS[past]["ffn_layer_median"]
    for line in lines:
        if line["tier"] == past and line["layer"] == 34:
            line["ffn"] = (0.9994, round(level * 1.01, 6), 0)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)
    assert len(bad) == 1 and bad[0].startswith(
        "S2: in the steps past 4,096 tokens of context layer 34's median relative error"
    )
    assert (
        facts["tiers"][up]["ffn_layer_median"] < cl.TIER_LEVELS[up]["ffn_layer_median"]
    )
    # a tier's 99th percentile is of the tier's calls: one call of the 40 past 4,096
    lines = in_tiers(quiet(eight))
    for line in call(lines, 57, 45):
        line["residual"] = (
            0.9999,
            round(cl.TIER_LEVELS[past]["residual_p99"] * 1.01, 6),
            0,
        )
    bad, _ = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)
    assert len(bad) == 1 and "the 99th percentile" in bad[0] and "past 4,096" in bad[0]
    # ... and one call of the 160 up to it is not that tier's 99th percentile
    lines = in_tiers(quiet(eight))
    for line in call(lines, 57, 5):
        line["residual"] = (
            0.9999,
            round(cl.TIER_LEVELS[up]["residual_p99"] * 1.01, 6),
            0,
        )
    assert cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)[0] == []


def test_lines_without_a_tier_are_of_the_first(cl, eight):
    up, past = cl.TIERS
    bad, facts = cl.judge(quiet(eight), BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [] and facts["tiers"] == {
        up: {
            "calls": 200,
            "alike": 200,
            "ffn_median": facts["ffn_median"],
            "ffn_layer_median": facts["ffn_layer_median"],
            "post_median": facts["post_median"],
            "residual_median": facts["residual_median"],
            "residual_p99": facts["residual_p99"],
        },
        past: {"calls": 0, "alike": 0},
    }
    # the serving test asks for calls in both tiers
    bad, _ = cl.judge(quiet(eight), BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)
    assert bad == ["A: no checked call in the steps of the tier(s) ['past 4,096']"]


def test_a_call_whose_lines_are_in_two_tiers_is_a_cut_step(cl, eight):
    lines = in_tiers(quiet(eight))
    call(lines, 34, 39)[5]["tier"] = "past 4,096"  # (the mark fell inside the step)
    bad, facts = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED, tiers=cl.TIERS)
    assert bad == [
        "A: a call's lines are in two tiers of the log (a mark between the lines of "
        "one step): layer 34 call 39"
    ]
    assert "tiers" not in facts
    # a tier of another name is not read as one of the two
    lines = in_tiers(quiet(eight))
    for line in lines:
        if line["tier"] == "past 4,096":
            line["tier"] = "past 8,192"
    bad, _ = cl.judge(lines, BOUNDS, LAYERS, RANKS, TOKEN_ROUTED)
    assert bad == [
        "A: lines of a tier that is not one of ('up to 4,096', 'past 4,096'): "
        "['past 8,192']"
    ]
