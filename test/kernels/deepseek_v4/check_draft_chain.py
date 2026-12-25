# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro draft's launch chain at its declared width (one request's block of
6 rows, TP8) on gfx950: the embedding launch, then for each of the three stages boundary A, the
attention core, the tail (wo_b + TP8 sum + boundary B) and the FFN's two launches, then SGLang's
final ``post`` -- built and called as a served draft step does (``gfx950/t1/draft_stage.py``:
``DraftStages`` and its ``forward``), on a made-up, non-zero model and steps.

``check_draft_ffn.py`` checks the FFN's launches alone. This one checks what leaves every launch
of the chain, against SGLang's ops on the launch's own inputs (so that a launch is held to its own
bound and an error is reported where it starts), and the chain's end against a reference chain:

1. the embedding (``t1/draft_embed.py``), bit for bit against the lookup in the whole table,
   repeated to the 4 streams (declared bitwise);
2. boundary A and the tail's boundary B, twice: against SGLang's ``apply_mhc_post_pre_boundary``
   (the fused post + pre + norm, as ``check_span.py`` / ``check_span_post.py`` call it: reduction
   order), and against the steps SGLang's draft stage runs in a boundary's place
   (``NonCudaDSparkMixin.forward``: ``hc_post``, ``hc_pre``, the norm), which round the
   collapsed row where the launch does not: the arithmetic the draft changes on purpose,
   measured where it is made;
3. the attention core (``t1/draft_attn.py``) step by step -- wq_a and wkv, q_norm + wq_b, the
   rows it writes into the stage's ring, the attention with the sink and the inverse RoPE, wo_a
   -- each on the launch's own output of the step before, and from the stage's input to wo_a's
   output in one; the ring outside the step's rows is to be left as it was;
4. the tail's summed attention output against wo_b's rule on the launch's own wo_a rows, summed
   over the ranks;
5. the FFN: the route against SGLang's rule, each row of the output against
   ``aiter.fused_moe`` on that route, summed over the ranks (``check_draft_ffn.py``'s checks,
   on the chain's rows);
6. the chain's final hidden states and each stage's ring rows against a reference chain made of
   the ops above fed each other's outputs (its experts on the route the launches took: 5 holds
   that route to SGLang's rule). This is no bound on a launch's arithmetic: a last bit of a
   launch's output turns codes of the next one's FP8 input quant, so two right chains are per
   cents apart after three stages (``--drift`` shows how far two chains of the same rules
   are). It is a coarse gate against a wrong pointer, a ring row that was not written, a stage
   handed another's tuple or a NaN; only the first stage's ring rows, whose input is the same
   bits in both chains, are held tightly. And a wiring check: SGLang's ``post`` on the chain's
   own last tuple gives the chain's hidden states;
7. every output made from a sum over the ranks the same bytes on every rank; no NaN or infinity;
   no guard error word;
8. a draft step's launches in one graph, captured on a side stream as SGLang captures its decode
   graphs and replayed on the other steps through the same buffers, bit for bit against eager.

The steps (``STEPS``) are a request's ring as served -- 134 rows, so that the streams wrap --
with three blocks of one request in a row (the later ones read the rows the earlier wrote; the
third is written across the ring's end), a request's first positions, a window that fills
inside the block, and a graph capture's warm-up (the positions argument zeros).

Every bound is derived from where the two sides round (``BOUNDS``), not taken from a run, and
every comparison prints its measured value next to its bound, also when it passes. Where an
output is a sum rounded once to bf16 (wq_a, wkv, wo_a), and for the ring rows a step writes,
the tensor is held by its relative error and its rows by count: the values that differ from
the reference's, none of them further off than a step (``BOUNDS``: COUNT). q_norm + wq_b
is judged the same way, and a row of it that is not within the count must be within it against
the rule with one input's FP8 code a step off or one group's scale moved (``BOUNDS``: QUANT).
Two readings are printed and not judged, each next to what ``BOUNDS`` infers of the
arithmetic: in how many (row, head) the differing values of an attention output sit; and wq_a
and wkv on rows that hold one group of 128 values, against the exact sum of the group's 128
products (``block_probe``, after the replays).

What this check is not. The attention core's reference (3) is a transcription into torch of
SGLang's source (``DSparkAttention.forward`` and what it calls: the block-scaled FP8 linears, the
norms, the RoPE, the SWA decode with the sink in its split and reduce order, the probabilities
rounded to bf16 where it rounds them, wo_a), not SGLang's module: the module needs a server's
attention backend and KV pool. What stands behind the transcription: its rules give the same
bits, on 72 of 72 intermediate tensors (three steps, three stages), as an independent torch
reference of the same source that was held to recorded served steps (that reference is not
in this repository). How far the launches' chain is from SGLang's own draft forward on served
steps -- the unfused steps and the routers of its own included -- is not this check's to say:
that is measured on served steps, as a distribution.
The ring and the step's SWA metadata are made here, under the names and layouts
``draft_stage.SGLANG_READS`` lists; what ``layer_state.draft_blockers`` and
``layer_state.moe_state`` read off SGLang's modules is the unit tests' (they are stood in
here). The sampler launch has a check of its own (``check_draft_markov.py``).

``--dry``: no GPU, one process, one rank's shard, no launch: the model, the steps, the ring and
the metadata made on CPU; the reference chain in float64 and, in the launches' place, the same
rules accumulated in fp32; SGLang's fused boundary and its unfused steps replaced by their
torch rules and the experts by a made-up function (none runs without a GPU). Every comparison
must pass on that pair, and with one tensor of a segment changed in one stage (one a segment,
a stage), or a stage's attention computed without the sink, exactly that comparison of that
stage must fail.

``--drift``: no GPU, no check: how far a chain of the rules drifts by itself on the draft
made here -- the rules accumulated in fp32 against the same rules in float64 (a segment of
the two agrees to 1e-4), tensor by tensor down the stages, next to each stage's sizes: the
floor under what a chain's end can be held to. ``--stream-rms`` sets the size of the
residual streams (the made vocab's rows; a sublayer's output keeps its size): the smaller the
streams are against a sublayer's output, the further the chain drifts.

Exit 0: all pass; 1: a check failed.

    torchrun --nproc-per-node 8 test/kernels/deepseek_v4/check_draft_chain.py [--steps 6] [--replays 30]
    python3 test/kernels/deepseek_v4/check_draft_chain.py --dry
    python3 test/kernels/deepseek_v4/check_draft_chain.py --drift [--stream-rms 0.3]
"""

import argparse
import hashlib
import importlib
import os
import sys
import threading
import time
import traceback
from types import SimpleNamespace

# The recipe's switch for SGLang's own ops (test/e2e/deepseek_v4_server.py; SGLang's default
# is off): as the recipe has it, unless the caller set it. It chooses aiter's kernels for the
# fused boundary and the post; SGLang's unfused ``hc_pre`` asks its TileLang kernel first
# whatever this switch says. Which implementation each step took is counted and printed.
for _k, _v in {"SGLANG_USE_AITER": "1"}.items():
    os.environ.setdefault(_k, _v)

import attn_ref as ref  # noqa: E402
import check_cross_layer as cl  # noqa: E402
import check_draft_ffn as cdf  # noqa: E402
import check_ffn as cf  # noqa: E402
import check_span as cs  # noqa: E402
import check_span_post as csp  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from sgl_amd_mono.deepseek_v4 import draft as spec  # noqa: E402

F32, F64, BF16 = ref.F32, ref.F64, ref.BF16
ROWS = (
    6  # a draft block's rows a request (``draft_stage.ROWS``: checked before a launch)
)
STAGES = 3
HC = cs.HC
SHARD = 64  # a rank's rows of the made-up vocab
VOCAB = ref.TP * SHARD
WINDOW = 128  # the sliding window (``draft_attn.WIN``)
RING = WINDOW + ROWS  # a request's ring rows as served: the window and a block (134)
SLOTS, SLOT = 3, 1  # the request slots made, the request's
LAYER0 = 43  # the KV layer id of the draft's first stage (any: the made pool indexes from it)
POSITIONS = 4096  # RoPE table rows made
# The made sublayers' outputs against the residual streams (rms 1): the first gfx950 run of
# this check read the FFN's output at 41 times the streams with check_ffn's experts as they
# are, and its chain's end 0.1 off the reference chain's -- an FFN's two FP8 quants on an input
# a per cent off, with nothing else in the streams. The made experts' down scales are
# therefore 2^-FFN_SHIFT of check_ffn's (the E8M0 bytes less FFN_SHIFT: the same arithmetic,
# another exponent; output rms 0.16) and wo_a's rows small (the summed attention output 0.08
# under a full window, 0.3 over a request's first keys).
FFN_SHIFT = 8
WO_A_STD = 0.005
# The steps, by their block's first position. Past the first 133 positions a row's stream
# wraps the ring. ``continues``: the rings are what the step before left (a request's next
# block reads the rows its last one wrote). ``warmup``: the positions argument is zeros while
# the metadata is a block's, as in a graph capture's warm-up (``draft_attn.py`` takes a row's
# window from the metadata).
STEPS = (
    {"first": 1057, "what": "a full window"},
    {"first": 1063, "what": "the request's next block", "continues": True},
    {
        "first": 1069,
        "what": "its next, written across the ring's end",
        "continues": True,
    },
    {"first": 3, "what": "a request's first positions"},
    {"first": 125, "what": "a window that fills inside the block"},
    {"first": 1000, "what": "a graph capture's warm-up", "warmup": True},
)

# ---------------------------------------------------------------- the bounds
# How far a right launch may be from its reference. The bounds of the launches' outputs are the
# draft spec's (``spec.NUMERICS``, which ``bound`` reads). What follows is how each is derived,
# under its name: from where the two sides round, before any gfx950 reading -- a reading far
# above the size expected here is a finding to explain, not a number to take over. ``BOUNDS``
# below holds the chain's own gates, which bound no launch. Two step sizes carry the
# derivations:
STEP16 = 0.0055  # a bf16 step against its value: 2^-8 to 2^-7 of it, 0.0055 rms
STEP8 = 0.09  # an E4M3 step against its value: 2^-4 to 2^-3 of it
#
# embed.x4.max_abs = 0.0
# bitwise: one rank's shard holds a row, the other ranks add zeros
#
# attn.step.rel = 5e-4
# ONCE -- a sum in fp32 in another order, rounded once to bf16. Such a sum of this
# check's sizes is 1e-7 to 1.5e-6 of the row's rms from the exact one in any order
# (simulated); two sides kappa apart before the rounding read rel = sqrt(3.5e-3 kappa)
# after it (COUNT, below): 2e-5 to 7e-5 expected.
# wo_a, a bf16 MFMA's sum (gfx950: 3e-5 and less), and the ring rows the step writes
# (gfx950: the same bits) are judged by count on their rows (COUNT). Their tensor: 8e-5
# at wo_a's kappa, and one value of four times the rms a step off is 2.8e-4 of wo_a's
# 12288 values by itself (of a step's 3072 ring row values, one of 3.5 times the rms is
# 5e-4). Held: 5e-4.
#
# boundary.out.rel = 1e-3
# a boundary's four outputs against SGLang's fused op, which takes its statistics from
# its own streams (it is one op: it cannot be handed the launch's). A value of the
# streams that rounds the other way moves a statistic by STEP16 / sqrt(28672) = 3e-5; a
# row may hold 34 such values (COUNT: the unfused comparison's): 1.9e-4 on a logit, twice
# that on a comb entry, 3.8e-4, and the collapsed row by a quarter of the logit's, 5e-5
# of its rms: x reads sqrt(3.5e-3 * 5e-5) = 4e-4. Held: 1e-3 (gfx950: the streams the
# same bits, and 5e-5 and less).
#
# attn.fp8.rel = 1e-3
# FP8 -- wq_a and wkv, the block-scaled FP8 GEMMs: the scaled FP8 MFMA's sum over a block
# is not the exact sum of its 128 products; the result is then rounded to bf16. That is
# INFERRED from gfx950 readings, not from the instruction's definition. Against the same
# float64 rule these two read 1e-4 to 4e-4, and the target's FP8 GEMMs of the same kind
# 2e-4 to 4e-4, where the sums of a bf16 MFMA read 3e-5 and less (wo_a here) and 2e-6
# (the target's compressor); wq_b, 12 blocks a value, reads as wq_a, 56 blocks a value;
# and what the launch does behind the MFMA, an fp32 multiply-add a block, is 1.5e-6 and
# less from the exact sum in any order (simulated). Sums 1e-5 of the row's rms from the
# exact ones give rel sqrt(3.5e-3 * 1e-5) = 1.9e-4 (COUNT, below); the readings put them
# 2e-6 to 5e-5 apart. ``block_probe`` prints, for a block by itself, how many values
# differ.
# Its rows are judged by count (a row's relative error weighs a value by its size: the
# worst kv row of 864 read 7.7e-4 where no tensor read above 4e-4). The tensor is held
# at 1e-3: what sums 3e-4 of the row's rms apart read (rel^2 / 3.5e-3); the rows' kappa
# gives 6e-4.
#
# attn.attend.rel = 1e-3
# ATTEND -- the attention's output: sums in fp32 in another order, as ONCE, with one
# rounding more than ONCE has, the probabilities' to bf16 before P.V. The launch's
# probability (fp32) and the rule's (float64) are about 1e-6 apart before it, so one
# probability in 2000 to 25000 rounds to the adjacent bf16 value. That key then moves
# the whole output of its (row, head) by its weight times a step, about 5e-4 of it,
# which the output's own rounding makes 1e-3 of that head; a head with no such
# probability reads as ONCE. Simulated on these sizes (6 rows of 16 heads, 128 keys):
# the tensor 0 to 3e-4, by whether a probability of the step rounded the other way, its
# worst row 4e-4 to 5e-4, to 8e-4 over a request's first keys. gfx950: 5e-6 to 1.9e-4,
# the worst row 4.6e-4. The comparison prints how the values that differ sit in the 96
# (row, head): in few of them, if this is the reason. Held: 1e-3.
#
# attn.rows.rel = 2e-3
# QUANT -- q_norm + wq_b: an FP8 GEMM as wq_a, behind a norm that is rounded to bf16
# before the GEMM's per-128 quant. Its rows are judged by count as wq_a's (COUNT, below),
# with one thing more that a right launch does: the norm's factor is an fp32 reciprocal
# root of a sum of 1536 squares, the launch's can be an fp32 value or two from the
# rule's, and one normed value in 4e4 then rounds to the adjacent bf16 value. Nothing
# changes unless that value's E4M3 code turns (one case in 16: one value of the row's
# 1536 an E4M3 step off, 1.6e-3 to 3.2e-3 of the row) or it is its group's largest (one
# in 128: the group's scale a bf16 step off, 5.5e-3 to 9e-3 of the row). gfx950 read one
# such row in 864, 1.9e-3, and a factor an fp32 value or two off brought it to 2e-4.
# So a row that is not within the count against the rule must be within it against the
# rule with ONE input's code a step off (or TWO: a factor that is off rounds more than
# one value of its row the other way once in 30 such rows), or with ONE group's scale
# moved by its largest value's bf16 step (``quant_judged``); a row that none of these
# explains fails. Such a row is 0.3% of the rows: at most QUANT_ROWS of a comparison's 6
# (three once in 3e6).
# ROWS -- the ring rows from the stage's input: wkv (FP8), then the norm, a rounding, the
# RoPE of the last 64 values, a rounding. A kv value that is off stays about as far off
# behind the norm (whose own rounding adds a sixth to its square), and the values that
# are off move the norm's factor, which rounds a few more of the row's values the other
# way: a ring row reads 1.2 to 1.5 times what its kv row reads. A kv row at FP8's kappa
# reads sqrt(3.5e-3 kappa) = 6e-4 and -- a row of 512 is few values, one large value a
# step off is 7e-4 of it -- 1.5e-3 once in 1e5 rows (simulated). Held: 2e-3 (gfx950:
# 1.3e-3 and less).
#
# attn.out.rel = 1e-2
# CORE -- the attention core in one, the stage's input to wo_a's output: wq_a (FP8),
# q_norm + wq_b (QUANT), then the heads' norm, the attention and wo_a each round a value
# that differs everywhere by d: a share d / STEP16 lands on the other side, rel
# sqrt(d * STEP16). The heads differ by about 1e-3 over a tensor (a q_lora value a step
# off, FP8's, turns its code in wq_b's quant in one case in 16: QUANT's 2e-3 on that
# row): 2.3e-3, then 3.6e-3; from QUANT's largest, 9e-3: 7.0e-3, 6.2e-3. gfx950: 4.1e-3 and
# less, the worst row 6.3e-3. Held: 1e-2.
#
# tail.attn_out.rel = 2e-3
# SUM -- wo_b and the sum over the ranks: a rank's partial as FP8 (wo_b is such a GEMM),
# eight of them, and a partial's value a step off moves the sum's own rounding in about
# a third of the cases: the sum reads sqrt(8 / 3) of what a partial reads, 1.6e-3 at
# FP8's bound and 3.9e-4 at the 2.4e-4 a partial reads (gfx950: 3.9e-4 to 4.1e-4).
#
# boundary.unfused_x.rel = STEP16
# UNFUSED -- the arithmetic the draft's boundary changes on purpose. SGLang's draft stage
# runs post, pre and the norm as steps of their own (``NonCudaDSparkMixin.forward``) and
# rounds the collapsed row to bf16 before the norm; the launch, as the fused boundary,
# rounds the normed row alone. The extra rounding moves a value by STEP16 / sqrt(12), and
# the last rounding then lands a step away for a quarter to a third of the values: rel =
# STEP16 * sqrt(1/4 to 1/3) = 2.7e-3 to 3.2e-3 expected for x (gfx950: 2.5e-3 to 2.9e-3,
# the worst row 3.0e-3). Held: a step in every value.
#
# boundary.unfused.rel = 1e-4
# The boundary's other outputs round at the same points on both sides:
# - the residual streams are the post's sums, 5 products in fp32 -- 9 roundings a side,
#   each a quarter of an fp32 step (rms) of a term: the two sides 2e-7 of the row's rms
#   apart -- rounded once to bf16: judged by count (COUNT, below; gfx950: the same
#   bits). Their tensor: sqrt(3.5e-3 kappa) = 2.6e-5, and one value of four times the
#   rms a step off is 7.5e-5 of a tensor by itself: held 1e-4. The first stage's are the
#   embedding itself (comb the identity, post zero: every stream is 1 v plus zeros, which
#   is exact): the same bits.
#
# boundary.unfused_stat.rel = 3e-5
# - post and comb are fp32 statistics of one dot product over the streams' 28672 values,
#   taken on the launch's own streams on both sides (one value of the streams a bf16
#   step off would move a statistic by STEP16 / sqrt(28672) = 3e-5 by itself). The dot
#   product summed in fp32 one value after the other is 3e-6 of its size from the exact
#   one (rms; in lanes, less); two sides and three standard deviations: 1.3e-5 on a
#   logit, which is what a post moves by at most. A comb entry, a softmax's, moves by up
#   to twice that, 2.5e-5, and the sinkhorn's 40 normalisations add 1e-7 each: 2.9e-5
#   (gfx950: 2.5e-6 and less). Held: 3e-5.
#
# ffn.moe.cosine, ffn.moe.rel
# the FFN's sum against aiter.fused_moe's (read on gfx950 by check_draft_ffn.py: rel 4e-3),
# here on each row
BOUNDS = {
    # CHAIN -- the launches' chain against the reference chain. No bound on a launch's
    # arithmetic can be derived for it: a last bit of a launch's output turns codes of the
    # next launch's FP8 input quant, and three stages of that leave two right chains per
    # cents apart (--drift: 2e-3 to 4e-3 at the end, 7e-3 to 1e-2 at the last stage's ring
    # rows, for the rules in fp32 against the rules in float64 on this draft). A coarse
    # gate, then, against what a chain can do wrong that a segment's own comparison does not
    # see -- a wrong pointer, a ring row that was not written, a stage handed another's
    # tuple, a NaN: unrelated rows are 1.4 apart, a row that was not written 1.
    "chain.x4.rel": 0.3,
    "chain.rows.rel": 0.3,
    # ... except the first stage's ring rows: the stage's input is the same bits in both
    # chains (the embedding), so they are held as the core from its input is (CORE)
    "chain.rows0.rel": 1e-2,
}
# COUNT -- where a launch's output is a sum rounded once to bf16 (wq_a, wkv, wo_a), a row's
# relative error says little: it weighs a value that rounded the other way by its size, and
# one value of twice the row's rms a step off is 7e-4 of a row of 512 by itself. The rows of
# those lines are judged by count instead. The two sides are taken to be kappa of the row's
# rms apart before the rounding (the rms of their difference, which does not shrink with the
# value). Then:
# - a value differs where the difference crosses a rounding point, with probability
#   |difference| / step, so it is mostly small values, whose steps are small, that differ. A
#   row may hold n = m + 6 sqrt(m) + 2 values that differ, m the sum over the reference
#   row's values of min(1, 0.8 kappa rms / step): the row's own steps, whatever the
#   distribution of its values (for Gaussian values m = 0.8 c (1.06 - ln c) of them, c = 148
#   kappa; simulated: no row in 1e5 above its n);
# - a value that differs is one step off, or, where its step is smaller than the difference
#   (a value near zero: 6% to 14% of those that differ), no further off than a step and
#   6 kappa of the row's rms. One value further off fails the comparison at once;
# - the tensor's relative error, sqrt(3.5e-3 kappa) expected, is held to the class's bound.
# kappa by the line (class.line):
KAPPA = {
    # FP8: 1e-4. NOT derived: the scaled FP8 MFMA's arithmetic inside a block is not known
    # here. It is what gfx950 reads of it, doubled -- the readings' relative errors give
    # 2e-6 to 5e-5 (rel^2 / 3.5e-3), their counts 0.6e-5 to 2.4e-5. A reading beyond it is
    # to be explained first, not taken over. Of Gaussian values n is about 68 of wkv's 512
    # and 157 of wq_a's 1536; rel 6e-4 at it.
    "attn.fp8.wq_a": 1e-4,
    "attn.fp8.wkv": 1e-4,
    "attn.fp8.wq_b": 1e-4,  # q_norm + wq_b (QUANT): about 650 of a row's 8192
    # a bf16 MFMA's sum: 2e-6 (an fp32 sum of this size in another order is 1.5e-6 and less
    # from the exact one, simulated; wo_a reads 2e-7 and less): n about 20 of wo_a's 2048
    "attn.step.wo_a": 2e-6,
    # the ring rows a step writes are no sum (below): a value that differs is a step off
    "attn.step.rows": 0.0,
    # a boundary's residual streams against SGLang's unfused post (BOUNDS: UNFUSED): 5
    # products in fp32 on either side; n about 34 of a row's 4 x 7168
    "boundary.unfused.residual": 2e-7,
}
# ... and where the count is not kappa's: the ring rows a step writes. The norm's factor an
# fp32 value or two from the rule's rounds one normed value in 4e4 the other way, 0.012 a
# row of 512, by one step; the RoPE then turns that value and its pair's other one, each no
# further off than a step of its own and two of the pair's length (``pair_steps``). Held: 4.
ROW_LIMIT = {"attn.step.rows": 4}
QUANT_ROWS = 2  # rows of a q_norm + wq_b comparison that may take QUANT's explanation
BOUNDARY_NAMES = {  # a boundary's fn, scale, base and the norm's weight
    "A": ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "input_layernorm.weight"),
    "B": (
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "post_attention_layernorm.weight",
    ),
}


def bound(name: str):
    """A bound by its name: the draft spec's, or one of the chain's gates (None: none)."""
    return spec.NUMERICS.bounds.get(name, BOUNDS.get(name))


# "a step in every value" (boundary.unfused_x's derivation) is this file's step size
assert bound("boundary.unfused_x.rel") == STEP16
# the embedding is held bit for bit (``same``), which is what the draft spec declares of it
# (a max_abs bound of zero)
assert bound("embed.x4.max_abs") == 0.0


# ---------------------------------------------------------------- a draft made here
def make_attn(stage: int, rank: int, dev) -> dict:
    """A draft stage's attention tensors on this rank, under SGLang's names and in the dtypes,
    shapes and layouts ``draft_stage._stage_weights`` requires (FP8 weights with fp32 scales a
    128 x 128 block in aiter's preshuffled layout, wo_a bf16 row-major), with the scales
    ``attn_ref.make_layer`` gives a served layer's; the heads' sinks (fp32, one a local head)."""
    g = torch.Generator(device=dev).manual_seed(7300 + 977 * stage + 131 * rank)

    def uniform(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=g, device=dev)

    def normal(mean, std, *shape):
        return mean + std * torch.randn(*shape, generator=g, device=dev)

    heads, groups = ref.HEADS * ref.HEAD_DIM, ref.GROUPS * ref.O_LORA
    a = {
        "wq_a.weight": ref._fp8_weight(g, ref.Q_LORA, ref.HIDDEN, dev),
        "wq_a.weight_scale_inv": uniform(
            2.4e-4, 4.9e-4, ref.Q_LORA // 128, ref.HIDDEN // 128
        ),
        "wkv.weight": ref._fp8_weight(g, ref.HEAD_DIM, ref.HIDDEN, dev),
        "wkv.weight_scale_inv": uniform(
            2.4e-4, 4.9e-4, ref.HEAD_DIM // 128, ref.HIDDEN // 128
        ),
        "q_norm.weight": normal(0.0285, 0.0027, ref.Q_LORA).to(BF16),
        "wq_b.weight": ref._fp8_weight(g, heads, ref.Q_LORA, dev),
        "wq_b.weight_scale_inv": uniform(
            2.4e-4, 9.8e-4, heads // 128, ref.Q_LORA // 128
        ),
        "kv_norm.weight": normal(0.57, 0.06, ref.HEAD_DIM).clamp_min(0.1).to(BF16),
        "wo_a.weight": normal(0.0, WO_A_STD, groups, heads // ref.GROUPS).to(BF16),
        "wo_b.weight": ref._fp8_weight(g, ref.HIDDEN, groups, dev),
        "wo_b.weight_scale_inv": uniform(
            2.4e-4, 4.9e-4, ref.HIDDEN // 128, groups // 128
        ),
        "attn_sink": normal(0.0, 0.5, ref.HEADS).float(),
    }
    return {k: v.contiguous() for k, v in a.items()}


def make_model(rank: int, dev, experts: bool = True, stream_rms: float = 1.0) -> dict:
    """A draft of three stages on this rank: the vocab's whole table (the ranks share it; a
    rank's shard is ``SHARD`` rows of it; rows of rms ``stream_rms``, by default the order of
    a served draft's residual streams), the RoPE table, and a stage's mHC parameters of both
    sublayers (shared), attention tensors (this rank's) and MoE (``check_draft_ffn.make_stage``:
    this rank's experts, the shared gate and bias; ``experts`` False: the gate and bias alone)."""
    shared = torch.Generator(device=dev).manual_seed(8800)
    table = torch.randn(VOCAB, ref.HIDDEN, generator=shared, device=dev) * stream_rms
    table = table.to(BF16)
    stages = []
    for i in range(STAGES):
        g = torch.Generator(device=dev).manual_seed(8900 + 31 * i)
        mhc = {**cs.mhc_params(g, dev), **cl.ffn_mhc_params(g, dev)}
        if experts:
            moe = cdf.make_stage(i, rank, dev)
            router = moe[0]
            ref.as_bytes(router["experts.w2_weight_scale_inv"]).sub_(FFN_SHIFT)
        else:
            moe, router = None, cdf.make_router(i, dev, cdf.BIASES[i])
        stages.append(
            {"mhc": mhc, "attn": make_attn(i, rank, dev), "moe": moe, "router": router}
        )
    return {
        "rank": rank,
        "table": table.contiguous(),
        "freqs_cis": ref.rope_tables(dev, POSITIONS)[0],
        "stages": stages,
    }


def make_steps(count: int, dev) -> list:
    """The first ``count`` of ``STEPS``, the same on every rank: the block's token ids (a
    shard's first and last row and the vocab's last among them), the positions argument, the
    SWA metadata the dsv4 backend hands a step (each row's stream: the ring rows of the last
    ``WINDOW`` positions up to its own; the rows this step writes) and, where the step does
    not continue the one before, each stage's ring before it (rows of a served ring's scale;
    the request's slot is ``SLOT``)."""
    steps = []
    for n, made in enumerate(STEPS[:count]):
        g = torch.Generator(device=dev).manual_seed(6100 + 17 * n)
        first, continues = made["first"], bool(made.get("continues"))
        at = first + torch.arange(ROWS, device=dev, dtype=torch.int64)
        ids = torch.randint(0, VOCAB, (ROWS,), generator=g, device=dev)
        ids[:4] = torch.tensor([0, SHARD - 1, SHARD, VOCAB - 1], device=dev)
        idx = torch.zeros(ROWS * WINDOW, dtype=torch.int32, device=dev)
        ptr = torch.zeros(ROWS + 1, dtype=torch.int32, device=dev)
        end = 0
        for t in range(ROWS):
            p = first + t
            keys = torch.arange(max(0, p + 1 - WINDOW), p + 1, device=dev)
            idx[end : end + len(keys)] = (SLOT * RING + keys % RING).to(torch.int32)
            end += len(keys)
            ptr[t + 1] = end
        rings = None
        if not continues:
            rings = [
                (
                    torch.randn(SLOTS * RING, ref.HEAD_DIM, generator=g, device=dev)
                    * 0.57
                ).to(BF16)
                for _ in range(STAGES)
            ]
        steps.append(
            {
                "n": n,
                "first": first,
                "what": made["what"],
                "continues": continues,
                "ids": ids.to(torch.int64).contiguous(),
                "positions": (torch.zeros_like(at) if made.get("warmup") else at),
                "idx": idx,
                "ptr": ptr,
                "loc": (SLOT * RING + at % RING).to(torch.int32).contiguous(),
                "rings": rings,
            }
        )
    return steps


# ---------------------------------------------------------------- the rules (SGLang's source, in torch)
def lookup(model: dict, ids: torch.Tensor) -> torch.Tensor:
    """The embedding as SGLang's (``VocabParallelEmbedding`` + the TP sum + ``_expand_hc``): the
    table's rows, repeated to the 4 streams."""
    return model["table"][ids][:, None, :].expand(-1, HC, -1).contiguous()


def linear(a: dict, name: str, x: torch.Tensor, dt) -> torch.Tensor:
    """A block-scaled FP8 linear as SGLang runs it on gfx950: the bf16 rows quantized per 128
    (aiter's per-1x128 quant), times the weight (``attn_ref.dense_weight``), accumulated in
    ``dt`` and rounded once to bf16."""
    codes, scale = ref.per1x128_quant(x)
    xq = ref.fp8_decode(codes).to(dt) * scale.to(dt).repeat_interleave(128, 1)
    return ref.to_bf16(xq @ ref.dense_weight(a, name).to(dt).t())


def rms(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + ref.EPS)


def normed(x: torch.Tensor, w, dt) -> torch.Tensor:
    """An RMS norm of bf16 rows at the points SGLang's kernels round at: the reciprocal root in
    fp32 of the mean of the squares (accumulated in ``dt``), ``(x r) w`` in fp32, rounded once
    to bf16. ``w`` None: no weight (the query's heads)."""
    xf = x.to(F32)
    r = torch.rsqrt((xf.to(dt) ** 2).mean(-1, keepdim=True).to(F32) + ref.EPS)
    y = xf * r
    return ref.to_bf16(y if w is None else y * w.to(F32))


def rope_of(model: dict, positions: torch.Tensor) -> tuple:
    """(cos, sin) of the rows' positions out of ``freqs_cis``: fp32 [rows, 32]."""
    fc = model["freqs_cis"][positions]
    return fc.real.to(F32), fc.imag.to(F32)


def rope_inverse(n: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``attn_ref.rope_forward``'s inverse rotation (re c + im s, im c - re s), each product
    rounded once."""
    n0, n1 = n[..., 0::2], n[..., 1::2]
    o0 = (n0.to(F64) * cos.to(F64) + (n1 * sin).to(F64)).to(F32)
    o1 = (n1.to(F64) * cos.to(F64) - (n0 * sin).to(F64)).to(F32)
    return torch.stack([o0, o1], -1).flatten(-2)


def rule_qkv(a: dict, x: torch.Tensor, dt) -> tuple:
    """``wq_a(x)``, ``wkv(x)`` (``_compute_q`` / ``kv_proj_only``): bf16 [rows, 1536], [rows, 512]."""
    return linear(a, "wq_a", x, dt), linear(a, "wkv", x, dt)


def rule_q(a: dict, q_lora: torch.Tensor, dt) -> torch.Tensor:
    """``wq_b(q_norm(q_lora))`` (``_normalize_q_lora`` on HIP: the RMS norm's bf16 rows): the
    heads before their own norm and RoPE, bf16 [rows, 16 x 512]."""
    return linear(a, "wq_b", normed(q_lora, a["q_norm.weight"], dt), dt)


def rule_rows(a: dict, kv: torch.Tensor, cos, sin, dt) -> torch.Tensor:
    """The rows a step stores into the stage's ring (``_store_block_kv``: the fused norm + RoPE
    of the kv latent): the RMS norm with ``kv_norm``'s weight rounded to bf16, the last 64 dims
    rotated at the row's position and rounded to bf16."""
    n = normed(kv, a["kv_norm.weight"], dt)
    tail = ref.rope_forward(n[..., ref.NOPE :].to(F32), cos, sin).to(BF16)
    return torch.cat([n[..., : ref.NOPE], tail], -1)


TILE = 16  # keys a split of SGLang's SWA decode (16 splits of 16 keys a window)
MANY = 8  # values of a head's 512: more of them differing is a head moved as a whole
PROBE_GROUPS = (0, 27, 55)  # the groups of 128 the block probe leaves in, one at a time


def attend(scores, keys, sink, exact: bool = False) -> torch.Tensor:
    """One row of SGLang's SWA decode with the sink (``sparse_attn_v4_paged_decode``'s split and
    reduce kernels; ``draft_attn.py``'s ``swa`` group keeps their order): the row's stream in
    tiles of 16 keys; a tile's probabilities against its own largest score, p = exp(s - m_k),
    rounded to the keys' bf16 for the tile's P.V and unrounded in the tile's sum; the tiles
    reduced with exp(m_k - m); the sink, a logit of its own with no value, folded into the sum
    last. scores [heads, keys], keys [keys, 512], sink [heads] -> [heads, 512] in the scores'
    dtype. ``exact``: the probabilities not rounded (the softmax itself)."""
    heads, n = scores.shape
    tiles = -(-n // TILE)
    pad = tiles * TILE - n
    s = torch.cat([scores, scores.new_full((heads, pad), float("-inf"))], 1)
    s = s.reshape(heads, tiles, TILE)
    k = torch.cat([keys, keys.new_zeros(pad, keys.shape[1])], 0).reshape(
        tiles, TILE, -1
    )
    m_k = s.amax(-1)
    p = torch.exp(s - m_k[..., None])  # a key past the stream: 0
    acc_k = torch.einsum("htj,tjd->htd", p if exact else ref.to_bf16(p).to(p.dtype), k)
    m = m_k.amax(-1)
    a_k = torch.exp(m_k - m[:, None])
    total = (p.sum(-1) * a_k).sum(-1)
    acc = (acc_k * a_k[..., None]).sum(1)
    m_fin = torch.maximum(m, sink)
    a_kv = torch.exp(m - m_fin)
    return acc * a_kv[:, None] / (total * a_kv + torch.exp(sink - m_fin))[:, None]


def rule_o(
    a: dict, q, ring, step: dict, cos, sin, dt, exact: bool = False, sink: bool = True
):
    """The attention on the heads ``q`` (``fused_q_norm_rope``: each head's RMS norm rounded to
    bf16, RoPE of its last 64 dims; then the backend's SWA decode with ``attn_sink`` over each
    row's stream, ``attend``; then the inverse RoPE of the last 64 dims): bf16 [rows, 16 x
    512]. ``ring``: the stage's ring with the step's rows in it. ``sink`` False: the decode of
    a kernel that left the sink out (what the check must not pass)."""
    rows = q.shape[0]
    qh = normed(q.reshape(rows, ref.HEADS, ref.HEAD_DIM), None, dt)
    tail = ref.rope_forward(qh[..., ref.NOPE :].to(F32), cos[:, None], sin[:, None])
    qh = torch.cat([qh[..., : ref.NOPE], tail.to(BF16)], -1)
    bias = a["attn_sink"].to(dt)
    if not sink:
        bias = torch.full_like(bias, float("-inf"))
    idx, ptr = step["idx"].long(), step["ptr"].tolist()
    out = torch.zeros(rows, ref.HEADS, ref.HEAD_DIM, dtype=dt, device=q.device)
    for t in range(rows):
        keys = ring[idx[ptr[t] : ptr[t + 1]]].to(dt)
        scores = (qh[t].to(dt) @ keys.t()) * ref.HEAD_DIM**-0.5
        out[t] = attend(scores, keys, bias, exact)
    o = ref.to_bf16(out)
    tail = rope_inverse(o[..., ref.NOPE :].to(F32), cos[:, None], sin[:, None])
    return torch.cat([o[..., : ref.NOPE], tail.to(BF16)], -1).reshape(rows, -1)


def rule_woa(a: dict, o: torch.Tensor, dt) -> torch.Tensor:
    """wo_a (``_apply_wo_a_bf16_matmul``: ``einsum("tgd,grd->tgr")`` over the rank's 2 groups of
    8 heads, bf16): bf16 [rows, 2 x 1024]."""
    rows = o.shape[0]
    w = a["wo_a.weight"].reshape(ref.GROUPS, ref.O_LORA, -1).to(dt)
    y = torch.einsum("tgd,grd->tgr", o.reshape(rows, ref.GROUPS, -1).to(dt), w)
    return ref.to_bf16(y).reshape(rows, -1)


def with_rows(ring: torch.Tensor, loc: torch.Tensor, rows: torch.Tensor):
    out = ring.clone()
    out[loc.long()] = rows
    return out


def mixed(p: dict, side: str, r: torch.Tensor, dt) -> tuple:
    """The mHC statistics of the streams ``r`` by SGLang's torch path (the CPU branch of
    ``_mix_stats_impl`` with ``hc_split_sinkhorn``'s rule): (pre, post, comb)."""
    fn, scale, base = (p[n].to(dt) for n in BOUNDARY_NAMES[side][:3])
    flat = r.to(dt).flatten(1)
    mixes = (flat @ fn.t()) * rms(flat)
    pre = torch.sigmoid(mixes[:, :HC] * scale[0] + base[:HC]) + ref.EPS
    post = 2 * torch.sigmoid(mixes[:, HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    c = (mixes[:, 2 * HC :] * scale[2] + base[2 * HC :]).reshape(-1, HC, HC)
    c = torch.softmax(c, -1) + ref.EPS
    c = c / (c.sum(-2, keepdim=True) + ref.EPS)
    for _ in range(cs.SINKHORN - 1):
        c = c / (c.sum(-1, keepdim=True) + ref.EPS)
        c = c / (c.sum(-2, keepdim=True) + ref.EPS)
    return pre, post.to(F32), c.to(F32)


def rule_boundary(p: dict, side: str, x, residual, post, comb, dt) -> tuple:
    """The fused mHC boundary in torch: the post (rounded to bf16), the statistics and the
    collapse of the rounded streams, the norm of the collapsed row with its weight, rounded
    once: (residual', x', post', comb'). The dry run's stand-in for the fused op, which needs
    the GPU."""
    r = rule_post(x, residual, post, comb, dt)
    pre, post2, comb2 = mixed(p, side, r, dt)
    xc = (pre[:, :, None] * r.to(dt)).sum(1)
    nw = p[BOUNDARY_NAMES[side][3]].to(dt)
    return r, ref.to_bf16(xc * rms(xc) * nw), post2, comb2


def rule_unfused(
    p: dict, side: str, x, residual, post, comb, dt, first: bool, streams=None
) -> tuple:
    """The steps SGLang's draft stage runs where the launch has a boundary, in torch: the post
    of the sublayer before (``first``: none, the streams as they are); then, on ``streams``
    (None: on that post's own), the pre with its collapsed row rounded to bf16 and the RMS
    norm of that row. The dry run's stand-in for SGLang's own steps."""
    r = residual if first else rule_post(x, residual, post, comb, dt)
    of = r if streams is None else streams
    pre, post2, comb2 = mixed(p, side, of, dt)
    y = ref.to_bf16((pre[:, :, None] * of.to(dt)).sum(1))
    return r, normed(y, p[BOUNDARY_NAMES[side][3]], dt), post2, comb2


def rule_post(x, residual, post, comb, dt) -> torch.Tensor:
    """SGLang's ``post_torch_impl``: R'[i] = post[i] x + sum_j comb[j][i] R[j]."""
    r = post.to(dt)[:, :, None] * x.to(dt)[:, None, :] + torch.einsum(
        "sji,sjh->sih", comb.to(dt), residual.to(dt)
    )
    return ref.to_bf16(r)


def made_experts(router: dict, x, ids, weights, dt) -> torch.Tensor:
    """No experts without a GPU: a made-up function of the rows and their route with the
    experts' shapes (the dry run's stand-in for ``aiter.fused_moe``)."""
    e = router["gate.weight"].to(dt)[ids[:, : cf.PICKS].long()]
    act = torch.tanh((e * x.to(dt)[:, None, :]).sum(-1))
    y = ((weights[:, : cf.PICKS].to(dt) * act)[:, :, None] * e).sum(1)
    return ref.to_bf16(6.6 * y)  # rms 0.16, as the made experts'


# ---------------------------------------------------------------- SGLang's ops, or their stand-ins
class Node:
    """SGLang's ops at TP8, and the ranks' collectives (every rank calls each at the same
    point)."""

    def __init__(self, model: dict, group, world: int, dev):
        self.model, self.group, self.world, self.dev = model, group, world, dev
        self.experts = [cf.Experts.served(st["moe"][0]) for st in model["stages"]]

    def boundary(self, i, side, x, residual, post, comb, dt=None) -> tuple:
        p = self.model["stages"][i]["mhc"]
        if side == "A":
            got = cs.sglang_boundary(
                p,
                {
                    "in.hidden_states": x,
                    "in.prev_residual": residual,
                    "in.prev_post": post,
                    "in.prev_comb": comb,
                },
            )
        else:
            got = csp.sglang_boundary_b(
                p, x, {"A.residual": residual, "A.post": post, "A.comb": comb}
            )
        return tuple(got[f"{side}.{k}"] for k in ("residual", "x", "post", "comb"))

    def unfused(self, i, side, x, residual, post, comb, streams, dt=None) -> tuple:
        """The steps SGLang's draft stage runs where the launch has a boundary
        (``NonCudaDSparkMixin.forward``): ``hc_post`` of the sublayer before (none before
        the first stage's attention); then, on ``streams`` -- the launch's own streams, so
        that each step is held on the launch's output of the step before -- ``hc_pre``,
        SGLang's method itself on a stand-in that holds the layer's four constants, and the
        layer's RMS norm."""
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayerBase

        p = self.model["stages"][i]["mhc"]
        fn, scale, base, nw = (p[n] for n in BOUNDARY_NAMES[side])
        first = (i, side) == (0, "A")
        r = residual if first else self.post(x, residual, post, comb)
        layer = SimpleNamespace(
            rms_norm_eps=ref.EPS,
            hc_eps=ref.EPS,
            hc_mult=HC,
            hc_sinkhorn_iters=cs.SINKHORN,
        )
        y, post2, comb2, _ = DeepseekV4DecoderLayerBase.hc_pre(
            layer, streams, fn, scale, base
        )
        norm = RMSNorm(ref.HIDDEN, eps=ref.EPS).to(self.dev)
        norm.weight.data = nw.to(norm.weight.dtype)
        return (
            r,
            norm(y),
            post2.reshape(-1, HC).float(),
            comb2.reshape(-1, HC, HC).float(),
        )

    def unfused_aiter(self, i, side, streams) -> tuple:
        """aiter's unfused pre on ``streams`` (as SGLang's ``hc_pre`` calls it on HIP when its
        TileLang switch is off) and the layer's RMS norm: (x, post, comb)."""
        from aiter.ops import mhc as aiter_mhc
        from sglang.srt.layers.layernorm import RMSNorm

        # the function itself: this call is the check's, not one of SGLang's (count_mhc_calls)
        mhc_pre = getattr(aiter_mhc.mhc_pre, "real", aiter_mhc.mhc_pre)
        p = self.model["stages"][i]["mhc"]
        fn, scale, base, nw = (p[n] for n in BOUNDARY_NAMES[side])
        post, comb, y = mhc_pre(
            residual=streams,
            fn=fn,
            hc_scale=scale,
            hc_base=base,
            rms_eps=ref.EPS,
            hc_pre_eps=ref.EPS,
            hc_sinkhorn_eps=ref.EPS,
            hc_post_mult_value=cs.POST_MULT,
            sinkhorn_repeat=cs.SINKHORN,
        )
        norm = RMSNorm(ref.HIDDEN, eps=ref.EPS).to(self.dev)
        norm.weight.data = nw.to(norm.weight.dtype)
        return (
            norm(y),
            post.reshape(-1, HC).float(),
            comb.reshape(-1, HC, HC).float(),
        )

    def summed(self, partial: torch.Tensor) -> torch.Tensor:
        return cdf.summed(partial, self.group).to(self.dev).to(BF16)

    def moe(self, i, x, ids, weights, dt=None) -> torch.Tensor:
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        top = StandardTopKOutput(weights.float(), ids.to(torch.int32), None)
        return self.summed(self.experts[i](x, top))

    def post(self, x, residual, post, comb, dt=None) -> torch.Tensor:
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cfg = mhc.HcConfig(
            mult=HC,
            sinkhorn_iters=cs.SINKHORN,
            eps=ref.EPS,
            rms_eps=ref.EPS,
            hidden=ref.HIDDEN,
            pre_from_prev=False,
            cp_prefill=False,
        )
        return mhc.post(cfg, x, residual, post, comb)

    def differ(self, tensors: dict) -> list:
        return cdf.differ_between_ranks(tensors, self.group, self.world)


class Dry:
    """The stand-ins of a run without a GPU: one rank (a sum over the ranks is that rank's
    partial), the boundary's torch rule, made-up experts."""

    def __init__(self, model: dict):
        self.model = model

    def boundary(self, i, side, x, residual, post, comb, dt=F64) -> tuple:
        p = self.model["stages"][i]["mhc"]
        return rule_boundary(p, side, x, residual, post, comb, dt)

    def unfused(self, i, side, x, residual, post, comb, streams, dt=F64) -> tuple:
        p = self.model["stages"][i]["mhc"]
        first = (i, side) == (0, "A")
        return rule_unfused(p, side, x, residual, post, comb, dt, first, streams)

    def summed(self, partial: torch.Tensor) -> torch.Tensor:
        return ref.to_bf16(partial)

    def moe(self, i, x, ids, weights, dt=F64) -> torch.Tensor:
        return made_experts(self.model["stages"][i]["router"], x, ids, weights, dt)

    def post(self, x, residual, post, comb, dt=F64) -> torch.Tensor:
        return rule_post(x, residual, post, comb, dt)

    def differ(self, tensors: dict) -> list:
        return []


# ---------------------------------------------------------------- a chain of the rules
A_KEYS = ("A.residual", "A.x", "A.post", "A.comb")
B_KEYS = ("B.residual", "B.x", "B.post", "B.comb")
# what a dry run changes, a stage: the tensor (of the chain's record) and the comparison that
# must then fail
SPOILS = {
    "boundary A": ("A.x", "boundary A: A.x"),
    "attention core": ("o", "attention core: the attention's output"),
    "tail": ("attn_out", "tail: the summed attention output"),
    "FFN": ("ffn", "FFN: the output"),
}


SINK = (
    "the sink left out"  # another change: the stage's attention as a kernel without it
)
# ... and what it changes in the record alone, the chain as it is: a comparison wired to
# another tensor would not see it. (the tensor of a stage's record, how it is changed, the
# comparisons of that stage that must fail, those that may: they take it as an input.)
# "steps": the largest value of its second row two bf16 steps up; "row": that row a quarter
# larger. A boundary's residual streams, post and comb go on into the next boundary.
A_LINES = tuple(f"boundary A: {k}" for k in A_KEYS) + tuple(
    f"boundary A: {k} against SGLang's unfused steps" for k in A_KEYS
)
B_LINES = tuple(f"tail: boundary B: {k}" for k in B_KEYS) + tuple(
    f"tail: boundary B: {k} against SGLang's unfused steps" for k in B_KEYS
)
WIRING = (
    (
        "qlora",
        "steps",
        ("attention core: wq_a",),
        ("attention core: q_norm + wq_b",),
        (),
    ),
    (
        "kvlat",
        "steps",
        ("attention core: wkv",),
        ("attention core: the ring rows it wrote",),
        (),
    ),
    (
        "q",
        "row",
        ("attention core: q_norm + wq_b",),
        ("attention core: the attention's output",),
        (),
    ),
    (
        "rows",
        "steps",
        ("attention core: the ring rows it wrote",),
        ("attention core: the ring rows from the stage's input",),
        (),
    ),
    (
        "woa",
        "steps",
        ("attention core: wo_a",),
        (
            "attention core: wo_a's output from the stage's input",
            "tail: the summed attention output",
        ),
        (),
    ),
    # a boundary's streams are also what its own pre and norm are held on
    *(
        (
            k,
            "row",
            (A_LINES[n], A_LINES[n + 4]),
            B_LINES + (A_LINES[4:] if k == "A.residual" else ()),
            (),
        )
        for n, k in enumerate(A_KEYS)
        if k != "A.x"  # the chain's own change
    ),
    (
        "B.x",
        "row",
        (B_LINES[1], B_LINES[5]),
        ("FFN: the route", "FFN: the output"),
        (),
    ),
    *(
        (
            k,
            "row",
            (B_LINES[n], B_LINES[n + 4]),
            B_LINES[4:] if k == "B.residual" else (),
            A_LINES,
        )
        for n, k in enumerate(B_KEYS)
        if k != "B.x"
    ),
)


def two_steps(t: torch.Tensor) -> torch.Tensor:
    """``t`` (bf16) with the largest value of its second row two bf16 steps larger."""
    out = t.clone()
    flat = out.reshape(out.shape[0], -1)
    bits = flat.view(torch.int16)  # the clone's own bytes
    bits[1, int(flat[1].float().abs().argmax())] += 2
    return out


def wired(rec: dict, want: dict, model: dict, step: dict, ops, before, i: int) -> list:
    """``judge`` on the record ``rec`` with one tensor of stage ``i`` changed, each of
    ``WIRING`` in turn: -> (the tensor, as it must be, the comparisons that failed)."""
    out = []
    for key, how, must, may, may_next in WIRING:
        changed = dict(rec)
        t = rec[f"s{i}.{key}"]
        changed[f"s{i}.{key}"] = two_steps(t) if how == "steps" else spoiled(t)
        got = [
            f
            for f in judge(changed, want, model, step, ops, before).failed()
            if not f.startswith("chain: ")
        ]
        allowed = {f"stage {i}: {x}" for x in must + may}
        allowed |= {f"stage {i + 1}: {x}" for x in may_next}
        ok = all(f"stage {i}: {x}" in got for x in must) and set(got) <= allowed
        out.append((key, how, ok, got))
    return out


def spoiled(t: torch.Tensor) -> torch.Tensor:
    """``t`` with its second row a quarter larger."""
    out = t.clone()
    out[1] = (out[1].float() * 1.25).to(t.dtype)
    return out


def chain(
    model: dict,
    step: dict,
    ops,
    dt,
    routes=None,
    spoil: tuple = (),
    base=None,
    rings=None,
):
    """The draft's forward on ``step`` out of the rules above and ``ops`` (SGLang's ops at TP8),
    each fed the one before: every tensor a launch of the chain hands on, by the launches'
    names -- the reference chain (``dt`` float64), its experts on ``routes``, the route the
    launches took at each stage (two experts whose scores are closer than a bf16 logit's
    rounding may each be the pick, and another pick is another row; the launches' route is
    held to SGLang's rule by itself). In a dry run also what stands in the launches' place
    (``dt`` fp32, the route by SGLang's rule), there with ``spoil`` = (where, stage): one tensor
    changed where it is made, the rest of the chain computed from it; ``base``: that chain
    unchanged, whose stages before the changed one are taken as they are. ``rings``: the
    stages' rings before the step (the step's own; the chain's last ones where the step
    continues the one before)."""
    where, at = spoil or ("", -1)
    rings = step["rings"] if rings is None else rings
    cos, sin = rope_of(model, step["positions"])
    loc = step["loc"]
    rec = {"embed.x4": lookup(model, step["ids"])}
    if where == "embedding":  # another token's row
        rec["embed.x4"][1] = model["table"][(step["ids"][1] + 1) % VOCAB]
    z = dict(dtype=F32, device=loc.device)
    pend = (
        torch.zeros(ROWS, ref.HIDDEN, dtype=BF16, device=loc.device),
        rec["embed.x4"],
        torch.zeros(ROWS, HC, **z),
        torch.eye(HC, **z).expand(ROWS, HC, HC).contiguous(),
    )
    for i, st in enumerate(model["stages"]):
        a, pre = st["attn"], f"s{i}."
        if base is not None and i < at:  # as the unchanged chain left it
            rec.update({k: v for k, v in base.items() if k.startswith(pre)})
            pend = (rec[pre + "ffn"], *(rec[pre + k] for k in B_KEYS[:1] + B_KEYS[2:]))
            continue

        def put(name, value, segment):
            if (where, at) == (segment, i) and SPOILS[segment][0] == name:
                value = spoiled(value)
            rec[pre + name] = value
            return value

        got = ops.boundary(i, "A", *pend, dt=dt)
        ra, xa, pa, ca = (put(k, v, "boundary A") for k, v in zip(A_KEYS, got))
        q_lora, kv = rule_qkv(a, xa, dt)
        rec[pre + "qlora"], rec[pre + "kvlat"] = q_lora, kv
        q = rec[pre + "q"] = rule_q(a, q_lora, dt)
        rows = rec[pre + "rows"] = rule_rows(a, kv, cos, sin, dt)
        ring = rec[pre + "ring"] = with_rows(rings[i], loc, rows)
        no_sink = (where, at) == (SINK, i)
        o = rule_o(a, q, ring, step, cos, sin, dt, sink=not no_sink)
        o = put("o", o, "attention core")
        woa = rec[pre + "woa"] = rule_woa(a, o, dt)
        attn = put("attn_out", ops.summed(linear(a, "wo_b", woa, dt)), "tail")
        got = ops.boundary(i, "B", attn, ra, pa, ca, dt=dt)
        rb, xb, pb, cb = (put(k, v, "tail") for k, v in zip(B_KEYS, got))
        ids, weights = routes[i] if routes else cdf.route_by_rule(st["router"], xb)
        rec[pre + "route.ids"], rec[pre + "route.weights"] = ids, weights
        f = put("ffn", ops.moe(i, xb, ids, weights, dt=dt), "FFN")
        pend = (f, rb, pb, cb)
    rec["x4"] = ops.post(*pend)  # SGLang's op as it is, in the launches' chain too
    if where == "final":
        rec["x4"] = spoiled(rec["x4"])
    return rec


def rings_of(rec: dict) -> list:
    """The stages' rings a chain left."""
    return [rec[f"s{i}.ring"] for i in range(STAGES)]


def routes_of(rec: dict) -> list:
    """The route a chain took at each stage."""
    return [(rec[f"s{i}.route.ids"], rec[f"s{i}.route.weights"]) for i in range(STAGES)]


# ---------------------------------------------------------------- the comparisons
class Report:
    """A step's comparisons: (where, what, passed, the measured value next to its bound)."""

    def __init__(self):
        self.rows = []
        self.worst = {}  # by bound: the worst numbers of the comparisons held to it
        self.notes = []  # what a comparison says beside its verdict, for every rank's log

    def add(self, where: str, what: str, ok: bool, text: str) -> None:
        self.rows.append((where, what, bool(ok), text))

    def failed(self) -> list:
        return [f"{w}: {x}" for w, x, ok, _ in self.rows if not ok]

    def lines(self, head: str) -> list:
        return [
            f"{head} | {w} | {x}: {'ok' if ok else 'FAIL'} | {text}"
            for w, x, ok, text in self.rows
        ]


def same(mine: torch.Tensor, want: torch.Tensor) -> tuple:
    """Bit for bit: (equal, the values that differ and the largest difference)."""
    if mine.shape != want.shape or mine.dtype != want.dtype:
        return (
            False,
            f"{tuple(mine.shape)} {mine.dtype}, want {tuple(want.shape)} {want.dtype}",
        )
    if ref.same_bytes(mine, want):
        return True, "the same bytes (bound: max_abs 0)"
    d = (mine.double() - want.double()).abs()
    return False, (
        f"{int((d > 0).sum())} of {d.numel()} values differ, max_abs "
        f"{float(d.max()):.3g} (bound: max_abs 0)"
    )


SEEN = []  # (bound, numbers) of the comparisons a ``judge`` held to a bound


KEPT = (
    "cos",
    "rel",
    "row_cos",
    "row_rel",
    "width",
    "row_differ",
    "row_fill",
    "steps2",
    "far",
)


def worst_of(seen, into: dict | None = None) -> dict:
    """Each bound's worst numbers over ``seen``: the lowest cosines, the largest errors and
    counts."""
    out = {} if into is None else into
    for name, m in seen:
        w = out.setdefault(name, {})
        for k in KEPT:
            if k in m:
                w[k] = m[k] if k not in w else (min if "cos" in k else max)(w[k], m[k])
    return out


def worst_lines(head: str, worst: dict) -> list:
    """Each bound's worst measured numbers next to it."""
    lines = []
    for name in sorted(worst):
        w = worst[name]
        if "row_differ" in w:  # a line judged by count
            cls = name.rsplit(".", 1)[0]
            lines.append(
                f"{head} | {name}: at most {w['row_differ']} of a row's {w['width']} "
                f"values differing, the fullest row at {w['row_fill']:.0%} of what it may "
                f"hold (bound: 100%), in a tensor at most {w['steps2']} by more than a step, "
                f"{w['far']} further than COUNT allows (bound: 0); rel {w['rel']:.2e} (bound "
                f"{cls}: rel <= {bound(cls + '.rel'):.3g})"
            )
            continue
        rmax, cmin = bound(name + ".rel"), bound(name + ".cosine")
        said = f"rel <= {rmax:.3g}" + (f", cos >= {cmin}" if cmin is not None else "")
        lines.append(
            f"{head} | {name}: cos {w['cos']:.6f} rel {w['rel']:.2e}, worst row cos "
            f"{w['row_cos']:.6f} rel {w['row_rel']:.2e} (bound: {said})"
        )
    return lines


def held(mine, want, name: str) -> tuple:
    """A floating tensor against its reference, the whole tensor and each row: (within the
    bound, the cosine and the relative error of the whole tensor and of its worst row next to
    the bound). The bound: ``name``'s relative error, and its cosine where it has one."""
    rmax, cmin = bound(name + ".rel"), bound(name + ".cosine")
    said = f"(bound {name}: rel <= {rmax:.3g}" + (
        f", cos >= {cmin})" if cmin is not None else ")"
    )
    if mine.shape != want.shape:
        return False, f"{tuple(mine.shape)}, want {tuple(want.shape)} {said}"
    m = ref.within(
        mine.float().reshape(mine.shape[0], -1), want.float().reshape(want.shape[0], -1)
    )
    if "cos" not in m:
        return False, f"{m} {said}"
    SEEN.append((name, m))

    def inside(c, r):
        return r <= rmax and (cmin is None or c >= cmin)

    ok = m["equal"] or (
        inside(m["cos"], m["rel"]) and inside(m["row_cos"], m["row_rel"])
    )
    text = (
        "equal"
        if m["equal"]
        else f"cos {m['cos']:.6f} rel {m['rel']:.2e}, worst row cos {m['row_cos']:.6f} "
        f"rel {m['row_rel']:.2e}"
    )
    return ok, f"{text} {said}"


def order16(t: torch.Tensor) -> torch.Tensor:
    """A bf16 tensor's values as their places on the bf16 grid: neighbouring values are one
    apart, the two zeros are one place."""
    i = t.contiguous().view(torch.int16).to(torch.int32)
    mag = i & 0x7FFF
    return torch.where(i < 0, -mag, mag)


def step16(t: torch.Tensor) -> torch.Tensor:
    """The step at each value of a bf16 tensor (float64; 0 at a zero), read off the value's
    exponent bits: 2^(exponent - 7), a subnormal's as the smallest normal's."""
    i = t.contiguous().view(torch.int16).to(torch.int32)
    e = ((i >> 7) & 0xFF).clamp_min(1) - 134  # the biased exponent, less 127 and 7
    step = torch.pow(torch.full_like(e, 2, dtype=F64), e.to(F64))
    return torch.where((i & 0x7FFF) != 0, step, torch.zeros_like(step))


def pair_steps(rows: torch.Tensor) -> torch.Tensor:
    """Ring rows: what a value of the rotated tail may be off beside its own step -- two steps
    of its pair's length (an input of the rotation a step off, one or the other); 0 before
    the tail."""
    out = torch.zeros(rows.shape, dtype=F64, device=rows.device)
    tail = rows[..., ref.NOPE :].double()
    length = (tail[..., 0::2] ** 2 + tail[..., 1::2] ** 2).sqrt()
    out[..., ref.NOPE :] = 2.0 * step16(ref.to_bf16(length)).repeat_interleave(2, -1)
    return out


def row_limits(name: str, b: torch.Tensor) -> torch.Tensor:
    """The values of each row of the reference ``b`` [rows, W] that may differ (``BOUNDS``:
    COUNT): from the row's own steps, m = the sum of min(1, 0.8 kappa rms / step) over its
    values (a zero counts 1), then m + 6 sqrt(m) + 2 rounded up; float64 [rows]."""
    if name in ROW_LIMIT:
        return torch.full((b.shape[0],), ROW_LIMIT[name], dtype=F64, device=b.device)
    rms = b.double().square().mean(1, keepdim=True).sqrt()
    share = (0.8 * KAPPA[name] * rms / step16(b)).nan_to_num(nan=1.0).clamp(max=1.0)
    mean = share.sum(1)
    return torch.ceil(mean + 6.0 * mean.sqrt() + 2.0)


def row_counts(a: torch.Tensor, b: torch.Tensor, name: str, extra=None) -> tuple:
    """The rows of ``a`` against the reference's ``b`` (bf16 [rows, W]) by count (``BOUNDS``:
    COUNT): -> (the values of each row that differ, the row's limit, its values further off
    than a step and 6 kappa of the row's rms -- and ``extra``, by the value --, its values
    more than a step off), [rows] each."""
    differ = a != b
    more = differ & ((order16(a) - order16(b)).abs() > 1)
    allow = (
        step16(b) + 6.0 * KAPPA[name] * b.double().square().mean(1, keepdim=True).sqrt()
    )
    if extra is not None:
        allow = allow + extra.reshape(allow.shape)
    far = more & ((a.double() - b.double()).abs() > allow)
    return differ.sum(1), row_limits(name, b), far.sum(1), more.sum(1)


def counted(mine, want, name: str, extra=None) -> tuple:
    """A bf16 tensor that is rounded once after its sum, against its reference, judged by
    count (``BOUNDS``: COUNT; ``name``: class.line): no value further from the reference's
    than a step and 6 kappa of the row's rms (``extra``: and that much more, by the value),
    no row with more values that differ than ``row_limits``, and the tensor's relative error
    within the class's bound. -> (within, the counts next to their bounds)."""
    cls = name.rsplit(".", 1)[0]
    rmax = bound(cls + ".rel")
    if mine.shape != want.shape or mine.dtype != BF16 or want.dtype != BF16:
        return (
            False,
            f"{tuple(mine.shape)} {mine.dtype}, want {tuple(want.shape)} {want.dtype} "
            f"(bound {name})",
        )
    a, b = mine.reshape(mine.shape[0], -1), want.reshape(want.shape[0], -1)
    m = ref.within(a.float(), b.float())
    if "cos" not in m:
        return False, f"{m} (bound {name})"
    per_row, limits, far, more = row_counts(a, b, name, extra)
    fullest = int((per_row.double() / limits).argmax())
    m.update(
        width=a.shape[1],
        row_differ=int(per_row.max()),
        row_fill=float(per_row[fullest] / limits[fullest]),
        steps2=int(more.sum()),
        far=int(far.sum()),
    )
    SEEN.append((name, m))
    ok = m["equal"] or (
        m["far"] == 0 and bool((per_row <= limits).all()) and m["rel"] <= rmax
    )
    text = (
        "equal"
        if m["equal"]
        else f"{int(per_row.sum())} of {a.numel()} values differ, {m['steps2']} of "
        f"them by more than a step, {m['far']} further than COUNT allows; the fullest row "
        f"{int(per_row[fullest])} of the {int(limits[fullest])} it may hold; rel "
        f"{m['rel']:.2e}"
    )
    return ok, (
        f"{text} (bound {name}: none further, a row's own count of its {a.shape[1]}; "
        f"{cls}: rel <= {rmax:.3g})"
    )


def count_edges(want: torch.Tensor, name: str, extra=None) -> tuple:
    """``counted`` at its edges, on a reference tensor with values of its second row moved by
    whole bf16 steps: as many of the row's smallest values a step off as a row may hold must
    pass, one more must fail, and its largest value two steps off must fail. Before the
    rotated tail only (a ring row's tail has an allowance of its own). -> (as it must, what
    happened)."""
    flat = want.reshape(want.shape[0], -1)
    n = int(row_limits(name, flat)[1])
    by_size = flat[1, : flat.shape[1] - ref.ROPE].float().abs().argsort()

    def moved(index, steps):
        bits = flat.clone().view(torch.int16)
        bits[1, index] += steps  # a value's magnitude that many steps up
        return bits.view(BF16).reshape(want.shape)

    seen = len(SEEN)
    got = (
        counted(moved(by_size[:n], 1), want, name, extra)[0],
        counted(moved(by_size[: n + 1], 1), want, name, extra)[0],
        counted(moved(by_size[-1:], 2), want, name, extra)[0],
    )
    del SEEN[seen:]  # not a launch's readings
    return got == (True, False, False), (
        f"{n} of a row's {flat.shape[1]} values a step off: "
        f"{'passes' if got[0] else 'FAILS'}; {n + 1}: {'fails' if not got[1] else 'PASSES'}; "
        f"its largest value two steps off: {'fails' if not got[2] else 'PASSES'}"
    )


def noted(reading, *args):
    """A printed reading, or that it could not be computed: it is not judged, so it must not
    end a step either."""
    try:
        return reading(*args)
    except Exception as e:  # noqa: BLE001 (said in the reading's place)
        return f"reading not computed ({type(e).__name__}: {e})"


def digest(t: torch.Tensor) -> str:
    """A tensor's bytes as the first 12 hex digits of their sha256."""
    data = ref.as_bytes(t.contiguous()).cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:12]


def ffn_bytes(mine, want, again, x) -> str:
    """Printed, not judged: the bytes of the FFN launch's output, of the reference's and of
    the input both took, and whether the reference gives the same bytes when it is computed a
    second time. Two runs of one tree show in them which side is not the same from run to run
    (the launch's output is held to its own replays bit for bit; the reference is SGLang's
    experts, whose sums are in another order by declaration)."""
    if ref.same_bytes(want, again):
        twice = "the same bytes"
    else:
        apart = ref.within(again.float().flatten(1), want.float().flatten(1))["rel"]
        twice = f"other bytes, {apart:.2e} from the first"
    return (
        f"bytes (sha256, 12 digits): the launch's {digest(mine)}, the reference's "
        f"{digest(want)}, their input's {digest(x)}; the reference computed a second time: "
        f"{twice}"
    )


# The entry points SGLang's mHC steps can take on HIP. Which one a step takes is SGLang's
# choice by its switches (in ``hc_pre`` the TileLang kernel is asked before aiter's, and its
# switch is on by default; SGLANG_USE_AITER does not choose there), so the check counts the
# calls instead of reading a switch.
MHC_ENTRIES = (
    ("TileLang mhc_pre", "sglang.kernels.ops.layernorm.mhc", "mhc_pre"),
    ("TileLang mhc_post", "sglang.kernels.ops.layernorm.mhc", "mhc_post"),
    ("aiter mhc_pre", "aiter.ops.mhc", "mhc_pre"),
    ("aiter mhc_post", "aiter.ops.mhc", "mhc_post"),
    ("aiter mhc_fused_post_pre", "aiter.ops.mhc", "mhc_fused_post_pre"),
)
MHC_SWITCHES = (  # hc_pre and hc_post ask the first three, in this order; the last is the recipe's
    "SGLANG_OPT_USE_FLASHINFER_MHC",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE",
    "SGLANG_OPT_USE_TILELANG_MHC_POST",
    "SGLANG_USE_AITER",
)


def count_mhc_calls() -> dict:
    """Counts, from now on, the calls into each of ``MHC_ENTRIES`` made through its module (a
    caller that bound the function when it was imported is not seen): -> the counts, filled
    as the calls happen; an entry that is not there says so. The function itself stays
    reachable as the counter's ``real``: this check's own reference calls take that, so that
    the counts are SGLang's calls only."""
    counts = {}
    for label, module, name in MHC_ENTRIES:
        try:
            mod = importlib.import_module(module)
            real = getattr(mod, name)
        except Exception as e:  # noqa: BLE001 (another SGLang or aiter: said)
            counts[label] = f"not there ({type(e).__name__})"
            continue
        counts[label] = 0

        def counted_call(*args, _real=real, _label=label, **kwargs):
            counts[_label] += 1
            return _real(*args, **kwargs)

        counted_call.real = real
        setattr(mod, name, counted_call)
    return counts


def switch_values() -> str:
    """The switches as SGLang reads them in this process (its own default where the environment
    sets none), and whether the environment set them."""
    try:
        from sglang.srt.environ import envs
    except Exception as e:  # noqa: BLE001 (said in the values' place)
        return f"not read ({type(e).__name__}: {e})"
    out = []
    for k in MHC_SWITCHES:
        var = getattr(envs, k, None)
        try:
            value = "not in this SGLang" if var is None else var.get()
        except Exception as e:  # noqa: BLE001
            value = f"not read ({type(e).__name__})"
        where = (
            f"set to {os.environ[k]!r}"
            if k in os.environ
            else "not set: SGLang's default"
        )
        out.append(f"{k}={value} ({where})")
    return ", ".join(out)


def calls_a_step() -> dict:
    """The calls one step of this check makes into the entry points when SGLang takes what a
    recipe server takes, from the check's own structure: the fused boundary twice a boundary
    (the reference chain's, and the judge's on the launches' own inputs); the unfused pre
    once a boundary; the post once for every boundary but the first and once for the chain's
    end (the unfused comparison), once in the reference chain and once in the launch chain
    (``DraftStages.forward`` ends in SGLang's post)."""
    return {
        "aiter mhc_fused_post_pre": 4 * STAGES,
        "TileLang mhc_pre": 2 * STAGES,
        "TileLang mhc_post": 2 * STAGES + 2,
    }


def unfused_ran(counts, steps=None) -> str:
    """Which implementations SGLang's mHC steps took in this process: the calls counted
    (next to what ``steps`` steps of this check make), and the switches that choose among
    them as SGLang reads them. A recipe server sets none of the first three, so a process
    that shows them at their defaults chooses as it does."""
    switches = noted(switch_values)
    if not isinstance(counts, dict):
        return f"calls not counted ({counts}); switches: {switches}"
    calls = ", ".join(f"{label} {n}" for label, n in counts.items())
    if steps:
        want = {label: n * steps for label, n in calls_a_step().items()}
        made = ", ".join(f"{label} {n}" for label, n in want.items())
        as_made = all(counts.get(label) == n for label, n in want.items())
        calls += f" ({steps} steps of this check make: {made}; the counts are those: {as_made})"
    return f"calls: {calls}; switches: {switches}"


def aiter_pre_note(ops, i: int, side: str, keys: tuple, m: dict) -> str:
    """Printed, not judged: the boundary's x, post and comb against aiter's own unfused pre
    (``aiter.ops.mhc.mhc_pre``, what SGLang's ``hc_pre`` takes on HIP with the TileLang
    switch off) and the layer's norm, on the launch's own streams -- the same comparison as
    against SGLang's unfused steps, with the other implementation."""
    x, post, comb = ops.unfused_aiter(i, side, m[keys[0]])
    out = []
    for k, w in zip(keys[1:], (x, post, comb)):
        r = ref.within(m[k].float().flatten(1), w.float().flatten(1))
        out.append(f"{k} rel {r['rel']:.2e} (worst row {r['row_rel']:.2e})")
    return "; ".join(out)


def heads_note(mine: torch.Tensor, want: torch.Tensor) -> str:
    """Printed, not judged: how the values of an attention output that differ from the rule's
    sit in its (row, head). A probability that rounded to the adjacent bf16 value moves the
    whole output of its (row, head), tens of its 512 values; a sum in another order moves
    single values (``BOUNDS``: ATTEND)."""
    d = (mine != want).reshape(mine.shape[0], ref.HEADS, -1).sum(-1)
    many = d > MANY
    return (
        f"{int((d > 0).sum())} of {d.numel()} (row, head) differ at all, {int(many.sum())} "
        f"in more than {MANY} of their {ref.HEAD_DIM} values: {int(d[many].sum())} of the "
        f"{int(d.sum())} values that differ"
    )


def quant_parts(a: dict, q_lora: torch.Tensor) -> dict:
    """q_norm + wq_b's rule in its parts (``rule_q`` is their product rounded to bf16): the
    normed rows, their E4M3 codes as places on the signed value grid, each value's group
    scale, wq_b dense, and the exact output."""
    n = normed(q_lora, a["q_norm.weight"], F64)
    codes, scale = ref.per1x128_quant(n)
    place = codes.to(torch.int64)
    place = torch.where(place >= 128, -(place - 128), place)
    table = ref.fp8_values(n.device)[:127].to(F64)  # the codes 0..126, ascending
    s = scale.to(F64).repeat_interleave(128, 1)
    w = ref.dense_weight(a, "wq_b").to(F64)
    x = torch.sign(place).to(F64) * table[place.abs()] * s
    return {"n": n, "place": place, "s": s, "w": w, "table": table, "y": x @ w.t()}


def quant_candidates(p: dict, t: int, row: torch.Tensor) -> list:
    """What a right launch's row ``t`` of q_norm + wq_b may be beside the rule's (``BOUNDS``:
    QUANT), as (what it is, the exact output): the rule with one input's code a step off --
    the four inputs and directions that take the most off the launch's distance from the
    rule --, with a second input's on top of the best two of those; then with one group's
    scale moved by its largest value's bf16 step, either way, the group's codes taken
    anew."""
    place, s, n, y = p["place"][t], p["s"][t], p["n"][t], p["y"][t]
    w, table = p["w"], p["table"]
    ww = (w * w).sum(0)

    def value(q):
        return torch.sign(q).to(F64) * table[q.abs()]

    def code_steps(base):  # the four code steps that take the most off |row - base|
        rw = w.t() @ (row.double() - base)
        found = []
        for d in (1, -1):
            dx = (value((place + d).clamp(-126, 126)) - value(place)) * s
            gain = 2.0 * dx * rw - dx * dx * ww
            for j in gain.topk(4).indices.tolist():
                if float(gain[j]) > 0:
                    found.append((float(gain[j]), j, d, base + dx[j] * w[:, j]))
        return sorted(found, key=lambda f: -f[0])[:4]

    def said(j, d):
        return f"input {j}'s code a step {'up' if d > 0 else 'down'}"

    first = code_steps(y)
    out = [(said(j, d), cand) for _, j, d, cand in first]
    for _, j, d, cand in first[:2]:
        out += [
            (f"{said(j, d)} and {said(j2, d2)}", cand2)
            for _, j2, d2, cand2 in code_steps(cand)
            if j2 != j
        ]
    for g in range(n.shape[0] // 128):
        cols = slice(g * 128, (g + 1) * 128)
        largest = int(n[cols].float().abs().argmax())
        was = value(place[cols]) * s[cols]
        for d in (1, -1):
            moved = n[cols].clone()
            moved.view(torch.int16)[largest] += (
                d  # its magnitude a bf16 step up or down
            )
            codes, scale = ref.per1x128_quant(moved[None])
            now = ref.fp8_decode(codes[0]).to(F64) * scale[0].to(F64)
            out.append(
                (
                    f"group {g}'s scale, its largest value a bf16 step "
                    f"{'up' if d > 0 else 'down'}",
                    y + (now - was) @ w[:, cols].t(),
                )
            )
    return out


def quant_judged(a: dict, q_lora: torch.Tensor, q: torch.Tensor) -> tuple:
    """q_norm + wq_b's output against its rule on the launch's own q_lora, by count
    (``BOUNDS``: QUANT): a row that is not within the count against the rule must be within
    it against one of ``quant_candidates``, at most ``QUANT_ROWS`` rows are such, and the
    tensor is held, as ``counted`` holds one, against the rule with those rows as their
    candidates. -> (within, the counts next to their bounds, what explains which row).
    Why a candidate may have two inputs' codes a step off, and not one: the norm's factor
    is one number a row, so when it is off, the values it rounds the other way are in one
    row -- of ten such rows made with the factor 1 to 3 fp32 values off, one had two codes
    turned. Three codes, or a head that is off as a whole, is not that and fails."""
    name = "attn.fp8.wq_b"
    p = quant_parts(a, q_lora)
    want = ref.to_bf16(p["y"])
    if q.shape != want.shape or q.dtype != BF16:
        return (
            False,
            f"{tuple(q.shape)} {q.dtype}, want {tuple(want.shape)} bf16 (bound {name})",
            [],
        )
    count, limit, far, _ = row_counts(q, want, name)
    out = ((count > limit) | (far > 0)).nonzero().flatten().tolist()
    told = []
    for t in out:
        for what, y in quant_candidates(p, t, q[t]):
            cand = ref.to_bf16(y)[None]
            c, lim, f, _ = row_counts(q[t : t + 1], cand, name)
            if int(c[0]) <= float(lim[0]) and int(f[0]) == 0:
                want[t] = cand[0]
                told.append(f"row {t}: {what}")
                break
        else:
            told.append(f"row {t}: neither")
    ok, text = counted(q, want, name)
    ok = ok and len(out) <= QUANT_ROWS and not any(x.endswith("neither") for x in told)
    return (
        ok,
        f"{text}; rows not within the count against the rule itself: {len(out)} (bound: "
        f"{QUANT_ROWS}, each within it with one or two inputs' codes a step off or one "
        f"group's scale moved)" + (f": {'; '.join(told)}" if told else ""),
        told,
    )


def quant_edges(a: dict, q_lora: torch.Tensor) -> list:
    """``quant_judged`` at its edges, on outputs made from the rule's parts: -> (the case,
    whether it must pass, whether it passed, what the judgement said of the rows)."""
    p = quant_parts(a, q_lora)
    place, s, w, y = p["place"], p["s"], p["w"], p["y"]

    def value(q):
        return torch.sign(q).to(F64) * p["table"][q.abs()]

    def big(t, k):  # the k-th largest input of row t that is not its group's top code
        order = torch.where(place[t].abs() < 126, place[t].abs(), 0).argsort()
        return int(order[-k])

    def turned(*at):  # the inputs (row, column) a code step up
        out = y.clone()
        for t, j in at:
            dx = (value(place[t, j] + 1) - value(place[t, j])) * s[t, j]
            out[t] += dx * w[:, j]
        return ref.to_bf16(out)

    def regrouped(t, g):  # group g of row t with its largest value a bf16 step up
        cols = slice(g * 128, (g + 1) * 128)
        moved = p["n"][t, cols].clone()
        moved.view(torch.int16)[int(moved.float().abs().argmax())] += 1
        codes, scale = ref.per1x128_quant(moved[None])
        now = ref.fp8_decode(codes[0]).to(F64) * scale[0].to(F64)
        out = y.clone()
        out[t] += (now - value(place[t, cols]) * s[t, cols]) @ w[:, cols].t()
        return ref.to_bf16(out)

    head = ref.to_bf16(y)
    head[1, 5 * ref.HEAD_DIM : 6 * ref.HEAD_DIM] = ref.to_bf16(
        y[1, 5 * ref.HEAD_DIM : 6 * ref.HEAD_DIM] * 1.04
    )
    cases = (
        ("the rule itself", True, ref.to_bf16(y)),
        ("one input's code a step off, a row", True, turned((1, big(1, 3)))),
        ("a group's largest value a bf16 step off, a row", True, regrouped(1, 5)),
        (
            "one input's code a step off in each of two rows",
            True,
            turned((1, big(1, 3)), (4, big(4, 3))),
        ),
        (
            "... in each of three rows",
            False,
            turned((1, big(1, 3)), (3, big(3, 3)), (4, big(4, 3))),
        ),
        (
            "two inputs' codes a step off in one row",
            True,
            turned((1, big(1, 3)), (1, big(1, 5))),
        ),
        (
            "three inputs' codes a step off in one row",
            False,
            turned((1, big(1, 3)), (1, big(1, 5)), (1, big(1, 7))),
        ),
        ("one head of sixteen of a row 4% larger", False, head),
    )
    seen, out = len(SEEN), []
    for what, must, q in cases:
        ok, _, told = quant_judged(a, q_lora, q)
        out.append((what, must, ok, told))
    del SEEN[seen:]  # not a launch's readings
    return out


def block_probe(run, a: dict, x: torch.Tensor) -> dict:
    """Printed, not judged: wq_a and wkv on rows that are zero outside one group of 128
    values, against the exact sum of that group's 128 products rounded to bf16 (``linear`` in
    float64; an all-zero group's codes are zeros on both sides). Between a launch's value and
    that sum stand one MFMA, one fp32 product of the group's two scales and one fp32
    multiplication by it: were the MFMA's sum the exact one rounded to fp32, the values
    would be 2e-7 apart before the rounding to bf16 and one bf16 value in 3e4 would differ;
    a block sum 1e-5 off, what ``BOUNDS`` (FP8) infers, leaves one in 500 a step off.
    ``run(x)``: the launch's (wq_a's, wkv's) outputs on the rows ``x`` (a dry run: the rules'
    in fp32). -> [the values that differ, those of them by more than a step], by the group
    left in ("all": the rows as they are), and "values": how many were compared in each
    case."""
    out = {}
    for g in ("all", *PROBE_GROUPS):
        xg = x
        if g != "all":
            xg = torch.zeros_like(x)
            xg[:, g * 128 : (g + 1) * 128] = x[:, g * 128 : (g + 1) * 128]
        got, want = run(xg), rule_qkv(a, xg, F64)
        out[g] = [
            sum(int((m != w).sum()) for m, w in zip(got, want)),
            sum(
                int(((order16(m) - order16(w)).abs() > 1).sum())
                for m, w in zip(got, want)
            ),
        ]
        out["values"] = sum(w.numel() for w in want)
    return out


def probe_lines(head: str, probes: list) -> list:
    """The block probe of every rank (a dry run: of its one), said in a line a case."""
    ran = [p for p in probes if isinstance(p, dict)]
    lines = [
        f"{head} block probe (printed, not judged) | did not run on rank {r}: {p}"
        for r, p in enumerate(probes)
        if not isinstance(p, dict)
    ]
    if not ran:
        return lines
    n = ran[0]["values"]
    for g in ("all", *PROBE_GROUPS):
        what = (
            "the rows as they are (56 groups of 128)"
            if g == "all"
            else f"group {g} alone, the other 55 zero"
        )
        counts, more = [p[g][0] for p in ran], [p[g][1] for p in ran]
        lines.append(
            f"{head} block probe (printed, not judged) | wq_a and wkv of stage 0 on the "
            f"first step's rows, {what}: of {n} values a rank, {counts} differ from the "
            f"exact sums rounded to bf16 ({sum(counts) / (n * len(ran)):.2e} of them), "
            f"{more} of them by more than a step"
        )
    lines.append(
        f"{head} block probe (printed, not judged) | a block's sum that is the exact one "
        f"rounded to fp32 leaves about {n / 3e4:.1f} of {n} differing, each by one step; "
        f"one 1e-5 off leaves about {n / 540:.0f} (1e-5 of the value: each by one step) to "
        f"{n * 8.97e-3:.0f} (1e-5 of the row's rms: one in ten of them by more)"
    )
    return lines


def unfused(rep, where: str, label: str, keys: tuple, ops, i: int, side: str, tup, m):
    """A boundary's outputs against the steps SGLang's draft stage runs in its place: the
    residual streams against its post on the same inputs; x, post and comb against its pre and
    norm on the launch's own streams (x: the arithmetic the launch changes on purpose, it
    rounds once where those steps round twice)."""
    try:
        got = ops.unfused(i, side, *tup, m[keys[0]])
    except Exception as e:  # noqa: BLE001 (a step of SGLang's that does not run here: said)
        rep.add(
            where,
            f"{label}: against SGLang's unfused steps",
            False,
            f"{type(e).__name__}: {e}",
        )
        return
    for k, w in zip(keys, got):
        if k.endswith(".x"):
            verdict = held(m[k], w, "boundary.unfused_x")
        elif not k.endswith(".residual"):  # post, comb: fp32 statistics
            verdict = held(m[k], w, "boundary.unfused_stat")
        elif (i, side) == (0, "A"):  # the embedding itself, exactly
            verdict = same(m[k], w)
        else:
            verdict = counted(m[k], w, "boundary.unfused.residual")
        rep.add(where, f"{label}: {k} against SGLang's unfused steps", *verdict)
    if hasattr(ops, "unfused_aiter"):
        rep.add(
            where,
            f"{label}: against aiter's unfused pre (printed, not judged)",
            True,
            noted(aiter_pre_note, ops, i, side, keys, m),
        )


def judge(
    mine: dict, want: dict, model: dict, step: dict, ops, before: list, first: int = 0
) -> Report:
    """The chain's record ``mine`` (the launches', or their stand-in's), segment by segment
    against the rules and ``ops`` on its own inputs, and its end against the reference chain
    ``want``. ``before``: the stages' rings before the step, as ``mine`` found them.
    ``first``: the first stage to judge (a dry run's changed chain: the stages before are the
    unchanged chain's)."""
    rep = Report()
    SEEN.clear()
    cos, sin = rope_of(model, step["positions"])
    loc = step["loc"].long()
    if first == 0:
        rep.add(
            "embedding",
            "x4",
            *same(mine["embed.x4"], lookup(model, step["ids"])),
        )
    for i, st in enumerate(model["stages"]):
        if i < first:
            continue
        a, pre, where = st["attn"], f"s{i}.", f"stage {i}"
        m = {k[len(pre) :]: v for k, v in mine.items() if k.startswith(pre)}
        if i == 0:
            z = dict(dtype=F32, device=loc.device)
            pend = (
                torch.zeros(ROWS, ref.HIDDEN, dtype=BF16, device=loc.device),
                mine["embed.x4"],
                torch.zeros(ROWS, HC, **z),
                torch.eye(HC, **z).expand(ROWS, HC, HC).contiguous(),
            )
        else:
            p = f"s{i - 1}."
            pend = (
                mine[p + "ffn"],
                *(mine[p + k] for k in B_KEYS[:1] + B_KEYS[2:]),
            )
        # ---- boundary A: SGLang's fused op on what the chain handed this stage, then the
        # steps SGLang's draft stage runs in its place
        for k, w in zip(A_KEYS, ops.boundary(i, "A", *pend)):
            rep.add(where, f"boundary A: {k}", *held(m[k], w, "boundary.out"))
        unfused(rep, where, "boundary A", A_KEYS, ops, i, "A", pend, m)
        # ---- the attention core, each step on the launch's own output of the one before
        q_lora, kv = rule_qkv(a, m["A.x"], F64)
        rep.add(
            where, "attention core: wq_a", *counted(m["qlora"], q_lora, "attn.fp8.wq_a")
        )
        rep.add(where, "attention core: wkv", *counted(m["kvlat"], kv, "attn.fp8.wkv"))
        ok, text, told = quant_judged(a, m["qlora"], m["q"])
        rep.add(where, "attention core: q_norm + wq_b", ok, text)
        if told:
            rep.notes.append(f"{where} | q_norm + wq_b: {'; '.join(told)}")
        wrote = rule_rows(a, m["kvlat"], cos, sin, F64)
        rep.add(
            where,
            "attention core: the ring rows it wrote",
            *counted(m["rows"], wrote, "attn.step.rows", pair_steps(wrote)),
        )
        keep = torch.ones(m["ring"].shape[0], dtype=torch.bool, device=loc.device)
        keep[loc] = False
        rep.add(
            where,
            "attention core: the ring outside the step's rows",
            *same(m["ring"][keep], before[i][keep]),
        )
        o = rule_o(a, m["q"], m["ring"], step, cos, sin, F64)
        ok, text = held(m["o"], o, "attn.attend")
        rep.add(
            where,
            "attention core: the attention's output",
            ok,
            f"{text}; {noted(heads_note, m['o'], o)}",
        )
        rep.add(
            where,
            "attention core: wo_a",
            *counted(m["woa"], rule_woa(a, m["o"], F64), "attn.step.wo_a"),
        )
        # ... and from the stage's input to wo_a's output in one
        rows = rule_rows(a, kv, cos, sin, F64)
        o = rule_o(
            a,
            rule_q(a, q_lora, F64),
            with_rows(before[i], loc, rows),
            step,
            cos,
            sin,
            F64,
        )
        rep.add(
            where,
            "attention core: wo_a's output from the stage's input",
            *held(m["woa"], rule_woa(a, o, F64), "attn.out"),
        )
        rep.add(
            where,
            "attention core: the ring rows from the stage's input",
            *held(m["rows"], rows, "attn.rows"),
        )
        # ---- the tail: wo_b + the sum over the ranks, then boundary B
        rep.add(
            where,
            "tail: the summed attention output",
            *held(
                m["attn_out"],
                ops.summed(linear(a, "wo_b", m["woa"], F64)),
                "tail.attn_out",
            ),
        )
        tup = (m["attn_out"], m["A.residual"], m["A.post"], m["A.comb"])
        for k, w in zip(B_KEYS, ops.boundary(i, "B", *tup)):
            rep.add(where, f"tail: boundary B: {k}", *held(m[k], w, "boundary.out"))
        unfused(rep, where, "tail: boundary B", B_KEYS, ops, i, "B", tup, m)
        rep.add(
            where,
            "sizes (rms)",
            True,
            ", ".join(
                f"{name} {float(m[k].double().square().mean().sqrt()):.3g}"
                for name, k in (
                    ("the residual streams", "A.residual"),
                    ("the attention's summed output", "attn_out"),
                    ("the FFN's output", "ffn"),
                )
            ),
        )
        # ---- the FFN: the route against SGLang's rule, the output against SGLang's experts
        ids, weights = m["route.ids"], m["route.weights"]
        fails, got = cdf.check_route(st["router"], m["B.x"], ids, weights)
        rep.add(
            where,
            "FFN: the route",
            not fails,
            f"picks the exact ones on {got.get('exact', 0)} of {ROWS} rows, the best "
            f"expert left out {got.get('gap', 0):.5f} over the worst pick (bound "
            f"{cdf.BAND}); weights "
            f"{got.get('weights', 0):.2e} off the rule (bound {cdf.WEIGHT_REL})"
            + (f"; {fails}" if fails else ""),
        )
        # the reference twice: whether SGLang's experts give the same bytes again is printed
        # next to the comparison (every rank computes both: they hold a sum over the ranks)
        moe = ops.moe(i, m["B.x"], ids, weights)
        again = ops.moe(i, m["B.x"], ids, weights)
        ok, text = held(m["ffn"], moe, "ffn.moe")
        rep.add(
            where,
            "FFN: the output",
            ok,
            f"{text}; {noted(ffn_bytes, m['ffn'], moe, again, m['B.x'])}",
        )
    # ---- the end. The chain's last launch is SGLang's own post: applying it once more to the
    # chain's last tuple says that forward handed it the right four tensors, nothing of a
    # launch
    p = f"s{STAGES - 1}."
    last = ops.post(mine[p + "ffn"], *(mine[p + k] for k in B_KEYS[:1] + B_KEYS[2:]))
    rep.add(
        "final",
        "wiring: SGLang's post on the chain's last tuple gives its hidden states",
        *same(mine["x4"], last),
    )
    # ---- the chain against the reference chain: a coarse gate (``BOUNDS``: CHAIN), the first
    # stage's ring rows held tightly
    rep.add(
        "chain",
        "the hidden states against the reference chain",
        *held(mine["x4"], want["x4"], "chain.x4"),
    )
    for i in range(STAGES):
        rep.add(
            "chain",
            f"stage {i}'s ring rows against the reference chain",
            *held(
                mine[f"s{i}.rows"],
                want[f"s{i}.rows"],
                "chain.rows" if i else "chain.rows0",
            ),
        )
    rep.worst = worst_of(SEEN)
    return rep


# ---------------------------------------------------------------- without a GPU
def dry(args) -> int:
    """The comparisons without a GPU: on the rules' own chain accumulated in fp32, which they
    must pass, and on that chain with one tensor changed in one stage, or its attention's sink
    left out, which exactly that stage's comparison must fail."""
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    dev, bad = torch.device("cpu"), []
    model = make_model(0, dev, experts=False)
    ops = Dry(model)
    steps = make_steps(args.steps, dev)
    worst = {}
    spoils = [("embedding", 0)]
    spoils += [(seg, i) for i in range(STAGES) for seg in (*SPOILS, SINK)]
    spoils += [("final", STAGES - 1)]
    mine = want = first = None
    for n, step in enumerate(steps):
        head = f"draft chain (dry) step {n} (first position {step['first']}: {step['what']})"
        # the rings before the step: its own, or what each chain's last step left
        before = rings_of(mine) if step["continues"] else step["rings"]
        before_want = rings_of(want) if step["continues"] else step["rings"]
        mine = chain(model, step, ops, F32, rings=before)
        want = chain(model, step, ops, F64, routes_of(mine), rings=before_want)
        rep = judge(mine, want, model, step, ops, before)
        worst_of(rep.worst.items(), worst)
        first = first or mine
        for line in rep.lines(head):
            print(line, flush=True)
        for f in rep.failed():
            bad.append(f"{head}: the rules' own chain fails {f}")
        if n >= args.spoiled_steps:
            continue
        for key, how, ok, got in wired(mine, want, model, step, ops, before, 1):
            print(
                f"{head} | stage 1's record of {key} changed "
                f"({'two steps' if how == 'steps' else 'a row a quarter larger'}): "
                f"{'ok' if ok else 'FAIL'} | fails {got}",
                flush=True,
            )
            if not ok:
                bad.append(f"{head}: stage 1's record of {key} changed: fails {got}")
        for where, i in spoils:
            got = judge(
                chain(model, step, ops, F32, None, (where, i), mine, before),
                want,
                model,
                step,
                ops,
                before,
                first=0 if where == "embedding" else i,
            ).failed()
            if where in ("embedding", "final"):
                name, own = (
                    where,
                    {
                        "embedding": "embedding: x4",
                        "final": "final: wiring: SGLang's post on the chain's last tuple gives "
                        "its hidden states",
                    }[where],
                )
                must = own
            elif where == SINK:
                name = f"stage {i}'s attention with the sink left out"
                own = f"stage {i}: attention core: "
                must = own + "the attention's output"
            else:
                name, own = f"stage {i}'s {where}", f"stage {i}: {where}: "
                must = f"stage {i}: {SPOILS[where][1]}"
            # the segment's own comparisons of that stage may fail with it (the core from the
            # stage's input to wo_a sees a changed attention output), and the chain's end may
            # move past its bound; nothing else may
            other = [
                f for f in got if not f.startswith(own) and not f.startswith("chain: ")
            ]
            ok = must in got and not other
            print(
                f"{head} | {name} changed: {'ok' if ok else 'FAIL'} | fails "
                f"{[f for f in got if not f.startswith('chain: ')]}, and of the chain's "
                f"end {[f for f in got if f.startswith('chain: ')]}",
                flush=True,
            )
            if not ok:
                bad.append(
                    f"{head}: {name} changed: "
                    + (f"{must!r} passes" if must not in got else f"also fails {other}")
                )
    for line in worst_lines(
        f"draft chain (dry) worst over {len(steps)} steps (fp32 against float64 rules)",
        worst,
    ):
        print(line, flush=True)
    # ``counted`` at its edges, on the first step's tensors
    for name, key in (
        ("attn.fp8.wq_a", "s0.qlora"),
        ("attn.fp8.wkv", "s0.kvlat"),
        ("attn.step.wo_a", "s0.woa"),
        ("attn.step.rows", "s0.rows"),
    ):
        extra = pair_steps(first[key]) if name in ROW_LIMIT else None
        ok, text = count_edges(first[key], name, extra)
        print(
            f"draft chain (dry) | counted at its edges, {name}: "
            f"{'ok' if ok else 'FAIL'} | {text}",
            flush=True,
        )
        if not ok:
            bad.append(f"counted at its edges, {name}: {text}")
    # ``quant_judged`` at its edges, on the first step's q_lora
    a0 = model["stages"][0]["attn"]
    for what, must, ok, told in quant_edges(a0, first["s0.qlora"]):
        print(
            f"draft chain (dry) | q_norm + wq_b at its edges, {what}: "
            f"{'ok' if ok == must else 'FAIL'} | "
            f"{'passes' if ok else 'fails'}{': ' + '; '.join(told) if told else ''}",
            flush=True,
        )
        if ok != must:
            bad.append(f"q_norm + wq_b at its edges, {what}: {told}")
    # the block probe on the stand-in: the rules in fp32, whose sum of a group is an fp32 one
    probe = block_probe(lambda x: rule_qkv(a0, x, F32), a0, first["s0.A.x"])
    for line in probe_lines("draft chain (dry)", [probe]):
        print(line, flush=True)
    for line in bad:
        print(f"draft chain (dry): {line}", flush=True)
    print(f"draft chain DRY {'OK' if not bad else 'FAILED'}", flush=True)
    return 1 if bad else 0


def drift(args) -> int:
    """How far a chain of the rules drifts by itself (no launch, no check): the rules
    accumulated in fp32 against the same rules in float64 on the same route."""
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    dev = torch.device("cpu")
    model = make_model(0, dev, experts=False, stream_rms=args.stream_rms)
    ops = Dry(model)
    shown = (
        ("the stage's input (A.x)", "A.x"),
        ("the ring rows", "rows"),
        ("the attention's output", "o"),
        ("the attention's summed output", "attn_out"),
        ("the FFN's input (B.x)", "B.x"),
        ("the FFN's output", "ffn"),
    )

    def apart(a, b):
        m = ref.within(a.float().reshape(ROWS, -1), b.float().reshape(ROWS, -1))
        return (
            f"cos {m['cos']:.6f} rel {m['rel']:.2e}, worst row rel {m['row_rel']:.2e}"
        )

    f32 = f64 = None
    for n, step in enumerate(make_steps(args.steps, dev)):
        head = (
            f"draft chain drift (stream rms {args.stream_rms:g}) step {n} "
            f"(first position {step['first']}: {step['what']})"
        )
        before32 = rings_of(f32) if step["continues"] else step["rings"]
        before64 = rings_of(f64) if step["continues"] else step["rings"]
        f32 = chain(model, step, ops, F32, rings=before32)
        f64 = chain(model, step, ops, F64, routes_of(f32), rings=before64)
        for i in range(STAGES):
            pre = f"s{i}."
            streams, attn, ffn = (
                float(f64[pre + k].double().square().mean().sqrt())
                for k in ("A.residual", "attn_out", "ffn")
            )
            print(
                f"{head} | stage {i} | sizes (rms): the residual streams {streams:.3g}, "
                f"the attention's summed output {attn:.3g}, the FFN's output {ffn:.3g}",
                flush=True,
            )
            for name, key in shown:
                print(
                    f"{head} | stage {i} | {name}: {apart(f32[pre + key], f64[pre + key])}",
                    flush=True,
                )
        print(
            f"{head} | end | the hidden states: {apart(f32['x4'], f64['x4'])}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------- at TP8
def served_like(model: dict, dev):
    """The made draft under the names ``DraftStages`` reads off SGLang's
    (``draft_stage.SGLANG_READS``, ``draft_embed.SGLANG_READS``): plain namespaces holding the
    tensors, the stage's MoE as ``layer_state.moe_state`` would hand it."""
    from sglang.srt.models.deepseek_v4_mhc import HcConfig

    ns = SimpleNamespace
    cfg = HcConfig(
        mult=HC,
        sinkhorn_iters=cs.SINKHORN,
        eps=ref.EPS,
        rms_eps=ref.EPS,
        hidden=ref.HIDDEN,
        pre_from_prev=False,
        cp_prefill=False,
    )
    stages = []
    for i, st in enumerate(model["stages"]):
        a, m = st["attn"], st["mhc"]
        sink = torch.zeros(
            64, dtype=F32, device=dev
        )  # padded, as SGLang's kernel takes it
        sink[: ref.HEADS] = a["attn_sink"]
        attn = ns(
            n_local_heads=ref.HEADS,
            freqs_cis=model["freqs_cis"],
            layer_id=LAYER0 + i,
            _local_attn_sink=lambda heads=None, sink=sink: sink,
            wo_a=ns(weight=a["wo_a.weight"]),
            q_norm=ns(weight=a["q_norm.weight"]),
            kv_norm=ns(weight=a["kv_norm.weight"]),
            **{
                name: ns(
                    weight=a[f"{name}.weight"],
                    weight_scale_inv=a[f"{name}.weight_scale_inv"],
                )
                for name in ("wq_a", "wkv", "wq_b", "wo_b")
            },
        )
        stages.append(
            ns(
                stage_id=i,
                self_attn=attn,
                mlp=ns(made=st["moe"]),
                hc_cfg=cfg,
                input_layernorm=ns(weight=m["input_layernorm.weight"]),
                post_attention_layernorm=ns(
                    weight=m["post_attention_layernorm.weight"]
                ),
                **{k: v for k, v in m.items() if k.startswith("hc_")},
            )
        )
    start = model["rank"] * SHARD
    embed = ns(
        shard_indices=ns(
            org_vocab_start_index=start,
            org_vocab_end_index=start + SHARD,
            num_org_vocab_padding=0,
            added_vocab_start_index=VOCAB,
            added_vocab_end_index=VOCAB,
        ),
        weight=model["table"][start : start + SHARD].contiguous(),
        output_dtype=BF16,
        tp_size=ref.TP,
    )
    return ns(stages=stages, embed_tokens=embed)


class Backend:
    """What the launches read of SGLang's dsv4 backend at a step: the step's SWA metadata and
    the stages' rings, in buffers of their own (a graph replay reads the same addresses), and
    the step's ids and positions."""

    def __init__(self, first: dict, dev):
        self.ids, self.positions = first["ids"].clone(), first["positions"].clone()
        self.rings = [r.clone() for r in first["rings"]]
        self.unified = SimpleNamespace(
            swa_indices=first["idx"].clone(),
            swa_indptr=first["ptr"].clone(),
            swa_loc=first["loc"].clone(),
        )
        self.forward_metadata = SimpleNamespace(
            core_attn_metadata=SimpleNamespace(unified=self.unified)
        )
        self.token_to_kv_pool = SimpleNamespace(
            get_unified_kv=lambda layer_id: self.rings[layer_id - LAYER0]
        )

    def load(self, step: dict, rings: list | None = None) -> None:
        """The step's ids, positions and metadata; ``rings``: the stages' rings as well (none:
        left as the step before left them)."""
        u = self.unified
        self.ids.copy_(step["ids"])
        self.positions.copy_(step["positions"])
        u.swa_indices.copy_(step["idx"])
        u.swa_indptr.copy_(step["ptr"])
        u.swa_loc.copy_(step["loc"])
        for ring, r in zip(self.rings, rings or ()):
            ring.copy_(r)


class Tapped:
    """A launch that also runs ``after`` (copies of the buffers a later stage overwrites)."""

    def __init__(self, real, after):
        self._real, self._after = real, after

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __call__(self, *args, **kwargs):
        out = self._real(*args, **kwargs)
        self._after()
        return out


def outputs(ds, backend, x4) -> dict:
    """What a step's launches leave behind, by the chain's names (the launches' own buffers)."""
    out = {"x4": x4, "embed.x4": ds.embed.x4}
    for i in range(STAGES):
        out.update(zip((f"s{i}.{k}" for k in A_KEYS), ds.st[i]["hb"].outs["A"]))
        out.update(zip((f"s{i}.{k}" for k in B_KEYS + ("attn_out",)), ds.B[i]))
        out[f"s{i}.ffn"] = ds.f[i]
        out[f"s{i}.ring"] = backend.rings[i]
    return out


def poison(ds) -> None:
    """Every output buffer of the chain filled with one byte: what an earlier step left cannot
    stand in for a value this one did not write."""
    bufs = [ds.embed.x4, ds.qlora, ds.kv, ds.q, ds.o, ds.woa, *ds.f]
    for i in range(STAGES):
        bufs += [*ds.B[i], *ds.st[i]["hb"].outs["A"]]
    for t in bufs:
        ref.as_bytes(t).fill_(cdf.POISON)


class Watch:
    """Says where this rank is when nothing moved for ``stall`` seconds, and ends the process:
    a rank that left a step early (an error on that rank alone) leaves the others waiting in
    the step's next collective."""

    def __init__(self, rank: int, stall: float):
        self.rank, self.stall = rank, stall
        self.at, self.where = time.monotonic(), "start"
        threading.Thread(target=self._run, daemon=True).start()

    def mark(self, where: str) -> None:
        self.at, self.where = time.monotonic(), where

    def _run(self) -> None:
        while True:
            time.sleep(5)
            if time.monotonic() - self.at > self.stall:
                print(
                    f"draft chain rank {self.rank}: nothing moved for {self.stall:.0f} s "
                    f"at: {self.where}",
                    flush=True,
                )
                os._exit(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--steps",
        type=int,
        default=len(STEPS),
        choices=range(1, len(STEPS) + 1),
        help="the first so many of the steps",
    )
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument("--deadline", type=float, default=20.0, help="the guard's, seconds")
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no GPU, no launch: the comparisons on the rules' own chain in fp32 and on "
        "that chain with one tensor changed a segment and stage",
    )
    ap.add_argument(
        "--spoiled-steps", type=int, default=1, help="--dry: steps with changed chains"
    )
    ap.add_argument("--threads", type=int, default=8, help="--dry: CPU threads")
    ap.add_argument(
        "--drift",
        action="store_true",
        help="no GPU, no check: how far a chain of the rules drifts by itself (fp32 "
        "against float64 accumulation), tensor by tensor",
    )
    ap.add_argument(
        "--stream-rms",
        type=float,
        default=1.0,
        help="--drift: the size of the residual streams (the made vocab's rows)",
    )
    ap.add_argument(
        "--stall",
        type=float,
        default=900.0,
        help="seconds without progress after which a rank says where it is and exits",
    )
    args = ap.parse_args()
    if args.dry:
        return dry(args)
    if args.drift:
        return drift(args)
    if "RANK" not in os.environ:
        sys.exit(
            "check_draft_chain: run it under torchrun at TP8 (the launches sum over the ranks)"
        )
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != ref.TP:
        sys.exit(f"check_draft_chain: {world} ranks, the chain is built for TP{ref.TP}")
    import sglang.srt.layers.layer_boundary as layer_boundary
    from sglang.srt.model_executor import forward_context
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.deepseek_v4 import layer_state
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import draft_stage

    if draft_stage.ROWS != ROWS:
        sys.exit(
            f"check_draft_chain: a draft block of {draft_stage.ROWS} rows, not {ROWS}"
        )
    cf.serve_like_sglang()
    mhc_calls = noted(count_mhc_calls)
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl")
    # the launches' CPU collectives (the peer buffers' exchange), as SGLang's TP CPU group
    group = dist.new_group(backend="gloo")

    watch = Watch(rank, args.stall)

    def say(text):
        watch.mark(text)
        if rank == 0:
            print(text, flush=True)

    say("draft chain: making the draft and the steps")
    model = make_model(rank, dev)
    steps = make_steps(args.steps, dev)
    backend = Backend(steps[0], dev)
    ops = Node(model, group, world, dev)
    # ---- the chain as a served draft builds it (every rank, one order), on the made draft:
    # what layer_state reads off SGLang's modules is stood in, as are the backend of the step
    # and the embedding's TP context
    layer_state.draft_blockers = lambda stage, hf_config, tp: []
    layer_state.moe_state = lambda moe, **kw: moe.made
    forward_context.get_attn_backend = lambda: backend
    layer_boundary.get_attn_tp_context = lambda: SimpleNamespace(input_scattered=False)
    # SGLang's ``post`` asks the server's parallel configuration whether the attention is
    # context-parallel; none is published outside a server. A draft these launches serve has
    # none (``draft_host.build`` refuses ``attn_cp_size`` above 1). Its unfused ``hc_pre``
    # asks for the TP group to choose the memory pool of its output (a symmetric pool for the
    # all-reduce that follows it in a server); a group of one rank says that there is none
    # here (the first gfx950 run of the unfused comparison stopped at that read)
    get_parallel().override_permanently(
        attn_cp_size=1, tp_group=SimpleNamespace(world_size=1)
    )
    say("draft chain: building the launches (DraftStages)")
    ds = draft_stage.DraftStages(
        served_like(model, dev), None, args.deadline, {}, rank, ref.TP, group
    )
    torch.cuda.synchronize()
    dist.barrier(group=group)
    core, routes = [], []
    da, run_ffn = ds.da, ds.ffn.run_ffn

    def keep_core():
        core.append(
            {
                k: getattr(ds, b).clone()
                for k, b in (
                    ("qlora", "qlora"),
                    ("kvlat", "kv"),
                    ("q", "q"),
                    ("o", "o"),
                    ("woa", "woa"),
                )
            }
        )

    def tapped_ffn(*a, **kw):
        out = run_ffn(*a, **kw)
        torch.cuda.synchronize()
        routes.append(tuple(t.clone() for t in ds.ffn.last_route(dev)))
        return out

    fails, eager, worst, notes = [], [], {}, []
    rings_before = []  # each step's rings before it, as the launches found them
    want = None  # the reference chain's last step
    for n, step in enumerate(steps):
        head = f"draft chain step {n} (first position {step['first']}: {step['what']})"
        try:
            say(f"{head}: the launches")
            core.clear()
            routes.clear()
            ds.da, ds.ffn.run_ffn = Tapped(da, keep_core), tapped_ffn
            # the rings before the step: its own, or what the launches' last step left (the
            # reference chain's: what its own last step left)
            backend.load(step, None if step["continues"] else step["rings"])
            before = [r.clone() for r in backend.rings]
            before_want = rings_of(want) if step["continues"] else step["rings"]
            rings_before.append(before)
            poison(ds)
            torch.cuda.synchronize()
            dist.barrier(group=group)  # the ranks enter the launches together
            x4 = ds.forward(backend.ids, backend.positions, None)
            torch.cuda.synchronize()
            ds.da, ds.ffn.run_ffn = da, run_ffn
            live = outputs(ds, backend, x4)
            mine = ref.snapshot(live)
            eager.append(mine)
            mine = dict(mine)
            for i in range(STAGES):
                mine.update({f"s{i}.{k}": v for k, v in core[i].items()})
                mine[f"s{i}.rows"] = mine[f"s{i}.ring"][step["loc"].long()]
                mine[f"s{i}.route.ids"], mine[f"s{i}.route.weights"] = routes[i]
            say(f"{head}: the reference chain and the comparisons")
            want = chain(model, step, ops, F64, routes_of(mine), rings=before_want)
            rep = judge(mine, want, model, step, ops, before)
            worst_of(rep.worst.items(), worst)
            notes += [f"{head} rank {rank} | {note}" for note in rep.notes]
            watch.mark(f"{head}: the ranks' bytes, the guard words")
            summed = {
                k: v
                for k, v in mine.items()
                if k.split(".", 1)[-1]
                in A_KEYS
                + B_KEYS
                + ("attn_out", "ffn", "route.ids", "route.weights", "x4")
            }
            differ = ops.differ(summed)
            rep.add(
                "ranks",
                "every output made from a sum over the ranks the same bytes on every rank",
                not differ,
                f"{len(summed)} tensors, differing: {differ}",
            )
            nonfinite = sorted(
                k
                for k, v in mine.items()
                if v.is_floating_point() and v.dtype.itemsize > 1
                if not bool(torch.isfinite(v.float()).all())
            )
            rep.add("values", "no NaN or infinity", not nonfinite, f"in {nonfinite}")
            errs = ds.errors()
            bad = {
                k: e for k, e in errs.items() if (e if isinstance(e, int) else any(e))
            }
            rep.add("guard", "no error word", not bad, f"{errs}")
            for line in rep.lines(head):
                if rank == 0:
                    print(line, flush=True)
            if rep.failed():
                fails.append(f"{head} (rank {rank}): {rep.failed()}")
                if rank:  # rank 0's lines are above
                    for line in rep.lines(f"{head} rank {rank}"):
                        if "FAIL" in line:
                            print(line, flush=True)
        except Exception as e:  # noqa: BLE001 (said with its place, then the verdict)
            ds.da, ds.ffn.run_ffn = da, run_ffn
            fails.append(f"{head} (rank {rank}): {type(e).__name__}: {e}")
            print(
                f"{head} rank {rank}, at {watch.where!r}: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )
            break  # the ranks are no longer at one point: no further step

    say(f"draft chain: SGLang's mHC steps: {noted(unfused_ran, mhc_calls, len(eager))}")
    if args.replays and len(eager) == len(steps):
        # a step's launches in one graph: the other steps through the same buffers
        def load(step):
            backend.load(step, rings_before[step["n"]])
            poison(ds)
            torch.cuda.synchronize()

        def run():
            return outputs(
                ds, backend, ds.forward(backend.ids, backend.positions, None)
            )

        try:
            say("draft chain: the graph capture and the replays")
            dist.barrier(group=group)
            # a warm-up step and the capture: the ranks in step
            replay = ref.Replay(run, load, steps[0])
            differ, count = 0, max(args.replays, len(steps))
            names = set()
            for i in range(count):
                n = i % len(steps)
                watch.mark(f"draft chain: replay {i} (step {n})")
                dist.barrier(group=group)
                replayed = replay(steps[n])
                off = [
                    k for k in eager[n] if not ref.same_bytes(replayed[k], eager[n][k])
                ]
                differ += bool(off)
                names.update(off)
            errs = ds.errors()
            bad = {
                k: e for k, e in errs.items() if (e if isinstance(e, int) else any(e))
            }
            say(
                f"draft chain replay check: {count} replays of a step's launches in one "
                f"graph over {len(steps)} steps, {len(eager[0])} tensors against the eager "
                f"launches on each step: {differ} mismatching replays {sorted(names)}; "
                f"guard error words: {errs}"
            )
            if differ or bad:
                fails.append(
                    f"replay (rank {rank}): {differ} replays differ from the eager launches "
                    f"in {sorted(names)}, guard error words {bad}"
                )
        except Exception as e:  # noqa: BLE001
            fails.append(f"replay (rank {rank}): {type(e).__name__}: {e}")
            print(
                f"draft chain replay rank {rank}: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )

    # ---- printed, not judged, after everything that is: an FP8 MFMA block by itself against
    # the exact sum of its 128 products, through the attention core launch of stage 0 on the
    # first step's rows (each rank its own weights; the launch has no collective)
    probe = "the steps did not all run"
    if len(eager) == len(steps):
        try:
            watch.mark("draft chain: the block probe")
            backend.load(steps[0], rings_before[0])
            u = backend.unified

            def launched(x):
                ds.da(
                    ds._vals(
                        0,
                        x,
                        backend.positions,
                        backend.rings[0],
                        u.swa_loc[:ROWS],
                        u.swa_indices,
                        u.swa_indptr,
                    )
                )
                torch.cuda.synchronize()
                return ds.qlora.clone(), ds.kv.clone()

            probe = block_probe(
                launched, model["stages"][0]["attn"], eager[0]["s0.A.x"].clone()
            )
        except Exception as e:  # noqa: BLE001 (a probe: said, not judged)
            probe = f"{type(e).__name__}: {e}"

    # every rank's worst numbers, notes, probe and verdict to every rank
    watch.mark("draft chain: the ranks' worst numbers and verdicts")
    every = [None] * world
    dist.all_gather_object(every, (worst, notes, probe), group=group)
    for other in every[1:]:
        worst_of(other[0].items(), every[0][0])
    for line in worst_lines(
        f"draft chain worst over {len(eager)} steps and {world} ranks", every[0][0]
    ):
        say(line)
    for note in (n for e in every for n in e[1]):
        say(f"{note} (printed, not judged)")
    for line in probe_lines("draft chain", [e[2] for e in every]):
        say(line)
    flag = torch.tensor([len(fails)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
    for f in fails:
        print(f"draft chain FAILED on rank {rank}: {f}", flush=True)
    if int(flag.item()):
        say(f"draft chain FAILED ({int(flag.item())} failures over the ranks)")
        return 1
    say(f"draft chain ALL PASS ({len(steps)} steps, {STAGES} stages, {world} ranks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
