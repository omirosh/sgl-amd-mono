# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro: a DSpark verify step of one request, each decoder layer in two
span launches.

SGLang's binding switches the model's forward at attach: a routed verify step (one
request's 7 rows at TP8) runs ``Built.forward`` here, which takes and returns what
``DeepseekV4ForCausalLM.forward`` does. It runs SGLang's own forward and, for the
length of that call, switches each served layer's ``forward`` to this module's
``LayerForward`` (an instance attribute, which shadows the class's; put back on
exit, an exception included). Everything else in the step -- the embedding, the
indexer's scoring and top-k, the sparse attention, the head, the logits processor,
DSpark's captures -- is SGLang's code on SGLang's state. A step SGLang does not
route here (a prefill, a step of two or more requests, the draft model's steps)
never enters this forward, so it runs SGLang's modules as they are. A CUDA graph
records the launches the switched layers make: a replay runs no Python at all.

A served layer runs as two spans of the template's segment table
(``gfx950/t1/span_plan.py``: boundary A 10, front 20-35, indexer 40, sparse attention
50, wo_a 60, wo_b + sum + boundary B 70, router 80, up / gate 90, down + sum 100),
each span one launch, with SGLang's indexer and sparse attention between them::

    pre    [10-39]  boundary A, front, compressor (with its block tails)
    post   [60-109] wo_a, wo_b + sum + boundary B, router, experts, down + sum

A layer's post launch runs the next layer's whole pre as well -- boundary A, front,
compressor, with that layer's cache rows -- where the next layer is served too and
takes this step (decided before the launch, from what every rank shares:
``LayerForward._pair_why_not``); the next layer then makes no pre launch and runs on
what it was handed (``Step.next_pre``). Where it does not, the post launch is the
plain one and the next layer runs its own pre. The model's last layer makes the
plain post launch.

The forward's signature and return are ``NonCudaDecoderMixin.forward``'s
(``deepseek_v4_platform_stage.py``): the layer's FFN output before its hc_post, with
the residual, post and comb that the next layer's boundary A (or the model's last
hc_post, or DSpark's capture) completes. The model's forward is not touched.

A layer whose launches are not built, compiled and prepared on every rank keeps
SGLang's own forward (the build log says which, and why). A call the launches were
not built for runs the layer's own forward too: not a verify step, other rows,
padded rows, a context-parallel step, no plan for the step, the layer's first call
without a verdict (below), a hash-routed layer without token ids, ...
(``LayerForward.why_not``; the reasons are counted and logged).

First-step check: at the first eager call of a layer its launches run, then the
layer's own forward runs on the same inputs (its writes of the step's cache rows
stand, being the reference's), and the two 4-tuples are compared within
``CHECK_BOUNDS``; the ranks agree on the verdict (the minimum over the TP group) and a
layer that disagrees keeps SGLang's own forward for the life of the process (logged
as a warning). Under the repository's check hook (``SGLANG_AMD_MONO_CHECK=1``) every
eager call is checked, logged and counted, and no layer is switched off. A check's
log line says what the rank measured (``closeness``): each tensor of the tuple, and
the residual streams the tuple stands for (``x_out``, what the spec's numerics bound).
Under the hook it also says the rows whose experts the launch's router and SGLang's
picked differently, and the MoE's output and ``x_out`` apart on the rows of each kind
(``by_route``; SGLang's picks are read where its MoE hands them to its experts).
A post launch that runs the next layer's pre is held, in the same check, against the
two launches it stands in for on the same inputs -- the plain post, then the next
layer's pre -- bit for bit: the 4-tuple, the pre's outputs and the cache rows the pre
writes (``LayerForward._pair_checked``). A pair that differs is off (the layer makes
the plain post launch); the layer's own verdict is the plain launches' against its
forward.
A post launch that runs the next layer's pre carries its own check that every rank
launched the same kernel of the family (the template's ``variant`` group, built into
every such launch: test_deepseek_v4_cross_layer_stack.py holds the template to it).

The span kernels come from the template (``gfx950/t1/layer_host.py``: one request a
step): ``build(SpanKey) -> host``. The host protocol::

    handle = host.prepare(state, meta)           # once a layer: layer_state(layer)
    host.attach(tp_rank=, tp_size=, group=, device=, deadline_s=)   # optional
    outs = host.run(name, handle, ins, pools)    # a step; capturable; allocates nothing

with ``ins`` / ``outs`` named as ``SPAN_IO`` below. A template that does not build a
span raises NotImplementedError and the layers keep SGLang's forward (logged). The
kernels read SGLang's weights in place: a launch's ``prepare`` gets the layer's
parameters and buffers by their names in SGLang's module (``layer_state.py``), and
the copies it keeps are logged at startup.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Callable

import torch

from sgl_amd_mono.deepseek_v4 import layer_state
from sgl_amd_mono.deepseek_v4.gfx950.entry import TOKENS

logger = logging.getLogger(__name__)

NAME = "deepseek_v4_hip"
# The repository's check hook (set to 1): every eager call of a served layer is held
# against the layer's own forward, not its first alone
CHECK_ENV = "SGLANG_AMD_MONO_CHECK"
# A cross-layer launch (a post launch that runs the next layer's pre) carries its own
# check that every rank launched the same kernel of the family: the one check that
# sees, on the device, a rank that replays another graph than the rest (the glue's
# host-side checks see what a capture and an eager step launch). The t1 template
# builds it into every such launch (its ``cross_layer_groups.VARIANT`` group)
# The spans a served layer runs in, in the layer's order: closed intervals on the
# template's segment table (gfx950/t1/span_plan.py SEG)
PRESETS = {
    "pre": (10, 39),
    "post": (60, 109),
}
FORM = ("pre", "post")
# (a count of LayerStats.launches and its name in the logs) a post launch that runs
# the next layer's pre as well
NEXT_PRE = "nextPre"
# Each span's boundary tensors ("in.": the layer's inputs). Every span also gets
# "positions", "metadata" (the backend's forward metadata), the step's plans and
# slots, and the layer's pools (``step_inputs``).
SPAN_IO = {
    "pre": (
        ("in.hidden_states", "in.prev_residual", "in.prev_post", "in.prev_comb"),
        ("A.residual", "A.x", "A.post", "A.comb", "q_out", "q_rope"),
    ),
    "post": (
        ("xq", "xs", "A.residual", "A.post", "A.comb", "in.input_ids"),
        ("ffn_out", "B.residual", "B.post", "B.comb"),
    ),
}
# a CSA layer's pre also gives the indexer's q and weights (its scoring and top-k
# stay SGLang's)
PRE_CSA_OUTS = ("idx.q_fp4", "idx.q_scale", "idx.weights")
# A post launch that runs the next layer's pre gets that layer's whole state,
# its step inputs and its pools under "next." and gives that layer's pre outputs under
# "next." (SPAN_IO["pre"]'s, a CSA layer's PRE_CSA_OUTS as well; any other "next."
# output goes on with them, e.g. "next.q_lora_norm")
NEXT = "next."
POST_OUTS = ("ffn_out", "B.residual", "B.post", "B.comb")
# (a post launch's output the glue does not go on with) the experts the launch's
# router picked, a row of ids a row of the step: for the every-call check's log
ROUTE_IDS = "route.ids"
# ... and the rows that router read: the FFN's input the post launch made
ROUTE_ROWS = "B.x"
# ... and the ways SGLang's MoE hands its router's output to its experts (FusedMoE)
EXPERTS_ENTRIES = ("forward", "forward_impl", "forward_deferred_finalize")
# The state rows a block end of a step reads are earlier steps' only where the request's
# ring is wider than the window by the step's other rows (SGLang's c_plan.cuh: a write
# at w aliases w - ring; its own kernels compress before they write): then a pre's
# cache rows written twice in a step are the same rows, which the pair's check and a
# next layer that did not take the handed pre rely on.
COMPRESS_WINDOW = {4: 8, 128: 128}
# the index-K page of a slot (gfx950/stages/attn_comp.py IK_BLOCK)
INDEX_K_BLOCK = 64
# (a count of LayerStats.unpaired) a layer handed its pre ran its own all the same
NOT_TAKEN = "the next layer did not take the handed pre"
# (a count of LayerStats.unpaired) some ranks would run a pair's launch at a step and
# some would not: no rank runs it there (agreed before the launch)
RANKS_DIFFER = "the ranks differ on whether the launch runs the next layer's pre"
# how a reason starts that is no reason of the call but a read of it that raised (an
# accessor of SGLang's): the call's conditions, the step's inputs. Every other reason
# is one the ranks share
UNREAD = ("the call's conditions: ", "the step's inputs: ")
# Reasons of a call the launches are not built for: said as that, and no fallback. Any
# other reason is a call they are built for and did not take.
BY_DESIGN = frozenset(
    {
        "not a target verify step",
        "padded rows",
        "a context-parallel step",
        "the step skips or scatters the all-reduce",
    }
)
# the reasons a batch's launches say of the calls they did not take, at most (a reason
# that carries what an accessor raised is no one sentence)
REASONS_SAID = 8
# ... and in the question whether a post launch runs the next layer's pre: that
# layer's conditions, the KV pool, that layer's step inputs
PAIR_UNREAD = (
    f"the next layer: {UNREAD[0]}",
    "the KV pool: ",
    "the next layer: its step inputs: ",
)
# The first-step check: the launches' 4-tuple against the layer's own forward on the
# same inputs. Loose on purpose: it catches a wrong layout, pointer, plan or a NaN,
# not a rounding difference (the kernels' numerics have their own gates).
CHECK_BOUNDS = {"cos": 0.999, "rel": 0.05, "abs_post_comb": 2e-2}
# Where every call is checked (real rows) the MoE's routing is held row by row ("ffn_out"):
# a row within the router's own rounding of a tie picks one other expert and is off by far
# more than the bounds above. So: every row finite and within ROUTED_ROW_COS of the reference
# (a wrong layout, pointer or plan is off in every row), and at least ROUTED_ROWS_STRICT of
# the rows within the bounds above.
ROUTED_ROW_COS = 0.9
ROUTED_ROWS_STRICT = 0.5
TEMPLATE_OF = {1: "t1"}  # batch -> the span template
HOST_MODULE = "sgl_amd_mono.deepseek_v4.gfx950.{template}.layer_host"
# The repository's timeline hook (set to 1): the spans are built with their timeline (the
# assembler's: stamps into a ring of the last 64 launches of each family), which
# ``span_host.dump_timelines`` writes out
TIMELINE_ENV = "SGLANG_AMD_MONO_TIMELINE"
# The repository's fault-injection hook (the template reads it where it builds a
# launch that waits on the ranks: gfx950/t1/span_runtime.py)
FAULT_ENV = "SGLANG_AMD_MONO_FAULT_INJECT"
# the repository's hooks this model reads: what a rank's line of what it serves
# lists (any other variable of the package -- its cache directory, its compiler --
# is a server's own setting and changes no launch)
HOOKS = (CHECK_ENV, FAULT_ENV, TIMELINE_ENV)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them. The
# layer's own forward it stands in for is pinned by source digest
# (test_deepseek_v4_forward_drift.py: NonCudaDecoderMixin.forward).
SGLANG_READS = {
    "srt/models/deepseek_v4_platform_stage.py": (
        "NonCudaDecoderMixin",
        "forward(positions)",
        "forward(hidden_states)",
        "forward(input_ids)",
        "forward(forward_batch)",
        "forward(input_ids_global)",
        "forward(prev_residual)",
        "forward(prev_post)",
        "forward(prev_comb)",
        "_prepare_ffn_input",
        "_run_moe_ffn_dp_sync",
        "_run_moe_ffn_dp_sync(input_ids)",
        "_run_moe_ffn_dp_sync(input_ids_global)",
    ),
    "srt/models/deepseek_v4.py": (
        # DeepseekV4ForCausalLM.forward, which the routed forward runs
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "model",
        "layers",
        "self_attn",
        "mlp",
        "compress_ratio",
        "indexer",
        "compressor",
        "layer_id",
        "use_fused_mhc_post_pre",
        "hc_pre_from_prev_sublayer",
        "maybe_use_decode_attn_tp",
        "_forward_prepare",
        "_forward_prepare(q_out)",
        "_project_wo_a",
        "_project_wo_a(wo_a_quant_freqs)",
        "_project_wo_b",
        "_project_wo_b(defer_all_reduce)",
        "_q_lora_quant_e8m0",
        "_q_lora_quant_e8m0(with_indexer)",
        "real_num_tokens",
        # a pool that broadcasts a layer's KV one layer ahead (_pool_why_not)
        '"maybe_prefetch_next_layer"',
    ),
    "srt/models/deepseek_v2.py": ("is_hash", "experts"),
    # (the every-call check's log) what SGLang's MoE hands its experts: its router's picks
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "forward(topk_output)",
        "forward_impl(topk_output)",
        "forward_deferred_finalize(topk_output)",
    ),
    "srt/layers/moe/topk.py": ("topk_ids",),
    "srt/layers/attention/dsv4/indexer.py": (
        "forward(skip_compressor)",
        "_forward_prepare_normal(skip_compressor)",
        "compute_weights",
        "compute_q",
    ),
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "get_unified_swa_loc",
        "token_to_kv_pool",
        "forward_metadata",
        "core_attn_metadata",
        "unified",
        "fp4_k_write_metadata",
    ),
    "srt/model_executor/forward_batch_info.py": ("moe_num_token_non_padded",),
    # whether the decode-phase steps are captured in graphs (decode_graphs)
    "srt/model_executor/cuda_graph_config.py": ("Backend", "DISABLED", "decode"),
    "srt/model_executor/forward_mode.py": ("is_target_verify",),
    "srt/runtime_context.py": (
        "get_parallel",
        "get_spec",
        "get_disagg",
        "get_exec",
        '"attn_dp_size"',
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
    # what a server's configuration says of its steps and of where its experts are
    # (server_blockers)
    "srt/arg_groups/fields/*.py": (
        "speculative_algorithm",
        "speculative_num_draft_tokens",
        "disaggregation_mode",
        '"exec.moe"',
        "ep_dispatch_algorithm",
        "init_expert_location",
        "ep_num_redundant_experts",
    ),
    "srt/environ.py": (
        "envs",
        "SGLANG_USE_AITER",
        "SGLANG_OPT_USE_ONLINE_COMPRESS",
        "SGLANG_EXPERIMENTAL_ONLINE_C128_MTP",
    ),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/layers/moe/utils.py": ("get_moe_a2a_backend",),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "unified_swa_pages",
        "unified_kv_pool",
        # the compress state ring a request has (_pool_why_not)
        "get_ring_size",
    ),
}


@dataclass(frozen=True)
class SpanKey:
    """A span launch's compile-time constants (the host maps them to its LayerKey)."""

    batch: int
    preset: str
    ratio: int  # 4: CSA, 128: HCA
    hash_route: bool = False  # layers 0-2 route by the token id
    first: bool = False  # the model's first layer (its boundary A is hc_pre alone)
    tokens: int = TOKENS
    tp: int = 8
    timeline: bool = False
    # this (post) launch runs the next layer's pre as well; that layer's ratio (4 / 128)
    next_pre: bool = False
    next_ratio: int = 0

    @property
    def rows(self) -> int:
        return self.batch * self.tokens

    @property
    def span(self) -> tuple:
        return PRESETS[self.preset]


def check_mode() -> str:
    """``every`` under the repository's check hook (every eager call of a served layer
    against its own forward), else ``first`` (each layer's first eager call)."""
    return "every" if os.environ.get(CHECK_ENV) == "1" else "first"


def decode_graphs() -> bool:
    """Whether this server captures its decode-phase steps in CUDA graphs, as SGLang's
    binding reads it; False where the configuration does not say (a tool, a test)."""
    try:
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.runtime_context import get_exec

        graph = get_exec().graph.cuda_graph_config
        return graph is not None and graph.decode.backend != Backend.DISABLED
    except Exception:  # noqa: BLE001 (it feeds a warning alone)
        return False


# -- which server runs the span launches ------------------------------------------------

# where SGLang's experts are, as its published configuration says it (exec.moe): the
# dispatch algorithm, the initial placement, the redundant experts
PLACEMENT = (
    "ep_dispatch_algorithm",
    "init_expert_location",
    "ep_num_redundant_experts",
)


def server_blockers() -> list[str]:
    """Why this server's steps do not run the span launches, from its configuration
    as every rank reads it ([] where they do). The launches are built for DSpark
    verify steps of one request's 7 rows, and stand in for SGLang's plain TP layer
    on aiter's MoE, with no placement of the experts. Any other server runs the
    one-launch layer of ``spec.py``."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_parallel,
        get_spec,
    )

    spec = get_spec()
    if spec.speculative_algorithm is None:
        return ["a plain decode server"]
    reasons = []
    tokens = int(spec.speculative_num_draft_tokens or 1)
    if tokens != TOKENS:
        reasons.append(
            f"a verify of {tokens} tokens a request: the span launches take {TOKENS} "
            f"(DSpark at block size {TOKENS - 1})"
        )
    # (The one-launch layer serves a PD decode server over the mori transfer, which
    # hands over the same KV and compressor-state buffers. The span launches read
    # and write those buffers too, but have never run on a server they were
    # transferred into: the refusal is that no such server was validated, not a
    # need of the kernels.)
    if (get_disagg().disaggregation_mode or "null") != "null":
        reasons.append(
            "PD disaggregation (the span launches are not validated with the mori "
            "transfer)"
        )
    # the post launch runs the FFN half without NonCudaDecoderMixin's MoeRowTransport,
    # a pass-through only without attention DP and with no MoE all-to-all. A server
    # that does not say which it has is not taken
    dp_size = getattr(get_parallel(), "attn_dp_size", _UNSET)
    if dp_size is _UNSET:
        reasons.append("the attention DP size cannot be read")
    elif int(dp_size or 1) > 1:
        reasons.append("attention DP gathers the MoE's rows")
    else:
        try:
            from sglang.srt.layers.moe import get_moe_a2a_backend
        except ImportError:
            reasons.append("the MoE all-to-all backend cannot be read")
        else:
            if not get_moe_a2a_backend().is_none():
                reasons.append("a MoE all-to-all backend moves the rows")
    # The post launch's router is in the kernel: it picks among the checkpoint's
    # experts and reads their weights at those ids, and the launches read no expert
    # location. SGLang's router hands its picks to its experts through one wherever
    # a dispatch algorithm is set (ExpertLocationDispatchInfo.init_new), and SGLang
    # sets one itself for an initial placement that is not the trivial one;
    # redundant experts are more experts than the checkpoint has. No such server
    # was validated. The values are the published ones -- what SGLang resolved, not
    # what the server was given -- and a server that does not say is not taken
    moe = getattr(get_exec(), "moe", None)
    placed = [getattr(moe, name, _UNSET) for name in PLACEMENT]
    if any(value is _UNSET for value in placed):
        reasons.append("the experts' placement cannot be read")
    else:
        algorithm, location, redundant = placed
        if algorithm is not None:
            reasons.append(
                f"the expert dispatch algorithm {algorithm!r}: SGLang maps its "
                "router's picks through the experts' placement"
            )
        if location != "trivial":
            reasons.append(
                "an initial expert placement (init_expert_location) other than "
                "the trivial one"
            )
        if redundant != 0:
            reasons.append(
                f"redundant experts (ep_num_redundant_experts {redundant!r}): more "
                "experts than the checkpoint has"
            )
    if not envs.SGLANG_USE_AITER.get():
        reasons.append(
            "not aiter's MoE (SGLANG_USE_AITER=1), whose weight layouts the launches "
            "read"
        )
    # SGLang's online compress of the c128 layers under speculation keeps their
    # state where a pre launch does not write it (the backend turns it on for these
    # two variables on any server with a draft)
    if (
        envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
        and envs.SGLANG_EXPERIMENTAL_ONLINE_C128_MTP.get()
    ):
        reasons.append(
            "the online c128 compress (SGLANG_OPT_USE_ONLINE_COMPRESS and "
            "SGLANG_EXPERIMENTAL_ONLINE_C128_MTP)"
        )
    return reasons


def model_blockers(model, hf_config) -> list[str]:
    """Why the span launches cannot stand in for the model's layers as SGLang loaded
    them ([] where they can): each reason with the layers it holds for -- the code
    path SGLang's layer would take, the MoE, and the layout of the tensors a launch
    reads in place (``layer_state.blockers``, ``moe_blockers``, ``layout_blockers``)."""
    calls = layer_state.sglang_calls()
    where = {}
    for i in range(hf_config.num_hidden_layers):
        layer = model.model.layers[i]
        for why in layer_state.blockers(layer, calls, tokens=TOKENS):
            where.setdefault(why, []).append(i)
        for why in layer_state.moe_blockers(layer.mlp, hf_config):
            where.setdefault(why, []).append(i)
        for why in layer_state.layout_blockers(layer):
            where.setdefault(why, []).append(i)
    return [f"layers {layer_ranges(ls)}: {why}" for why, ls in sorted(where.items())]


# The target's decision in this process, as its ranks agreed on it (``serves``): None
# before a target was asked. The draft's kernels are built beside the span launches
# alone (``draft.serves`` reads it; SGLang builds a target before its draft)
_DECIDED: bool | None = None


def serving() -> bool:
    """Whether this process's target model was decided for the span launches."""
    return _DECIDED is True


def verify_tokens() -> int:
    """The rows a request takes in this server's decode-phase steps (1: a plain
    decode), from the server's configuration as ``spec.py`` reads it (its
    ``_tokens_per_request``): one value on every rank, and read unguarded, as there."""
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    if spec.speculative_algorithm is None:
        return 1
    return int(spec.speculative_num_draft_tokens or 1)


def _why_not(model, hf_config) -> list[str]:
    """This rank's reasons why its verify steps do not run the span launches ([]:
    none): the server's, else the model's. A condition that cannot be read is a
    reason; nothing is raised."""
    try:
        why = server_blockers()
    except Exception as e:  # noqa: BLE001 (it does not pass)
        text = f"the server's configuration cannot be read: {type(e).__name__}: {e}"
        return [text[:300]]
    if why:
        return why
    try:
        return model_blockers(model, hf_config)
    except Exception as e:  # noqa: BLE001 (it does not pass)
        text = f"the model's conditions cannot be read: {type(e).__name__}: {e}"
        return [text[:300]]


def serves(model, hf_config) -> tuple[bool, list[str]]:
    """(whether this server's verify steps run the span launches, this rank's reasons
    why not). A plain decode server is not, and no rank of one makes a collective for
    it: nothing of such a server differs from one without the span launches. On a
    server of verify steps (``verify_tokens``, one value on every rank) what a rank
    finds of the server and of its model is agreed over the TP group in one CPU
    collective, which every rank makes whatever it found -- a condition that could
    not be read included: it does not pass -- so that the ranks make the same
    collectives and build alike. A condition that raises is a reason, never a
    failed start: the server builds the one-launch layer. The TP group itself is
    read unguarded, as the server's step is: a rank that answered without the vote
    would leave the others waiting in it, and no rank of a server gets there
    (SGLang gathers over the same group just before). The answer is kept for the
    draft's spec (``serving``), which builds its kernels beside the span launches
    alone."""
    from sglang.srt.runtime_context import get_parallel

    global _DECIDED
    speculative = verify_tokens() > 1
    why = _why_not(model, hf_config)
    if not speculative:
        _DECIDED = False
        return False, why or ["a plain decode server"]
    p = get_parallel()
    group = p.tp_group.cpu_group if p.tp_size > 1 else None
    _DECIDED = _agree(not why, group)
    if _DECIDED:
        return True, []
    return False, why or ["another rank does not take the span launches"]


# -- what a launch reads -------------------------------------------------------------


def _rows_of(t, rows: int, width=None, dtype=None) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_contiguous()
        and (dtype is None or t.dtype == dtype)
        and (
            tuple(t.shape) == (rows, width)
            if width
            else t.dim() == 1 and t.numel() >= rows
        )
    )


def step_inputs(attn, backend, forward_batch, rows: int):
    """(ins, pools, why): the step's plans, slots and metadata and the layer's pools
    as a span reads them (``ins``: ``metadata``, ``swa_loc``, ``swa_pages``, the
    ratio's ``plan_w``, ``plan_c`` and ``out_loc``, a CSA layer's ``idx.k_pos`` and
    ``idx.k_slot``; ``pools``: ``pool:<name>``); why: the reason a span cannot run
    this step, or None."""
    md = getattr(backend, "forward_metadata", None)
    if md is None:
        return None, None, "no forward metadata"
    ratio = attn.compress_ratio
    ins, pools = {"metadata": md}, {}
    try:
        ins["swa_loc"] = backend.get_unified_swa_loc(forward_batch)
    except Exception as e:  # noqa: BLE001 (not this step's shape)
        return None, None, f"no SWA ring rows ({type(e).__name__})"
    plan_ = getattr(md, f"c{ratio}_compress_metadata", None)
    plan_w, plan_c = getattr(plan_, "plan_w", None), getattr(plan_, "plan_c", None)
    if not (
        _rows_of(plan_w, rows, 8, torch.uint8)
        and _rows_of(plan_c, rows, 16, torch.uint8)
    ):
        return None, None, f"no compress plan of the step's rows (ratio {ratio})"
    core = getattr(md, "core_attn_metadata", None) or getattr(md, "core_metadata", None)
    out_loc = getattr(getattr(core, "unified", None), f"c{ratio}_out_loc", None)
    if not _rows_of(out_loc, rows, None, torch.int64):
        return None, None, "no compressed rows' slots"
    ins.update(
        {
            f"plan_w.c{ratio}": plan_w,
            f"plan_c.c{ratio}": plan_c,
            f"out_loc.c{ratio}": out_loc,
        }
    )
    pool = backend.token_to_kv_pool
    swa_pages = getattr(pool, "unified_swa_pages", None)
    if swa_pages is None or getattr(pool, "unified_kv_pool", None) is None:
        return None, None, "no unified KV pool"
    # the SWA ring's pages ahead of the compressed ones in the unified pool (what the
    # compressed rows' slots and the indexer's pages are offset by)
    ins["swa_pages"] = int(swa_pages)
    pools["pool:unified_kv"] = pool.get_unified_kv(attn.layer_id)
    pools["pool:unified_kv_rope"] = pool.get_unified_kv_rope(attn.layer_id)
    pools["pool:attn_state"] = attn.compressor.get_state_pool(
        backend
    ).kv_score_buffer.kv_score
    if attn.indexer is not None:
        write = getattr(md, "fp4_k_write_metadata", None)
        k_pos, k_slot = getattr(write, "positions", None), getattr(write, "slots", None)
        if not (
            _rows_of(k_pos, rows, None, torch.int64)
            and _rows_of(k_slot, rows, None, torch.int64)
            and k_pos.numel() == rows == k_slot.numel()
        ):
            return None, None, "no index-K write slots"
        ins.update({"idx.k_pos": k_pos, "idx.k_slot": k_slot})
        layer_id = getattr(attn.indexer, "layer_id", attn.layer_id)
        pools["pool:indexer_state"] = attn.indexer.compressor.get_state_pool(
            backend
        ).kv_score_buffer.kv_score
        pools["pool:index_k_payload"] = pool.get_index_k_fp4_payload_buffer(layer_id)
        pools["pool:index_k_scale"] = pool.get_index_k_fp4_scale_buffer(layer_id)
    return ins, pools, None


# -- the layer's forward -------------------------------------------------------------


class _Captured:
    """The fused decode's output as ``_project_wo_a`` was handed it, on its way out of
    SGLang's attention to a span that starts at wo_a."""

    __slots__ = ("xq", "xs", "kwargs")

    def __init__(self, o, kwargs):
        self.xq, self.xs = o[0], o[1]
        self.kwargs = kwargs


class _Given:
    """A projection SGLang is about to make, already made by a span: the given
    result for the call it was made for, SGLang's own method for any other."""

    def __init__(self, result, sglang: Callable, accept: Callable):
        self.result, self.sglang, self.accept = result, sglang, accept

    def __call__(self, *args, **kwargs):
        if self.accept(*args, **kwargs):
            return self.result
        return self.sglang(*args, **kwargs)


@dataclass
class LayerStats:
    """One batch's span launches since startup (eager and capture only: a replayed
    graph runs no Python)."""

    launches: dict = field(default_factory=dict)  # preset -> launches
    declined: dict = field(default_factory=dict)  # reason -> calls
    said: set = field(default_factory=set)  # the reasons logged: (what, reason)
    agreed: dict = field(default_factory=dict)  # layer -> verdict (True / False)
    checks: dict = field(
        default_factory=dict
    )  # the every-call check: (layer, agrees) -> calls
    # why a post launch of a pair ran without the next layer's pre -> launches;
    # layer -> the pair's verdict; every-call check: (layer, the pair agrees) -> calls
    unpaired: dict = field(default_factory=dict)
    paired: dict = field(default_factory=dict)
    pair_checks: dict = field(default_factory=dict)

    def count(self, table: dict, key) -> None:
        table[key] = table.get(key, 0) + 1


class Step:
    """One routed step in flight: what a post launch hands the next layer, and what a
    layer armed on a shared object (the backend) and the step's end takes off."""

    def __init__(self):
        # layer -> (the 4-tuple it was handed, its pre's outputs)
        self.next_pre: dict = {}
        # the step's span launches in order: (layer, the launch's kernel by name)
        self.trail: list = []
        self.cleanups: list = []

    def end(self) -> None:
        while self.cleanups:
            self.cleanups.pop()()
        self.next_pre.clear()
        self.trail.clear()


@dataclass
class Pair:
    """A layer's post launch that runs the next layer's pre: its host and handle, and
    the next layer's forward (whose own pre launch is the one it stands in for)."""

    host: object
    handle: object
    next: object  # the next layer's LayerForward at this batch


def _agree(ok: bool, group) -> bool:
    """Every rank's verdict: the minimum over the TP group (CPU), ``ok`` alone without
    a process group."""
    import torch.distributed as dist

    if group is None or not dist.is_available() or not dist.is_initialized():
        return ok
    t = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def launched(host) -> str:
    """What a launch of ``host`` is, by name: its kernel's (span_host.SpanHost.built:
    the plan's, the sources' and the key's digest -- one name a key on every rank),
    else its key."""
    name = getattr(getattr(host, "built", None), "name", None)
    return str(name) if name else repr(getattr(host, "key", host))


def launches_digest(trail) -> list:
    """A step's span launches -- (layer, kernel) in order -- as four 32-bit words of
    their SHA-256."""
    import hashlib

    text = "\n".join(f"{layer} {name}" for layer, name in trail)
    h = hashlib.sha256(text.encode()).digest()
    return [int.from_bytes(h[k : k + 4], "little") for k in range(0, 16, 4)]


def _same_on_every_rank(words: list, group) -> bool:
    """Whether every rank of ``group`` holds the same ``words`` (ints in [0, 2**32)):
    one CPU all-reduce of the minimum over (w, -w) -- each word's least and greatest
    over the ranks are one value. True without a process group."""
    import torch.distributed as dist

    if group is None or not dist.is_available() or not dist.is_initialized():
        return True
    n = len(words)
    t = torch.tensor(list(words) + [-w for w in words], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return all(int(t[k]) == -int(t[k + n]) for k in range(n))


def check_same_launches(step: Step, batch: int, group) -> None:
    """Every rank's step made the same span launches, layer by layer: a CPU
    collective of the launches' digest at the end of a step of a batch that has pairs
    -- a captured step (nothing has run yet: a graph whose launches differ between the
    ranks is not captured) and an eager one. The launches pair across the ranks by
    their count alone: ranks on different kernels of one family, or one on the launch
    with the next layer's pre and one on the plain post, would sum each other's rows.
    The glue's decisions read what every rank shares; this holds them to it. A step
    whose launches differ fails on every rank (the collective's answer is one)."""
    if _same_on_every_rank(launches_digest(step.trail), group):
        return
    how = "captured in a graph" if _capturing() else "eager"
    said = (
        f"monokernel {NAME}: the ranks did not make the same span launches in a step "
        f"of {batch} x {TOKENS} rows ({how}; this rank: {len(step.trail)} launches, "
        f"the last {step.trail[-1] if step.trail else None}): the step fails on every "
        "rank"
    )
    logger.error("%s", said)
    raise RuntimeError(said)


def _row_closeness(a, b):
    """Per row (dim 0): cosine and relative error of ``a`` against ``b`` (two all-zero
    rows: equal)."""
    x = a.detach().double().reshape(a.shape[0], -1)
    y = b.detach().double().reshape(b.shape[0], -1)
    nx, ny = x.norm(dim=1), y.norm(dim=1)
    both0 = (nx == 0) & (ny == 0)
    cos = (x * y).sum(1) / (nx * ny).clamp_min(1e-300)
    rel = (x - y).norm(dim=1) / ny.clamp_min(1e-300)
    cos = torch.where(both0, torch.ones_like(cos), cos)
    rel = torch.where(both0, torch.zeros_like(rel), rel)
    return cos, rel


def compare(
    mine,
    ref,
    bounds=CHECK_BOUNDS,
    names=("ffn_out", "residual", "post", "comb"),
    routed=(),
) -> list[str]:
    """The first-step check of a 4-tuple: [] where every tensor is within bounds
    (``post`` / ``comb`` by the largest difference, the rest by cosine and relative
    error; a name in ``routed`` row by row: ``ROUTED_ROW_COS``, ``ROUTED_ROWS_STRICT``).
    A tensor with a value that is not finite, the launches' (``mine``) or SGLang's
    (``ref``), is out of bounds, and the line names the side."""
    bad = []
    for name, a, b in zip(names, mine, ref):
        if a is None or b is None:
            if (a is None) != (b is None):
                bad.append(f"{name}: one side is None")
            continue
        if a.shape != b.shape:
            bad.append(f"{name}: shape {tuple(a.shape)} against {tuple(b.shape)}")
            continue
        x, y = a.detach().double().flatten(), b.detach().double().flatten()
        # before any measure: no comparison with a NaN is true, so a NaN on either side
        # would pass every bound below, and an infinite reference makes the cosine and
        # the relative error NaN
        sides = [
            side
            for side, t in (("the launches'", x), ("SGLang's", y))
            if not torch.isfinite(t).all()
        ]
        if sides:
            bad.append(f"{name}: {' and '.join(sides)} values are not finite")
            continue
        if name.endswith(("post", "comb")):
            err = (x - y).abs().max().item() if x.numel() else 0.0
            if err > bounds["abs_post_comb"]:
                bad.append(f"{name}: max abs {err:.3g}")
            continue
        denom = y.norm().item()
        if denom == 0.0 and x.norm().item() == 0.0:
            # two all-zero tensors (a graph capture's warmup rows) are equal: their
            # cosine is not defined
            continue
        if name in routed and a.dim() >= 1 and a.shape[0] > 1:
            rcos, rrel = _row_closeness(a, b)
            strict = int(((rcos >= bounds["cos"]) & (rrel <= bounds["rel"])).sum())
            need = math.ceil(ROUTED_ROWS_STRICT * a.shape[0])
            if bool((rcos < ROUTED_ROW_COS).any()) or strict < need:
                bad.append(
                    f"{name}: rows within bounds {strict}/{a.shape[0]} (need {need}), "
                    f"worst row cos {rcos.min().item():.6f} rel {rrel.max().item():.4f}"
                )
            continue
        rel = (x - y).norm().item() / denom if denom else (x - y).norm().item()
        cos = (x @ y).item() / ((x.norm() * y.norm()).item() or 1.0)
        if cos < bounds["cos"] or rel > bounds["rel"]:
            bad.append(f"{name}: cos {cos:.6f} rel {rel:.4f}")
    return bad


def streams_out(tup):
    """The residual streams a layer's 4-tuple stands for, in float64: SGLang's deferred
    hc_post, ``R'[i] = post[i] * x + sum_j comb[j][i] * R[j]`` (the next layer's
    boundary applies it; the spec's ``layer.x_out``). None for a tuple that is not
    the four tensors of those shapes."""
    if len(tup) != 4 or not all(isinstance(t, torch.Tensor) for t in tup):
        return None
    x, residual, post, comb = (t.detach().double() for t in tup)
    if x.dim() != 2 or post.dim() != 2:
        return None
    rows, mult = post.shape
    if (
        tuple(residual.shape) != (rows, mult, x.shape[1])
        or x.shape[0] != rows
        or tuple(comb.shape) != (rows, mult, mult)
    ):
        return None
    return post.unsqueeze(-1) * x.unsqueeze(1) + (
        comb.unsqueeze(-1) * residual.unsqueeze(2)
    ).sum(dim=1)


NOT_COMPARED = "all zero on both sides: not compared"


def _closeness_of(name: str, a, b, rows_from: int = 2) -> str:
    """``a`` against ``b``: cosine, relative error and, of ``rows_from`` rows or more,
    the rows outside the first-step bounds. Two all-zero tensors (a graph capture's
    warm-up rows) hold no value to compare: said so, with no number."""
    x, y = a.detach().double().flatten(), b.detach().double().flatten()
    denom = y.norm().item()
    if denom == 0.0 and x.norm().item() == 0.0:
        return f"{name} {NOT_COMPARED}"
    rel = (x - y).norm().item() / denom if denom else (x - y).norm().item()
    cos = (x @ y).item() / ((x.norm() * y.norm()).item() or 1.0) if denom else 1.0
    text = f"{name} cos {cos:.6f} rel {rel:.4f}"
    if a.dim() >= 1 and a.shape[0] >= rows_from:
        rcos, rrel = _row_closeness(a, b)
        off = int(((rcos < CHECK_BOUNDS["cos"]) | (rrel > CHECK_BOUNDS["rel"])).sum())
        text += f" rows off {off}/{a.shape[0]}"
    return text


def closeness(mine, ref, names=("ffn_out", "residual", "post", "comb")) -> str:
    """What the first-step check measured, for the log: each tensor's cosine / relative
    error (and the rows outside the bounds) or largest difference, then the same of the
    residual streams the two 4-tuples stand for (``x_out``: the spec's numerics). A
    tensor that is all zero on both sides was not compared (``compare`` skips it), and
    the line says that instead of a closeness; a step whose MoE output and residual
    are both so is a graph capture's warm-up, said first."""
    out = []
    for name, a, b in zip(names, mine, ref):
        if (
            not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor))
            or a.shape != b.shape
        ):
            continue
        if name.endswith(("post", "comb")):
            x, y = a.detach().double().flatten(), b.detach().double().flatten()
            err = (x - y).abs().max().item() if x.numel() else 0.0
            out.append(f"{name} max abs {err:.2g}")
            continue
        out.append(_closeness_of(name, a, b))
    x, y = streams_out(tuple(mine)), streams_out(tuple(ref))
    if x is not None and y is not None and x.shape == y.shape:
        out.append(_closeness_of("x_out", x, y))
    said = "; ".join(out)
    if sum(item.endswith(NOT_COMPARED) for item in out[:2]) == 2:
        said = (
            "an all-zero step (a graph capture's warm-up): the values were not "
            "compared -- shapes, plans, finiteness and the launches' guard words were; "
            + said
        )
    return said


def same_picks(mine, theirs):
    """Per row of a step, whether two routers picked the same experts (``mine``,
    ``theirs``: a row of expert ids a row, in any order). A str where the two cannot
    be held against each other: why."""
    if not isinstance(mine, torch.Tensor):
        return "the launch gave no picks"
    if not isinstance(theirs, torch.Tensor):
        return "SGLang's experts were handed no picks"
    if mine.dim() != 2 or mine.shape != theirs.shape:
        return f"picks of {tuple(mine.shape)} against {tuple(theirs.shape)}"
    a = mine.detach().to(torch.int64).sort(dim=1).values
    b = theirs.detach().to(device=a.device, dtype=torch.int64).sort(dim=1).values
    return (a == b).all(dim=1)


def _each_row(name: str, a, b) -> str:
    """``a`` against ``b`` row by row, for the every-call check's log: every row's
    cosine, then every row's relative error, in the step's order of rows."""
    cos, rel = _row_closeness(a, b)
    return (
        f"{name}_rows cos "
        + ",".join(f"{v:.6f}" for v in cos.tolist())
        + " rel "
        + ",".join(f"{v:.4f}" for v in rel.tolist())
    )


def by_route(mine, ref, same) -> str:
    """For the every-call check's log: the rows whose experts the launch's router and
    SGLang's picked differently (``same``: ``same_picks`` of the two), then the MoE's
    output and the residual streams (``x_out``) on the rows the two routed alike and
    on the rows they did not, each as ``closeness`` says a tensor. Then which rows
    those are on this rank (``rows routed differently 1,4``, or ``none``) and the two
    tensors row by row (``ffn_out_rows``, ``x_out_rows``): the tensors are summed over
    the ranks, a rank's routers are its own, so the rows no rank names are the rows
    every rank routed alike, and their figures are here. Where the picks of both were
    not seen, that and why."""
    if isinstance(same, str):
        return f"route not seen ({same})"
    rows = int(same.numel())
    if not isinstance(mine[0], torch.Tensor) or mine[0].shape[0] != rows:
        return "route not seen (the picks are not the step's rows)"
    out = [f"route rows differ {rows - int(same.sum())}/{rows}"]
    held = [("ffn_out", mine[0], ref[0])]
    x, y = streams_out(tuple(mine)), streams_out(tuple(ref))
    if x is not None and y is not None and x.shape == y.shape:
        held.append(("x_out", x, y))
    held = [(name, a, b) for name, a, b in held if a.shape == b.shape]
    same = same.to(mine[0].device)
    for kind, rows_of in (("same_route", same), ("other_route", ~same)):
        if not bool(rows_of.any()):
            continue
        for name, a, b in held:
            out.append(_closeness_of(f"{name}_{kind}", a[rows_of], b[rows_of], 1))
    other = (~same).nonzero().flatten().tolist()
    out.append("rows routed differently " + (",".join(map(str, other)) or "none"))
    out += [_each_row(name, a, b) for name, a, b in held]
    return "; ".join(out)


# beside the two roundings, in a row's own bound on its route's gap
ROUTE_SLACK = 1e-4


def _bf16_step(v):
    """The bf16 step at each value of ``v`` (float64): 2^(floor(log2 |v|) - 7); 0 at 0."""
    a = v.abs()
    e = torch.floor(torch.log2(a.clamp_min(1e-300)))
    return torch.where(a > 0, torch.pow(2.0, e - 7), torch.zeros_like(a))


def route_gaps(x, gate, picks):
    """A route held to SGLang's rule in float64 on the router's own rows. ``x``: the
    rows a router read; ``gate``: the MoE's gate (``weight``, and
    ``e_score_correction_bias`` where it has one); ``picks``: a row of expert ids a
    row, the routed picks and then the shared expert's slot (the id past the gate's
    experts). Every expert's choice is ``sqrt(softplus(x . weight^T))`` plus the bias.
    Per row:

      gap    the best choice among the routed experts the picks leave out, less the
             worst among those they take. At most 0 where the picks are the best; a
             router that ranks by scores each within eps of these picks a set whose
             gap is at most 2 eps, and one that drops a row's best expert does not.
      bound  what the launch's arithmetic can move the two scores at that cut by:
             eps(l_p) + eps(l_q) + ROUTE_SLACK, with l the exact logits of the worst
             pick and of the best expert left out, and eps(l) half a bf16 step of l
             times the slope of sqrt(softplus) at l (the launch rounds a logit to bf16
             once).

    And what is wrong with the picks (None: every row has its routed picks, each
    another expert, and the shared expert's slot last). ValueError where the three do
    not go together."""
    weight = getattr(gate, "weight", None)
    if not isinstance(x, torch.Tensor):
        raise ValueError("no rows")
    if not isinstance(weight, torch.Tensor):
        raise ValueError("no gate weight")
    if not isinstance(picks, torch.Tensor):
        raise ValueError("no picks")
    if (
        x.dim() != 2
        or weight.dim() != 2
        or picks.dim() != 2
        or picks.shape[0] != x.shape[0]
        or weight.shape[1] != x.shape[1]
        or picks.shape[1] < 2
    ):
        raise ValueError(
            f"rows of {tuple(x.shape)}, picks of {tuple(picks.shape)}, a gate of "
            f"{tuple(weight.shape)}"
        )
    softplus = torch.nn.functional.softplus
    logits = x.detach().double() @ weight.detach().to(x.device).double().T
    choice = softplus(logits).sqrt()
    bias = getattr(gate, "e_score_correction_bias", None)
    if isinstance(bias, torch.Tensor):
        choice = choice + bias.detach().to(x.device).double()
    experts = choice.shape[1]
    ids = picks.detach().to(device=choice.device, dtype=torch.int64)
    routed = (ids >= 0) & (ids < experts)
    every = torch.arange(experts, device=choice.device)
    taken = ((ids.unsqueeze(2) == every) & routed.unsqueeze(2)).any(dim=1)
    far = torch.full_like(choice, float("inf"))
    worst_in, p = torch.where(taken, choice, far).min(dim=1)
    best_out, q = torch.where(taken, -far, choice).max(dim=1)

    def eps(at):
        logit = logits.gather(1, at.unsqueeze(1)).squeeze(1)
        slope = torch.sigmoid(logit) / (2 * softplus(logit).sqrt().clamp_min(1e-300))
        return 0.5 * _bf16_step(logit) * slope

    k = ids.shape[1] - 1
    ok = routed[:, :k].all(dim=1) & (taken.sum(dim=1) == k) & (ids[:, k] == experts)
    wrong = None
    if not bool(ok.all()):
        rows = ",".join(str(i) for i in (~ok).nonzero().flatten().tolist())
        wrong = (
            f"rows {rows}: not {k} different routed experts and then the shared "
            "expert's slot"
        )
    return best_out - worst_in, eps(p) + eps(q) + ROUTE_SLACK, wrong


def by_gap(moe, x_ours, picks_ours, x_ref, picks_ref) -> str:
    """For the every-call check's log, of a layer its gate routes: each row's route
    held to SGLang's rule (``route_gaps``) -- the launch's picks on the rows its own
    router read (``ours``), this rank's SGLang picks on the rows SGLang's gate read
    (``ref``), and the launch's row's own bound -- then whether the launch's picks
    are a row's routed picks and the shared expert's slot. A layer routed by the
    token id has no scores; where a side's rows or picks were not seen, that and
    why."""
    if getattr(moe, "is_hash", False):
        return "route_gap_rows none (a layer routed by the token id)"
    gate = getattr(moe, "gate", None)
    try:
        gap, bound, wrong = route_gaps(x_ours, gate, picks_ours)
    except ValueError as e:
        return f"route_gap_rows not seen (the launch: {e})"
    try:
        ref_gap, _, _ = route_gaps(x_ref, gate, picks_ref)
    except ValueError as e:
        return f"route_gap_rows not seen (SGLang: {e})"

    def each(t):
        return ",".join(f"{v:.5f}" for v in t.tolist())

    return (
        f"route_gap_rows ours {each(gap)} ref {each(ref_gap)} bound {each(bound)}; "
        "route_picks ours " + ("ok" if wrong is None else wrong)
    )


def _raw(t):
    """A tensor's bytes (whatever its dtype: FP8 codes, bf16, the plans' u8)."""
    return t.detach().contiguous().view(torch.uint8)


def differs(names, mine: dict, ref: dict) -> list[str]:
    """The tensors of ``mine`` that are not ``ref``'s bit for bit (a pair's check: the
    post launch that runs the next layer's pre against the two launches it stands in
    for); [] where every one is."""
    bad = []
    for name in names:
        a, b = mine.get(name), ref.get(name)
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            bad.append(f"{name}: one side gave none")
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            bad.append(
                f"{name}: {tuple(a.shape)} {a.dtype} against {tuple(b.shape)} {b.dtype}"
            )
            continue
        x, y = _raw(a).reshape(-1), _raw(b).reshape(-1)
        off = x != y
        n = int(off.sum())
        if n:
            first = int(off.to(torch.uint8).argmax())
            row = max(x.numel() // a.shape[0], 1) if a.dim() else 1
            bad.append(
                f"{name}: {n} of {x.numel()} bytes differ, the first at byte {first}"
                f" (row {first // row}, byte {first % row} of its {row})"
            )
    return bad


# The byte the output buffers of a pair's check hold before each of its launches
SAME_START = 0xA5


def same_start(*handles) -> int:
    """Fill the output buffers of ``handles`` (span_host.Handle.outs) with one byte; the
    buffers filled. The launches a pair's check holds against each other write two sets
    of buffers, each allocated uninitialized: a byte no launch writes (the pad of a
    packed FP8 row: 50 of each 512 B of q_out) would be what each allocation happened
    to hold. After this it is the same byte on both sides -- and an output a launch
    should have written and did not is that byte, not the last step's value."""
    filled = 0
    for h in handles:
        for t in (getattr(h, "outs", None) or {}).values():
            if isinstance(t, torch.Tensor) and t.is_contiguous() and t.numel():
                t.view(torch.uint8).fill_(SAME_START)
                filled += 1
    return filled


def pool_row_index(ins: dict, pools: dict, ratio: int, rows: int) -> dict:
    """pool name -> (the pool as rows along dim 0, the rows a pre launch of this step
    writes there from one of the step's rows, the rows two or more of them write), by
    the step's plans and slots as ``step_inputs`` gives them: the unified KV pool's
    rows at the SWA ring's slots (each row of the step writes its own) and at the
    compressed slots of the rows that end a block (the compress plan ``plan_c``: 4 i32
    an entry -- seq, ragged_id | block_len << 16, two pages; seq == -1 ends none --,
    the row written is ``out_loc[ragged_id]``); the compress state rows of the write
    plan (``plan_w``: u32 ragged_id, i32 write_loc an entry; ragged_id == -1 is
    padding); a CSA layer's index-K pages of the slots written (a slot < 0: none).

    A row that two of the step's rows write holds whichever write landed last: it is
    not a row to hold two launches against each other on. A served step has none (one
    row ends a block; ring rows, state rows and index-K slots are a row's each). A
    graph capture's warmup step does: on its made-up lengths every row "ends a block"
    at one and the same compressed slot (SGLang's metadata kernel: the slot is the
    row's cache location // ratio, and the capture's locations are all 0), and what a
    CSA layer's rows put there differs with their positions (RoPE of an all-zero
    vector: the sign of a zero)."""
    out = {}

    def at(pool, index):
        row, n = torch.unique(
            index[(index >= 0) & (index < pool.shape[0])], return_counts=True
        )
        return pool, row[n == 1], row[n > 1]

    plan_c = ins[f"plan_c.c{ratio}"][:rows].contiguous().view(torch.int32)
    plan_c = plan_c.reshape(-1, 4)
    ends = (plan_c[:, 1] & 0xFFFF).long()[plan_c[:, 0] != -1]
    slot = ins[f"out_loc.c{ratio}"].reshape(-1).long()
    loc = torch.cat(
        [ins["swa_loc"].reshape(-1)[:rows].long(), slot[ends[ends < slot.numel()]]]
    )
    for name in ("pool:unified_kv", "pool:unified_kv_rope"):
        out[name] = at(pools[name], loc)
    plan_w = ins[f"plan_w.c{ratio}"][:rows].contiguous().view(torch.int32)
    plan_w = plan_w.reshape(-1, 2)
    write_loc = plan_w[:, 1].long()[plan_w[:, 0] != -1]
    for name in ("pool:attn_state", "pool:indexer_state"):
        state = pools.get(name)
        if state is not None:
            out[name] = at(state.reshape(-1, state.shape[-1]), write_loc)
    if "pool:index_k_payload" in pools:
        # (a page holds INDEX_K_BLOCK slots: a step's rows write slots of one page or
        # two; a page with a slot that two of them write is left out)
        k_slot = ins["idx.k_slot"].reshape(-1)[:rows].long()
        for name in ("pool:index_k_payload", "pool:index_k_scale"):
            pool = pools[name]
            ok = k_slot[(k_slot >= 0) & (k_slot // INDEX_K_BLOCK < pool.shape[0])]
            s, n = torch.unique(ok, return_counts=True)
            page = torch.unique(s // INDEX_K_BLOCK)
            twice = torch.unique(s[n > 1] // INDEX_K_BLOCK)
            out[name] = (pool, page[~torch.isin(page, twice)], twice)
    return out


def pool_rows(ins: dict, pools: dict, ratio: int, rows: int, shared=False) -> dict:
    """A copy of the cache rows a pre launch of this step writes, each from one of the
    step's rows (``pool_row_index``; ``shared``: those two or more of them write
    instead), as bytes: the FP8 / FP4 pools' dtypes have no gather. Taken before and
    after a launch: what it wrote; after a first and a second launch of the same pre:
    what the first one wrote where the second one writes."""
    out = {}
    for name, (pool, once, more) in pool_row_index(ins, pools, ratio, rows).items():
        raw = pool if pool.dtype == torch.uint8 else pool.view(torch.uint8)
        out[name] = raw[more if shared else once]
    return out


def idle_rows(ins: dict, pools: dict, ratio: int, rows: int) -> dict:
    """A copy of the unified pools' rows that the step's rows point at and, by its
    plans, none of them writes: the compressed slot (``out_loc``) of the rows that
    end no block. A launch that changes one on a served step wrote where the plans
    do not say."""
    out = {}
    index = pool_row_index(ins, pools, ratio, rows)
    slot = ins[f"out_loc.c{ratio}"].reshape(-1)[:rows].long()
    for name in ("pool:unified_kv", "pool:unified_kv_rope"):
        pool, once, more = index[name]
        idle = torch.unique(slot[(slot >= 0) & (slot < pool.shape[0])])
        idle = idle[~torch.isin(idle, torch.cat([once, more]))]
        raw = pool if pool.dtype == torch.uint8 else pool.view(torch.uint8)
        out[name] = raw[idle]
    return out


def rows_apart(a: dict, b: dict) -> tuple:
    """(the rows of two ``pool_rows``, those whose bytes differ, whether every byte
    that differs is 0x00 against 0x80 -- the sign of a zero, in a pool of bf16, f32 or
    FP8 values)."""
    rows = apart = 0
    signs = True
    for name, x in a.items():
        y = b[name]
        rows += x.shape[0]
        if not x.shape[0]:
            continue
        x, y = _raw(x).reshape(x.shape[0], -1), _raw(y).reshape(y.shape[0], -1)
        off = x != y
        apart += int(off.any(dim=1).sum())
        p, q = x[off], y[off]
        signs = signs and bool((((p ^ q) == 0x80) & ((p & 0x7F) == 0)).all())
    return rows, apart, signs


def _all_zero(t) -> bool:
    """Whether a step's rows are a graph capture's warmup rows: all zero."""
    return isinstance(t, torch.Tensor) and not bool(torch.count_nonzero(t))


def made_up_step(ins: dict, ratio: int, rows: int) -> bool:
    """Whether the step's compress plan is no served step's: more of its rows end a
    block than a request's consecutive positions can (a graph capture's warmup: every
    row does)."""
    plan_c = ins[f"plan_c.c{ratio}"][:rows].contiguous().view(torch.int32)
    ends = int((plan_c.reshape(-1, 4)[:, 0] != -1).sum())
    return ends > max(rows // TOKENS, 1) * ((TOKENS - 1) // ratio + 1)


def rows_changed(before: dict, after: dict) -> tuple:
    """(the rows two ``pool_rows`` of one step read, those whose bytes differ): what a
    launch between them wrote there. None changed: a comparison of those rows after
    the launch holds nothing (a step whose rows are what the pools already had: the
    all-zero rows of a graph capture's warmup on fresh pools)."""
    rows = changed = 0
    for name, a in before.items():
        b = after[name]
        rows += a.shape[0]
        if a.shape[0]:
            x, y = _raw(a).reshape(a.shape[0], -1), _raw(b).reshape(b.shape[0], -1)
            changed += int((x != y).any(dim=1).sum())
    return rows, changed


class LayerForward:
    """One layer's ``forward`` at one step shape: its pre and post launches, SGLang's
    indexer and sparse attention between them, and the layer's own forward for any
    call the launches were not built for."""

    def __init__(
        self,
        *,
        layer,
        layer_id: int,
        batch: int,
        hosts: dict,  # preset -> span host
        handles: dict,  # preset -> handle
        calls,  # layer_state.Calls
        stats: LayerStats,
        step: Step,
        check: str = "first",
        group=None,
    ):
        self.layer, self.layer_id, self.batch = layer, layer_id, batch
        self.rows = batch * TOKENS
        self.hosts, self.handles = hosts, handles
        self.calls, self.stats, self.step = calls, stats, step
        self.check, self.group = check, group
        # the layer's own forward, bound before any switch
        self.sglang_forward = type(layer).forward.__get__(layer)
        self.attn = layer.self_attn
        self.verdict = None
        self._ran = False  # whether the last _run made a launch
        # (``build`` sets the pair once the next layer's forward is made) the post
        # launch that runs the next layer's pre; its verdict, apart from the layer's
        self.pair: Pair | None = None
        self.pair_verdict = None
        self._checking = False  # inside the first-step check's own launches
        self._pair_bad = (
            None  # the last check of the pair on this rank ([]: bit for bit)
        )
        self._pair_split = None  # the plain post launch's 4-tuple of that check
        # what it held: post outputs, pre outputs, cache rows, rows the launch changed;
        # the rows left out (two or more of the step's rows write them), those of them
        # the check's two launches left different, whether in the sign of zeros alone
        self._pair_held = (0, 0, 0, 0, 0, 0, True)
        self._raced = False  # (logged once) a step that is no warmup wrote a row twice
        self._strayed = False  # (logged once) ... or a row its plans do not write
        self._pair_skipped = None  # why the last post launch ran without the pre
        self._differ_logged = (
            False  # the ranks' decisions on the pair differed (logged once)
        )
        # (logged once) with its verdict, this rank declined a call it could not read
        self._unread_logged = False
        # (logged once) ... or could not read whether its post launch runs the next
        # layer's pre, at a step where no vote is made on it
        self._pair_unread_logged = False
        self._pool_why = (
            _NONE  # why the server's KV pool keeps the pair off (asked once)
        )
        self._carried = None  # the next layer's pre the last post launch ran
        self._picks = None  # the plain post launch's router's picks, inside a check
        # ... the rows that router read, and the rows SGLang's experts were handed
        self._route_x, self._ref_x = None, None
        # inside a check: whether this rank made the pair's collective before its post
        # launch (``_post``)
        self._pair_asked = False

    # the call -----------------------------------------------------------------------
    def __call__(
        self,
        positions,
        hidden_states,
        input_ids,
        forward_batch,
        input_ids_global,
        prev_residual=None,
        prev_post=None,
        prev_comb=None,
    ):
        args = (
            positions,
            hidden_states,
            input_ids,
            forward_batch,
            input_ids_global,
            prev_residual,
            prev_post,
            prev_comb,
        )
        capturing = _capturing()
        if (
            not capturing
            and self.verdict is not False
            and (self.check == "every" or self.verdict is None)
        ):
            # The first-step check (under the check hook: every eager call's). Which
            # calls it takes depends on what the ranks agreed alone -- the verdict --
            # and on what they share: what a rank reads of the call, its conditions
            # and the step's inputs, is said in the check's first collective. (Never
            # inside a graph capture: the check syncs the device -- the family's epoch
            # words, the comparison -- which a capturing stream does not allow.)
            return self._checked(args)
        # A layer with its verdict, and a graph capture: each rank reads the call by
        # itself, which is the same answer where the ranks read what they share. A
        # rank alone in its answer makes other launches than the rest. On an eager
        # step no collective is made for the layer: the launches that wait for that
        # rank stop their ranks at the sums' deadline. In a capture nothing runs, and
        # one collective is made: the question before a paired layer's post launch
        # (``_post``). A rank that leaves such a layer before that launch -- a
        # reason, a read that raised, an attention that keeps its own wo_a, a launch
        # that failed -- makes it all the same, with "not here": every rank makes the
        # step's collectives in one order, and the step's end then finds that the
        # ranks' launches differ and fails the capture on every rank
        owed = capturing and bool(self.verdict) and self.pair is not None
        self._pair_asked = False
        try:
            why = self.why_not(*args)
            if why is not None and self.verdict:
                self._declined_alone(why)
            if why is None and self.verdict is None:
                why = "no first-step verdict yet (a capture)"
            if why is None and self.verdict is False:
                why = "the first-step check disagreed"
            if why is not None:
                self._decline(why)
                self._drop_handed()
                return self.sglang_forward(*args)
            return self._run(*args)
        finally:
            if owed and not self._pair_asked:
                self._pair_asked = True
                _agree_each([False, True], self.group)

    def _first(self, what: str, why: str) -> bool:
        """Whether ``why`` has not been said on this rank yet, of any layer of the
        step shape (and room is left to say it)."""
        said = self.stats.said
        if (what, why) in said or len(said) >= REASONS_SAID:
            return False
        said.add((what, why))
        return True

    def _decline(self, why: str) -> None:
        """This call runs the layer's own forward for ``why``: counted, and said at this
        rank's first call of any layer that is declined for it -- no call leaves the
        launches without a line. A reason of ``BY_DESIGN`` is a call the launches are
        not built for; any other is one they are built for and did not take."""
        self.stats.count(self.stats.declined, why)
        if not self._first("declined", why):
            return
        if why in BY_DESIGN:
            logger.info(
                "monokernel %s: layer %d, %d x %d rows: a call the launches are not "
                "built for runs the layer's own forward (%s); said at this rank's first "
                "such call",
                NAME,
                self.layer_id,
                self.batch,
                TOKENS,
                why,
            )
        else:
            logger.warning(
                "monokernel %s: layer %d, %d x %d rows: the launches did not take a "
                "call, and the layer's own forward ran for it (%s); said at this rank's "
                "first such call, each one is counted",
                NAME,
                self.layer_id,
                self.batch,
                TOKENS,
                why,
            )

    def _unpair(self, why: str) -> None:
        """A post launch runs without the next layer's pre for ``why`` (the plain post
        launch; that layer makes its own pre): counted, and said at this rank's first
        such launch of any layer."""
        self.stats.count(self.stats.unpaired, why)
        if self._first("unpaired", why):
            logger.warning(
                "monokernel %s: layer %d, %d x %d rows: a post launch ran without the "
                "next layer's pre (%s); said at this rank's first such launch, each one "
                "is counted",
                NAME,
                self.layer_id,
                self.batch,
                TOKENS,
                why,
            )

    def _declined_alone(self, why: str) -> None:
        """A layer with its verdict declines a call for ``why``, by itself: no vote
        tells the other ranks. A reason the ranks share is a count alone. A read that
        raised (``UNREAD``) may be this rank's alone, and then the other ranks'
        launches wait for it: said once a layer, at WARNING, with the reason."""
        if why.startswith(UNREAD) and not self._unread_logged:
            self._unread_logged = True
            logger.warning(
                "monokernel %s: layer %d, %d x %d rows: this rank could not read a "
                "call (%s) and runs the layer's own forward for it, without a vote (a "
                "layer with its verdict makes none): where the other ranks read the "
                "call, their launches wait for this rank and stop the server at "
                "their deadline",
                NAME,
                self.layer_id,
                self.batch,
                TOKENS,
                why,
            )

    def _drop_handed(self) -> None:
        """This call runs the layer's own forward: what the previous layer's launch
        handed it is not taken (the forward makes the boundary, and writes the pre's
        cache rows again: the same rows, COMPRESS_WINDOW)."""
        if self.step.next_pre.pop(self.layer_id, None) is not None:
            self._unpair(NOT_TAKEN)

    def why_not(self, *call, handed=False) -> str | None:
        """None where the layer's launches take this call (the layer forward's eight
        arguments), else why not. ``handed``: the previous layer's question before its
        post launch -- would this layer take this step on that launch's own outputs;
        what the call's hidden states and previous post are is then not asked (they
        will be that launch's). A condition that raises while it is read (an accessor
        of SGLang's) does not pass: it is a reason, and no step fails for it."""
        try:
            return self._conditions(*call, handed=handed)
        except Exception as e:  # noqa: BLE001 (it does not pass)
            return f"{UNREAD[0]}{type(e).__name__}: {e}"[:300]

    def _conditions(
        self,
        positions,
        hidden_states,
        input_ids,
        forward_batch,
        input_ids_global,
        prev_residual,
        prev_post,
        prev_comb,
        handed=False,
    ) -> str | None:
        layer, attn, rows = self.layer, self.attn, self.rows
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not mode.is_target_verify():
            return "not a target verify step"
        if self._family_off() is not None:
            # a check failed on some rank (launch counts or guard words): no rank
            # launches the family again (span_host.SpanHost.verify)
            return "a span family is off"
        if not (
            isinstance(positions, torch.Tensor)
            and positions.dtype == torch.int64
            and positions.numel() == rows
            and positions.is_contiguous()
        ):
            return "positions not the step's rows"
        if not getattr(layer, "use_fused_mhc_post_pre", False):
            return "the layer does not defer its mHC post"
        if getattr(layer, "hc_pre_from_prev_sublayer", False):
            return "the layer's mHC hands its pre on (V4.1's scheme)"
        if not handed:
            if prev_residual is None:
                # the first layer's launch is built for it (SpanKey.first); any
                # other layer without its predecessor's post is not this call
                if self.layer_id != 0:
                    return "no previous layer's post"
            elif not all(
                isinstance(t, torch.Tensor) and t.shape[0] == rows
                for t in (prev_residual, prev_post, prev_comb)
            ):
                return "the previous layer's post is not the step's rows"
            if not (
                isinstance(hidden_states, torch.Tensor)
                and hidden_states.shape[0] == rows
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_contiguous()
            ):
                return "hidden states not the step's bf16 rows"
        if getattr(layer.mlp, "is_hash", False) and input_ids_global is None:
            return "a hash-routed layer without the rows' token ids"
        moe_padded = getattr(forward_batch, "moe_num_token_non_padded", None)
        if callable(moe_padded) and moe_padded() is not None:
            return "padded rows"
        backend = self.calls.attn_backend()
        md = getattr(backend, "forward_metadata", None)
        real = getattr(md, "real_num_tokens", None)
        if real is not None and rows > real:
            return "padded rows"
        if self.calls.is_cp_active(forward_batch):
            return "a context-parallel step"
        e8m0 = getattr(attn, "_q_lora_quant_e8m0", None)
        if callable(e8m0) and e8m0(with_indexer=True):
            return "the q LoRA quant is e8m0"
        if (self.calls.skips_reduce is not None and self.calls.skips_reduce()) or (
            self.calls.sp_active is not None and self.calls.sp_active()
        ):
            return "the step skips or scatters the all-reduce"
        return None

    def _inputs(self, forward_batch) -> tuple:
        """(the attention backend, the step's inputs, the layer's pools, None), or in
        the last place why this rank has no plan for the step's launches: the inputs'
        own reason (``step_inputs``), or what an accessor of SGLang's raised while
        they were read -- a reason too, and no failed step."""
        try:
            backend = self.calls.attn_backend()
            ins, pools, why = step_inputs(self.attn, backend, forward_batch, self.rows)
        except Exception as e:  # noqa: BLE001 (inputs that cannot be read: no plan)
            reason = f"{UNREAD[1]}{type(e).__name__}: {e}"[:300]
            return None, None, None, reason
        return backend, ins, pools, why

    def _plan(self, args) -> tuple:
        """(None, the step's inputs) where this rank has a plan for the call's
        launches, else (why not, None): the call's conditions, then the step's
        inputs. Neither raises."""
        why = self.why_not(*args)
        if why is None:
            given = self._inputs(args[3])
            if given[3] is None:
                return None, given
            why = given[3]
        return why, None

    def _launch(self, preset, ins, pools):
        outs = self.hosts[preset].run(preset, self.handles[preset], ins, pools)
        self.stats.count(self.stats.launches, preset)
        self.step.trail.append((self.layer_id, launched(self.hosts[preset])))
        self._ran = True
        if preset == "post" and self._checking and self.check == "every":
            picks = outs.get(ROUTE_IDS)  # (the launch's own buffer: a copy is kept)
            self._picks = picks.clone() if isinstance(picks, torch.Tensor) else None
            x = outs.get(ROUTE_ROWS)  # (the launch's own buffer too)
            self._route_x = x.clone() if isinstance(x, torch.Tensor) else None
        return outs

    def _run(
        self,
        positions,
        hidden_states,
        input_ids,
        forward_batch,
        input_ids_global,
        prev_residual,
        prev_post,
        prev_comb,
        given=None,
    ):
        """The layer as its launches. ``given``: the step's inputs where the caller has
        read them (the first-step check, which agrees on them before any launch).
        Without them the rank reads them here and, where it has no plan -- a reason,
        or inputs that cannot be read -- runs the layer's own forward by itself: a
        served step makes no collective (``__call__``)."""
        layer = self.layer
        self._carried = None  # the next layer's pre a post launch of this call ran
        backend, ins, pools, why = given or self._inputs(forward_batch)
        if why is not None:
            if given is None:
                self._declined_alone(why)
            self._decline(why)
            self._drop_handed()
            return self.sglang_forward(
                positions,
                hidden_states,
                input_ids,
                forward_batch,
                input_ids_global,
                prev_residual,
                prev_post,
                prev_comb,
            )
        ins.update(
            {
                "positions": positions,
                "in.positions": positions,
                "in.hidden_states": hidden_states,
                "in.prev_residual": prev_residual,
                "in.prev_post": prev_post,
                "in.prev_comb": prev_comb,
                "in.input_ids": input_ids_global,
            }
        )
        pre = None
        handed = self.step.next_pre.pop(self.layer_id, None)
        if handed is not None:
            if all(
                a is b
                for a, b in zip(
                    handed[0], (hidden_states, prev_residual, prev_post, prev_comb)
                )
            ):
                # the previous layer's post launch ran this layer's pre on these very
                # tensors: its outputs, and its cache rows are written
                pre = handed[1]
            else:  # not this call's: the layer's own pre (it writes the same rows)
                self._unpair(NOT_TAKEN)
        if pre is None:
            pre = self._launch("pre", ins, pools)
        attn_out = self._attention_after_pre(pre, positions, forward_batch)
        if not isinstance(attn_out, _Captured):
            # SGLang's attention did not hand wo_a the decode's MXFP8 output: the
            # rest of the layer is SGLang's
            self._decline("post: no fused decode output")
            residual, x, post, comb = self.calls.platform._prepare_ffn_input(
                layer,
                attn_out,
                pre["A.residual"],
                pre["A.post"],
                pre["A.comb"],
                forward_batch,
            )
            out = layer._run_moe_ffn_dp_sync(
                x, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global
            )
            return out, residual, post, comb
        ins.update(
            {
                "xq": attn_out.xq,
                "xs": attn_out.xs,
                "wo_a.kwargs": attn_out.kwargs,
                "A.residual": pre["A.residual"],
                "A.post": pre["A.post"],
                "A.comb": pre["A.comb"],
            }
        )
        if self.pair is None:
            outs = self._launch("post", ins, pools)
        else:  # with the next layer's pre where this step's pair holds
            outs = self._post(
                ins,
                pools,
                (positions, input_ids, forward_batch, input_ids_global),
                backend,
            )
        return self._done(outs)

    # the post launch that runs the next layer's pre -------------------------------------
    def _post(self, ins, pools, call, backend):
        """A paired layer's post launch: with the next layer's pre where this step's
        pair holds (decided here, before the launch), else the plain one. ``call``:
        the call's (positions, input_ids, forward_batch, input_ids_global)."""
        why, given = self._pair_why_not(call, backend)
        agreed = self._checking or _capturing()
        if agreed:
            # every rank runs the launch with the next layer's pre here, or none does:
            # agreed before the launch (a CPU collective at each paired layer's post
            # launch, the same on every rank) where the launches are fixed for good --
            # a graph capture, whose replays make what it captured -- and in the
            # first-step check. The conditions read what every rank shares; a rank
            # that sees them otherwise must not launch another kernel than the rest.
            # (The check makes this collective up for a rank that left before it.)
            self._pair_asked = True
            all_do, none_does = _agree_each([why is None, why is not None], self.group)
            if not all_do and not none_does:
                if not self._differ_logged:
                    self._differ_logged = True
                    logger.error(
                        "monokernel %s: layer %d, %d x %d rows: the ranks differ on "
                        "whether the post launch runs layer %d's pre (this rank: %s): "
                        "no rank runs it at this launch",
                        NAME,
                        self.layer_id,
                        self.batch,
                        TOKENS,
                        self.pair.next.layer_id,
                        "it would" if why is None else f"not -- {why}",
                    )
                why = RANKS_DIFFER
        if why is not None:
            if not agreed:  # (a served eager step: this rank's own answer, no vote)
                self._pair_declined_alone(why)
            self._unpair(why)
            self._pair_skipped = why
            return self._launch("post", ins, pools)
        if not self._checking:
            return self._launch_pair(ins, pools, given)
        return self._pair_checked(ins, pools, given, call)

    def _pair_declined_alone(self, why: str) -> None:
        """A post launch runs without the next layer's pre for ``why``, by this rank's
        own answer: outside a capture and the first-step check no vote tells the other
        ranks. As ``_declined_alone``: a reason the ranks share is a count alone; a
        read that raised (``PAIR_UNREAD``) may be this rank's alone, and then the
        ranks launch other kernels at this layer: said once a layer, at WARNING."""
        if why.startswith(PAIR_UNREAD) and not self._pair_unread_logged:
            self._pair_unread_logged = True
            logger.warning(
                "monokernel %s: layer %d, %d x %d rows: this rank could not read "
                "whether its post launch runs layer %d's pre (%s) and makes the plain "
                "post launch, without a vote (a served step makes none on it): where "
                "the other ranks launch it with that layer's pre, the ranks' launches "
                "differ and stop the server",
                NAME,
                self.layer_id,
                self.batch,
                TOKENS,
                self.pair.next.layer_id,
                why,
            )

    def _pair_why_not(self, call, backend):
        """(why this step's post launch does not run the next layer's pre, None), or
        (None, the next layer's step inputs and pools). Asked before the launch, of
        what every rank shares: the verdicts the ranks agreed on, the families that are
        off, the step's batch and metadata. The next layer's own conditions are its
        ``why_not`` (all but what its inputs are: they will be this launch's outputs)
        and its ``step_inputs``. Inside the first-step check the launch is what is
        checked: the verdicts still to come are not asked."""
        positions, input_ids, forward_batch, input_ids_global = call
        pair = self.pair
        nxt = pair.next
        off = getattr(pair.host, "bad", None)
        if off is not None and off() is not None:
            return (
                "the family of the post launch with the next layer's pre is off",
                None,
            )
        if self.pair_verdict is False:
            return "the pair's check differed", None
        if nxt.verdict is False:
            return "the next layer's first-step check disagreed", None
        if not self._checking:
            capturing = (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
            where = " (a capture)" if capturing else ""
            if self.pair_verdict is None:
                return "no verdict of the pair yet" + where, None
            if nxt.verdict is None:
                return "the next layer has no first-step verdict yet" + where, None
        why = nxt.why_not(
            positions,
            None,
            input_ids,
            forward_batch,
            input_ids_global,
            None,
            None,
            None,
            handed=True,
        )
        if why is not None:
            return f"the next layer: {why}", None
        # what cannot be read of the pool or of the next layer's inputs is no pair at
        # this launch (as that layer's conditions above): the layer's own launches
        # are not its pair's to lose
        try:
            why = self._pool_why_not(backend, nxt)
        except Exception as e:  # noqa: BLE001 (a pool that cannot be asked: no pair)
            why = f"{PAIR_UNREAD[1]}{type(e).__name__}: {e}"[:300]
        if why is not None:
            return why, None
        try:
            nins, npools, why = step_inputs(nxt.attn, backend, forward_batch, self.rows)
        except Exception as e:  # noqa: BLE001 (inputs that cannot be read: no pair)
            why = f"its step inputs: {type(e).__name__}: {e}"[:300]
        if why is not None:
            return f"the next layer: {why}", None
        return None, (nins, npools)

    def _pool_why_not(self, backend, nxt) -> str | None:
        """What of the server's KV pool keeps the next layer's pre out of this layer's
        launch, or None: constants of the server, the same on every rank, asked once.
        The request's compress state ring must be wider than the window by a step's
        other rows (COMPRESS_WINDOW: then a step's block ends read state rows of earlier
        steps alone, and a pre's rows written again in the step are the same rows); and
        the pool must hold a layer's rows before the previous layer ends (a pool that
        broadcasts a layer's KV one layer ahead does so after it)."""
        if self._pool_why is _NONE:
            ratio = nxt.attn.compress_ratio
            pool = getattr(backend, "token_to_kv_pool", None)
            try:
                ring = int(pool.get_ring_size(ratio))
            except (
                AttributeError,
                TypeError,
            ):  # a pool that does not say (every rank's)
                ring = 0
            window = COMPRESS_WINDOW.get(ratio)
            if window is None or ring < window + TOKENS - 1:
                self._pool_why = (
                    "the compress state ring is not wider than a step's window"
                )
            elif getattr(pool, "maybe_prefetch_next_layer", None) is not None:
                self._pool_why = "the KV pool broadcasts a layer's rows one layer ahead"
            else:
                self._pool_why = None
        return self._pool_why

    def _launch_pair(self, ins, pools, given):
        """The post launch that runs the next layer's pre: this layer's post inputs
        and, under "next.", the next layer's step inputs and pools. Its outputs: the
        post's and, under "next.", that layer's pre's (``self._carried``, which
        ``_done`` hands on with the 4-tuple)."""
        pair = self.pair
        nins, npools = given
        ins = dict(ins)
        ins.update({NEXT + k: v for k, v in nins.items()})
        ins[NEXT + "positions"] = ins[NEXT + "in.positions"] = ins["positions"]
        pools = dict(pools)
        pools.update({NEXT + k: v for k, v in npools.items()})
        outs = pair.host.run("post", pair.handle, ins, pools)
        self.stats.count(self.stats.launches, "post")
        self.stats.count(self.stats.launches, NEXT_PRE)
        self.step.trail.append((self.layer_id, launched(pair.host)))
        self._ran = True
        lacking = [k for k in POST_OUTS + self._next_names(NEXT) if k not in outs]
        if lacking:
            raise KeyError(
                "the post launch with the next layer's pre gave no "
                + ", ".join(lacking)
            )
        self._carried = {
            k[len(NEXT) :]: v for k, v in outs.items() if k.startswith(NEXT)
        }
        return outs

    def _next_names(self, prefix="") -> tuple:
        """The pre outputs the next layer goes on with (SPAN_IO["pre"], a CSA layer's
        indexer q and weights)."""
        csa = self.pair.next.attn.indexer is not None
        names = tuple(SPAN_IO["pre"][1]) + (PRE_CSA_OUTS if csa else ())
        return tuple(prefix + k for k in names)

    def _pair_checked(self, ins, pools, given, call):
        """Inside the first-step check: the post launch that runs the next layer's pre,
        then the two launches it stands in for on the same inputs -- the plain post,
        and the next layer's pre on that post's 4-tuple -- and the three held bit for
        bit: the 4-tuple, the pre's outputs, the cache rows the pre writes (read after
        the first launch, and again after the next layer's pre wrote them).
        ``self._pair_bad``: what differs on this rank ([]: nothing);
        ``self._pair_split``: the plain post's 4-tuple, which the layer's own verdict
        is held on. Returns the outputs the layer goes on with (the plain post's where
        the paired launch failed)."""
        positions, input_ids, forward_batch, input_ids_global = call
        nxt = self.pair.next
        nins, npools = given
        ratio = nxt.attn.compress_ratio
        names = self._next_names()
        bad, outs, mine, rows, changed = [], None, None, None, (0, 0)
        left, shared, idle = (0, 0, True), None, 0
        try:
            before = pool_rows(nins, npools, ratio, self.rows)
            pointed = idle_rows(nins, npools, ratio, self.rows)
            # the three launches start from the same bytes in their output buffers
            same_start(self.pair.handle, self.handles["post"], nxt.handles["pre"])
            outs = self._launch_pair(ins, pools, given)
            carried = self._carried
            if "q_lora_norm" in carried:
                names += ("q_lora_norm",)
            mine = {k: outs[k].clone() for k in POST_OUTS}
            mine.update({NEXT + k: carried[k].clone() for k in names})
            rows = pool_rows(nins, npools, ratio, self.rows)
            shared = pool_rows(nins, npools, ratio, self.rows, shared=True)
            changed = rows_changed(before, rows)
            idle = rows_changed(pointed, idle_rows(nins, npools, ratio, self.rows))[1]
        except Exception as e:  # noqa: BLE001 (a launch that fails: the pair differs)
            bad.append(f"the launch failed: {type(e).__name__}: {e}"[:300])
            outs, mine, self._carried = None, None, None
        # the plain post: a failure of it is the layer's own (the check's caller's)
        split = self._launch("post", ins, pools)
        self._pair_split = _cloned(tuple(split[k] for k in POST_OUTS))
        if mine is not None:
            try:
                nins = dict(nins)
                nins.update(
                    {
                        "positions": positions,
                        "in.positions": positions,
                        "in.hidden_states": split["ffn_out"],
                        "in.prev_residual": split["B.residual"],
                        "in.prev_post": split["B.post"],
                        "in.prev_comb": split["B.comb"],
                        "in.input_ids": input_ids_global,
                    }
                )
                pre = nxt.hosts["pre"].run("pre", nxt.handles["pre"], nins, npools)
                self.stats.count(self.stats.launches, "pre")
                self.step.trail.append((nxt.layer_id, launched(nxt.hosts["pre"])))
                if "q_lora_norm" not in pre:  # (optional on both sides)
                    mine.pop(NEXT + "q_lora_norm", None)
                    names = tuple(k for k in names if k != "q_lora_norm")
                ref = {k: split[k] for k in POST_OUTS}
                ref.update({NEXT + k: pre.get(k) for k in names})
                bad += differs(tuple(mine), mine, ref)
                again = pool_rows(nins, npools, ratio, self.rows)
                bad += [
                    "the next layer's rows of " + b
                    for b in differs(tuple(rows), rows, again)
                ]
                # the rows two or more of the step's rows write: not held -- counted,
                # with what the two launches left of them
                left = rows_apart(
                    shared, pool_rows(nins, npools, ratio, self.rows, shared=True)
                )
                if left[0] and (
                    self.check == "every"
                    or not (
                        _all_zero(split["ffn_out"])
                        or made_up_step(nins, ratio, self.rows)
                    )
                ):
                    # no graph capture's warmup: a served step, where every row of the
                    # caches is one row's to write -- the plain launches would race here
                    (logger.debug if self._raced else logger.error)(
                        "monokernel %s: layer %d, %d x %d rows: %d cache rows of layer "
                        "%d are written by two or more of the step's rows, on a step "
                        "that is no graph capture's warmup (every call is checked, or "
                        "its rows are not all zero and its plan is a served step's): "
                        "what such a row holds after a launch is not defined, with or "
                        "without the next layer's pre in the post launch",
                        NAME,
                        self.layer_id,
                        self.batch,
                        TOKENS,
                        left[0],
                        nxt.layer_id,
                    )
                    self._raced = True
                if idle and (
                    self.check == "every"
                    or not (
                        _all_zero(split["ffn_out"])
                        or made_up_step(nins, ratio, self.rows)
                    )
                ):
                    # a served step: the launch wrote where the step's plans do not
                    # say. The pair differs (the layer makes the plain post launch)
                    (logger.debug if self._strayed else logger.error)(
                        "monokernel %s: layer %d, %d x %d rows: the post launch with "
                        "layer %d's pre changed %d cache rows of that layer that the "
                        "step's rows point at and none of them writes (the compressed "
                        "slot of the rows that end no block), on a step that is no graph "
                        "capture's warmup",
                        NAME,
                        self.layer_id,
                        self.batch,
                        TOKENS,
                        nxt.layer_id,
                        idle,
                    )
                    self._strayed = True
                    bad.append(
                        f"the launch changed {idle} cache rows of layer "
                        f"{nxt.layer_id} that none of the step's rows writes"
                    )
            except Exception as e:  # noqa: BLE001
                bad.append(
                    f"the next layer's pre launch failed: {type(e).__name__}: {e}"[:300]
                )
        self._pair_bad = bad
        self._pair_held = (len(POST_OUTS), len(names)) + changed + left
        return outs if outs is not None else split

    def _done(self, outs):
        """The layer's 4-tuple; where the post launch ran the next layer's pre, that
        pre is handed on with the tuple it was computed from (inside the first-step
        check the reference's tuple goes on: nothing is handed)."""
        result = (outs["ffn_out"], outs["B.residual"], outs["B.post"], outs["B.comb"])
        carried, self._carried = self._carried, None
        if carried is not None and not self._checking:
            self.step.next_pre[self.layer_id + 1] = (result, carried)
        return result

    # SGLang's attention between the two launches (MQALayer.forward) ----------------
    def _attention(self, x, positions, forward_batch):
        """SGLang's attention on the pre launch's rows; its wo_a is handed the fused
        decode's output and gives it back as a ``_Captured`` (wo_b passes it through),
        for the post launch, which starts at wo_a."""
        attn = self.attn
        sglang_wo_a, sglang_wo_b = attn._project_wo_a, attn._project_wo_b

        def wo_a(o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs):
            if (
                wo_a_quant_freqs is not None
                and isinstance(o, (tuple, list))
                and len(o) == 2
                and all(isinstance(t, torch.Tensor) and t.is_contiguous() for t in o)
                and o[0].shape[0] == self.rows
            ):
                return _Captured(
                    o,
                    dict(
                        positions=positions,
                        forward_batch=forward_batch,
                        inv_rope=inv_rope,
                        wo_a_quant_freqs=wo_a_quant_freqs,
                    ),
                )
            return sglang_wo_a(
                o,
                positions=positions,
                forward_batch=forward_batch,
                inv_rope=inv_rope,
                wo_a_quant_freqs=wo_a_quant_freqs,
            )

        def wo_b(o, defer_all_reduce=False):
            if isinstance(o, _Captured):
                return o
            return sglang_wo_b(o, defer_all_reduce)

        switches = [(attn, "_project_wo_a", wo_a), (attn, "_project_wo_b", wo_b)]
        with switched(switches), attn.maybe_use_decode_attn_tp(forward_batch):
            return attn(
                x=x, positions=positions, forward_batch=forward_batch, x_quant=None
            )

    def _attention_after_pre(self, pre, positions, forward_batch):
        """SGLang's attention after a pre launch: its prepare hands the launch's packed
        Q on (the ring rows, the compressors' state rows and block tails are written);
        a CSA layer's indexer scores and picks on the launch's q and weights, without
        its compressor; the rest (sparse attention, wo_a, wo_b) as the layer runs it."""
        attn = self.attn
        q_out, q_rope = pre["q_out"], pre["q_rope"]

        def prepare(x, positions, forward_batch, attn_backend, q_out=None, x_quant=None,
                    q_rope_out=None, k_nope_out=None, k_rope_out=None):  # fmt: skip
            # MQALayer._forward_prepare's signature (deepseek_v4.py)
            indexer = attn.indexer
            if indexer is not None:
                weights = pre["idx.weights"]
                given = [
                    (
                        indexer,
                        "compute_weights",
                        _Given(
                            weights,
                            indexer.compute_weights,
                            lambda x_, skip_scale=False: x_ is x,
                        ),
                    ),
                    (
                        indexer,
                        "compute_q",
                        _Given(
                            ((pre["idx.q_fp4"], pre["idx.q_scale"]), weights),
                            indexer.compute_q,
                            lambda q_lora, positions_, weight, q_lora_quant=None: (
                                weight is weights
                            ),
                        ),
                    ),
                ]
                with switched(given):
                    # the launch wrote the step's index-K rows: no compressor
                    indexer(
                        x=x,
                        q_lora=pre.get("q_lora_norm", x),
                        forward_batch=forward_batch,
                        attn_backend=attn_backend,
                        skip_compressor=True,
                    )
            # the launch wrote the step's ring rows and both compressors' state rows
            # and block tails: no kv to store, no compress; the sparse attention takes
            # the launch's packed Q in place of SGLang's buffers
            self._arm(attn_backend, q_out, q_out_k, q_rope_k)
            return q_out_k, None

        q_out_k, q_rope_k = q_out, q_rope
        with switched([(attn, "_forward_prepare", prepare)]):
            return self._attention(pre["A.x"], positions, forward_batch)

    def _arm(self, backend, sglang_q, q, q_rope) -> None:
        """For the backend's next ``forward`` alone: the launch's packed Q in place of
        ``sglang_q``."""
        had = "forward" in vars(backend)
        previous = vars(backend).get("forward")
        original = backend.forward

        def disarm():
            if vars(backend).get("forward") is forward:
                if had:
                    backend.__dict__["forward"] = previous
                else:
                    backend.__dict__.pop("forward", None)

        def forward(*args, **kwargs):
            disarm()
            if kwargs.get("q") is sglang_q:
                kwargs["q"] = q
                if "q_rope" in kwargs:
                    kwargs["q_rope"] = q_rope
            return original(*args, **kwargs)

        backend.__dict__["forward"] = forward
        self.step.cleanups.append(disarm)

    # the first-step check -----------------------------------------------------------
    def _all_hosts(self) -> list:
        """The layer's hosts in one order on every rank."""
        return [self.hosts[p] for p in FORM if p in self.hosts]

    def _family_off(self) -> str | None:
        for h in self._all_hosts():
            bad = getattr(h, "bad", None)
            why = bad() if bad is not None else None
            if why is not None:
                return why
        return None

    def _verify_families(self) -> list[str]:
        """Each family of the layer's hosts checked once (span_host.SpanHost.verify: a
        collective, the same calls in the same order on every rank)."""
        seen, bad = [], []
        for h in self._all_hosts():
            verify = getattr(h, "verify", None)
            fam = getattr(h, "family", id(h))
            if verify is None or fam in seen:
                continue
            seen.append(fam)
            bad += verify(self.group)
        return bad

    def _checked(self, args):
        """The layer's launches, then the layer's own forward on the same inputs; the
        ranks agree on the verdict; the reference's tuple is returned (its cache
        writes stand)."""
        # every call checked: the rows are real ones, and the MoE's output is held row by
        # row (ROUTED_ROW_COS, ROUTED_ROWS_STRICT; the rows off are logged)
        every = self.check == "every"
        routed = ("ffn_out",) if every else ()
        self._ran, self._picks = False, None
        self._route_x, self._ref_x = None, None
        # the pair's check runs inside the post launch of ``_run`` (``_post``)
        self._pair_bad, self._pair_split, self._pair_skipped = None, None, None
        # The check's CPU collectives come in one order on every rank, whatever a
        # rank's launch does (a rank that skipped one would pair the next with another
        # rank's). First, before any launch: whether the step has a plan here. A rank
        # that has none runs the layer's own forward, whose sums wait on every rank:
        # no rank launches unless every rank does. What a rank reads for it -- the
        # call's conditions, then the step's inputs -- is said in this one
        # collective, and what cannot be read (an accessor of SGLang's that raises)
        # is no plan either: every rank declines together
        why, given = self._plan(args)
        takes, declines = _agree_each([why is None, why is not None], self.group)
        if not takes:
            if not declines:
                logger.warning(
                    "monokernel %s: layer %d, %d x %d rows: the ranks differ on whether "
                    "the step has a plan for the launches (this rank: %s): no rank "
                    "launches; the layer's own forward, and no verdict from this step",
                    NAME,
                    self.layer_id,
                    self.batch,
                    TOKENS,
                    why or "it has",
                )
            self._decline(why or "another rank has no plan for the step")
            self._drop_handed()
            return self.sglang_forward(*args)
        self._checking, self._pair_asked = True, False
        try:
            mine = self._run(*args, given=given)
            if self._pair_split is not None:
                # the layer's own verdict is the plain launches' (pre, post) against its
                # forward; the launch with the next layer's pre is held against them
                mine = self._pair_split
            mine, local = _cloned(mine), None
        except Exception as e:  # noqa: BLE001 (a failed launch is a disagreement)
            mine, local = None, f"{type(e).__name__}: {e}"[:300]
        finally:
            self._checking = False
        if self.pair is not None and not self._pair_asked:
            # this rank left before its post launch (a launch that raised, an attention
            # that kept its own wo_a): the collective every other rank makes before
            # theirs, with "this rank does not run the next layer's pre"
            _agree_each([False, True], self.group)
        # the launch counts and guard words of the layer's families, on every rank
        family = self._verify_families()
        if family and local is None:
            local = "; ".join(family)[:300]
        # and of the pair's own family (a collective: wherever the layer has a pair,
        # the same on every rank; its failure is the pair's, not the layer's)
        pair_family = self._verify_pair() if self.pair is not None else []
        self.step.next_pre.pop(self.layer_id + 1, None)  # the reference's tuple goes on
        picked = [] if every else None  # SGLang's router's picks in its forward
        ref = self._reference(args, picked)
        if local is None:
            bad = compare(mine, ref, routed=routed)
            local = "; ".join(bad) if bad else None
        measured = ""
        if mine is not None:
            # what this rank measured, for the log (of a layer that disagrees too)
            try:
                measured = closeness(mine, ref)
            except Exception:  # noqa: BLE001 (a log line: never a reason for a verdict)
                measured = ""
            if every and measured:
                try:
                    theirs = picked[-1] if picked else None
                    same = same_picks(self._picks, theirs)
                    measured += "; " + by_route(mine, ref, same)
                    if not isinstance(same, str):  # (both routers' picks were seen)
                        measured += "; " + by_gap(
                            getattr(self.layer, "mlp", None),
                            self._route_x,
                            self._picks,
                            self._ref_x,
                            theirs,
                        )
                except Exception as e:  # noqa: BLE001 (a log line, as above)
                    measured += f"; route not seen ({type(e).__name__})"
        self._picks = self._route_x = self._ref_x = None
        pair_state = pair_local = None
        if self.pair is None:
            ok = _agree(local is None, self.group)
        else:  # the layer's verdict and the pair's, in one collective
            ok, pair_state, pair_local = self._agree_pair(local is None, pair_family)
        if every:
            # every call checked: a disagreement is logged and counted, and the layer
            # stays on its launches and checked; the call returns the reference's tuple
            # either way (as every checked call does)
            self.verdict = True
            self.stats.count(self.stats.checks, (self.layer_id, bool(ok)))
        elif self.verdict is None or not ok:
            self.verdict = ok
        self.stats.agreed[self.layer_id] = ok
        (logger.info if ok else logger.warning)(
            "monokernel %s: layer %d, %d x %d rows: first-step check %s%s",
            NAME,
            self.layer_id,
            self.batch,
            TOKENS,
            "agrees on every rank" if ok else "DISAGREES",
            (f" (this rank: {measured})" if measured else "")
            if ok
            else f" (this rank: {local or 'agrees; another rank does not'}); "
            + (f"measured: {measured}; " if measured else "")
            + (
                "every-call check: the layer stays on its launches and checked; "
                "logged only"
                if every
                else "the layer keeps SGLang's own forward"
            ),
        )
        if self.pair is not None:
            self._pair_verdict(pair_state, pair_local, ok, every)
        return ref

    def _reference(self, args, picked=None):
        """The layer's own forward. ``picked`` (a list, under the check hook): the
        expert ids SGLang's MoE hands its experts in that forward -- its router's
        picks -- are added to it, and the rows it hands them with those ids are kept
        (``self._ref_x``: the rows its gate read), for the log; the forward runs as
        without it."""
        experts = getattr(getattr(self.layer, "mlp", None), "experts", None)
        if picked is None or experts is None:
            return self.sglang_forward(*args)

        def keeping(sglang):
            def forward(*given, **named):
                try:
                    top = named.get("topk_output", given[1] if len(given) > 1 else None)
                    ids = getattr(top, "topk_ids", None)
                    if isinstance(ids, torch.Tensor):
                        picked.append(ids.detach().clone())
                    rows = named.get("hidden_states", given[0] if given else None)
                    if isinstance(rows, torch.Tensor):
                        self._ref_x = rows.detach().clone()
                except Exception:  # noqa: BLE001 (a log's read: never the forward's)
                    pass
                return sglang(*given, **named)

            return forward

        switches = [
            (experts, name, keeping(getattr(experts, name)))
            for name in EXPERTS_ENTRIES
            if callable(getattr(experts, name, None))
        ]
        with switched(switches):
            return self.sglang_forward(*args)

    # the pair's part of the check ------------------------------------------------------
    def _verify_pair(self) -> list[str]:
        """The pair's family checked, and the family of the next layer's pre launch
        (which the pair's check made) where it is none of the layer's own
        (span_host.SpanHost.verify: collectives, the same on every rank)."""
        seen = [getattr(h, "family", id(h)) for h in self._all_hosts()]
        bad = []
        for h in (self.pair.host, self.pair.next.hosts.get("pre")):
            verify = getattr(h, "verify", None)
            fam = getattr(h, "family", id(h))
            if verify is None or fam in seen:
                continue
            seen.append(fam)
            bad += verify(self.group)
        return bad

    @staticmethod
    def _pair_reasons(local) -> str:
        """This rank's reasons of a pair that differs, for the log."""
        if not local:
            return "bit for bit; another rank differs"
        text = "; ".join(local)[:400]
        if ": variant " in text or "variant check" in text:
            # the family's cross-rank signature (the launch's ``sig`` group; its wait is
            # the site "<kernel>: variant in-body" of span_host.describe_errors): a rank
            # launched another kernel of the family at this launch
            text += " -- the ranks did not launch the same kernel of the family"
        return text

    def _agree_pair(self, layer_ok: bool, family: list) -> tuple:
        """(the layer's verdict on every rank, the pair's: True -- every rank ran the
        post launch with the next layer's pre and held it bit for bit --, False -- a
        rank differs, or the ranks differ on whether it ran --, None -- no rank ran
        it; this rank's reasons). One collective for the four flags."""
        bad = self._pair_bad
        if bad is not None and family:
            bad = bad + list(family)
        tried = bad is not None
        ok, all_tried, all_fine, none_tried = _agree_each(
            [layer_ok, tried, tried and not bad, not tried], self.group
        )
        if none_tried:
            return ok, None, None
        if not all_tried:
            mine = "ran it" if tried else f"did not ({self._pair_skipped})"
            return (
                ok,
                False,
                [f"the ranks differ on whether the launch ran: this rank {mine}"],
            )
        return ok, all_fine, bad

    def _pair_verdict(self, state, local, layer_ok: bool, every: bool) -> None:
        """The pair's verdict from this check (``_agree_pair``), logged. The first-step
        check decides it once, with the layer's: bit for bit on every rank, or the layer
        makes the plain post launch (a pair no rank ran then is off as well: logged). The
        every-call check counts and logs, and leaves it on."""
        held = (
            "%d + %d tensors, %d cache rows of which the launch changed %d, %d more "
            "left out as written by two or more of the step's rows"
            % self._pair_held[:5]
        )
        if self._pair_held[5]:
            # (a graph capture's warmup step: its rows share their slots)
            held += " (%d of them differ after the two launches, %s)" % (
                self._pair_held[5],
                "in the sign of zeros alone"
                if self._pair_held[6]
                else "and not in the sign of zeros alone",
            )
        if state and not self._pair_held[3]:
            # the rows the launch wrote are what the pools had (a capture's all-zero
            # warmup rows): their comparison would not see a pre bound to other pools
            held += ": the rows' comparison holds nothing on this step"
        nxt = self.pair.next.layer_id
        head = "monokernel %s: layer %d, %d x %d rows: next-pre check"
        at = (NAME, self.layer_id, self.batch, TOKENS)
        if every:
            self.pair_verdict = True
            if state is None:
                return
            self.stats.count(self.stats.pair_checks, (self.layer_id, bool(state)))
        elif self.pair_verdict is None or state is False or not layer_ok:
            self.pair_verdict = bool(state) and layer_ok
        self.stats.paired[self.layer_id] = self.pair_verdict
        if state:
            logger.info(
                head
                + ": the post launch with layer %d's pre is the plain post and that "
                "layer's pre launch bit for bit on every rank (%s)",
                *at,
                nxt,
                held,
            )
        elif state is False:
            logger.warning(
                head
                + " DIFFERS: the post launch with layer %d's pre against the plain "
                "post and that layer's pre launch (this rank: %s); %s",
                *at,
                nxt,
                self._pair_reasons(local),
                "every-call check: logged only"
                if every
                else "the layer makes the plain post launch",
            )
        else:
            logger.warning(
                head + ": the post launch did not run layer %d's pre (%s); the layer "
                "makes the plain post launch",
                *at,
                nxt,
                self._pair_skipped or "the layer made no post launch",
            )


def _cloned(ts) -> tuple:
    return tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in ts)


COPY = "span launch weight copy"  # the kind SGLang's build line lists them under


def keep_copies(copies: dict, layer_id: int, state: dict, handles, seen: set) -> int:
    """Register with the build every tensor that the static arguments of a layer's
    ``handles`` point at and that is none of the layer's own (``state``): a weight a
    binder made in another layout or precision at prepare (span_host.Handle.held).
    Each once (``seen``: the storages registered so far), by the argument that reads
    it, in ``copies`` -- the build context's, which SGLang keeps alive and logs by
    kind. The bytes registered."""
    own = {
        t.untyped_storage().data_ptr()
        for t in state.values()
        if isinstance(t, torch.Tensor)
    }
    kept = 0
    for handle in handles:
        said = getattr(handle, "bound_by", None) or {}
        reads = {}  # a tensor's address -> the argument bound to it
        for param, value in (getattr(handle, "static", None) or {}).items():
            reads.setdefault(value, said.get(param, param))
        for t in getattr(handle, "held", None) or ():
            if not isinstance(t, torch.Tensor) or not t.numel():
                continue
            storage = t.untyped_storage().data_ptr()
            if storage in own or storage in seen:
                continue
            seen.add(storage)
            name = str(reads.get(t.data_ptr(), f"tensor {len(seen)}"))
            key = (COPY, layer_id, name)
            if key in copies:  # another copy an argument of that name reads
                key += (len(seen),)
            copies[key] = t
            kept += t.numel() * t.element_size()
    return kept


# -- the build ----------------------------------------------------------------------


def host_build(key: SpanKey):
    """The span host of ``key`` from its batch's template; NotImplementedError where
    the template does not build it."""
    import importlib

    name = HOST_MODULE.format(template=TEMPLATE_OF[key.batch])
    module = importlib.import_module(name)
    if getattr(key, "next_pre", False) and not getattr(module, "NEXT_PRE", False):
        # a template says so where its build takes such a key (a build that does not
        # know the field would hand back its plain post)
        raise NotImplementedError(
            f"no post launch with the next layer's pre in the template ({name})"
        )
    return module.build(key)


_NONE = object()
_UNSET = object()


@contextlib.contextmanager
def switched(switches):
    """Run with each (owner, name, value) of ``switches`` installed as the owner's
    attribute ``name``. On a module instance that is an instance attribute, which
    Python (and ``nn.Module.__call__``, for ``forward``) resolves ahead of the
    class's method. On exit, an exception included, each owner gets back what it had:
    nothing, or the value that was there."""
    saved = []
    try:
        for owner, name, value in switches:
            saved.append((owner, name, owner.__dict__.get(name, _UNSET)))
            owner.__dict__[name] = value
        yield
    finally:
        for owner, name, previous in reversed(saved):
            if previous is _UNSET:
                owner.__dict__.pop(name, None)
            else:
                owner.__dict__[name] = previous


def _agree_each(flags: list, group) -> list:
    """Each flag ANDed over the ranks of ``group`` (one CPU all-reduce of the minimum;
    every rank passes the same number of flags, in one order); ``flags`` without one."""
    import torch.distributed as dist

    if (
        not flags
        or group is None
        or not dist.is_available()
        or not dist.is_initialized()
    ):
        return list(flags)
    t = torch.tensor([int(bool(f)) for f in flags], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return [bool(v) for v in t.tolist()]


def _drop_unless_everywhere(hosts, missing, keys, group, why) -> None:
    """Keep the hosts of the keys every rank has; a dropped one leaves its family too
    (a family's state is sized by its variants: the same ones on every rank)."""
    for k, ok in zip(keys, _agree_each([k in hosts for k in keys], group)):
        if not ok and k in hosts:
            drop = getattr(hosts.pop(k), "drop", None)
            if drop is not None:
                drop()
            missing.setdefault(k, why)


def layer_ranges(layers) -> str:
    """Layers as ranges: [0, 1, 2, 5] -> '0-2,5'."""
    out, start = [], None
    layers = sorted(layers)
    for i, n in enumerate(layers):
        if start is None:
            start = n
        if i + 1 == len(layers) or layers[i + 1] != n + 1:
            out.append(str(start) if start == n else f"{start}-{n}")
            start = None
    return ",".join(out)


def served_line(batch: int, served, paired, layers: int, check: str) -> str:
    """The build's one line a rank on what it serves at a step batch: the layers on
    their pre and post launches, those whose post launch runs the next layer's pre,
    the first-step check, and which of the repository's hooks this model reads
    (``HOOKS``) are set."""
    set_ = [f"{k}={os.environ[k]}"[:160] for k in HOOKS if k in os.environ]
    try:
        from sglang.srt.runtime_context import get_parallel

        rank = str(get_parallel().tp_rank)
    except Exception:  # noqa: BLE001 (a test without the runtime context)
        rank = "?"
    return (
        f"monokernel {NAME}: verify steps of {batch} x {TOKENS} rows: pre and post "
        f"launches in layers {layer_ranges(served) or 'none'} ({len(served)} of "
        f"{layers}), the post launch with the next layer's pre in layers "
        f"{layer_ranges(paired) or 'none'} ({len(paired)}); check: {check}; "
        f"hooks set: {'; '.join(set_) if set_ else 'none'}; rank {rank}"
    )


def kernels_line(batch: int, hosts) -> str:
    """The build's line of a batch's cross-layer kernels on this rank: by name (a kernel's
    name holds its plan's, its sources' and its build key's digest: one name, one
    kernel) and their family."""
    names = sorted({launched(h) for h in hosts})
    families = sorted({repr(getattr(h, "family", None)) for h in hosts})
    return (
        f"monokernel {NAME}: cross-layer kernels at {batch} x {TOKENS} rows: "
        f"{', '.join(names)} ({len(names)}); family {', '.join(families)}"
    )


class Built:
    """One rank's build: SGLang's forward, and per step batch the layers whose
    ``forward`` a routed step switches to their launches."""

    def __init__(
        self,
        lm,
        sglang_forward: Callable,
        *,
        switches: dict,
        stats: dict,
        step: Step,
        served: dict,
        paired: dict,
        group=None,
    ):
        self.lm = lm
        self._sglang_forward = sglang_forward  # the forward the binding replaced
        # by step batch: [(layer, "forward", its LayerForward)]; the launches' counts;
        # the layers served; those whose post launch runs the next layer's pre
        self._switches, self._stats = switches, stats
        self._served, self._paired = served, paired
        self._step, self._group = step, group
        self._reported: set = set()

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *args,
        **kwargs,
    ):
        """``DeepseekV4ForCausalLM.forward`` for a routed step: SGLang's forward with
        the served layers' forwards switched to this step shape's launches."""
        batch = plan.key.batch_size
        switches = self._switches.get(batch)
        if switches is None:  # the binding routes the built widths only
            if (batch, None) not in self._reported:
                self._reported.add((batch, None))
                logger.warning(
                    "monokernel %s: a routed step of %d requests has no launches "
                    "built (built: %s); it ran SGLang's forward",
                    NAME,
                    batch,
                    sorted(self._switches),
                )
            return self._sglang_forward(
                input_ids, positions, forward_batch, input_embeds, *args, **kwargs
            )
        st = self._stats[batch]
        before = (dict(st.launches), dict(st.declined), dict(st.unpaired))
        try:
            with switched(switches):
                out = self._sglang_forward(
                    input_ids, positions, forward_batch, input_embeds, *args, **kwargs
                )
            if self._paired.get(batch):
                # the ranks made the same launches, or the step fails
                check_same_launches(self._step, batch, self._group)
            return out
        finally:
            # whatever a layer left armed or handed on (an error mid-layer included)
            self._step.end()
            self._report(batch, before)

    def _report(self, batch: int, before: tuple) -> None:
        """Log each step shape's first eager and first captured step: the span launches
        it made against the layers served (``nextPre``: the post launches that ran the
        next layer's pre; ``pre``: the pre launches the other layers made)."""
        served = self._served.get(batch)
        capturing = _capturing()
        if not served or (batch, capturing) in self._reported:
            return
        self._reported.add((batch, capturing))
        st = self._stats[batch]
        made = {k: n - before[0].get(k, 0) for k, n in st.launches.items()}
        declined = {
            k: n - before[1].get(k, 0)
            for k, n in st.declined.items()
            if n - before[1].get(k, 0)
        }
        unpaired = {
            k: n - before[2].get(k, 0)
            for k, n in st.unpaired.items()
            if n - before[2].get(k, 0)
        }
        want = {preset: len(served) for preset in FORM}
        pairs = len(self._paired.get(batch, ()))
        if pairs:
            # a pre the previous layer's post launch runs is no launch
            want["pre"] -= pairs
            want[NEXT_PRE] = pairs
        # an eager first step may launch more: the first-step check of a paired layer
        # also makes the two launches its paired launch stands in for
        ok = not declined and all(
            made.get(k, 0) == n if capturing else made.get(k, 0) >= n
            for k, n in want.items()
        )
        (logger.info if ok else logger.warning)(
            "monokernel %s: the first %s step of %d x %d rows made span launches %s%s",
            NAME,
            "captured in a graph" if capturing else "eager",
            batch,
            TOKENS,
            ", ".join(f"{k} {made.get(k, 0)} of {n}" for k, n in sorted(want.items())),
            (f"; the layer's own forward ran for {declined}" if declined else "")
            + (
                f"; post launches without the next layer's pre: {unpaired}"
                if unpaired
                else ""
            ),
        )


def build(model, hf_config, ctx) -> Built:
    """One rank's build of the routed forward: each decoder layer's pre and post
    launches at the step batches the binding routes (``ctx.widths``: one request's
    rows), the post launches that run the next layer's pre, and SGLang's forward with
    the served layers switched to them. A layer whose launches are not built, compiled
    and prepared on every rank keeps SGLang's own forward. For a server and a model
    the launches stand in for (``serves``)."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.deepseek_v4 import verify_meta

    # the verify step's in-graph attention metadata in one launch (it holds itself
    # against SGLang's build at its first eager call, and keeps SGLang's where they
    # differ); the draft's build routes the draft steps'
    verify_meta.install()
    p = get_parallel()
    decoder = model.model.layers
    layers = range(hf_config.num_hidden_layers)
    batches = sorted(
        {w // TOKENS for w in ctx.widths if w % TOKENS == 0} & set(TEMPLATE_OF)
    )
    calls = layer_state.sglang_calls()
    mode = check_mode()
    if mode == "every" and decode_graphs():
        # the hook checks eager calls. With decode graphs the only eager calls are a
        # capture's warm-up, whose rows are all zero, and a replay runs no Python
        logger.warning(
            "monokernel %s: %s=1 on a server with decode CUDA graphs compares "
            "nothing: a replayed graph runs no check, the capture's warm-up step is "
            "all zero, and under the hook no layer is switched off. Run the hook "
            "with --disable-decode-cuda-graph",
            NAME,
            CHECK_ENV,
        )
    step = Step()
    stats = {b: LayerStats() for b in batches}
    hosts, missing = {}, {}
    timeline = os.environ.get(TIMELINE_ENV) == "1"

    def key_of(i, b, preset):
        return SpanKey(
            batch=b,
            preset=preset,
            ratio=decoder[i].self_attn.compress_ratio,
            hash_route=bool(getattr(decoder[i].mlp, "is_hash", False)),
            first=i == 0 and preset == "pre",
            tp=p.tp_size,
            timeline=timeline,
        )

    # the keys every rank builds, in one order (a host's attach may be collective)
    keys = []
    for i in layers:
        for b in batches:
            for preset in FORM:
                key = key_of(i, b, preset)
                if key not in keys:
                    keys.append(key)
    # the post launches that run the next layer's pre, after every key above: those
    # keys, their order and so their families' attach order are what they are without
    # the pairs
    pair_keys = {}
    for i in layers[:-1]:
        for b in batches:
            key = SpanKey(
                batch=b,
                preset="post",
                ratio=decoder[i].self_attn.compress_ratio,
                hash_route=bool(getattr(decoder[i].mlp, "is_hash", False)),
                tp=p.tp_size,
                timeline=timeline,
                next_pre=True,
                next_ratio=decoder[i + 1].self_attn.compress_ratio,
            )
            pair_keys[i, b] = key
            if key not in keys:
                keys.append(key)
    group = p.tp_group.cpu_group if p.tp_size > 1 else None
    for key in keys:
        try:
            hosts[key] = host_build(key)
        except NotImplementedError as e:
            missing[key] = str(e)
        except Exception as e:  # noqa: BLE001 (groups or binders that do not assemble)
            missing[key] = f"the build failed: {type(e).__name__}: {e}"[:400]
    # every rank serves the same keys: a host's attach is collective and the launches
    # pair across the ranks (AGENTS.md: ranks decide alike)
    _drop_unless_everywhere(hosts, missing, keys, group, "not built on another rank")
    device = next(model.parameters()).device
    from sgl_amd_mono.deepseek_v4.span_host import AttachRefused

    for key in keys:  # alike on every rank, in one order
        attach = getattr(hosts.get(key), "attach", None)
        if attach is None:
            continue
        # a family's state is made at its first host's attach, with collectives every
        # rank makes in this order: a rank that fails inside them ends the server's
        # start (fail-stop). What a host then refuses of the state it found is its
        # own, agreed below like a build that failed
        try:
            attach(
                tp_rank=p.tp_rank,
                tp_size=p.tp_size,
                group=p.tp_group.cpu_group,
                device=device,
                deadline_s=ctx.deadline_s,
            )
        except AttachRefused as e:
            # (it stays in its family, as on a rank where it attached: the family's
            # state was sized with it)
            hosts.pop(key)
            missing[key] = f"the attach refused: {e}"[:400]
    _drop_unless_everywhere(hosts, missing, keys, group, "not attached on another rank")
    for key in keys:  # every kernel compiled on every rank before any launch
        compile_ = getattr(hosts.get(key), "compile", None)
        if compile_ is None:
            continue
        try:
            compile_()
        except Exception as e:  # noqa: BLE001
            hosts.pop(key)
            missing[key] = f"the compile failed: {type(e).__name__}: {e}"[:400]
    _drop_unless_everywhere(hosts, missing, keys, group, "not compiled on another rank")
    states, notes = {}, []
    own_copies = {}  # layer -> the copies its state made of the layer's own tensors
    ready = []  # (i, b, layer, its keys by preset, its handles or None), prepared here
    for i in layers:
        layer = decoder[i]
        for b in batches:
            main = {preset: key_of(i, b, preset) for preset in FORM}
            lacking = [k for k in main.values() if k not in hosts]
            if lacking:
                notes.append(
                    f"layer {i} at {b} x {TOKENS} rows ("
                    + "; ".join(
                        f"{k.preset}: {missing.get(k, 'not built')}" for k in lacking
                    )
                    + ")"
                )
                continue
            try:
                if i not in states:
                    copied = {}
                    states[i] = layer_state.layer_state(
                        layer, layer_id=i, rank=p.tp_rank, copies=copied
                    )
                    own_copies[i] = copied
                handles = {
                    preset: hosts[k].prepare(*states[i]) for preset, k in main.items()
                }
            except Exception as err:  # noqa: BLE001 (a binder refused the layer's tensors)
                notes.append(
                    f"layer {i} at {b} x {TOKENS} rows (the prepare failed: "
                    f"{type(err).__name__}: {err})"[:400]
                )
                handles = None
            ready.append((i, b, layer, main, handles))
    # a layer is served only where every rank prepared it
    forwards = {}  # (layer, batch) -> its LayerForward
    switches = {b: [] for b in batches}
    served = {b: [] for b in batches}
    everywhere = _agree_each([r[4] is not None for r in ready], group)
    for (i, b, layer, main, handles), ok in zip(ready, everywhere):
        if not ok:
            if handles is not None:
                notes.append(
                    f"layer {i} at {b} x {TOKENS} rows (the prepare failed on "
                    "another rank)"
                )
            continue
        launch = LayerForward(
            layer=layer,
            layer_id=i,
            batch=b,
            hosts={preset: hosts[k] for preset, k in main.items()},
            handles=handles,
            calls=calls,
            stats=stats[b],
            step=step,
            check=mode,
            group=group,
        )
        switches[b].append((layer, "forward", launch))
        served[b].append(i)
        forwards[i, b] = launch
    # a pair is served where both its layers are, with its own launch built and
    # prepared on every rank; any other layer makes its plain post launch
    paired, unpaired, cand = {b: [] for b in batches}, {}, []
    for (i, b), key in sorted(pair_keys.items()):
        if (i, b) not in forwards or (i + 1, b) not in forwards:
            continue  # a layer of the two keeps SGLang's forward (the notes say why)
        if key not in hosts:
            why = missing.get(key, "not built")
            unpaired.setdefault((b, why), []).append(i)
            continue
        try:
            state = dict(states[i][0])
            state.update({NEXT + n: t for n, t in states[i + 1][0].items()})
            meta = dict(states[i][1], next_layer=i + 1, next=states[i + 1][1])
            handle = hosts[key].prepare(state, meta)
        except Exception as err:  # noqa: BLE001 (a binder refused the layers' tensors)
            handle = None
            why = f"the prepare failed: {type(err).__name__}: {err}"[:300]
            unpaired.setdefault((b, why), []).append(i)
        cand.append((i, b, key, handle))
    for (i, b, key, handle), ok in zip(
        cand, _agree_each([c[3] is not None for c in cand], group)
    ):
        if not ok:
            if handle is not None:
                why = "the prepare failed on another rank"
                unpaired.setdefault((b, why), []).append(i)
            continue
        forwards[i, b].pair = Pair(hosts[key], handle, forwards[i + 1, b])
        paired[b].append(i)
    for b in batches:
        logger.info("%s", served_line(b, served[b], paired[b], len(layers), mode))
        if paired[b]:
            # what the launches with the next layer's pre are, as built on this rank
            logger.info(
                "%s", kernels_line(b, [forwards[i, b].pair.host for i in paired[b]])
            )
    # a layer's own copies (a tensor that was not contiguous, copied when its state
    # was read) are the build's once the ranks agreed on the layer: a layer that
    # this or another rank refused keeps SGLang's forward and none of them
    for i in sorted({i for i, _ in forwards}):
        ctx.copies.update(own_copies[i])
    # a weight a launch reads in another layout is a copy its binder made at prepare:
    # each registered with the build (SGLang's line lists the build's copies by
    # kind), once a tensor, and their total said here. A pair's handle is prepared
    # on both its layers' tensors
    seen, kept = set(), 0
    for (i, b), launch in sorted(forwards.items()):
        kept += keep_copies(ctx.copies, i, states[i][0], launch.handles.values(), seen)
        if launch.pair is not None:
            # the two layers' tensors have the same names: the next layer's go in
            # under their prefix, as in the state the pair was prepared on
            both = dict(states[i][0])
            both.update({NEXT + n: t for n, t in states[i + 1][0].items()})
            kept += keep_copies(ctx.copies, i, both, [launch.pair.handle], seen)
    logger.info(
        "monokernel %s: the span launches keep %.1f MiB of weight copies in %d tensors",
        NAME,
        kept / 2**20,
        len(seen),
    )
    if notes:
        logger.warning(
            "monokernel %s: layers on SGLang's own forward: %s", NAME, "; ".join(notes)
        )
    if unpaired:
        logger.warning(
            "monokernel %s: post launches without the next layer's pre: %s",
            NAME,
            "; ".join(
                f"layers {layer_ranges(ls)} at {b} x {TOKENS} rows ({why})"
                for (b, why), ls in sorted(unpaired.items())
            ),
        )
    return Built(
        model,
        model.forward,  # the forward the binding is about to replace
        switches=switches,
        stats=stats,
        step=step,
        served=served,
        paired=paired,
        group=group,
    )
