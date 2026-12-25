# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft on gfx950: the spec that routes its steps to the
draft's kernels.

A routed draft step (a block of rows a request, run as a TARGET_VERIFY batch) runs
``_Draft.forward``, which takes and returns what ``DeepseekV4ForCausalLMDSpark.forward``
does. Each batch's step comes from its template's draft host
(``gfx950/t1/draft_host.py`` for one request, the one batch in the tree)::

    host = build(model, hf_config, ctx, batch)   # NotImplementedError: not built
    out = host.forward(plan, input_ids, positions, forward_batch, input_embeds)

``out`` is the ``LogitsProcessorOutput`` SGLang's draft forward returns. A batch
whose host is not built, and any call a host declines (it returns None), runs the
draft's own forward; a built host's first such call is logged with its reason, once
a rank.

The draft's kernels run in captured graphs alone; an eager draft step is the draft's
own forward. A server that captures no decode graph builds no host (``NO_GRAPH``, one
of ``model_blockers``' reasons: a line a rank at the build). On a server that does,
the entry takes a graph capture's call -- the three positional arguments,
``input_embeds`` by keyword at most -- and declines a call with any other argument
(SGLang's eager path passes ``pp_proxy_tensors``), and the host declines a step that
is neither a capture nor a capture's warm-up, whatever its arguments.

The draft's kernels are built beside the target's span launches alone (``serves``):
first, the target model of this process was decided for them
(``layer_launch.serving``: SGLang builds a target before its draft, and the ranks
agreed on that decision; a draft whose target was not decided for them, or not asked
yet, keeps its own forward) -- so the server is the one the span launches are built
for: DSpark at 7 tokens a request, a draft block of 6 rows, plain TP on aiter's MoE.
Then the draft itself (``model_blockers``: the server's decode graphs, the draft's
scheme and block, and of each stage the code path SGLang's stage would take and the
layout of every tensor a launch reads, ``layer_state.draft_blockers``), agreed over
the TP ranks before any kernel is built. A host that is built checks what is known
only later -- the embedding's shard at its first call, the sampler against SGLang's
block, at a graph capture's warm-up that the stages' launches wrote finite values
and set no guard word -- and declines or drops itself. On any other server, and
for any other draft, no kernel is built and every draft step is the draft's own
forward, as without this spec. Nothing of the target model itself is read. Where a
host is built, the build routes the draft step's in-graph attention metadata to its
one launch (``verify_meta.install(draft=True)``). Under the repository's check hook
the build first logs each stage as SGLang loaded it (``stage_facts``): the record
the table of a stage's layouts (``layer_state.DRAFT_TENSORS``) is held against; it
decides nothing.
"""

from __future__ import annotations

import importlib
import json
import logging

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.deepseek_v4 import layer_launch, layer_state
from sgl_amd_mono.deepseek_v4.gfx950.config import MAX_TOKENS

_LOGGER = logging.getLogger(__name__)

TEMPLATE_OF = {1: "t1"}  # batch -> the draft template
ROWS = (
    layer_launch.TOKENS - 1
)  # a draft block's rows a request: the verify's less the anchor
STAGES = 3  # the draft's stages the kernels are built for
BACKEND = "dsv4"  # the attention backend whose KV and step metadata they read
HOST_MODULE = "sgl_amd_mono.deepseek_v4.gfx950.{template}.draft_host"
# rows a step: one request's draft block, as long as the target's verify at most
# (every block the target's spec takes has a width here, so that SGLang routes it)
MAX_ROWS = MAX_TOKENS

# Per launch output against the normal path on the same GPU. What each launch of the draft
# declares, and the name its bound has in the kernel tests (test/kernels/deepseek_v4/
# check_draft_chain.py, check_draft_markov.py, check_draft_ffn.py):
#   embed.x4               bitwise: one rank's shard holds a row, the others add zeros
#   boundary.out           reduction order, against SGLang's fused post + pre + norm on the
#                          same inputs (boundary A and the tail's boundary B)
#   boundary.unfused_x     arithmetic changed on purpose, against the steps SGLang's draft
#                          stage runs there (hc_post and hc_pre -- SGLang's TileLang kernels,
#                          which a recipe server takes for them -- and the norm): the launch
#                          rounds the normed row alone, those steps the collapsed row as well
#   boundary.unfused       reduction order: the residual streams (the post's sums) round at
#                          the same points in both; their rows judged by count
#   boundary.unfused_stat  reduction order: post and comb, fp32 statistics of one dot
#                          product over the 4 streams
#   (the attention core, each step on the output of the step before)
#   attn.fp8               wq_a and wkv, the block-scaled FP8 GEMMs, against the exact sums of
#                          the same codes' products: the scaled FP8 MFMA's sum over a block
#                          is not the exact sum of its 128 products (inferred from gfx950
#                          readings, not from the instruction's definition); the result is
#                          then rounded to bf16
#   attn.step              reduction order: the bf16 GEMM wo_a, and the ring rows the step
#                          writes (the RoPE's FMA contraction)
#   attn.attend            reduction order, and the probabilities' rounding to bf16 before
#                          P.V on top of it: the attention with the sink
#   attn.fp8 (q_norm +     as attn.fp8, behind a norm that is rounded to bf16 before the
#   wq_b)                  GEMM's per-128 quant: a normed value that rounds the other way
#                          (the norm's factor an fp32 value off) can turn its FP8 code or
#                          move its group's scale, so a row may be the rule's with one or
#                          two inputs' codes a step off or one group's scale moved
#   attn.rows              the ring rows from the stage's input: wkv (attn.fp8), then the
#                          norm and the RoPE, each rounded to bf16
#   attn.out               the core in one, from the stage's input to wo_a's output
#   tail.attn_out          wo_b (as attn.fp8) and the sum over the ranks
#   ffn.moe                reduction order (below). The reference does not repeat itself at
#                          this bound's scale: aiter.fused_moe called twice on the same
#                          rows and picks is 4.5e-3 from itself in relative error (gfx950,
#                          the kernel test's rows), where the launch repeats its bytes
#   markov.tokens,         bitwise: the sampled block's tokens are SGLang's, its step logits
#   markov.step_logits     SGLang's bits, the noise counter advanced once. With a NaN among
#                          the logits the launch gives the token SGLang's step gives (as
#                          measured on gfx950 neither side reports it: the guard words say
#                          a wait that timed out, and no kernel looks for a NaN)
#   chain.x4, chain.rows   the chain's end and each stage's ring rows against a chain of the
#                          references: a coarse gate (a chain of right launches drifts per
#                          cents by itself), no bound on a launch
# attn.fp8 and attn.step hold their tensors' relative error; the rows of those lines are
# judged by count -- the values that differ from the reference's, each no further off than a
# bf16 step (a row's relative error weighs a value that rounded the other way by its size).
# Each bound is derived from where the two sides round: the derivations are in the kernel
# tests, which read these values, and the tests' gfx950 runs read inside them. chain.x4 and
# chain.rows are the kernel test's own gates and are not declared.
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "embed.x4.max_abs": 0.0,
        "boundary.out.rel": 1e-3,
        # every value a bf16 step off (a step against its value, rms)
        "boundary.unfused_x.rel": 0.0055,
        "boundary.unfused.rel": 1e-4,
        "boundary.unfused_stat.rel": 3e-5,
        "attn.fp8.rel": 1e-3,
        "attn.step.rel": 5e-4,
        "attn.attend.rel": 1e-3,
        "attn.rows.rel": 2e-3,
        "attn.out.rel": 1e-2,
        "tail.attn_out.rel": 2e-3,
        # the FFN launch's sum against aiter.fused_moe's on the same rows and top-k
        # (A8W4: MXFP8 activations, MXFP4 weights, bf16 sums in another order)
        "ffn.moe.cosine": 0.9999,
        "ffn.moe.rel": 0.015,
        "markov.tokens.max_abs": 0.0,
        "markov.step_logits.max_abs": 0.0,
    },
)

# by file under sglang/ (``f(p)``: a parameter, ``"x"``: a literal); test_contract.py pins them
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    "srt/runtime_context.py": (
        "get_spec",
        "get_parallel",
        "get_exec",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
    "srt/arg_groups/fields/*.py": ("speculative_draft_attention_backend",),
    "srt/model_executor/cuda_graph_config.py": ("Backend", "DISABLED", "decode"),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/speculative/dspark_components/dspark_config.py": (
        "dspark_gamma_from_num_draft_tokens",
    ),
    "srt/models/deepseek_v4_dspark.py": (
        "sample_from_anchor",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
    ),
}


def _tokens_per_request(model) -> int:
    """A draft block's rows a request: gamma, or gamma + 1 without the anchor."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.dspark_components.dspark_config import (
        dspark_gamma_from_num_draft_tokens,
    )

    gamma = dspark_gamma_from_num_draft_tokens(
        int(get_spec().speculative_num_draft_tokens)
    )
    return gamma if getattr(model, "sample_from_anchor", True) else gamma + 1


def _host_module(batch: int):
    """The draft host module of ``batch``'s template."""
    return importlib.import_module(HOST_MODULE.format(template=TEMPLATE_OF[batch]))


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    # the launcher refused what the target's spec does not cover; a server or a draft
    # the draft's kernels are not built for runs the draft's own forward (``_build``)
    return []


class _Draft:
    """One rank's draft hosts by batch, and the draft's own forward."""

    def __init__(self, lm, sglang_forward, hosts: dict, isa: str):
        self.lm, self.sglang_forward, self.hosts, self.isa = (
            lm,
            sglang_forward,
            hosts,
            isa,
        )
        self.seen = set()
        self.declined = {}
        self.said = {}  # batch size -> the reasons of its declined steps, as logged

    def report(self, key, how: str) -> None:
        """Log each routed step's key at its first graph capture (SGLang reports the
        target's captured steps, not a draft runner's)."""
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if not capturing or key in self.seen:
            return
        self.seen.add(key)
        _LOGGER.info(
            "monokernel %s on %s: draft steps of batch size %d x %d tokens in a "
            "captured graph run %s",
            SPEC.name,
            self.isa,
            key.batch_size,
            key.tokens_per_request,
            how,
        )

    def forward(self, plan, *args, **kwargs):
        """``DeepseekV4ForCausalLMDSpark.forward`` for a routed draft step: the step
        batch's host where one is built and takes the call, else the draft's own
        forward on the call as SGLang made it."""
        host = self.hosts.get(plan.key.batch_size)
        if host is not None:
            out = _host_forward(host, plan, *args, **kwargs)
            if out is not None:
                self.report(plan.key, "the draft kernels")
                return out
            count = self.declined.get(plan.key.batch_size, 0) + 1
            self.declined[plan.key.batch_size] = count
            why = _why_declined(host, plan, *args, **kwargs)
            said = self.said.setdefault(plan.key.batch_size, set())
            if why not in said and len(said) < REASONS_SAID:
                # a built host that does not take a step is no silent fallback: each
                # reason is said, at the rank's first step declined for it
                said.add(why)
                _LOGGER.warning(
                    "monokernel %s on %s: draft steps of batch size %d x %d tokens run "
                    "the draft's own forward (%s); said at this rank's first such step",
                    SPEC.name,
                    self.isa,
                    plan.key.batch_size,
                    plan.key.tokens_per_request,
                    why,
                )
        if self.hosts:
            self.report(plan.key, "the draft's own forward")
        return self.sglang_forward(*args, **kwargs)


# the reasons said of a batch size's declined steps, at most (a reason is a sentence of
# the code, not a step's numbers: the cap is for one that is not)
REASONS_SAID = 8


def _host_forward(
    host, plan, input_ids, positions, forward_batch, input_embeds=None, *more, **named
):
    """A draft host's forward on the arguments a graph capture's call of the draft has;
    None for a call with any other (SGLang's eager path passes ``pp_proxy_tensors``),
    which the draft's own forward runs."""
    if more or named:
        return None
    return host.forward(plan, input_ids, positions, forward_batch, input_embeds)


def _why_declined(
    host,
    plan,
    input_ids=None,
    positions=None,
    forward_batch=None,
    input_embeds=None,
    *more,
    **named,
) -> str:
    """Why a built host did not take a call, for the log: the arguments its entry does
    not take, else the host's own reason. Never raises."""
    other = ([f"{len(more)} more positional"] if more else []) + sorted(named)
    if other:
        return "the call has arguments the draft's kernels do not take: " + ", ".join(
            other
        )
    try:
        why = host.why_not(plan, input_ids, positions, input_embeds, forward_batch)
    except Exception as e:  # noqa: BLE001 (a log line: never the step's)
        why = f"its reason could not be read: {type(e).__name__}"
    return why or "the host declined the step"


def model_blockers(model, hf_config) -> list[str]:
    """Why the draft's kernels cannot stand in for the draft as SGLang loaded it ([]
    where they can): the server's decode graphs, the draft's own scheme and block,
    and of each stage the code path SGLang's stage would take and the layout of the
    tensors a launch reads (``layer_state.draft_blockers``), with the stages a reason
    holds for."""
    from sglang.srt.runtime_context import get_parallel, get_spec

    reasons = []
    # the draft's kernels run in captured graphs alone: a server that captures none
    # builds none, decided here from the server's configuration
    if no_decode_graph():
        reasons.append(NO_GRAPH)
    # the kernels read the dsv4 backend's unified KV and step metadata; a draft
    # runner on a backend the operator named for it is not theirs
    named = getattr(get_spec(), "speculative_draft_attention_backend", None)
    if named not in (None, BACKEND):
        reasons.append(
            f"the draft runs on the {named} attention backend "
            f"(--speculative-draft-attention-backend): the kernels read the "
            f"{BACKEND} backend's unified KV"
        )
    if getattr(model, "hc_pre_from_prev_sublayer", False):
        reasons.append("a V4.1 draft (hc_pre_from_prev_sublayer)")
    if not getattr(model, "sample_from_anchor", True):
        reasons.append(
            f"the anchor is not sampled: a block of {ROWS + 1} rows a request (the "
            f"kernels take {ROWS})"
        )
    stages = list(getattr(model, "stages", None) or ())
    if len(stages) != STAGES:
        reasons.append(
            f"{len(stages)} draft stages (the kernels are built for {STAGES})"
        )
    tp, where = get_parallel().tp_size, {}
    for i, stage in enumerate(stages):
        for why in layer_state.draft_blockers(stage, hf_config, tp):
            where.setdefault(why, []).append(i)
    return reasons + [
        f"stages {layer_launch.layer_ranges(at)}: {why}" for why, at in where.items()
    ]


BESIDE = "the target's verify steps do not run the span launches on this server"
NO_GRAPH = (
    "the server captures no decode CUDA graph: the draft's kernels run in captured "
    "graphs alone, and an eager draft step is the draft's own forward"
)


def no_decode_graph() -> bool:
    """Whether this server is known to capture no decode-phase CUDA graph, as
    SGLang's binding reads it (``binding._capture_keys``); False where the
    configuration cannot be read (a tool, a test): a server's configuration, one on
    every rank."""
    try:
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.runtime_context import get_exec

        graph = get_exec().graph.cuda_graph_config
        return graph is None or graph.decode.backend == Backend.DISABLED
    except Exception:  # noqa: BLE001 (not known: no reason of its own)
        return False


def serves(model, hf_config) -> tuple[bool, list[str]]:
    """(whether this server's draft steps run the draft's kernels, this rank's reasons
    why not). Only beside the target's span launches: where this process's target
    was decided for them (``layer_launch.serving``, the ranks' agreed answer: one on
    every rank), which also says that the server's configuration is the one the
    kernels are built for. Then what a rank finds of its draft -- a condition that
    cannot be read included: it does not pass, and is never a failed start -- agreed
    over the TP group in one CPU collective, which every rank of such a server makes
    whatever it found, so that the ranks build alike. The TP group itself is read
    unguarded (as ``layer_launch.serves`` reads it: a rank that answered without
    the vote would leave the others waiting in it)."""
    from sglang.srt.runtime_context import get_parallel

    if not layer_launch.serving():
        return False, [BESIDE]
    try:
        why = model_blockers(model, hf_config)
    except Exception as e:  # noqa: BLE001 (it does not pass)
        text = f"the draft's conditions cannot be read: {type(e).__name__}: {e}"
        why = [text[:300]]
    p = get_parallel()
    group = p.tp_group.cpu_group if p.tp_size > 1 else None
    if layer_launch._agree(not why, group):
        return True, []
    return False, why or ["another rank's draft does not take the draft's kernels"]


def _recorded(read):
    """What ``read`` returns, or why it could not be read (a record never fails)."""
    try:
        return read()
    except Exception as e:  # noqa: BLE001 (a record for the log)
        return {"not recorded": f"{type(e).__name__}: {e}"}


def _moe_facts(moe, index: int, rank: int) -> dict:
    meta = layer_state.moe_state(moe, layer=index, rank=rank)[1]
    hung = {}
    for name, parameter in moe.named_parameters():
        plain = {
            k: v
            for k, v in getattr(parameter, "__dict__", {}).items()
            if isinstance(v, (bool, int, float, str))
        }
        if plain:
            hung[name] = plain
    meta["param_attrs"] = hung  # the loader's marks on the MoE's tensors
    return meta


def stage_facts(stage, index: int, rank: int) -> dict:
    """A draft stage as SGLang loaded it, said as ``layer_state`` says a layer of the
    target: of the attention half and of the MoE, every tensor's shape and dtype by
    its name in SGLang's module, the plain attributes the loader hung on the
    parameters (``is_shuffled``, ``format_ue8m0``), and the modules' plain facts
    (wo_b's too: where its output is summed)."""
    return {
        "stage": index,
        "rank": rank,
        "attn": _recorded(
            lambda: layer_state.attn_state(stage, layer_id=index, rank=rank)[1]
        ),
        "wo_b": _recorded(lambda: layer_state._facts(stage.self_attn.wo_b)),
        "moe": _recorded(lambda: _moe_facts(stage.mlp, index, rank)),
    }


def _log_stages(model) -> None:
    """Under the repository's check hook: each stage as loaded, a line a stage on
    every rank. It is the record the table of a stage's layouts is held against; it
    decides nothing."""
    try:
        from sglang.srt.runtime_context import get_parallel

        rank = _recorded(lambda: int(get_parallel().tp_rank))
        for i, stage in enumerate(getattr(model, "stages", None) or ()):
            _LOGGER.info(
                "monokernel %s: stage %d as loaded: %s",
                SPEC.name,
                i,
                json.dumps(stage_facts(stage, i, rank), sort_keys=True, default=str),
            )
    except Exception as e:  # noqa: BLE001 (a record for the log)
        _LOGGER.info(
            "monokernel %s: the stages as loaded were not recorded (%s: %s)",
            SPEC.name,
            type(e).__name__,
            e,
        )


def _build(model, hf_config, ctx) -> _Draft:
    if layer_launch.check_mode() == "every":
        _log_stages(model)
    serving, why = serves(model, hf_config)
    if not serving:
        _LOGGER.info(
            "monokernel %s: the draft's own forward (%s)", SPEC.name, "; ".join(why)
        )
        return _Draft(model, model.forward, {}, ctx.isa)
    tokens = _tokens_per_request(model)
    hosts, notes = {}, []
    for w in ctx.widths:
        b = w // tokens
        if w % tokens or b not in TEMPLATE_OF or b in hosts:
            continue
        try:
            hosts[b] = _host_module(b).build(model, hf_config, ctx, batch=b)
        except NotImplementedError as e:
            notes.append(f"{b}: {e}")
    if hosts:
        # the draft step's in-graph attention metadata in one launch (it holds itself
        # against SGLang's build at its first eager call, and keeps SGLang's where
        # they differ); the target's build routes its own verify steps'
        from sgl_amd_mono.deepseek_v4 import verify_meta

        verify_meta.install(draft=True)
    _LOGGER.log(
        logging.WARNING if notes else logging.INFO,
        "monokernel %s: draft kernels at batches %s%s",
        SPEC.name,
        sorted(hosts),
        f"; the draft's own forward at batches {'; '.join(notes)}" if notes else "",
    )
    return _Draft(model, model.forward, hosts, ctx.isa)


SPEC = MonoSpec(
    name="deepseek_v4_dspark_draft_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=tuple(range(1, MAX_ROWS + 1)),
            tp_sizes=(8,),
            resident_blocks=BLOCKS,
        )
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    # None of its own: SGLang would hold a draft runner's attention backend to a
    # requirement here at its first routed step and refuse the server, where the
    # draft's own forward served it before this spec. The draft's decision holds the
    # backend instead (``model_blockers``, and the host at its first step)
    requires=Requirements(),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    tokens_per_request=_tokens_per_request,
)
