# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft at batch 1 (one request, a block of 6 rows): the draft host
``deepseek_v4/draft.py`` builds::

    host = build(model, hf_config, ctx, batch)     # NotImplementedError: the draft's own forward
    out = host.forward(plan, input_ids, positions, forward_batch, input_embeds)
                                                   # LogitsProcessorOutput, or None: the draft's own

Two parts:

- the draft's three stages in five launches each (``draft_stage.py``; SGLang's stage makes about 32). They
  run in captured graphs alone: a step that is neither a graph capture nor a capture's warm-up -- an eager
  step of real tokens -- is the draft's own forward (``EAGER``), and a server that captures no decode graph
  builds no host (``deepseek_v4/draft.py``). The first routed step is the graph runner's warm-up: the ranks
  first agree on the embedding's shards, which SGLang attached after the build (``DraftStages.resolve``); then
  it runs SGLang's forward and the launches on the same rows; every rank agrees, or batch 1 runs the draft's
  own forward for the server's life. The warm-up's batch says that no row is a real token and SGLang's sums
  over the ranks return zeros there, so there is nothing to hold values against: the check holds that every
  value the launches wrote is finite and that no launch set a guard word, and its log line says that the
  values were not compared.
- the sampled Markov block in one launch (``deepseek_v4/draft_sampler.py``), installed here: the
  sampler is not part of the draft's forward (SGLang's ``bind_dspark_draft_strategy`` asks the
  draft's ``_megakernel`` entry for it at the graph tail). It checks itself bit for bit against
  SGLang's block on every rank before the graphs are captured.

The stages round where SGLang's draft forward does not, and no step compares their values with it: each
launch is held to the SGLang operator it stands in for by the kernel tests, and the gate of the chain is the
acceptance rate.
"""

import logging

import torch

_LOGGER = logging.getLogger(__name__)

ROWS = 6  # a draft block: gamma rows a request (sample_from_anchor)
NAME = "deepseek_v4_dspark_draft_hip"
EAGER = "an eager step of real tokens: the draft's kernels run in captured graphs alone"
BACKEND = (
    "dsv4"  # the attention backend whose unified KV and step metadata the launches read
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v4_dspark.py": (
        "sample_from_anchor",
        "hc_pre_from_prev_sublayer",
        "stages",
    ),
    "srt/models/deepseek_v4.py": (
        "wq_a",
        "wkv",
        "wq_b",
        "wo_a",
        "wo_b",
        "q_norm",
        "kv_norm",
        "_local_attn_sink",
        "n_local_heads",
        "freqs_cis",
        "layer_id",
        "hc_cfg",
        "self_attn",
        "mlp",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": ("get_unified_kv",),
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "forward_metadata",
        "core_attn_metadata",
        "unified",
        "swa_loc",
        "token_to_kv_pool",
    ),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/model_executor/model_runner_components/attention_backend_setup.py": (
        "decode_attention_backend_str",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "tp_rank",
        "tp_size",
        "attention_backends",
    ),
    "srt/distributed/parallel_state.py": ("cpu_group", "attn_cp_size"),
}


def _agree(ok: bool) -> bool:
    """Every TP rank's ``ok`` (MIN over the TP CPU group): a collective, every rank calls it at the same point."""
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    return bool(flag.item())


# the forward_batch fields that say how many of a step's rows are real tokens: SGLang's padding masks read them
# (the attention's slices, the MoE top-k's padded-region mask)
NON_PADDED_INTS = ("global_num_token_non_padded_cpu",)
NON_PADDED_TENSORS = ("num_token_non_padded", "global_num_token_non_padded")


def _says_padding(forward_batch, rows: int) -> bool:
    """Whether the batch says that fewer than ``rows`` of the step's rows are real tokens (read only: nothing of
    SGLang's batch is written). SGLang's draft layers then skip the other rows -- they zero their attention's
    output and mask the MoE's picks -- while the launches compute every row."""
    for name in NON_PADDED_INTS:
        if not hasattr(forward_batch, name):
            continue
        v = getattr(forward_batch, name)
        # None too: SGLang's attention reads an unset count as no real row (``if real_num_tokens:``)
        if v is None or (isinstance(v, int) and not isinstance(v, bool) and v < rows):
            return True
    for name in NON_PADDED_TENSORS:
        t = getattr(forward_batch, name, None)
        if isinstance(t, torch.Tensor) and t.numel() == 1 and int(t.item()) < rows:
            return True
    return False


def _backend_why_not() -> str | None:
    """Why this step's attention backend is not the launches' (None: it is): the draft runner's decode backend, read
    as SGLang's dispatch reads it at a step (a draft runner may run another one than the server's). One on every
    rank: a server's configuration."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import attention_backends

    _, configured = attention_backends()
    name = (
        getattr(get_attn_backend(), "decode_attention_backend_str", None) or configured
    )
    if name == BACKEND:
        return None
    return f"the draft's steps run on the {name} attention backend; the launches read the {BACKEND} backend's unified KV"


def _in_a_capture(forward_batch, rows: int) -> bool:
    """Whether a step is a graph capture's: the capture itself, or its warm-up, whose batch says that rows of the
    step are no real tokens. The same on every rank (the ranks capture together, on one batch)."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True
    return _says_padding(forward_batch, rows)


def _ring_rows(model, rows: int) -> list:
    """Copies of the ring rows this step writes in each stage's pool (the backend's ``swa_loc``)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    be = get_attn_backend()
    loc = be.forward_metadata.core_attn_metadata.unified.swa_loc[:rows].long()
    loc = loc[loc >= 0]
    pool = be.token_to_kv_pool
    return [
        pool.get_unified_kv(int(s.self_attn.layer_id))[loc].clone()
        for s in model.stages
    ]


class DraftHost:
    """One rank's batch-1 draft forward: the stages' launches once the first step agreed."""

    def __init__(self, model, stages):
        self.model, self.stages = model, stages
        # SGLang's own forward: the binding installs the routed forward on the instance after build
        self.stock = model.forward
        self.checked = False
        self.served = 0
        self.why = ""

    def why_not(self, plan, input_ids, positions, input_embeds, forward_batch=None):
        """Why this call runs the draft's own forward, or None. Depends only on what every rank
        sees alike (the first call's check is collective)."""
        k = plan.key
        if self.stages is None:
            return f"the stages are off ({self.why})"
        if k.batch_size != 1 or k.tokens_per_request != ROWS:
            return (
                f"{k.batch_size} x {k.tokens_per_request} rows (built for 1 x {ROWS})"
            )
        if input_embeds is not None:
            return "input_embeds given"
        if (
            tuple(input_ids.shape) != (ROWS,)
            or tuple(positions.shape) != (ROWS,)
            or positions.dtype != torch.int64
        ):
            return f"input_ids {tuple(input_ids.shape)}, positions {tuple(positions.shape)} {positions.dtype}"
        if not _in_a_capture(forward_batch, ROWS):
            return EAGER
        return None

    def forward(self, plan, input_ids, positions, forward_batch, input_embeds=None):
        if (
            self.why_not(plan, input_ids, positions, input_embeds, forward_batch)
            is not None
        ):
            return None
        if not self.checked:
            # before anything is launched: the backend this runner's steps run on (known at a step, not at the
            # build). Another one than the launches read: the draft's own forward for the server's life, said
            # once -- never a refusal
            why = _backend_why_not()
            if why is not None:
                self.checked, self.why, self.stages = True, why, None
                _LOGGER.warning(
                    "monokernel %s: the draft's stages stay SGLang's at batch 1 (%s)",
                    NAME,
                    why,
                )
                return None
            x4 = self._check(input_ids, positions, forward_batch)
        else:
            x4 = self.stages.forward(input_ids, positions, forward_batch)
        if x4 is None:
            return None
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        self.served += 1
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x4)

    def _check(self, input_ids, positions, forward_batch):
        """The first routed step, a graph capture's warm-up (``why_not`` leaves no other eager step
        to the launches): SGLang's forward, then ours on the same rows (ours rewrite the ring rows
        SGLang wrote, at the same slots). Every rank agrees, or the stages are dropped for good
        (and SGLang's forward runs this step again: it rewrites the rows). No value is compared,
        and the line says so: what is held is that every value the launches wrote is finite and
        that no launch set a guard word.

        Before any launch the ranks agree on the embedding's shards (``DraftStages.resolve``, a
        collective of its own, outside what a rank may raise in below): the embedding launch sums
        over the ranks, and one rank on SGLang's embedding would leave the others waiting in it."""
        self.checked = True
        ok, why, got = False, "", None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            why = "no eager step before the graph capture"
        else:
            self.stages.resolve()
            try:
                # SGLang's forward on the call's batch as it is (nothing of the batch is written), then the
                # launches on the same rows
                want = (
                    self.stock(input_ids, positions, forward_batch)
                    .hidden_states.detach()
                    .clone()
                )
                got = self.stages.forward(input_ids, positions, forward_batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                rings_got = _ring_rows(self.model, ROWS)
                errs = self.stages.errors()
                bad = {
                    n: e
                    for n, e in errs.items()
                    if (e if isinstance(e, int) else any(e))
                }
                fin = bool(torch.isfinite(got).all()) and all(
                    bool(torch.isfinite(g).all()) for g in rings_got
                )
                # the graph runner's warm-up: the batch says that rows of the step are no real tokens, which
                # SGLang's layers skip, and SGLang's sums over the ranks return zeros there by design
                # (custom_all_reduce.py's warm-up branch). No value to hold the launches' against: what is
                # left is that every value they wrote is finite and that no launch set a guard word
                ok = fin and not bad
                why = (
                    "values not compared: the batch says that rows of the step are no real tokens (a graph "
                    f"capture's warm-up), which SGLang's forward skips; finite {fin}; guard {errs}"
                )
                fm = getattr(forward_batch, "forward_mode", None)
                why += (
                    f"; batch: mode {getattr(fm, 'name', fm)}, bs {getattr(forward_batch, 'batch_size', None)}, "
                    f"|ours| {float(got.float().norm()):.3g}, |SGLang's| {float(want.float().norm()):.3g}"
                )
            except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
                ok, why = False, f"{type(e).__name__}: {e}"
        if _agree(ok):
            _LOGGER.info(
                "monokernel %s: the draft's stages run their launches at batch 1 (first step: %s)",
                NAME,
                why,
            )
            return got
        _LOGGER.warning(
            "monokernel %s: the draft's stages stay SGLang's at batch 1 (first step on this or another rank: %s)",
            NAME,
            why,
        )
        self.why, self.stages = f"first step: {why}", None
        return None

    def errors(self) -> dict:
        return {} if self.stages is None else self.stages.errors()


def build(model, hf_config, ctx, batch: int) -> DraftHost:
    """Install the Markov block's entry (every batch); build the batch-1 stages (a collective:
    every rank, the spec's order)."""
    from sgl_amd_mono.deepseek_v4 import draft_sampler

    draft_sampler.install(model, ctx.deadline_s)
    if batch != 1:
        raise NotImplementedError(f"the t1 draft host serves batch 1, not {batch}")
    if getattr(model, "hc_pre_from_prev_sublayer", False):
        raise NotImplementedError("a V4.1 draft (hc_pre_from_prev_sublayer)")
    if not getattr(model, "sample_from_anchor", True):
        raise NotImplementedError(
            "sample_from_anchor is off: 7 rows a request (built for 6)"
        )
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if int(getattr(p, "attn_cp_size", 1) or 1) > 1:
        # CP splits the attention (and, with --enable-cp-decode-attn-tp, re-slices the heads at decode)
        raise NotImplementedError(
            f"context-parallel attention (attn_cp_size {p.attn_cp_size}): built for TP8's 16 heads a rank"
        )
    from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed

    stages, why, copies = None, "", {}
    try:
        from sgl_amd_mono.deepseek_v4.gfx950.t1.draft_stage import DraftStages

        stages = DraftStages(
            model,
            hf_config,
            ctx.deadline_s,
            copies,
            p.tp_rank,
            p.tp_size,
            p.tp_group.cpu_group,
        )
    except ExchangeFailed:
        # a rank that failed inside a peer set-up: the other ranks are in that set-up's exchange, not at
        # the agreement below, which would be another collective than theirs. The server stops
        raise
    except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
        why = f"{type(e).__name__}: {e}"
    if not _agree(stages is not None):
        raise NotImplementedError(
            f"the draft stages did not build on this or another rank ({why or 'another rank'})"
        )
    # the build is told of the stages' weight copies once every rank has built them: stages that this
    # or another rank refused keep none
    ctx.copies.update(copies)
    return DraftHost(model, stages)
