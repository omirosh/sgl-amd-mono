# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8's MTP draft on gfx950: its spec and forward (RFC #43949).

The NEXTN draft (``Qwen3_5ForCausalLMMTP``, one attention layer with Qwen3.8's MoE)
runs its own steps: the draft extend over each request's verify rows
(DRAFT_EXTEND_V2, R requests x the draft tokens) and the chain's draft decode steps
(DECODE, R x 1). Monokernel API version 1 routes a draft model by the target's verify
key, which the draft never runs, so at build the spec puts a wrapper in front of the
model's forward (before the runtime installs its own over it) that routes the
draft's own steps by forward mode, rows and the presence of their inputs alone: a
captured graph replays the decision made at capture, as a routed step does. It
relies on every draft call site calling the instance attribute ``model.forward``
(pinned by a unit test). SGLang's capture check skips a draft runner
(sgl-project/sglang#53137), so this module logs each draft key the first time it
launches.

A routed step of 1 to 8 rows is ``Qwen3_5ForCausalLMMTP.forward`` with the target's
layer tail launch, K2 (o_proj, the residual add, the post-attention norm, the router,
the shared and the routed experts), in place of the draft layer's o_proj and MoE:
SGLang runs the input fusion (fc over the normed embedding and target hidden rows),
the input norm, the attention, the final norm and the logits. The attention writes
the draft's KV cache as on SGLang's path and K2 keeps no state, so every other step
(more rows, input embeddings, no hidden states) runs SGLang's forward. The weights
are SGLang's, read in place; the draft has its own guard block and peer buffer.

The draft gets 1-D positions (the target, Qwen3.8's mrope positions), and SGLang's
mrope runs a 1-D position as its native torch rope, about 20 kernels a step. A
routed step gives the rope the same text position on the 3 mrope axes (a stride-0
view), so it runs the target's fused Triton rope; the rotation is the same.

SGLang replicates the input fusion fc (a [hidden, 2 hidden] bf16 GEMM, 268 MB a
rank): each rank reads all of it in each draft step. In a routed step each rank
multiplies its own 1/TP of fc's input columns (a copy made at build) and one TP
all-reduce sums the partials, as a row-parallel linear does. Check mode compares
the sum with SGLang's fc ("fc"). A quantized fc or an fc with a bias stays SGLang's.
Check mode (``SGLANG_AMD_MONO_CHECK``, eager) compares each routed K2 with SGLang's
tail on the same input, as for a target layer ("k2", layer 0). Fault injection arms
the target's launches only.

A draft whose config is not Qwen3.8's keeps SGLang's forward (Qwen3.5-A17B's draft
has the same architecture): the spec requires Qwen3.8's config fields.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )

from sgl_amd_mono.qwen38_a95b_mxfp4 import HF_CONFIG
from sgl_amd_mono.qwen38_a95b_mxfp4 import spec as target
from sgl_amd_mono.qwen38_a95b_mxfp4.gfx950 import layout as L

logger = logging.getLogger(__name__)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Requirements",
    ),
    "srt/models/qwen3_5_mtp.py": (
        "Qwen3_5ForCausalLMMTP",
        "model",
        "fc",
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "lm_head",
        "logits_processor",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
    ),
    "srt/models/qwen3_5.py": (
        "layers",
        "start_layer",
        "embed_tokens",
        "norm",
        "input_layernorm",
        "post_attention_layernorm",
        "rotary_emb",
    ),
    "srt/layers/rotary_embedding/mrope.py": ("mrope_section",),
    "srt/layers/linear.py": ("weight", "bias", "quant_method"),
    "srt/layers/quantization/unquant.py": ("UnquantizedLinearMethod",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
    "srt/model_executor/forward_batch_info.py": (
        "spec_info",
        "forward_mode",
        "batch_size",
        "mm_input_embeds",
    ),
    # ForwardMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_draft_extend_v2",
        "is_decode",
    ),
    "srt/speculative/*.py": ("hidden_states",),
    "srt/runtime_context.py": ("get_parallel",),
}


def _tokens_per_request(model) -> int:
    """The draft never runs the served verify keys: one token a request serves
    the captured batch sizes, whose widths the startup log names."""
    return 1


class _Draft:
    """The draft's K2 launches and its forward. ``_k2`` reads ``k2_keys``,
    ``k2_scratch``, ``peer``, ``rank`` and ``epoch``."""

    _core = staticmethod(target._Built._core)
    _k2 = target._Built._k2

    def __init__(self, lm, rank, k2_keys, k2_scratch, epoch, peer, fc=None):
        """``fc``: this rank's fc columns, their offset and the TP all-reduce
        (``_fc_slice``); None: SGLang's fc."""
        self.lm, self.rank, self.fc = lm, rank, fc
        self.k2_keys, self.k2_scratch = k2_keys, k2_scratch
        self.epoch, self.peer = epoch, peer
        self.widths = {w for w, *_ in k2_keys}
        m = lm.model
        rope = m.layers[m.start_layer].rotary_emb
        self.mrope = bool(getattr(rope, "mrope_section", None))
        self.check_layers = os.environ.get("SGLANG_AMD_MONO_CHECK") == "1"
        self.seen: set = set()

    def takes(self, input_ids, forward_batch, input_embeds=None) -> bool:
        """Whether K2 runs this step's tail: static properties of the step only
        (mode, rows, the presence of its inputs), so graph-capture safe."""
        fb = forward_batch
        mode = fb.forward_mode
        return (
            (mode.is_draft_extend_v2() or mode.is_decode())
            and int(input_ids.numel()) in self.widths
            and input_embeds is None
            and fb.mm_input_embeds is None
            and fb.spec_info is not None
            and fb.spec_info.hidden_states is not None
        )

    def step(self, input_ids, positions, forward_batch):
        """``Qwen3_5ForCausalLMMTP.forward`` with K2 as the draft layer's tail."""
        lm, fb = self.lm, forward_batch
        m = lm.model
        s = int(input_ids.numel())
        key = (fb.forward_mode.name, int(fb.batch_size), s)
        if key not in self.seen:
            self.seen.add(key)
            logger.info("monokernel qwen38_a95b_mxfp4 MTP draft runs %s", key)
        e = lm.pre_fc_norm_embedding(m.embed_tokens(input_ids))
        h = lm.pre_fc_norm_hidden(fb.spec_info.hidden_states)
        if h.shape[0] != s:
            # SGLang's slot: a captured draft extend pads the embedding rows only
            slot = h.new_zeros((s, h.shape[1]))
            rows = min(h.shape[0], s)
            slot[:rows] = h[:rows]
            h = slot
        layer = m.layers[m.start_layer]
        check = (
            fb
            if self.check_layers and not torch.cuda.is_current_stream_capturing()
            else None
        )
        x = torch.cat([e, h], dim=-1)
        if self.fc is None:
            h, _ = lm.fc(x)
        else:
            w, lo, all_reduce = self.fc
            h = all_reduce(torch.nn.functional.linear(x[:, lo : lo + w.shape[1]], w))
            if check is not None:
                from sgl_amd_mono.qwen38_a95b_mxfp4 import check as numerics

                ref = {"out": lm.fc(x)[0]}
                numerics.compare("fc", layer.layer_id, s, ref, {"out": h})
        if self.mrope and positions.ndim == 1:
            # the Triton rope reads a token stride of 1
            positions = positions.contiguous().expand(3, -1)
        self.epoch[:1].add_(1)
        core = self._core(layer, positions, layer.input_layernorm(h), fb)
        out, res = self._k2(0, layer, core, h, s, check)
        h, _ = m.norm(out, res)
        return lm.logits_processor(input_ids, h, lm.lm_head, fb)

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **kw
    ):
        """A step the runtime routes (the draft never runs the served verify keys):
        K2's tail, or SGLang's forward."""
        if self.takes(input_ids, forward_batch, input_embeds):
            return self.step(input_ids, positions, forward_batch)
        lm = self.lm
        return type(lm).forward(
            lm, input_ids, positions, forward_batch, input_embeds, **kw
        )


def _route_draft_steps(model, draft: _Draft) -> None:
    """The draft-step wrapper in front of the model's forward (see the module
    docstring); every other step runs the forward it wraps. Runs in build, so the
    runtime's forward wraps this one."""
    standard = model.forward

    # Graph runners inspect the original parameters to select forward arguments.
    @functools.wraps(standard)
    def forward(*args, **kwargs):
        # (input_ids, positions, forward_batch, input_embeds=None, ...)
        ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        fb = kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]
        embeds = kwargs.get("input_embeds", args[3] if len(args) > 3 else None)
        if draft.takes(ids, fb, embeds):
            pos = kwargs["positions"] if "positions" in kwargs else args[1]
            return draft.step(ids, pos, fb)
        return standard(*args, **kwargs)

    model.forward = forward


def _fc_slice(fc, p):
    """This rank's 1/TP of fc's input columns (a copy), their offset and the TP
    all-reduce; None for a quantized fc or an fc with a bias."""
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )

    w = fc.weight
    plain = type(fc.quant_method).__name__ == "UnquantizedLinearMethod"
    if not plain or fc.bias is not None or w.shape[1] % p.tp_size:
        return None
    k = w.shape[1] // p.tp_size
    lo = p.tp_rank * k
    return w[:, lo : lo + k].contiguous(), lo, tensor_model_parallel_all_reduce


def _build(model, hf_config, ctx) -> _Draft:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.qwen38_a95b_mxfp4.gfx950 import layer as k2

    target._writable_flydsl_cache()
    p = get_parallel()
    m = model.model
    layer = m.layers[m.start_layer]
    device = layer.input_layernorm.weight.device
    (oq, oh), fse = target._format(layer.o_proj), target._fse(layer.mlp)
    eps = layer.post_attention_layernorm.variance_epsilon
    keys = {
        (w, fse, oq, oh): k2.K2Build(tokens=w, eps=eps, fse=fse, oq=oq, oh=oh)
        for w in range(1, L.MAX_TOKENS + 1)
    }
    draft = _Draft(
        model,
        p.tp_rank,
        keys,
        target._scratch(keys, k2.scratch_bytes, device),
        target._guard(device, ctx.deadline_s),
        target._peer(k2.peer_buffer_bytes(), p, device),
        _fc_slice(model.fc, p),
    )
    launches = [k2.build(k) for k in keys.values()]
    start = len(launches) * p.tp_rank // p.tp_size
    for launch in launches[start:] + launches[:start]:
        target._compile_only(launch)
    torch.cuda.synchronize()
    _route_draft_steps(model, draft)
    logger.info(
        "monokernel qwen38_a95b_mxfp4 MTP draft: K2 runs the draft layer's tail in "
        "draft extend and draft decode steps of 1 to %d rows (fused shared expert "
        "%s), routed by the spec's wrapper of the draft's forward; %s; each key "
        "logs 'MTP draft runs' at its first launch",
        L.MAX_TOKENS,
        "on" if fse else "off",
        f"fc split over {p.tp_size} ranks" if draft.fc else "SGLang's fc",
    )
    return draft


SPEC = MonoSpec(
    name="qwen38_a95b_mxfp4_mtp_draft_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=tuple(range(1, L.MAX_TOKENS + 1)),
            tp_sizes=(L.TP,),
            resident_blocks=L.BLOCKS,
        )
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    # a draft with another model's config keeps SGLang's forward
    requires=Requirements(hf_config=HF_CONFIG),
    numerics=target.NUMERICS,
    model_disable_reasons=target._model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    tokens_per_request=_tokens_per_request,
)
