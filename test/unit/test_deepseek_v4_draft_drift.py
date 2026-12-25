"""The SGLang methods DeepSeek-V4-Pro's DSpark draft kernels stand in for, pinned by
source digest on SGLang 17c0bb6bf2.

``gfx950/t1/draft_host.py`` runs the draft's forward
(``draft_stage.py``: the embedding launch, the stages' launches, SGLang's final
hc_post) and ``deepseek_v4/draft_sampler.py`` the sampled Markov block, in place of
the methods below. ``SGLANG_READS`` catches a rename; a changed branch in one of these
changes what the draft step must compute and is caught only here. The digests are of
the source text (no SGLang module is imported). When one fails: read the SGLang change
next to the stand-in named below, update it if a routed draft step is affected, then
put the new digest here in the same commit.

Listed are definitions in the files of this model family and of the DSpark draft
(``srt/speculative/dspark_components/``, ``srt/kernel_plugins/nvidia/dspark_binding.py``).
A definition on a launch's path in a file that other models use as well -- for one,
the embedding the first launch reads -- is not listed: its source changes with those
models. The package's README names those (Files, Tests).
"""

import ast
import hashlib
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import pytest

ROOT = Path(find_spec("sglang").origin).resolve().parent

PINNED = {
    ("srt/models/deepseek_v4_dspark.py", "DeepseekV4ForCausalLMDSpark.forward"): (
        "04db474daad8da7e",
        "draft_host.DraftHost.forward (on HIP: _forward_impl alone, the result as "
        "LogitsProcessorOutput(hidden_states=x4))",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DeepseekV4ForCausalLMDSpark._forward_impl"): (
        "317a213870ccab77",
        "draft_stage.DraftStages.forward (embed, the three stages in order, x4 returned "
        "without hc_pre_from_prev_sublayer's combine)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DeepseekV4ForCausalLMDSpark.forward_embed"): (
        "70d55cc50a1a73b4",
        "draft_embed.EmbedLaunch (the target's embedding, attached later)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DeepseekV4ForCausalLMDSpark._expand_hc"): (
        "f947da4040878ac8",
        "draft_embed.EmbedLaunch's four stream stores (the repeat to [S, 4, H])",
    ),
    # SGLang #55025: refuses an --lm-head-vp-size group wider than one attention replica
    # before it attaches the two modules; what it attaches and when are unchanged
    (
        "srt/models/deepseek_v4_dspark.py",
        "DeepseekV4ForCausalLMDSpark.attach_shared_modules",
    ): (
        "da7280dda82f1915",
        "draft_embed.EmbedLaunch.resolve (the embedding read at the first call, after this)",
    ),
    # the shard and the group of ranks the Markov launch runs over. SGLang #55025: the
    # group is the LM head's own, an --lm-head-vp-size one included; the sampler reads
    # both from the head and keeps SGLang's block unless that group is 8 ranks wide
    ("srt/models/deepseek_v4_dspark.py", "DSparkV4MarkovHead.configure_tp_shard"): (
        "2c4f6b2bec16dbcd",
        "draft_sampler.why_not and _Sampler (the shard's range and width, the group "
        "the launch's ranks hand off over)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DSparkAttention.forward"): (
        "7d6d0dd1563170d0",
        "draft_attn (t1): q_norm, wq_b, RoPE, the kv write, the SWA attention with "
        "the sink, the inverse RoPE, wo_a; wo_b and its sum in draft_stage's tail",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DSparkAttention._compute_q"): (
        "9374d2e03fd8b544",
        "draft_attn (t1): the query after q_norm and wq_b -- each head's RMS norm and "
        "RoPE in one step (fused_q_norm_rope with the norm: the draft's q_head_norm), "
        "which the launch's swa group computes (_q_head_norm_rope)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DSparkAttention._store_block_kv"): (
        "14f7214c9eeed3a8",
        "draft_attn's kv group (norm + RoPE into the ring at unified.swa_loc)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "_resolve_dspark_pool"): (
        "40327a929bb6d5fc",
        "draft_stage / draft_host: the ring from get_attn_backend().token_to_kv_pool",
    ),
    ("srt/models/deepseek_v4_platform_stage.py", "NonCudaDSparkMixin.forward"): (
        "e90ca949bf16ead1",
        "draft_stage.DraftStages.forward (the same steps in five launches a stage, "
        "the core in place of self_attn up to wo_a)",
    ),
    ("srt/models/deepseek_v4_platform_stage.py", "NonCudaDSparkMixin._hc_pre_block"): (
        "be36995ee1c9f164",
        "draft_stage's boundary A / tail (the stage launch's fused boundary)",
    ),
    ("srt/models/deepseek_v4_platform_stage.py", "NonCudaDSparkMixin._hc_post_block"): (
        "906fda8aaeb2f485",
        "draft_stage's boundary A / tail",
    ),
    ("srt/models/deepseek_v4_platform_stage.py", "NonCudaDSparkMixin._run_ffn"): (
        "266a2f6017fc2199",
        "draft_stage's FFN (the t1 experts' launches at 6 rows)",
    ),
    # SGLang #53221: the NPU's returns moved behind `_model_ops`, which is None off
    # NPU; what a HIP server runs is unchanged
    ("srt/models/deepseek_v4_mhc.py", "post"): (
        "0f24236b372ed045",
        "draft_stage's final hc_post (called as is)",
    ),
    ("srt/speculative/dspark_components/dspark_draft.py", "draft_markov_block"): (
        "1b9cc7b9ca993493",
        "draft_markov (the six steps, the noise counter, the step logits it writes)",
    ),
    ("srt/kernel_plugins/nvidia/dspark_binding.py", "bind_dspark_draft_strategy"): (
        "abddbed538834365",
        "draft_sampler._factory (the keywords it is called with, megakernel_agree)",
    ),
    (
        "srt/speculative/dspark_components/dspark_draft_sampler.py",
        "DsparkDraftSampler._markov_block",
    ): (
        "7be2b71c8b22a5b0",
        "draft_sampler._Sampler.step (the base logits as here, then the launch in place "
        "of draft_markov_block: the tokens into the sampler's out, the step logits)",
    ),
    ("srt/models/deepseek_v4.py", "MqaAttentionBase._normalize_q_lora"): (
        "2ac0c682b160fdf7",
        "draft_attn (t1): the q norm between wq_a and wq_b",
    ),
    ("srt/models/deepseek_common/amd/deepseek_v4_hip.py", "q_norm_for_wq_b"): (
        "be33687bdbf49277",
        "draft_attn (t1): that q norm on HIP (the plain q_norm, or the fake-quant "
        "route)",
    ),
    ("srt/models/deepseek_v4.py", "_apply_wo_a_bf16_matmul"): (
        "4b6b43bbdd8f0cfe",
        "draft_attn (t1): the grouped wo_a in BF16",
    ),
    ("srt/speculative/dspark_components/dspark_draft.py", "_draft_step"): (
        "ef7317a92b8d0392",
        "draft_markov: one of the block's six steps (the bias or the fold, the "
        "activation, the shard's gather, the sampling op's arguments)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DSparkV4MarkovHead.step_bias"): (
        "7dfe7879946a6b2f",
        "draft_markov: a step's bias (the previous token's row through markov_w2, on "
        "the rank's shard)",
    ),
    ("srt/models/deepseek_v4_dspark.py", "DSparkV4MarkovHead.get_prev_embeddings"): (
        "92556be513843d8d",
        "draft_markov: a step's bias (the previous token's row that step_bias reads)",
    ),
}


@lru_cache(maxsize=None)
def _definitions(file: str) -> dict:
    """The source of every function of ``file``, by its name (``Class.method``)."""
    text = (ROOT / file).read_text()
    found = {}
    for node in ast.parse(text).body:
        owned = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for f in owned:
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[prefix + f.name] = ast.get_source_segment(text, f)
    return found


def _digest(file: str, name: str) -> str:
    return hashlib.sha256(_definitions(file)[name].encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("file", "name"), sorted(PINNED), ids=lambda p: p.rsplit("/", 1)[-1]
)
def test_what_the_draft_kernels_stand_in_for_has_not_drifted(file, name):
    assert name in _definitions(file), f"{file} has no {name} any more"
    want, mirror = PINNED[file, name]
    got = _digest(file, name)
    assert got == want, (
        f"{name} ({file}) changed ({want} -> {got}). sgl_amd_mono/deepseek_v4's {mirror} "
        f"stands in for it: read the diff, update the stand-in if a routed draft step is "
        f"affected, then put {got} here."
    )
