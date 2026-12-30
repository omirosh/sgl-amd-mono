# SPDX-License-Identifier: Apache-2.0
"""Tier 3 structural smoke test for Ergo on ``torch.device('meta')``.

Instantiates SGLang's real ``ErgoForCausalLM`` with a tiny 4-layer config under
``torch.device("meta")`` (zero GPU, zero checkpoint weights) and verifies every
submodule, sharding attribute, parameter dtype, and shape seam that
``sgl_amd_mono/ergo/spec.py`` and ``sgl_amd_mono/ergo/gfx950/runner.py`` read.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch


def _build_meta_ergo(*, tp_size: int = 4):
    from sglang.srt.configs.ergo import ErgoConfig
    from sglang.srt.models.ergo import ErgoForCausalLM
    from sglang.srt.runtime_context import get_parallel, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    cfg = ErgoConfig(
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=4,
        num_dense_blocks=1,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=64,
        rope_theta=1e6,
        rms_norm_eps=1e-12,
        global_attention_every_n_layers=4,
        local_attention_window=32,
        global_attention_scale=None,
        intermediate_size=128,
        first_dense_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_intermediate_size=128,
        moe_routed_scaling_factor=1.0,
    )

    reset_context()
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with (
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            patch("sglang.srt.layers.rotary_embedding.base._is_hip", True),
        ):
            publish(
                ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    tp_size=tp_size,
                    ep_size=tp_size,
                    shared_experts_tp_size=tp_size,
                    moe_a2a_backend="none",
                ),
                role="test",
            )
            get_parallel().override_permanently(
                tp_group=SimpleNamespace(
                    rank_in_group=0, world_size=tp_size, cpu_group=None
                ),
                attn_tp_group=SimpleNamespace(
                    rank_in_group=0, world_size=tp_size, cpu_group=None
                ),
                pp_group=SimpleNamespace(
                    is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
                ),
                moe_ep_group=SimpleNamespace(rank_in_group=0, world_size=tp_size),
            )
            with torch.device("meta"):
                model = ErgoForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
        reset_context()
    return cfg, model


def test_real_ergo_meta_model_exposes_spec_and_runner_seams() -> None:
    """Real ``ErgoForCausalLM`` under ``torch.device('meta')`` matches the exact
    module tree, sharding fields, and parameter shapes ``ergo/spec.py`` inspects."""
    from sglang.srt.models.ergo import ErgoDenseFeedForward, ErgoMoEFeedForward

    tp = 4
    cfg, model = _build_meta_ergo(tp_size=tp)

    inner = model.model
    assert len(inner.layers) == cfg.num_hidden_layers
    assert isinstance(inner.layers[0].feed_forward, ErgoDenseFeedForward)
    assert hasattr(inner, "norm") and hasattr(inner.norm, "weight")
    assert hasattr(model, "output") and hasattr(model, "logits_processor")

    local_experts = cfg.num_experts // tp
    q_shard = (cfg.num_attention_heads // tp) * cfg.head_dim
    kv_shard = (cfg.num_key_value_heads // tp) * cfg.head_dim
    qkv_rows = q_shard + 2 * kv_shard
    si_shard = cfg.shared_intermediate_size // tp

    for layer_id in range(1, cfg.num_hidden_layers):
        block = inner.layers[layer_id]
        assert hasattr(block, "attention_norm") and hasattr(block, "ffn_norm")

        attn = block.attention
        assert attn.wqkv.weight.device.type == "meta"
        assert tuple(attn.wqkv.weight.shape) == (qkv_rows, cfg.hidden_size)
        assert tuple(attn.wo.weight.shape) == (cfg.hidden_size, q_shard)
        assert hasattr(attn, "q_norm") and hasattr(attn, "k_norm")
        assert hasattr(attn, "attn")

        is_local = (layer_id + 1) % cfg.global_attention_every_n_layers != 0
        if is_local:
            assert attn.rotary_emb is not None
            assert hasattr(attn.rotary_emb, "cos_sin_cache")
            assert attn.rotary_emb.cos_sin_cache.dtype == torch.float32
            assert tuple(attn.rotary_emb.cos_sin_cache.shape) == (
                cfg.max_position_embeddings,
                cfg.head_dim,
            )
        else:
            assert attn.rotary_emb is None

        ff = block.feed_forward
        assert isinstance(ff, ErgoMoEFeedForward)
        assert ff.shard_shared_expert is True
        assert ff.allreduce_ep is True
        assert ff.attn_tp_size == tp
        assert ff.attn_tp_rank == 0
        assert (ff.first_local_expert_id, ff.end_local_expert_id) == (0, local_experts)

        assert ff.gate_kernel.dtype == torch.bfloat16
        assert tuple(ff.gate_kernel.shape) == (cfg.num_experts, cfg.hidden_size)
        assert ff.router_bias.dtype == torch.float32
        assert tuple(ff.router_bias.shape) == (cfg.num_experts,)

        assert hasattr(ff, "experts")
        assert hasattr(ff.experts, "w13_weight") and hasattr(ff.experts, "w2_weight")
        assert tuple(ff.shared_up_proj.weight.shape) == (si_shard, cfg.hidden_size)
        assert tuple(ff.shared_down_proj.weight.shape) == (cfg.hidden_size, si_shard)
        assert hasattr(ff, "expert_output_norm") and hasattr(
            ff.expert_output_norm, "scale"
        )
        assert hasattr(ff, "shared_expert_output_norm") and hasattr(
            ff.shared_expert_output_norm, "scale"
        )
