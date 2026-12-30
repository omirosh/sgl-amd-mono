# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8 MoE monokernels (RFC #43949): the spec and its forward in ``spec.py``,
the gfx950 kernels in ``gfx950``. Ported from sgl-project/sglang#43516, whose
kernels come from vLLM's Qwen3.8 mono decode (vllm-project/vllm#60833 at
3346929b27, Apache-2.0).
"""
