# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash monokernels (RFC #43949): the spec and its SGLang glue in
``spec``, and the gfx950 kernel and host runner in ``gfx950``.

Adapted from vLLM's GLM-5.3-Flash MonoKernel decode (vllm-project/vllm at
ca328e297b, Apache-2.0), whose kernel comes from ROCm/aiter#6173 at c39b56c36
(Apache-2.0, Copyright (c) 2025 FlyDSL Project Contributors); each file names its
origin.
"""
