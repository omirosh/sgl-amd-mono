# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash monokernels (RFC #43949): the spec and its SGLang glue in
``spec``, and the gfx950 kernels and host runner in ``gfx950``.

Adapted from vLLM's DeepSeek-V4.1 mono decode, whose shared stages come from
ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License, Copyright (C)
2026, Advanced Micro Devices, Inc.); each file names its origin.
"""
