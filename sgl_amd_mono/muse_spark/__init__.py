# SPDX-License-Identifier: Apache-2.0
"""Muse Spark monokernels (RFC #43949): the spec and its SGLang glue in ``spec``,
the per-layer checks in ``weights``, and the gfx950 kernels and host runner in
``gfx950``.

Stage 0: the plugin takes every routed step (the TEP8 verify steps of 8, 16, 32
and 64 rows) and runs SGLang's own ROCm decoder layers inside its forward, so the
routing, the rank agreement, the graph coverage and the DFlash aux capture are
exercised with outputs identical to the normal path before a kernel exists.
"""
