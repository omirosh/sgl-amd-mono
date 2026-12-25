# SPDX-License-Identifier: Apache-2.0
"""What differs between the two bases this package builds on: the image's FlyDSL
0.3.4 common (``ops.traced``, ``ops._hw_f32``) and the latest FlyDSL 0.5 common
(device helpers with traced control flow are ``flyc.jit`` functions; hardware
log2 is ``rocdl.log``)."""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T

try:  # FlyDSL 0.3.4 base
    from sgl_amd_mono.common.ops import traced
except ImportError:  # FlyDSL >= 0.5 base
    import flydsl.compiler as flyc

    traced = flyc.jit


def hw_log2(x):
    """v_log_f32 (no denormal fixups: the callers' inputs are >= 1)."""
    if hasattr(rocdl, "log"):
        return fx.Float32(rocdl.log(T.f32, fx.Float32(x).ir_value()))
    from sgl_amd_mono.common.ops import _hw_f32

    return _hw_f32("llvm.amdgcn.log.f32", x)
