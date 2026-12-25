# SPDX-License-Identifier: Apache-2.0
"""A launch a step calls, compiled once.

FlyDSL traces a plain ``@flyc.jit`` call again on every call (``jit_function.py``:
"Every ordinary JIT/compile request traces before ANY artifact hit. Only an explicit
CompiledFunction skips tracing on invocation"), at every step of a server without
decode graphs and at every warm-up and capture of one with them: 0.06 to 0.55 s a
launch for the launches below, measured on a build host's CPU in FlyDSL's
compile-only mode (on the device, ``check_draft_ffn.py`` prints the host's time in two
of them). AITER's ``_run_compiled`` compiles a launcher at its first call, which is
that call's launch, and dispatches the ``CompiledFunction`` it keeps on the launcher at
every later one, with that call's arguments.

The span launches do the same in their assembler (``gfx950/t1/assembler.py``,
``Built.__call__``); this is for the launches a host calls by themselves.
"""


class Launch:
    """``launch`` called as it is built, ``f(*pointers, stream=...)``, and dispatched
    compiled. ``func`` is the launcher's own (``common.precompile.compile_only`` reads
    its parameters); under FlyDSL's compile-only mode a call compiles and launches
    nothing, as the launcher's does."""

    def __init__(self, launch):
        self.launch, self.func = launch, launch.func

    def __call__(self, *args, stream) -> None:
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        _run_compiled(self.launch, *args, stream)
