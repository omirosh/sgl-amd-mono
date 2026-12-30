# SPDX-License-Identifier: Apache-2.0
"""Monokernels for SGLang on AMD Instinct GPUs (RFC sgl-project/sglang#43949).

Persistent kernels run most of a decoder layer, its TP collectives included, in one
or two launches. SGLang holds the interface (``sglang.kernels.plugin_kernels.amd``);
this package holds the HIP device runtime (``common``) and, per model, its specs and
their forwards (``<model>/spec.py``, ``<model>/draft.py``) and its kernels per ISA
(``<model>/<isa>/``). SGLang loads it as a general plugin (the ``sglang.srt.plugins``
entry point in ``pyproject.toml``), which registers each spec.
"""

from __future__ import annotations

import contextvars
import os
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

if TYPE_CHECKING:
    from sgl_amd_mono.common.sglang_types import ServerArgsView

__version__ = "0.1.0.dev0"

# the backend name every spec registers under
BACKEND = "amd"
# each spec by (HF architecture, model type), None for any model type; its module
# imports only when a server runs this backend. DeepSeek-V4-Pro and V4.1 share an
# architecture in SGLang, so their specs name their model types
SPECS = {
    ("DeepseekV4ForCausalLM", "deepseek_v4"): "sgl_amd_mono.deepseek_v4.spec:SPEC",
    ("DeepseekV4ForCausalLM", "deepseek_v41"): "sgl_amd_mono.deepseek_v41.spec:SPEC",
    (
        "DeepseekV4ForCausalLMDSpark",
        "deepseek_v41",
    ): "sgl_amd_mono.deepseek_v41.draft:SPEC",
    (
        "DeepseekV4ForCausalLMDSpark",
        "deepseek_v4",
    ): "sgl_amd_mono.deepseek_v4.draft:SPEC",
    ("Glm5NextForConditionalGeneration", None): "sgl_amd_mono.glm53_flash.spec:SPEC",
    ("ErgoForCausalLM", None): "sgl_amd_mono.ergo.spec:SPEC",
    ("DSparkDraftModel", "qwen3"): "sgl_amd_mono.ergo.draft:SPEC",
    ("GlmMoeDsaForCausalLM", None): "sgl_amd_mono.glm53.spec:SPEC",
    ("GlmMoeDsaForCausalLMNextN", None): "sgl_amd_mono.glm53.draft:SPEC",
    # MiniMax-M3.1-Flash, under the MiniMax-M3 architecture
    ("MiniMaxM3SparseForCausalLM", None): "sgl_amd_mono.minimax_m31.spec:SPEC",
    (
        "MiniMaxM3SparseForConditionalGeneration",
        None,
    ): "sgl_amd_mono.minimax_m31.spec:SPEC",
    ("Qwen3_5MoeForCausalLM", None): "sgl_amd_mono.qwen38_a95b_mxfp4.spec:SPEC",
    ("KimiK3ForConditionalGeneration", None): "sgl_amd_mono.kimi_k3.spec:SPEC",
    ("KimiK31ForConditionalGeneration", None): "sgl_amd_mono.kimi_k31.spec:SPEC",
    (
        "Qwen3_5MoeForConditionalGeneration",
        None,
    ): "sgl_amd_mono.qwen35_a17b.spec:SPEC",
    # the MTP draft routes its own steps (qwen38_flash_next/draft.py)
    ("Qwen4ExpForCausalLMMTP", None): "sgl_amd_mono.qwen38_flash_next.draft:SPEC",
    # Qwen3.8-Flash-Next and Qwen4-35B-A3B share the architecture: the spec selects
    # the checkpoint's own (qwen4_exp/spec.py)
    ("Qwen4ExpForConditionalGeneration", None): "sgl_amd_mono.qwen4_exp.spec:SPEC",
    ("MuseSparkForConditionalGeneration", None): "sgl_amd_mono.muse_spark.spec:SPEC",
    ("DFlash2DraftModel", None): "sgl_amd_mono.muse_spark.draft:SPEC",
}

# The other implementations of a model's monokernels (another kernel language, e.g.
# Gluon), by name and then as in SPECS. ``--enable-amd-monokernel <name>`` runs one,
# a bare ``--enable-amd-monokernel`` the spec in SPECS (the model's default). An
# implementation lists its draft spec too where it has one; without it the draft
# runs SGLang's forward. Names are lowercase letters, digits and underscores.
IMPLEMENTATIONS: dict[str, dict[tuple[str, Optional[str]], str]] = {
    "tlx": {
        (
            "MuseSparkForConditionalGeneration",
            None,
        ): "sgl_amd_mono.muse_spark.muse_tlx.spec:SPEC",
    },
}


def backend_of(implementation: Any) -> str:
    """The backend SGLang looks a spec up under for ``--enable-amd-monokernel
    [IMPLEMENTATION]`` (``sglang.kernels.plugin_kernels.amd.spec.backend_of``):
    BACKEND for the bare flag, ``"<BACKEND>-<name>"`` for a named implementation.
    An SGLang whose flag takes no value only ever looks up BACKEND."""
    return BACKEND if implementation is True else f"{BACKEND}-{implementation}"


# The SGLang names this module reads (test/unit/test_contract.py pins them)
_RESOLVING_CFG: contextvars.ContextVar[Optional[ServerArgsView]] = (
    contextvars.ContextVar("sgl_amd_mono_resolving_cfg", default=None)
)
_MONOKERNEL_HOOK_INSTALLED = False


def resolving_config() -> Optional[ServerArgsView]:
    """Active ResolvingConfig inside handle_monokernel, or None outside it."""
    return _RESOLVING_CFG.get()


def _install_monokernel_resolution_hook() -> None:
    global _MONOKERNEL_HOOK_INSTALLED
    if _MONOKERNEL_HOOK_INSTALLED:
        return
    try:
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    except ImportError:
        return

    def _make_scope_hook(hook_name: str):
        def _scope_resolving_cfg(
            server_args: ServerArgsView, previous: Callable[[ServerArgsView], None]
        ) -> None:
            from sgl_amd_mono.kimi_k31.resolution import preserve_exact_decode_graphs

            cfg = cast("ServerArgsView", resolving_view(server_args))
            cfg_token = _RESOLVING_CFG.set(cfg)
            try:
                with preserve_exact_decode_graphs(server_args, cfg, hook_name):
                    previous(server_args)
            finally:
                _RESOLVING_CFG.reset(cfg_token)

        return _scope_resolving_cfg

    # SGLang renamed handle_amd_monokernel -> handle_monokernel in #46625.
    for hook_name in ("handle_monokernel", "handle_amd_monokernel"):
        try:
            register_resolution_hook(hook_name)(_make_scope_hook(hook_name))
            _MONOKERNEL_HOOK_INSTALLED = True
            return
        except ValueError:
            continue


def register_specs() -> None:
    """The plugin entry point, which SGLang runs in every process."""
    try:
        from sglang.kernels.plugin_kernels.amd.spec import register
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels.spec import register

    # SGLANG_AMD_MONO_MUSE_DRAFT=0: the Muse Spark DFlash2 draft is not registered, so SGLang runs the draft's own
    # forward (a stack whose draft configuration the draft kernels do not read) while the target runs the kernels
    skip = set()
    if os.environ.get("SGLANG_AMD_MONO_MUSE_DRAFT", "1") == "0":
        skip.add("sgl_amd_mono.muse_spark.draft:SPEC")
    tables = [(BACKEND, SPECS)] + [
        (backend_of(name), specs) for name, specs in IMPLEMENTATIONS.items()
    ]
    for backend, specs in tables:
        for (architecture, model_type), path in specs.items():
            if path in skip:
                continue
            register(
                backend=backend,
                architecture=architecture,
                path=path,
                model_type=model_type,
            )
    _install_monokernel_resolution_hook()

    # SGLANG_AMD_MONO_ROCM_LLVM=<llvm prefix, e.g. /opt/rocm/llvm>: compile this
    # package's kernels with that LLVM instead of FlyDSL's bundled one (common/rocm_codegen.py)
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM")
    if llvm_dir:
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(llvm_dir)
