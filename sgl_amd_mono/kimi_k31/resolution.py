# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 / Kimi-K3.1 exact decode-graph preservation under handle_monokernel."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "find_spec",
        "find_spec(model_type)",
        "name",
    ),
    "srt/kernel_plugins/amd/binding.py|srt/monokernels/binding.py": ("device_isa",),
    "srt/arg_groups/model_override_base.py": ("_model_config",),
    "srt/configs/model_config.py": ("hf_config",),
    "srt/arg_groups/overrides.py": ("declare_resolution", '"_resolved_overrides"'),
    "srt/arg_groups/fields/exec_.py": (
        "cuda_graph_config",
        "disable_cuda_graph_padding",
        "enable_amd_monokernel",
    ),
    "srt/model_executor/cuda_graph_config.py": (
        "decode",
        '"decode"',
        "backend",
        '"disabled"',
        "bs",
        "max_bs",
        "with_phase",
    ),
}


def _selected_spec_is_kimi(server_args: Any, implementation: Any) -> bool:
    from sgl_amd_mono import backend_of

    model_config = getattr(server_args, "_model_config", None)
    if model_config is None:
        return False
    hf_config = model_config.hf_config
    archs = getattr(hf_config, "architectures", None)
    if not archs:
        return False
    model_type = getattr(hf_config, "model_type", None)
    try:
        from sglang.kernels.plugin_kernels.amd.spec import find_spec
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels.spec import find_spec
    try:
        from sglang.srt.kernel_plugins.amd.binding import device_isa
    except ModuleNotFoundError:
        from sglang.srt.monokernels.binding import device_isa

    spec, _ = find_spec(
        backend=backend_of(implementation),
        architectures=archs,
        isa=device_isa(),
        model_type=model_type,
    )
    if spec is None or spec.name not in ("kimi_k3_hip", "kimi_k31_hip"):
        return False
    from sgl_amd_mono.kimi_k3 import spec as k3_spec
    from sgl_amd_mono.kimi_k31 import spec as k31_spec

    return spec is k3_spec.SPEC or spec is k31_spec.SPEC


def _restore_exact_decode_graphs(
    server_args: Any,
    orig_graph: Any,
    before: int,
    hook_name: str,
) -> None:
    added = (getattr(server_args, "_resolved_overrides", None) or ())[before:]
    cg_entries = [
        (src, fields["cuda_graph_config"])
        for src, fields in added
        if "cuda_graph_config" in fields
    ]
    if not cg_entries:
        return
    prev_graph = orig_graph
    last_decode_change = None
    for src, entry_graph in cg_entries:
        prev_key = (
            None
            if prev_graph is None
            else (prev_graph.decode.bs, prev_graph.decode.max_bs)
        )
        entry_key = (
            None
            if entry_graph is None
            else (entry_graph.decode.bs, entry_graph.decode.max_bs)
        )
        if entry_key != prev_key:
            last_decode_change = (src, prev_graph, entry_graph)
        prev_graph = entry_graph
    final_graph = cg_entries[-1][1]
    if (
        last_decode_change is None
        or last_decode_change[0] != hook_name
        or final_graph is None
        or final_graph.decode.backend == "disabled"
    ):
        return
    _, pre_shrink_graph, shrunk_graph = last_decode_change
    if pre_shrink_graph is None or not pre_shrink_graph.decode.bs:
        return
    pre_set = set(pre_shrink_graph.decode.bs)
    new_set = set(shrunk_graph.decode.bs or ())
    if pre_set - new_set:
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.model_executor.cuda_graph_config import with_phase

        restored = sorted(pre_set | new_set)
        declare_resolution(
            server_args,
            hook_name,
            cuda_graph_config=with_phase(
                final_graph,
                "decode",
                bs=restored,
                max_bs=max(restored),
            ),
        )


@contextmanager
def preserve_exact_decode_graphs(
    server_args: Any,
    cfg: Any,
    hook_name: str,
):
    """Preserve Kimi-K3/K3.1 exact decode capture sizes across ``handle_monokernel``.

    When CUDA graph padding is disabled, SGLang already generated exact batch
    sizes; undo any decode size dropped by the built-in hook while keeping later
    prefill-only overrides and other plugins' decode caps.
    """
    orig_graph = cfg.cuda_graph_config
    before = len(getattr(server_args, "_resolved_overrides", None) or ())
    yield
    if not (
        cfg.enable_amd_monokernel
        and cfg.disable_cuda_graph_padding
        and _selected_spec_is_kimi(server_args, cfg.enable_amd_monokernel)
    ):
        return
    _restore_exact_decode_graphs(server_args, orig_graph, before, hook_name)
