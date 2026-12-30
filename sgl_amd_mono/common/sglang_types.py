# SPDX-License-Identifier: Apache-2.0
"""Static typing views over SGLang's runtime-assembled configuration structs.

``ServerArgs`` in SGLang is assembled at import time via ``msgspec.defstruct``
from the namespace structs under ``sglang.srt.arg_groups.fields``. Static type
checkers cannot see those dynamically attached fields on ``ServerArgs`` directly,
so typed plugin hooks annotate ``cfg: ServerArgsView`` to verify every attribute
read against SGLang's real namespace definitions with zero runtime import cost.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.arg_groups.fields.device import Device
    from sglang.srt.arg_groups.fields.disagg import Disagg
    from sglang.srt.arg_groups.fields.exec_ import (
        ExecComm,
        ExecDeterministic,
        ExecDllm,
        ExecFeatures,
        ExecGraph,
        ExecKernel,
        ExecMamba,
        ExecMoe,
        ExecOffload,
        ExecOverlap,
    )
    from sglang.srt.arg_groups.fields.lora import Lora
    from sglang.srt.arg_groups.fields.memory import Memory
    from sglang.srt.arg_groups.fields.mm import Mm
    from sglang.srt.arg_groups.fields.model import Model
    from sglang.srt.arg_groups.fields.observability import Observability
    from sglang.srt.arg_groups.fields.parallel import Parallel
    from sglang.srt.arg_groups.fields.schedule import Schedule
    from sglang.srt.arg_groups.fields.serving import Serving
    from sglang.srt.arg_groups.fields.spec import Spec

    class ServerArgsView(
        ExecDeterministic,
        ExecDllm,
        ExecOffload,
        ExecOverlap,
        Lora,
        Disagg,
        Spec,
        ExecMoe,
        ExecComm,
        ExecGraph,
        ExecMamba,
        ExecKernel,
        Observability,
        Device,
        Parallel,
        Memory,
        Schedule,
        ExecFeatures,
        Mm,
        Serving,
        Model,
    ):
        """Static view of SGLang's resolved ``ServerArgs`` / ``ResolvingConfig``."""
