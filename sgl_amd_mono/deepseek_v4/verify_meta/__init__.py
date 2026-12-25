# SPDX-License-Identifier: Apache-2.0
"""The DSpark verify and draft steps' in-graph attention metadata of DeepSeek-V4-Pro on HIP in one FlyDSL launch each.

SGLang builds this metadata inside each step's CUDA graph (``DeepseekV4HipRadixBackend.init_forward_metadata_in_graph``
on ``DSV4RawVerifyMetadata``): about 60 small integer launches a verify step, outside the model forward the
monokernel replaces. ``install()`` (called from the spec's build) routes that method to one launch writing the same
tensors bit for bit, and keeps SGLang's where the shape is not covered or the first eager call disagrees.
"""

from .glue import STATS, install, uninstall

__all__ = ["install", "uninstall", "STATS"]
