# SPDX-License-Identifier: Apache-2.0
"""t1's experts for 6 rows (a DSpark draft stage's): ``experts`` with its row count set to 6.

The kernels are ``experts.py``'s; this module runs that source with ``_ROWS = 6``, so the
two row counts are separate modules with their own kernels and cache keys."""

from pathlib import Path

from . import (
    experts as _experts,  # the source this module runs (and its digest's import)
)

_ROWS = 6
exec(compile(Path(_experts.__file__).read_text(), _experts.__file__, "exec"), globals())
