# SPDX-License-Identifier: Apache-2.0
"""The launch epoch read once a CTA.

Every wave of a CTA needs the launch's epoch: its parity half and its tags. A CTA says "I am here" from thread 0
alone (``epoch_begin``, ``arrive``), and once every CTA has, the last one moves the epoch word on. A wave that read
the word itself after that moment would get the NEXT launch's epoch (the other parity half, other tags) and wait
for words nobody writes: the guard's fault. So thread 0 reads the word once, before it writes the CTA's mark, and
puts it in LDS; every wave takes it from LDS after a CTA barrier, which is right under any timing.

    ep = XE.read_epoch(load_word, tid, slot_ptr, on_read=lambda v: <thread 0's mark>)
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu

from .compat import traced


@traced
def _publish(load_word, tid, slot_ptr, on_read):
    if tid == 0:
        v = load_word()
        fx.ptr_store(v, slot_ptr)
        if const_expr(on_read is not None):
            on_read(v)


def read_epoch(load_word, tid, slot_ptr, on_read=None):
    """Thread 0 runs ``load_word()`` (an Int32: the launch epoch), stores it at LDS ``slot_ptr`` and calls
    ``on_read(v)`` (the CTA's mark, if any); a CTA barrier; every thread returns the LDS value."""
    _publish(load_word, tid, slot_ptr, on_read)
    gpu.barrier()
    return fx.ptr_load(slot_ptr)
