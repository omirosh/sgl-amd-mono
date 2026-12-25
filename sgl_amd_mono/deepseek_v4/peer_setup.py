# SPDX-License-Identifier: Apache-2.0
"""A set-up that exchanges with the other TP ranks, and what one rank's failure in it
comes to.

A launch that sums over the ranks has a peer set-up: a peer buffer's handshake
(``common/peer.PeerBuffer``), the first epoch's broadcast, the barrier that ends it.
Each is a collective, and every rank makes them in one order. A build therefore runs
in three parts:

1. what a rank does by itself -- its checks, the launches built and compiled, the
   buffers allocated -- and then the ranks' vote on it: a rank that fails here has
   exchanged nothing, the ranks refuse together and SGLang's own path runs;
2. the set-ups, one after the other;
3. what is left for a rank to do by itself, and the next vote.

Inside a set-up there is no vote to take. The other ranks are in the set-up's next
collective, and a rank that left for a vote would make another collective than theirs:
the group would hang, or pair a vote's flag with a handshake's bytes. So a rank's
failure there is not caught for a fallback. ``exchanging`` raises it as
``ExchangeFailed``, which the builds let through: the server stops with that rank's
error, as SGLang's own binding raises where the ranks differ.

One failure of a set-up is agreed: the handshake's own (``PeerMemoryError``). The peer
buffer votes on it, every rank raises it at the same point, and the ranks refuse
together like after a vote of theirs.
"""

import contextlib

from sgl_amd_mono.common.peer import PeerMemoryError


class ExchangeFailed(RuntimeError):
    """A rank failed inside a set-up the other ranks are exchanging in."""


@contextlib.contextmanager
def exchanging(what: str):
    """Around a set-up that exchanges with the other ranks (``what`` names it)."""
    try:
        yield
    except PeerMemoryError:  # agreed by the handshake: every rank is raising it
        raise
    except Exception as e:  # noqa: BLE001 (whatever a rank fails with in there)
        raise ExchangeFailed(
            f"{what} failed on this rank inside its exchange with the other ranks "
            f"({type(e).__name__}: {e}). The other ranks are in that exchange and no "
            "vote on a fallback can be taken from here: the server stops"
        ) from e
