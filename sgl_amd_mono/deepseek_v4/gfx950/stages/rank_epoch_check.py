# SPDX-License-Identifier: Apache-2.0
"""A host-side check the glue can run where it already syncs (e.g. after a batch's first eager step): the launch
epochs of the objects that sum the ranks, the same on every rank.

The in-launch sums pair the ranks' launches by the epoch's parity, not by a sequence number: a rank that made one
launch more or fewer than the others (a launch only some ranks issued) is not caught by any wait - the next
launches pair up one apart and sum the wrong partials, the same bits on every rank. Every rank starts each object
at one broadcast epoch and adds one a launch, so equal launch counts <=> equal epoch words.

    from sgl_amd_mono.deepseek_v4.gfx950.stages import rank_epoch_check as XC
    bad = XC.check({"attn_tail b1": tail.mb.epoch, "ffn_reduce": ar_state.epoch}, group)   # a gloo group
    if bad: raise RuntimeError("; ".join(bad))
"""


def epochs_of(objs: dict) -> dict:
    """name -> the epoch word (int) of each object's epoch tensor (reading syncs the device)."""
    return {name: int(t[0].item()) for name, t in objs.items()}


def check(objs: dict, group) -> list:
    """The names whose epoch differs between the ranks of ``group``, with every rank's value; [] when all agree.
    Collective: every rank calls it with the same names."""
    import torch.distributed as dist

    mine = epochs_of(objs)
    everyone = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(everyone, mine, group=group)
    bad = []
    for name in sorted(mine):
        vals = [e.get(name) for e in everyone]
        if len(set(vals)) > 1:
            bad.append(f"{name}: launch epochs differ between the ranks {vals}")
    return bad
