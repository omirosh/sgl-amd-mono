# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek-V4-Pro draft's sampled Markov block launch (``gfx950/t1/draft_markov.py``:
the six steps of one request's draft block in one launch) on gfx950 at TP8, against SGLang's
own steps.

The launch is built and called as the draft's sampler entry does (``draft_sampler._Sampler``: a
``MarkovRunner`` with its launch compiled once, the anchor a strided view of the block's ids),
at the batch the spec declares (one request a block), on tensors made here: the two Markov
tables in the shapes SGLang loads them (w1 [vocab, 512] bf16 on every rank, w2's shard
[vocab / 8, 512] bf16 a rank), a block's base logits (this rank's columns), its anchor token,
its temperature, the noise key and counter.

The reference is SGLang's step as ``draft_markov_block`` runs it with the TP-sharded w2 and the
accept kept on the shards: latent = embedding(previous token, w1); bias = linear(latent, w2's
shard); ``MarkovSampleStep.triton`` (the step logits base + bias stored on the shard, the
Gumbel-max with the Philox noise, the ranks' candidates gathered and the best taken); the noise
counter advanced once a block. No module of SGLang's draft is needed for it.

Declared bitwise, on blocks of every kind -- temperature 0 (greedy) and above 0; plain rows,
peaked rows (a few columns far above the rest), ties (logits on a coarse grid) -- and on four
blocks made for what those do not reach: two columns whose step logits are the same bits and
the largest of the row, in one rank's shard and in two ranks' (SGLang takes the smaller global
id: the two columns share their base logit and their row of w2), each greedy and sampled; and a
NaN among the base logits, greedy and sampled. The contract the NaN blocks hold: with a NaN
among the logits the launch gives the tokens SGLang's step gives (a NaN step logit counts as
the same as a NaN, whatever its bits). What else was read on gfx950 is printed and is no part
of that contract: SGLang's step takes the smallest NaN column at every step, greedy or
sampled, and neither side reports the NaN -- the launch's guard words, which say that a wait
timed out, stay zero.

1. the draft tokens are SGLang's, and the same on every rank;
2. the step logits are SGLang's bits;
3. the noise counter advanced once;
4. no guard error word (on a NaN block: printed);
5. the block in one graph, captured on a side stream as SGLang captures its decode graphs and
   replayed on the other blocks through the same buffers (the counter put back), bit for bit
   against the eager launch (the NaN blocks after the others, their guard words printed).

Every comparison prints what it counted next to its bound.

``--dry``: no GPU, no launch, one rank: the blocks made on CPU, SGLang's step in its torch form
(``MarkovSampleStep.torch``; the Triton step needs a GPU) run on them as the reference is here,
and this file's comparison on a block against itself, which it must pass, and with a token,
one bit of a step logit, or the counter changed, each of which it must fail.

Exit 0: all pass; 1: a check failed.

    torchrun --nproc-per-node 8 test/kernels/deepseek_v4/check_draft_markov.py [--blocks 12] [--replays 30]
    python3 test/kernels/deepseek_v4/check_draft_markov.py --dry
"""

import argparse
import os
import sys
import traceback

import attn_ref as ref
import torch
import torch.distributed as dist
import torch.nn.functional as F

from sgl_amd_mono.deepseek_v4.draft import NUMERICS

GAMMA, DIM = 6, 512  # ``draft_markov.GAMMA`` / ``DIM``: checked before a launch
# the block's tokens and its step logits are held bit for bit, which is what the draft spec
# declares of them (a max_abs bound of zero)
assert NUMERICS.bound("markov.tokens.max_abs") == 0.0
assert NUMERICS.bound("markov.step_logits.max_abs") == 0.0
VOCAB = 129280  # config.vocab_size
BATCH = (
    1  # requests a block: the batch the draft spec's sampler serves (``TEMPLATE_OF``)
)
KEY = 0x2D2A9C317E44B1F3 ^ 12345  # a noise key (64 bits)
KINDS = ("plain", "peaked", "ties")
TEMPERATURES = (0.0, 1.0, 0.7, 1.3)  # 0: greedy
# Two pairs of columns with one row of w2, so that their bias is the same bits after any
# token: one pair in one rank's shard (rank 3's, the shard a dry run takes), one over two
# ranks' (1 and 6). A block of the kinds below gives a pair one base logit far above the
# row's others at every step: step logits that are equal and the largest.
PAIRS = {"equal in a shard": (50000, 60000), "equal over two shards": (20000, 100000)}
TOP = 30.0
# the columns of a "nan" block's NaN base logits: two in one rank's shard (rank 3's), one in
# another's (rank 6's)
NAN_AT = (51000, 56000, 99000)
# the blocks after the regular ones: (kind, temperature)
EXTRA = (
    ("equal in a shard", 0.0),
    ("equal over two shards", 0.0),
    ("equal in a shard", 1.0),
    ("equal over two shards", 1.0),
    ("nan", 0.0),
    ("nan", 1.0),
)


def make_tables(dev, width: int, start: int) -> tuple:
    """The Markov tables as SGLang loads them, the same on every rank: (w1 bf16 [VOCAB, 512],
    this rank's shard of w2 bf16 [width, 512])."""
    g = torch.Generator(device=dev).manual_seed(7)
    w1 = (torch.randn(VOCAB, DIM, generator=g, device=dev) * 0.05).bfloat16()
    w2 = (torch.randn(VOCAB, DIM, generator=g, device=dev) * 0.05).bfloat16()
    for low, high in PAIRS.values():
        w2[high] = w2[low]
    return w1.contiguous(), w2[start : start + width].contiguous()


def make_blocks(count: int, dev, width: int, start: int) -> list:
    """``count`` draft blocks of one request and the ``EXTRA`` ones after them, the same on
    every rank: the base logits (bf16 [GAMMA, width]: this rank's columns of rows ~ N(0, 3)),
    the anchor token, the temperature and the noise counter. Block n of the first ``count``
    is of kind ``KINDS[n % 3]`` at ``TEMPERATURES[n % 4]``."""
    g = torch.Generator(device=dev).manual_seed(1007)
    blocks = []
    plan = [
        (KINDS[n % len(KINDS)], TEMPERATURES[n % len(TEMPERATURES)])
        for n in range(count)
    ]
    for kind, temp in plan + list(EXTRA):
        full = (
            torch.randn(BATCH * GAMMA, VOCAB, generator=g, device=dev) * 3
        ).bfloat16()
        if kind == "peaked":  # a confident draft
            at = torch.randint(0, VOCAB, (BATCH * GAMMA, 3), generator=g, device=dev)
            full.scatter_(1, at, torch.full(at.shape, 30.0, device=dev).bfloat16())
        if kind == "ties":
            full = (full.float() * 2).round().div(2).bfloat16()
        if kind in PAIRS:  # the pair's two columns: one logit, the row's largest by far
            full[:, list(PAIRS[kind])] = TOP
        if kind == "nan":
            full[:, list(NAN_AT)] = float("nan")
        anchor = torch.randint(0, VOCAB, (BATCH,), generator=g, device=dev)
        offset = torch.randint(0, 1 << 40, (1,), generator=g, device=dev)
        blocks.append(
            {
                "kind": kind,
                "base": full[:, start : start + width].contiguous(),
                "anchor": anchor,
                "temps": torch.full((BATCH,), temp, dtype=torch.float32, device=dev),
                "offset": offset.to(torch.int64),
            }
        )
    return blocks


def sglang_block(block: dict, w1, w2, start: int, gather, step) -> dict:
    """SGLang's sampled Markov block on one rank (``draft_markov_block`` with the TP-sharded
    w2 and the accept on the shards), ``step`` its ``MarkovSampleStep`` form: the tokens
    [BATCH, GAMMA], the step logits fp32 [BATCH, GAMMA, width], the counter after the block."""
    base = block["base"].view(BATCH, GAMMA, -1)
    logits = torch.empty(BATCH, GAMMA, base.shape[-1], device=base.device)
    offset, prev, tokens = block["offset"].clone(), block["anchor"].long(), []
    for s in range(GAMMA):
        bias = F.linear(F.embedding(prev, w1).to(w2.dtype), w2)
        prev = step(
            base_logits=base[:, s],
            bias=bias,
            temperatures=block["temps"],
            key=KEY,
            offset=offset,
            step=s,
            step_dtype=torch.float32,
            vocab_start=start,
            gather=gather,
            logits_out=logits[:, s],
            has_sampled_rows=None,
        )
        tokens.append(prev)
    offset.add_(1)
    return {"tokens": torch.stack(tokens, 1), "logits": logits, "offset": offset}


def compare(got: dict, want: dict, offset0: int) -> tuple:
    """A block of the launch against SGLang's: (what failed, the counts for the report). A
    step logit that is a NaN in both is the same, whatever its bits."""
    tokens = int((got["tokens"].reshape(-1) != want["tokens"].reshape(-1)).sum())
    bits = got["logits"].contiguous().view(torch.int32) != want[
        "logits"
    ].contiguous().view(torch.int32)
    bits &= ~(torch.isnan(got["logits"]) & torch.isnan(want["logits"]))
    counter = int(got["offset"].item()) - offset0
    fails = []
    if tokens:
        fails.append(
            f"tokens {got['tokens'].reshape(-1).tolist()} vs SGLang's "
            f"{want['tokens'].reshape(-1).tolist()}"
        )
    if int(bits.sum()):
        apart = (got["logits"].double() - want["logits"].double()).abs()[bits]
        fails.append(
            f"{int(bits.sum())} step logits differ (max_abs {float(apart.max()):.3g})"
        )
    if counter != 1 or int(want["offset"].item()) - offset0 != 1:
        fails.append(f"the noise counter advanced by {counter}")
    said = (
        f"tokens differing {tokens} of {got['tokens'].numel()} (bound 0); step logits "
        f"differing {int(bits.sum())} of {bits.numel()} (bound: max_abs 0); the noise "
        f"counter advanced by {counter} (must: 1)"
    )
    return fails, said


def premise(
    block: dict, want: dict, start: int, width: int, whole: bool, largest=None
) -> tuple:
    """What a block of ``EXTRA`` is made for, read off SGLang's own block: (it holds, what it
    is). A pair's two step logits are the same bits at every step and, greedy, SGLang's
    tokens are the pair's smaller id; a "nan" block's NaN base logits are NaN step logits
    (where this rank holds them). Which column SGLang's step then takes is said with it and
    not judged: that is the reference's own way with a NaN, not what the block is made for.
    ``whole``: the tokens are taken over the whole vocabulary (every rank's candidates), not
    this rank's shard alone. ``largest``: the ranks' element-wise largest of a tensor -- with
    it the pair's two columns are read from the ranks that hold them (no rank holds both of a
    pair over two shards); without it only a pair this rank holds whole is read."""
    kind = block["kind"]
    local = [c - start for c in PAIRS.get(kind, NAN_AT) if start <= c < start + width]
    greedy = float(block["temps"][0]) == 0.0
    if kind in PAIRS:
        low = PAIRS[kind][0]
        if largest is not None:  # each column's bits from the rank that holds it
            none = -(1 << 62)
            bits = torch.full(
                (2, want["logits"][..., 0].numel()),
                none,
                dtype=torch.int64,
                device=want["logits"].device,
            )
            for k, c in enumerate(PAIRS[kind]):
                if start <= c < start + width:
                    column = want["logits"][..., c - start].contiguous()
                    bits[k] = column.view(torch.int32).reshape(-1).to(torch.int64)
            bits = largest(bits)
            read = bool((bits != none).all())
            same = read and bool(torch.equal(bits[0], bits[1]))
            said = f"the pair's step logits, each from the rank that holds it, the same bits: {same}"
        elif len(local) == 2:
            same = bool(
                torch.equal(
                    want["logits"][..., local[0]].contiguous().view(torch.int32),
                    want["logits"][..., local[1]].contiguous().view(torch.int32),
                )
            )
            said = f"the pair's step logits the same bits: {same}"
        else:
            return True, "one rank: a column of the pair is another rank's, not read"
        if not greedy:
            return same, said
        smaller = bool((want["tokens"] == low).all())
        return same and smaller, (
            f"{said}; SGLang's tokens the smaller id {low} at every step: {smaller}"
        )
    if kind == "nan":
        nan = all(bool(torch.isnan(want["logits"][..., c]).all()) for c in local)
        said = f"SGLang's step logits at the NaN columns this rank holds are NaN: {nan}"
        # read, not judged: SGLang's step takes the smallest NaN column, greedy or sampled
        # (gfx950: both); a run of one rank reads it off the greedy block, of the columns its
        # shard holds
        if whole or (greedy and len(local) == len(NAN_AT) - 1):
            first = min(NAN_AT if whole else [c + start for c in local])
            took = bool((want["tokens"] == first).all())
            said += (
                f"; SGLang's tokens the smallest NaN column {first} at every step (read, "
                f"not judged): {took}"
            )
        return nan, said
    return True, ""


def dry(args) -> int:
    """Without a GPU: SGLang's torch step on the made blocks, and the comparison on a block
    against itself and against changed ones."""
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    dev, bad = torch.device("cpu"), []
    width = VOCAB // ref.TP
    start = 3 * width  # any rank's shard
    w1, w2 = make_tables(dev, width, start)
    for n, block in enumerate(make_blocks(max(1, args.blocks), dev, width, start)):
        name = (
            f"draft markov (dry) block {n} ({block['kind']}, temperature "
            f"{float(block['temps'][0]):g})"
        )
        offset0 = int(block["offset"].item())
        want = sglang_block(block, w1, w2, start, None, MarkovSampleStep.torch)
        fails, said = compare(want, want, offset0)
        holds, what = premise(block, want, start, width, False)
        print(
            f"{name}: {'ok' if not fails and holds else 'FAIL'} | {said}"
            + (f"; {what}" if what else ""),
            flush=True,
        )
        if fails:
            bad.append(f"{name}: a block against itself fails ({fails})")
        if not holds:
            bad.append(f"{name}: the block is not what it is made for ({what})")
        changed = {
            "a token changed": dict(want, tokens=want["tokens"].roll(1, 1) + 1),
            "one bit of a step logit changed": dict(
                want, logits=flip_a_bit(want["logits"])
            ),
            "the counter not advanced": dict(want, offset=want["offset"] - 1),
            "the counter advanced twice": dict(want, offset=want["offset"] + 1),
        }
        for what, got in changed.items():
            if not compare(got, want, offset0)[0]:
                bad.append(f"{name}: a block with {what} passes")
    for line in bad:
        print(f"draft markov (dry): {line}", flush=True)
    print(f"draft markov DRY {'OK' if not bad else 'FAILED'}", flush=True)
    return 1 if bad else 0


def flip_a_bit(logits: torch.Tensor) -> torch.Tensor:
    """``logits`` with the last bit of its first value flipped."""
    out = logits.clone()
    out.view(torch.int32).reshape(-1)[0] ^= 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=12, help="draft blocks")
    ap.add_argument("--replays", type=int, default=30)
    ap.add_argument("--deadline", type=float, default=20.0, help="the guard's, seconds")
    ap.add_argument(
        "--stall",
        type=float,
        default=900.0,
        help="seconds without progress after which a rank says where it is and exits",
    )
    ap.add_argument(
        "--dry",
        action="store_true",
        help="no GPU, no launch: SGLang's torch step on the made blocks, the comparison on "
        "a block against itself and against changed ones",
    )
    args = ap.parse_args()
    if args.dry:
        return dry(args)
    if "RANK" not in os.environ:
        sys.exit(
            "check_draft_markov: run it under torchrun at TP8 (the launch exchanges the "
            "ranks' candidates)"
        )
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != ref.TP:
        sys.exit(
            f"check_draft_markov: {world} ranks, the launch is built for TP{ref.TP}"
        )
    from check_draft_chain import Watch
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    from sgl_amd_mono.deepseek_v4 import draft_sampler

    template = draft_sampler.TEMPLATE_OF[BATCH]
    markov = draft_sampler._markov(template)
    if (markov.GAMMA, markov.DIM) != (GAMMA, DIM):
        sys.exit(
            f"check_draft_markov: a block of {markov.GAMMA} steps at rank {markov.DIM}, "
            f"not {GAMMA} at {DIM}"
        )
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl")
    # the launch's CPU collectives (the peer buffer's exchange), as SGLang's TP CPU group
    group = dist.new_group(backend="gloo")
    watch = Watch(rank, args.stall)

    def say(text):
        watch.mark(text)
        if rank == 0:
            print(text, flush=True)

    def gather(
        partial,
    ):  # the ranks' candidates stacked, as SGLang's ``gather_stacked``
        every = [torch.empty_like(partial) for _ in range(world)]
        dist.all_gather(every, partial.contiguous())
        return torch.cat(every, dim=0)

    def largest(t):  # the ranks' element-wise largest (a column's bits from its holder)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t

    def alike(tokens) -> bool:  # the same tokens on every rank
        every = [torch.empty_like(tokens) for _ in range(world)]
        dist.all_gather(every, tokens.contiguous())
        return all(torch.equal(every[0], e) for e in every)

    width = VOCAB // world
    start = rank * width
    say("draft markov: making the tables and the blocks")
    w1, w2 = make_tables(dev, width, start)
    blocks = make_blocks(max(1, args.blocks), dev, width, start)
    say("draft markov: building the launch (MarkovRunner), every rank in one order")
    runner = draft_sampler._compiled(
        markov.MarkovRunner(dev, rank, world, group, width, args.deadline)
    )
    runner.precompile(BATCH)
    torch.cuda.synchronize()
    dist.barrier(group=group)

    # the launch's buffers: a graph replay reads the same addresses
    ids = torch.zeros(BATCH, GAMMA, dtype=torch.int64, device=dev)
    anchor = ids[:, 0]  # the anchor as SGLang hands it: column 0 of the block's ids
    base = torch.empty_like(blocks[0]["base"])
    temps = torch.zeros(BATCH, dtype=torch.float32, device=dev)
    offset = torch.zeros(1, dtype=torch.int64, device=dev)
    out = torch.zeros(BATCH * GAMMA, dtype=torch.int64, device=dev)
    logits = torch.zeros(BATCH, GAMMA, width, dtype=torch.float32, device=dev)

    def load(block):
        ids.zero_()
        ids[:, 0] = block["anchor"]
        base.copy_(block["base"])
        temps.copy_(block["temps"])
        offset.copy_(block["offset"])
        out.fill_(-7)  # what an earlier block left cannot stand in for this one's
        # ... nor for a NaN this block is to write
        logits.fill_(12345.0 if block["kind"] == "nan" else float("nan"))
        torch.cuda.synchronize()

    def run():
        runner.run(
            base=base,
            anchor=anchor,
            astride=anchor.stride(0),
            temps=temps,
            offset=offset,
            w1=w1,
            w2=w2,
            out=out,
            logits=logits,
            vstart=start,
            key=KEY,
        )
        return {"tokens": out, "logits": logits, "offset": offset}

    def named(n, block):
        return (
            f"draft markov block {n} ({block['kind']}, temperature "
            f"{float(block['temps'][0]):g})"
        )

    judged = list(enumerate(blocks))
    fails, eager = [], []
    for n, block in judged:
        name = named(n, block)
        try:
            watch.mark(f"{name}: SGLang's steps")
            dist.barrier(group=group)
            want = sglang_block(block, w1, w2, start, gather, MarkovSampleStep.triton)
            watch.mark(f"{name}: the launch")
            load(block)
            dist.barrier(group=group)  # the ranks enter the launch together
            got = ref.snapshot(run())
            torch.cuda.synchronize()
            eager.append(got)
            found, said = compare(got, want, int(block["offset"].item()))
            same = alike(got["tokens"])
            errors = [e for e in runner.errors() if e]
            holds, what = premise(block, want, start, width, True, largest)
            if what:
                said += f"; {what}"
            if not holds:
                found.append(f"the block is not what it is made for ({what})")
            if not same:
                found.append("the tokens are not the same on every rank")
            # the guard words say that a wait timed out; what they say after a NaN block
            # is read, not judged (the contract there is the tokens: the module's docstring)
            printed = block["kind"] == "nan"
            if errors and not printed:
                found.append(f"guard error words {runner.errors()}")
            say(
                f"{name}: {'FAIL' if found else 'PASS'} | {said}; the same tokens on "
                f"every rank: {same}; guard error words {runner.errors()}"
                + (" (read, not judged on a NaN block)" if printed else "")
            )
            if found:
                fails.append(f"{name} (rank {rank}): {found}")
        except Exception as e:  # noqa: BLE001 (said with its place, then the verdict)
            fails.append(f"{name} (rank {rank}): {type(e).__name__}: {e}")
            print(
                f"{name} rank {rank}, at {watch.where!r}: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )
            break  # the ranks are no longer at one point: no further block

    if args.replays and len(eager) == len(judged):
        try:
            say("draft markov: the graph capture and the replays")
            dist.barrier(group=group)
            # a warm-up block and the capture: the ranks in step
            replay = ref.Replay(run, load, blocks[0])
            # the NaN blocks after the others: the guard words are judged before them
            plain = [n for n, (_, b) in enumerate(judged) if b["kind"] != "nan"]
            nans = [n for n, (_, b) in enumerate(judged) if b["kind"] == "nan"]

            def replays(order, count):
                differ, names = 0, set()
                for i in range(count):
                    n = order[i % len(order)]
                    watch.mark(f"draft markov: replay {i} (block {judged[n][0]})")
                    dist.barrier(group=group)
                    replayed = replay(judged[n][1])
                    off = [
                        k
                        for k in eager[n]
                        if not ref.same_bytes(replayed[k], eager[n][k])
                    ]
                    differ += bool(off)
                    names.update(off)
                return differ, names

            count = max(args.replays, len(plain))
            differ, names = replays(plain, count)
            errors = [e for e in runner.errors() if e]
            say(
                f"draft markov replay check: {count} replays of the block in one graph "
                f"over {len(plain)} blocks, tokens, step logits and counter against the "
                f"eager launch: {differ} mismatching replays {sorted(names)}; guard error "
                f"words {runner.errors()}"
            )
            if differ or errors:
                fails.append(
                    f"replay (rank {rank}): {differ} replays differ from the eager "
                    f"launch in {sorted(names)}, guard error words {runner.errors()}"
                )
            if nans:
                differ, names = replays(nans, len(nans))
                say(
                    f"draft markov replay check, the NaN blocks: {len(nans)} replays "
                    f"against the eager launch: {differ} mismatching replays "
                    f"{sorted(names)}; guard error words {runner.errors()} (read, not "
                    f"judged on a NaN block)"
                )
                if differ:
                    fails.append(
                        f"replay of the NaN blocks (rank {rank}): {differ} replays "
                        f"differ from the eager launch in {sorted(names)}"
                    )
        except Exception as e:  # noqa: BLE001
            fails.append(f"replay (rank {rank}): {type(e).__name__}: {e}")
            print(
                f"draft markov replay rank {rank}: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )

    # every rank's verdict to every rank
    watch.mark("draft markov: the ranks' verdicts")
    flag = torch.tensor([len(fails)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
    for f in fails:
        print(f"draft markov FAILED on rank {rank}: {f}", flush=True)
    if int(flag.item()):
        say(f"draft markov FAILED ({int(flag.item())} failures over the ranks)")
        return 1
    say(f"draft markov ALL PASS ({len(blocks)} blocks, {world} ranks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
