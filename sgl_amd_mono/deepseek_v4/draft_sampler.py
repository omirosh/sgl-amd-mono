# SPDX-License-Identifier: Apache-2.0
"""V4-Pro's sampled DSpark draft Markov block in one launch a block (``gfx950/<t>/draft_markov.py``,
the launch's control words read once a workgroup),
offered through SGLang's draft sampler entry (the ``draft_sampler`` factory SGLang's
``bind_dspark_draft_strategy`` asks the draft's built object for).

Batch templates (a template is a directory of its own with its own runner: peer buffer, scratch, epoch): batch 1
runs ``t1/draft_markov.py``'s launch; a block of two or more requests keeps SGLang's block.

The factory runs on every rank while SGLang builds the draft graph's tail. It keeps
SGLang's block (``lambda bs: None``) unless every rank agrees on all of: the draft is
V4-Pro's with the TP-sharded markov_w2, fp32 step logits kept on the shards (sampling
accept on the shards), the launch builds, and the launch's block equals SGLang's
``draft_markov_block`` on random blocks of every served batch size: the same tokens,
bitwise the same step logits, the noise counter advanced once.

The factory's checks are collective: every rank runs the same launches (a check never stops early on
one rank: the launch's cross-rank hand-offs would wait for a rank that left), then the ranks agree,
a template at a time.

What a rank can refuse or fail at by itself -- the head, the shards, the weights' layout (``why_not``),
then everything the launches read of the model and the templates' modules (``_Sampler``) -- is voted
before a runner is made: a runner's peer set-up is an exchange with the other ranks, and a rank that
fails inside one cannot be voted on (``peer_setup.py``): that failure is raised and the server stops.
"""

import functools
import logging

import torch

from sgl_amd_mono.deepseek_v4 import compiled
from sgl_amd_mono.deepseek_v4.peer_setup import ExchangeFailed, exchanging

_LOGGER = logging.getLogger(__name__)

GAMMA, DIM, TP = 6, 512, 8
# batch -> the template whose launch serves it; any other batch: SGLang's block
TEMPLATE_OF = {1: "t1"}
BMAX = max(TEMPLATE_OF)
COLS = 64  # draft_markov.COLS


# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    # BuiltMegakernel's fields, which _Entries stands in for
    "kernels/plugin_kernels/megakernel/spec.py|kernels/plugin_kernels/nvidia/spec.py": (
        "widths",
        "draft_sampler",
        "draft_loop",
        "draft_extend",
        "begin_draft_round",
        "graph_variants",
        "speculative_runtime_hooks",
        "summary",
    ),
    "srt/kernel_plugins/nvidia/binding.py": (
        "built_megakernel",
        '"_megakernel"',
        # _InstalledMegakernel's fields, which _Entries stands in for
        "built",
        "prepare",
        "tensor_entry",
        "binding",
    ),
    # the factory is called with bind_dspark_draft_strategy's own parameters (and its local step_logits)
    "srt/kernel_plugins/nvidia/dspark_binding.py": (
        "bind_dspark_draft_strategy",
        "bind_dspark_draft_strategy(gamma)",
        "bind_dspark_draft_strategy(max_bs)",
        "bind_dspark_draft_strategy(greedy_draft)",
        "bind_dspark_draft_strategy(noise)",
        "bind_dspark_draft_strategy(draft_tokens)",
        "bind_dspark_draft_strategy(step_temperatures)",
        "step_logits",
    ),
    "srt/models/deepseek_v4_dspark.py": (
        "DSparkV4MarkovHead",
        "compute_base_logits",
        "_use_fp32_lm_head",
        "markov_head",
        "markov_w1",
        "markov_w2",
        "_tp_shard",
        "_shard_group",
        "org_vocab_start",
        "org_vocab_end",
        "step_logits_dtype",
        "lm_head",
        "num_embeddings_per_partition",
        "sample_from_anchor",
    ),
    "srt/models/dspark.py": (
        "vocab_shard",
        "step_softcap",
        "step_vocab_limit",
        "step_logits_activation",
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "draft_markov_block",
        "DraftNoise",
        "key",
        "offset",
    ),
}


def resident_blocks() -> int:
    """The launch's CTAs at TP 8 (one a 64-column slice of a 16160-column shard)."""
    return -(-(129280 // TP) // COLS)


class _Entries:
    """What SGLang reads of a built draft through ``built_megakernel``: the draft
    sampler only (no covered step, no graph variants, no EAGLE entries)."""

    widths: tuple = ()
    draft_loop = draft_extend = begin_draft_round = graph_variants = None
    speculative_runtime_hooks = None
    prepare = None
    tensor_entry = binding = None

    def __init__(self, draft_sampler):
        self.draft_sampler = draft_sampler

    @property
    def built(self):
        return self

    def summary(self) -> str:
        return "the sampled DSpark draft's Markov block in one launch"


def install(model, deadline_s: float) -> None:
    """Offer the one-launch Markov block to the DSpark draft ``model``'s sampler."""
    if "_megakernel" in model.__dict__:
        return
    model.__dict__["_megakernel"] = _Entries(
        functools.partial(_factory, model, deadline_s)
    )


def why_not(model, step_logits, gamma: int):
    """Why this draft's Markov block cannot run in the launch, or None."""
    head = getattr(model, "markov_head", None)
    if type(head).__name__ != "DSparkV4MarkovHead":
        return f"a {type(head).__name__} Markov head"
    shard, group = getattr(head, "_tp_shard", None), getattr(head, "_shard_group", None)
    if shard is None or group is None or head.vocab_shard is None:
        return "markov_w2 not TP-sharded"
    if group.world_size != TP:
        return f"TP {group.world_size}, the launch is built for {TP}"
    if (
        head.step_logits_activation is not None
        or head.step_softcap is not None
        or head.step_vocab_limit is not None
    ):
        return "a step activation / softcap / vocab limit"
    if gamma != GAMMA or not getattr(model, "sample_from_anchor", False):
        return f"a block of gamma {gamma} (anchor sampled: {getattr(model, 'sample_from_anchor', None)})"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return f"markov weights {w1.dtype} / {w2.dtype}, not bf16"
    if w1.shape[1] != DIM or w2.shape[1] != DIM:
        return f"markov rank {w1.shape[1]}, the launch's is {DIM}"
    if not w1.is_contiguous() or not w2.is_contiguous():
        # the launch reads the two tables by their rows (w2: the rows of this rank's shard)
        return "markov weights not contiguous"
    if head.step_logits_dtype(torch.bfloat16) != torch.float32:
        return "step logits not fp32"
    lm = model.lm_head
    part = int(lm.num_embeddings_per_partition)
    start, end = int(shard.org_vocab_start), int(shard.org_vocab_end)
    if end - start != part or part % 4 or start % 4:
        return f"vocab shard [{start}, {end}) of a {part}-wide partition"
    if -(-part // COLS) > resident_blocks():
        return f"a {part}-wide shard"
    if lm.weight.dtype != torch.bfloat16:
        return f"lm_head {lm.weight.dtype}: the launch reads bf16 base logits"
    if getattr(model, "_use_fp32_lm_head", False):
        return "an fp32 LM head (SGLANG_DSPARK_FP32_LM_HEAD): fp32 base logits, the launch reads bf16"
    if step_logits is None or step_logits.dtype != torch.float32:
        return "no fp32 step logits"
    if step_logits.shape[-1] != part or step_logits.shape[1] != GAMMA:
        return f"step logits {tuple(step_logits.shape)}, not [bs, {GAMMA}, {part}] on the shards"
    return None


class _NoSync:
    def sync(self, site, value):
        return value


def _markov(t: str):
    import importlib

    return importlib.import_module(f"sgl_amd_mono.deepseek_v4.gfx950.{t}.draft_markov")


def _compiled(runner):
    """``runner`` with each batch's launch compiled once (``compiled.Launch``): its ``run``
    and its ``precompile`` call what ``kernel(b)`` hands them."""
    built = runner.kernel  # a batch's launcher, built once
    runner.kernel = lambda b: compiled.Launch(built(b))
    return runner


class _Sampler:
    """The launches of ``templates``, a runner each.

    Made in two steps, as the draft's other launches that sum over the ranks (``peer_setup.py``): ``__init__``
    reads what the launches take of the model and imports the templates' modules -- a rank's own work, which
    the factory votes on --, and ``exchange`` makes the runners, whose constructors are peer set-ups, in
    template order on every rank."""

    def __init__(
        self, model, gamma, noise, draft_tokens, step_logits, temps, templates
    ):
        head = model.markov_head
        shard, self.group = head._tp_shard, head._shard_group
        self.model, self.head, self.gamma, self.noise = model, head, gamma, noise
        self.out, self.step_logits, self.temps = draft_tokens, step_logits, temps
        self.vstart = int(shard.org_vocab_start)
        self.width = int(model.lm_head.num_embeddings_per_partition)
        # contiguous, both: ``why_not`` holds it
        self.w1 = head.markov_w1.weight
        self.w2 = head.markov_w2.weight[shard.org_vocab_start : shard.org_vocab_end]
        self.key = int(noise.key)
        self.device = self.w2.device
        self.made = {t: _markov(t).MarkovRunner for t in sorted(templates)}
        self.runners = {}

    def exchange(self, deadline_s) -> None:
        """The runners, a peer set-up each: no vote can be taken inside one."""
        group = self.group
        for t, runner in self.made.items():
            with exchanging(f"the sampled Markov block's peer set-up ({t})"):
                self.runners[t] = _compiled(
                    runner(
                        self.device,
                        group.rank_in_group,
                        group.world_size,
                        group.cpu_group,
                        self.width,
                        deadline_s,
                    )
                )

    def batches(self, t: str, top: int) -> list:
        return [b for b in range(1, top + 1) if TEMPLATE_OF[b] == t]

    def precompile(self, t: str, top: int) -> None:
        for b in self.batches(t, top):
            self.runners[t].precompile(b)

    def _launch(self, base, anchor, temps, offset, out, logits):
        assert anchor.dtype == torch.int64 and anchor.dim() == 1
        self.runners[TEMPLATE_OF[base.shape[0] // self.gamma]].run(
            base=base, anchor=anchor, astride=anchor.stride(0), temps=temps,
            offset=offset, w1=self.w1, w2=self.w2, out=out, logits=logits,
            vstart=self.vstart, key=self.key,
        )  # fmt: skip

    def block(self, base, anchor, temps, noise_offset, out, logits):
        """The kernels' block: base [bs * gamma, width] bf16 -> out [bs * gamma] tokens,
        logits [bs, gamma, width], noise_offset advanced once."""
        self._launch(base, anchor, temps, noise_offset, out, logits)

    def step(self, hidden_states, anchor_tokens):
        """SGLang's base logits, then the block: (draft tokens [bs, gamma], the head's features)."""
        base_logits, confidence_features = self.model.compute_base_logits(hidden_states)
        bs = anchor_tokens.shape[0]
        n = bs * self.gamma
        out = self.out[:n]
        self.block(
            base_logits,
            anchor_tokens,
            self.temps[:bs],
            self.noise.offset,
            out,
            self.step_logits[:bs],
        )
        return out.view(bs, self.gamma), confidence_features

    def _stock(self, base_logits, anchor, temps, noise, logits_out):
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            draft_markov_block,
        )

        bs = anchor.shape[0]
        toks, _ = draft_markov_block(
            markov_head=self.head, base_logits=base_logits.view(bs, self.gamma, -1),
            anchor_tokens=anchor, draft_hidden=None, step_temperatures=temps, noise=noise,
            tp_sync=_NoSync(), logits_out=logits_out, greedy_draft=False, sharded_accept=True,
        )  # fmt: skip
        return toks

    def disagrees(self, t: str, top: int, blocks: int = 4):
        """Why template ``t``'s launches are not SGLang's block on random blocks, or None. Every rank
        runs the same blocks to the end (the launches are collective: a rank that stopped at its first
        mismatch would leave the others waiting in the launch's rank exchange); the first
        disagreement is returned."""
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise

        device = self.w2.device
        g = torch.Generator(device=device).manual_seed(20261207)
        rng = torch.Generator(device=device).manual_seed(1234 + self.vstart)
        vocab = int(self.head.vocab_size)
        first = None
        for bs in self.batches(t, top):
            for it in range(blocks):
                base = (
                    torch.randn(
                        bs * self.gamma, self.width, generator=rng, device=device
                    )
                    * 3
                ).bfloat16()
                if it % 2:
                    base = (base.float() * 2).round().div(2).bfloat16()  # ties
                anchor = torch.randint(0, vocab, (bs,), generator=g, device=device)
                temps = torch.tensor(
                    [1.0, 0.0, 0.7, 1.3, 0.0, 0.6, 1.0, 0.0][:bs], device=device
                )
                if it == 0:
                    temps.zero_()
                offset = torch.randint(0, 1 << 40, (1,), generator=g, device=device)
                want_logits = torch.empty(bs, self.gamma, self.width, device=device)
                want = self._stock(
                    base,
                    anchor,
                    temps,
                    DraftNoise(key=self.key, offset=offset.clone()),
                    want_logits,
                )
                got_logits = torch.empty_like(want_logits)
                got = torch.empty(bs * self.gamma, dtype=torch.int64, device=device)
                off = offset.clone()
                self.block(base, anchor, temps, off, got, got_logits)
                torch.cuda.synchronize(device)
                why = None
                bad = int(
                    (
                        got_logits.view(torch.int32) != want_logits.view(torch.int32)
                    ).sum()
                )
                if not torch.equal(got.view(bs, self.gamma), want.long()):
                    why = (
                        f"{bs} rows: tokens {got.tolist()} vs SGLang's {want.tolist()}"
                    )
                elif bad:
                    why = f"{bs} rows: {bad} step logits differ from SGLang's"
                elif int(off.item()) != int(offset.item()) + 1:
                    why = f"{bs} rows: the noise counter did not advance once"
                elif any(self.runners[t].errors()):
                    why = f"{bs} rows: guard error words {self.runners[t].errors()}"
                first = first or why
        return first


def _agree(group, ok: bool) -> bool:
    import torch.distributed as dist

    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(flag.item())


def _factory(
    model, deadline_s, *, gamma, max_bs, greedy_draft, noise, draft_tokens,
    step_logits, step_temperatures,
):  # fmt: skip
    """SGLang's draft sampler factory: bs -> the kernels' step, or None (SGLang's)."""

    def keep(why):
        _LOGGER.info("DSpark draft: SGLang's Markov block runs (%s)", why)
        return lambda bs: None

    if greedy_draft:
        return keep("a greedy draft")
    group = getattr(model.markov_head, "_shard_group", None)
    if group is None:
        return keep("markov_w2 not TP-sharded")
    # What a rank does by itself, all of it, before the first vote: the head's conditions, the served batch
    # sizes' templates and their modules, what the launches read of the model. A read that raises is the
    # rank's vote against, like a reason
    sampler, top, templates = None, 0, []
    try:
        why = why_not(model, step_logits, gamma)
        if why is None:
            top = min(int(max_bs), BMAX)
            templates = sorted({TEMPLATE_OF[b] for b in range(1, top + 1)})
            if templates:
                sampler = _Sampler(
                    model,
                    gamma,
                    noise,
                    draft_tokens,
                    step_logits,
                    step_temperatures,
                    templates,
                )
    except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
        why = f"the launch cannot be prepared: {type(e).__name__}: {e}"
    if not _agree(group, why is None):
        return keep(why or "another rank's Markov head")
    if sampler is None:
        return keep("no batch size to serve")
    # ... then the runners' peer set-ups, and after the last of them the launches' compile, which the next
    # vote follows on every rank
    try:
        sampler.exchange(deadline_s)
        for t in templates:
            sampler.precompile(t, top)
    except ExchangeFailed:
        # a rank that failed inside a runner's peer set-up: the other ranks are in that exchange, not at
        # the agreement below. The server stops
        raise
    except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
        why = f"the launch does not build: {type(e).__name__}: {e}"
        sampler = None
    if not _agree(group, sampler is not None):
        return keep(why or "the launch did not build on another rank")
    served = []
    for t in templates:
        why = sampler.disagrees(t, top)
        if _agree(group, why is None):
            served += sampler.batches(t, top)
        elif group.rank_in_group == 0 or why:
            _LOGGER.info(
                "DSpark draft: SGLang's Markov block runs at batches %s (%s)",
                sampler.batches(t, top),
                why or "the launch disagrees with SGLang on another rank",
            )
    if not served:
        return keep("the launch disagrees with SGLang at every served batch size")
    if group.rank_in_group == 0:
        _LOGGER.info(
            "DSpark draft: the sampled Markov block in one launch at batch sizes %s",
            served,
        )
    served = frozenset(served)
    return lambda bs: sampler.step if bs in served else None
