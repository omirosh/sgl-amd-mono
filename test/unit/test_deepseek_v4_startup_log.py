# SPDX-License-Identifier: Apache-2.0
"""What the serving test asks of the server's startup log
(``test/e2e/deepseek_v4_startup_log.py``): no server, no GPU.

The judgement is a function of the log's text, so it is tried on text.
``data/deepseek_v4_startup_log.txt`` holds a server's own startup lines (the recipe
of ``test/e2e/deepseek_v4_server.py`` with the monokernels on, MI355X, TP8, as they
were written, each from its timestamp on): the 201 lines of the 8 ranks that the
judgement reads, those of the graphs of 2 to 8 requests among them. The judgement
has to pass them; to refuse them with one line it requires taken out -- every rank's
line of a kind, and one rank's alone -- for that line's reason; to refuse them with a
fallback's line put in; and to keep passing where a graph of more requests alone
stays SGLang's.
"""

import importlib.util
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent / "data"
RANKS = 8


def _module():
    path = Path(__file__).resolve().parents[1] / "e2e/deepseek_v4_startup_log.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_startup_log", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sl = _module()
TEXT = (DATA / "deepseek_v4_startup_log.txt").read_text()
META = "DSV4 verify metadata: the {} graph of {} requests {}"
MARKOV = "DSpark draft: the sampled Markov block in one launch at batch sizes [1]"
# a line the judgement requires: (words that only that line has, the ranks that say
# it, words of the failure when it is missing)
REQUIRED = {
    "SGLang's line of the routed steps": (sl.RUNS, RANKS, "runs the verify steps"),
    "what a rank serves": ("verify steps of 1 x 7 rows", RANKS, "what they serve"),
    "the metadata build routed": (sl.META_ROUTING, RANKS, "build is routed"),
    "the draft's kernels built": (sl.DRAFT_BUILT, RANKS, "built the draft's kernels"),
    "the draft's kernels in the graph": (
        sl.DRAFT_RUNS,
        RANKS,
        "run the draft kernels in a captured graph",
    ),
    "the first eager step": (
        "the first eager step of 1 x 7 rows",
        RANKS,
        "said their first eager step",
    ),
    "the first captured step": (
        "the first captured in a graph step of 1 x 7 rows",
        RANKS,
        "said their first captured in a graph step",
    ),
    "the metadata launch in the target's graph": (
        META.format("target verify", 1, "captures the fused build"),
        RANKS,
        "the target verify graph of 1 request(s) captured the fused metadata build",
    ),
    "the metadata launch in the draft's graph": (
        META.format("draft", 1, "captures the fused build"),
        RANKS,
        "the draft graph of 1 request(s) captured the fused metadata build",
    ),
    "the sampled Markov block's launch": (MARKOV, 1, "sampled Markov block"),
}
# said by every rank, held on any: one rank's line alone is not missed
ON_ANY_RANK = ("SGLang's line of the routed steps", "the metadata build routed")


def _lines(keep) -> str:
    return "".join(ln for ln in TEXT.splitlines(keepends=True) if keep(ln))


def _with(*lines) -> str:
    return TEXT + "".join(f"[2026-12-19 13:40:33 TP3 PID27004] {ln}\n" for ln in lines)


def _swapped(old: str, new: str, rank=None) -> str:
    """The log with ``old`` replaced by ``new`` in every rank's line (or ``rank``'s)."""
    out, hit = [], 0
    for ln in TEXT.splitlines(keepends=True):
        if old in ln and (rank is None or f" TP{rank} " in ln):
            ln, hit = ln.replace(old, new), hit + 1
        out.append(ln)
    assert hit, old
    return "".join(out)


def test_a_servers_own_startup_lines_pass():
    assert sl.failures(TEXT) == []
    # every line of the file is one the judgement reads, and each kind it requires
    # is there on the ranks that say it
    assert len(TEXT.splitlines()) == 201
    for words, ranks, _ in REQUIRED.values():
        assert TEXT.count(words) == ranks, words


@pytest.mark.parametrize("name", REQUIRED)
def test_the_log_without_a_line_it_requires_fails(name):
    words, _, said = REQUIRED[name]
    bad = sl.failures(_lines(lambda ln: words not in ln))
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("name", [n for n in REQUIRED if n not in ON_ANY_RANK])
def test_the_log_without_one_ranks_line_fails(name):
    words, ranks, said = REQUIRED[name]
    rank = 5 if ranks == RANKS else 0  # (rank 0 says the Markov block's line)
    bad = sl.failures(_lines(lambda ln: not (words in ln and f" TP{rank} " in ln)))
    assert any(said in b for b in bad), bad


@pytest.mark.parametrize("said", sl.FELL_BACK)
def test_a_fallbacks_line_fails(said):
    bad = sl.failures(_with(f"monokernel deepseek_v4_hip: {said} of layer 3"))
    assert f"a fallback's line: {said!r}" in bad


def test_sglangs_embedding_on_every_rank_fails():
    """The draft's embedding launch falls back by itself -- one rank does not read its
    shard, and every rank runs SGLang's embedding --, and the stages keep their
    launches: every line the check requires is still there, so the fallback's own
    line has to fail it."""
    said = "draft embedding: SGLang's runs on every rank ({})"
    lines = [
        said.format("another rank does not read its shard")
        if rank < RANKS - 1
        # (the rank whose shard holds a padded row)
        else said.format("NotImplementedError: vocab padding 1 / added vocab 0")
        for rank in range(RANKS)
    ]
    text = TEXT + "".join(
        f"[2026-12-19 13:40:20 TP{rank} PID{27001 + rank}] {line}\n"
        for rank, line in enumerate(lines)
    )
    assert sl.failures(text) == [
        "a fallback's line: \"draft embedding: SGLang's runs\""
    ]


@pytest.mark.parametrize("model", ["target verify", "draft"])
@pytest.mark.parametrize(
    "instead",
    [
        "is SGLang's build by design (this model's steps are not routed)",
        "is SGLang's build by design (step not served by the monokernel forward)",
        "keeps SGLang's build (disagreed at the first call)",
    ],
)
def test_a_graph_of_one_request_that_holds_sglangs_metadata_build_fails(model, instead):
    """A graph of one request is the covered width: SGLang's build there is a
    fallback, whether the line calls it one or not, and the failure says why."""
    old = META.format(model, 1, "captures the fused build (one launch)")
    bad = sl.failures(_swapped(old, META.format(model, 1, instead), rank=6))
    assert any(
        b.startswith(f"7 of 8 rank(s) said that the {model} graph of 1 request(s)")
        and b.endswith(f"said instead: {instead}")
        for b in bad
    ), bad


@pytest.mark.parametrize(
    "instead, said",
    [
        # the factory's reasons to keep SGLang's block at every batch size
        (
            "DSpark draft: SGLang's Markov block runs (a greedy draft)",
            "SGLang's Markov block runs at every batch size (a greedy draft)",
        ),
        (
            "DSpark draft: SGLang's Markov block runs (the launch disagrees with "
            "SGLang at every served batch size)",
            "SGLang's Markov block runs at every batch size (the launch disagrees",
        ),
        # one template's batches: batch one is the covered width
        (
            "DSpark draft: SGLang's Markov block runs at batches [1] (1 rows: 3 step "
            "logits differ from SGLang's)",
            "SGLang's Markov block runs at batches [1] (1 rows: 3 step logits",
        ),
    ],
)
def test_sglangs_markov_block_at_one_request_fails(instead, said):
    bad = sl.failures(_swapped(MARKOV, instead))
    assert "no rank said that the sampled Markov block runs in one launch" in bad
    assert any(b.startswith(said) for b in bad), bad


def test_a_markov_launch_that_does_not_serve_one_request_fails():
    bad = sl.failures(_swapped("batch sizes [1]", "batch sizes [2]"))
    assert bad == [
        "the sampled Markov block is one launch at batch sizes [2], not at [1]"
    ]


def test_a_larger_batch_that_stays_sglangs_passes():
    """Past the covered width a graph is SGLang's by design, and says so."""
    # the file's own lines of the graphs of 2 to 8 requests, both models, every rank
    assert TEXT.count("is SGLang's build by design (batch ") == 2 * 7 * RANKS
    # a Markov block that is one launch at one request and SGLang's at two
    two = "DSpark draft: SGLang's Markov block runs at batches [2] (2 rows: tokens differ)"
    assert sl.failures(_with(two)) == []
    # ... or one launch at both, with the metadata launch in a graph of two requests
    both = _swapped("batch sizes [1]", "batch sizes [1, 2]")
    both += f"[2026-12-19 13:40:21 TP0 PID27001] {META.format('draft', 2, 'captures the fused build (one launch)')}\n"
    assert sl.failures(both) == []


@pytest.mark.parametrize(
    "old, new, said",
    [
        # a captured step holds exactly its launches
        ("post 61 of 61, pre 1 of 1", "post 60 of 61, pre 1 of 1", "post launches of"),
        # the eager first step makes them all, and more
        (
            "post 121 of 61",
            "post 59 of 61",
            "post launches of the first eager step: 59 of 61",
        ),
        # a layer handed back to SGLang's own forward, a pair left out
        ("pre 1 of 1", "pre 1 of 1, own forward ran 2", "own forward ran"),
        ("nextPre 60 of 60", "nextPre 59 of 59", "step's launches"),
        # a step of two requests is not routed
        ("step of 1 x 7 rows made", "step of 2 x 7 rows made", "step of 2 requests"),
        # what a rank serves: every layer, the check at the first step, no hook
        ("layers 0-60 (61 of 61)", "layers 0-59 (60 of 61)", "a rank serves"),
        ("check: first", "check: every", "a rank serves"),
        ("hooks set: none", "hooks set: SGLANG_AMD_MONO_CHECK=1", "a rank serves"),
    ],
)
def test_a_rank_that_made_other_launches_fails(old, new, said):
    bad = sl.failures(_swapped(old, new, rank=2))
    assert any(said in b for b in bad), bad
