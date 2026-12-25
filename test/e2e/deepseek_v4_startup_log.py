"""What the serving test asks of the startup log of the recipe's server with the
monokernels on (``test_deepseek_v4_server.py``'s ``TestMonokernelVerify``).

Routing is fixed at startup, and a server that fell back answers right on SGLang's
own path: without this the file's other tests could pass with no launch made. Two
kinds of lines are held:

* what a rank says when it falls back (``FELL_BACK``) must not be there;
* what a rank says when a launch took its steps must be there, on every rank that
  says it. A fallback said in words the first list does not know, or not said, would
  pass that list alone: the span launches of every layer (``SERVED``, ``SPAN``), the
  draft's kernels, the verify metadata's one launch in the target's graph and in the
  draft's (``META_CAPTURED``), and the sampled Markov block's launch (``MARKOV``,
  which rank 0 says for the ranks).

All of it at the covered width, a step of one request. A graph of more requests is
SGLang's by design and says so in lines that are no failure here: the metadata build
of a larger batch, a Markov block that stays SGLang's at larger batch sizes.

``failures(log)`` is a function of the log's text, so
``test/unit/test_deepseek_v4_startup_log.py`` tries it on a server's own startup
lines: whole, with each line it requires taken out, and with each fallback put in.
"""

import re

TOKENS = 7  # a verify step's rows a request (a DSpark block of 6 and the anchor)
BATCHES = (1,)  # the requests a covered verify step holds
LAYERS = 61
RANKS = 8
# every rank's startup lines: SGLang's on the routed steps, then the build's
# (layer_launch.served_line) and each batch's first eager and first captured step
RUNS = "monokernel deepseek_v4_hip on gfx950 runs target_verify steps of batch size "
SERVED = re.compile(
    r"monokernel deepseek_v4_hip: verify steps of (\d+) x 7 rows: pre and post launches "
    r"in layers (\S+) \((\d+) of (\d+)\), the post launch with the next layer's pre in "
    r"layers (\S+) \((\d+)\); check: (\w+); hooks set: (.*); rank \d+"
)
SPAN = re.compile(
    r"monokernel deepseek_v4_hip: the first (eager|captured in a graph) step of "
    r"(\d+) x 7 rows made span launches (.*)"
)
KIND = re.compile(r"(\w+) (\d+) of (\d+)")
DRAFT_BUILT = "monokernel deepseek_v4_dspark_draft_hip: draft kernels at batches [1]"
DRAFT_RUNS = (
    "monokernel deepseek_v4_dspark_draft_hip on gfx950: draft steps of "
    "batch size 1 x 6 tokens in a captured graph run the draft kernels"
)
META_ROUTING = "DSV4 verify metadata: routing"
# verify_meta/glue.py, at a model's captured graph: the fused build was captured, or
# why SGLang's was
META_CAPTURED = (
    "DSV4 verify metadata: the {model} graph of {batch} requests captures the fused "
    "build (one launch)"
)
META_KEPT = re.compile(
    r"DSV4 verify metadata: the (target verify|draft) graph of (\d+) requests "
    r"(is SGLang's build by design|keeps SGLang's build) \((.*)\)"
)
# draft_sampler.py: the batch sizes whose sampled Markov block is one launch (rank 0
# says it once the ranks agreed), or what kept SGLang's block -- at every batch size,
# or "at batches [...]" alone
MARKOV = re.compile(
    r"DSpark draft: the sampled Markov block in one launch at batch sizes \[([\d, ]*)\]"
)
MARKOV_KEPT = re.compile(
    r"DSpark draft: SGLang's Markov block runs(?: at batches \[([\d, ]*)\])? \((.*)\)"
)
# what a server that fell back says: right answers, on SGLang's own layers
FELL_BACK = (
    "layers on SGLang's own forward",
    "post launches without the next layer's pre",
    "first-step check DISAGREES",
    "next-pre check DIFFERS",
    "next-pre check: the post launch did not run",
    "the ranks differ on whether the post launch runs",
    "the ranks did not make the same span launches",
    "the post launch with the next layer's pre is refused",
    "the verify steps run the one-launch layer",
    "the draft's own forward",
    # a call the launches are built for and did not take, said at a rank's first one
    "the launches did not take a call",
    "a post launch ran without the next layer's pre",
    # a step the metadata launch is made for and did not take (one it is not made
    # for -- another batch size, an eager step -- "is SGLang's build by design")
    "keeps SGLang's build (",
    # the draft's embedding launch left to SGLang's embedding (the ranks' agreement
    # at the first routed step): the draft's stages keep their launches, so no other
    # line of the log changes
    "draft embedding: SGLang's runs",
)


def _sizes(text) -> set:
    return {int(n) for n in text.split(",") if n.strip()}


def failures(log: str, batches=BATCHES, layers: int = LAYERS) -> list:
    """What the startup log lacks, or says, of a server whose every rank runs the
    launches at verify steps of ``batches`` requests ([]: nothing)."""
    bad = []

    def hold(ok, said):
        if not ok:
            bad.append(said)

    hold(
        f"{RUNS}{list(batches)} x {TOKENS} tokens" in log,
        f"no rank said that the monokernel runs the verify steps of {list(batches)} "
        f"x {TOKENS} tokens",
    )
    for said in FELL_BACK:
        hold(said not in log, f"a fallback's line: {said!r}")
    # what each rank serves: every layer in its two launches, each layer's second
    # launch but the last one's with the next layer's first half; this recipe sets
    # none of the repository's hooks (the line lists those three alone: a harness's
    # own variables of the package, its kernel cache's directory, are not said)
    served = SERVED.findall(log)
    ranks = len(served)
    hold(ranks >= RANKS, f"{ranks} rank(s) said what they serve (need {RANKS})")
    want = (
        "1",
        f"0-{layers - 1}",
        str(layers),
        str(layers),
        f"0-{layers - 2}",
        str(layers - 1),
        "first",
        "none",
    )
    for line in served:
        hold(line == want, f"a rank serves {line}, not {want}")
    # the step's in-graph attention metadata in one launch, and the draft's kernels
    hold(META_ROUTING in log, "no rank said that the verify metadata's build is routed")
    built = log.count(DRAFT_BUILT)
    hold(built == ranks, f"{built} of {ranks} rank(s) built the draft's kernels")
    # they run in the captured graphs (a draft step of one request that the kernels'
    # entry declined would say "the draft's own forward": FELL_BACK)
    runs = log.count(DRAFT_RUNS)
    hold(
        runs == ranks,
        f"{runs} of {ranks} rank(s) said that the draft's steps of one request run "
        "the draft kernels in a captured graph",
    )
    # each rank's first eager and first captured step of one request: every launch of
    # the step, none handed back to SGLang's own layer, no pair left out. A captured
    # step holds exactly its launches; the eager first step is the first-step check,
    # which also makes the two launches each paired launch stands in for
    steps = {}
    for how, batch, rest in SPAN.findall(log):
        # a step of two or more requests is not routed: it never reports launches
        hold(
            int(batch) in batches,
            f"the first {how} step of {batch} requests made span launches",
        )
        hold("own forward ran" not in rest, f"the first {how} step: {rest}")
        hold(
            "without the next layer's pre" not in rest, f"the first {how} step: {rest}"
        )
        kinds = {kind: (int(did), int(of)) for kind, did, of in KIND.findall(rest)}
        hold(
            {kind: of for kind, (_, of) in kinds.items()}
            == {"nextPre": layers - 1, "post": layers, "pre": 1},
            f"the first {how} step's launches: {rest}",
        )
        for kind, (did, of) in kinds.items():
            exact = how == "captured in a graph"
            hold(
                did == of if exact else did >= of,
                f"{kind} launches of the first {how} step: {did} of {of}",
            )
        steps.setdefault(how, []).append(kinds)
    for how in ("eager", "captured in a graph"):
        said = len(steps.get(how, ()))
        hold(said == ranks, f"{said} of {ranks} rank(s) said their first {how} step")
    # the verify metadata's one launch in both models' captured graphs, on every rank
    # (a rank whose graph holds SGLang's build says why: by design at another batch
    # size, which is no failure; at a covered one, a fallback)
    kept = {}
    for model, batch, how, why in META_KEPT.findall(log):
        kept.setdefault((model, int(batch)), set()).add(f"{how} ({why})")
    for batch in batches:
        for model in ("target verify", "draft"):
            captured = log.count(META_CAPTURED.format(model=model, batch=batch))
            instead = "; ".join(sorted(kept.get((model, batch), ())))
            hold(
                captured == ranks,
                f"{captured} of {ranks} rank(s) said that the {model} graph of "
                f"{batch} request(s) captured the fused metadata build"
                + (f"; said instead: {instead}" if instead else ""),
            )
    # the sampled Markov block in one launch at the covered batch sizes (the recipe's
    # draft is sampled). SGLang's block at other batch sizes alone is no failure
    sampled = MARKOV.findall(log)
    hold(
        bool(sampled),
        "no rank said that the sampled Markov block runs in one launch",
    )
    for sizes in sampled:
        hold(
            set(batches) <= _sizes(sizes),
            f"the sampled Markov block is one launch at batch sizes [{sizes}], not "
            f"at {list(batches)}",
        )
    for sizes, why in MARKOV_KEPT.findall(log):
        hold(
            bool(sizes) and not set(batches) & _sizes(sizes),
            "SGLang's Markov block runs at "
            + (f"batches [{sizes}]" if sizes else "every batch size")
            + f" ({why})",
        )
    return bad
