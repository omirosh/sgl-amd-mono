# SPDX-License-Identifier: Apache-2.0
"""The requests ``TestMonokernelCheck`` sends its check server, as a function of a
machine's cached prompts alone.

Nothing of SGLang is imported here, so the list can be built, hashed and compared
without a server (``test/unit/test_deepseek_v4_check_requests.py`` pins it).

The KL test's prompts are cut at a random length a machine, and a check server's
counts and levels follow a prompt's length, so every request is made of the first
PROMPT_TOKENS tokens of cached prompts (every one has that many): the same token
ids on every machine. In the order they are sent:

- sixteen single prefixes, one request each;
- three requests of prefixes joined end to end, past the indexer's selection
  (SELECTS tokens of context: INDEX_TOPK 1024 at the ratio-4 compressor), 4,500,
  9,000 and 13,500 tokens: the selection drops 9 %, 54 % and 70 % of the compressed
  positions;
- the long prompt, the first twelve prefixes joined (LONG_TOKENS: 77 % dropped, and
  past the compressors' blocks);
- the staggered pair (``deepseek_v4_stagger.py``), two more prefixes.

All but the pair are sent one at a time and ask for NEW_TOKENS new tokens. A prefix
is used once, but for the long prompt's.

``long_prompts`` makes the long prompts of ``TestMonokernelVerify`` of the same
prefixes: what a long prompt's decode reads against its prefill follows the text the
prompt ends in, so those are the same token ids on every machine as well.
"""

import hashlib

PROMPT_TOKENS = 1500
NEW_TOKENS = 40
SINGLES = (0, 1, 2, *range(5, 18))
PAST = (range(18, 21), range(21, 27), range(27, 36))
LONG = range(12)
LONG_TOKENS = 18000
PAIR = (3, 4)
PAIR_NEW_TOKENS = (48, 200)
SELECTS = 4096


def sha256(ids) -> str:
    """Of a request's token ids, written in decimal and joined by single spaces."""
    return hashlib.sha256(" ".join(str(t) for t in ids).encode("utf-8")).hexdigest()


def tier(ids) -> str:
    """Which side of the indexer's selection a prompt is on: the tier the levels of
    its steps are read in."""
    return "past 4,096" if len(ids) > SELECTS else "up to 4,096"


def kind(name: str) -> str:
    """A request's kind, of its name: single, past, long, pair first, pair second."""
    return name.rstrip(" 0123456789")


def check_requests(
    prompts, cut: int = PROMPT_TOKENS, long_tokens: int = LONG_TOKENS
) -> list[tuple]:
    """[(name, token ids, max_new_tokens), ...] in the order the requests are sent;
    the last two are the staggered pair. ``prompts``: the machine's cached prompts
    (lists of token ids, no BOS), each of ``cut`` tokens or more."""
    prefixes = [p[:cut] for p in prompts]
    assert all(len(p) == cut for p in prefixes), (
        f"a cached prompt has fewer than {cut} tokens"
    )
    long = [t for i in LONG for t in prefixes[i]][:long_tokens]
    assert len(long) == long_tokens, "corpus too short"
    return [
        *((f"single {n}", prefixes[i], NEW_TOKENS) for n, i in enumerate(SINGLES, 1)),
        *(
            (f"past {n}", [t for i in group for t in prefixes[i]], NEW_TOKENS)
            for n, group in enumerate(PAST, 1)
        ),
        ("long", long, NEW_TOKENS),
        ("pair first", prefixes[PAIR[0]], PAIR_NEW_TOKENS[0]),
        ("pair second", prefixes[PAIR[1]], PAIR_NEW_TOKENS[1]),
    ]


def long_prompts(prompts, lengths, cut: int = PROMPT_TOKENS) -> list[list]:
    """Prompts of ``lengths`` tokens: the prompts' prefixes joined end to end and cut
    in overlapping windows, each beginning half the previous one's length further on.
    The first of LONG_TOKENS tokens is the check server's long prompt."""
    prefixes = [p[:cut] for p in prompts]
    assert all(len(p) == cut for p in prefixes), (
        f"a cached prompt has fewer than {cut} tokens"
    )
    text = [t for p in prefixes for t in p]
    out, at = [], 0
    for n in lengths:
        out.append(text[at : at + n])
        at += n // 2
    assert all(len(p) == n for p, n in zip(out, lengths)), "corpus too short"
    return out
