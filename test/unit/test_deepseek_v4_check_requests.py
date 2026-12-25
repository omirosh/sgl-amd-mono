# SPDX-License-Identifier: Apache-2.0
"""The requests the check server's test sends (``test/e2e/deepseek_v4_check_requests.py``):
no server, no GPU. The list is a function of a machine's cached prompts, so it is tried
on a made-up cache: 48 prompts of 1,600 ids, each id saying which prompt it is of and
where in it."""

import hashlib
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def cr():
    path = Path(__file__).resolve().parents[1] / "e2e/deepseek_v4_check_requests.py"
    spec = importlib.util.spec_from_file_location("deepseek_v4_check_requests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cache(prompts=48, tokens=1600):
    return [[10_000 * i + at for at in range(tokens)] for i in range(prompts)]


def _prefixes(ids, cut=1500):
    """The prompts a request is built from, in order -- each has to be there as its
    first ``cut`` ids."""
    pieces = [ids[at : at + cut] for at in range(0, len(ids), cut)]
    built = [piece[0] // 10_000 for piece in pieces]
    assert pieces == [[10_000 * i + at for at in range(cut)] for i in built]
    return built


def test_the_requests_are_the_same_prefixes_in_the_same_order(cr):
    sent = cr.check_requests(_cache())
    assert [name for name, _, _ in sent] == [
        *(f"single {n}" for n in range(1, 17)),
        "past 1",
        "past 2",
        "past 3",
        "long",
        "pair first",
        "pair second",
    ]
    # which cached prompts each request is made of: sixteen singles, three requests
    # of 3, 6 and 9 prefixes, the long prompt's twelve, the pair's two
    assert [_prefixes(ids) for _, ids, _ in sent] == [
        *([i] for i in (0, 1, 2, *range(5, 18))),
        [18, 19, 20],
        list(range(21, 27)),
        list(range(27, 36)),
        list(range(12)),
        [3],
        [4],
    ]
    assert [len(ids) for _, ids, _ in sent] == [
        *[1500] * 16,
        4500,
        9000,
        13500,
        18000,
        1500,
        1500,
    ]
    # the new tokens: 40 each one at a time, the pair's 48 and 200 -- 1,048 in all
    assert [new for _, _, new in sent] == [*[40] * 20, 48, 200]
    # a request's kind is in its name; the tier is the side of the indexer's
    # selection its prompt is on
    assert [cr.kind(name) for name, _, _ in sent] == [
        *["single"] * 16,
        *["past"] * 3,
        "long",
        "pair first",
        "pair second",
    ]
    assert [cr.tier(ids) for _, ids, _ in sent] == [
        *["up to 4,096"] * 16,
        *["past 4,096"] * 4,
        *["up to 4,096"] * 2,
    ]
    # a prefix is used once, but for the long prompt's twelve
    used = [i for name, ids, _ in sent if name != "long" for i in _prefixes(ids)]
    assert sorted(used) == list(range(36))


def test_the_list_is_the_prefixes_whatever_follows_them(cr):
    # the cached prompts differ in length from machine to machine: what a prompt
    # holds past its first 1,500 ids does not reach a request
    cache = _cache()
    longer = [p + [7] * (37 * i) for i, p in enumerate(cache)]
    assert cr.check_requests(longer) == cr.check_requests(cache)
    assert cr.check_requests([p[:1500] for p in cache]) == cr.check_requests(cache)
    # a cached prompt shorter than the cut is refused, wherever it is
    cache[47] = cache[47][:1499]
    with pytest.raises(AssertionError, match="fewer than 1500 tokens"):
        cr.check_requests(cache)


def test_the_long_prompts_are_windows_of_the_same_prefixes(cr):
    lengths = (18000, 21000, 24000, 27000)
    cache = _cache()
    got = cr.long_prompts(cache, lengths)
    # each begins half the previous one's length further on in the prefixes joined
    # end to end; the first is the check server's long prompt
    joined = [t for p in cache for t in p[:1500]]
    assert got == [
        joined[at : at + n] for at, n in zip((0, 9000, 19500, 31500), lengths)
    ]
    assert (
        got[0] == dict((name, ids) for name, ids, _ in cr.check_requests(cache))["long"]
    )
    # what a cached prompt holds past its first 1,500 ids does not reach a long prompt
    longer = [p + [7] * (37 * i) for i, p in enumerate(cache)]
    assert cr.long_prompts(longer, lengths) == got
    # the windows end 58,500 ids in: 39 prefixes; a prompt shorter than the cut is
    # refused, wherever it is
    assert cr.long_prompts(cache[:39], lengths) == got
    with pytest.raises(AssertionError, match="corpus too short"):
        cr.long_prompts(cache[:38], lengths)
    cache[47] = cache[47][:1499]
    with pytest.raises(AssertionError, match="fewer than 1500 tokens"):
        cr.long_prompts(cache, lengths)


def test_a_requests_hash_is_of_its_ids_in_decimal(cr):
    assert cr.sha256([5, 17, 100264]) == hashlib.sha256(b"5 17 100264").hexdigest()
    name, ids, _ = cr.check_requests(_cache())[16]
    assert name == "past 1" and cr.sha256(ids) == (
        hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()
    )
    # the order of the ids is in it
    assert cr.sha256([1, 2]) != cr.sha256([2, 1]) != cr.sha256([21])
