"""DeepSeek-V4-Pro with --enable-amd-monokernel on MI355X, TP8, with DSpark.

Verify steps of one request (7 rows) run SGLang's forward with each decoder layer
switched to two span launches (``sgl_amd_mono/deepseek_v4/layer_launch.py``), a
layer's second launch running the next layer's first half as well; a step of two or
more requests is not routed and runs the normal path. The startup log is checked
first (``deepseek_v4_startup_log.py``): every layer is on its launches on every rank,
the first eager and the first captured step made all of them, the draft's kernels,
the verify metadata's launch in both captured graphs and the sampled Markov block's
launch took the steps of one request, nothing fell back and no step of another batch
was routed, because without that every other test could pass on the normal path alone.
Then the tokens of covered steps are scored again by the normal prefill path (KL),
at one request a step, at two (past the covered width) and on long prompts; a
passkey planted in a long prompt is found; and GSM8K steps past the covered width
and back.

Two more servers, each launched by its own test. ``TestMonokernelCheck``: the
repository's check hook without decode graphs, where every verify step of one
request runs each layer's launches and then the layer's own forward on the same
rows; every layer must be checked on every rank, and what the ranks' lines say is
held to ``deepseek_v4_check_log.py``: where every rank's two routers picked the same
experts for every row, no check may disagree and the residual streams a layer hands
on (the spec's ``layer.x_out``) must be within the spec's bounds; the other calls,
and how many there are, are bounded. This is the one run that compares the launches'
values with SGLang's on served rows: a server with graphs checks its first step on
a capture's all-zero warm-up. ``TestMonokernelFault``: a rank that stalls in a
launch's wait stops every rank, and no token of the failed step reaches the client.

``DEEPSEEK_V4_PRO_MODEL_PATH`` names the checkpoint, and
``DEEPSEEK_V4_PRO_DSPARK_MODEL_PATH`` the checkpoint the servers take the DSpark
draft from where the first has none (``deepseek_v4_server.py``). Without the second
the recipe names no draft, and the checkpoint has to carry it, as
deepseek-ai/DeepSeek-V4-Pro-0813 does: SGLang refuses a DSpark server without a
draft as it reads its arguments, before it loads anything, and the failed launch's
report holds what it said (SGLang's launcher hands a server's output to the test
process as well).
Loading the checkpoint takes about twenty minutes a server.
``DEEPSEEK_V4_PRO_SERVER_URL`` runs ``TestMonokernelVerify`` against a server that
is already up (the recipe of ``deepseek_v4_server.py`` with
``--enable-amd-monokernel``) instead of launching one, and skips the two tests that
launch their own; ``DEEPSEEK_V4_PRO_SERVER_LOG`` is that server's log file, for the
startup check. ``DEEPSEEK_V4_PRO_CHECK_LOG`` names a file ``TestMonokernelCheck``
leaves its server's log in and, next to it, ``<that file>.requests.json``: where each
request's lines are in that log, and the sha256 of each request's token ids.
"""

import glob
import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests
import torch
from deepseek_v4_check_log import TIERS, judge, log_failures, parse, tiered
from deepseek_v4_check_requests import (
    check_requests,
    kind,
    long_prompts,
    sha256,
    tier,
)
from deepseek_v4_server import ARGS, ENV, MODEL
from deepseek_v4_stagger import checked_alone
from deepseek_v4_stagger import facts as stagger_facts
from deepseek_v4_stagger import shape, staggered
from deepseek_v4_startup_log import BATCHES, LAYERS, RUNS, SERVED, TOKENS
from deepseek_v4_startup_log import failures as startup_failures
from sglang.test.few_shot_gsm8k import run_eval as run_eval_few_shot_gsm8k
from sglang.test.kl_test_utils import compare_kl_divergence, get_input_ids
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

LAUNCH_TIMEOUT = 3600
# After a server of this file is stopped, the GPUs' memory has to be back before the
# next launch. amdgpu says how many bytes of a card's VRAM are in use (an idle card
# holds about 0.3 GiB): the wait ends when every card is below VRAM_FREE GiB, or
# after VRAM_WAIT seconds
VRAM_USED = "/sys/class/drm/card*/device/mem_info_vram_used"
VRAM_FREE, VRAM_WAIT = 4, 60
URL = os.environ.get("DEEPSEEK_V4_PRO_SERVER_URL") or DEFAULT_URL_FOR_TEST
LOG = os.environ.get("DEEPSEEK_V4_PRO_SERVER_LOG")
# decode against prefill: the calls made at each step batch (4 prompts each). Two
# requests a step are past the covered width: SGLang's own path, on the cache rows
# covered steps wrote before
GROUPS = {1: 4, 2: 2}
# 8-shot GSM8K, 200 questions, 6 at a time, on 8x MI355X; the monokernels off (five
# calls on one server) / on (31 runs, each on its own server): 0.975 to 0.985 /
# 0.965 to 0.99. The bound fails a run from 190 correct answers down, three under
# the lowest of these.
GSM8K_BOUND = 0.95
# decode vs prefill, mean KL of a step batch's prompts (a prompt now and then has
# a heavy tail on either path)
KL_BOUND = 0.03
# long prompts: the compressors and the indexer read many completed blocks
LONG_PROMPT_TOKENS = (18000, 21000, 24000, 27000)
# the mean KL of two long prompts, as test_deepseek_v41_server.py holds the mean of its
# four: one long prompt alone follows the text it ends in, and reads another value at
# each send. A bound for gross failures: the launches' values are held call by call by
# TestMonokernelCheck. On these prompts, the monokernels off (three sends) / on (five):
# 0.0035 to 0.0047 / 0.0028 to 0.0086 for the two sent one a step, 0.0023 to 0.0049 /
# 0.0012 to 0.0062 for the two sent together
LONG_KL_BOUND = 0.06
# The KL test's prompts are cut at a random length a machine (kl_test_utils.get_input_ids:
# 3000 * random.uniform(0.5, 1.5) tokens, unseeded, when a machine first builds its
# cache). A check server's counts and levels follow a prompt's length, and a long
# prompt's KL the text it ends in, so the check test's requests and the long prompts
# are the same on every machine: the first CHECK_PROMPT_TOKENS tokens of each cached
# prompt (every one has that many), joined end to end where a request is longer
CHECK_PROMPT_TOKENS = 1500
# a mark is the length of the server's two log files at a moment. When the server came
# up, and after each of the requests sent one at a time, it is taken MARK_WAIT seconds
# after the launch or the request returned: no request runs meanwhile, and every rank
# has written the last step's lines
MARK_WAIT = 2
PASSKEY = "4861372950"
# the check server's staggered pair (deepseek_v4_stagger.py): the two requests' new
# tokens; the tokens the first decodes before the second is sent, and those the second
# has to decode after the first ended -- a 128-token compress block and a step more, so
# a block that SGLang's steps began is closed by the launches. (Measured on 48 pairs of
# these prompts: while the first request decodes its last 32 tokens the second decodes
# 12 to 58, which leaves it 142 or more. The pair sent here had decoded 15 to 23 when
# its first request ended, in six runs -- five at this length, one of the two prompts
# whole at 4,500 tokens --, which leaves it 177 or more.)
STAGGER, STAGGER_ALONE = (48, 200), (16, 135)


def _token_routed_layers() -> range:
    """The layers the model routes by the token id (SGLang's ``DeepseekV2MoE.is_hash``:
    the first ``num_hash_layers`` of the model's config)."""
    path = Path(MODEL) / "config.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(MODEL, "config.json"))
    return range(int(json.loads(path.read_text()).get("num_hash_layers", 0)))


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _launch(extra_args=(), extra_env=None, log=None):
    """The recipe's server with the monokernels on, and what a test adds."""
    return popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=ARGS + ["--enable-amd-monokernel", *extra_args],
        env={**os.environ, **ENV, **(extra_env or {})},
        return_stdout_stderr=log,
    )


def _stop(process):
    """Stop a server of this file, then wait until the GPUs' memory is back, for the
    next launch to find it, and say how long that took. SGLang's own wait for it
    (``wait_for_gpu_release``) reads NVML, which an AMD node does not have."""
    terminate_and_kill_process_tree(process)
    start = time.time()
    while True:
        try:
            used = [int(Path(f).read_text()) for f in glob.glob(VRAM_USED)]
        except (OSError, ValueError):
            used = []
        if not used:
            # the 15 s the CI waits after a server of its own (run_model.py, ``stop``)
            time.sleep(15)
            said = "no card to read, waited 15 s"
            break
        most, waited = max(used) / 2**30, time.time() - start
        if most < VRAM_FREE:
            said = f"back after {waited:.0f} s ({most:.1f} GiB on a card)"
            break
        if waited >= VRAM_WAIT:
            said = f"not back after {VRAM_WAIT} s ({most:.1f} GiB on a card), going on"
            break
        time.sleep(1)
    print(f"GPU memory after a stop: {said}", flush=True)


def _logprobs(*, input_ids, max_new_tokens, logprob_start_len):
    """Greedy /generate of every prompt from an empty cache, with logprobs. The
    prompts of one call decode together: a step of that many requests."""
    requests.post(
        URL + "/flush_cache", params={"timeout": 30}, timeout=40
    ).raise_for_status()
    r = requests.post(
        URL + "/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": logprob_start_len,
        },
        timeout=3600,
    )
    r.raise_for_status()
    results = r.json()
    return results if isinstance(results, list) else [results]


def _decode_against_prefill(prompts, max_new_tokens):
    """(the prefill path's logprobs, the decode path's) of the tokens the prompts
    decode to together."""
    decoded = _logprobs(
        input_ids=prompts, max_new_tokens=max_new_tokens, logprob_start_len=-1
    )
    outputs = [[x[0] for x in r["meta_info"]["output_token_logprobs"]] for r in decoded]
    # the same tokens scored again by a prefill of prompt and output
    full = [p + r["output_ids"] for p, r in zip(prompts, decoded)]
    prefill = _logprobs(input_ids=full, max_new_tokens=0, logprob_start_len=0)
    inputs = [
        [x[0] for x in r["meta_info"]["input_token_logprobs"]][-len(o) :]
        for r, o in zip(prefill, outputs)
    ]
    return inputs, outputs


def _prompts():
    """Prompts of natural text: the KL test's LongBench-v2 prompts (about 3000
    tokens each, cached)."""
    return get_input_ids(tokenizer_path=MODEL, num_samples=48, trust_remote_code=True)


def _long_prompts():
    """Long prompts, the same on every machine: the cached prompts' prefixes joined
    end to end, in overlapping windows (``deepseek_v4_check_requests.long_prompts``)."""
    return long_prompts(_prompts(), LONG_PROMPT_TOKENS, CHECK_PROMPT_TOKENS)


def _cut_steps(lines, layers, ranks: int) -> str:
    """What says that a stretch of the check server's log is not whole steps ("": it
    is). ``lines``: its check lines (``deepseek_v4_check_log.parse``). Every layer on
    every rank writes one line a checked step, so over whole steps each (rank, layer)
    wrote the same number of lines, and at least one. A stretch where they did not was
    cut inside a step by a mark, or holds a call that some layers did not take
    (``layer_launch.step_inputs`` declines by the layer's compress ratio or indexer,
    so only some layers lose a line)."""
    per = {}
    for line in lines:
        key = (line["rank"], line["layer"])
        per[key] = per.get(key, 0) + 1
    counts = sorted(
        (per.get((rank, layer), 0), rank, layer)
        for rank in range(ranks)
        for layer in layers
    )
    if counts and 1 <= counts[0][0] == counts[-1][0]:
        return ""
    if not counts:
        return "no rank said what it serves: nobody to count the check lines of"
    (low, rank, layer), high = counts[0], counts[-1]
    return (
        f"a (rank, layer) wrote from {low} (rank {rank}, layer {layer}) to {high[0]} "
        f"(rank {high[1]}, layer {high[2]}) check lines: not whole steps of every layer "
        f"on every rank (a mark that cut a step, or a layer that did not take a call)"
    )


@unittest.skipIf(
    _gfx950_gpus() < 8 and "DEEPSEEK_V4_PRO_SERVER_URL" not in os.environ,
    "needs 8 gfx950 GPUs",
)
class TestMonokernelVerify(CustomTestCase):
    """DSpark verify steps: one request a step on the launches, two or more requests
    a step on the normal path."""

    PARALLEL = 6  # GSM8K: steps past the covered width as the batch fills, and back

    @classmethod
    def setUpClass(cls):
        cls.process, cls.logs = None, ()
        if "DEEPSEEK_V4_PRO_SERVER_URL" in os.environ:
            return  # a server that is already up
        cls.logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        cls.process = _launch(["--watchdog-timeout", "600"], log=cls.logs)

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            _stop(cls.process)
        for log in cls.logs:
            log.close()

    def _log(self) -> str:
        if self.logs:
            return "".join(Path(f.name).read_text() for f in self.logs)
        if not LOG:
            self.skipTest("DEEPSEEK_V4_PRO_SERVER_LOG names no log of the server")
        return Path(LOG).read_text(errors="replace")

    def test_the_covered_batches_run_the_launches(self):
        # routing is fixed at startup; without this the other tests could pass on the
        # normal path. What the log has to say on every rank, and what it must not
        # say, is deepseek_v4_startup_log.py's: the span launches of every layer, the
        # draft's kernels, the verify metadata's launch in the target's and the
        # draft's captured graph, the sampled Markov block's launch, and none of a
        # fallback's lines
        self.assertEqual(startup_failures(self._log(), BATCHES, LAYERS), [])

    def test_covered_steps_match_prefill(self):
        # b prompts of one call decode in steps of b requests: the covered width,
        # then one past it (the normal path between covered steps); the re-scoring
        # prefill is the normal path. A prompt now and then has a heavy tail on
        # either path: a batch's bound is on the mean over several calls' prompts
        prompts, at = _prompts(), 0
        for batch, calls in GROUPS.items():
            inputs, outputs = [], []
            for _ in range(calls):
                group, at = prompts[at : at + batch], at + batch
                scored, decoded = _decode_against_prefill(group, max_new_tokens=256)
                inputs += scored
                outputs += decoded
            compare_kl_divergence(
                input_logprobs=inputs,
                output_logprobs=outputs,
                ACC_THRESHOLDS={MODEL: {"kl_div": KL_BOUND}},
                model_name=MODEL,
                test_name=f"steps of {batch} requests",
            )

    def test_long_prompts_match_prefill(self):
        prompts = _long_prompts()
        print(f"the long prompts: {[(len(p), sha256(p)) for p in prompts]}")
        # one request a step runs the launches: two prompts, each sent alone, held
        # together
        alone = [_decode_against_prefill([p], max_new_tokens=128) for p in prompts[:2]]
        compare_kl_divergence(
            input_logprobs=[row for inputs, _ in alone for row in inputs],
            output_logprobs=[row for _, outputs in alone for row in outputs],
            ACC_THRESHOLDS={MODEL: {"kl_div": LONG_KL_BOUND}},
            model_name=MODEL,
            test_name="two long prompts, one a step",
        )
        # then two long requests a step (past the covered width: the normal path)
        inputs, outputs = _decode_against_prefill(prompts[2:4], max_new_tokens=128)
        compare_kl_divergence(
            input_logprobs=inputs,
            output_logprobs=outputs,
            ACC_THRESHOLDS={MODEL: {"kl_div": LONG_KL_BOUND}},
            model_name=MODEL,
            test_name="two long prompts a step",
        )

    def test_passkey_in_a_long_prompt(self):
        # the compressed blocks and the indexer's picks must keep the passkey's
        # early block for the steps that answer
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        tok = get_tokenizer(MODEL, trust_remote_code=True)
        prompt = _long_prompts()[1]
        cut = len(prompt) // 5
        needle = tok.encode(
            f" The passkey is {PASSKEY}. Remember it: {PASSKEY}. ",
            add_special_tokens=False,
        )
        question = tok.encode(
            " What is the passkey? The passkey is", add_special_tokens=False
        )
        r = requests.post(
            URL + "/generate",
            json={
                "input_ids": prompt[:cut] + needle + prompt[cut:] + question,
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            },
            timeout=600,
        )
        text = r.json()["text"]
        print(f"passkey answer: {text!r}")
        self.assertIn(PASSKEY, text)

    def test_gsm8k_past_the_largest_width(self):
        host, port = URL.rsplit("/", 1)[-1].rsplit(":", 1)
        args = SimpleNamespace(
            num_shots=8,
            data_path=None,
            num_questions=200,
            parallel=self.PARALLEL,
            max_new_tokens=512,
            host=host,
            port=int(port),
        )
        metrics = run_eval_few_shot_gsm8k(args)
        print(f"{metrics=}")
        self.assertGreater(metrics["accuracy"], GSM8K_BOUND)


@unittest.skipIf(
    _gfx950_gpus() < 8 or "DEEPSEEK_V4_PRO_SERVER_URL" in os.environ,
    "needs 8 gfx950 GPUs and launches its own server",
)
class TestMonokernelCheck(CustomTestCase):
    """The check hook on a served model: every layer's launches against the layer's
    own forward on the rows of real requests, within the spec's numerics."""

    def test_each_layer_within_the_specs_numerics(self):
        from sgl_amd_mono.deepseek_v4 import spec

        bounds = {
            "cos": spec.NUMERICS.bound("layer.x_out.cosine"),
            "rel": spec.NUMERICS.bound("layer.x_out.rel"),
        }
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            # without decode graphs every verify step is eager, and checked; each
            # step then runs every layer twice
            process = _launch(
                ["--disable-decode-cuda-graph", "--watchdog-timeout", "1200"],
                {"SGLANG_AMD_MONO_CHECK": "1"},
                (out, err),
            )
            try:
                # the requests (deepseek_v4_check_requests.py): prefixes of the cached
                # prompts, the same token ids on every machine; the last two the pair
                cached = _prompts()
                assert all(
                    len(p[:CHECK_PROMPT_TOKENS]) == CHECK_PROMPT_TOKENS for p in cached
                ), f"a cached prompt has fewer than {CHECK_PROMPT_TOKENS} tokens"
                sent = check_requests(
                    cached, CHECK_PROMPT_TOKENS, LONG_PROMPT_TOKENS[0]
                )
                singly, (first, second) = sent[:-2], sent[-2:]
                assert (first[2], second[2]) == STAGGER, "the pair's new tokens"
                # the server is up: its startup and its own two short requests are
                # in the log before this mark
                time.sleep(MARK_WAIT)
                at = [[os.path.getsize(f.name) for f in (err, out)]]
                # one request at a time: verify steps of one request. Prompts of
                # natural text, each cut at a fixed length (CHECK_PROMPT_TOKENS):
                # single prefixes, then prefixes joined end to end past the indexer's
                # selection, the last of them the long prompt past the compressors'
                # blocks as well. A mark after each: the log between two marks is
                # one request's
                for _, prompt, new_tokens in singly:
                    r = requests.post(
                        URL + "/generate",
                        json={
                            "input_ids": prompt,
                            "sampling_params": {
                                "temperature": 0.0,
                                "max_new_tokens": new_tokens,
                                "ignore_eos": True,
                            },
                        },
                        timeout=3600,
                    )
                    r.raise_for_status()
                    time.sleep(MARK_WAIT)
                    at.append([os.path.getsize(f.name) for f in (err, out)])
                # then two requests whose arrivals are staggered: the second arrives
                # while the first decodes, the first ends, and the second's next steps
                # are the launches' -- another request slot than the first request's,
                # cache rows and half-filled compress blocks that SGLang's steps of two
                # requests wrote -- checked like every other step
                # (the log's length when the first request ended: the steps after
                # it are the second request's alone)
                marks = {}
                pair = staggered(
                    URL,
                    (first[1], STAGGER[0]),
                    (second[1], STAGGER[1]),
                    alone=STAGGER_ALONE[0],
                    first_ended=lambda: marks.update(
                        {f.name: os.path.getsize(f.name) for f in (err, out)}
                    ),
                )
                time.sleep(5)  # the ranks' last lines
            finally:
                _stop(process)
            err.seek(0)
            out.seek(0)
            log = err.read() + out.read()
            files = [Path(f.name).read_bytes() for f in (err, out)]
            after_first = "".join(
                b[marks.get(f.name, 0) :].decode(errors="replace")
                for b, f in zip(files, (err, out))
            )
        # The log in segments: the bytes of each file between two marks, stderr's then
        # stdout's. The marks: the start of the files, the server up, after each of the
        # requests sent one at a time, the pair's first request ended (not marked: where
        # the pair began), the end of the files
        at = [[0, 0], *at, [marks.get(f.name, n) for f, n in zip((err, out), at[-1])]]
        at.append([len(b) for b in files])
        segments = [
            {"name": "start", "tier": "up to 4,096"},
            *(
                {
                    "name": name,
                    "kind": kind(name),
                    "tier": tier(prompt),
                    "prompt_tokens": len(prompt),
                    "max_new_tokens": new_tokens,
                    "sha256": sha256(prompt),
                }
                for name, prompt, new_tokens in singly
            ),
            {
                "name": "pair, to the first's end",
                "tier": "up to 4,096",
                "sha256": [sha256(first[1]), sha256(second[1])],
            },
            {"name": "pair, the second alone", "tier": "up to 4,096"},
        ]
        for segment, begin, end in zip(segments, at, at[1:]):
            segment["begin"], segment["end"] = begin, end
        # (for the record, and for the node to hold against the reference list)
        print(
            "the check server's requests, by the sha256 of their token ids: "
            f"{[(name, len(ids), new, sha256(ids)) for name, ids, new in sent]}"
        )
        if os.environ.get("DEEPSEEK_V4_PRO_CHECK_LOG"):
            # (the files' bytes as the server wrote them, so that the marks are
            # offsets into the file kept: the text read above counts a "\r\n", or a
            # character of several bytes, as one)
            Path(os.environ["DEEPSEEK_V4_PRO_CHECK_LOG"]).write_bytes(b"".join(files))
            Path(os.environ["DEEPSEEK_V4_PRO_CHECK_LOG"] + ".requests.json").write_text(
                json.dumps(
                    {
                        "err_bytes": len(files[0]),
                        "out_bytes": len(files[1]),
                        "layout": "the log is stderr followed by stdout: a segment is "
                        "log[begin[0]:end[0]] + log[err_bytes + begin[1] : err_bytes + "
                        "end[1]]",
                        "segments": segments,
                    },
                    indent=1,
                )
                + "\n"
            )
        # Everything the log has to show is held before the test fails for any of it:
        # a run of a check server is long, and what fails together is read together
        problems = []

        def hold(ok, said):
            if not ok:
                problems.append(said)

        # the server this test means: every rank on the span launches, every call
        # checked, the decode steps eager
        served = SERVED.findall(log)
        ranks = len(served)
        hold(ranks >= 8, f"{ranks} rank(s) said what they serve (need 8)")
        for line in served:
            hold(
                line[2:4] == (str(LAYERS), str(LAYERS))
                and line[6:] == ("every", "SGLANG_AMD_MONO_CHECK=1"),
                f"a rank does not serve every layer with every call checked: {line}",
            )
        hold(
            f"{RUNS}{list(BATCHES)} x {TOKENS} tokens; every other" in log,
            "no rank said that the launches run at the verify steps of one request",
        )
        # the marks fell between steps: in each stretch of the log that is one request's
        # every layer on every rank wrote the same number of check lines, and at least
        # one. (The pair's two stretches are cut while a request runs: held below, as
        # the steps after the first request ended)
        for segment in segments[1 : 1 + len(singly)]:
            said = _cut_steps(
                parse(
                    "".join(
                        b[i:j].decode(errors="replace")
                        for b, i, j in zip(files, segment["begin"], segment["end"])
                    )
                ),
                range(LAYERS),
                ranks,
            )
            hold(not said, f"the log between the marks of '{segment['name']}': {said}")
        # every layer checked on every rank. Values are held where the reference is
        # defined -- the residual, and x_out of a call every rank's two routers routed
        # alike -- to the spec's bounds; a row routed differently is held by its route
        # (the launch's picks a best six of SGLang's rule on the launch's own rows);
        # the rest is counted against the pooled rates of the check runs so far
        # (deepseek_v4_check_log.py says what the lines must show, and why)
        # (the lines with the segment and the tier of the request that wrote them: the
        # levels are read a tier at a time, and both tiers have to have calls)
        lines = tiered(
            b"".join(files), {"err_bytes": len(files[0]), "segments": segments}
        )
        hold(
            len(lines) == len(parse(log)),
            f"the log's segments hold {len(lines)} check lines and the log "
            f"{len(parse(log))}: a mark cut a line",
        )
        failures, facts = judge(
            lines, bounds, range(LAYERS), ranks, _token_routed_layers(), tiers=TIERS
        )
        # (for the record: the judgement's rates are recomputed from these numbers)
        print(f"the check server's lines against the spec's {bounds}: {facts}")
        problems += failures
        # ... every cross-layer launch was its two launches bit for bit, and no call
        # fell back: no rank said that the launches did not take a call they are
        # built for, that a post launch ran without the next layer's pre, or that a
        # step kept SGLang's metadata build (a rank says each reason at its first)
        problems += log_failures(log, range(LAYERS), ranks, facts.get("steps", 0))
        # the staggered pair was one: its second request's last steps were steps of
        # one request again, after steps of two
        tokens = stagger_facts(pair)
        print(f"the staggered pair, in tokens: {tokens}")
        problems += [
            f"the staggered pair: {said}" for said in shape(pair, *STAGGER_ALONE)
        ]
        # (and neither request was cut short)
        hold(
            tokens["first"] >= STAGGER[0] and tokens["second"] >= STAGGER[1],
            f"a request of the staggered pair was cut short: {tokens}",
        )
        # ... and the launches took the second request's steps of one request: a step
        # they decline together writes no check line, so every layer on every rank
        # has to have written a line for each of those steps after the first request
        # ended
        hold(len(marks) == 2, "the first request's end was not marked in the log")
        problems += checked_alone(
            parse(after_first),
            tokens["second_steps_after_first_ended"],
            range(LAYERS),
            ranks,
        )
        # the draft's kernels run in captured graphs alone: this server captures no
        # decode graph, so none is built -- decided at the build, a line with the
        # reason on every rank -- and every draft step is the draft's own forward
        n = log.count(
            "monokernel deepseek_v4_dspark_draft_hip: the draft's own forward (the "
            "server captures no decode CUDA graph"
        )
        hold(
            n == ranks, f"{n} rank(s) said that no draft kernel is built (need {ranks})"
        )
        # nor does a step of this server take the metadata launch, by design: SGLang
        # hands raw verify metadata on its graph path alone, an eager step's is built
        # before the launch is asked -- said on every rank, once (the draft's steps
        # are not routed here at all)
        n = log.count(
            "DSV4 verify metadata: target verify steps outside a captured graph "
            "are SGLang's build by design (not raw verify metadata"
        )
        hold(
            n == ranks,
            f"{n} line(s) say that an eager verify step's metadata is SGLang's build by "
            f"design (need one a rank: {ranks})",
        )
        for said in (
            "draft kernels at batches",
            "DSV4 verify metadata: draft steps outside",
            "the draft's stages run their launches",
            "the draft's stages stay SGLang's",
            "run the draft's own forward",
        ):
            hold(said not in log, f"the log says '{said}'")
        # and each rank recorded the draft's three stages as SGLang loaded them
        n = len(re.findall(r"stage \d as loaded: \{", log))
        hold(n == 3 * ranks, f"{n} draft stages recorded as loaded (need {3 * ranks})")
        self.assertEqual(problems, [], "\n".join(problems))


@unittest.skipIf(
    _gfx950_gpus() < 8 or "DEEPSEEK_V4_PRO_SERVER_URL" in os.environ,
    "needs 8 gfx950 GPUs and launches its own server",
)
class TestMonokernelFault(CustomTestCase):
    expect_server_exit = True

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        # once 5000 launches of a family that sums the ranks have run (the start-up's
        # checks and captures are a few hundred), rank 1 stalls at that launch's first
        # wait; at half the watchdog every rank stops
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            process = _launch(
                ["--watchdog-timeout", "20"],
                {
                    "SGLANG_AMD_MONO_FAULT_INJECT": "1:1:5000",
                    # the stop faults every rank's GPU on purpose: no core dump of
                    # one (the rank's VRAM), which can hold the server up past the
                    # wait for its stop below
                    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                },
                (out, err),
            )
            try:
                try:
                    r = requests.post(
                        URL + "/generate",
                        json={
                            "text": "Write a long essay about lighthouses.",
                            "sampling_params": {
                                "max_new_tokens": 2048,
                                "temperature": 0,
                                "ignore_eos": True,
                            },
                        },
                        timeout=600,
                    )
                    ok = r.status_code == 200 and r.json().get("text")
                except requests.RequestException:
                    ok = False
                self.assertFalse(ok, "a failed step's tokens reached the client")
                deadline = time.time() + 300
                while process.poll() is None and time.time() < deadline:
                    time.sleep(2)
                self.assertIsNotNone(process.poll(), "the server kept running")
                err.seek(0)
                out.seek(0)
                log = err.read() + out.read()
                # the fault was armed in the served kernels, on every rank
                self.assertIn("hooks set: SGLANG_AMD_MONO_FAULT_INJECT=1:1:5000", log)
                # a failed wait stops its launch with a null-page store: faults at
                # 0x0 / (nil) only
                faults = re.findall(
                    r"(?:faulting addr: |on address )(0x[0-9a-fA-F]+|\(nil\))", log
                )
                if faults:
                    self.assertEqual(set(faults) - {"0x0", "(nil)"}, set(), faults)
                else:
                    # ROCm may print no faulting address at all
                    self.assertIn(
                        "an illegal memory access was encountered", log, log[-2000:]
                    )
            finally:
                _stop(process)


if __name__ == "__main__":
    unittest.main()
