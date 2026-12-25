# DeepSeek-V4-Pro monokernels on gfx950

`sgl_amd_mono/deepseek_v4/` serves DeepSeek-V4-Pro on MI355X (gfx950) at TP 8 through SGLang's monokernel interface
(RFC sgl-project/sglang#43949). The model's spec (`spec.py`) builds one of two forwards for the steps SGLang routes to
it, by the server:

| server | routed steps | forward |
| --- | --- | --- |
| plain decode (no speculative decoding) | 1, 2, 4, 7 or 8 rows | one launch a decoder layer (`gfx950/kernels/`, `gfx950/runner.py`) |
| DSpark at 8 tokens a request | 8 rows: one request's verify | the one-launch layer |
| DSpark at 7 tokens a request (a block of 6), [the server the span launches stand in for](#which-server-runs-the-span-launches) | 7 rows: one request's verify | SGLang's forward with each decoder layer in two span launches (`layer_launch.py`: [Span launches](#span-launches-of-a-dspark-verify-step)) |
| DSpark at 7 tokens a request, any other server | 7 rows: one request's verify | the one-launch layer |

Every other step of the target model runs SGLang's own code: prefill, and a verify step of two or more requests.
Beside the span launches the DSpark draft model's steps of one request run the draft's kernels, in captured
graphs alone ([The DSpark draft](#the-dspark-draft)); on every other server, and at an eager step, the draft runs
its own forward.

## Span launches of a DSpark verify step

A routed verify step runs `DeepseekV4ForCausalLM.forward` itself. For the length of that call each served decoder
layer's `forward` is switched to this package's (`layer_launch.LayerForward`: an attribute set on the module and put
back on exit, an exception included), which runs the layer as two launches around SGLang's indexer and sparse
attention. A span is a closed interval of the layer's segments (`gfx950/t1/span_plan.py`) and one launch:

| span | what it runs |
| --- | --- |
| `pre` | boundary A (the previous layer's deferred mHC post, this layer's mHC pre and input norm), the front (the row quant, wqkv_a, q_norm, wq_b, the per-head norm, RoPE and pack, the step's SWA ring rows; on a CSA layer the indexer's wq_b) and the compressor with its block tails (the projections of the compressor and of the indexer, the step's compress-state rows, the compress of the blocks the step completes and its store into the layer's KV pool): the layer up to SGLang's indexer and sparse attention |
| `post` | wo_a, wo_b with the sum over the ranks and boundary B, the router, the experts, down with the sum over the ranks: the layer from the sparse attention's output on |
| `post` with the next layer's `pre` | the cross-layer launch: a layer's `post` and the next layer's whole `pre` in one launch (that layer's boundary A in the down tasks, on the sum they have just made); the next layer then makes no pre launch of its own |

On the model's 61 layers a step makes layer 0's `pre`; then in every layer SGLang's indexer (a CSA layer) and sparse
attention, and the layer's `post`, which in layers 0-59 runs the next layer's `pre`. With SGLang's own (the sparse
attention one launch, a CSA layer's indexer four) that is two launches at an HCA layer and six at a CSA layer, and
three and seven where a layer makes its own pre launch.

The embedding, the indexer's scoring and top-k, the sparse attention, the head, the logits processor and DSpark's
captures stay SGLang's code on SGLang's state. A CUDA graph records the launches the switched layers make, so a
replay runs no Python. A step SGLang does not route here never enters this forward.

On a server on the span launches, a step that is no replay -- every step of a server without decode graphs, a
graph's warm-up and capture, a first-step check -- calls each of these launches through one compiled dispatch.
FlyDSL traces a plain `@flyc.jit` call again on every call: a span's launcher is compiled at its first launch and
its `CompiledFunction` called from then on (`gfx950/t1/assembler.py`), and the launches a host calls by themselves
-- the draft's boundary, tail and FFN launches, the Markov block, the step's metadata -- go through AITER's
`_run_compiled` the same way (`compiled.py`). What a trace costs has been measured on a build host's CPU alone, in
FlyDSL's compile-only mode: 0.06 to 0.55 s for each of those six; on the device, `check_draft_ffn.py` prints the
host's time in a stage's two launches at the first step and after it. The one-launch layer that every other server
builds (`gfx950/runner.py`, unchanged here) still calls its launcher plainly.

The launches read SGLang's weights in place (`layer_state.py` hands a launch's `prepare` the layer's parameters and
buffers by their names in SGLang's module). A weight a launch reads in another layout is copied once at `prepare`
-- the compressors' weights, in the order the `pre` launch reads them -- and each copy is registered with the build
as the one-launch layer's are, so SGLang's build line counts them (`weight copies: span launch weight copy (<n>
tensors, <size> MiB)`; the draft's build line: `draft stage weight copy`). Each rank also logs their total (`the span
launches keep ... MiB of weight copies in <n> tensors`).

A launch that sums the ranks waits on the other ranks, with the deadline SGLang hands the build: a rank that waits
past it stops every rank with a GPU fault that names the kernel (`dsv4_t1_post_...`: a `post`;
`dsv4_t1_post_pre_...`: a cross-layer launch), and no rank goes on with a sum that lacks a term. The ranks must
make the same launches in the same order, which a TP group's steps do. The cross-layer launch also carries its own
check that every rank launched the same kernel of its family: a rank that launched another one, a replayed graph
included, stops every rank the same way. The template builds that check into every such launch: no key and no
environment variable builds one without it.

The cross-layer launch gives what the two launches it stands in for give, the plain `post` and then the next
layer's `pre`, bit for bit: the layer's 4-tuple, the pre's outputs and the cache rows the pre writes.

### Which server runs the span launches

`layer_launch.serves` decides it at the build, alike on every rank: from the server's configuration, which every
rank reads the same, and from what each rank finds of its model, agreed over the TP group. A plain decode server
is not such a server, and no rank of one makes a collective for the decision. On a DSpark server every rank makes
the decision's one CPU vote whatever it found -- a reason of the server, a reason of its model, or a condition that
raised while it was read, which does not pass -- so the ranks make the same collectives. A condition that cannot be
read is a reason, never a failed start: the server builds the one-launch layer. Two reads are not conditions and are
made unguarded: the server's step, which says whether there is a vote at all (as `spec.py` reads it), and the TP
group the vote is made over.

| what | the span launches are built for |
| --- | --- |
| speculative decoding | DSpark at 7 tokens a request: a draft block of 6 and the anchor |
| serving mode | no PD disaggregation: the span launches have not run on a server whose KV and compressor state the mori transfer handed over (not validated; no need of the kernels). Such a server keeps the one-launch layer |
| the MoE's rows | not moved between the ranks: no attention DP, no MoE all-to-all backend |
| the experts' placement | the checkpoint's, as the server publishes it: no expert dispatch algorithm (`--ep-dispatch-algorithm`, which SGLang sets itself for an initial placement), no initial placement but the trivial one (`--init-expert-location`), no redundant experts (`--ep-num-redundant-experts`). The `post` launch's router picks among the checkpoint's experts and the launches read no expert location; no server with placed experts was validated. Such a server keeps the one-launch layer |
| the MoE | aiter's (`SGLANG_USE_AITER=1`), a routed MoE with the shared expert fused into the experts (`--enforce-shared-experts-fusion`), on its shuffled MXFP4 weights |
| SGLang's compress | not the online c128 compress (`SGLANG_OPT_USE_ONLINE_COMPRESS` with `SGLANG_EXPERIMENTAL_ONLINE_C128_MTP`), which keeps the c128 layers' state where a `pre` does not write it |
| every decoder layer's code path | SGLang's plain TP layer as `test/e2e/deepseek_v4_server.py` runs it: the unified FP8 KV cache with the fused store, the FP4 indexer on a CSA layer, wq_a and wkv fused, the query's heads normed, the q LoRA quant with float32 scales, the mHC post and pre fused, wo_b summed over the attention's TP group, a decode that hands wo_a its MXFP8 output (`layer_state.blockers`, `layer_state.moe_blockers`) |
| every tensor a launch reads in place | the layout that server loads it in: shape, dtype and the loader's marks -- aiter's preshuffled FP8 weights, the format of a scale (`layer_state.TENSORS`, `layer_state.layout_blockers`) |
| SGLang's cache pools | each one contiguous buffer a layer, read and written in place at base + row x row width: the unified KV pool and its rope pool, the compressors' state rings, a CSA layer's index-K buffers. Which rows is the step's metadata's to say (the request's slot, the tokens' slots); the launches keep no state of a request. They do not ask whether `--enable-unified-memory` is set, which would replace these pools with one buffer split dynamically: SGLang refuses that flag for DeepSeek-V4 at startup |

A DSpark server that is not this one builds the one-launch layer and says why at INFO (`the verify steps run the
one-launch layer (...)`: the condition, and for a model's the layers it holds for). What the launcher and the load
refuse is the spec's, the same for both forwards. Four conditions are read through an accessor of SGLang's, and
where the accessor does not answer the condition does not pass: the attention DP size, the MoE all-to-all backend,
the experts' placement, a layer's compress state ring's write pad. Such a server keeps the one-launch layer. The
other conditions read attributes of SGLang's modules; an attribute a module does not have is read as that option
being absent, and `test/unit/test_contract.py` holds SGLang's source to each name.

Every variable the serving recipe sets and every one the spec's `Requirements.env` names is accounted for
(`test/unit/test_deepseek_v4_routing.py`: `ENVIRONMENT`): the launcher refuses a server on which a required one
differs, `serves` answers no for `SGLANG_USE_AITER`, and the rest are on that file's exclusion list with the reason
none of them can change a branch of a function the launches stand in for -- SGLang does not read
`SGLANG_OPT_USE_AITER_BATCHED_GEMM`, `SGLANG_HIP_DSV4_C4_INDEXER_ROWGROUP` or `SGLANG_ENABLE_UNIFIED_RADIX_TREE`;
`SGLANG_OPT_FP8_WO_A_FUSED_INVROPE` is read where the attention decides a path that is off on HIP;
`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` by the radix cache's slot freeing; `SGLANG_USE_ROCM700A` by the DP
attention's gather. The test holds SGLang to where the list says it reads each.

### What a server logs, and when a launch is not served

At the build every rank logs what it serves: `verify steps of 1 x 7 rows: pre and post launches in layers 0-60 (61
of 61), the post launch with the next layer's pre in layers 0-59 (60); check: first; hooks set: none; rank <r>`, then
`cross-layer kernels at 1 x 7 rows: <the four kernels by name> (4); family ((60, 135), 1, False)`. After the first
eager step and the first captured step: `the first captured in a graph step of 1 x 7 rows made span launches nextPre
60 of 60, post 61 of 61, pre 1 of 1` (a captured step makes exactly its launches; the first eager step is the
first-step check and makes more). A layer or a call the launches do not serve runs SGLang's own layer forward, and the
log says so:

| when | what | what the log says, and what runs |
| --- | --- | --- |
| the build | a layer's `pre` or `post` is not built, attached, compiled or prepared on every rank | WARNING `layers on SGLang's own forward: layer <N> at 1 x 7 rows (...)`; that layer runs SGLang's own forward |
| the build | the cross-layer launch of a pair of layers is not built, attached, compiled or prepared on every rank | WARNING `post launches without the next layer's pre: layers <...> at 1 x 7 rows (...)`; those layers make their own `pre` and `post` launches |
| the first eager step | the first-step check: a layer's launches, then the layer's own forward on the same inputs; the two 4-tuples within `layer_launch.CHECK_BOUNDS`, the verdict agreed across the ranks | INFO `first-step check agrees on every rank (...)`: each tensor's cosine and relative error, or, of a tensor that is all zero on both sides, `all zero on both sides: not compared` (a step whose MoE output and residual stream are both so: `an all-zero step (a graph capture's warm-up): the values were not compared ...`). A layer that disagrees: WARNING `first-step check DISAGREES ...; the layer keeps SGLang's own forward`, for the life of the process |
| the first eager step | the ranks do not agree on whether the step has a plan for a layer's launches (asked before any launch) | WARNING `the ranks differ on whether the step has a plan for the launches ...: no rank launches; the layer's own forward, and no verdict from this step` |
| the first eager step | the pair's check: the cross-layer launch against the plain `post` and the next layer's `pre` on the same inputs, bit for bit, outputs and cache rows | a pair that differs: WARNING `next-pre check DIFFERS ...; the layer makes the plain post launch`. A pair whose launch no rank made at that step (the next layer does not take the step, the launch's family is off): WARNING `next-pre check: the post launch did not run layer <N+1>'s pre (...); the layer makes the plain post launch` |
| the first eager step of a server without CUDA graphs | the cross-layer launch changed a cache row of the next layer that none of the step's rows writes | ERROR `the post launch with layer <N+1>'s pre changed <n> cache rows of that layer that the step's rows point at and none of them writes ...`, and the pair differs: the layer makes the plain post launch |
| a graph capture, the first-step check | the ranks do not agree on whether a post launch runs the next layer's pre | ERROR `the ranks differ on whether the post launch runs layer <N+1>'s pre ...: no rank runs it at this launch` |
| the end of a captured or eager step with pairs | the ranks did not make the same launches (layer, kernel) in the step: a launch that failed on one rank alone, in the first-step check too | ERROR `the ranks did not make the same span launches ...`; the step fails on every rank (a capture: the server does not come up) |
| a step | a call the launches are not built for: not a verify step, padded rows, a context-parallel step, a step that skips or scatters the all-reduce | INFO `a call the launches are not built for runs the layer's own forward (<the reason>); said at this rank's first such call`, once a rank a reason, of whichever layer; the layer's own forward for that call. Counted; the first eager step and the first captured step also log their counts in that step's line (a WARNING then) |
| a step | a call the launches are built for and do not take: no plan of the step's rows, a hash-routed layer without token ids, a layer whose check disagreed or that has no verdict at a capture, a span family that is off, an attention that did not hand `wo_a` the decode's output | WARNING `the launches did not take a call, and the layer's own forward ran for it (<the reason>); said at this rank's first such call, each one is counted`, once a rank a reason, of whichever layer; the layer's own forward for that call (a pair: the plain `post`, and the next layer's own `pre`). Under the check hook the ranks decline such a step together, and it writes no check line |
| a step | a `post` launch of a pair runs without the next layer's `pre`: that layer does not take the step or the handed `pre`, the ranks differ on it | WARNING `a post launch ran without the next layer's pre (<the reason>); said at this rank's first such launch, each one is counted`, once a rank a reason; the plain `post`, and the next layer's own `pre` |
| a step of a layer with its verdict | this rank could not read the call: one of its conditions or the step's inputs raised (an accessor of SGLang's) | WARNING `this rank could not read a call (<the reason>) and runs the layer's own forward for it, without a vote ...`, once a layer; the layer's own forward for that call on that rank, counted as the row above |
| a served eager step of a layer with its verdict | this rank could not read whether its `post` launch runs the next layer's `pre`: that layer's conditions, the KV pool or that layer's step inputs raised | WARNING `this rank could not read whether its post launch runs layer <N+1>'s pre (<the reason>) and makes the plain post launch, without a vote ...`, once a layer; the plain `post`, and the next layer's own `pre` |

The check's CPU collectives come in one order on every rank whatever a rank read and whatever a rank's launch does:
the ranks agree on the step's plan before any launch, and a rank that left before its post launch still makes the
collective the others make there. The plan is what a rank reads of the call: its conditions (the table's last row) and
the step's inputs. A reason there, and what cannot be read (an accessor of SGLang's that raises), is no plan for the
step, on one rank or on every rank: no rank launches that layer, it runs its own forward, and the step gives no
verdict. The question whether a `post` launch runs the next layer's `pre` is read the same way, and what cannot be
read for it costs that pair at that launch, not the layer's own launches. A launch that fails on every rank is a
disagreement, and the layer keeps SGLang's own forward. Until a layer has its verdict, each eager call of it makes
that first collective (one CPU all-reduce), a call that then runs the layer's own forward included; a server with CUDA
graphs makes it at the capture's warm-up alone.

Once a layer has its verdict, a served step makes no collective for it: a replay runs no Python, and an eager step
does not wait on the ranks. Each rank then reads the call by itself, and a reason or a read that raises runs the
layer's own forward for that call on that rank. The ranks read what they share -- the batch, the step's metadata, the
pools -- so that is every rank; a rank alone in it makes other launches than the rest, which is not survived (below).
A graph capture is the one step of such a layer that makes a collective: before each paired layer's `post` launch the
ranks agree whether it runs the next layer's `pre`. A rank that leaves a paired layer before that launch -- a reason,
a read that raised, an attention that keeps its own wo_a, a launch that failed -- makes that collective all the same,
so the capture's collectives stay in one order on every rank. No vote tells the other ranks, so a rank whose read
raised says it, once a layer: WARNING `this rank could not read a call (<the reason>) and runs the layer's own forward
for it, without a vote ...`. A reason the ranks share is counted, and said at each rank's first such call (the table's
rows of a step). The question whether a `post` launch runs the next layer's `pre` is a rank's own answer too on a
served eager step (a capture and the first-step check agree on it before the launch): a rank that could not read it
makes the plain `post` launch and says so the same way, WARNING `this rank could not read whether its post launch runs
layer <N+1>'s pre (<the reason>) and makes the plain post launch, without a vote ...`.

At the build, a launch that a rank does not build, attach, compile or prepare is agreed away on every rank before any
layer is served (the table's first two rows): what a rank finds on its own -- a build that raises, a family state that
does not fit the variant (`span_host.AttachRefused`), a compile or a binder that fails -- never leaves another rank
waiting.

What is fail-stop, and not survived:

- at start-up, a rank that fails inside a collective that makes the launches' shared state, which every rank makes in
  one order: a span family's at its first launch's `attach` (the epoch's seed, the exchange of the ranks' peer
  buffers), the three of the draft's stages (the embedding's, the tail's and the FFN's peer buffers) and the Markov
  runner's. It ends the server's start: inside such a set-up the other ranks are in its next collective, so the rank
  takes no vote there -- it would be another collective than theirs -- and its failure is raised as it is
  (`peer_setup.py`, `ExchangeFailed`). What a rank does by itself for those launches comes before the set-ups and is
  voted there: the embedding's, the tail's and the FFN's launches built and compiled (the FFN's down launch on the
  geometry its peer buffer will have, which the row class and the TP size give; its set-up holds the buffer to it), the
  other launches' compile, the buffers and weight copies, the Markov weights' layout. A handshake the peer buffer
  itself refuses is every rank's refusal;
- at start-up, an exception inside the sampler's check of its launch against SGLang's block: the check's launches
  exchange between the ranks, so a rank cannot leave it for the others to agree on;
- at start-up, the two reads the decision makes unguarded: the server's step (`verify_tokens`, read as `spec.py`
  reads it) and the TP group. A rank that answered without the vote would leave the others waiting in it. The
  metadata launch's agreement reads the TP group the same way at a graph capture's warm-up (a process without a
  distributed runtime, a one-GPU check, answers by itself);
- at a step, a launch that fails on one rank alone, and a rank that alone runs the layer's own forward at a step of a
  layer with its verdict, or alone makes the plain `post` launch where the others run the next layer's `pre` with it.
  The ranks' launches pair by their count. In a graph capture nothing runs: at a width with pairs the step's end
  finds other launches on that rank and fails the capture on every rank (the table's row above; the server does not
  come up), and at a width without them the graph is captured and its first replay is the eager case. On an eager
  step, and at a replay, the launches that wait on that rank stop their own ranks at the sums' deadline, or (an
  eager step of a width with pairs) the step's end finds other launches on that rank and fails the step on every
  rank. The rank that is alone has no launch of its own to stop it: it waits in SGLang's own all-reduce, which its
  peers never join and which has no deadline. That wait ends when the other ranks' launches reach theirs -- `min(60
  s, half of --watchdog-timeout)`, which SGLang hands the build (`srt/kernel_plugins/amd/binding.py`) -- and their
  fault takes the process tree down (`srt/utils/watchdog.py`'s `SubprocessWatchdog`; at start-up
  `srt/entrypoints/engine.py`'s wait for the schedulers). Failing that, the rank's own scheduler watchdog ends it
  after `--watchdog-timeout` (`srt/utils/watchdog.py`), as it ends a rank of `main` whose peers are gone.

### What each first-step check compares

Four checks at a first eager call decide, for the life of the process, whether a launch stands in for SGLang's code.
What each holds depends on the step it runs on. On a server without CUDA graphs that is the first served step, and
two of them compare values on the request's own rows: the layer's and the cross-layer launch's. The other two are
not made there. The draft's kernels are built on a server with decode graphs alone. And no step of such a server
takes the metadata launch: SGLang hands the raw verify metadata that launch builds from on its graph path alone,
a step it runs eagerly comes with its metadata built, and each rank says so at its first verify step (`DSV4 verify
metadata: target verify steps outside a captured graph are SGLang's build by design ...`); every step's metadata is then
SGLang's own. On a server with CUDA graphs -- the recipe's -- it is the graph capture's warm-up, where SGLang's
sums over the ranks return zeros, the step's lengths and slots are made up and the batch says that no row is a real
token; a replayed graph then runs no check. There:

| check | what it holds at a graph capture's warm-up | what it does not hold there |
| --- | --- | --- |
| a layer's launches against the layer's own forward | the launches run on the step's plans and the layer's tensors, their outputs have the forward's shapes and no NaN or infinity, no launch set a guard word, the ranks made the same launches; `post` and `comb` within the bounds (on a zero stream they are what the layer's mHC base parameters alone give) | the MoE's output and the residual stream: all zero on both sides, and the line says `the values were not compared` |
| a cross-layer launch against the two launches it stands in for | both halves' outputs bit for bit on that step, and the cache rows the launches wrote; the line counts the rows the launch changed | the rows of a served step: where the launch changed none the line says `the rows' comparison holds nothing on this step` |
| the draft's kernels against the draft's own forward | every value the kernels wrote is finite and no launch set a guard word | any value: SGLang's forward skips the rows the batch calls padding, and the line says `values not compared` |
| the metadata launch against SGLang's build | every tensor bit for bit | a served step's lengths and slots: the warm-up's are made up |

So on the recipe's server no start-up check compares a launch's values with SGLang's on served rows. Two things do.
The kernel tests hold every launch to a reference on made-up, non-zero steps; which reference is in the table below.
And a server with `SGLANG_AMD_MONO_CHECK=1` and `--disable-decode-cuda-graph` checks every eager call on the
requests' own rows -- a layer against its own forward, a cross-layer launch byte for byte against the two launches
it stands in for; the serving test's `TestMonokernelCheck` runs that server and holds `x_out` to the spec's bounds
on every call whose rows every rank's two routers routed alike (see [Numerics](#numerics)). The draft's kernels
are not built on that server, and no step of any server compares their values with the draft's own forward
([The DSpark draft](#the-dspark-draft)). Nor does any server compare the metadata launch with SGLang's build on a
served step's lengths and slots: its check holds a warm-up's made-up ones and the kernel test random ones, against
a plain-torch build. On served requests it is held by what the recipe's server returns, where it runs in every
verify and draft graph of one request (`TestMonokernelVerify`: decode against prefill, the long prompts, the
passkey, GSM8K).
With decode graphs on, the hook compares nothing and the build says so (WARNING `SGLANG_AMD_MONO_CHECK=1 on a server
with decode CUDA graphs compares nothing ...`).

| launch | SGLang's own code it is held to | other references |
| --- | --- | --- |
| `pre` | boundary A: SGLang's fused mHC boundary | the front, the compressor and its block tails: the attention stages' launches of the same segments, byte for byte, outputs and pools |
| `post` | boundary B: SGLang's fused mHC boundary with the FFN sublayer's parameters; the MoE: `aiter.fused_moe` on that boundary's rows and the launch's route | wo_a and wo_b: a float64 torch reference (`attn_ref.py`); the route: SGLang's rule written out in the check (`check_draft_ffn.check_route`, `check_span_post.table_route`) |
| a `post` with the next layer's `pre` | -- | the plain `post` and then the next layer's `pre`, byte for byte |
| the attention stages' launches | the block tails: SGLang's compress, byte for byte | a plain-torch reference (`attn_ref.py`) |
| the experts' launch, the draft's FFN launches | `aiter.fused_moe` on the same rows and picks | the draft's route: SGLang's rule written out in the check |
| the draft's embedding, boundaries, attention core and tail; its sampled Markov block | the boundaries: SGLang's fused mHC boundary, and the unfused `hc_post`, `hc_pre` and norm of its draft stage; the Markov block: SGLang's `MarkovSampleStep` steps, bit for bit | the embedding: the lookup, bit for bit; the attention core and wo_b: a float64 transcription of `DSparkAttention.forward` (`check_draft_chain.py`) |
| the metadata launch | at a graph capture's warm-up: SGLang's own build, bit for bit | in the kernel test: a plain-torch build of the same layout (`verify_meta_ref.py`) |

## The DSpark draft

`draft.py` is the spec of the draft model (`DeepseekV4ForCausalLMDSpark`). Where its decision holds (below) it
builds the draft's kernels for a step of one request, a block of 6 rows (`gfx950/t1/draft_host.py`): the embedding in
one launch, each of the draft's three stages in five launches (`draft_stage.py`), and the sampled Markov block in one
launch (`draft_sampler.py`, which SGLang's draft strategy asks the built draft for). Each rank logs `draft kernels
at batches [1]`.

The draft's kernels run in captured graphs alone; an eager draft step is the draft's own forward:

- **The recipe's server (decode CUDA graphs).** The draft's kernels run in the captured graphs; each rank logs, at a
  step's first capture, `draft steps of batch size 1 x 6 tokens in a captured graph run the draft kernels`. The first
  routed step is the graph capture's warm-up. The ranks first agree on the embedding, which SGLang attaches to the
  draft after the build: each rank reads the layout of its own shard, and a vocabulary that one rank's shard holds
  padded (129,279 tokens at TP 8: the last rank's alone) is SGLang's embedding on every rank, said once a rank (`draft
  embedding: SGLang's runs on every rank ...`); the answer is kept for the capture. Then the step runs the draft's own
  forward and the kernels on the same rows;
  the ranks agree, or the draft runs its own forward for the life of the process. The warm-up's batch says that no row
  is a real token and SGLang's sums over the ranks return zeros on it, so no value is compared there -- the check
  holds that every value the kernels wrote is finite and that no launch set a guard word, and its line says `values
  not compared`. The sampler checks itself against SGLang's block bit for bit on every rank before the graphs are
  captured, and keeps SGLang's where it differs. A draft step that is neither a capture nor a capture's warm-up -- an
  eager step of real tokens; none is expected at one request a step -- runs the draft's own forward, and each rank
  says so, each reason at its first step: WARNING `draft steps of batch size 1 x 6 tokens run the draft's own forward
  (<the reason>); said at this rank's first such step`. The reason is the call's arguments (SGLang's eager path passes
  `pp_proxy_tensors`, and the kernels' entry takes a graph capture's call alone) or the step (`an eager step of real
  tokens: the draft's kernels run in captured graphs alone`).
- **A server without decode CUDA graphs.** No draft kernel is built. The draft's build decides it from the server's
  configuration, alike on every rank, and each rank logs `the draft's own forward (the server captures no decode
  CUDA graph: the draft's kernels run in captured graphs alone, and an eager draft step is the draft's own
  forward)`. Every draft step is the draft's own forward with SGLang's sampler. The server is not refused: the
  target's span launches run on it, and `TestMonokernelCheck` holds them there.

Why not eagerly: nothing in this tree holds the values of the draft's chain of launches at an eager served step. A
first-step comparison with the draft's own forward would need bounds for a chain that differs from that forward by
per cents on real steps (below); they are not calibrated, and such a comparison is not in this change.

What holds the values of the draft's kernels:

- kernel tests, each launch against the SGLang operator it stands in for, on the launch's own inputs.
  `test/kernels/test_deepseek_v4_draft_kernels.py` with `deepseek_v4/check_draft_chain.py` builds and calls the chain
  of a draft step as `DraftStages` does, on a made-up draft at the declared width (a block of 6 rows, TP8), and holds
  what leaves each launch: the embedding bit for bit; a stage's boundaries against SGLang's fused mHC boundary and
  against the unfused steps SGLang's draft stage runs there; the attention core step by step against a float64
  transcription of `DSparkAttention.forward`; the tail's sum over the ranks; the FFN's route against SGLang's rule and
  its output against `aiter.fused_moe`; then the step in a graph replay, bit for bit. With
  `deepseek_v4/check_draft_markov.py`: the sampled Markov block against SGLang's sampling steps, tokens and step
  logits bit for bit, blocks with ties and with NaN logits among them. The FFN launches also in
  `test/kernels/test_deepseek_v4_kernels.py` with `deepseek_v4/check_draft_ffn.py` (eager and in a graph replay) and
  `deepseek_v4/check_ffn.py` (the experts' bodies). Each bound is derived from where the two sides round and is
  printed beside its reading; the bounds of the launches' outputs are the draft spec's `Numerics`, which the tests read;
- at every start of a server, bit for bit: the sampled Markov block against SGLang's block at bind (tokens, step
  logits, the noise counter; temperatures 0 and 1.0), and the draft step's metadata launch against SGLang's build
  at the draft graph's warm-up; a rank that differs keeps SGLang's;
- the acceptance length of real requests with the kernels on against off (MI355X, 42c194c, one build with the flag
  off and on; a probe outside the tree: 32 prompts of 384 tokens, 8 passes on one server start an arm, 256 requests
  an arm): sent one at a time, where every step is one the draft's kernels serve, on / off = 1.007 (per prompt
  +0.8 %, 95 % interval -1.1 to +2.7 %); sent two at a time 1.004 (+0.4 %, -0.9 to +1.8 %). One pass of the probe
  moves by 1.0 to 2.2 % from pass to pass on the same server (the standard deviation of an arm's passes over their
  mean, four arms; 1.4 and 2.2 % with the kernels off).

No step compares the kernels' values with the draft's own forward: a graph capture's warm-up holds no value, and
`TestMonokernelVerify` asks for the draft's routing lines, not its values. How far the chain of launches is from the
draft's own forward on real steps is a measured distribution, not a gate. On 200 draft steps of real requests (MI355X,
TP8; a tree made for the measurement, which ran the kernels eagerly beside the draft's own forward; the same bytes on
every rank): the chain's final hidden states are at cosine 0.9982 of the forward's in the median (0.9897 at the
lowest) and 6.0 % off in the median (9.9 % at the 90th percentile, 14.4 % at the most); the three stages' ring rows at
cosine 1.0000, 0.9997 and 0.9990 in the median (0.99999, 0.9930 and 0.9863 at the lowest). The launches' routers pick
other experts than SGLang's on 1.7 %, 9.3 % and 17.3 % of the three stages' rows, and a step with such a row upstream
is the further off (the third stage's ring rows: cosine 0.9969 in the median with one, 0.9992 without). Bounds on a
step's values -- hidden states at cosine 0.99 and relative error 0.15, ring rows at cosine 0.999 -- would refuse 104
of the 200 steps. It is not small, and that is the arithmetic, not a defect of a launch: each launch is within a
fraction of a per cent of its operator on the same input, and the chain passes those differences through three MoEs
whose experts read MXFP8-quantized rows -- a small difference of a row moves a share of its elements to the next code
-- and through three routers, where a near tie picks another expert.

What an error of the draft would do. An error in the draft's stages can only lower the acceptance length: the
target model verifies every token of a draft block, and nothing of the target reads a draft step's state. That is
why the gate of the draft's chain is the acceptance length, not a bound on its hidden states. The sampler's launch
rests on two more premises -- the ranks' draft tokens are the same and within the vocabulary, and at a temperature
above zero a token is the one drawn from the step logits and the noise stream that are kept -- which its
bit-for-bit self-check against SGLang's block at bind holds on every rank.

`draft.serves` decides it at the draft's build, alike on every rank (one CPU vote a rank beside the span launches,
whatever the rank found of its draft; a condition that cannot be read does not pass and is no failed start). The
draft's kernels are built beside the
target's span launches alone: SGLang builds a target before its draft, and the draft's build asks what the target of
its process was decided for (`layer_launch.serving`), not the target model itself.

| what | the draft's kernels are built for |
| --- | --- |
| the server's decode graphs | captured: the kernels run in captured graphs alone. A server that captures no decode CUDA graph (`--disable-decode-cuda-graph`) keeps the draft on its own forward, read as SGLang's binding reads it (`draft.no_decode_graph`) |
| the target | it was decided for the span launches on this server ([the table above](#which-server-runs-the-span-launches)): DSpark at 7 tokens a request, so a draft block of 6 rows. A target decided for the one-launch layer, or none decided yet, keeps the draft on its own forward. The decision is the build's: a target whose layers then all keep SGLang's own forward (launches that are not built, first steps that disagree) still has the draft's kernels beside it |
| the draft | V4's scheme (not V4.1's `hc_pre_from_prev_sublayer`), the anchor sampled, three stages |
| every stage's code path | SGLang's plain stage (`NonCudaDSparkMixin.forward`) on a `DSparkAttention` -- the rows' sliding window alone, the query's heads normed, the q LoRA quant with float32 scales, wo_b summed over the attention's TP group -- and the MoE of a layer routed by its gate, the shared expert fused in, its sum over the ranks the MoE's own, on the target's router configuration (`layer_state.draft_blockers`) |
| every tensor a launch reads | its layout: shape, dtype and the loader's marks (`layer_state.DRAFT_TENSORS`); the gate's bias in bf16 or in float32 |
| the draft's attention backend | `dsv4`, whose unified KV the launches read: the server's, unless `--speculative-draft-attention-backend` names another, which keeps the draft on its own forward. The draft runner's backend is read again at the first routed step; another one there keeps the draft's own forward for the life of the process (WARNING `the draft's stages stay SGLang's at batch 1 (...)`). The draft's spec asks no backend of the launcher or of SGLang's binding, so no server is refused for it |

On any other server, and for any other draft, the spec builds no kernel and every draft step is the draft's own
forward; each rank logs `the draft's own forward (<the reasons, a stage's with its stages>)`.

The table of a stage's layouts states what the draft's launches read; unlike the target's, it has not been held
against a served draft's recorded state yet. Under `SGLANG_AMD_MONO_CHECK=1` the build logs each stage as SGLang
loaded it (`stage <i> as loaded: {...}`: every tensor's shape and dtype, the loader's marks on it, the modules' plain
facts), which is the record the table is held against; the record decides nothing. A table stricter than a served
draft keeps the draft on its own forward, and the line above names the tensor.

So the span launches can stand beside a draft on its own forward: on a server without decode graphs (by design; the
check hook's server is one), and where the draft alone is not what its kernels were built on (not measured). The
reverse cannot: a target on the one-launch layer never stands beside the draft's kernels. A draft step of two or
more requests runs the draft's own forward and SGLang's sampler.

`verify_meta/` writes the in-graph attention metadata of a verify step and of a draft step of one request in one
launch each, in place of SGLang's about 60 small launches. The build of the span launches routes the verify steps to
it, the build of the draft's kernels the draft steps. It must give SGLang's metadata bit for bit: the first eager
call of each kind that hands raw metadata -- a graph capture's warm-up -- runs both builds and compares every
tensor, and the ranks agree there, in one CPU collective that every rank makes whatever it found by itself (a
backend or a step the launch does not cover, a read that raises, a step its forward does not serve, a build that
differs): where one rank does not take the launch, every rank keeps SGLang's build for the life of the process. A
verify step SGLang runs
eagerly comes with its metadata built and does not take the launch; a routed model's first such step says so on
each rank, once a reason. Its lines tell a step the launch is not made for -- an eager step, a graph of another
batch size, a model that is not routed (`... is SGLang's build by design (<the reason>)`) -- from one it is made
for and did not take (`... keeps SGLang's build (<the reason>)`), which the serving tests take for a fallback.

## Test hooks

The repository's three hooks. The build's line of what a rank serves lists which of the three are set (`hooks set:
...`); the package's other variables (`SGLANG_AMD_MONO_CACHE_DIR`, `SGLANG_AMD_MONO_ROCM_LLVM`) are a server's own
settings, change no launch and are not listed.

| variable | default | what it does |
| --- | --- | --- |
| `SGLANG_AMD_MONO_CHECK` | unset | `1`: every eager call of a served layer is checked against the layer's own forward, logged and counted, and no layer is switched off; for a server with `--disable-decode-cuda-graph` (with decode graphs the only eager calls are a capture's warm-up, and the build warns that the hook compares nothing) |
| `SGLANG_AMD_MONO_TIMELINE` | unset | `1`: the spans are built with their timeline stamps, which `span_host.dump_timelines` writes out; other kernels than the served ones |
| `SGLANG_AMD_MONO_FAULT_INJECT` | unset | `rank:site:after`: the fail-stop tests' stall of that rank's `post` or cross-layer launch at the wait `site`, once `after` launches of the family have run. Read when the template is imported and built into every rank's kernel (a span's kernel is one build for all the ranks; it is armed by the launch's rank argument): other kernels than the served ones |

The new code reads no other variable of its own. Which server runs the span launches is decided from the server's
configuration, three of SGLang's switches among it, read through SGLang's `envs`: `SGLANG_USE_AITER`,
`SGLANG_OPT_USE_ONLINE_COMPRESS` and `SGLANG_EXPERIMENTAL_ONLINE_C128_MTP`.

## Files

| file | contents |
| --- | --- |
| `spec.py` | the spec: admission, the refusal reasons, the widths, the one-launch forward and its build, and the branch to the span launches' build |
| `layer_launch.py` | the span launches of a DSpark verify step: which server runs them, the build, a layer's forward as its launches, the first-step check, the ranks' agreement on the launches, the log lines |
| `layer_state.py` | a decoder layer as the launches read it: SGLang's tensors in place by their names, and what of a layer keeps it on SGLang's forward |
| `span_host.py` | a span's launch behind the host protocol `layer_launch.py` drives: the template's assembler, the family runtime, the groups' binders |
| `compiled.py` | a launch a host calls by itself at a step, compiled once (AITER's `_run_compiled`) |
| `peer_setup.py` | a set-up that exchanges with the other ranks: what a rank does by itself comes before it and is voted; a rank's failure inside it is raised and stops the server |
| `gfx950/entry.py` | the template of a step batch (`t1`: one request) |
| `gfx950/t1/layer_host.py`, `assembler.py`, `span_plan.py`, `span_runtime.py` | the span hosts of one request a step and the layer assembler: the segment table, the groups placed on the resident grid, the family runtime |
| `gfx950/t1/pre_boundary.py`, `pre_front.py`, `pre_compressor.py`, `pre_binders.py`, `post_attention.py`, `post_ffn.py`, `post_groups.py`, `post_binders.py`, `boundary_stages.py`, `experts_early_exit.py` | the groups of the `pre` and `post` spans and their binders |
| `gfx950/t1/__init__.py`, `experts.py`, `experts_6rows.py` | the experts' launches at one request (the router with the experts' up and gate; down), at 7 rows and at the draft's 6 |
| `gfx950/t1/cross_layer_host.py`, `cross_layer_groups.py`, `cross_layer_binders.py` | the cross-layer launch: a layer's `post` and the next layer's `pre` in one |
| `gfx950/stages/` | the stage functions the spans' groups and the draft's launches are built from: the attention's front, compressor and back, the mHC boundaries, the router, the sum over the ranks, a launch's epoch read once a workgroup |
| `draft.py`, `draft_sampler.py`, `gfx950/t1/draft_*.py` | the DSpark draft: its spec, the sampled Markov block, the draft host and its launches |
| `verify_meta/` | the DSpark step metadata launch, checked against SGLang's build at a graph capture's warm-up |
| `gfx950/kernels/`, `runner.py`, `weights.py`, `layout.py`, `packing.py`, `config.py` | the one-launch layer |

`t1` is the template of one request a step: its kernels are sized for that step's 7 rows (the draft's for 6) and
placed on the grid at that count, so another request count is another directory with kernels of its own and no import
from this one. `TEMPLATE_OF` (`layer_launch.py`, `draft.py`, `draft_sampler.py`; `gfx950/entry.py`'s `template_of`)
maps a step's request count to its template and holds the one this package has. `gfx950/stages/` is apart from
`gfx950/kernels/stages/`, the one-launch layer's stages: neither imports the other.

Tests:

- `test/unit/test_deepseek_v4_*.py` (CPU): `test_deepseek_v4_routing.py` holds which forward each of a list of servers
  builds, what the launcher refuses and which steps SGLang routes, in terms the one-launch layer's tree has too.
  `test_deepseek_v4_layer_launch.py`, `test_deepseek_v4_layer_launch_cross_layer.py` and
  `test_deepseek_v4_layer_launch_dspark_capture.py`: the span launches on a stand-in server -- a step against the
  layers' own forwards, each way a layer or a pair is not served, the first-step check and its negative controls, the
  ranks' agreement, the log lines. `test_deepseek_v4_layer_state.py`: what a launch is handed of a layer, and what of a
  layer -- its code path, the layout of its tensors, held to a layer recorded on a server -- leaves the model to the
  one-launch layer. `test_deepseek_v4_forward_drift.py` and `test_deepseek_v4_draft_drift.py`: the source digests of the
  SGLang methods the launches stand in for, at one SGLang commit -- on a CPU, what notices that SGLang changed the
  arithmetic a launch computes after. A digest is of a listed definition's own source; a helper it calls is held
  where it is listed itself, and a name that SGLang binds by assignment on a launch's path -- five: two aliases of
  the compressors' step, three methods the HIP backend borrows -- is held to the expression it is bound to. Listed
  are definitions in the files of this model family: `sglang/srt/models/deepseek_*.py`,
  `sglang/srt/models/deepseek_common/`, `sglang/srt/layers/attention/dsv4/` and `deepseek_v4_backend_hip_radix.py`,
  the DSpark draft's files (`sglang/srt/speculative/dspark_components/`,
  `sglang/srt/kernel_plugins/nvidia/dspark_binding.py`), and two files under `sglang/srt/layers/` that this family
  alone imports (`moe/hash_topk.py`, `mori_gemm_ar.py`). Definitions on the same paths in files that other models use
  as well are not listed: their source changes with those models, and a digest there would fail on an edit that
  leaves this model's arithmetic as it was. At the pinned commit they are:

  - The router of a gate-routed layer, in `srt/layers/moe/topk.py`. `TopK.forward_cuda` is the entry: it resolves
    the step's routing inputs, takes the output format from the experts' runner and hands the logits to
    `select_experts`. The rule is `biased_topk_jit_kernel_impl`, which `select_experts` calls: AITER's `topk_gating`
    with sqrtsoftplus scores, the correction bias, the renormalisation and the routed scale. `_post_process_topk_ids`
    then maps the picks to physical experts (an identity on this server) and adds the shared expert's slot
    (`fused_append_shared_experts`). The helpers of this file that `HashTopK.forward` calls are with them.
  - `srt/layers/rocm_linear_utils.py`: `rocm_dsv3_router_split_k`, the split-K router that `forward_gate` asks first
    (it returns None while `gate.rocm_router_max_tokens` is -1, which it is for this model), and
    `aiter_dsv3_router_gemm`, the gate's GEMM.
  - `srt/layers/moe/fused_moe_triton/layer.py`: `FusedMoE.forward` and `FusedMoE.forward_impl`, the experts' entry,
    the dispatch, the quantisation method's `apply` and the combine; under them `Fp8MoEMethod.apply`,
    `MoeRunner.run`, `AiterRunnerCore.run`, the standard dispatcher's `dispatch` and `combine`
    (`srt/layers/moe/token_dispatcher/standard.py`) and SGLang's wrapper of `aiter.fused_moe`. After them the ranks'
    sum, `post_experts_all_reduce` (`srt/layers/moe/utils.py`), which the pinned `_finalize_normal_output` calls.
  - `srt/layers/linear.py`, `srt/layers/quantization/` and `srt/layers/layernorm.py`: the linear layers' `forward`
    and their quantisation methods' `apply` (`Fp8LinearMethod`, `UnquantizedLinearMethod`,
    `aiter_w8a8_block_fp8_linear`), which is every projection a launch computes through a linear layer, and
    `RMSNorm.forward_aiter`, the norms of the draft's stages.
  - `srt/layers/vocab_parallel_embedding.py`: `VocabParallelEmbedding.forward`, `_embed_local_shard` and
    `get_masked_input_and_mask`, the embedding the draft's first launch reads.
  - `sglang/kernels/ops/`: the operators themselves (the compress with its norm, RoPE and store, the fused Q / K
    store, the FP4 indexer's query and K write, the hash top-k, the shared expert's append, the draft's norm, RoPE,
    sparse attention and ring store, the Markov sampling step), and three small-batch kernels that SGLang asks at
    every layer and that decline for this model: `moe/smallm_router_gfx950` (`glm_moe_topk_output`),
    `moe/smallm_moe_gfx950` (`smallm_moe_supported`), `gemm/smallm_fp8_blockscale_gfx950`
    (`try_smallm_fp8_bs_linear`).
  - `srt/eplb/expert_location_dispatch.py`: the mapping of the picked experts to physical ones, an identity while the
    server sets no dispatch algorithm; a server that sets one, an initial placement or redundant experts keeps the
    one-launch layer ([Which server runs the span launches](#which-server-runs-the-span-launches)).

  A change in one of these shows on a GPU alone: in a kernel test whose reference is that operator, in the first-step
  checks ([What each first-step check compares](#what-each-first-step-check-compares)) and in the serving test's
  `TestMonokernelCheck`. The list is read again against SGLang's source whenever the pinned commit moves.

  `test_deepseek_v4_span_host.py`, `test_deepseek_v4_span_stack.py`,
  `test_deepseek_v4_span_bindings.py`, `test_deepseek_v4_span_fault.py` and `test_deepseek_v4_cross_layer_stack.py`: the
  spans the tree assembles, built, prepared and bound with the launch replaced by a recorder, and the tensors their
  `prepare` uses against the guard's table (they need FlyDSL and AITER to import, nothing is compiled).
  `test_deepseek_v4_check_collectives.py`: two ranks in lock step -- the first-step check's CPU collectives in one order
  on both whatever one rank's launch does; the draft stages' and the draft host's build, where what one rank fails at
  by itself (a check, a launch's compile, a weight copy) is every rank's refusal before a peer set-up and a failure
  inside a set-up is raised without a vote; the Markov block's factory likewise.
  `test_deepseek_v4_draft_host.py`: which steps the draft's launches take -- a graph capture's and its warm-up's,
  never an eager step of real tokens --, the check at the warm-up with the ranks' agreement on the embedding before
  it, SGLang's batch left unwritten, a draft runner on another attention backend.
  `test_deepseek_v4_draft_embed_ranks.py`: that agreement on a TP group's eight ranks with SGLang's own shards -- of
  129,280 tokens every rank launches, of 129,279 every rank runs SGLang's embedding, one vote either way.
  `test_deepseek_v4_spec.py`,
  `test_deepseek_v4_draft.py` and `test_deepseek_v4_verify_meta.py`: the two specs and the metadata launch's routing.
  `test_deepseek_v4_verify_meta_ranks.py`: that routing on two ranks in lock step -- every rank makes the first
  call's agreement once, whatever one rank found by itself, and no rank makes it again at the capture.
  `test_deepseek_v4_compiled.py`: each launch a host calls by itself at a step -- the draft's boundary, tail and FFN
  launches, the Markov block, the step's metadata -- is held behind the compiled dispatch and never called plainly.
- `test/kernels/test_deepseek_v4_kernels.py` with `test/kernels/deepseek_v4/check_ffn.py` (8 GPUs: a process a rank
  under torchrun; `check_ffn.py --rank N` runs one rank's check on one GPU): the experts' launch, whose bodies the
  `post` span and the draft's FFN launch run, against `aiter.fused_moe` on steps recorded from a server or made up,
  eager and in a graph replay. With `deepseek_v4/check_draft_ffn.py` (8 GPUs under torchrun; `--dry`: no GPU, the route
  check alone, on routes it must pass and must fail): the draft's FFN launches at 6 rows, built and called as the
  draft's stages do -- the route against SGLang's rule, the output against `aiter.fused_moe` on that route summed over
  the ranks, the same bytes on every rank -- eager and in a graph replay. `test/kernels/test_deepseek_v4_compile.py` covers the
  one-launch layer.
- `test/kernels/test_deepseek_v4_draft_kernels.py` with `deepseek_v4/check_draft_chain.py` and
  `deepseek_v4/check_draft_markov.py` (8 GPUs under torchrun; `--dry`: no GPU): the draft's launches at the width its
  spec declares (a block of 6 rows, TP8) on a made-up, non-zero draft. The chain of a draft step, built and called as
  `DraftStages` does -- the embedding, then a stage's boundary A, attention core, tail and FFN, three times, then
  SGLang's `post` -- with what leaves each launch held against SGLang's op on the launch's own inputs: the embedding
  bit for bit; the boundaries against the fused mHC boundary and against the unfused `hc_post`, `hc_pre` and norm that
  SGLang's draft stage runs there; the attention core step by step against a float64 transcription of
  `DSparkAttention.forward`; the tail's sum against wo_b's rule summed over the ranks; the FFN's route and output; the
  chain's end and the ring rows against a chain of the references, as a coarse gate (a chain of right launches drifts
  per cents by itself); every summed output the same bytes on every rank; a graph replay bit for bit. Six steps: three
  blocks of one request in a row on a ring that wraps, a request's first positions, a window that fills inside the
  block, a graph capture's warm-up. Each bound is derived from where the two sides round and is printed beside its
  reading, and the rows of the GEMMs are judged by the count of values that differ. The sampled Markov block against
  SGLang's `MarkovSampleStep` steps, on 18 blocks at temperature 0 and above -- plain, peaked, with ties inside a
  rank's shard and across two, with NaN logits: tokens and step logits bit for bit (with a NaN among the logits the
  launch gives the token SGLang's step gives), the same on every rank, then a graph replay. Without a GPU the
  comparisons run on the rules' own chain, which they must pass, and on that chain with one tensor changed in one
  stage, which that stage's comparison must fail.
- `test/kernels/test_deepseek_v4_attention_kernels.py` with `deepseek_v4/check_attn_front.py`, `check_attn_comp.py` and
  `check_attn_back.py` (one GPU, no served model: random tensors in SGLang's loaded layouts): the attention stages'
  launches, whose bodies the span launches run, each against a plain-torch reference within the bounds of
  `deepseek_v4/attn_ref.py`, the rows it stores and nothing else changed in the pools (the block tails byte for byte
  SGLang's own compress), then a graph replay, bit for bit against eager. With `deepseek_v4/check_verify_meta.py`
  (one GPU): the verify and the draft steps' metadata launch, every tensor bit for bit SGLang's own build and a
  plain-torch build of the same layout (`verify_meta_ref.py`); then both models' steps routed as on a server: the
  first-call agreement, a graph that has to capture the launch, and its replay on other steps against SGLang's eager
  build.
- `test/kernels/test_deepseek_v4_span_kernels.py` with `deepseek_v4/check_span.py` (one GPU; `--dry`: no GPU, the span
  built, prepared and bound on CPU): the `pre` span -- boundary A against SGLang's fused boundary within the bounds of
  `attn_ref.py`, the rest against the attention stages' launches of the same segments byte for byte, outputs and pools,
  then a graph replay, bit for bit against eager. With `deepseek_v4/check_span_post.py` (8 GPUs: a process a rank under
  torchrun; `--dry`: no GPU, and the check's own comparisons on routes and tuples they must pass and must fail): the
  `post` span on a layer routed by its gate and one routed by the token id, each before an HCA and a CSA layer, on
  made-up, non-zero steps against a chain of SGLang's ops -- wo_a and wo_b in float64 summed over the ranks, SGLang's
  fused mHC boundary with the FFN sublayer's parameters (`B.residual`, `B.post`, `B.comb` within the bounds of
  `attn_ref.py`), the route against SGLang's rule on that boundary's rows, `aiter.fused_moe` on those rows and that
  route summed over the ranks -- the MoE's output and the residual streams the layer hands on within the target spec's
  `layer.x_out` bounds, the summed outputs the same bytes on every rank, then a graph replay, bit for bit against eager.
- `test/kernels/test_deepseek_v4_cross_layer_kernels.py` with `deepseek_v4/check_cross_layer.py` (8 GPUs: a process a
  rank under torchrun; `--dry`: no GPU): the cross-layer launch's four kernels against the two launches it stands in
  for, the plain `post` and then the next layer's `pre`, on made-up steps -- every output and every pool of the next
  layer byte for byte, the summed outputs the same bytes on every rank, the launch counts the same on every rank -- then
  a graph replay on other steps; and the same comparison on a negative control the check builds itself
  (`deepseek_v4/cross_layer_control.py`: the launch without the front groups' wait for the next layer's boundary
  output; the package builds no such launch and no key asks for one), which it must fail.
- `test/kernels/test_deepseek_v4_span_guard.py` with `deepseek_v4/check_span_guard.py` (8 GPUs, one process a rank): the
  fail-stop of the span launches that sum the ranks, under `SGLANG_AMD_MONO_FAULT_INJECT`: every rank must stop within
  one more deadline.
- `test/e2e/test_deepseek_v4_server.py` on the recipe `test/e2e/deepseek_v4_server.py` (8 GPUs and the checkpoint
  `DEEPSEEK_V4_PRO_MODEL_PATH` names, the DSpark draft in it or in the one `DEEPSEEK_V4_PRO_DSPARK_MODEL_PATH` names;
  in the CI, the `server-tests` of a run dispatched with `models=deepseek_v4`,
  which `test/unit/test_deepseek_v4_ci.py` holds to the file's three classes): the startup log
  (`test/e2e/deepseek_v4_startup_log.py`: on every rank the lines that say the span launches of every layer, the
  draft's kernels, the metadata launch in the target's and the draft's captured graph and the sampled Markov block's
  launch took the steps of one request, and none of a fallback's lines; `test/unit/test_deepseek_v4_startup_log.py`
  tries it on a server's own startup lines, whole and with each of those lines taken out), decode against prefill at
  one request a step, at two (past the routed width) and on long prompts, a passkey, GSM8K (`TestMonokernelVerify`;
  `DEEPSEEK_V4_PRO_SERVER_URL` and `DEEPSEEK_V4_PRO_SERVER_LOG` run it against a server that is already up).
  `TestMonokernelCheck` starts the recipe's
  server with `SGLANG_AMD_MONO_CHECK=1` and `--disable-decode-cuda-graph` and holds what its log says
  (`test/e2e/deepseek_v4_check_log.py`; `test/unit/test_deepseek_v4_check_log.py` tries that judgement on a check
  server's own lines), in three tiers. Hard, with no number to tune: every layer checked on every rank at every step,
  every line with all its figures, every figure finite; no row routed differently in the layers the model routes by
  the token id; a check that disagrees gives one of two reasons, rows of the MoE's output or `post` / `comb` over the
  first-step threshold; on every row of every call of a layer the gate routes, the launch's route within 0.02 of a
  best six by SGLang's rule on the launch's own router rows, its picks six different routed experts and the shared
  slot; every cross-layer launch its two launches bit for bit, a line for every pair of layers, step and rank; none of
  the fall-back lines. Hard, the declared bounds where SGLang's forward is a reference: the residual of every call,
  and `x_out` of every call whose rows every rank's two routers routed alike, within the target spec's `layer.x_out`
  bounds. Guards, against the check runs so far: a count is capped at the 1e-4 point of a count with the pooled rate
  at the run's own size, widened by what the runs' counts differ by among themselves and by what the pooled rate, a
  count itself, is uncertain by. Of the rows every rank routed alike, those whose MoE output is outside the first-step
  bounds and those whose `x_out` is over a relative error of 0.02; of all calls, those with `post` over 0.008; of the
  calls with a row some rank routed differently, those whose check disagrees or whose `x_out` is outside the bounds --
  what the two routers' differences show; a rank's share of rows routed differently; the share of calls routed alike,
  with one in every layer. And five levels: the median of the MoE's output over the calls routed alike and its largest
  layer's, the median of `post`, the median and the 99th percentile of the residual. The levels are read in two tiers,
  the steps up to 4,096 tokens of context and the steps past it, each tier against its own figures and each with
  checked calls: past 4,096 tokens the indexer of the layers with the ratio-4 compressor selects 1,024 of the
  compressed positions, and the levels step up there ([Numerics](#numerics)); the counts and the two shares are over
  the whole run. The guards are regression guards and bound no numerics; their figures are in one table of that file,
  are of the eight whole runs of the test's own requests there were (MI355X, TP8: 410 to 427 checked steps and 25,010
  to 26,047 calls a run, 3,172 to 3,416 of them past 4,096 tokens) and are recomputed, from whole runs alone, as runs
  are added. In those runs a count read at most 0.78 of its cap, and a level stands 6 to 46 % over the runs' mean.
  Beside the judgement: no draft kernel built, with the reason on every rank, and each rank's line that the verify
  steps' metadata is SGLang's build by design; the draft's three stages recorded. The test holds all of this before
  it fails for any of it.
  Its requests are a function of the KL test's cached prompts alone (`test/e2e/deepseek_v4_check_requests.py`;
  `test/unit/test_deepseek_v4_check_requests.py` pins the list): every one is made of the first 1,500 tokens of
  cached prompts, the same token ids on every machine (a machine cuts its cache at a length it draws once, 1,500 to
  4,500 tokens). Sixteen such prefixes, a request each; three requests of prefixes joined end to end to 4,500, 9,000
  and 13,500 tokens, past the indexer's selection; and the long prompt, twelve prefixes joined to 18,000 tokens, the
  first of `TestMonokernelVerify`'s long prompts (four windows of 18,000 to 27,000 tokens of the same prefixes joined
  end to end, `long_prompts` of the same file) -- each asked for 40 new tokens and sent one at a time. After each the
  test notes how long the log's two files are: the log between two marks is one request's, and the test holds that
  the marks fell between steps (in each such stretch every layer on every rank wrote the same number of check lines,
  and at least one) and that the stretches hold every check line of the log. `DEEPSEEK_V4_PRO_CHECK_LOG` keeps the
  log as the bytes the server wrote, and beside it `<that path>.requests.json`: each stretch with its request's name,
  length, sha256 and tier, so a kept log is judged again as the test judged it (`deepseek_v4_check_log.tiered`). Then
  two more prefixes are sent as a pair whose arrivals are staggered
  (`test/e2e/deepseek_v4_stagger.py`): the second arrives while the first decodes -- steps of two requests, SGLang's
  own -- and after the first has ended its steps are the launches', on another request slot than the first request's
  and on cache rows and half-filled compress blocks that SGLang's steps wrote, for 135 tokens or more: past the end of
  a 128-token block that those steps began (unless the second request's first step by itself falls on a multiple of
  128 positions, one case in 128, which the test does not ask about; one in 4 for the 4-token blocks). The test holds
  that the pair had that shape and that after the first request ended every layer on every rank wrote a check line for
  each of the second request's steps -- a chunk of its stream is a step, and the two at the seam are not asked for; a
  step the launches decline together writes none -- and the judgement holds those steps like the others. What the
  launches write there is not read back by a later step of this server: the layer's own forward runs after them and
  its rows stand (`test/unit/test_deepseek_v4_stagger.py` tries the pair against a small server of its own).
  [Numerics](#numerics) has why values are held where they are, what the runs measured, and what this test cannot see.
  `TestMonokernelFault` starts it with a rank's launch stalled (`SGLANG_AMD_MONO_FAULT_INJECT`): the server must stop
  on the kernel's guard without a token.

## Server

`test/e2e/deepseek_v4_server.py` is the DSpark server the span launches stand in for: TP 8, the `dsv4` attention
backend with the FP4 indexer, the two-pool FP8 unified KV cache, `--enforce-shared-experts-fusion` (seven picks a
row) and DSpark with a block of 6 (verify steps of 7 rows a request). With `--enable-amd-monokernel` the spec
refuses a setup it does not cover at startup and names every reason; `AITER_BF16_FP8_MOE_BOUND=0` (MXFP8 activations
at every row count) is one of them.

## Numerics

In short:

- **No launch is bitwise SGLang's** but the step metadata's and two of the draft's, its embedding and its sampled
  Markov block. Each of the others computes the stock arithmetic with its sums in another order, the experts with
  MXFP8 activations. What is declared: the target spec's `layer.x_out` (cosine 0.999,
  relative error 0.05) and `attn.kv_score.rel`, and the draft spec's bounds of each of its launches' outputs
  (`embed.x4`, `boundary.*`, `attn.*`, `tail.attn_out`, `ffn.moe`, `markov.*`).
- **On a served step SGLang's own forward is not one fixed reference.** Called again on the same rows, its gate
  router picks another set of experts on 2.4 % of the rows, and its eight ranks hold two or more sets of picks on
  6.1 %; in the layers with the ratio-4 compressor and the indexer its attention output is other bytes on a second
  pass in every recorded call (144 of 144), and past 4,096 tokens of context that second pass is as far from the
  first as the launches are; its experts called three times on one input differ by 0.3 %. The launch's route is the
  same bits on every rank, and its experts repeat bit for bit.
- **So values are held where the reference is defined, and only there.** `TestMonokernelCheck` holds the residual of
  every call, and `x_out` of every call whose rows every rank routed alike, to the spec's bounds. A row routed
  differently is not compared in value: the launch's route is held to SGLang's rule instead. The rest is counted
  against earlier runs: regression guards that bound no numerics.
- What that test cannot see is at the end of this section; what is not served at all is in [Limits](#limits).

The measurements behind each line follow.

Three launches are bitwise SGLang's: the step metadata's, the draft's embedding (one rank's shard holds a row, the
others add zeros) and the draft's sampled Markov block. Every other launch computes the stock arithmetic with its sums
in another order (the experts with MXFP8 activations, as aiter's A8W4 path does). One launch differs in more than the
order of its sums: the draft's
stage boundaries. SGLang's draft forward runs a stage's mHC boundary unfused -- `hc_post`, `hc_pre` and the norm, the
first two SGLang's TileLang kernels on the recipe's server -- and rounds the collapsed row as well as the normed one;
the draft's kernels run the boundary fused, as the target's layers do (SGLang's op there is AITER's
`mhc_fused_post_pre`), and round the normed row alone. The draft's kernel test holds that difference to a relative
error of 5.5e-3, the tensor's and each row's -- every value a bf16 step off; on MI355X it read 2.9e-3 (the worst row
3.0e-3), against AITER's unfused `mhc_pre` too -- and counts which implementation SGLang's steps took: in its 6 steps
TileLang's `mhc_pre` 36 times and `mhc_post` 48 times, AITER's unfused kernels never, AITER's fused boundary 72 times.
The draft spec's `Numerics` declares that bound (`boundary.unfused_x.rel`) with the other bounds of the draft's
launches, and the kernel tests read them from it; no step compares the draft's kernels with the draft's own forward
([The DSpark draft](#the-dspark-draft)). Among them is the experts' launch against `aiter.fused_moe` on the
same rows and picks (`ffn.moe`: cosine at least 0.9999, relative error at most 0.015), which `check_ffn.py` tests on a
rank's partial sum and `check_draft_ffn.py` on the draft's launches' sum over the ranks; the target spec's are the
one-launch layer's. In the tree `check_attn_*.py` hold the attention stages' launches to the bounds of `attn_ref.py`
on made-up steps, and no spec declares those bounds yet. `verify_meta` has no tolerance: its launch must give
SGLang's metadata bit for bit.

The first-step check holds a layer's span launches against the layer's own forward within
`layer_launch.CHECK_BOUNDS` -- a check of layouts, plans and NaNs, not of rounding. Its threshold for `post` and
`comb` (a largest difference of 0.02) is no declared bound either: it came with the check, wide on purpose, and was
not derived from the boundary's arithmetic. The cross-layer launch is
bitwise the two span launches it stands in for, the plain `post` and then the next layer's `pre`, outputs and cache
rows: the pair's check holds it to them byte for byte. Either check holds what the step it runs on has: on a graph
capture's warm-up that is not the values (see
[What each first-step check compares](#what-each-first-step-check-compares)).

What the span launches measure in the target spec's metric on a served model is in the check hook's log. On a
server with `SGLANG_AMD_MONO_CHECK=1` and `--disable-decode-cuda-graph` every verify step of one request is checked
layer by layer against the layer's own forward, and each rank logs what it measured: the tensors of the layer's
tuple and the residual streams the tuple stands for (`x_out`, the spec's `layer.x_out`), a call that disagrees too.
The line then says the rows whose experts the launch's router and SGLang's picked differently
(`route rows differ <n>/<rows>`; SGLang's picks are the ids its MoE hands its experts in that forward) and the MoE's
output and `x_out` apart on the rows the two routed alike and on the rows they did not (`..._same_route`,
`..._other_route`), or `route not seen (<why>)` where it did not see both. It ends with which rows those are on that
rank (`rows routed differently 1,4`, or `none`) and the two tensors row by row, every row's cosine and then every
row's relative error (`ffn_out_rows cos <7 figures> rel <7 figures>`, `x_out_rows ...`). The tensors are summed over
the ranks and a rank's routers are its own, so the rows that no rank's line names are the rows every rank routed
alike, and their figures are in any rank's line. Of a layer the gate routes the line then holds each row's route to
SGLang's rule in float64 -- every expert's choice is sqrt(softplus(x . W^T)) plus the gate's bias -- as a gap: the
best choice among the routed experts a route leaves out, less the worst among those it takes, at most 0 where the
picks are the exact best six (`route_gap_rows ours <7 figures> ref <7 figures> bound <7 figures>; route_picks ours
ok`). `ours` is the launch's picks on the rows its router read (the post launch's `B.x`), `ref` this rank's SGLang
picks on the rows its gate read, `bound` what the launch's arithmetic can move the two scores at the cut by (half a
bf16 step of each logit times the rule's slope there, and 1e-4); `route_picks` says whether the launch's picks are
six different routed experts and then the shared expert's slot. A layer routed by the token id says that it has no
scores. Over the eight whole runs of the serving test's requests on MI355X, the runs its guards' figures are of (410
to 427 checked steps a run; 23,780 to 24,766 calls of the layers the gate routes, the launch's figures the same on
every rank), the launch's gap is over 0 on 1.8 to 1.9 % of the rows, 0.0093 at the most and on no row over its bound
(0.97 of it at the most); a rank's SGLang gap is over 0 on 3.0 to 3.3 % of its rows and 0.0216 at the most. The
largest gaps of every run are one request's, the fifth of the single requests: 0.0061 to 0.0093 there, where a row's
own bound reaches 0.0111, and at most 0.0025 to 0.0038 in every other request. Under the hook a call's verdict holds the
MoE's output row by row (every row at cosine 0.9 or more, at least 4 of the 7 within the bounds); a call outside
that says `DISAGREES`, logged only.

**The spec's `layer.x_out` bounds are for a call whose rows the launch's router and every rank's SGLang router route
alike**, and the comment above the declaration says so. A rank's line counts the rows on which its SGLang router and
the launch's picked different experts. Measured on two check servers (MI355X, TP8, a line a rank; the kernels are this
tree's, byte for byte): run 1 on 42c194c, 60 verify steps of one request, 3,660 calls of 7 rows; run 2 on the same
code with both routers' picks logged, 52 steps, 3,172 calls. A third run of 253 steps recorded, call by call, both
routes with their weights, the scores at the cut by SGLang's rule in float64, SGLang's gate and top-k called twice
more on the same rows, and the MoE's output row by row; its first 60 calls a layer are read in full (3,660 calls,
25,620 rows; "run 3" below).

| the call's rows | calls (run 1, run 2) | `x_out`, worst call (cosine, relative error) | `x_out` outside the spec's bounds | the MoE's output, worst call | checks that disagree |
| --- | --- | --- | --- | --- | --- |
| every rank counts none routed differently | 2,329, 2,058 | 0.99984, 0.018; 0.99985, 0.017 | 0 calls, 0 rows in both | 0.99904, 0.044; 0.99922, 0.041; 20 of 16,303 and 17 of 14,406 rows outside 0.999 / 0.05 | 0, 0 |
| some rank counts a row routed differently | 1,331, 1,114 | 0.9975, 0.071; 0.9965, 0.084 | 10, 8 calls | cosine 0.979; 0.989 | 14, 4 |

By the picks of run 2:

- The launch's picks are the same on every rank in every call, and a rank's count is its rows whose SGLang picks are
  not the launch's, in every line. SGLang's ranks pick differently from one another in a third of the calls (1,052):
  on 6.1 % of the rows the eight ranks hold two or more sets of picks, two on most. Over all rows two ranks' SGLang
  routers differ on 2.5 % and the launch's differs from a rank's on 2.8 % -- on none in the three layers the model
  routes by the token id, on up to 9.9 % of a rank's rows in layer 3 (11.0 % in run 1, 9.5 % in run 3). Where a rank's
  picks are not the launch's they differ in one expert (4,934 of 4,942 rows; in two on 8). On these rows the layer's
  reference is a sum over ranks that routed differently, and a row's error in the MoE's output grows with the number
  of ranks whose picks differ, as its square root. Run 3 measured the reference itself, on each layer's first 60
  calls: SGLang's gate and top-k called again on the same rank and the same rows give other logits every time (27,840
  of 27,840 calls a rank) and another set of experts on 2.43 % of the rows (4,728 of 194,880; on 3.6 % some two of a
  row's three calls differ) -- its gate adds eight bf16 partials atomically -- so on such a row the reference is not
  reproducible at this step. The launch's route is the same bits on every rank on all 25,620 rows, ids and weights.
  Over the whole run, by the server's log (253 steps, 102,718 rows of the layers the gate routes): 7.14 % of the rows
  are routed differently by some rank (6.38 % in the first 60 calls), on 0.49 % every rank's SGLang agrees and the
  launch differs, and the launch's picks are the same on all ranks in all 15,433 calls.
- Apart from those: on 0.48 % of the rows every rank's SGLang picks differ from the launch's, on 0.42 % with one and
  the same other set on all eight ranks. There the reference is one routing and the launch's another -- the launch
  sums in f32 and rounds once, SGLang's gate adds eight bf16 partials -- and nothing is mixed. By run 3's scores: of
  the 1,553 rows on which some rank's picks are not the launch's, the two sets differ in one expert on 1,542, and the
  two experts' choice scores at the cut (sqrt(softplus(logit)) + bias; not the logits, which are up to 1.45 apart) are
  within 0.008 of each other wherever both are among the exact best eight, which is what a record keeps (on 23 rows a
  rank's SGLang pick is outside them); on the rows where all eight ranks' SGLang picks agree and the launch's are
  others (0.44 %) the launch's pick is at most 0.0077 under the exact sixth score (the kernel tests hold the launch's
  route to 0.02: on MI355X the draft's FFN launches picked the exact six on 68 of 72 rows and on 102 of the chain's
  108, the best expert left out 0.0035 and 0.0039 over the worst one picked at the most).
- The calls whose check disagrees all have rows routed differently. Of run 1's 14, 11 have 4 or 5 of the 7 rows
  outside the bounds and 3 have a row under cosine 0.9 (the lowest 0.84).
- Where the route is the same on every rank the MoE's output is still further off than `x_out`, whose relative error
  is 0.22 of it in the median: 5 to 18 times the residual's difference from SGLang's, with which it moves (rank
  correlation 0.8 over the calls). The experts quantize to MXFP8 twice, which enlarges a small difference of their
  input: two later runs measured it (below). 0.12 % of single rows are outside 0.999 / 0.05 with no row routed
  differently. Run 3, the 22,807 rows every rank routed alike in each layer's first 60 calls: a row of the MoE's
  output is off by 0.0054 in the median, 0.027 at the 90th percentile, 0.036 at the 99th and 0.067 at the most (the
  row of layer 52 below lies outside those calls), and no row of `x_out` is outside the bounds. That median is of two
  levels: 21 layers, all of them CSA layers, have medians of 0.016 to 0.029, the other 37 of 0.0046. Nor is it the
  experts' error alone: the check's two MoE outputs come from two MoE inputs, each side's own attention before it, and
  in a CSA layer the figure carries what the two attention halves made different. For `x_out` the statement extends to
  the whole run: in its 9,886 calls in which every rank routed every row alike (69,202 rows) no row of `x_out` is
  outside the bounds (a call's worst: cosine 0.9998, relative error 0.020). Each layer's first 60 calls are a sample,
  and quieter than a whole run. By row, the two later whole runs whose lines name their rows have none of 231,285 rows
  routed alike outside the bounds either, but 0.13 % of them over a relative error of 0.02 and 0.0441 at the most: by
  row the tail is long, which is why the test holds `x_out` on a call's tensor and counts the rows.
- **A row of layer 52, once in run 2 and once in run 3: one FP8 code on a column that carries the row.** In run 2 (the
  32nd checked step) the six rows on which all eight ranks' SGLang picks are the launch's are, as a tensor, at cosine
  0.9974 and relative error 0.083, one of them about 20 % off; the call's `x_out` is inside the spec's bounds, and the
  launch repeats the value bit for bit. It is the only such call of runs 1 and 2 (about 42,500 rows routed alike on
  every rank; the next largest relative error is 0.045). Run 3 has one such row again, in the same layer (its 148th
  checked call: relative error 0.082, cosine 0.9977; `x_out` inside the bounds), the one such row among the run's rows
  routed alike whose sixth and seventh scores are not close. That row was replayed outside a server, a rank at a time,
  on the row SGLang's experts were handed and the layer's MoE as a check server loaded it. On one input the two sides
  agree: the launch against SGLang's experts is 0.2 to 0.4 % off on a rank and 0.26 % in the sum over the ranks, an
  expert at a time they are the same to four decimals, and both round a tie to even. (SGLang's experts called three
  times on the same input differ by 0.3 % among themselves; the launch repeats bit for bit.) SGLang's replayed output
  is the served one to 0.46 %; the replayed launch's is 7.8 % from the launch's served output, so on the server the
  launch's experts were not handed this row -- each side takes its own boundary's, and in a CSA layer the two differ
  by a per cent or two. What makes the row react: rank 4's partial sum is 86 % of the row's output (over the recorded
  rows a rank's share is 0.32 at the median), almost all of it the shared expert's, and that expert's largest
  intermediate column is 42.0105 -- 42.0 in bf16, which at its group's scale lies midway between the FP8 codes of 40
  and 44. A tie to even gives 40; an activation three parts in a thousand larger gives 44. With that one column at 44
  the replayed launch is the served launch's output to 1.2 %. So the two sides took neighbouring codes for the one
  column that carries the row: a step of the experts' A8 quantization on a row with one dominant intermediate value,
  and no error of either side. No column of the row is at the SwiGLU limit, and with the rows scaled until 23 to 37
  columns saturate the two sides stay 0.3 % apart.

**What two later runs recorded: SGLang's forward against itself, the routes, `post`, the experts.** Two more check
servers (278 and 307 steps; the kernels again this tree's) kept the calls whose figures were in a tail with what each
side computed them from, and ran SGLang's own layer forward a second time on the same inputs -- in place, so the
second pass sees the cache rows as the first left them. They kept 50 and 140 calls: the first of each kind in a run
(12, then 30 of a kind) and one call in 997 whatever its figures; 38 of the second run's are the two calls after each
of its `post` calls, kept as controls and not in the table. The kept calls show mechanisms, not rates. Worst row of a
call, relative error (`post`: its largest difference); the median over a kind's calls, the first run's and the
second's:

| the kept calls | calls | the MoE's output: the launches against SGLang's first pass | SGLang's second pass against its first | `post`: the launches against the first pass | the second pass against the first |
| --- | --- | --- | --- | --- | --- |
| taken blind, one in 997 | 12, 20 | 0.019, 0.022 | 0.017, 0.025 | 0.0002, 0.0002 | 0.0002, 0.0001 |
| a row every rank routed alike, outside the first-step bounds | 12, 30 | 0.048, 0.052 | 0.033, 0.039 | 0.0016, 0.0012 | 0.0007, 0.0005 |
| a row routed differently, cosine under 0.95 | 12, 30 | 0.37, 0.35 | 0.30, 0.29 | 0.0005, 0.0003 | 0.0003, 0.0003 |
| a row routed differently, cosine under 0.8 | 2, 3 | 0.72, 0.74 | 0.49, 0.50 | 0.0012, 0.0010 | 0.0011, 0.0006 |
| `post` over 0.008 | 12, 19 | 0.032, 0.035 | 0.029, 0.028 | 0.0097, 0.0092 | 0.0015, 0.0025 |

- On a call taken blind SGLang's forward is as far from itself as the launches are from it: in `x_out` 0.0092 and
  0.0072 for the launches, 0.0060 and 0.0076 for its second pass; in the residual 0.0023 and 0.0016 against 0.0018 and
  0.0006. The other kinds were kept for the launches' distance, so their left figures are selected ones; the right
  ones are not small either. The far rows are far for the reference too: the row at cosine 0.68 (layer 32) is 0.73 off
  for the launches and 0.70 between SGLang's two passes.
- Where it does not repeat: in the kept calls of the layers with the ratio-4 compressor and the indexer (the even
  layers from 2 on) SGLang's attention output differs between its two passes in 144 of 144, in the kept calls of the
  other layers in 0 of 46; the boundary before the attention is the same bits on both passes in all 190. Which kernel
  of its attention gives other bytes on a second call the records do not say. (A later run found where the other
  layers do not repeat either, the steps that close a 128-token compress block: "The levels follow the context's
  length", below.)
- The routes. With the scores recomputed in float64 on each side's own router rows, the launch's picks are the exact
  best six on 330 of the 336 rows of the first run's kept calls in the gate's layers and at most 0.0018 under the
  exact cut on the other 6; SGLang's are under its own cut on 14 rows, by 0.0026 at the most. Of the 48 rows routed
  differently whose picks were replayed (cosines 0.65 to 0.95) the launch's gap on its own rows is 0 or less on 33 and
  at most 0.0016 on the others; on the five under cosine 0.8 it is -0.0031 to 0.0008, and SGLang's on its own rows
  -0.0048 to 0.0013. The difference of the two served rows is the difference of the two routes: both routes given to
  SGLang's own experts on SGLang's rows differ by the served difference at cosine 0.979 or more (0.998 in the median),
  their lengths within 9 %. And where SGLang's ranks route a row differently -- two sets of picks on 29 of those 48
  rows, three to five on 4 -- each rank adds its own picks' part, so the summed row is a splice of several routes and
  no top six's output: in one record five ranks added expert 307's part and three expert 346's in a row's sixth slot.
- `post`. In the 31 kept calls with `post` 0.008 to 0.018 apart (layers 32, 35, 36, 48, 50, 54, 56, 57, 58, 60) each
  side's `post` is the float64 value of its own stored bf16 streams to 2.6e-6, and the two float64 values are apart by
  the served difference to 2e-7. SGLang's `post` is 4e-4 to 1.5e-3 from the value of its unrounded streams: its fused
  boundary projects the streams rounded to bf16, as the launch's does. So the difference is that of the two sides'
  streams -- the attention's outputs, 0.4 to 3 % apart on the row -- which the gate of some layers enlarges: at layer
  54 a row's streams 0.9 % apart move the gate's argument by 0.021 and `post` by 0.0098. In the 19 calls of the second
  run the gate's argument moves by its gradient times the streams' difference (0.016 to 0.054, each to 0.0003), a sum
  over thousands of coordinates of which none gives more than 0.004. SGLang's own two passes are up to 0.010 apart in
  `post` in these calls. A `post` over the first-step threshold of 0.02 was seen 4 times in the 111,264 calls of
  eight earlier whole runs, on other requests, 3 times in the 204,167 calls of the eight runs of the test's
  requests and once in the 25,559 calls of a ninth (the check of those four calls disagrees): seven at layer 54, one
  at layer 46, none among the kept. The test has no
  guard of its own for such a call -- it counts the calls over 0.008 and holds the median.
- The experts. With the launch's route on the launch's own FFN rows SGLang's experts, summed over the ranks, give the
  launch's served row to a relative error of 0.0022 to 0.0042 (91 kept rows, cosine 0.99999; on a layer routed by the
  token id after the scale SGLang applies outside its experts): what SGLang's experts are from themselves between two
  calls. A row that is far off under one route is far in its FFN input: over the 322 rows routed alike of the first
  run's kept calls a row's error in the MoE's output follows the difference of its FFN input (rank correlation 0.86),
  enlarged about six times in the median, and SGLang against its own second pass shows the same relation (0.84, 6.7
  times); rows whose FFN input is the same bytes on both sides are 0.45 % apart.

**The levels follow the context's length.** The layers with the ratio-4 compressor and the indexer (the even layers
from 2 on) attend to the compressed positions their indexer selects, `index_topk` 1,024 of them: up to 4,096 tokens
of context that is every position and nothing is scored (SGLang's `low_ratio_backend_hip.py`), past it a selection.
In those layers the launches' distance from the layer's own forward rises past that point; in layer 0 and the odd
layers it stays where it was. Over the eight runs of the test's requests, the median over a class's calls of all
eight together, with the lowest and the highest run's where they differ (relative error; `post`: its largest
difference):

| the request's prompt, tokens | steps a run | even layers from 2 on: the residual | `post` | the MoE's output, calls routed alike | layer 0 and the odd layers: the residual | `post` | the MoE's output, calls routed alike |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,500 (the 16 single requests) | 266 to 278 | 0.0020 | 0.00076 (0.00075 to 0.00078) | 0.0196 (0.0194 to 0.0199) | 0.0004 | 0.00012 (0.00012 to 0.00013) | 0.0077 (0.0076 to 0.0079) |
| 1,500 (the pair's second request alone) | 69 to 85 | 0.0018 (0.0017 to 0.0019) | 0.00077 (0.00074 to 0.00079) | 0.0188 (0.0182 to 0.0192) | 0.0003 (0.0003 to 0.0004) | 0.00010 (0.00009 to 0.00011) | 0.0071 (0.0070 to 0.0072) |
| 4,500 | 15 to 17 | 0.0029 | 0.00120 (0.00110 to 0.00125) | 0.0252 (0.0247 to 0.0258) | 0.0003 | 0.00009 (0.00008 to 0.00011) | 0.0065 (0.0063 to 0.0068) |
| 9,000 | 12 to 16 | 0.0043 (0.0042 to 0.0043) | 0.00160 (0.00150 to 0.00160) | 0.0285 (0.0279 to 0.0290) | 0.0004 (0.0003 to 0.0004) | 0.00010 (0.00007 to 0.00011) | 0.0073 (0.0068 to 0.0075) |
| 13,500 | 11 to 13 | 0.0040 (0.0040 to 0.0042) | 0.00140 (0.00130 to 0.00150) | 0.0274 (0.0268 to 0.0280) | 0.0003 (0.0003 to 0.0004) | 0.00010 (0.00009 to 0.00011) | 0.0069 (0.0063 to 0.0071) |
| 18,000 | 10 to 12 | 0.0051 (0.0050 to 0.0052) | 0.00170 (0.00165 to 0.00180) | 0.0309 (0.0305 to 0.0312) | 0.0003 (0.0003 to 0.0004) | 0.00009 (0.00007 to 0.00011) | 0.0070 (0.0066 to 0.0072) |

Whose rise that is, another run says: a check server that kept one call in 53 whatever its figures and ran SGLang's
own layer forward a second time on the same inputs (the kernels this tree's; requests of 4,500 tokens and one of
18,000; a call's figure here is the largest rank's root mean square of its rows' relative errors, 1.02 times the
check line's in the median). In the even layers from 2 on the second pass is as far from the first as the launches
are: in the residual 0.0031 against the launches' 0.0032 on the 148 calls at 4,500 tokens and 0.0035 against 0.0035
on the 15 at 18,000, in `post` 0.0011 against 0.0011 and 0.0014 against 0.0014. Under 4,096 tokens there are the
eleven such calls of the even layers in two runs: 0.0015 against 0.0015 in one, 0.0020 against 0.0020 in the other.
In layer 0 and the odd layers the second pass gives the first's bytes in 158 of the 168 calls, and the launches are
0.0004 from them; the ten that differ are all of steps that close a 128-token compress block (12 of the 13 kept
calls of such steps; none of the 228 kept calls of other steps), where the second pass is 0.0009 from the first in
the median of a call's worst row and the launches 0.0016. So the rise past the
selection is the reference's distance from itself, and the comparison resolves nothing under it there: a level set
on short prompts is passed on a long one with nothing changed in the launches. That is why the test's requests have
fixed lengths, four of them past the selection, and why its five levels are read in two tiers. SGLang's second pass
was not run at 9,000 and 13,500 tokens.

**The compress state rows.** The launch's row of a position (`kv_score`) is the row's products added in fp32 and
rounded once to bf16. `spec.NUMERICS` declares a bound for it as a tensor, `attn.kv_score.rel`: a relative error of
one bf16 step of a value (2^-7) against the product in float64 rounded once. The kernel test holds the rows to it;
in its twelve launches on MI355X they were 6.5e-5 from it at the most (a row 1.9e-4; the indexer's 2.9e-6), 120 times
inside. Nearly every element is the exact product rounded once: at most 0.03 % of a launch's elements are not (0.06 %
of the indexer's). An element whose fp32 sum lies on the other side of a rounding point is a bf16 step off, and one
whose product is near 0 can be more of its own steps off -- two, in one launch; the kernel test prints how many
elements differ, and by how many steps. Against SGLang's own product nothing is declared; the kernel test prints it
beside. For a verify step's 7 rows SGLang's product is 0.35 to 0.43 % from the exact product rounded once, as it is
from the launch's, in half of its elements (49 to 59 %; one element by up to 331 of its bf16 steps), and does not give
the same bytes twice: none of the test's 18 products did when called again on the same rows, and on a served model,
of 152 pairs of a position and a token written at two or more steps of one run at layer 0, the launch's bytes are the
same every time in 152 and SGLang's in none. SGLang's prefill, though, wrote the launch's bytes in the five cases
seen. Hence a thing to
know when rows are compared by their bytes: at layer 0, where the row depends on the token alone, the launch rewrites
a slot that a prefill wrote for the same token with the bytes that were there -- of this request's prefill 256
positions earlier, or of the request before it in the slot, whose ring of 256 rows is not cleared. It was seen in 3 of
295, 2 of 330 and 3 of 307 checked steps of three runs; in the two that recorded tokens the rows left as they were (2
of 2,310 planned rows, 3 of 2,149) are exactly the rows over such a slot, and every row over another slot changed (a
prefill's row of another token, a checked step's row of any token, a row never written). That it is a write, the third
run showed directly: with every byte of the 2,016 planned rows of 288 steps flipped before the launches, none was left
flipped and three came back to the bytes they had held, the three such rows. No row outside the plan changed in any
step.

What follows for a server without decode graphs: its first eager step is a served one, and the first-step check
holds the MoE's output of that step as a whole tensor to `layer_launch.CHECK_BOUNDS`. A layer whose step has a row
routed differently can be outside, and then keeps SGLang's own forward for the life of the process, with the
WARNING: slower, not wrong. So can, rarely, a layer whose `post` is over the check's 0.02 at that step (8 calls in
the 340,990 of seventeen whole runs, seven of layer 54 and one of layer 46). Held that way, 14 % of run 1's calls are
outside (512 of 3,660),
9 of the 61 layers at that server's first step. The recipe's server is not affected: its first-step check runs on a
graph capture's warm-up and compares no values.

What `TestMonokernelCheck` cannot see: an error confined to rows whose route differs from every rank's SGLang while
the route itself is legitimate (the launch has no such path: its experts do not know that a row's route is contested,
and the kernel tests hold them on one input); an error of the experts under about half of the pooled rate of rows
outside the first-step bounds (a rate 1.5 times the pooled one is seen in about four runs of five, twice it in every
run), or one that moves the median of the MoE's output by less than about a tenth in the steps up to 4,096 tokens of
context and a third past it; the route's weights, which the kernel tests hold to 3 % of the rule; and whatever shows
only on a server with decode graphs, where no check runs. A value at the serving level is held against a reference
that moves by itself -- by 0.2 to 1.5 % of the residual in the layers with the ratio-4 compressor and the indexer,
and by a row's whole MoE output where its routers flip -- which is why the test holds values where the routers
agree, holds the route where they do not, and counts the rest.

## Limits

- Outputs are not bit-identical to SGLang's path, and on a served step a value is compared only where SGLang's own
  forward is a fixed reference: a row whose routers differ is held by its route, not by its value
  ([Numerics](#numerics), in short at its head).
- The span launches and the draft's kernels serve DSpark steps of one request at 7 tokens a request, on the server
  described above; a step of two or more requests runs SGLang's forward (it is not among the spec's widths, so
  nothing of this package runs in it: neither a layer launch nor the metadata launch).
- The draft's kernels run in captured graphs alone: a server without decode CUDA graphs, and an eager draft step on
  any server, runs the draft's own forward.
- The cross-layer launch pairs a layer with the next one; the model's last layer makes a plain `post`.
- The indexer's score and top-k and the sparse attention are SGLang's launches.
- The launches read a step's control words as they read its hidden states, with plain loads of what a kernel that
  ended before them stored: the state write plan, the compressed slots and the SWA slots, the positions (outside the
  compressor), the token ids of the layers routed by them, the draft's tokens, positions and ring slots, and
  everything the metadata launch reads and stores. (The compress plan, the compressor's positions, the FP4 K metadata
  and the epoch are read device-coherently. That rule dates from a hang whose cause turned out to be the moment at
  which a wave read the epoch, not a stale read; a stale read of a kernel's stores was never measured.) On a check
  server the property holds wherever it can be seen: the cache rows at each step's slots, and every planned state row
  of the first layer rewritten in the run that flipped them first. On a server with decode graphs the plans and slots
  are stored by the metadata launch at every step and no value is compared: a stale read there would show in what the
  server returns alone.
