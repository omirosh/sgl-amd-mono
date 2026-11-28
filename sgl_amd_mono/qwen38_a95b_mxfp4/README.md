# Qwen3.8-2.4T-A95B monokernel on gfx950

This document describes `sgl_amd_mono/qwen38_a95b_mxfp4/`. It covers the K1, K2, `layer_block`, split and wide
launches, the files, the tests and the SGLang integration. SGLang uses the folder through the monokernel interface of
RFC sgl-project/sglang#43949. K1 and K2 come from sgl-project/sglang#43516, which adapts them from
vllm-project/vllm#60833. `layer_block` comes from vllm-project/vllm#67421 at 28f094565b. The split and wide launches
come from vllm-project/vllm#67421 at 28f094565b and vllm-project/vllm#67678 at ce476ce305.

## 1. Scope

This document uses two terms. The width of a step is its number of rows. A decode step has one row for each request. A
NEXTN verify step has one row for each token that it scores. GDN is Gated DeltaNet, the linear attention of Qwen3.8.

| | the target model in `spec.py` |
| --- | --- |
| model class | `Qwen3_5MoeForCausalLM` |
| checkpoint | `amd/Qwen3.8-2.4T-A95B-Quark-MXFP4`, with MXFP4 routed experts, a bf16 shared expert and bf16 GDN projections |
| GPU and TP | gfx950 on MI355X, TP 8 |
| SGLang steps | decode and NEXTN verify |
| widths | 1 to 8 for K1 and K2, from `layout.MAX_TOKENS`. 16 for `layer_block`, from `mono/layout.SPLIT_MAX`, with or without the fused shared expert. `layer_block` also replaces K2 at the widths of `spec.LAYER_WIDTHS` (2, 3 and 5 to 8) with the fused shared expert, and of `spec.LAYER_WIDTHS_F0` (3, 6 and 8) with the bf16 shared expert. 16 for the split launch, in a decode step. 32 for the wide launches, from `spec.WIDE`, with or without the fused shared expert. |
| launches per step | 161 on each rank in a decode step of 1 to 8 rows. Each of the 69 GDN layers runs K1 and K2, and each of the 23 full-attention layers runs K2 (`layer_block` in place of K2 at the widths of `LAYER_WIDTHS` or `LAYER_WIDTHS_F0`). A verify step of 1 to 8 rows has 92, one K2 or `layer_block` launch for each decoder layer. A decode step of 16 rows has 161. Each GDN layer runs a split launch and `layer_block`, and each full-attention layer runs `layer_block`. A verify step of 16 rows has 92, one `layer_block` launch for each decoder layer. A step of 32 rows has 92, one wide launch for each decoder layer. In a decode step of 32 rows, the wide launch of a GDN layer also runs the GDN front, so SGLang runs only the 23 attention blocks. |
| other steps | SGLang's forward runs prefill, extend and the steps wider than 8 except 16 and 32 |
| MTP draft | `draft.py`: K2 runs the tail of the draft layer in the draft extend and draft decode steps of 1 to 8 rows; the TP ranks split `fc`; the rope runs the fused Triton mrope |

| file | contents |
| --- | --- |
| `__init__.py` | `HF_CONFIG`, the Qwen3.8 config values that K1 and K2 need. The spec refuses a model with other values. |
| `spec.py` | the `MonoSpec`, its refusal reasons, the build and the forward `_Built.forward` |
| `draft.py` | the `MonoSpec` of the MTP draft model `Qwen3_5ForCausalLMMTP`, its build and its forward |
| `check.py` | check mode, which `SGLANG_AMD_MONO_CHECK=1` turns on |
| `gfx950/gdn.py` | K1 as the FlyDSL kernel `gdn_pre`, its build key `K1Build` and its scratch layout |
| `gfx950/layer.py` | K2 as the FlyDSL kernel `layer_post`, its build key `K2Build`, its scratch layout and the FP4 GEMV helpers that K1 also uses |
| `gfx950/layout.py` | the TP8 shapes and the addresses of the MXFP4 expert tiles and scales, with no FlyDSL import |
| `gfx950/_k3.py` | the Kimi-K3 helpers that K1 and K2 use, copied from sgl-project/sglang#43481 |
| `gfx950/mono/` | `layer_block` (`blocks.py`, build key `LayerBuild`) and its stages, copied from vllm-project/vllm#67421 at 28f094565b, with item 1 of vllm-project/vllm#61271 at 8fbfce3624: a union slot for each pick at 2 and 3 rows (`UP_MAX`), the fused shared expert's gate | up before the route at 2 rows, the router weights after `o_proj`, and no down prefetch when one batch covers the slots. Only the interface changes: the mailboxes and the guard of `common/`, and the peer regions after those of K2. |
| `gfx950/wide/` | the wide launches (`layer.py`, build key `LayerBuild`), their grid barriers (`grid.py`) and their stages, copied from vllm-project/vllm#67421 at 28f094565b and vllm-project/vllm#67678 at ce476ce305. They use `mono/ops.py` and `mono/layout.py`. The spec runs the `gdn` kind as the split launch at 16 rows. At 32 rows it runs the `attn` kind, and the `gdn_back` kind (verify) or the `gdn` kind (decode). The interface changes: each wait runs in `common.sync._spin` under the guard of `common/`, the TP exchange is after the `layer_block` peer regions, and the `attn` kind can read the gated core (`og=False`). The `gdn` kind reads SGLang's conv state layout (`[2560, 3]` for each slot, not vLLM's `[3, 2560]`), rounds each conv product to bf16 as SGLang's conv does, and can keep a bf16 SSM state (`state_bf16`). Each norm after a residual add reads the sum before the bf16 rounding, as SGLang's `fused_add_rms_norm`, K1, K2 and `layer_block` do: the input norm of a split launch, and the norms after the TP exchanges of a wide launch. vLLM norms the rounded sum. |

| test file | contents |
| --- | --- |
| `test/unit/test_qwen38_a95b_mxfp4_spec.py` | CPU tests of the registry entry, the widths, the config and model refusals, the rows that check mode compares, the split build: its condition and its keys, and the wide build: its condition, its keys, the router gates and the route of a step of 32 rows |
| `test/kernels/test_qwen38_a95b_mxfp4_kernels.py` | the MXFP4 layout on the host, the activation quant on 1 GPU with `qwen38_a95b_mxfp4/check_quant.py`, K1 on 1 GPU with `qwen38_a95b_mxfp4/check_k1.py`, K2 on 8 GPUs with `qwen38_a95b_mxfp4/check_k2.py`, the split launch on 8 GPUs with `check_wide.py`, the wide launches on 8 GPUs with `check_wide32.py`, and the port test `check_port.py` |
| `test/kernels/qwen38_a95b_mxfp4/inputs.py` | random TP8 shards in SGLang's layouts, the inputs of the kernel checks |
| `test/e2e/qwen38_a95b_mxfp4_server.py` | the server flags, the NEXTN flags in `NEXTN`, and the environment of the serving tests |
| `test/e2e/test_qwen38_a95b_mxfp4_server.py` | the serving tests at TP8, with `TestMonokernelVerify` for NEXTN |

## 2. The decode and verify steps

Each decoder layer has an attention block and a sparse MoE. The attention block is full attention or GDN. In a decode
step, `_Built.forward` runs each layer in two parts:

1. On a full-attention layer, SGLang runs the input norm and the attention block up to the input of `o_proj`. On a GDN
   layer, one K1 launch on each rank runs the input norm and the attention block up to the input of `out_proj`.
2. One K2 launch on each rank runs the rest of the layer. It writes the layer output and the residual.

A decode step of 16 rows runs a split launch in place of K1 and `layer_block` in place of K2, with the fused shared
expert only. The text after the stages of K2 describes them.

SGLang runs the embedding before the first layer. It runs the final norm and the logits processor after the last layer.

With NEXTN, SGLang runs the MTP layer of Qwen3.8 as a draft model. The target model then runs verify steps instead of
decode steps. A verify step scores the last accepted token and the draft tokens of each request. `_Built.forward` runs
it as a decode step, with one row for each token. The K2 kernels do not change. With 3 draft steps, a request has 4
rows, so K2 serves the verify steps of 1 and 2 requests.

The MTP draft model has one full-attention layer with the MoE of Qwen3.8. `draft.py` runs K2 as the tail of that layer
in each draft step of 1 to 8 rows: a draft extend step of 1 or 2 requests (4 or 8 rows), and a draft decode step of 1
to 8 requests. SGLang runs the input fusion (`fc`), the input norm, the attention, the final norm and the logits. The
draft steps do not use the verify keys of the runtime, so a wrapper in front of the forward of the draft routes them.
Each other draft step runs SGLang's forward. The attention writes the KV cache of the draft, and K2 keeps no state, so
the two paths can follow each other in any order. A draft with a config other than `HF_CONFIG` (for example the draft
of Qwen3.5-A17B, which has the same class) keeps SGLang's forward. The draft needs sgl-project/sglang#53137: without
it, SGLang's capture check refuses the draft runner.

A routed draft step also changes two SGLang parts of the draft forward:

- **The input fusion `fc`.** SGLang replicates `fc` (a [8192, 16384] bf16 weight, 268 MB). Each rank reads all of it
  in each draft step (about 66 us at 1 row). In a routed step, each rank multiplies its 2048 input columns (a copy of
  33.5 MB, made at build), and one TP all-reduce sums the 8 partials. A quantized `fc` or an `fc` with a bias stays
  SGLang's. Check mode compares the sum with SGLang's `fc` (`fc.out.cosine`).
- **The rope.** The draft gets 1-D positions. SGLang's `MRotaryEmbedding` runs a 1-D position on its native torch path
  (about 20 kernels, about 76 us a step). The target gets the 3-axis mrope positions and runs the fused Triton kernel
  (about 4 us). For text, the 3 axes have the same position. A routed step gives the rope its 1-D positions as a
  stride-0 `[3, rows]` view, so it runs the Triton kernel. The rotation is the same.

A verify step does not use K1, so SGLang also runs the first part of each GDN layer. SGLang keeps the SSM state of
each draft token and can roll back a rejected token. K1 updates the state in place and keeps no copies.

A K2 launch is one grid of 256 CTAs with 512 threads each. Each CTA runs on its own CU, and all CTAs stay resident
until the launch ends. The table gives the stages of one launch in order.

| stage | CTAs | work |
| --- | --- | --- |
| `o_proj` | all | computes the bf16 GEMV of `o_proj` or `out_proj`, with K = 2048 on each rank, and sends the partial sum to each rank |
| `norm` | 0 to 63 | adds the partial sums of the ranks in rank order, then the residual, and writes `res_out`. It also writes the sums of squares for the post-attention norm. |
| `router` | 64 to 79 | computes the bf16 router logits of the 64 experts of this rank, and sends them to each rank |
| `sgu` | 80 to 111 | computes the gate and up rows of the shared expert |
| `sgate` | 112 to 111 + width, one CTA for each row | computes the shared-expert gate `sigmoid(x . w_sg)` |
| `route` | all | picks the top 10 of the 512 logits and renormalizes their softmax. Each CTA routes for itself, so this stage has no hand-off. |
| `ug` | all | computes the MXFP4 gate and up projections and `silu(g) * u` of each expert that a row of the step picks |
| `down` | all | runs the MXFP4 `w2` of each picked expert and scales the result by the route weight. It adds the down rows of the shared expert times its gate, and sends the partial sum to each rank. |
| `final` | 0 to 63 | adds the partial sums of the ranks in rank order and writes `out` |

K2 quantizes the activations of the routed experts to MXFP4, as SGLang's AITER decode path does.

With `--enforce-shared-experts-fusion`, sgl-project/sglang#41899 quantizes the bf16 shared expert to MXFP4 at load
time. It adds the shared expert as routed expert 512 of `w13` and `w2`. The `fse` build of K2 runs this layout:

- Each token picks expert 512 at top-k index 10. Its route weight is the f32 sigmoid of the bf16 logit `x . w_sg`.
- The `sgu` stage does not run, and `down` adds no separate down rows for the shared expert.
- At 4 rows or more, the `ug` tasks of expert 512 run on CTAs 80 to 95 before `route`, because they do not need it.

K2 keeps a bf16 x tile of the step in LDS. At 8 rows, this tile is 131 KB of the 160 KB of LDS of a CU, so K2 takes 8
rows at most. A step of 16 rows runs `layer_block` instead of K2, after the SGLang attention block or GDN up to the
input of `o_proj` or `out_proj`. `layer_block` has the same grid and the stages of the `fse` build of K2, with these
changes:

- It keeps no x tile in LDS. The `norm` tasks write the sums of the ranks to the scratch, and each consumer builds its
  part of x from them. From 5 rows, the `norm` tasks also write one MXFP4 copy of x, which the `ug` tasks read.
- The `router` stage is on CTAs 64 to 79, `sgate` on CTAs 80 to 95, and the early `ug` tasks of expert 512 from CTA 96.
- SGLang applies the attention output gate before `o_proj`, so `layer_block` gets the gated core rows, as K2 does.

The `fse` field of `LayerBuild` selects the shared expert. With `fse`, the shared expert is expert 512, as in the
`fse` build of K2. Without `fse`, `layer_block` runs only at 16 rows, and the bf16 shared expert runs as in K2:

- CTAs 96 to 223 compute the bf16 GEMV of `gate_up_proj` in 128 tasks of 16 rows and one K quarter, as the router
  does. CTA 96 + 4 j adds the 4 parts of rows 16 j to 16 j + 15 and writes them to the scratch in bf16.
- Each `down` task computes h = silu(gate) x up in bf16, then its rows of `down_proj` from h, and adds them, times the
  bf16 shared-expert gate, to the routed output.
- The route has no slot for the shared expert, and there are no early `ug` tasks and no split `down` stage.

In a decode step of 16 rows, each GDN layer runs one split launch before `layer_block`, in place of SGLang's input
norm and GDN. The split launch is the `gdn` kind of `wide/layer.py` at 16 rows, with 256 CTAs of 256 threads:

1. The `combine` phase adds the layer input and the residual. It writes the residual and the normed rows to the
   scratch. With an MXFP4 `in_proj_qkvz`, it also writes MXFP4 rows.
2. One grid barrier follows.
3. One phase runs `in_proj_qkvz` and `in_proj_ba`, the conv and the recurrence with the gated norm. Its hand-offs are
   tagged pairs. It writes the core output, which is the input of `out_proj`. It updates the conv and SSM states in
   place, as K1 does.

The split launch has no TP exchange. `layer_block` then reads the core output and the residual of the scratch. A pad
row has a state index of 0 or less. The split launch writes no state for a pad row, and it writes a zero core row. A
verify step of 16 rows runs SGLang's GDN, as a verify step of 1 to 8 rows does.

A step of 32 rows, decode or verify, runs one wide launch for each decoder layer. A full-attention layer runs the
`attn` kind after the SGLang attention block up to the input of `o_proj`. In a verify step, a GDN layer runs the
`gdn_back` kind after the SGLang GDN up to the input of `out_proj`. In a decode step, a GDN layer runs the `gdn` kind,
which also runs the GDN front, as K1 does. A wide launch has 256 CTAs of 256 threads and runs its stages as phases with
grid barriers between them:

0. Only the `gdn` kind: `in_proj_qkvz` and `in_proj_ba` on the normed rows `x`, the conv with its state update, then
   the gated delta rule with its SSM state update and the gated norm. It reads SGLang's conv state as one dense
   `[2560, 3]` block for each slot, and the SSM state in f32 or bf16. With an MXFP4 `out_proj`, the recurrence writes
   the core rows in MXFP4.
1. `o_proj` or `out_proj` and its TP all-reduce. With an MXFP4 `out_proj`, `gdn_back` first quantizes the core rows to
   MXFP4, as SGLang does.
2. The residual add and the post-attention norm.
3. The router, the route, the routed experts and the shared expert, and the TP all-reduce. With the fused shared
   expert, the shared expert is expert 512. With SGLang's bf16 shared expert, the router GEMM also makes its gate | up
   rows, the idle waves of the route make `h = bf16(silu(g) u)`, and the CTAs with the fewest expert pieces run its
   bf16 `down_proj` in 128 units. The combine adds `bf16(bf16(down) x bf16(sigmoid))` to the routed sum rounded to
   bf16, as SGLang does before its all-reduce.
4. The residual add and the input norm of the next layer. The last layer applies the final norm instead.

The launch leaves the residual and the normed rows in its scratch, at `res` and `x`. The next layer reads `x` as its
input, so SGLang runs no input norm between two wide launches. When the next layer is a `gdn` launch with an MXFP4
`in_proj_qkvz`, the last norm also writes the MXFP4 rows of `x` for it. In a verify step, SGLang runs the input norm of
layer 0 on the embedding, and the forward copies the embedding to `res`. In a decode step, the `gdn` launch of layer 0
runs this norm on the embedding first. The logits processor gets a copy of the final `x`.

The wide router reads the router gate and the shared-expert gate as one `[513, 8192]` matrix. Without the fused
shared expert, the matrix also holds the `gate_up_proj` rows of the bf16 shared expert before the shared-expert gate:
`[1025, 8192]`. The build copies the weights into one tensor for each layer, and SGLang's weights become views of it.
Thus the build keeps no second copy.

A K1 launch has the same grid as K2. The table gives its stages in order.

| stage | CTAs | work |
| --- | --- | --- |
| `front` | 0 to 63 | adds the hidden state and the residual, and writes `res_out`. It also writes the sums of squares for the input norm. |
| `in_proj` | all, from CTA 255 down | applies the input norm to the rows, then computes the bf16 GEMV of `in_proj_qkvz` and `in_proj_ba` in 290 tasks of 16 rows |
| `gdn` | 64 and up at width 1, all at the larger widths | runs the conv update, the gates, the l2 norm of q and k, the recurrence and the gated norm. It writes the core output, which is the input of `out_proj`. |

K1 computes the recurrence in f32, also when the SSM state is bf16. A pad row has a state index of 0 or less. K1
writes no state for a pad row, and it writes a zero core row.

Since sgl-project/sglang#43839, SGLang quantizes `in_proj_qkvz` and `out_proj` of the 69 GDN layers to MXFP4 at load
time. It does this by default, and `SGLANG_ROCM_GDN_ONLINE_MXFP4=0` turns it off. Two builds run these projections:

- The `qq` build of K1 reads the MXFP4 `in_proj_qkvz`. It quantizes the normed rows to MXFP4 with RCEIL scales, as
  SGLang quantizes the input of its FP4 GEMM. `in_proj_ba` stays bf16 on the rows before the quantization, in 16 tasks
  on CTAs 0 to 15.
- The `oq` build of K2 reads the MXFP4 `out_proj`. Its `o_proj` stage quantizes the core rows to MXFP4 in the same way.

Since [sglang#46059](https://github.com/sgl-project/sglang/pull/46059), SGLang also rotates the weights of these
projections by Hadamard-32 at load time, by default. `SGLANG_ROCM_GDN_ONLINE_MXFP4_HADAMARD=0` turns the rotation off.
A rotated weight needs the same rotation of each 1 x 32 block of the activation before its MXFP4 quant. Two more
builds do this:

- The `qh` build of K1 rotates the normed rows, then quantizes them. `in_proj_ba` reads the rows before the rotation.
- The `oh` build of K2 and of `layer_block` rotates the core rows in the same way.
- The split and wide launches take the format `mxfp4_h32` of `gfx950/wide/` (`spec._wide_format`). Each combine before
  a rotated `in_proj_qkvz` writes the rotated MXFP4 rows (`h32`). A wide launch rotates the core before a rotated
  `out_proj`. The split launch leaves the core in bf16, and the `oh` build of `layer_block` rotates it.

The rotation adds in the order of `hadamard32_rotate` of [aiter#6734](https://github.com/ROCm/aiter/pull/6734), so the
rotated bf16 values are the same as AITER's, bit for bit. A block lies on 4 adjacent lanes. Stages 1, 2 and 4 run in
the lane, and stages 8 and 16 exchange values with the lanes `lane ^ 1` and `lane ^ 2`. The wide launches add in the
same order on the 32 values of one lane (`wide/stages/norm.hadamard32`), with the same f32 factor 1 / sqrt(32).

## 3. Hand-offs and guarded waits

- Stages and ranks pass values through the tagged mailboxes of `common/sync.py`. Each value has a tag from the step
  epoch and the layer. A reader waits for the current tag, so no step has to clear the scratch.
- Each peer region has two copies, and a step uses the copy of its epoch parity. Thus a rank does not overwrite a
  value that another rank still has to read.
- `layer_block` has its own peer regions after the K2 regions and the guard flags of the same peer buffer. Thus a step
  of 16 rows and a step of 1 to 8 rows never use the same bytes. Both kernels use the same guard flags.
- The TP exchange of the wide launches is after the `layer_block` regions, and it uses the same guard flags. A line
  flag holds a tag from the step epoch and the layer, so no step has to clear it.
- A wide launch also has grid barriers between its phases. Each barrier counts CTA arrivals in one of three slots of
  its own sync buffer. A launch zeroes the slot of the next launch, so the buffer starts zeroed once, at the build.
  All 256 CTAs must be resident at the same time.
- K1 has no hand-off between ranks. Its stages use the same mailboxes, and each K1 wait is on a CTA of the same GPU.
- A split launch has no hand-off between ranks either. Its grid barrier counts CTA arrivals in one of three slots of
  its own sync buffer. A launch zeroes the slot of the next launch, so the buffer starts zeroed once, at the build.
  All 256 CTAs must be resident at the same time.
- `common/guard.py` gives each wait a deadline of half of `--watchdog-timeout`, at most 60 s.
- A wait that passes its deadline sets a sticky error word and flags each peer rank. Then it stops the launch and the
  server process. A wait on another rank sees the flag and stops that rank too. No token of that step goes to a client.
- The fault tests set `SGLANG_AMD_MONO_FAULT_INJECT` to stall one wait.

## 4. Weights

K2 reads these SGLang weights in place at each launch:

- `o_proj` or `out_proj`, the post-attention norm, the router and the shared-expert gate, in bf16
- the `gate_up_proj` and `down_proj` of the shared expert, in bf16
- the MXFP4 `w13` and `w2` of the routed experts in AITER's shuffled layout, with their e8m0 scales. `gfx950/layout.py`
  has the addresses of their tiles.

With `fse`, the shared expert is expert 512 of `w13` and `w2`, and K2 reads no bf16 weights of the shared expert.
With `oq`, K2 reads the MXFP4 `out_proj` and its e8m0 scales in the shuffled layout of SGLang's FP4 GEMM.
`layer_block` reads the same weights as K2 of the same `fse` state.

K1 reads these SGLang weights in place at each launch:

- the input norm, `in_proj_qkvz`, `in_proj_ba`, the conv weights, `dt_bias` and the gated norm, in bf16
- `A_log`, in f32

With `qq`, K1 reads the MXFP4 `in_proj_qkvz` and its e8m0 scales in the same layout as `oq`.

K1 also updates the bf16 conv state and the f32 or bf16 SSM state of each request in place. The split launch reads
the same weights as K1 and updates the same states.

The launches make no weight copies. Each rank allocates one peer buffer. It also allocates one K1 scratch buffer and one
K2 scratch buffer for each width. With the split launch, it also allocates its scratch, its sync buffer and its core
output.

## 5. Host side and SGLang integration

`spec.py` accepts only gfx950, TP 8, widths 1 to 8 and 16, bf16, the `aiter` attention backend, and `--moe-runner-backend`
`auto` or `aiter`. Its `features` set has only `SPECULATIVE_DECODING`. Thus SGLang refuses the other features of its
default list, for example expert parallelism and DP attention. With speculative decoding, the spec needs one chain of
draft tokens for each request. It refuses `--speculative-eagle-topk` values other than 1. It also refuses
`--speculative-num-draft-tokens` values other than `--speculative-num-steps` + 1. The spec gives a reason for each
unsupported setting. If there is a reason, the server stops at startup with an error that lists each reason.

The spec also refuses these GDN settings, because K1 cannot run them:

- `--enable-linear-replayssm` without speculative decoding, because ReplaySSM defers the state update that K1 makes
  in place
- an SSM state that is not f32 or bf16, or a conv state that is not bf16
- an `in_proj_qkvz` or `out_proj` that is neither bf16 nor MXFP4
- an MXFP4 `in_proj_qkvz` or `out_proj` whose quant method is not `AiterMxfp4OnlineLinearMethod` in a known state.
  The known states are those of SGLang before [sglang#46059](https://github.com/sgl-project/sglang/pull/46059), and
  those of [sglang#46059](https://github.com/sgl-project/sglang/pull/46059) at `7397386194` with and without the
  rotation. A new flag of the quant method gives a refusal, because the kernels do not know its numbers.
- other GDN weights that are not bf16, or an `A_log` that is not f32
- a conv with a bias or without SiLU
- a gated norm over less than a full head, without SiLU, or after the gate

The spec accepts a layer with a bf16 shared expert, or with a fused shared expert and 513 routed experts. It refuses a
layer with neither.

On each rank, `_build` makes two K1 launches for each CUDA graph width of 1 to 8 and each `in_proj_qkvz` format of
the model: bf16, MXFP4 or rotated MXFP4. One K1 launch is for layer 0, which has no residual input. The other K1
launch is for the other GDN layers. `_build` also makes one K2 launch for each width of 1 to 8, each shared-expert
layout and each `o_proj` or `out_proj` format of the model. It makes one `layer_block` launch for the width 16, each
shared-expert layout and each `o_proj` or `out_proj` format. Without speculative decoding, `_build` also makes the
split launches, with and without the fused shared expert: one for layer 0 and one for the other GDN layers, for each
`in_proj_qkvz` format, with 16 in the widths. It compiles them all before the first step. With the MXFP4 projections, K2 and
`layer_block` run `oq` on the GDN layers, with `oh` when SGLang rotates them, and the bf16 build on the
full-attention layers. Each layer runs the launch of its own format. With the fused shared expert, `_build` also
makes `layer_block` launches in place of the K2 launches at the widths of `LAYER_WIDTHS`: at 1 and 4 rows, the `ug`
tasks of `layer_block` (32 columns, K2 16) give its busiest CTA more work than K2. With the bf16 shared expert, it
makes them at the widths of `LAYER_WIDTHS_F0`: `TestQwen38MoeD2::test_time_no_fse` gives `layer_block` 4 to 5% less
time than K2 at 3, 6 and 8 rows, within 2% at 1, 2, 5 and 7 rows, and 5 to 7% more at 4 rows.
When each layer has the same shared-expert layout, and the input, post-attention and final norms have one eps, `_build`
also makes the wide launches of the width 32. With speculative decoding, it makes one `attn` build and one `gdn_back`
build for the `out_proj` format. Without speculative decoding, it makes the `gdn` builds of the first layer, of a GDN
layer before a GDN layer and of a GDN layer before a full-attention layer. It also makes the `attn` builds of a
full-attention layer before a GDN layer and of the last layer. Otherwise a step of 32 rows runs SGLang's forward.
The log shows "Qwen3.8 monokernel: N K1, M K2, L layer_block, S split and W wide launches (widths [...], decode) in T
s". With speculative decoding, `_build` makes no K1 launch and no split launch, and the log shows "verify" instead of
"decode". In the NEXTN test,
each request has 4 rows, so the widths are 4, 8 and 16.

SGLang uses only the CUDA graph key of a step to choose between the monokernel and SGLang's forward. The key gives the
width, which is the number of requests times the rows of each request. Thus each rank makes the same choice, and a
CUDA graph can replay it. A step with input embeddings or auxiliary hidden states runs SGLang's forward.

The folder needs no SGLang changes. Start the server with `--monokernel-backend amd`. After sgl-project/sglang#45389,
the flag is `--enable-amd-monokernel`.

## 6. Correctness checks

The unit tests run on CPU. Section 1 gives what they check.

The kernel tests run K1 on 1 GPU, and K2, `layer_block`, the split launch and the wide launches on 8 GPUs, with random
weights:

- The MXFP4 quant of the activation in K1, K2 and `layer_block` gives the dequantized values of AITER's
  `per_1x32_f4_quant_hip`, bit for bit, with and without `hadamard_rotate`. The rotation alone gives the bf16 values of
  AITER's order, bit for bit. Each input has an outlier in every third block and a block of zeros.
- Each build key compiles, with the plain and the rotated MXFP4 projections.
- The outputs of a row do not change with the other rows or with the width. At 16 rows, the outputs of a row do not
  change with the other rows or with the row of the probe.
- At 16 rows, with and without `fse`, the outputs of `layer_block` agree with those of two 8-row K2 launches of the
  same `fse` state on the same rows: a cosine of at least 0.9999 for `res_out` and at least 0.99 for `out`.
- A CUDA graph of widths 8, 16, 16, 1, 3, 8, 16, 2 and 5 replays bit for bit on one peer buffer. The 16-row steps
  change between `layer_block` with and without `fse`.
- A stalled wait on rank 3 stops each rank, in K2 at 1 row and in `layer_block` at 16 rows, with and without `fse`. A
  stalled K1 wait sets its deadline error word, and the launch returns.
- K1 writes a zero core row and no state for a pad row.
- With a bf16 SSM state, K1 computes in f32 on the widened state. Its core and conv state are the same as those of the
  f32 build, bit for bit.
- `check_wide.py` runs two decode steps of two split launches at 16 rows, with pad rows. The core, the residual, and
  the conv and SSM state rows agree with those of K1 on two 8-row chunks of the same input: a relative error of at
  most 1e-2. The pad rows get a zero core, and the other state slots do not change. Each step has new input rows. A
  stalled split launch on rank 3 sets its deadline error word, and its flag reaches each rank.
- `check_wide32.py` runs one step of three wide launches (`gdn_back`, `attn`, `gdn_back`) at 17 and 32 rows, with a
  bf16 and an MXFP4 `out_proj`, with the fused and with the bf16 shared expert. It compares each launch with float64 references that round as SGLang does
  (`wide_reference.py`): the MoE input rows, the routes, the route weights, the residual and the normed rows. The
  relative error must be at most 0.01 (0.02 for the MXFP4 MoE input rows). A stalled wait on rank 3 in `gdn_back` at
  32 rows sets its deadline error word, and its flag reaches each rank.
- `check_wide32.py` also runs one decode step of two `gdn` launches at 32 rows: layer 0, then a GDN layer that reads the
  MXFP4 rows of the first launch. It runs bf16 projections with an f32 state, and MXFP4 projections with a bf16
  state (with the fused and with the bf16 shared expert), with 3 pad rows. It compares each launch with K1 on 8-row chunks of the same input rows and state: the core,
  and the conv and SSM state rows. The relative error must be at most 0.01 (0.02 for the MXFP4 core). The other state
  slots must not change. Then it compares the tail of each launch as above.
- The port test compares K1 and K2 with the kernels of sgl-project/sglang#43516, bit for bit. It runs only where those
  kernels are installed. It compares the `fse` build of K2 at 1, 4 and 8 rows. It also compares the `qq` and `oq`
  builds.

Check mode needs `SGLANG_AMD_MONO_CHECK=1` and runs only in eager mode. It runs SGLang's own layer code next to each
K2 launch, on the same input. On the rows that K2 and SGLang route to the same experts, `k2.out.cosine` must be at
least 0.99, the value in `spec.NUMERICS`. With `fse`, SGLang puts the shared expert after its top-k, and check mode
does not compare that slot. Next to each K1 launch, check mode runs SGLang's input norm and GDN on the
same input and state rows. Then it restores the state rows for K1. It compares the core output, the residual, and the
conv and SSM state rows. `k1.core.cosine`, `k1.conv.cosine` and `k1.state.cosine` must be at least 0.9999. Check mode
compares a split launch as it compares K1, and the log names it `k1`.
Next to each wide launch, check mode runs SGLang's tail on the same input, then SGLang's next norm on its output. It
compares the normed rows `x` and the residual. On the rows that the wide launch and SGLang route to the same experts,
`wide.out.cosine` must be at least 0.99. Before a `gdn` launch, check mode runs SGLang's GDN on the launch's input rows
and state rows, then restores the state rows. On layer 0, SGLang's input norm makes the input rows from the embedding.
On the other layers, the input rows are the rows `x` that the launch before normed: that launch norms the unrounded
residual sum, as SGLang does, and stores only the bf16 sum. The tail reference starts from that core. Check mode
also compares the conv and SSM state rows: `wide.conv.cosine` and `wide.state.cosine` must be at least 0.9999.

The e2e test runs K1 and K2 on decode steps of width 1 to 8. The decode server has no fused shared expert, and its
steps of 16 rows run the split launch and `layer_block` with the bf16 shared expert. Its build log must show 2 split
launches, and it measures the KL divergence of decode against prefill at 12 and 16 rows. It also runs GSM8K, measures the KL
divergence of decode against prefill, runs check mode, and injects a fault on one rank. Check mode must log K1 and K2
checks at 1, 3 and 8 rows, and `layer_block` checks at 16 rows. The e2e servers keep the MXFP4 projections and SGLang's default rotation, so K1 runs `qq`
and K2 runs `oq`, with `qh` and `oh` on an SGLang with
[sglang#46059](https://github.com/sgl-project/sglang/pull/46059). The first
check-mode test needs the SGLang log line "Online MXFP4 GDN in_proj_qkvz,out_proj: N" with N of at least 1. A second
check-mode test runs with `--enforce-shared-experts-fusion`. It also needs the SGLang log line "Quantizing the BF16
shared expert to MXFP4 while loading", because SGLang only warns when it does not fuse the shared expert. Both tests
also send 16 requests, and check mode must log a split launch check and a `layer_block` check at 16 rows. The checks at
3 and 8 rows also run `layer_block`. Both tests also send 32 requests with
`--max-running-requests 32`, and check mode must log a `wide` check at 32 rows. These servers have no speculative
decoding, so their steps of 32 rows run the `gdn` kind. Their build logs must show 2 split launches and 5 wide
launches. Check mode compares
`layer_block` as it compares K2, and the log names it `k2`. `TestMonokernelDecodeFse` starts the decode server with
`--enforce-shared-experts-fusion` and its CUDA graphs. Its build log must show 2 split launches. It measures the KL
divergence of decode against prefill at 12 rows (graph 16 with 4 pad rows) and at 16 rows. `TestMonokernelVerify`
runs GSM8K at 8 concurrent requests on a NEXTN server with the fused shared expert. Its verify steps have 4 to 32 rows.
K2 serves the steps of 4 rows, `layer_block` the steps of 8 and 16 rows, and the wide launches the steps of 32 rows.

## 7. Limitations

K1, K2, `layer_block`, the split launch and the wide launches run only with:

- the checkpoint `amd/Qwen3.8-2.4T-A95B-Quark-MXFP4`
- TP 8 on gfx950
- decode and NEXTN verify steps of width 1 to 8, 16 and 32. The split launch
  runs only in decode steps of width 16.
- one chain of draft tokens for each request, with `--speculative-eagle-topk 1`
- an f32 or bf16 SSM state and a bf16 conv state
- `--enable-linear-replayssm` only with speculative decoding
- the `aiter` attention backend
