"""The DeepSeek-V4-Pro servers the serving tests launch: MI355X, TP8, with DSpark
(verify steps of 7 rows a request), as InferenceX's agentic recipe serves it
(``dsv4-fp4-mi355x-sglang-agentic-mtp``)."""

import os

# By itself the recipe names no draft checkpoint, as InferenceX's does not: SGLang
# finds the DSpark draft with the target's checkpoint, which
# deepseek-ai/DeepSeek-V4-Pro-0813 bundles
MODEL = os.environ.get("DEEPSEEK_V4_PRO_MODEL_PATH", "deepseek-ai/DeepSeek-V4-Pro-0813")
# A target without the draft is served with the draft of another checkpoint, named
# here: the CI's nodes hold deepseek-ai/DeepSeek-V4-Pro for the target and
# deepseek-ai/DeepSeek-V4-Pro-DSpark, which bundles the draft. Unset or empty, no
# draft is named; where the target's checkpoint has none either, SGLang refuses the
# server as it reads its arguments, and says so
DRAFT = os.environ.get("DEEPSEEK_V4_PRO_DSPARK_MODEL_PATH") or None
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_ROCM700A": "0",
    # aiter's MoE with MXFP8 activations at every row count (A8W4): the kernels' numerics
    "AITER_BF16_FP8_MOE_BOUND": "0",
    # the unified FP8 KV cache and the attention's weight layouts
    "SGLANG_HACK_FLASHMLA_BACKEND": "unified_kv_triton",
    "SGLANG_DSV4_UNIFIED_KV_FP8": "1",
    "SGLANG_OPT_FP8_WO_A_FUSED_INVROPE": "1",
    # the recipe's GEMMs and the CSA indexer's row groups, as it is served
    "SGLANG_OPT_USE_AITER_BATCHED_GEMM": "1",
    "SGLANG_HIP_DSV4_C4_INDEXER_ROWGROUP": "1",
    "SGLANG_ENABLE_UNIFIED_RADIX_TREE": "1",
    "SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS": "1",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "HSA_NO_SCRATCH_RECLAIM": "0",
    "GPU_MAX_HW_QUEUES": "2",
}
COMMON = [
    "--trust-remote-code",
    "--tp",
    "8",
    "--attention-backend",
    "dsv4",
    "--enable-deepseek-v4-fp4-indexer",
    "--page-size",
    "256",
    "--swa-full-tokens-ratio",
    "0.1",
    "--kv-cache-dtype",
    "fp8_e4m3",
    # the shared expert as expert 384 of the MXFP4 experts: 7 picks a row
    "--enforce-shared-experts-fusion",
    "--chunked-prefill-size",
    "16384",
    "--mem-fraction-static",
    "0.86",
    "--cuda-graph-backend-prefill",
    "breakable",
    # DSpark: verify steps of 7 rows a request (a block of 6 drafts and the anchor)
    "--speculative-algorithm",
    "DSPARK",
    # the checkpoint with the draft, where one is named
    *(["--speculative-draft-model-path", DRAFT] if DRAFT else []),
    "--speculative-dspark-block-size",
    "6",
    "--speculative-num-steps",
    "1",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "7",
]
# no --enable-amd-monokernel, so a test can launch the normal path too.
# One request a step runs the monokernels (7 rows, the one width); a step of two or
# more requests is past it and runs SGLang's own path
ARGS = COMMON + [
    "--cuda-graph-max-bs-decode",
    "8",
    "--max-running-requests",
    "8",
]
# one request at a time (the monokernels' step), a second one stepping past it
SINGLE_ARGS = COMMON + [
    "--cuda-graph-max-bs-decode",
    "2",
    "--max-running-requests",
    "2",
]
