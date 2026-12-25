# SPDX-License-Identifier: Apache-2.0
"""Compile-time geometry and scratch (mailbox) layout of the Qwen3.8-Flash-Next
launch, kept free of FlyDSL so it is testable without a GPU.

A launch serves R requests x L verify tokens = S rows (S <= 32). Every activation
mailbox is row-major [S][n], row t = request t // L, draft step t % L."""

import dataclasses
import functools

from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, padded

from .config import (
    FP8_BLOCK,
    GDN_HV,
    GDN_QKVZ,
    HC,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MAX_R,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
)

assert (BLOCKS, THREADS, WAVES) == (256, 512, 8)  # one CTA per MI355X CU, co-resident
MOE_PAIR = TOPK + 1  # (row, expert) pairs per row: top-10 routed + the shared expert

# hyper-connection mix
MIX_KSPLIT = 10  # down GEMV split-K across CTAs (1024-wide K slices)
MIX_DOWN_RG = HC_LOWRANK // 16 + 1  # 20 row tiles + the combine-gate tile
MIX_DOWN_TASKS = MIX_DOWN_RG * MIX_KSPLIT  # 210
MIX_UP_TASKS = HIDDEN // 16  # 160 (each covers 16 outputs x 4 branches)
# sum-of-squares partials per (token, branch) published with a residual stream (one
# per 16-row group)
NPART = HIDDEN // 16

# GDN
IP_ROWS = GDN_QKVZ + 2 * GDN_HV  # 16480: [q k v | z | b | a]
IP_RG_MAIN = GDN_QKVZ // 16  # 1024 = 4 per CTA; b/a use separate weights
MAX_CORE_SPLIT = 8  # the scratch's bound on core_split


def core_split(T):
    """V-row splits per value head of the GDN core: 4 for every T (8 would need 384
    CTAs)."""
    return 4


def core_geom(split):
    """(V rows per task, tasks, threads per V row, K elements per thread, xor offsets
    of a row reduce) of the GDN core at ``split``."""
    rows = 128 // split
    rpt = 512 // rows
    kpt = 128 // rpt  # state words per thread
    red_offs = tuple(rpt >> k for k in range(1, rpt.bit_length()))
    return rows, GDN_HV * split, rpt, kpt, red_offs


OUT_RG = HIDDEN // 16  # 160

# MoE
SHARED_EXPERT = N_EXPERTS  # index of the shared expert in the stacked arrays
ROUTER_ROWS = N_EXPERTS + 16  # 512 routed logits + shared gate + 15 zero rows
ROUTER_RG = ROUTER_ROWS // 16  # 33
# MXFP4 experts in SGLang's AITER layout. get_moe_weight_sizes(is_aiter_moe) pads the
# intermediate dim to the AITER alignment (w2 row 320 -> 384 bytes): FusedMoE w13
# [513, 2 * 768, 1280] (gate rows 0..639, zero rows to 767, up rows 768..1407, zero
# rows to 1535), w2 [513, 2560, 384] (K 640..767 zero); process_weights_after_loading
# applies shuffle_weight(w, (16, 16)) and e8m0_shuffles the scales over the flattened
# [E * rows, groups] (groups padded to 8). The kernel reads only the real rows / K
# (gate tiles 0..39, up tiles 48..87, down K chunks 0..4).
MOE_INTER_PAD = 768
# MXFP4 gate/up tasks per expert (40): gate tile n + up tile n + UP_TILE0
GU_PAIRS = MOE_INTER // 16
UP_TILE0 = MOE_INTER_PAD // 16  # 48: first up row tile of w13
DN_RG = HIDDEN // 16  # 160
GU_BYTES = 2 * MOE_INTER_PAD * HIDDEN // 2  # fp4 bytes per expert (w13)
GU_SGROUPS = HIDDEN // 32  # 80
GU_SBYTES = 2 * MOE_INTER_PAD * GU_SGROUPS
DN_BYTES = HIDDEN * MOE_INTER_PAD // 2  # w2: 384-byte rows
DN_SGROUPS = (MOE_INTER_PAD // 32 + 7) // 8 * 8  # 24
DN_SBYTES = HIDDEN * DN_SGROUPS

# Native block-FP8 weights use the same (16, 16) shuffle but have no padding at
# TP1. Scales are contiguous fp32 [expert, N/128, K/128], with gate then up.
FP8_GU_BYTES = 2 * MOE_INTER * HIDDEN
FP8_DN_BYTES = HIDDEN * MOE_INTER
FP8_GU_SCALE = (2 * MOE_INTER // FP8_BLOCK, HIDDEN // FP8_BLOCK)
FP8_DN_SCALE = (HIDDEN // FP8_BLOCK, MOE_INTER // FP8_BLOCK)


def max_slots(T):
    """Union of routed experts of T tokens + the shared expert."""
    return min(TOPK * T, N_EXPERTS) + 1


def max_groups(T, sg):
    """MoE down K-groups of ``sg`` expert slots (partials summed by the combine)."""
    return (max_slots(T) + sg - 1) // sg


def kphases(T):
    """K phases of the K=2560 activation GEMMs: [T][2560] bf16 rows fit the LDS for
    T <= 16; above, the CTA stages the activation in two K halves (accumulators of
    all its row tiles kept across the halves)."""
    return 1 if T <= 16 else 2


def gu_kphases(T):
    """K halves of the MoE gate/up: the staged [T][2560] bf16 rows + the route tables
    fit the LDS for T <= 28; above, a CTA stages one K half and publishes f32 gate/up
    partials (summed by the down staging)."""
    return 1 if T <= 28 else 2


def dn_sg(T):
    """Expert slots per MoE down K-group: the staged [T][SG * 640] bf16 mid of a
    group must fit the LDS."""
    return 4 if T <= 28 else 3


# QSA (full attention) layer
# [q | gate per head | k | v | index q (4 x 128) + index k (128)]
QP_ROWS = 24 * 512 + 512 + 512 + 640
QP_RG = QP_ROWS // 16  # 872
QP_K_OFF = 24 * 512
QP_V_OFF = QP_K_OFF + 512
QP_IDX_OFF = QP_V_OFF + 512
# top-512 selection: an exact top-512 per segment (16 blocks a thread), then a merge
SEG_BLOCKS = 8192
NSEG_MAX = 9
MAX_BLOCKS = SEG_BLOCKS * NSEG_MAX  # 73728 compressed blocks
MAX_CTX = MAX_BLOCKS * 4  # 294912 >= max_position_embeddings (262144) + verify tokens
ATT_CHUNK = 64  # tokens per attention split
ATT_CHUNKS = 2048 // ATT_CHUNK + 1  # 32 block chunks + 1 tail chunk
ATT_TASKS = ATT_CHUNKS  # per token; one task covers both kv heads
# the block chunks (stage qsa_attn); the tail chunk runs in qsa_tail
ATT_BLK_TASKS = ATT_CHUNKS - 1
PART_STRIDE = 24 * 256 + 2 * 24  # per task: o[24][256], m[24], l[24]
MERGE_TASKS = 24  # one per (token, head)
PREP_Q_TASKS = 24  # CTAs [0, 24): one attention q head each (all tokens)
PREP_K_CTA = 24  # CTAs 24, 25: k head (norm+rope) + v -> KV cache
# CTAs [26, 26 + R): index q + index k ring / compress of request r (its tokens, in
# order)
PREP_IDX_CTA0 = 26


# Stage placement: task k of a placed stage runs on CTA (base + k) % 256, so the CTAs
# a stage leaves idle issue the next stage's weights while it runs (every CTA still
# walks the stages in order: deadlock-free, outputs unchanged).
MIXA_BASE = DN_RG  # mix-a down past the MoE combine's CTAs [0, 160)
# branch-aligned mixer K split: one K slice per HC branch (84 down tasks), and a
# placement shift so the down tasks end where the previous stage's CTAs start (both
# mixers follow a 160-CTA stage: the MoE combine, out_proj) and the up tasks run on
# exactly those CTAs. The gate tile publishes rstd [T][4] in the injp slice
# MIX_RSTD_SLICE, past the branch split's 4 slices.
# a K slice is one branch's HIDDEN inputs: rstd per (row, branch)
MIX_BRANCH_KSPLIT = HC
assert HC_DIM // MIX_BRANCH_KSPLIT == HIDDEN
MIX_BRANCH_DOWN_TASKS = MIX_DOWN_RG * MIX_BRANCH_KSPLIT  # 84
assert OUT_RG == DN_RG
MIX_SHIFT = (BLOCKS - DN_RG - MIX_BRANCH_DOWN_TASKS) % BLOCKS  # 12
MIX_RSTD_SLICE = MIX_KSPLIT - 1
assert MIX_BRANCH_KSPLIT <= MIX_RSTD_SLICE


def mix_down_tasks(branch):
    """Down tasks of a mix (branch: the branch-aligned K split)."""
    return MIX_BRANCH_DOWN_TASKS if branch else MIX_DOWN_TASKS


def mix_shift(branch):
    """Placement shift of a mix's down tasks past its base."""
    return MIX_SHIFT if branch else 0


def op_base(kind, T):
    """out_proj / o_proj base: past the GDN core's CTAs [0, C_TASKS) (192) for T > 4
    (at T = 4, CTA 0 measured faster), or past the QSA merge's last round."""
    if kind == "gdn":
        return GDN_HV * core_split(T) if T > 4 else 0
    return (T * MERGE_TASKS) % 256


def mixm_base(kind, T):
    """mix-m down base: past out_proj."""
    return (op_base(kind, T) + OUT_RG) % 256


def router_base(kind, T, branch):
    """router base: past the mix-m up tasks (branch: the branch-aligned K split's
    shifted down tasks)."""
    down = mix_shift(branch) + mix_down_tasks(branch)
    return (mixm_base(kind, T) + down + MIX_UP_TASKS) % 256


# QSA prep tasks start at CTA PREP_BASE (past the CTAs [0, 104) with a 4th qsa_proj
# tile: 872 = 3 x 256 + 104), the index scores right after them
PREP_BASE = QP_RG % 256
SCORES_BASE = PREP_BASE + PREP_IDX_CTA0 + MAX_R


def sel2_cta0(T):
    """CTAs [256 - T, 256): merge of the segment top-512s of row t (long contexts)."""
    return 256 - T


def _tail_ctas(base, T):
    return {(base + t) % 256 for t in range(T)}


def scores_ctas(R):
    """CTAs of the index scores at an ~8k context: 2048 + 1 compressed blocks -> 129 tiles of 16 per request,
    8 tiles per CTA (the 129th, the newest block, gates the select of the request's last rows). Longer contexts
    use more CTAs and can reach the tail's; that costs only the tail, which runs after the scores (stage order)."""
    return (R * (2048 // 16 + 1) + 7) // 8


def tail_base(R, T):
    """QSA attention tail chunk of row t on CTA tail_base + t (stage qsa_tail): past the index scores' CTAs, or,
    if that reaches the select CTAs, just below the prep CTAs. Placement only: the tail polls prep outputs
    alone, so any CTA range is deadlock-free."""
    base = (SCORES_BASE + scores_ctas(R)) % 256
    if _tail_ctas(base, T) & set(range(sel2_cta0(T), 256)):
        base = PREP_BASE - T
    return base


def _check_tail_base():
    for R in range(1, 9):
        for L in range(1, 32 // R + 1):
            T = R * L
            tail = _tail_ctas(tail_base(R, T), T)
            prep = {(PREP_BASE + k) % 256 for k in range(PREP_IDX_CTA0 + R)}
            scores = {(SCORES_BASE + k) % 256 for k in range(scores_ctas(R))}
            sel = set(range(sel2_cta0(T), 256))
            assert not tail & (prep | scores | sel), (R, L)


_check_tail_base()


# QSA index-chain hoist: qsa_proj runs its task n on tile (n + k0) % QP_RG, k0 = the
# first KV tile (QP_K_OFF / 16), so round 0 (tasks [0, 256)) holds the KV and the
# index tiles. The index chain (index scores with the inline index prep, select,
# merge-select) runs on the contiguous "chain" CTAs [sbase, 256) right after their
# round-0 tile: the scores on [sbase, 256 - T), select from CTA 255 down (as before).
# The tiles past round 0 go to the CTAs [0, sbase) only (tile 256 + m on CTA
# m % sbase), after the chain in program order. Enabled only with the inline index
# prep and when those rounds are no more than the plain order's.
@dataclasses.dataclass(frozen=True)
class QsaHoist:
    sbase: int  # first chain CTA: index scores base, and the index-key stores' base
    k0: int  # tile of task 0
    nti: int  # rounds past round 0 (tiles of the CTAs [0, sbase) after the chain)
    tail: int  # QSA attention tail chunk of row t on CTA tail + t


def qsa_inline(T: int) -> bool:
    """Whether T rows fit the index prep inlined into the index scores (every scores CTA
    normalizes / ropes the index q rows itself and compresses the groups completed
    inside the batch; the ring / rope-position / compressed-key stores run in
    stage_qsa_prep's "writes" part after the attention). The kernel inlines it only
    with the index-chain hoist (qsa_hoist), which requires it."""
    return T <= 8


@functools.cache
def qsa_hoist(R: int, L: int):
    """The QsaHoist geometry of R requests x L rows, or None (plain qsa_proj order).
    Only with the inline index prep, so the chain has no index-prep stage."""
    T = R * L
    if not qsa_inline(T):
        return None
    sbase = BLOCKS - T - scores_ctas(R)
    extra = QP_RG - BLOCKS
    nti_plain = (QP_RG + BLOCKS - 1) // BLOCKS - 1
    if sbase < T + PREP_IDX_CTA0 or extra <= 0:
        return None
    nti = (extra + sbase - 1) // sbase
    if nti > nti_plain:
        return None
    prep = set(range(PREP_BASE, PREP_BASE + PREP_IDX_CTA0))
    tail = sbase - T
    if {(tail + t) % BLOCKS for t in range(T)} & prep:
        tail = (PREP_BASE - T) % BLOCKS
    assert all(0 <= (tail + t) % BLOCKS < sbase for t in range(T)), (R, L)
    return QsaHoist(sbase=sbase, k0=QP_K_OFF // 16, nti=nti, tail=tail)


def _check_qsa_hoist():
    """Replays the kernel's hoisted qsa_proj tile mapping (stage_qsa_proj "r0" / "r123":
    the clamp to the last tile and the last round's live mask included): round 0 holds
    every KV and index tile, and the two parts compute every tile exactly once."""
    extra = QP_RG - BLOCKS
    for R in range(1, 9):
        for L in range(1, 32 // R + 1):
            h = qsa_hoist(R, L)
            if h is None:
                continue
            r0 = [(bid + h.k0) % QP_RG for bid in range(BLOCKS)]
            assert set(range(QP_K_OFF // 16, QP_RG)) <= set(r0), (R, L)
            later = [
                (BLOCKS + min(bid + i * h.sbase, extra - 1) + h.k0) % QP_RG
                for bid in range(h.sbase)
                for i in range(h.nti)
                if extra % h.sbase == 0 or i + 1 < h.nti or bid + i * h.sbase < extra
            ]
            assert sorted(r0 + later) == list(range(QP_RG)), (R, L)


_check_qsa_hoist()


SEL_STRIDE = 1026  # pairs per token: (block, loc) as 2 pairs each, count at pair 1024


def cnew_slots(L):
    """Compressed blocks completed inside one request's L verify tokens."""
    return L // 4 + 2


# per-layer pointer table slots
P_HCA_NORM, P_HCA_DOWN, P_HCA_UP, P_HCA_INJ = 0, 1, 2, 3
P_IP, P_CONV_W, P_NEG_A, P_DT_BIAS, P_NORM_W, P_OUT = 4, 5, 6, 7, 8, 9
P_CONV_STATE, P_SSM_STATE = 10, 11
P_HCM_NORM, P_HCM_DOWN, P_HCM_UP, P_HCM_INJ = 12, 13, 14, 15
P_ROUTER, P_GU, P_GU_S, P_DN, P_DN_S = 16, 17, 18, 19, 20
# QSA reuses P_IP (fused q/k/v/index projection) and P_OUT (o_proj)
P_QNORM, P_KNORM, P_IQNORM, P_IKNORM = 5, 6, 7, 8
P_KBUF, P_VBUF, P_RING, P_COMP = 10, 11, 21, 22
P_BA = 23  # GDN: row-major [b (48) ; a (48)] x HIDDEN bf16
# PLE (layer 1 only): fused into the start of the launch whose first layer carries it
P_PLE_W, P_PLE_NK, P_PLE_NQ, P_PLE_NC, P_PLE_CW, P_PLE_STATE = 24, 25, 26, 27, 28, 29
# GDN verify scratch: per-draft-step SSM states / conv windows (batch row 0)
P_ISSM, P_ICONV = 30, 31
# PLE verify scratch: per-draft-step short-conv windows (GDN rows leave P_RING free)
P_PLE_ISTATE = 21
PLE_ROWS = HC_DIM + HIDDEN  # [key_proj (10240) ; value_proj (2560)]
PLE_RG = PLE_ROWS // 16  # 800
PLE_STATE_LEN = 9
PLE_STATE_SLOT_BYTES = HC_DIM * PLE_STATE_LEN * 2
PLE_CH_PER_CTA = HC_DIM // 256  # 40
PLE_PARTS = HIDDEN // PLE_CH_PER_CTA  # 64 ple_h producers per branch
N_PTR = 40
# FP8 projections: F32 per-output-channel weight scales
P_IP_S, P_OUT_S, P_BA_S = 32, 33, 34
# QSA: SGLang keeps qkv_proj and indexer.index_qk_proj as separate params (rows
# [0, 832 * 16) / the rest of QP)
P_IP2, P_IP2_S = 35, 36
# QSA: nonzero in the one QSA layer of a step that stores the RoPE positions (rings <= L + 2; README, 2.)
P_RP_STORE = 37
QP_RG_QKV = (24 * 512 + 512 + 512) // 16  # 832
BA_ROWS = 128  # SGLang pads in_proj_ba (96 rows) to 128 for AITER's CK GEMM
# global row (index n_layers of the table)
G_POS, G_LOC, G_REQ, G_SEQ = 0, 1, 2, 3
G_RTT, G_COS, G_ROPEPOS, G_MAMBA_MAP = 4, 5, 6, 7
G_PLE_EMB = 9  # (slot 8 is unused)
G_FIN_OUT = 10  # final mixer output x [T, HIDDEN] bf16 (final_mix launches)
G_HIN_SSQ, G_HOUT_SSQ = 11, 12  # f32 [T, 4, NPART] sum-of-squares of h_in / h_out
G_INPUT_IDS, G_EMBED_W = 13, 14
G_NGRAM_W, G_NGRAM_SCALE, G_NGRAM_CTX, G_NGRAM_META = 15, 16, 17, 18
# int64 [T, 2] per-draft-step n-gram history (batch row 0 of intermediate_context)
G_NGRAM_ICTX = 19
# MTP draft launches (first_src "mtp"): input fusion of the draft model
# bf16 [T, HC_DIM] target (or previous draft step) hyper-connection hidden states
G_MTP_HIN = 20
# pre_fc_norm_embedding [HIDDEN], pre_fc_norm_hidden [HC_DIM] (bf16)
G_MTP_PE, G_MTP_PH = 21, 22
G_MTP_FCE, G_MTP_FCH = 23, 24  # packed bf16 fc_embedding / fc_hidden [HIDDEN, HIDDEN]
# SGLang's shared draft selection: logical token indices and captured sequence
# length, indexed by request pool slot, plus the per-request bonus-inclusive accept count.
G_MTP_INDICES, G_MTP_CAPTURED_LEN, G_MTP_ACCEPT = 25, 26, 27
MTP_INDEX_WIDTH = (
    ATT_CHUNKS - 1
) * ATT_CHUNK + 3  # selected blocks and uncompressed tail
NGRAM_HEADS, NGRAM_DIM, HEADS_PER_NGRAM = 16, 160, 8
PRELUDE_CTA0 = 224  # CTAs [224, 224 + T): PLE n-gram rows of verify row t
CONV_SLOT_BYTES = 10240 * 3 * 2  # bf16 [10240, 3] per mamba slot
SSM_SLOT_BYTES = 48 * 128 * 128 * 4  # f32 [48, 128, 128] per mamba slot
SSM_STEP_WORDS = 48 * 128 * 128
LAUNCH_SLOTS = 64  # tag = step * LAUNCH_SLOTS + launch_id + 1


def scratch_layout(n_layers: int, T: int, R: int = 1):
    """Byte offsets of every tagged-pair mailbox, one region per (layer, stage), and
    the total size. T = rows, R = requests."""
    regions = {}
    off = 0

    def add(name, pairs):
        nonlocal off
        regions[name] = off
        off += padded(pairs * 8, 256)

    for layer in range(n_layers):
        p = f"L{layer}."
        add(p + "qp", T * QP_ROWS // 2)
        add(p + "q", T * 24 * 256 // 2)
        add(p + "kvnew", T * 1024 // 2)
        add(p + "qi", T * 512 // 2)
        add(p + "cnew", R * cnew_slots(T // R) * 64)  # [R][CN][64]
        add(p + "ilog", T * MAX_BLOCKS)
        add(p + "sel", T * SEL_STRIDE)
        # per (token, segment): key bits of the segment's top-512
        add(p + "cand_k", T * NSEG_MAX * 512)
        add(p + "cand_bl", T * NSEG_MAX * 512 * 2)  # (block, KV loc)
        add(p + "part", T * ATT_TASKS * PART_STRIDE)
        add(p + "og", T * 24 * 256 // 2)
        add(p + "ple_kv", T * PLE_ROWS // 2)
        add(p + "ple_h", T * HC_DIM // 2)
        add(p + "ple_ssq", T * 4 * PLE_PARTS)
        for hc in ("a", "m"):
            add(p + hc + ".mixd", MIX_KSPLIT * T * HC_LOWRANK)
            add(p + hc + ".mixx", T * HIDDEN // 2)  # bf16 pairs
            add(p + hc + ".injp", MIX_KSPLIT * T * 4)
        add(p + "ip", T * IP_ROWS // 2)  # bf16 pairs
        # per (token, head, split) sum of squares of the GDN output
        add(p + "ssq", T * GDN_HV * MAX_CORE_SPLIT)
        # per (row, producer task) max |og| (the FP8 activation scale); with the norm in out_proj
        # (sum of o^2, max |og|), 2 words, so 2 * core_split <= MAX_CORE_SPLIT (asserted by the kernel)
        add(p + "og_amax", T * GDN_HV * MAX_CORE_SPLIT)
        add(p + "h1", T * HC_DIM // 2)  # bf16 pairs
        add(p + "h1ssq", T * 4 * NPART)
        add(p + "logit", T * ROUTER_ROWS)  # f32
        # (row, expert) pairs p = t * 11 + rank: bf16 h = silu(g) * u [p][640], and
        # under gu_kphases 2 the f32 K-half-0 gate/up partials [p][1280]
        add(p + "mid", MOE_PAIR * T * MOE_INTER // 2)
        if gu_kphases(T) == 2:
            add(p + "gupart", MOE_PAIR * T * 2 * MOE_INTER)
        add(p + "dpart", max_groups(T, dn_sg(T)) * T * HIDDEN)  # f32 [group][T][2560]
        add(p + "h2", T * HC_DIM // 2)  # bf16 pairs
        add(p + "h2ssq", T * 4 * NPART)
        # MTP input fusion output (layer-0 input of a draft launch)
        add(p + "mtp_h", T * HC_DIM // 2)
        add(p + "mtp_ssq", T * 4 * NPART)
    return regions, off
