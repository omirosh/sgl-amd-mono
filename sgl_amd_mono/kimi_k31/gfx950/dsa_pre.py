# SPDX-License-Identifier: Apache-2.0
"""Wide-row DSA pre-attention front for Kimi-K3.1 (M >= 10, gfx950).

Zero-copy multi-pointer fused projections + Q/KV RMSNorm + optional MLA absorb:

    1. Stage 1: x [M, 7168] @ (w_qkv, w_g, w_k, w_p)^T in one launch (reads x once,
       reads weights in place, stores split-K f32 partials to ``acc1``).
    2. Reduce + Q/KV RMSNorm: reduces ``acc1``, runs q_a_layernorm -> q_lora and
       kv_a_layernorm -> k_nope, and writes latent / gate / idx_k / idx_w.
    3. Stage 2: q_lora [M, 1536] @ (w_qb, w_iq)^T in one launch -> q / idx_q.
    4. Stage 3 (optional ``qn``): ``q_nope @ w_kc`` -> token-major ``qn [M, 12, 512]``.

Outputs satisfy SGLang's ``_mono_pre`` contract (``forward_mla_rocm.py`` and
``indexer_prologue_hip.py``) for both DCP=1 and non-q-replicated DCP=8.
"""

import torch
import triton
import triton.language as tl

# Kimi-K3.1 TP8 DSA projection dimensions (kept free of AITER/FlyDSL imports
# so host-only unit tests collect without a GPU runtime).
H = 7168
QL = 1536
KV = 512
ROPE = 64
LATW = QL + KV + ROPE  # 2112
GATE = 1536
IK = 128
IW = 32
QB = 12 * 192  # 2304
IQ = 32 * 128  # 4096
NHQ = 12
QHD = 192
QN = 128
N1_TOTAL = LATW + GATE + IK + IW  # 3808
N2_TOTAL = QB + IQ  # 6400

_H = tl.constexpr(H)
_QL = tl.constexpr(QL)
_KV = tl.constexpr(KV)
_ROPE = tl.constexpr(ROPE)
_LATW = tl.constexpr(LATW)
_GATE = tl.constexpr(GATE)
_IK = tl.constexpr(IK)
_IW = tl.constexpr(IW)
_QB = tl.constexpr(QB)
_IQ = tl.constexpr(IQ)
_NHQ = tl.constexpr(NHQ)
_QHD = tl.constexpr(QHD)
_QN = tl.constexpr(QN)
_N1_TOTAL = tl.constexpr(N1_TOTAL)
_N2_TOTAL = tl.constexpr(N2_TOTAL)


@triton.jit
def _s1_merged_kernel(
    x_ptr,
    w_qkv_ptr,
    w_g_ptr,
    w_k_ptr,
    w_p_ptr,
    acc_ptr,
    M,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    n0 = pid_n * BLOCK_N
    # Segment starts align to both BLOCK_N values (32 for M <= 32, else 64).
    # The final 32 rows of w_p fill a 32-wide tile or half a 64-wide tile.
    is_qkv = n0 < _LATW
    is_g = (n0 >= _LATW) & (n0 < _LATW + _GATE)
    is_k = (n0 >= _LATW + _GATE) & (n0 < _LATW + _GATE + _IK)

    w_base = tl.where(
        is_qkv, w_qkv_ptr, tl.where(is_g, w_g_ptr, tl.where(is_k, w_k_ptr, w_p_ptr))
    )
    w_row0 = tl.where(
        is_qkv, n0, tl.where(is_g, n0 - _LATW, tl.where(is_k, n0 - _LATW - _GATE, 0))
    )
    w_nlim = tl.where(is_qkv, _LATW, tl.where(is_g, _GATE, tl.where(is_k, _IK, _IW)))

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn_local = tl.arange(0, BLOCK_N)
    rn_w = w_row0 + rn_local
    m_mask = rm < M
    n_mask = rn_w < w_nlim

    k_per_split = _H // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = k_start + k_per_split
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        k_offs = k0 + rk
        k_mask = k_offs < k_end
        a = tl.load(
            x_ptr + rm[:, None] * _H + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + rn_w[:, None] * _H + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        acc = tl.dot(a, tl.trans(b), acc)

    rn_g = n0 + rn_local
    tl.store(
        acc_ptr + pid_k * (M * _N1_TOTAL) + rm[:, None] * _N1_TOTAL + rn_g[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _s1_reduce_and_qkv_norm_kernel(
    acc_ptr,
    q_nw_ptr,
    kv_nw_ptr,
    q_lora_ptr,
    latent_ptr,
    k_nope_ptr,
    gate_ptr,
    idx_k_ptr,
    idx_w_ptr,
    M,
    q_eps: tl.constexpr,
    kv_eps: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    row = tl.program_id(0)
    kind = tl.program_id(1)
    stride_s = M * _N1_TOTAL
    row_base = row * _N1_TOTAL

    if kind == 0:
        o0 = tl.arange(0, 2048)
        m0 = o0 < _QL
        s0 = tl.zeros((2048,), dtype=tl.float32)
        for k in tl.static_range(SPLIT_K):
            s0 += tl.load(acc_ptr + k * stride_s + row_base + o0, mask=m0, other=0.0)
        v0 = s0.to(tl.bfloat16).to(tl.float32)
        rstd0 = tl.rsqrt(tl.sum(v0 * v0, axis=0) / _QL + q_eps)
        nw0 = tl.load(q_nw_ptr + o0, mask=m0, other=0.0).to(tl.float32)
        tl.store(
            q_lora_ptr + row * _QL + o0, ((v0 * rstd0) * nw0).to(tl.bfloat16), mask=m0
        )
    elif kind == 1:
        o1 = tl.arange(0, 1024)
        m1 = o1 < (_KV + _ROPE)
        s1 = tl.zeros((1024,), dtype=tl.float32)
        for k in tl.static_range(SPLIT_K):
            s1 += tl.load(
                acc_ptr + k * stride_s + row_base + _QL + o1, mask=m1, other=0.0
            )
        v1_bf = s1.to(tl.bfloat16)
        tl.store(latent_ptr + row * (_KV + _ROPE) + o1, v1_bf, mask=m1)
        km1 = o1 < _KV
        v1 = tl.where(km1, v1_bf.to(tl.float32), 0.0)
        rstd1 = tl.rsqrt(tl.sum(v1 * v1, axis=0) / _KV + kv_eps)
        nw1 = tl.load(kv_nw_ptr + o1, mask=km1, other=0.0).to(tl.float32)
        tl.store(
            k_nope_ptr + row * _KV + o1, ((v1 * rstd1) * nw1).to(tl.bfloat16), mask=km1
        )
    else:
        o2 = tl.arange(0, 2048)
        gm2 = o2 < _GATE
        sg2 = tl.zeros((2048,), dtype=tl.float32)
        for k in tl.static_range(SPLIT_K):
            sg2 += tl.load(
                acc_ptr + k * stride_s + row_base + _LATW + o2, mask=gm2, other=0.0
            )
        tl.store(gate_ptr + row * _GATE + o2, sg2.to(tl.bfloat16), mask=gm2)

        ko = tl.arange(0, 128)
        sk = tl.zeros((128,), dtype=tl.float32)
        for k in tl.static_range(SPLIT_K):
            sk += tl.load(acc_ptr + k * stride_s + row_base + _LATW + _GATE + ko)
        tl.store(idx_k_ptr + row * _IK + ko, sk.to(tl.bfloat16))

        po = tl.arange(0, 32)
        sp = tl.zeros((32,), dtype=tl.float32)
        for k in tl.static_range(SPLIT_K):
            sp += tl.load(acc_ptr + k * stride_s + row_base + _LATW + _GATE + _IK + po)
        tl.store(idx_w_ptr + row * _IW + po, sp.to(tl.bfloat16))


@triton.jit
def _s2_merged_kernel(
    ql_ptr,
    w_qb_ptr,
    w_iq_ptr,
    acc_ptr,
    M,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    n0 = pid_n * BLOCK_N
    is_qb = n0 < _QB
    w_base = tl.where(is_qb, w_qb_ptr, w_iq_ptr)
    w_row0 = tl.where(is_qb, n0, n0 - _QB)
    w_nlim = tl.where(is_qb, _QB, _IQ)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn_local = tl.arange(0, BLOCK_N)
    rn_w = w_row0 + rn_local
    m_mask = rm < M
    n_mask = rn_w < w_nlim

    k_per_split = _QL // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = k_start + k_per_split
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        k_offs = k0 + rk
        k_mask = k_offs < k_end
        a = tl.load(
            ql_ptr + rm[:, None] * _QL + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + rn_w[:, None] * _QL + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        acc = tl.dot(a, tl.trans(b), acc)

    rn_g = n0 + rn_local
    tl.store(
        acc_ptr + pid_k * (M * _N2_TOTAL) + rm[:, None] * _N2_TOTAL + rn_g[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _s2_reduce_kernel(
    acc_ptr,
    q_ptr,
    idx_q_ptr,
    M,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    row = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    offs = tl.arange(0, BLOCK_N)
    is_qb = n0 < _QB
    stride_s = M * _N2_TOTAL
    s = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        s += tl.load(acc_ptr + k * stride_s + row * _N2_TOTAL + n0 + offs)
    dst_ptr = tl.where(is_qb, q_ptr, idx_q_ptr)
    dst_ldo = tl.where(is_qb, _QB, _IQ)
    dst_c0 = tl.where(is_qb, n0, n0 - _QB)
    tl.store(dst_ptr + row * dst_ldo + dst_c0 + offs, s.to(tl.bfloat16))


@triton.jit
def _s3_absorb_kernel(
    q_ptr,
    w_kc_ptr,
    qn_ptr,
    M,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    head = tl.program_id(1)
    pid_m = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, _QN)
    m_mask = rm < M
    n_mask = rn < _KV

    a = tl.load(
        q_ptr + rm[:, None] * _QB + head * _QHD + rk[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    b = tl.load(
        w_kc_ptr + (head * _KV + rn)[:, None] * _QN + rk[None, :],
        mask=n_mask[:, None],
        other=0.0,
        cache_modifier=".cg",
    )
    acc = tl.dot(a, tl.trans(b))
    tl.store(
        qn_ptr + rm[:, None] * (_NHQ * _KV) + head * _KV + rn[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _s1_cfg(m: int) -> tuple[int, int, int, int, int]:
    """Return ``(bm, bn, bk, split_k, num_warps)`` for Stage 1 (K=7168, N=3808)."""
    if m <= 16:
        return 16, 32, 256, 4, 4
    if m <= 32:
        return 32, 32, 256, 4, 4
    return 64, 64, 128, 4, 4


def _s2_cfg(m: int) -> tuple[int, int, int, int, int]:
    """Return ``(bm, bn, bk, split_k, num_warps)`` for Stage 2 (K=1536, N=6400)."""
    if m <= 16:
        return 16, 32, 128, 2, 4
    if m <= 32:
        return 32, 32, 128, 2, 4
    return 64, 64, 128, 2, 4


def _s3_cfg(m: int) -> tuple[int, int]:
    """Return ``(bm, bn)`` for Stage 3 absorb (K=128, N=512)."""
    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    bn = 32 if m <= 32 else 64
    return bm, bn


def specialization_key(m: int, *, q_eps: float, kv_eps: float, qn: bool) -> tuple:
    """Return the Triton specialization key compiled for width ``m``."""
    return (
        _s1_cfg(m),
        _s2_cfg(m),
        _s3_cfg(m) if qn else None,
        m == 1,
        m % 16 == 0,
        q_eps,
        kv_eps,
        qn,
    )


def scratch_shape(m: int) -> tuple[int, int]:
    """Return ``(s1_elems, s2_elems)`` fp32 scratch element counts for width ``m``."""
    _, _, _, sk1, _ = _s1_cfg(m)
    _, _, _, sk2, _ = _s2_cfg(m)
    return sk1 * m * N1_TOTAL, sk2 * m * N2_TOTAL


def alloc_buffers(m: int, device: torch.device, *, qn: bool = True) -> dict:
    """Allocate output and split-K scratch buffers for bucket width ``m``."""
    s1_el, s2_el = scratch_shape(m)
    return {
        "q": torch.empty(m, QB, dtype=torch.bfloat16, device=device),
        "latent": torch.empty(m, KV + ROPE, dtype=torch.bfloat16, device=device),
        "k_nope": torch.empty(m, KV, dtype=torch.bfloat16, device=device),
        "q_lora": torch.empty(m, QL, dtype=torch.bfloat16, device=device),
        "gate": torch.empty(m, GATE, dtype=torch.bfloat16, device=device),
        "idx_q": torch.empty(m, IQ, dtype=torch.bfloat16, device=device),
        "idx_k": torch.empty(m, IK, dtype=torch.bfloat16, device=device),
        "idx_w": torch.empty(m, IW, dtype=torch.bfloat16, device=device),
        "qn": (
            torch.empty(m, NHQ, KV, dtype=torch.bfloat16, device=device) if qn else None
        ),
        "acc1": torch.empty(s1_el, dtype=torch.float32, device=device),
        "acc2": torch.empty(s2_el, dtype=torch.float32, device=device),
    }


def launch_dsa_pre(
    x: torch.Tensor,
    *,
    w_qkv: torch.Tensor,
    w_g: torch.Tensor,
    w_k: torch.Tensor,
    w_p: torch.Tensor,
    w_qb: torch.Tensor,
    w_iq: torch.Tensor,
    q_nw: torch.Tensor,
    kv_nw: torch.Tensor,
    w_kc: torch.Tensor | None,
    bufs: dict,
    q_eps: float = 1e-6,
    kv_eps: float = 1e-6,
) -> None:
    """Run the fused wide DSA pre-attention front for ``x [M, 7168]``."""
    assert x.ndim == 2 and x.shape[1] == H and x.dtype == torch.bfloat16, (
        x.shape,
        x.dtype,
    )
    assert x.is_contiguous(), "dsa_pre requires contiguous x"
    m = x.shape[0]
    bm1, bn1, bk1, sk1, nw1 = _s1_cfg(m)
    assert sk1 > 1 and H % sk1 == 0
    assert bufs["acc1"].numel() >= sk1 * m * N1_TOTAL
    assert bufs["q"].shape[0] >= m
    grid1 = (triton.cdiv(N1_TOTAL, bn1), triton.cdiv(m, bm1), sk1)
    _s1_merged_kernel[grid1](
        x,
        w_qkv,
        w_g,
        w_k,
        w_p,
        bufs["acc1"],
        m,
        BLOCK_M=bm1,
        BLOCK_N=bn1,
        BLOCK_K=bk1,
        SPLIT_K=sk1,
        num_warps=nw1,
        num_stages=2,
    )
    _s1_reduce_and_qkv_norm_kernel[(m, 3)](
        bufs["acc1"],
        q_nw,
        kv_nw,
        bufs["q_lora"],
        bufs["latent"],
        bufs["k_nope"],
        bufs["gate"],
        bufs["idx_k"],
        bufs["idx_w"],
        m,
        q_eps=q_eps,
        kv_eps=kv_eps,
        SPLIT_K=sk1,
        num_warps=4,
    )
    bm2, bn2, bk2, sk2, nw2 = _s2_cfg(m)
    assert sk2 > 1 and QL % sk2 == 0
    assert bufs["acc2"].numel() >= sk2 * m * N2_TOTAL
    grid2 = (triton.cdiv(N2_TOTAL, bn2), triton.cdiv(m, bm2), sk2)
    _s2_merged_kernel[grid2](
        bufs["q_lora"],
        w_qb,
        w_iq,
        bufs["acc2"],
        m,
        BLOCK_M=bm2,
        BLOCK_N=bn2,
        BLOCK_K=bk2,
        SPLIT_K=sk2,
        num_warps=nw2,
        num_stages=2,
    )
    _s2_reduce_kernel[(N2_TOTAL // 128, m)](
        bufs["acc2"],
        bufs["q"],
        bufs["idx_q"],
        m,
        SPLIT_K=sk2,
        BLOCK_N=128,
        num_warps=4,
    )
    if w_kc is not None and bufs["qn"] is not None:
        bm3, bn3 = _s3_cfg(m)
        _s3_absorb_kernel[(KV // bn3, NHQ, triton.cdiv(m, bm3))](
            bufs["q"],
            w_kc,
            bufs["qn"],
            m,
            BLOCK_M=bm3,
            BLOCK_N=bn3,
            num_warps=4,
            num_stages=2,
        )
