# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's attention stages in plain torch, for the kernel checks beside this file
(``check_attn_front.py``, ``check_attn_comp.py``, ``check_attn_back.py``).

Nothing here needs a served model:

- **the rules** of the stages as SGLang's kernels compute them on gfx950, each GEMM exact in
  float64 and rounded once to the dtype of its output (so a launch differs from this reference
  the way any fp32 accumulation order differs from the exact value): the per-128 FP8 quant, the
  block-scaled FP8 GEMMs (wqkv_a, wq_b, wo_b), the q_norm quant, the per-head norm + RoPE + FP8
  pack of the query and of the step's KV rows, wo_a on the MXFP8 output of the sparse attention,
  the compressors' bf16 projections;
- **a layer made here** (``make_layer``): random tensors under SGLang's names, in the dtypes,
  shapes and layouts SGLang loads the checkpoint into on gfx950 (``layer_state.attn_state`` hands
  a launch's ``prepare`` the same names from a served layer), with the scales of a served layer's;
- **the bounds** a launch's outputs are held to against the reference (``within``, ``kv_rows``,
  ``packed_query``), and a graph replay of a launch on other steps (``Replay``).

The rules were checked against SGLang's own kernels on steps captured from a served model, call
site by call site, before they were written down here; the layouts are those captures'.
"""

from __future__ import annotations

import importlib
import math

import torch

from sgl_amd_mono.deepseek_v4.gfx950 import entry
from sgl_amd_mono.deepseek_v4.gfx950.config import V4_PRO_CONFIG as HF_CONFIG

F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16
FP8 = torch.float8_e4m3fn

TP = entry.TP
TOKENS = entry.TOKENS
HIDDEN = HF_CONFIG["hidden_size"]  # 7168
Q_LORA = HF_CONFIG["q_lora_rank"]  # 1536
HEAD_DIM = HF_CONFIG["head_dim"]  # 512
ROPE = HF_CONFIG["qk_rope_head_dim"]  # 64: the tail of a head that is rotated
NOPE = HEAD_DIM - ROPE  # 448: the part of a row that is packed to FP8
HEADS = HF_CONFIG["num_attention_heads"] // TP  # 16 a rank
GROUPS = HF_CONFIG["o_groups"] // TP  # 2 a rank
O_LORA = HF_CONFIG["o_lora_rank"]  # 1024 a group
IDX_HEADS, IDX_DIM = HF_CONFIG["index_n_heads"], HF_CONFIG["index_head_dim"]  # 64, 128
EPS = HF_CONFIG["rms_norm_eps"]
# A row of the unified KV pool: 448 codes, 14 scale bytes, 50 bytes of padding (which
# SGLang's kernels never write)
KV_ROW, KV_ROW_USED = 512, 462
# SGLang's RoPE tables (``MQALayer.freqs_cis`` as bf16 cos / sin): one row a position
ROPE_POSITIONS = 1 << 20
ROPE_BASE = HF_CONFIG["compress_rope_theta"]
ROPE_FACTOR, ROPE_ORIGINAL_LEN, ROPE_BETA_FAST, ROPE_BETA_SLOW = 16, 65536, 32, 1

# The bounds of a launch's outputs against the reference: floating tensors by the cosine and
# the relative error of the whole tensor and of its worst row. Packed FP8 rows by their
# dequantized worst row: the reference is exact and a launch accumulates in fp32, so a code
# on a rounding boundary flips by one step, and one such flip of a row's largest value
# already moves that row's cosine by 1e-4. The rows a launch stores into the KV pool are
# held to two more limits, the ones a wrong pack breaks: the share of codes more than one
# step off and the share of blocks with another scale byte. (Against SGLang's own kernels on
# captured steps a launch's cache rows agree to 0.9999 and mostly bit for bit; the reference
# itself is 0.99993 from them there, its packed query 0.9995.)
COS_MIN, REL_MAX = 0.9999, 0.015
# The compressor's projections (the kv | score rows of the compress state) against the exact
# product rounded once to bf16, as a tensor: one bf16 step of a value, 2^-7. Nearly every
# element is that value; one whose fp32 sum lies on the other side of a rounding point is a
# step off, and one whose product is near 0 can be several of its own steps off (the check
# prints the share of elements that differ and the largest number of steps). The target
# spec declares the bound (``spec.NUMERICS``: attn.kv_score.rel).
KV_SCORE_REL = 2.0**-7
PACKED_COS_MIN = 0.999
FP8_GT1_MAX, E8M0_MAX = 1e-3, 1e-2
CODE_DIFFER_MAX = 2e-3  # FP4 codes without a float meaning of their own


# --------------------------------------------------------------------------- codecs
_FP8_VALUES: dict = {}


def fp8_values(dev) -> torch.Tensor:
    """E4M3 code -> value (256 entries; 0x7f and 0xff are NaN)."""
    key = str(dev)
    if key not in _FP8_VALUES:
        code = torch.arange(256)
        sign, exp, man = code >> 7, (code >> 3) & 15, code & 7
        value = torch.where(
            exp == 0,
            man.float() / 8 * 2.0**-6,
            (1 + man.float() / 8) * torch.pow(2.0, (exp - 7).float()),
        )
        value = torch.where(sign == 1, -value, value)
        value[(exp == 15) & (man == 7)] = float("nan")
        _FP8_VALUES[key] = value.to(dev)
    return _FP8_VALUES[key]


def as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.contiguous().view(torch.uint8)


def fp8_decode(t: torch.Tensor) -> torch.Tensor:
    u = as_bytes(t)
    return fp8_values(u.device)[u.long()]


def fp8_encode(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E4M3 value (a tie to the even code), saturating at 448."""
    table = fp8_values(x.device)[:127].to(F64)  # the codes 0..126, ascending
    xd = x.to(F64)
    a = xd.abs().clamp(max=448.0)
    hi = torch.searchsorted(table, a.contiguous()).clamp(max=126)
    lo = (hi - 1).clamp(min=0)
    dlo, dhi = a - table[lo], table[hi] - a
    code = torch.where((dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0)), hi, lo)
    return (code + (xd < 0).long() * 128).to(torch.uint8)


def e8m0_up(amax: torch.Tensor) -> torch.Tensor:
    """The exponent of a block's scale: the smallest e with 2^e >= amax / 448."""
    return torch.ceil(torch.log2(amax.to(F64) / 448.0))


def to_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(F32).to(BF16)


def unshuffle(w: torch.Tensor) -> torch.Tensor:
    """An FP8 weight [N, K] out of aiter's (16, 16) preshuffled layout (bytes)."""
    n, k = w.shape[-2:]
    w = w.reshape(-1, n // 16, k // 32, 2, 16, 16).permute(0, 1, 4, 2, 3, 5)
    return w.contiguous().reshape(n, k)


# --------------------------------------------------------------------------- the rules
def per1x128_quant(x: torch.Tensor):
    """bf16 [S, K] -> (codes u8 [S, K], scale fp32 [S, K / 128]): a group's scale is its
    largest magnitude / 448 (aiter's per-1x128 quant; an all-zero group starts from 1e-10)."""
    rows, k = x.shape
    g = x.to(F32).reshape(rows, k // 128, 128)
    scale = g.abs().amax(-1).clamp_min(1e-10) * torch.tensor(
        1.0 / 448.0, dtype=F32, device=x.device
    )
    return fp8_encode(g / scale[:, :, None]).reshape(rows, k), scale


def dense_weight(state: dict, name: str) -> torch.Tensor:
    """A block-scaled FP8 weight (preshuffled; fp32 scales a 128 x 128 block) -> float64 [N, K]."""
    scale = state[name + ".weight_scale_inv"].to(F64)
    w = fp8_decode(unshuffle(as_bytes(state[name + ".weight"]))).to(F64)
    return w * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)


def gemm_blockscale(codes, scale, weight) -> torch.Tensor:
    """(codes x their group scales) @ W^T, exact in float64."""
    x = fp8_decode(codes).to(F64) * scale.to(F64).repeat_interleave(128, 1)
    return x @ weight.t()


def rms_quant(x: torch.Tensor, w: torch.Tensor):
    """q_norm and its FP8 group quant in one: bf16 [S, K] -> (the normed rows bf16, their
    codes u8, their scales fp32 [S, K / 128])."""
    xf = x.to(F32)
    rs = torch.rsqrt((xf.to(F64) ** 2).sum(-1).to(F32) / x.shape[-1] + EPS)
    y = xf * rs[:, None] * w.to(F32)[None, :]
    g = y.reshape(x.shape[0], -1, 128)
    scale = g.abs().amax(-1).clamp_min(1e-10) / 448.0
    codes = fp8_encode((g * (1.0 / scale)[:, :, None]).clamp(-448.0, 448.0))
    return y.to(BF16), codes.reshape(x.shape[0], -1), scale


def rope_forward(n: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The rotation of [..., 64] fp32 in pairs (2i, 2i + 1), each product rounded once."""
    n0, n1 = n[..., 0::2], n[..., 1::2]
    o0 = (n0.to(F64) * cos.to(F64) - (n1 * sin).to(F64)).to(F32)
    o1 = (n1.to(F64) * cos.to(F64) + (n0 * sin).to(F64)).to(F32)
    return torch.stack([o0, o1], -1).flatten(-2)


def qk_pack(x: torch.Tensor, w: torch.Tensor | None, cos, sin):
    """The norm of a 512-wide row (with the weight ``w``, or none: the query's heads), the
    RoPE of its last 64 and the FP8 pack of its first 448 in blocks of 64 (E8M0 scales,
    rounded up): bf16 [S, ..., 512] -> (bytes [S, ..., 462] = 448 codes and the 7 scale bytes
    each twice, the rotated tail bf16 [S, ..., 64]). cos / sin: fp32 [S, 32], the rows'."""
    xf = x.to(F32)
    rs = torch.rsqrt((xf.to(F64) ** 2).sum(-1).to(F32) / HEAD_DIM + EPS)
    xw = xf * w.to(F32) if w is not None else xf
    nope = xw[..., :NOPE].reshape(*xw.shape[:-1], NOPE // 64, 64)
    amax = (nope.abs().amax(-1) * rs[..., None]).clamp_min(1e-10)
    e = e8m0_up(amax)
    factor = rs[..., None] * torch.pow(2.0, -e).to(F32)
    codes = fp8_encode(nope * factor[..., None]).reshape(*xw.shape[:-1], NOPE)
    scale = (e + 127).to(torch.uint8).repeat_interleave(2, -1)
    n = xf * rs[..., None]
    n = n * w.to(F32) if w is not None else n
    shape = [cos.shape[0]] + [1] * (n.dim() - 2) + [ROPE // 2]
    tail = rope_forward(n[..., NOPE:], cos.reshape(shape), sin.reshape(shape))
    return torch.cat([codes, scale], -1), tail.to(BF16)


def mxfp8_quant(o: torch.Tensor):
    """fp32 [S, G, K] -> (codes u8 [S, G, K], E8M0 bytes [S, G, K / 128]): a block of 128
    by the power of two at or above its largest magnitude / 448 (what the sparse attention's
    fused decode hands wo_a)."""
    rows, groups, k = o.shape
    g = o.to(F32).reshape(rows, groups, k // 128, 128)
    e = e8m0_up(g.abs().amax(-1).clamp_min(1e-10))
    codes = fp8_encode(g * torch.pow(2.0, -e).to(F32)[..., None])
    return codes.reshape(rows, groups, k), (e + 127).to(torch.uint8)


def wo_a_weight(state: dict) -> torch.Tensor:
    """wo_a: FP8 [groups x 1024, 4096] row-major (not shuffled), E8M0 scales a 128 x 128
    block -> float64 [groups, 1024, 4096]."""
    scale = as_bytes(state["self_attn.wo_a.weight_scale_inv"])
    w = as_bytes(state["self_attn.wo_a.weight"]).reshape(
        scale.shape[0], scale.shape[1] * 128, scale.shape[2] * 128
    )
    scale = torch.pow(2.0, scale.to(F64) - 127)
    return fp8_decode(w).to(F64) * scale.repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )


def rope_rows(state: dict, positions: torch.Tensor):
    """cos / sin of the rows' positions, fp32 [S, 32], out of the layer's bf16 tables."""
    cos, sin = state["self_attn.cos_cache"], state["self_attn.sin_cache"]
    return (
        cos.reshape(cos.shape[0], -1)[positions].to(F32),
        sin.reshape(sin.shape[0], -1)[positions].to(F32),
    )


# --------------------------------------------------------------------------- the stages
def front(
    state: dict,
    x: torch.Tensor,
    positions: torch.Tensor,
    csa: bool,
    given: dict | None = None,
) -> dict:
    """attn_front (steps 1-4) on the layer's normed rows: the tensors a launch returns, and
    ``kv`` / ``kv_rope``, what it stores into the step's rows of the layer's two KV pools.

    With ``given``, a launch's own outputs, the rules step by step: each step after the
    first on the launch's output of the step before it (q_norm and the KV pack on its
    ``qkv_a``, the two wq_b on its quantized q_lora, the query pack on its ``q``). A last
    bit of a GEMM that differs from the exact value can move a group's largest magnitude,
    and with it the scale and the codes of the whole group: from the rows alone that shows
    up as a row a percent off downstream, step by step it does not."""
    rows = x.shape[0]
    cos, sin = rope_rows(state, positions)
    codes, scale = per1x128_quant(x)
    qkv = to_bf16(
        gemm_blockscale(codes, scale, dense_weight(state, "self_attn.wqkv_a"))
    )
    qkv_in = qkv if given is None else given["qkv_a"]
    q_norm, q_codes, q_scale = rms_quant(
        qkv_in[:, :Q_LORA], state["self_attn.q_norm.weight"]
    )
    codes_in, scale_in = (
        (q_codes, q_scale)
        if given is None
        else (as_bytes(given["q_lora_fp8"]), given["q_lora_scale"])
    )
    q = to_bf16(
        gemm_blockscale(codes_in, scale_in, dense_weight(state, "self_attn.wq_b"))
    )
    q_in = q if given is None else given["q"]
    q_out, q_rope = qk_pack(q_in.reshape(rows, HEADS, HEAD_DIM), None, cos, sin)
    kv, kv_rope = qk_pack(
        qkv_in[:, Q_LORA:], state["self_attn.kv_norm.weight"], cos, sin
    )
    out = {
        "qkv_a": qkv,
        "q_lora_norm": q_norm,
        "q_lora_fp8": q_codes,
        "q_lora_scale": q_scale,
        "q": q,
        "q_out": q_out,
        "q_rope": q_rope,
        "kv": kv,
        "kv_rope": kv_rope,
    }
    if csa:  # the indexer's wq_b on the same quantized rows
        out["idx.q"] = to_bf16(
            gemm_blockscale(
                codes_in, scale_in, dense_weight(state, "self_attn.indexer.wq_b")
            )
        )
    return out


def comp(state: dict, x: torch.Tensor, csa: bool) -> dict:
    """attn_comp's projections: the compressor's (kv | score rows, bf16 values held in fp32
    as SGLang's state pools hold them); on a CSA layer the indexer compressor's and the
    indexer's weights."""
    xd = x.to(F64)

    def project(name):
        return to_bf16(xd @ state[name].to(F64).t())

    out = {"kv_score": project("self_attn.compressor.wkv_gate.weight").to(F32)}
    if csa:
        out["idx.kv_score"] = project(
            "self_attn.indexer.compressor.wkv_gate.weight"
        ).to(F32)
        out["idx.weights"] = project("self_attn.indexer.weights_proj.weight")
    return out


def back(state: dict, xq: torch.Tensor, xs: torch.Tensor) -> dict:
    """attn_back on the sparse attention's MXFP8 output (codes [S, 2 x 4096], E8M0 bytes
    [S, 2 x 32]): wo_a a group, the per-128 quant of its bf16 rows, wo_b: this rank's
    partial sum."""
    rows = xq.shape[0]
    codes = as_bytes(xq).reshape(rows, GROUPS, -1)
    scale = torch.pow(2.0, as_bytes(xs).reshape(rows, GROUPS, -1).to(F64) - 127)
    x = fp8_decode(codes).to(F64) * scale.repeat_interleave(128, -1)
    o = to_bf16(torch.einsum("sgk,gnk->sgn", x, wo_a_weight(state)))
    o_codes, o_scale = per1x128_quant(o.reshape(rows, -1))
    partial = to_bf16(
        gemm_blockscale(o_codes, o_scale, dense_weight(state, "self_attn.wo_b"))
    )
    return {"o": o, "partial": partial}


# --------------------------------------------------------------------------- a layer made here
def _fp8_weight(g, n: int, k: int, dev) -> torch.Tensor:
    """Random E4M3 codes [N, K] with the spread of a served block-scaled weight (about a
    fifth of the range, the odd value at 448)."""
    w = torch.randn(n, k, generator=g, device=dev) * 85.0
    return fp8_encode(w).contiguous().view(FP8)


def rope_tables(dev, positions: int = ROPE_POSITIONS):
    """SGLang's tables of the layer's RoPE: ``freqs_cis`` complex64 [positions, 32], and its
    real / imaginary parts as bf16 [positions, 1, 1, 32] (``cos_cache`` / ``sin_cache``)."""
    dim = ROPE
    freqs = 1.0 / (ROPE_BASE ** (torch.arange(0, dim, 2, dtype=F32, device=dev) / dim))

    def correction_dim(rotations):
        return (
            dim
            * math.log(ROPE_ORIGINAL_LEN / (rotations * 2 * math.pi))
            / (2 * math.log(ROPE_BASE))
        )

    low = max(math.floor(correction_dim(ROPE_BETA_FAST)), 0)
    high = min(math.ceil(correction_dim(ROPE_BETA_SLOW)), dim - 1)
    ramp = (torch.arange(dim // 2, dtype=F32, device=dev) - low) / max(high - low, 1e-3)
    smooth = 1 - torch.clamp(ramp, 0, 1)
    freqs = freqs / ROPE_FACTOR * (1 - smooth) + freqs * smooth
    angle = torch.outer(torch.arange(positions, dtype=F32, device=dev), freqs)
    shape = (positions, 1, 1, dim // 2)
    freqs_cis = torch.polar(torch.ones_like(angle), angle)
    return (
        freqs_cis.contiguous(),
        freqs_cis.real.to(BF16).reshape(shape).contiguous(),
        freqs_cis.imag.to(BF16).reshape(shape).contiguous(),
    )


_TABLES: dict = {}


def make_layer(ratio: int, rank: int, dev, seed: int = 0) -> tuple:
    """One layer's attention tensors on this rank under SGLang's names, as SGLang loads the
    checkpoint on gfx950: FP8 weights with fp32 scales a 128 x 128 block in aiter's
    preshuffled layout (wqkv_a, wq_b, wo_b; on a CSA layer the indexer's wq_b), wo_a
    row-major with E8M0 scales, the bf16 norm weights and compressor projections, what a
    compressor's block tails read (its position embedding and norm weight) and the RoPE
    tables. ``ratio`` 128: an HCA layer, 4: a CSA layer (with the indexer)."""
    csa = ratio == 4
    g = torch.Generator(device=dev).manual_seed(4100 + 7919 * ratio + 131 * rank + seed)

    def uniform(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=g, device=dev)

    def normal(mean, std, *shape):
        return mean + std * torch.randn(*shape, generator=g, device=dev)

    if str(dev) not in _TABLES:
        _TABLES[str(dev)] = rope_tables(dev)
    freqs_cis, cos, sin = _TABLES[str(dev)]
    overlap = 2 if csa else 1  # a CSA block is compressed with the block before it
    kv_gate = 2 * HEAD_DIM * overlap  # kv | score a block
    state = {
        "self_attn.wqkv_a.weight": _fp8_weight(g, Q_LORA + HEAD_DIM, HIDDEN, dev),
        "self_attn.wqkv_a.weight_scale_inv": uniform(
            2.4e-4, 4.9e-4, (Q_LORA + HEAD_DIM) // 128, HIDDEN // 128
        ),
        "self_attn.q_norm.weight": normal(0.0285, 0.0027, Q_LORA).to(BF16),
        "self_attn.wq_b.weight": _fp8_weight(g, HEADS * HEAD_DIM, Q_LORA, dev),
        "self_attn.wq_b.weight_scale_inv": uniform(
            2.4e-4, 9.8e-4, HEADS * HEAD_DIM // 128, Q_LORA // 128
        ),
        "self_attn.kv_norm.weight": normal(0.57, 0.06, HEAD_DIM)
        .clamp_min(0.1)
        .to(BF16),
        "self_attn.wo_a.weight": _fp8_weight(
            g, GROUPS * O_LORA, HEADS // GROUPS * HEAD_DIM, dev
        ),
        "self_attn.wo_a.weight_scale_inv": torch.randint(
            115,
            119,
            (GROUPS, O_LORA // 128, HEADS // GROUPS * HEAD_DIM // 128),
            generator=g,
            device=dev,
            dtype=torch.uint8,
        ),
        "self_attn.wo_b.weight": _fp8_weight(g, HIDDEN, GROUPS * O_LORA, dev),
        "self_attn.wo_b.weight_scale_inv": uniform(
            2.4e-4, 4.9e-4, HIDDEN // 128, GROUPS * O_LORA // 128
        ),
        "self_attn.compressor.wkv_gate.weight": normal(0.0, 0.028, kv_gate, HIDDEN).to(
            BF16
        ),
        # the compressor's block tails: the position embedding of a block's rows, the norm of
        # the compressed row, the RoPE of its position
        "self_attn.compressor.ape": normal(0.0, 0.08, ratio, HEAD_DIM * overlap),
        "self_attn.compressor.norm.weight": normal(0.45, 0.1, HEAD_DIM),
        "self_attn.freqs_cis": freqs_cis,
        "self_attn.cos_cache": cos,
        "self_attn.sin_cache": sin,
    }
    if csa:
        state.update(
            {
                "self_attn.indexer.wq_b.weight": _fp8_weight(
                    g, IDX_HEADS * IDX_DIM, Q_LORA, dev
                ),
                "self_attn.indexer.wq_b.weight_scale_inv": uniform(
                    9.8e-4, 3.9e-3, IDX_HEADS * IDX_DIM // 128, Q_LORA // 128
                ),
                "self_attn.indexer.weights_proj.weight": normal(
                    0.0, 0.125, IDX_HEADS, HIDDEN
                ).to(BF16),
                "self_attn.indexer.compressor.wkv_gate.weight": normal(
                    0.0, 0.035, 4 * IDX_DIM, HIDDEN
                ).to(BF16),
                "self_attn.indexer.compressor.ape": normal(
                    0.0, 0.17, ratio, 2 * IDX_DIM
                ),
                "self_attn.indexer.compressor.norm.weight": normal(0.9, 0.3, IDX_DIM),
            }
        )
        # SGLang's bf16 mirror of the indexer compressor's norm weight (the FP4 K writer's)
        state["self_attn.indexer.compressor.norm.fp4_weight_bf16"] = state[
            "self_attn.indexer.compressor.norm.weight"
        ].to(BF16)
    state = {k: v.contiguous() for k, v in state.items()}
    meta = {  # as layer_state.attn_state gives a launch's prepare
        "layer": 1 if ratio == 128 else 2,
        "rank": rank,
        "shapes": {k: [list(v.shape), str(v.dtype)] for k, v in state.items()},
        "attn_scalars": {"compress_ratio": ratio, "attn_tp_rank": rank},
    }
    return state, meta


def make_rows(g, rows: int, dev) -> torch.Tensor:
    """A step's normed rows as the layer's opening boundary leaves them: bf16 [rows, 7168] of
    a few hundredths, with a handful of dims far larger than the rest."""
    x = torch.randn(rows, HIDDEN, generator=g, device=dev) * 0.045
    loud = torch.randint(0, HIDDEN, (8,), generator=g, device=dev)
    x[:, loud] *= 20.0
    return x.to(BF16).contiguous()


def make_positions(g, rows: int, dev) -> torch.Tensor:
    """The rows' positions: each request's ``TOKENS`` consecutive ones, int64 [rows]."""
    starts = torch.randint(
        0, ROPE_POSITIONS - TOKENS, (rows // TOKENS,), generator=g, device=dev
    )
    return (starts[:, None] + torch.arange(TOKENS, device=dev)[None, :]).reshape(-1)


STAGE_PACKAGE = "sgl_amd_mono.deepseek_v4.gfx950.stages"
# The compressors' block tails an attn_comp launch may run as well, as its build
# switches and as it reports them in ``covers``: the attention compressor's, the
# indexer compressor's
TAILS = {"attn": ("comp", "attn_compress"), "idx": ("icomp", "idx_compress")}


class _KeyWith:
    """A layer key with a stage's build switches as further attributes."""

    def __init__(self, key, switches: dict):
        self.__dict__.update(switches)
        self.__dict__["_key"] = key

    def __getattr__(self, name):  # what the switches do not name: the key's
        return getattr(self.__dict__["_key"], name)


def stage_kernel(stage: str, rows: int, ratio: int, switches: dict | None = None):
    """The launch object of one stage for a step of ``rows`` rows: from the layer entry,
    else from the stage's own module (``gfx950/stages/<stage>.py: build``, or
    ``<stage>_host.py`` where the stage module holds the launches alone). ``switches``:
    the stage's build switches (attn_comp's block tails), further attributes of the key.
    The span launches run these stages' bodies; a server launches none of them alone."""
    key = entry.LayerKey(
        batch=rows // TOKENS, tokens=TOKENS, tp=TP, ratio=ratio, stages=(stage,)
    )
    try:
        return entry.build_layer(key)
    except NotImplementedError as e:
        why = str(e)
    for name in (stage, f"{stage}_host"):
        try:
            module = importlib.import_module(f"{STAGE_PACKAGE}.{name}")
        except ModuleNotFoundError as e:
            if not f"{STAGE_PACKAGE}.{name}.".startswith(f"{e.name}."):
                raise
            continue
        build = getattr(module, "build", None)
        if build is not None:
            return build(_KeyWith(key, switches) if switches else key)
    raise NotImplementedError(f"{stage}: {why}")


# --------------------------------------------------------------------------- the bounds
def within(mine: torch.Tensor, ref: torch.Tensor, rows: bool = True) -> dict:
    """A floating tensor of a launch against the reference's: cosine and relative error of
    the whole tensor and of its worst row (a row: one index along dim 0). ``rows`` False:
    the worst row is reported, the whole tensor alone is held to the bounds."""
    if mine.shape != ref.shape:
        return {"ok": False, "shape": [list(mine.shape), list(ref.shape)]}
    a = mine.double().reshape(mine.shape[0], -1)
    b = ref.double().reshape(ref.shape[0], -1)
    if not bool(torch.isfinite(a).all()):
        return {"ok": False, "nonfinite": True}
    d = a - b
    norm = b.norm().clamp_min(1e-300)
    row_norm = b.norm(dim=1).clamp_min(1e-300)
    out = {
        "equal": bool(torch.equal(a, b)),
        "cos": float((a * b).sum() / (a.norm().clamp_min(1e-300) * norm)),
        "rel": float(d.norm() / norm),
        "row_cos": float(
            ((a * b).sum(1) / (a.norm(dim=1).clamp_min(1e-300) * row_norm)).min()
        ),
        "row_rel": float((d.norm(dim=1) / row_norm).max()),
    }
    out["ok"] = out["equal"] or (
        out["cos"] >= COS_MIN
        and out["rel"] <= REL_MAX
        and (not rows or (out["row_cos"] >= COS_MIN and out["row_rel"] <= REL_MAX))
    )
    return out


def bf16_steps(mine: torch.Tensor, ref: torch.Tensor) -> dict:
    """Two tensors of bf16 values element by element: the share of elements that differ and
    the largest difference in bf16 steps (a step: that of the larger of the two values).
    Tensors of two shapes have no such figures: both are NaN."""
    if tuple(mine.shape) != tuple(ref.shape):
        return {"differ": float("nan"), "steps": float("nan")}
    a, b = mine.double().reshape(-1), ref.double().reshape(-1)
    d = (a - b).abs()
    size = torch.maximum(a.abs(), b.abs())
    step = torch.pow(2.0, torch.floor(torch.log2(size.clamp_min(1e-300))) - 7)
    steps = torch.where(d > 0, d / step, torch.zeros_like(d))
    return {
        "differ": float((d > 0).double().mean()) if d.numel() else 0.0,
        "steps": float(steps.max()) if d.numel() else 0.0,
    }


def _code_position(u: torch.Tensor) -> torch.Tensor:
    """An E4M3 code's place on the signed value grid (neighbouring values are one apart)."""
    u = u.to(torch.int16)
    return torch.where(u >= 128, -(u - 128), u)


def _rows_unpacked(rows: torch.Tensor):
    u = as_bytes(rows).reshape(-1, rows.shape[-1])
    scale = u[:, NOPE:KV_ROW_USED:2]
    twice = bool(torch.equal(scale, u[:, NOPE + 1 : KV_ROW_USED : 2]))
    values = fp8_decode(u[:, :NOPE]).double().reshape(-1, NOPE // 64, 64)
    values = values * torch.pow(2.0, scale.double() - 127)[:, :, None]
    return u, scale, twice, values.reshape(u.shape[0], -1)


def _packed(mine: torch.Tensor, ref: torch.Tensor) -> dict:
    """Packed rows (448 codes in 7 blocks of 64, 7 E8M0 bytes each stored twice) of a launch
    against the reference's ([..., 462], or the pool's 512 with its padding): the
    dequantized cosine of all the rows together and of the worst row; among the blocks whose
    scale byte agrees, the share of codes that differ and that differ by more than one step;
    the share of other scale bytes."""
    m, m_scale, twice, m_values = _rows_unpacked(mine)
    r, r_scale, _, r_values = _rows_unpacked(ref)
    if m_values.shape != r_values.shape:
        return {"ok": False, "shape": [list(mine.shape), list(ref.shape)]}
    norm = r_values.norm(dim=1).clamp_min(1e-300)
    cos = (m_values * r_values).sum(1) / (m_values.norm(dim=1).clamp_min(1e-300) * norm)
    same = (m_scale == r_scale)[:, :, None].expand(-1, -1, 64).reshape(m.shape[0], -1)
    dist = (_code_position(m[:, :NOPE]) - _code_position(r[:, :NOPE])).abs()
    compared = max(int(same.sum()), 1)
    whole = (m_values * r_values).sum() / (
        m_values.norm().clamp_min(1e-300) * r_values.norm().clamp_min(1e-300)
    )
    return {
        "equal": bool(torch.equal(m[:, :KV_ROW_USED], r[:, :KV_ROW_USED])),
        "cos": float(whole),
        "row_cos": float(cos.min()),
        "codes_differ": float(((dist > 0) & same).sum()) / compared,
        "codes_gt1": float(((dist > 1) & same).sum()) / compared,
        "scales_differ": float((m_scale != r_scale).float().mean()),
        "scale_twice": twice,
    }


def kv_rows(mine: torch.Tensor, ref: torch.Tensor) -> dict:
    """The rows a launch stored into the KV pool: the worst row, the codes more than one
    step off and the scale bytes."""
    out = _packed(mine, ref)
    if "ok" not in out:
        out["ok"] = out["equal"] or (
            out["row_cos"] >= PACKED_COS_MIN
            and out["codes_gt1"] <= FP8_GT1_MAX
            and out["scales_differ"] <= E8M0_MAX
            and out["scale_twice"]
        )
    return out


def packed_query(mine: torch.Tensor, ref: torch.Tensor, rows: bool = True) -> dict:
    """The packed query a launch hands the sparse attention: by its dequantized worst row
    (a row: one head of one token); ``rows`` False: by all its rows together."""
    out = _packed(mine, ref)
    if "ok" not in out:
        out["ok"] = out["equal"] or (
            out["row_cos" if rows else "cos"] >= PACKED_COS_MIN and out["scale_twice"]
        )
    return out


def brief(m: dict) -> str:
    """A check's numbers in one short string."""
    parts = []
    for key, value in m.items():
        if key in ("ok", "equal", "scale_twice"):
            continue
        if isinstance(value, float):  # a cosine to the digits its bound is given in
            parts.append(f"{key} {value:.6f}" if "cos" in key else f"{key} {value:.3g}")
        else:
            parts.append(f"{key} {value}")
    return ("equal" if m.get("equal") else ", ".join(parts)) or "-"


def tally(worst: dict, results: dict) -> None:
    """Keep each check's worst numbers over the steps: the lowest cosine, the largest of the
    rest (``results``: check name -> its numbers)."""
    for name, m in results.items():
        kept = worst.setdefault(name, {})
        for key, value in m.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            pick = min if "cos" in key else max
            kept[key] = pick(kept[key], value) if key in kept else value


def worst_line(stage: str, worst: dict) -> str:
    """The worst numbers of a run in one line: how far inside the bounds the launches are."""
    parts = [f"{name}: {brief(m)}" for name, m in worst.items() if m]
    return f"{stage} worst over the steps | " + "; ".join(parts)


# --------------------------------------------------------------------------- graph replays
class Replay:
    """A stage's launches recorded once into a device graph on a side stream, as SGLang
    captures its decode graphs, and replayed on other steps through the same buffers.

    ``run()`` launches on the buffers it was built on and returns the launch's outputs;
    ``load(step)`` writes a step's inputs into those buffers. A launch the graph did not
    record would leave the outputs of the step it was captured on in place."""

    def __init__(self, run, load, first):
        self.run, self.load = run, load
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            load(first)
            run()  # a launch's first call may allocate: not under the capture
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.outs = run()
        torch.cuda.synchronize()

    def __call__(self, step) -> dict:
        self.load(step)
        self.graph.replay()
        torch.cuda.synchronize()
        return snapshot(self.outs)


def snapshot(outs: dict) -> dict:
    """Copies of a launch's outputs (its buffers are overwritten by the next launch); a
    one-byte dtype (FP8 / FP4 codes, E8M0 bytes) as plain bytes."""
    return {
        k: (as_bytes(v) if v.dtype.itemsize == 1 else v).clone().contiguous()
        for k, v in outs.items()
    }


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and bool(torch.equal(as_bytes(a), as_bytes(b)))
