# SPDX-License-Identifier: Apache-2.0
"""K1m (mla_pre): one Kimi-K3.1 MLA layer's projection front against torch at
its shapes (TP8 rank slices), one GPU (the launch has no peer traffic).

x is the attention-side seam (as test_kimi_k3_k1's reference); every output is
the projection SGLang computes from it: fused_qkv_a's latent, q / kv RMSNorm
(aiter's (x rstd) w), q_b and the indexer's wq_b from the normed q latent, and
g_proj / wk / weights_proj from x. Each against its reference by cosine; stage
2 also against its own normed input, so a stage-1 norm error cannot hide it."""

import os
import unittest

import torch
import torch.nn.functional as F
from sglang.test.test_utils import CustomTestCase

BF = torch.bfloat16
NVB, MAX_BLOCKS, EPS = 3, 8, 1e-5
COS_MIN = 0.9999


def _randn(g, *shape, scale=1.0):
    return (torch.randn(*shape, generator=g, device=g.device) * scale).to(BF)


def _cos(a, b):
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def _rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def _quant_row_fp8(weight_bf16):
    weight_f32 = weight_bf16.float()
    scale = (weight_f32.abs().amax(dim=1) / 448.0).clamp(min=1e-12).contiguous()
    quant = (weight_f32 / scale.unsqueeze(1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quant.contiguous(), scale


def _fp8_stock_linear(x_bf16, w_q, w_s):
    # Stock SGLang Quark W8A8 dynamic per-token FP8 linear on ROCm.
    from sglang.srt.layers.quantization.fp8_utils import (
        apply_fp8_linear,
        use_aiter_bpreshuffle_gemm,
    )

    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

    n_rows = w_q.shape[0]
    w_packed = wfmt.preshuffle_fp8(w_q) if use_aiter_bpreshuffle_gemm(n_rows) else w_q
    return apply_fp8_linear(
        x_bf16,
        w_packed.t(),
        w_s.unsqueeze(1),
        use_per_token_if_dynamic=True,
    )


def _pack_proj_weight(*, w_bf, fmt, wfmt, tiled):
    if fmt == wfmt.BF16:
        w = wfmt.tile_bf16(w_bf) if tiled else w_bf
        return w, None, None, w_bf
    w_q, w_s = _quant_row_fp8(w_bf)
    w = wfmt.preshuffle_fp8(w_q) if fmt == wfmt.FP8_SHUFFLED else w_q
    w_d = (w_q.float() * w_s.unsqueeze(1)).to(BF)
    return w, w_s, w_q, w_d


def _prepare_no_indexer_weights(
    *, mp, wfmt, hidden, dev, qkv_fmt, qb_fmt, use_qn, tiled
):
    ares_nw = (1.0 + 0.1 * torch.randn(hidden, device=dev)).to(BF)
    ares_qk = (0.1 * torch.randn(hidden, device=dev)).to(BF)
    in_nw = (1.0 + 0.1 * torch.randn(hidden, device=dev)).to(BF)
    q_nw = (1.0 + 0.1 * torch.randn(mp.QL, device=dev)).to(BF)
    kv_nw = (1.0 + 0.1 * torch.randn(mp.KV, device=dev)).to(BF)
    w_qkv_bf = 0.05 * torch.randn(mp.LATW, hidden, device=dev, dtype=BF)
    w_g_bf = 0.05 * torch.randn(mp.GATE, hidden, device=dev, dtype=BF)
    w_qb_bf = 0.05 * torch.randn(mp.QB, mp.QL, device=dev, dtype=BF)
    w_kc = 0.05 * torch.randn(mp.NHQ, mp.QN, mp.KV, device=dev, dtype=BF)
    w_qkv, w_qkv_s, w_qkv_q, w_qkv_d = _pack_proj_weight(
        w_bf=w_qkv_bf, fmt=qkv_fmt, wfmt=wfmt, tiled=tiled
    )
    w_g, w_g_s, w_g_q, w_g_d = _pack_proj_weight(
        w_bf=w_g_bf, fmt=qkv_fmt, wfmt=wfmt, tiled=tiled
    )
    w_qb, w_qb_s, w_qb_q, w_qb_d = _pack_proj_weight(
        w_bf=w_qb_bf, fmt=qb_fmt, wfmt=wfmt, tiled=tiled
    )
    weights = {
        "ares_nw": ares_nw, "ares_qk": ares_qk, "in_nw": in_nw,
        "w_qkv": w_qkv, "w_qkv_s": w_qkv_s, "w_g": w_g, "w_g_s": w_g_s,
        "w_qb": w_qb, "w_qb_s": w_qb_s, "q_nw": q_nw, "kv_nw": kv_nw,
    }  # fmt: skip
    if use_qn:
        weights["w_kc"] = w_kc.transpose(1, 2).contiguous().view(mp.NHQ * mp.KV, mp.QN)
    ref = {
        "ares_nw": ares_nw, "ares_qk": ares_qk, "in_nw": in_nw,
        "q_nw": q_nw, "kv_nw": kv_nw, "w_kc": w_kc,
        "w_qkv_d": w_qkv_d, "w_g_d": w_g_d, "w_qb_d": w_qb_d,
        "w_qkv_q": w_qkv_q, "w_qkv_s": w_qkv_s, "w_g_q": w_g_q, "w_g_s": w_g_s,
        "w_qb_q": w_qb_q, "w_qb_s": w_qb_s,
    }  # fmt: skip
    return weights, ref


def _no_indexer_reference(
    *, mp, prefix, blocks_ref, nblocks, key, ref, use_qn, stock_fp8: bool
):
    s_tok = prefix.shape[0]
    srcs = [blocks_ref[:, idx, :] for idx in range(nblocks)] + [prefix]
    stack = torch.stack(srcs, dim=1)
    wgts = torch.softmax(
        (_rms(stack, ref["ares_nw"], key.eps) * ref["ares_qk"].float()).sum(dim=-1),
        dim=-1,
    )
    mixed = (wgts.unsqueeze(-1) * stack.float()).sum(dim=1)
    x_in = _rms(mixed, ref["in_nw"], key.out_eps).to(BF)
    if stock_fp8 and ref["w_qkv_q"] is not None:
        lat = _fp8_stock_linear(x_in, ref["w_qkv_q"], ref["w_qkv_s"])
        gate_ref = _fp8_stock_linear(x_in, ref["w_g_q"], ref["w_g_s"])
    else:
        lat = (x_in.float() @ ref["w_qkv_d"].float().T).to(BF)
        gate_ref = (x_in.float() @ ref["w_g_d"].float().T).to(BF)
    ql_n = _rms(lat[:, : mp.QL], ref["q_nw"], key.q_eps).to(BF)
    kn_ref = _rms(lat[:, mp.QL : mp.QL + mp.KV], ref["kv_nw"], key.kv_eps).to(BF)
    if stock_fp8 and ref["w_qb_q"] is not None:
        q_ref = _fp8_stock_linear(ql_n, ref["w_qb_q"], ref["w_qb_s"])
    else:
        q_ref = (ql_n.float() @ ref["w_qb_d"].float().T).to(BF)
    want = {"q": q_ref, "latent": lat[:, mp.QL :], "k_nope": kn_ref, "gate": gate_ref}
    if use_qn:
        want["qn"] = (
            torch.bmm(
                q_ref.view(s_tok, mp.NHQ, mp.QHD)[:, :, : mp.QN]
                .transpose(0, 1)
                .float(),
                ref["w_kc"].float(),
            )
            .transpose(0, 1)
            .to(BF)
        )
    return want


@unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
class TestMlaPre(CustomTestCase):
    def _run(self, rows, qn=False, tiled=False):
        from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

        dev = torch.device("cuda", 0)
        g = torch.Generator(device=dev).manual_seed(11)
        H = 7168
        prefix = _randn(g, rows, H, scale=0.3)
        blocks = _randn(g, rows, MAX_BLOCKS, H, scale=0.3)
        w = {
            "ares_nw": (1 + _randn(g, H, scale=0.1)), "ares_qk": _randn(g, H, scale=0.02),
            "in_nw": (1 + _randn(g, H, scale=0.1)),
            "w_qkv": _randn(g, mp.LATW, H, scale=0.02), "w_g": _randn(g, mp.GATE, H, scale=0.02),
            "w_k": _randn(g, mp.IK, H, scale=0.02), "w_p": _randn(g, mp.IW, H, scale=0.02),
            "w_qb": _randn(g, mp.QB, mp.QL, scale=0.03), "w_iq": _randn(g, mp.IQ, mp.QL, scale=0.03),
            "q_nw": (1 + _randn(g, mp.QL, scale=0.1)), "kv_nw": (1 + _randn(g, mp.KV, scale=0.1)),
        }  # fmt: skip
        w_kc = _randn(
            g, mp.NHQ, mp.QN, mp.KV, scale=0.05
        )  # SGLang's [heads, nope, kv_lora]
        if qn:
            w["w_kc"] = w_kc.transpose(1, 2).contiguous().view(mp.NHQ * mp.KV, mp.QN)

        def z(n):
            return torch.zeros(rows, n, dtype=BF, device=dev)

        out = {
            "q": z(mp.QB), "latent": z(mp.KV + mp.ROPE), "k_nope": z(mp.KV), "q_lora": z(mp.QL),
            "gate": z(mp.GATE), "idx_q": z(mp.IQ), "idx_k": z(mp.IK), "idx_w": z(mp.IW),
        }  # fmt: skip
        if qn:
            out["qn"] = torch.zeros(rows, mp.NHQ, mp.KV, dtype=BF, device=dev)
        key = mp.MlaPreBuild(
            tokens=rows,
            nblocks=NVB,
            eps=EPS,
            out_eps=EPS,
            q_eps=1e-6,
            kv_eps=1e-6,
            qn=qn,
            tiled=tiled,
        )
        scratch = torch.zeros(mp.scratch_bytes(key), dtype=torch.uint8, device=dev)
        epoch = torch.ones(1, dtype=torch.int32, device=dev)
        before = prefix.clone()
        w_run = dict(w)
        if tiled:
            for n in ("w_qkv", "w_g", "w_k", "w_p", "w_qb", "w_iq"):
                w_run[n] = wfmt.tile_bf16(w[n])
        mp.mla_pre_launch(
            key,
            prefix=prefix,
            blocks=blocks,
            w=w_run,
            out=out,
            scratch=scratch,
            layer=3,
            epoch=epoch,
        )
        torch.cuda.synchronize()

        # reference: the seam, then every projection SGLang runs
        src = torch.cat([blocks[:, :NVB, :], prefix.unsqueeze(1)], dim=1)
        scores = (_rms(src, w["ares_nw"], EPS) * w["ares_qk"].float()).sum(-1)
        mixed = (torch.softmax(scores, -1).unsqueeze(-1) * src.float()).sum(1)
        x = _rms(mixed, w["in_nw"], EPS).to(BF)
        off, n = mp.scratch_layout(key)["x"]
        xk = scratch[off : off + n].view(BF).view(rows, H)
        lat = (x.float() @ w["w_qkv"].float().t()).to(BF)
        q_lora = _rms(lat[:, : mp.QL], w["q_nw"], 1e-6).to(BF)
        k_nope = _rms(lat[:, mp.QL : mp.QL + mp.KV], w["kv_nw"], 1e-6).to(BF)

        def lin(a, wt):
            return (a.float() @ wt.float().t()).to(BF)

        checks = {
            "x": (xk, x),
            "latent": (out["latent"], lat[:, mp.QL :]),
            "k_nope": (out["k_nope"], k_nope),
            "gate": (out["gate"], lin(x, w["w_g"])),
            "idx_k": (out["idx_k"], lin(x, w["w_k"])),
            "idx_w": (out["idx_w"], lin(x, w["w_p"])),
            "q": (out["q"], lin(q_lora, w["w_qb"])),
            "idx_q": (out["idx_q"], lin(q_lora, w["w_iq"])),
        }
        if qn:
            # the absorb against the kernel's own q (SGLang's bmm: [heads, S, nope] @ w_kc)
            q_nope = out["q"].view(rows, mp.NHQ, mp.QHD)[:, :, : mp.QN]
            ref_qn = (
                torch.bmm(q_nope.transpose(0, 1).float(), w_kc.float())
                .transpose(0, 1)
                .to(BF)
            )
            checks["qn"] = (out["qn"], ref_qn)
        for name, (got, ref) in checks.items():
            c = _cos(got, ref)
            print(f"rows {rows} {name}: cos {c:.6f}")
            self.assertGreater(c, COS_MIN, name)
        self.assertTrue(torch.equal(prefix, before), "the prefix was written")

    def test_six_rows(self):
        self._run(6)

    def test_eight_rows(self):
        self._run(8)

    def test_one_row(self):
        self._run(1)

    def test_six_rows_absorb(self):
        self._run(6, qn=True)

    def test_eight_rows_absorb(self):
        self._run(8, qn=True)

    def test_eight_rows_absorb_tiled(self):
        self._run(8, qn=True, tiled=True)

    def test_bank_without_the_write_block_is_refused(self):
        # A block-write layer stores its row at block write_idx; a bank of exactly
        # write_idx blocks would put the last token's row past the allocation.
        from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

        dev = torch.device("cuda", 0)
        key = mp.MlaPreBuild(
            tokens=8, nblocks=NVB, eps=EPS, out_eps=EPS, q_eps=1e-6, kv_eps=1e-6,
            write_idx=NVB,
        )  # fmt: skip
        blocks = torch.zeros(8, NVB, 7168, dtype=BF, device=dev)
        with self.assertRaisesRegex(AssertionError, "writes bank block"):
            mp.mla_pre_launch(
                key, prefix=None, blocks=blocks, w=None, out=None, scratch=None,
                layer=3, epoch=None,
            )  # fmt: skip

    def test_fp8_no_indexer_matches_reference(self):
        from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
        from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN
        from sgl_amd_mono.kimi_k3.spec import NUMERICS

        torch.manual_seed(0)
        dev = torch.device("cuda", 0)
        cos_min = NUMERICS.bound("mla_pre_fp8.out.cosine")
        rel_max = NUMERICS.bound("mla_pre_fp8.out.rel")
        stock_cos_min = NUMERICS.bound("mla_pre_fp8.stock.cosine")
        stock_rel_max = NUMERICS.bound("mla_pre_fp8.stock.rel")
        nblocks = 4
        quick = os.environ.get("MONO_CI_QUICK_KERNELS") == "1"
        fp8_rows = (1, 8) if quick else tuple(range(1, 9))
        cases = [
            (1, wfmt.BF16, wfmt.BF16, False, False, nblocks),
            (8, wfmt.BF16, wfmt.BF16, True, True, nblocks),
            *((s, wfmt.FP8, wfmt.FP8, True, False, nblocks) for s in fp8_rows),
            *(
                (s, wfmt.FP8_SHUFFLED, wfmt.FP8_SHUFFLED, True, False, nblocks)
                for s in fp8_rows
            ),
            (4, wfmt.FP8_SHUFFLED, wfmt.BF16, False, False, nblocks),
            (4, wfmt.BF16, wfmt.FP8_SHUFFLED, True, False, -1),
            (2, wfmt.FP8, wfmt.BF16, False, False, -1),
        ]
        for s_tok, qkv_fmt, qb_fmt, use_qn, tiled, write_idx in cases:
            weights, ref = _prepare_no_indexer_weights(
                mp=mp, wfmt=wfmt, hidden=HIDDEN, dev=dev, qkv_fmt=qkv_fmt, qb_fmt=qb_fmt,
                use_qn=use_qn, tiled=tiled,
            )  # fmt: skip
            key = mp.MlaPreBuild(
                tokens=s_tok,
                nblocks=nblocks,
                qn=use_qn,
                has_indexer=False,
                qkv_fmt=qkv_fmt,
                qb_fmt=qb_fmt,
                write_idx=write_idx,
                tiled=tiled,
            )
            scratch = torch.zeros(mp.scratch_bytes(key), dtype=torch.uint8, device=dev)
            epoch = torch.zeros(1, dtype=torch.int64, device=dev)
            out = {
                "q": torch.empty(s_tok, mp.QB, dtype=BF, device=dev),
                "latent": torch.empty(s_tok, mp.KV + mp.ROPE, dtype=BF, device=dev),
                "k_nope": torch.empty(s_tok, mp.KV, dtype=BF, device=dev),
                "q_lora": torch.empty(s_tok, mp.QL, dtype=BF, device=dev),
                "gate": torch.empty(s_tok, mp.GATE, dtype=BF, device=dev),
            }
            if use_qn:
                out["qn"] = torch.empty(s_tok, mp.NHQ, mp.KV, dtype=BF, device=dev)
            for _ in range(2):
                epoch += 1
                prefix = torch.randn(s_tok, HIDDEN, dtype=BF, device=dev)
                prefix_ref = prefix.clone()
                blocks = torch.randn(s_tok, nblocks + 2, HIDDEN, dtype=BF, device=dev)
                blocks_ref = blocks.clone()
                mp.mla_pre_launch(
                    key,
                    prefix=prefix,
                    blocks=blocks,
                    w=weights,
                    out=out,
                    scratch=scratch,
                    layer=3,
                    epoch=epoch,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(prefix, prefix_ref))
                has_fp8 = qkv_fmt != wfmt.BF16 or qb_fmt != wfmt.BF16
                ref_modes = (False, True) if has_fp8 else (False,)
                for stock_fp8 in ref_modes:
                    c_min = stock_cos_min if stock_fp8 else cos_min
                    r_max = stock_rel_max if stock_fp8 else rel_max
                    want_map = _no_indexer_reference(
                        mp=mp, prefix=prefix_ref, blocks_ref=blocks_ref,
                        nblocks=nblocks, key=key, ref=ref, use_qn=use_qn,
                        stock_fp8=stock_fp8,
                    )  # fmt: skip
                    for name, want in want_map.items():
                        got = out[name]
                        cos = _cos(got, want)
                        self.assertGreater(
                            cos,
                            c_min,
                            (s_tok, qkv_fmt, qb_fmt, use_qn, stock_fp8, name, cos),
                        )
                        rel = (
                            (got.float() - want.float()).norm() / want.float().norm()
                        ).item()
                        self.assertLess(
                            rel,
                            r_max,
                            (s_tok, qkv_fmt, qb_fmt, use_qn, stock_fp8, name, rel),
                        )
                if write_idx >= 0:
                    self.assertTrue(torch.equal(blocks[:, write_idx, :], prefix_ref))
                    for idx in range(blocks.shape[1]):
                        if idx != write_idx:
                            self.assertTrue(
                                torch.equal(blocks[:, idx, :], blocks_ref[:, idx, :])
                            )
                else:
                    self.assertTrue(torch.equal(blocks, blocks_ref))

    def test_fp8_no_indexer_cuda_graph_replay_across_widths(self):
        from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
        from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

        torch.manual_seed(7)
        dev = torch.device("cuda", 0)
        nblocks = 4
        weights, _ = _prepare_no_indexer_weights(
            mp=mp, wfmt=wfmt, hidden=HIDDEN, dev=dev,
            qkv_fmt=wfmt.FP8_SHUFFLED, qb_fmt=wfmt.FP8_SHUFFLED,
            use_qn=True, tiled=False,
        )  # fmt: skip
        epoch = torch.zeros(1, dtype=torch.int32, device=dev)
        keys = {
            s_tok: mp.MlaPreBuild(
                tokens=s_tok, nblocks=nblocks, qn=True, has_indexer=False,
                qkv_fmt=wfmt.FP8_SHUFFLED, qb_fmt=wfmt.FP8_SHUFFLED, write_idx=nblocks,
            )
            for s_tok in (1, 8)
        }  # fmt: skip
        # Serving shares one runner.scratch allocation across widths.
        scratch = torch.zeros(
            max(mp.scratch_bytes(k) for k in keys.values()),
            dtype=torch.uint8,
            device=dev,
        )
        graphs = {}
        for s_tok, key in keys.items():
            prefix = torch.randn(s_tok, HIDDEN, dtype=BF, device=dev)
            blocks = torch.randn(s_tok, nblocks + 2, HIDDEN, dtype=BF, device=dev)
            out = {
                "q": torch.empty(s_tok, mp.QB, dtype=BF, device=dev),
                "latent": torch.empty(s_tok, mp.KV + mp.ROPE, dtype=BF, device=dev),
                "k_nope": torch.empty(s_tok, mp.KV, dtype=BF, device=dev),
                "gate": torch.empty(s_tok, mp.GATE, dtype=BF, device=dev),
                "qn": torch.empty(s_tok, mp.NHQ, mp.KV, dtype=BF, device=dev),
            }
            epoch.add_(1)
            mp.mla_pre_launch(
                key, prefix=prefix, blocks=blocks, w=weights, out=out,
                scratch=scratch, layer=3, epoch=epoch,
            )  # fmt: skip
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                epoch.add_(1)
                mp.mla_pre_launch(
                    key, prefix=prefix, blocks=blocks, w=weights, out=out,
                    scratch=scratch, layer=3, epoch=epoch,
                )  # fmt: skip
            graphs[s_tok] = (key, prefix, blocks, out, graph)

        def _raw_bytes(t: torch.Tensor) -> torch.Tensor:
            return t.contiguous().view(torch.uint8)

        for s_tok in (8, 1, 8):
            key, prefix, blocks, out, graph = graphs[s_tok]
            fresh_prefix = torch.randn_like(prefix)
            prefix.copy_(fresh_prefix)
            fresh_blocks = torch.randn_like(blocks)
            blocks.copy_(fresh_blocks)
            x_off, x_len = mp.scratch_layout(key)["x"]
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(prefix, fresh_prefix))
            for idx in range(blocks.shape[1]):
                if idx != nblocks:
                    self.assertTrue(
                        torch.equal(blocks[:, idx, :], fresh_blocks[:, idx, :])
                    )
            replayed = {k: _raw_bytes(v).clone() for k, v in out.items()}
            replayed["bank"] = _raw_bytes(blocks[:, nblocks, :]).clone()
            replayed["x"] = scratch[x_off : x_off + x_len].clone()
            prefix.copy_(fresh_prefix)
            blocks.copy_(fresh_blocks)
            epoch.add_(1)
            mp.mla_pre_launch(
                key, prefix=prefix, blocks=blocks, w=weights, out=out,
                scratch=scratch, layer=3, epoch=epoch,
            )  # fmt: skip
            torch.cuda.synchronize()
            eager = {k: _raw_bytes(v) for k, v in out.items()}
            eager["bank"] = _raw_bytes(blocks[:, nblocks, :])
            eager["x"] = scratch[x_off : x_off + x_len]
            for name, got in replayed.items():
                self.assertTrue(torch.equal(got, eager[name]), (s_tok, name))


if __name__ == "__main__":
    unittest.main()
