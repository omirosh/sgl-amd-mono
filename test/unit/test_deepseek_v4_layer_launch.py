"""DeepSeek-V4-Pro's span launches of a decoder layer (``deepseek_v4/layer_launch.py``) on CPU.

A small numeric stand-in of SGLang's layer: the platform module's boundaries, the
attention (``MQALayer.forward``: prepare, the sparse attention, wo_a, wo_b), its
indexer and compressors, the backend and the MoE, each a cheap function of its
inputs. The span hosts compute the same functions, so a routed step must reproduce
the layer's own forward exactly; a host that is off is caught by the first-step
check, and its layer keeps SGLang's forward.
"""

import contextlib
import logging
import re
import sys
import types
from types import SimpleNamespace as NS

import pytest
import torch

from sgl_amd_mono.deepseek_v4 import layer_launch as ll
from sgl_amd_mono.deepseek_v4 import layer_state as ls

ROWS, H, HC, HEADS, D = 7, 16, 4, 2, 4
BF16, F32 = torch.bfloat16, torch.float32
# the module of the step's metadata launch, which a build installs
META = "sgl_amd_mono.deepseek_v4.verify_meta"


# ---------------------------------------------------------------------------------
# the stand-in of SGLang
# ---------------------------------------------------------------------------------
def boundary_a(h, res, post, comb):
    """apply_mhc_post_pre_boundary: (residual, x, post, comb)."""
    residual = (res.float() + h.float().unsqueeze(1)).to(BF16)
    x = (residual.float().sum(1) * post.float().sum(1, keepdim=True)).to(BF16)
    return residual, x, (post * 0.5 + 0.1), (comb * 0.5)


def boundary_b(attn_out, res, post, comb):
    """_prepare_ffn_input: (residual, x, post, comb)."""
    residual = (
        res.float() + attn_out.float().unsqueeze(1) * post.float().unsqueeze(-1)
    ).to(BF16)
    x = (residual.float().sum(1) * 0.25 + comb.float().sum((1, 2)).unsqueeze(1)).to(
        BF16
    )
    return residual, x, post * 0.25, comb + 0.1


def first_boundary(h):
    """hc_pre of the model's first layer on the residual stream [S, HC, H]."""
    residual = h
    x = (h.float().mean(1) * 3).to(BF16)
    return (
        residual,
        x,
        torch.full((h.shape[0], HC), 0.3),
        torch.full((h.shape[0], HC, HC), 0.2),
    )


def q_lora_of(x):
    return (x.float() * 2).to(BF16)


def q_out_of(x):
    return (x.float()[:, : HEADS * D] * 7).to(BF16).view(-1, HEADS, D)


def q_rope_of(x):
    return (x.float()[:, : HEADS * 2] - 1).to(BF16).view(-1, HEADS, 2)


def idx_weights_of(x):
    return x.float()[:, :4] * 0.5


def idx_q_of(q_lora):
    return (q_lora.float()[:, :4] * 3).to(BF16), q_lora.float()[:, :2]


def topk_of(q4, qs, w):
    return q4.float().sum(1) + qs.sum(1) + w.sum(1)


def decode(q_out, q_rope, topk):
    """The sparse attention's fused output (xq, xs)."""
    xq = (q_out.float().flatten(1).repeat(1, 2)[:, :H] + topk.unsqueeze(1)).to(BF16)
    xs = q_rope.float().flatten(1).repeat(1, 4)[:, :H].to(BF16)
    return xq, xs


def wo(xq, xs):
    """wo_a, wo_b and the all-reduce: the attention's output."""
    return (xq.float() * 2 + xs.float() + 1).to(BF16)


def picks_of(x):
    """The experts a router picks for the rows of the MoE's input: six and the shared
    one fused in as the last."""
    first = (x.float().abs().sum(1) * 8).to(torch.int64) % 300
    shared = torch.full_like(first, 384)
    return torch.stack([first + k for k in range(6)] + [shared], dim=1)


def moe(x, ids):
    out = x.float() * 4
    if ids is not None:
        out = out + ids.float().unsqueeze(1)
    return out.to(BF16)


def platform_module(calls_log):
    m = types.ModuleType("fake_platform_stage")
    m.MHC_POST_MULT_VALUE = 2.0
    m._is_gfx1250_supported = False
    m._is_gfx95_supported = True

    def apply_mhc_post_pre_boundary(h, res, post, comb, *_, fn_transpose=False):
        calls_log.append("boundary_a")
        residual, x, post, comb = boundary_a(h, res, post, comb)
        return residual, x, post, comb, True

    def _prepare_ffn_input(layer, h, res, post, comb, fb):
        calls_log.append("boundary_b")
        return boundary_b(h, res, post, comb)

    m.apply_mhc_post_pre_boundary = apply_mhc_post_pre_boundary
    m._prepare_ffn_input = _prepare_ffn_input
    return m


class Backend:
    def __init__(self, log):
        self.log = log
        z = lambda *s, dtype=torch.uint8: torch.zeros(*s, dtype=dtype)  # noqa: E731
        md = NS(
            c4_compress_metadata=NS(plan_w=z(ROWS, 8), plan_c=z(ROWS, 16)),
            c128_compress_metadata=NS(plan_w=z(ROWS, 8), plan_c=z(ROWS, 16)),
            core_attn_metadata=NS(
                unified=NS(
                    c4_out_loc=z(ROWS, dtype=torch.int64),
                    c128_out_loc=z(ROWS, dtype=torch.int64),
                )
            ),
            fp4_k_write_metadata=NS(
                positions=z(ROWS, dtype=torch.int64), slots=z(ROWS, dtype=torch.int64)
            ),
            real_num_tokens=None,
        )
        self.forward_metadata = md
        self.ring = torch.zeros(64, H, dtype=BF16)
        self.token_to_kv_pool = NS(
            unified_kv_pool=NS(),
            unified_swa_pages=64,
            get_unified_kv=lambda i: self.ring,
            get_unified_kv_rope=lambda i: self.ring,
            get_index_k_fp4_payload_buffer=lambda i: self.ring,
            get_index_k_fp4_scale_buffer=lambda i: self.ring,
        )
        self.topk = None

    def get_unified_swa_loc(self, fb):
        return torch.arange(ROWS, dtype=torch.int32)

    def forward(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        compress_ratio,
        attn_sink,
        save_kv_cache,
        q_rope=None,
        **kw,
    ):
        self.log.append("sparse_attention")
        topk = self.topk if self.topk is not None else torch.zeros(q.shape[0])
        self.topk = None
        return decode(q, q_rope, topk)

    def forward_core_compressor(self, x, forward_batch, layer_id, compressor):
        self.log.append("compress")


class Compressor:
    def __init__(self, ratio):
        self.ratio = ratio
        self.pool = torch.zeros(8, 6)

    def get_state_pool(self, backend):
        return NS(kv_score_buffer=NS(kv_score=self.pool))


class Indexer:
    use_fp4_indexer = True

    def __init__(self, log, layer_id):
        self.log, self.layer_id = log, layer_id
        self.compressor = Compressor(4)

    def compute_weights(self, x, skip_scale=False):
        self.log.append("idx.weights")
        return idx_weights_of(x)

    def compute_q(self, q_lora, positions, weight, q_lora_quant=None):
        self.log.append("idx.q")
        return idx_q_of(q_lora), weight

    def __call__(
        self,
        x,
        q_lora,
        forward_batch,
        attn_backend,
        q_lora_quant=None,
        skip_compressor=False,
    ):
        w = self.compute_weights(x, skip_scale=True)
        (q4, qs), w = self.compute_q(q_lora, None, w, q_lora_quant)
        if not skip_compressor:
            self.log.append("idx.compress")
        attn_backend.topk = topk_of(q4, qs, w)


class Attn(torch.nn.Module):
    """MQALayer on a verify step of the unified FP8 cache."""

    fuse_wqa_wkv = True

    def __init__(self, world, layer_id, ratio):
        super().__init__()
        self.world, self.layer_id, self.compress_ratio = world, layer_id, ratio
        self.indexer = Indexer(world.log, layer_id) if ratio == 4 else None
        self.compressor = Compressor(ratio)
        self.attn_tp_size = 8
        self.wo_b = NS(
            reduce_results=True,
            use_dp_attention_reduce=False,
            use_decode_attn_tp=False,
            parallel_group="attn_tp",
        )
        self.w = torch.nn.Parameter(torch.zeros(2))
        # whether the sparse attention hands wo_a its fused output (the decode's MXFP8
        # codes and scales): what MQALayer._wo_a_quant_freqs says
        self.fused = True

    def maybe_use_decode_attn_tp(self, fb):
        return contextlib.nullcontext()

    def _q_lora_quant_e8m0(self, with_indexer):
        return False

    def _forward_prepare(self, x, positions, forward_batch, attn_backend, q_out=None, x_quant=None,
                         q_rope_out=None, k_nope_out=None, k_rope_out=None):  # fmt: skip
        self.world.log.append("front")
        q_lora = q_lora_of(x)
        q_out.copy_(q_out_of(x))
        q_rope_out.copy_(q_rope_of(x))
        if self.indexer is not None:
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
            )
        attn_backend.forward_core_compressor(
            x, forward_batch, self.layer_id, self.compressor
        )
        return q_out, None

    def _project_wo_a(self, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs):
        self.world.log.append("wo_a")
        return o

    def _project_wo_b(self, o, defer_all_reduce=False):
        self.world.log.append("wo_b")
        return wo(*o)

    def forward(
        self, x, positions, forward_batch, x_quant=None, defer_all_reduce=False
    ):
        be = self.world.backend
        q_out = torch.zeros(x.shape[0], HEADS, D, dtype=BF16)
        q_rope = torch.zeros(x.shape[0], HEADS, 2, dtype=BF16)
        q, kv = self._forward_prepare(x, positions, forward_batch, be, q_out, x_quant=x_quant, q_rope_out=q_rope,
                                      k_nope_out=None, k_rope_out=None)  # fmt: skip
        freqs = "freqs" if self.fused else None
        o = be.forward(q=q_out, k=q, v=q, layer=None, forward_batch=forward_batch, compress_ratio=self.compress_ratio,
                       attn_sink=None, save_kv_cache=kv is not None, q_rope=q_rope, wo_a_quant_freqs=freqs)  # fmt: skip
        o = self._project_wo_a(
            o,
            positions=positions,
            forward_batch=forward_batch,
            inv_rope=None,
            wo_a_quant_freqs=freqs,
        )
        return self._project_wo_b(o, defer_all_reduce)


class Experts(torch.nn.Module):
    def forward(self, x, top):
        return (x.float() * 4).to(BF16)


class MoE(torch.nn.Module):
    reduce_results = True
    num_fused_shared_experts = 1

    def __init__(self, hashed):
        super().__init__()
        self.is_hash, self.is_nextn = hashed, False
        self.experts = Experts()
        self.topk = torch.nn.Module()
        # (every expert's score is the same: any six are a best six)
        self.gate = torch.nn.Module()
        self.gate.weight = torch.zeros(384, H, dtype=BF16)

    def forward(self, x, forward_batch=None, gemm_output_zero_allocator=None, input_ids=None,
                input_ids_global=None, skip_shared_experts=False, return_moe_output=False, leave_output_sum=False):  # fmt: skip
        out = self.experts(
            x,
            NS(topk_ids=picks_of(x), topk_weights=torch.zeros(x.shape[0], 7)),
        )
        if self.is_hash:
            out = (out.float() + input_ids_global.float().unsqueeze(1)).to(BF16)
        return out


class Layer(torch.nn.Module):
    """A decoder layer whose forward is NonCudaDecoderMixin.forward's order."""

    use_fused_mhc_post_pre = True
    hc_pre_from_prev_sublayer = False

    def __init__(self, world, layer_id, ratio, hashed):
        super().__init__()
        self.world, self.layer_id = world, layer_id
        self.self_attn = Attn(world, layer_id, ratio)
        self.mlp = MoE(hashed)
        self._input_layernorm_weight_bf16 = None
        self.input_layernorm = NS(weight=NS(data=torch.ones(H)), variance_epsilon=1e-6)
        self.hc_attn_fn = torch.nn.Parameter(torch.zeros(3))
        self.hc_attn_scale, self.hc_attn_base = torch.zeros(3), torch.zeros(3)
        self.hc_mult, self.rms_norm_eps, self.hc_eps, self.hc_sinkhorn_iters = (
            HC,
            1e-6,
            1e-6,
            20,
        )

    def hc_post(self, h, res, post, comb):
        # inside a layer the fused boundary runs instead; the model's tail (after the
        # last layer) and DSpark's hidden-state capture call this
        self.world.log.append("hc_post")
        return (res.float() + h.float().unsqueeze(1)).to(BF16)

    def hc_pre(self, h, fn, scale, base, norm=None, forward_batch=None):
        self.world.log.append("hc_pre")
        _, x, post, comb = first_boundary(h)
        return x, post, comb, True

    def _input_norm(self, x, allow_aiter_quant=False, coefficients=None):
        return x, None

    def _run_moe_ffn_dp_sync(
        self, x, forward_batch, *, input_ids, input_ids_global, return_moe_output=False
    ):
        self.world.log.append("ffn")
        return self.mlp(
            x, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global
        )

    def forward(self, positions, hidden_states, input_ids, forward_batch, input_ids_global,
                prev_residual=None, prev_post=None, prev_comb=None):  # fmt: skip
        platform = self.world.platform
        fused = None
        if prev_residual is not None:
            fused = platform.apply_mhc_post_pre_boundary(
                hidden_states, prev_residual, prev_post, prev_comb
            )
        if fused is not None:
            residual, x, post, comb, norm_fused = fused
        else:
            residual = hidden_states
            x, post, comb, norm_fused = self.hc_pre(hidden_states, None, None, None)
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            h = self.self_attn(
                x=x, positions=positions, forward_batch=forward_batch, x_quant=None
            )
        residual, x, post, comb = platform._prepare_ffn_input(
            self, h, residual, post, comb, forward_batch
        )
        h = self._run_moe_ffn_dp_sync(
            x, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global
        )
        return h, residual, post, comb


def tail_head(stream):
    """DeepseekV4Model.hc_head's stand-in: [S, HC, H] -> [S, H]."""
    return (stream.float().sum(1) * 0.5).to(BF16)


def tail_norm(x):
    """The final RMSNorm's stand-in."""
    return (x.float() * 2 - 1).to(BF16)


class Norm(torch.nn.Module):
    def __init__(self, log):
        super().__init__()
        self.log = log
        self.weight = torch.nn.Parameter(torch.ones(H))

    def forward(self, x):
        self.log.append("norm")
        return tail_norm(x)


class Model(torch.nn.Module):
    """DeepseekV4Model: the layers, then hc_post / hc_head / norm after the last."""

    def __init__(self, world, layers):
        super().__init__()
        self.world = world
        self.layers = torch.nn.ModuleList(
            Layer(world, i, 4 if i % 2 == 0 else 128, hashed=i < 2)
            for i in range(layers)
        )
        self.hc_head_fn = torch.nn.Parameter(torch.randn(HC, HC * H))
        self.hc_head_scale = torch.nn.Parameter(torch.ones(1))
        self.hc_head_base = torch.nn.Parameter(torch.zeros(HC))
        self.norm = Norm(world.log)

    def hc_head(self, x, fn, scale, base):
        self.world.log.append("hc_head")
        return tail_head(x)


class LM(torch.nn.Module):
    def __init__(self, layers=4):
        super().__init__()
        self.log = []
        self.platform = platform_module(self.log)
        self.backend = Backend(self.log)
        self.model = Model(self, layers)

    zero_rows = False  # the embedding all zero, as SGLang's graph-capture warmup

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        torch.manual_seed(0)
        h = torch.randn(ROWS, HC, H).to(BF16)  # the embedding's mHC broadcast
        if self.zero_rows:
            h = torch.zeros_like(h)
        res = post = comb = None
        outs = []
        for layer in self.model.layers:
            h, res, post, comb = layer(positions=positions, hidden_states=h, input_ids=input_ids,
                                       forward_batch=forward_batch, input_ids_global=input_ids,
                                       prev_residual=res, prev_post=post, prev_comb=comb)  # fmt: skip
            outs.append((h, res, post, comb))
        m, last = self.model, self.model.layers[-1]
        stream = last.hc_post(h, res, post, comb)
        x = m.norm(m.hc_head(stream, m.hc_head_fn, m.hc_head_scale, m.hc_head_base))
        outs.append((stream.flatten(1), x))
        return outs


# ---------------------------------------------------------------------------------
# the span hosts: the same functions
# ---------------------------------------------------------------------------------
class Host:
    """A span host (the glue's host protocol): prepare, run; records its launches."""

    def __init__(
        self,
        key,
        made,
        noise=0.0,
        fail=False,
        fail_prepare=(),
        fail_compile=False,
        other_route=(),
        no_picks=False,
        attach_raises=None,
    ):
        self.key, self.made, self.noise, self.fail = key, made, noise, fail
        self.fail_prepare, self.fail_compile = fail_prepare, fail_compile
        self.attach_raises, self.attached, self.dropped = attach_raises, 0, 0
        # the rows whose router picks another expert than SGLang's; a launch that
        # gives no picks
        self.other_route, self.no_picks = other_route, no_picks
        self.prepared, self.runs, self.compiled = [], 0, 0

    def attach(self, **kw):
        if self.attach_raises is not None:
            raise self.attach_raises
        self.attached += 1

    def drop(self):
        self.dropped += 1

    def compile(self):
        if self.fail_compile:
            raise RuntimeError("a compile that fails")
        self.compiled += 1

    def prepare(self, state, meta):
        if meta["layer"] in self.fail_prepare:
            raise ValueError("a binder that refuses the layer's tensors")
        self.prepared.append((meta["layer"], sorted(state)))
        return ("handle", meta["layer"], self.key.preset)

    def _a(self, ins):
        if ins["in.prev_residual"] is None:
            assert self.key.first
            return first_boundary(ins["in.hidden_states"])
        return boundary_a(
            ins["in.hidden_states"],
            ins["in.prev_residual"],
            ins["in.prev_post"],
            ins["in.prev_comb"],
        )

    def _pre(self, ins):
        a = self._a(ins)
        x = a[1]
        out = {
            "A.residual": a[0],
            "A.x": x,
            "A.post": a[2],
            "A.comb": a[3],
            "q_out": q_out_of(x),
            "q_rope": q_rope_of(x),
        }
        if self.key.ratio == 4:
            q4, qs = idx_q_of(q_lora_of(x))
            out.update(
                {
                    "idx.q_fp4": q4,
                    "idx.q_scale": qs,
                    "idx.weights": idx_weights_of(x),
                    "q_lora_norm": q_lora_of(x),
                }
            )
        return out

    def _post(self, xq, xs, res, post, comb, ids):
        b = boundary_b(wo(xq, xs), res, post, comb)
        return b, moe(b[1], ids if self.key.hash_route else None)

    def run(self, name, handle, ins, pools):
        assert name == self.key.preset and handle == ("handle", handle[1], name)
        assert {"metadata", "swa_loc", "swa_pages", f"plan_w.c{self.key.ratio}"} <= set(
            ins
        )
        assert "pool:unified_kv" in pools
        self.made.append((handle[1], name))
        self.runs += 1
        if self.fail:
            raise RuntimeError("a launch that fails")
        if self.key.preset == "pre":
            out = self._pre(ins)
        else:
            b, f = self._post(
                ins["xq"],
                ins["xs"],
                ins["A.residual"],
                ins["A.post"],
                ins["A.comb"],
                ins["in.input_ids"],
            )
            out = {"ffn_out": f, "B.residual": b[0], "B.post": b[2], "B.comb": b[3]}
            out["B.x"] = b[1]
            if not self.no_picks:
                # the router's picks, as the launch gives them: int32, the routed ones
                # in its own order, then the shared expert's slot
                picks = picks_of(b[1]).to(torch.int32)
                picks[:, :6] = picks[:, :6].flip(1)
                for row in self.other_route:
                    # a tie that fell the other way: one other expert
                    picks[row, 2] += 7
                    f[row] = (f[row].float() * 0.85).to(f.dtype)
                out["route.ids"] = picks
        if self.noise:
            # off by a factor: past the check's bounds, as a wrong layout or plan is
            out = {
                k: (v.float() * (1 + self.noise)).to(v.dtype)
                if k in ("ffn_out", "B.residual")
                else v
                for k, v in out.items()
            }
        return out


class CheckedHost(Host):
    """A host with its family's launch check (span_host.SpanHost.verify / bad); the
    check of layer ``fails_at`` finds the family's launches off."""

    def __init__(self, key, made, family, fails_at, **kw):
        super().__init__(key, made, **kw)
        self.fam, self.fails_at = family, fails_at
        self.family = ("family", key.preset)

    def verify(self, group):
        layer = self.made[-1][0]
        self.fam["checks"].append(layer)
        if layer == self.fails_at:
            self.fam["bad"] = "launch epochs differ between the ranks"
        return [self.fam["bad"]] if self.fam["bad"] else []

    def bad(self):
        return self.fam["bad"]


@pytest.fixture
def world(monkeypatch):
    """This process as rank 0 of TP8, with no hook of the repository set. The
    metadata launch a build installs is a stand-in that counts its installs
    (``verify_meta`` itself imports AITER's kernels)."""
    from sglang.srt import runtime_context as rc

    import sgl_amd_mono.deepseek_v4 as package

    meta = types.ModuleType(META)
    meta.installs, meta.drafts = 0, []

    def install(draft=False):
        meta.installs += 1
        meta.drafts.append(draft)

    meta.install = install
    monkeypatch.setitem(sys.modules, META, meta)
    monkeypatch.setattr(package, "verify_meta", meta, raising=False)
    parallel = NS(tp_rank=0, tp_size=8, tp_group=NS(cpu_group=None))
    monkeypatch.setattr(rc, "get_parallel", lambda: parallel)
    for env in (ll.CHECK_ENV, ll.TIMELINE_ENV):
        monkeypatch.delenv(env, raising=False)
    return parallel


def _build(
    monkeypatch,
    layers=4,
    check="first",
    hosts=None,
    widths=(7,),
    host_build=None,
):
    """(the stand-in model, its build, the launches made, the hosts by key).
    ``hosts``: what the stand-in hosts do wrong, by preset; ``host_build``: another
    source of hosts. ``check``: "first" (a server's), "every" (the repository's
    check hook) or "off": these tests' shortcut, every layer as a first-step check
    that agreed leaves it."""
    lm = LM(layers)
    calls = ls.Calls(
        attn_backend=lambda: lm.backend,
        is_cp_active=lambda fb: False,
        unified_fp8=True,
        gfx95=True,
        tp_size=8,
        platform=lm.platform,
        prepare_ffn=lm.platform._prepare_ffn_input,
        skips_reduce=lambda: False,
        sp_active=lambda: False,
    )
    monkeypatch.setattr(ls, "sglang_calls", lambda: calls)
    made, built_hosts = [], {}
    hosts = hosts or {}
    made_by = host_build

    def host_build(key):
        if key.next_pre:
            # a template without the cross-layer launch: its tests are
            # test_deepseek_v4_layer_launch_cross_layer.py's
            raise NotImplementedError("no post launch with the next layer's pre")
        if key.preset in hosts.get("missing", ()):
            raise NotImplementedError(f"{key.preset} not built")
        if key.preset in hosts.get("broken", ()):
            raise ValueError(f"{key.preset}: the plan breaks the contract")
        kw = dict(
            noise=hosts.get("noise", {}).get(key.preset, 0.0),
            fail=key.preset in hosts.get("fail", ()),
            fail_prepare=hosts.get("fail_prepare", {}).get(key.preset, ()),
            fail_compile=key.preset in hosts.get("fail_compile", ()),
            other_route=hosts.get("other_route", ()),
            no_picks=hosts.get("no_picks", False),
            attach_raises=hosts.get("attach_raises", {}).get(key.preset),
        )
        if "family" in hosts:
            h = CheckedHost(
                key, made, hosts["family"], hosts.get("family_fails_at"), **kw
            )
        else:
            h = Host(key, made, **kw)
        built_hosts[key] = h
        return h

    monkeypatch.setattr(ll, "host_build", host_build if made_by is None else made_by)
    monkeypatch.delenv(ll.CHECK_ENV, raising=False)
    if check == "every":
        monkeypatch.setenv(ll.CHECK_ENV, "1")
    ctx = NS(widths=widths, copies={}, deadline_s=1.0, isa="gfx950")
    built = ll.build(lm, NS(num_hidden_layers=layers), ctx)
    built.test_ctx = ctx  # (for a test that reads what the build registered)
    if check == "off":
        for switches in built._switches.values():
            for _, _, forward in switches:
                forward.verdict = forward.pair_verdict = True
    return lm, built, made, built_hosts


def _copies(built) -> dict:
    """What a build registered with its context as the launches' weight copies."""
    return {k: v for k, v in built.test_ctx.copies.items() if k[0] == ll.COPY}


def _fb(verify=True, padded=False):
    return NS(
        forward_mode=NS(is_target_verify=lambda: verify),
        moe_num_token_non_padded=lambda: 5 if padded else None,
        positions=torch.arange(ROWS),
    )


def _inputs():
    """(token ids, positions) of the stand-in step."""
    return (
        torch.arange(ROWS, dtype=torch.int64) + 3,
        torch.arange(ROWS, dtype=torch.int64),
    )


def _step(lm, built, fb=None, batch=1):
    lm.log.clear()
    return built.forward(NS(key=NS(batch_size=batch)), *_inputs(), fb or _fb())


def _reference(layers=4):
    """SGLang's own forward of the step: the stand-in model with nothing switched."""
    return LM(layers).forward(*_inputs(), _fb())


def _same(a, b):
    assert len(a) == len(b)
    for la, lb in zip(a, b):
        for x, y in zip(la, lb):
            assert (x is None and y is None) or torch.equal(x, y)


def _served(built, batch=1):
    """The layers whose forward a routed step of ``batch`` switches."""
    return sorted(forward.layer_id for _, _, forward in built._switches[batch])


def _unswitched(lm):
    """Nothing of a step's switches is left on the model."""
    for layer in lm.model.layers:
        assert "forward" not in vars(layer)
        assert not {"_forward_prepare", "_project_wo_a", "_project_wo_b"} & set(
            vars(layer.self_attn)
        )
        assert not set(ll.EXPERTS_ENTRIES) & set(vars(layer.mlp.experts))
    assert "forward" not in vars(lm.backend)


# ---------------------------------------------------------------------------------
# the hooks and the switch mechanism
# ---------------------------------------------------------------------------------
def test_the_check_hook_checks_every_eager_call(monkeypatch):
    monkeypatch.delenv(ll.CHECK_ENV, raising=False)
    assert ll.CHECK_ENV == "SGLANG_AMD_MONO_CHECK" and ll.check_mode() == "first"
    monkeypatch.setenv(ll.CHECK_ENV, "1")
    assert ll.check_mode() == "every"
    monkeypatch.setenv(ll.CHECK_ENV, "0")
    assert ll.check_mode() == "first"


def test_the_check_hook_on_a_server_with_decode_graphs_says_it_compares_nothing(
    world, monkeypatch, caplog
):
    said = "on a server with decode CUDA graphs compares nothing"
    for check, graphs, warns in (
        ("every", True, True),
        ("every", False, False),
        ("first", True, False),
    ):
        monkeypatch.setattr(ll, "decode_graphs", lambda graphs=graphs: graphs)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            _build(monkeypatch, check=check)
        lines = [r for r in caplog.records if said in r.getMessage()]
        assert len(lines) == int(warns), (check, graphs)
        assert all(r.levelno == logging.WARNING for r in lines)
        assert all("--disable-decode-cuda-graph" in r.getMessage() for r in lines)
    # where SGLang's configuration does not say (this test's process): no graphs
    monkeypatch.undo()
    assert ll.decode_graphs() is False


def test_switched_sets_and_restores_any_attribute():
    # a module's forward and another method of it: each switched for the call, each
    # back as it was after it, an exception included
    class Block(torch.nn.Module):
        def forward(self, x):
            return self.bias(x) * 2

        def bias(self, x):
            return x + 1

    block = Block()
    theirs = block.bias  # an instance-level method somebody else installed
    block.bias = theirs
    assert block(1) == 4
    switches = [(block, "bias", lambda x: x + 10)]
    with ll.switched(switches):
        assert block(1) == 22
        with ll.switched([(block, "forward", lambda x: -x)]):
            assert block(1) == -1
        assert "forward" not in vars(block) and block(1) == 22
    assert block(1) == 4 and vars(block)["bias"] == theirs
    with pytest.raises(ZeroDivisionError):
        with ll.switched(switches + [(block, "forward", lambda x: x / 0)]):
            block(1)
    assert block(1) == 4 and "forward" not in vars(block)


def test_the_layers_are_named_as_ranges():
    assert ll.layer_ranges([0, 1, 2, 5]) == "0-2,5"
    assert ll.layer_ranges([3]) == "3" and ll.layer_ranges([]) == ""
    assert ll.layer_ranges([60, 0, 1]) == "0-1,60"


# ---------------------------------------------------------------------------------
# a routed step, layer by layer
# ---------------------------------------------------------------------------------
def test_a_step_runs_every_layer_as_its_own_forward_does(world, monkeypatch, caplog):
    want = _reference()
    with caplog.at_level(logging.INFO):
        lm, built, made, hosts = _build(monkeypatch)
        got = _step(lm, built)  # the first eager step: launches, then the check
    _same(got, want)
    assert _served(built) == [0, 1, 2, 3]
    assert sorted({i for i, _ in made}) == [0, 1, 2, 3]
    assert built._stats[1].agreed == {i: True for i in range(4)}
    assert caplog.text.count("first-step check agrees on every rank") == 4
    assert (
        "verify steps of 1 x 7 rows: pre and post launches in layers 0-3 (4 of 4), "
        "the post launch with the next layer's pre in layers none (0); check: first"
    ) in caplog.text
    assert "the first eager step of 1 x 7 rows made span launches post 4 of 4, pre 4 of 4" in caplog.text  # fmt: skip
    # the first layer's pre gets its own build (its boundary A is hc_pre alone)
    assert [k.preset for k in hosts if k.first] == ["pre"]
    made.clear()
    got = _step(lm, built)  # served: the launches alone
    _same(got, want)
    assert sorted(made) == sorted((i, p) for i in range(4) for p in ("pre", "post"))
    # what SGLang ran of the layers: the sparse attention between the two launches
    assert lm.log.count("sparse_attention") == 4
    assert not {
        "front",
        "compress",
        "idx.compress",
        "wo_a",
        "wo_b",
        "boundary_a",
        "boundary_b",
        "ffn",
    } & set(lm.log)
    _unswitched(lm)


def test_a_csa_layers_indexer_scores_on_the_pre_launchs_q_and_weights(
    world, monkeypatch
):
    lm, built, made, hosts = _build(monkeypatch, check="off")
    _step(lm, built)
    # layers 0 and 2 are CSA: SGLang's scoring ran, its q / weights / compressor did not
    assert lm.log.count("idx.weights") == 0 and lm.log.count("idx.q") == 0
    assert "idx.compress" not in lm.log and lm.log.count("sparse_attention") == 4


def test_the_build_installs_the_steps_metadata_launch_once(world, monkeypatch):
    assert sys.modules[META].installs == 0
    _build(monkeypatch)
    # for the target's verify steps: the draft's are the draft's build's to route
    assert sys.modules[META].installs == 1 and sys.modules[META].drafts == [False]


def test_the_build_registers_and_logs_each_weight_copy_the_launches_keep(
    world, monkeypatch, caplog
):
    made = {}

    class Copying(Host):
        """A host whose pre launch reads one weight in a layout of its own (1 MiB a
        layer, bound to two arguments) and the rest of the layer in place: a tensor
        of SGLang's and a view of it."""

        def prepare(self, state, meta):
            super().prepare(state, meta)
            own = next(t for t in state.values() if isinstance(t, torch.Tensor))
            held = [own, own[:1]]
            static = {"own": own.data_ptr(), "view": own[:1].data_ptr()}
            said = {"own": "fronta static w", "view": "fronta static w0"}
            if self.key.preset == "pre":
                packed = made.setdefault(
                    meta["layer"], torch.zeros(2**20, dtype=torch.uint8)
                )
                held += [packed, packed]
                static.update(pcw0=packed.data_ptr(), pcw0_again=packed.data_ptr())
                said.update(pcw0="comp static pcw0", pcw0_again="comp static pcw0")
            return NS(held=held, static=static, bound_by=said, extra_bytes=0)

    def host_build(key):
        if key.next_pre:
            raise NotImplementedError("no post launch with the next layer's pre")
        return Copying(key, [])

    with caplog.at_level(logging.INFO):
        lm, built, _, _ = _build(monkeypatch, host_build=host_build)
        assert (
            "the span launches keep 4.0 MiB of weight copies in 4 tensors"
            in caplog.text
        )
        caplog.clear()
        _, plain, _, _ = _build(monkeypatch)  # launches that read every weight in place
        assert (
            "the span launches keep 0.0 MiB of weight copies in 0 tensors"
            in caplog.text
        )
    # each copy is the build's, by its layer and the argument that reads it: SGLang
    # keeps the build's copies alive and logs them by kind. What is SGLang's own, and
    # a view of it, is no copy; a copy two arguments read is one
    copies = _copies(built)
    assert sorted(copies) == [(ll.COPY, i, "comp static pcw0") for i in range(4)]
    assert all(copies[ll.COPY, i, "comp static pcw0"] is made[i] for i in range(4))
    assert _copies(plain) == {}


def test_a_pairs_own_tensors_are_no_weight_copies(world, monkeypatch, caplog):
    """A post launch that runs the next layer's pre reads both layers' tensors in
    place (the experts' weights of its own layer among them): none of them is a
    copy, whichever of the two layers it is, and only what a binder made is kept."""
    made = {}
    # the stand-in's layers reach one another's tensors through ``world``, so every
    # layer's state holds them all; a real layer's does not. One tensor a layer
    # under one name, as a real layer's weights are
    real = ls.layer_state

    def with_its_own(layer, **kw):
        state, meta = real(layer, **kw)
        state["test.own"] = torch.zeros(64) + kw["layer_id"]
        return state, meta

    monkeypatch.setattr(ls, "layer_state", with_its_own)

    class Pairing(Host):
        def prepare(self, state, meta):
            super().prepare(state, meta)
            own = [
                t
                for n, t in sorted(state.items())
                if isinstance(t, torch.Tensor) and t.numel()
            ]
            held = list(own)  # every tensor of the layer (and, in a pair, the next's)
            static = {f"t{i}": t.data_ptr() for i, t in enumerate(own)}
            said = {f"t{i}": f"post static t{i}" for i in range(len(own))}
            if self.key.next_pre:
                packed = made.setdefault(
                    meta["layer"], torch.zeros(2**20, dtype=torch.uint8)
                )
                held.append(packed)
                static["pcw0"] = packed.data_ptr()
                said["pcw0"] = "comp static pcw0"
            return NS(held=held, static=static, bound_by=said, extra_bytes=0)

    with caplog.at_level(logging.INFO):
        lm, built, _, _ = _build(monkeypatch, host_build=lambda key: Pairing(key, []))
    pairs = sorted(f.layer_id for _, _, f in built._switches[1] if f.pair is not None)
    assert pairs == [0, 1, 2]  # every layer but the last has a pair here
    # one copy a pair (the one its binder made), nothing of either layer's own
    assert "the span launches keep 3.0 MiB of weight copies in 3 tensors" in caplog.text
    copies = _copies(built)
    assert sorted(copies) == [(ll.COPY, i, "comp static pcw0") for i in pairs]
    assert all(copies[ll.COPY, i, "comp static pcw0"] is made[i] for i in pairs)


@pytest.mark.parametrize("refused_by", [None, "this rank's prepare", "another rank"])
def test_a_layers_own_copies_are_the_builds_once_the_ranks_serve_the_layer(
    world, monkeypatch, caplog, refused_by
):
    """A tensor of a layer that is not contiguous is copied when the layer's state is
    read (layer_state), before the ranks agree on the layer. The build is told of the
    copy once they did: a layer that this rank could not prepare, or that another
    rank refused, keeps SGLang's forward and leaves no copy with the build."""
    real, real_agree = ls.layer_state, ll._agree_each
    seen = {"states": 0, "votes": 0}

    def with_a_strided_tensor(layer, **kw):
        seen["states"] += 1
        layer.strided = torch.arange(8.0)[::2]  # not contiguous: the state copies it
        return real(layer, **kw)

    def agree(flags, group):
        out = real_agree(flags, group)
        if seen["states"] and refused_by == "another rank":
            seen["votes"] += 1
            if seen["votes"] == 1:
                # the first agreement after the layers' states were read is the one
                # on the prepared layers: another rank's prepare of layer 2 failed
                assert out == [True] * 4
                out[2] = False
        return out

    monkeypatch.setattr(ls, "layer_state", with_a_strided_tensor)
    monkeypatch.setattr(ll, "_agree_each", agree)
    hosts = {}
    if refused_by == "this rank's prepare":
        hosts = {"fail_prepare": {"post": (2,)}}
    with caplog.at_level(logging.WARNING):
        lm, built, _, _ = _build(monkeypatch, hosts=hosts, check="off")
    served = [0, 1, 3] if refused_by else [0, 1, 2, 3]
    assert seen["states"] == 4 and _served(built) == served
    if refused_by == "another rank":
        why = "the prepare failed on another rank"
        assert f"layer 2 at 1 x 7 rows ({why})" in caplog.text
    elif refused_by:
        assert "layer 2 at 1 x 7 rows (the prepare failed: ValueError" in caplog.text
    copies = built.test_ctx.copies
    own = {k: v for k, v in copies.items() if k[0].startswith("contiguous")}
    # nothing of a layer that is not served ...
    assert {k[1] for k in own} == set(served)
    # ... and of a served layer, the copy its launches were prepared on
    kind = "contiguous attention tensor"
    for i in served:
        copy, theirs = own[kind, i, "@strided"], lm.model.layers[i].strided
        assert copy.is_contiguous() and torch.equal(copy, theirs)
        assert copy.data_ptr() != theirs.data_ptr()


def test_keep_copies_counts_a_tensor_once_and_nothing_of_the_layers_own():
    own = torch.zeros(64)
    copy, other = torch.zeros(8, dtype=torch.float32), torch.zeros(4)
    state = {"w": own, "not a tensor": 3}
    handles = [
        NS(
            held=[own, own[8:16], copy, torch.zeros(0)],
            static={"a": own.data_ptr(), "b": copy.data_ptr()},
            bound_by={"b": "wob static w"},
        ),
        NS(held=[copy, other], static={"c": other.data_ptr()}, bound_by={}),
        ("a handle of a test's stand-in host",),
    ]
    copies, seen = {}, set()
    assert ll.keep_copies(copies, 7, state, handles, seen) == 32 + 16
    assert copies == {(ll.COPY, 7, "wob static w"): copy, (ll.COPY, 7, "c"): other}
    assert ll.keep_copies(copies, 8, state, handles, seen) == 0  # the same tensors
    assert len(copies) == 2 and len(seen) == 2


def test_keep_copies_keeps_two_copies_that_arguments_of_one_name_read():
    """A layer's two launches may each read a copy of their own through an argument
    of the same name: both are registered (SGLang's line counts the tensors)."""
    first, second = torch.zeros(8), torch.zeros(16)
    handles = [
        NS(
            held=[first], static={"w": first.data_ptr()}, bound_by={"w": "pre static w"}
        ),
        NS(
            held=[second],
            static={"w": second.data_ptr()},
            bound_by={"w": "pre static w"},
        ),
    ]
    copies, seen = {}, set()
    assert ll.keep_copies(copies, 3, {}, handles, seen) == 32 + 64
    assert len(copies) == 2 and {id(t) for t in copies.values()} == {
        id(first),
        id(second),
    }
    assert copies[ll.COPY, 3, "pre static w"] is first
    assert all(k[:3] == (ll.COPY, 3, "pre static w") for k in copies)


def test_the_build_prepares_every_span_with_the_whole_layer(world, monkeypatch):
    lm, built, made, hosts = _build(monkeypatch)
    prepared = sorted(
        (layer, key.preset) for key, h in hosts.items() for layer, _ in h.prepared
    )
    assert prepared == sorted((i, p) for i in range(4) for p in ("pre", "post"))
    for host in hosts.values():
        assert host.compiled == 1
        for _, names in host.prepared:
            assert {"self_attn.w", "hc_attn_fn"} <= set(names)


def test_the_timeline_hook_builds_timeline_spans(world, monkeypatch):
    lm, built, made, hosts = _build(monkeypatch)
    assert hosts and not any(k.timeline for k in hosts)
    monkeypatch.setenv(ll.TIMELINE_ENV, "1")
    lm, built, made, hosts = _build(monkeypatch)
    assert hosts and all(k.timeline for k in hosts)


def test_a_step_of_a_batch_that_is_not_built_runs_sglangs_forward(
    world, monkeypatch, caplog
):
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, check="off")
    with caplog.at_level(logging.WARNING):
        _same(_step(lm, built, batch=2), want)
        _same(_step(lm, built, batch=2), want)
    assert not made and "front" in lm.log
    assert caplog.text.count("a routed step of 2 requests has no launches built") == 1


def test_a_step_that_fails_leaves_nothing_switched(world, monkeypatch):
    lm, built, made, _ = _build(monkeypatch, check="off")

    def fails(*args, **kwargs):
        raise RuntimeError("the sparse attention failed")

    # on the class: undoing a patch of the instance leaves, on a pytest before 9.2,
    # the bound method in the instance's __dict__, which is where _unswitched looks
    # for what a step left behind
    monkeypatch.setattr(type(lm.backend), "forward", fails)
    with pytest.raises(RuntimeError, match="the sparse attention failed"):
        _step(lm, built)
    monkeypatch.undo()
    _unswitched(lm)
    assert not built._step.next_pre and not built._step.cleanups


# ---------------------------------------------------------------------------------
# what the launches do not take: SGLang's own layer forward
# ---------------------------------------------------------------------------------
def test_another_step_runs_the_layers_own_forward(world, monkeypatch, caplog):
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, check="off")
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built, fb=_fb(padded=True)), want)
        _same(_step(lm, built, fb=_fb(verify=False)), want)
        assert not made
        declined = built._stats[1].declined
        assert declined == {"padded rows": 4, "not a target verify step": 4}
        # a step without the plan the launch reads
        lm.backend.forward_metadata.c128_compress_metadata = None
        _same(_step(lm, built), want)
    assert sorted({i for i, _ in made}) == [0, 2]
    assert declined["no compress plan of the step's rows (ratio 128)"] == 2
    # reasons every rank shares: counted, and no rank says it could not read a call
    assert not [r for r in caplog.records if "could not read" in r.getMessage()]

    # No call leaves the launches without a line: each reason is said at the rank's
    # first call declined for it, of whichever layer -- a call the launches are not
    # built for as that, one they are built for as a call they did not take
    def said():
        return [
            (r.levelno, r.getMessage())
            for r in caplog.records
            if "said at this rank's first such call" in r.getMessage()
        ]

    head = "monokernel deepseek_v4_hip: layer %d, 1 x 7 rows: "
    by_design = (
        "a call the launches are not built for runs the layer's own forward (%s); "
        "said at this rank's first such call"
    )
    plan = "no compress plan of the step's rows (ratio 128)"
    assert said() == [
        (logging.INFO, head % 0 + by_design % "padded rows"),
        (logging.INFO, head % 0 + by_design % "not a target verify step"),
        (
            logging.WARNING,
            head % 1 + "the launches did not take a call, and the layer's own forward "
            f"ran for it ({plan}); said at this rank's first such call, each one is "
            "counted",
        ),
    ]
    # the same reasons again: counted, not said again
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
        _same(_step(lm, built, fb=_fb(padded=True)), want)
    assert len(said()) == 3 and declined[plan] == 4 and declined["padded rows"] == 8
    # ... and a number of reasons at most (one that carried a step's numbers would
    # fill the log)
    stats = built._stats[1]
    stats.said |= {("declined", f"reason {n}") for n in range(ll.REASONS_SAID)}
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built, fb=_fb(verify=False)), want)
        lm.backend.forward_metadata = None
        _same(_step(lm, built), want)
    assert len(said()) == 3 and "no forward metadata" in declined


# A call with one thing wrong, and nothing else: the reason comes back, no launch is
# made for the layer, its own forward runs, and the line says which kind of call it was
def _forwards(built, batch=1) -> dict:
    """A routed step's layer forwards, by layer."""
    return {forward.layer_id: forward for _, _, forward in built._switches[batch]}


def _declined_lines(caplog) -> list:
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if "said at this rank's first such call" in r.getMessage()
    ]


def _line(layer, why) -> tuple:
    head = "monokernel deepseek_v4_hip: layer %d, 1 x 7 rows: " % layer
    if why in ll.BY_DESIGN:
        return (
            logging.INFO,
            head + "a call the launches are not built for runs the layer's own "
            f"forward ({why}); said at this rank's first such call",
        )
    return (
        logging.WARNING,
        head + "the launches did not take a call, and the layer's own forward ran for "
        f"it ({why}); said at this rank's first such call, each one is counted",
    )


def _not_deferring(lm, built):
    lm.model.layers[2].use_fused_mhc_post_pre = False


def _handing_its_pre_on(lm, built):
    lm.model.layers[2].hc_pre_from_prev_sublayer = True


def _fewer_real_rows(lm, built):
    lm.backend.forward_metadata.real_num_tokens = ROWS - 1


def _context_parallel(lm, built):
    _forwards(built)[0].calls.is_cp_active = lambda fb: True


def _skipping_the_reduce(lm, built):
    _forwards(built)[0].calls.skips_reduce = lambda: True


def _scattering_the_reduce(lm, built):
    _forwards(built)[0].calls.sp_active = lambda: True


def _no_compressed_slots(lm, built):
    lm.backend.forward_metadata.core_attn_metadata.unified.c128_out_loc = None


def _compressed_slots_of_other_rows(lm, built):
    unified = lm.backend.forward_metadata.core_attn_metadata.unified
    unified.c4_out_loc = torch.zeros(ROWS - 1, dtype=torch.int64)


def _no_swa_pages(lm, built):
    lm.backend.token_to_kv_pool.unified_swa_pages = None


def _no_unified_pool(lm, built):
    lm.backend.token_to_kv_pool.unified_kv_pool = None


def _no_index_k_slots(lm, built):
    lm.backend.forward_metadata.fp4_k_write_metadata = None


def _index_k_slots_of_other_rows(lm, built):
    write = lm.backend.forward_metadata.fp4_k_write_metadata
    write.slots = torch.zeros(ROWS + 1, dtype=torch.int64)


def _index_k_positions_of_other_rows(lm, built):
    write = lm.backend.forward_metadata.fp4_k_write_metadata
    write.positions = torch.zeros(ROWS + 1, dtype=torch.int64)


def _index_k_positions_of_another_type(lm, built):
    write = lm.backend.forward_metadata.fp4_k_write_metadata
    write.positions = torch.zeros(ROWS, dtype=torch.int32)


def _index_k_slots_of_another_type(lm, built):
    write = lm.backend.forward_metadata.fp4_k_write_metadata
    write.slots = torch.zeros(ROWS, dtype=torch.int32)


@pytest.mark.parametrize(
    "wrong, why, layers",
    [
        # the call's conditions (LayerForward._conditions)
        (_not_deferring, "the layer does not defer its mHC post", [2]),
        (_handing_its_pre_on, "the layer's mHC hands its pre on (V4.1's scheme)", [2]),
        (_fewer_real_rows, "padded rows", [0, 1, 2, 3]),
        (_context_parallel, "a context-parallel step", [0, 1, 2, 3]),
        (
            _skipping_the_reduce,
            "the step skips or scatters the all-reduce",
            [0, 1, 2, 3],
        ),
        (
            _scattering_the_reduce,
            "the step skips or scatters the all-reduce",
            [0, 1, 2, 3],
        ),
        # the step's inputs (step_inputs): the layers of the compress ratio, or with an
        # indexer, that reads them
        (_no_compressed_slots, "no compressed rows' slots", [1, 3]),
        (_compressed_slots_of_other_rows, "no compressed rows' slots", [0, 2]),
        (_no_swa_pages, "no unified KV pool", [0, 1, 2, 3]),
        (_no_unified_pool, "no unified KV pool", [0, 1, 2, 3]),
        (_no_index_k_slots, "no index-K write slots", [0, 2]),
        (_index_k_slots_of_other_rows, "no index-K write slots", [0, 2]),
        (_index_k_positions_of_other_rows, "no index-K write slots", [0, 2]),
        (_index_k_positions_of_another_type, "no index-K write slots", [0, 2]),
        (_index_k_slots_of_another_type, "no index-K write slots", [0, 2]),
    ],
)
def test_a_step_with_one_thing_wrong_runs_those_layers_own_forward(
    world, monkeypatch, caplog, wrong, why, layers
):
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, check="off")
    _same(_step(lm, built), want)  # as it is, every layer is its launches
    assert sorted({i for i, _ in made}) == [0, 1, 2, 3]
    assert not built._stats[1].declined
    made.clear()
    wrong(lm, built)
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    # no launch of those layers, the others' as before, and the reason counted a layer
    assert sorted({i for i, _ in made}) == [i for i in range(4) if i not in layers]
    assert built._stats[1].declined == {why: len(layers)}
    assert _declined_lines(caplog) == [_line(layers[0], why)]


def test_positions_that_are_not_the_steps_rows_run_the_layers_own_forward(
    world, monkeypatch, caplog
):
    lm, built, made, _ = _build(monkeypatch, check="off")
    ids, positions = _inputs()
    why = "positions not the step's rows"
    for other in (
        positions.to(torch.int32),  # another type
        torch.arange(2 * ROWS, dtype=torch.int64)[::2],  # not contiguous
    ):
        assert other.numel() == ROWS
        want = LM(4).forward(ids, other, _fb())
        lm.log.clear()
        with caplog.at_level(logging.INFO):
            _same(built.forward(NS(key=NS(batch_size=1)), ids, other, _fb()), want)
    assert not made and built._stats[1].declined == {why: 8}
    assert _declined_lines(caplog) == [_line(0, why)]


def _calls_of_a_step(layers=4) -> dict:
    """What SGLang's own forward hands each layer at the stand-in step: the layer
    forward's eight arguments, by layer."""
    lm, seen = LM(layers), {}
    for layer in lm.model.layers:
        layer.register_forward_pre_hook(
            lambda m, args, kwargs: seen.__setitem__(m.layer_id, dict(kwargs)),
            with_kwargs=True,
        )
    lm.forward(*_inputs(), _fb())
    names = (
        "positions",
        "hidden_states",
        "input_ids",
        "forward_batch",
        "input_ids_global",
        "prev_residual",
        "prev_post",
        "prev_comb",
    )
    return {i: [kw[n] for n in names] for i, kw in seen.items()}


@pytest.mark.parametrize(
    "why, change",
    [
        (
            "no previous layer's post",
            lambda call: call[:5] + [None, None, None],
        ),
        (
            "the previous layer's post is not the step's rows",
            lambda call: call[:5] + [call[5], call[6][:-1], call[7]],
        ),
        (
            "a hash-routed layer without the rows' token ids",
            lambda call: call[:4] + [None] + call[5:],
        ),
        ("positions not the step's rows", lambda call: [None] + call[1:]),
        ("positions not the step's rows", lambda call: [call[0][:-1]] + call[1:]),
        (
            "the previous layer's post is not the step's rows",
            lambda call: call[:5] + [call[5], None, call[7]],
        ),
    ],
)
def test_a_call_with_one_argument_wrong_is_the_layers_own_forward(
    world, monkeypatch, caplog, why, change
):
    lm, built, made, _ = _build(monkeypatch, check="off")
    forward = _forwards(built)[1]  # (a layer that is not the first, routed by the id)
    call = _calls_of_a_step()[1]
    assert forward.why_not(*call) is None
    own = []
    monkeypatch.setattr(
        forward, "sglang_forward", lambda *args: own.append(args) or "the layer's own"
    )
    wrong = change(call)
    assert forward.why_not(*wrong) == why
    with caplog.at_level(logging.INFO):
        assert forward(*wrong) == "the layer's own"
    assert len(own) == 1 and all(a is b for a, b in zip(own[0], wrong))
    assert not made and built._stats[1].declined == {why: 1}
    assert _declined_lines(caplog) == [_line(1, why)]


def test_a_call_with_a_plan_carries_the_inputs_it_was_read_with(world, monkeypatch):
    """The check's first collective says whether the step has a plan here; a call that
    has one goes on with the inputs that question read, a call that has none with its
    reason."""
    lm, built, made, _ = _build(monkeypatch)
    forward = _forwards(built)[1]
    call = _calls_of_a_step()[1]
    why, given = forward._plan(call)
    assert why is None
    backend, ins, pools, no_plan = given
    assert backend is lm.backend and no_plan is None
    assert ins["metadata"] is lm.backend.forward_metadata
    assert sorted(pools) == [
        "pool:attn_state",
        "pool:unified_kv",
        "pool:unified_kv_rope",
    ]
    assert forward._plan(call[:5] + [None, None, None]) == (
        "no previous layer's post",
        None,
    )
    lm.backend.forward_metadata = None
    assert forward._plan(call) == ("no forward metadata", None)
    assert not made
    # ... and a checked step reads a layer's inputs once: the launches run on what the
    # ranks agreed on
    lm, built, made, _ = _build(monkeypatch)
    read = []
    real = ll.step_inputs
    monkeypatch.setattr(
        ll, "step_inputs", lambda attn, *a: read.append(attn.layer_id) or real(attn, *a)
    )
    _same(_step(lm, built), _reference())
    assert read == [0, 1, 2, 3] and built._stats[1].agreed == {
        i: True for i in range(4)
    }


def test_the_first_steps_report_is_said_once_a_step_shape(world, monkeypatch, caplog):
    def reports():
        return [
            r.getMessage()
            for r in caplog.records
            if "made span launches" in r.getMessage()
        ]

    lm, built, made, _ = _build(monkeypatch, check="off")
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            _step(lm, built)
    assert reports() == [
        "monokernel deepseek_v4_hip: the first eager step of 1 x 7 rows made span "
        "launches post 4 of 4, pre 4 of 4"
    ]
    # a step shape none of whose layers is served has no launches to report
    caplog.clear()
    lm, built, made, _ = _build(
        monkeypatch, check="off", hosts={"missing": ("pre", "post")}
    )
    assert _served(built) == []
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), _reference())
    assert not made and reports() == []


def test_the_check_names_a_tensor_of_another_shape():
    t = torch.ones(ROWS, H)
    assert ll.compare((t[:-1], t, t, t), (t, t, t, t)) == [
        f"ffn_out: shape ({ROWS - 1}, {H}) against ({ROWS}, {H})"
    ]
    assert ll.compare((t, t, t, t.reshape(H, ROWS)), (t, t, t, t)) == [
        f"comb: shape ({H}, {ROWS}) against ({ROWS}, {H})"
    ]
    assert ll.compare((t, t, t, t), (t, t, t, t)) == []


def test_the_check_holds_post_and_comb_by_their_largest_difference():
    """Not by cosine and relative error, which a tensor of values near 1 passes with
    one value far off and one of small values fails for nothing."""
    assert ll.CHECK_BOUNDS["abs_post_comb"] == 0.02
    t = torch.ones(ROWS, H)
    ref = torch.full((ROWS, HC), 8.0)
    off = ref.clone()
    off[3, 1] += 0.03  # cosine 1.000000, relative error 0.0007: one value over 0.02
    assert ll.compare((t, t, off, ref), (t, t, ref, ref)) == ["post: max abs 0.03"]
    assert ll.compare((t, t, ref, off), (t, t, ref, ref)) == ["comb: max abs 0.03"]
    off[3, 1] = ref[3, 1] + 0.015
    assert ll.compare((t, t, off, off), (t, t, ref, ref)) == []
    # small values half as large again: a relative error of 0.5, 0.005 at the most
    small = torch.full((ROWS, HC), 0.01)
    assert ll.compare((t, t, small * 1.5, small * 1.5), (t, t, small, small)) == []
    # ... where the layer's other two tensors are held by cosine and relative error
    assert ll.compare((small * 1.5, t, small, small), (small, t, small, small)) == [
        "ffn_out: cos 1.000000 rel 0.5000"
    ]


def test_a_layer_whose_span_is_not_built_keeps_sglangs_forward(
    world, monkeypatch, caplog
):
    want = _reference()
    with caplog.at_level(logging.WARNING):
        lm, built, made, _ = _build(monkeypatch, hosts={"missing": ("post",)})
    assert "layers on SGLang's own forward: layer 0 at 1 x 7 rows" in caplog.text
    assert "post: post not built" in caplog.text
    assert _served(built) == []
    _same(_step(lm, built), want)
    # every layer is SGLang's own: its front, its compress, its FFN
    assert not made and lm.log.count("front") == 4 and lm.log.count("ffn") == 4


def test_a_span_that_does_not_build_compile_or_prepare_keeps_sglangs_forward(
    world, monkeypatch, caplog
):
    """Whatever a template's groups or binders raise at load, the server starts: those
    layers keep SGLang's forward (logged), the others run their launches."""
    want = _reference()
    with caplog.at_level(logging.WARNING):
        lm, built, made, hosts = _build(monkeypatch, hosts={"broken": ("post",)})
    assert (
        "post: the build failed: ValueError: post: the plan breaks the contract"
        in caplog.text
    )
    assert _served(built) == [] and all(h.compiled == 1 for h in hosts.values())
    _same(_step(lm, built), want)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        lm, built, made, _ = _build(monkeypatch, hosts={"fail_compile": ("pre",)})
    assert "the compile failed: RuntimeError: a compile that fails" in caplog.text
    assert _served(built) == []
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        lm, built, made, _ = _build(
            monkeypatch, hosts={"fail_prepare": {"post": (2,)}}, check="off"
        )
    assert "layer 2 at 1 x 7 rows (the prepare failed: ValueError" in caplog.text
    assert _served(built) == [0, 1, 3]
    _same(_step(lm, built), want)
    # layer 2 between two served layers: SGLang's own, on what layer 1 gave
    assert sorted({i for i, _ in made}) == [0, 1, 3] and lm.log.count("front") == 1


def test_a_host_that_refuses_its_familys_state_keeps_sglangs_forward(
    world, monkeypatch, caplog
):
    """A host's own refusal at attach (the family's state does not fit this variant) is a
    build that failed: agreed across the ranks, the host left out, its layers on SGLang's
    forward. Anything else an attach raises is the family state's exchange: not caught
    (a rank that fails there ends the server's start)."""
    from sgl_amd_mono.deepseek_v4 import span_host

    want = _reference()
    refused = span_host.AttachRefused("post: the family's scratch is 1024 B")
    with caplog.at_level(logging.WARNING):
        lm, built, made, hosts = _build(
            monkeypatch, hosts={"attach_raises": {"post": refused}}
        )
    assert "layers on SGLang's own forward: layer 0 at 1 x 7 rows" in caplog.text
    assert "post: the attach refused: post: the family's scratch is 1024 B" in (
        caplog.text
    )
    assert _served(built) == []
    # the refused host is not compiled (it stays in its family, as on a rank where it
    # attached); the other one was attached and compiled
    by = {k.preset: h for k, h in hosts.items()}
    assert by["post"].dropped == 0 and by["post"].compiled == 0
    assert by["pre"].attached == 1 and by["pre"].compiled == 1
    _same(_step(lm, built), want)
    assert not made
    with pytest.raises(RuntimeError, match="the peers' exchange"):
        _build(
            monkeypatch,
            hosts={"attach_raises": {"pre": RuntimeError("the peers' exchange")}},
        )


def test_a_step_whose_inputs_cannot_be_read_runs_the_layers_forward_and_gives_no_verdict(
    world, monkeypatch, caplog
):
    """Reading a step's inputs raises (an accessor of SGLang's that changed): the first
    step does not fail -- no launch is made, every layer runs its own forward, and the
    check has no verdict from it. The next step, whose inputs can be read, is checked."""
    want = _reference()
    lm, built, made, _ = _build(monkeypatch)
    real = ll.step_inputs

    def raises(attn, backend, forward_batch, rows):
        raise AttributeError("'Pool' object has no attribute 'get_state_pool'")

    monkeypatch.setattr(ll, "step_inputs", raises)
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    assert not made
    why = "the step's inputs: AttributeError: 'Pool' object has no attribute 'get_state_pool'"
    assert built._stats[1].declined == {why: 4} and built._stats[1].agreed == {}
    # the check's ranks declined the step together -- no check line -- and the rank
    # says so, once for the four layers
    assert [
        r.getMessage()
        for r in caplog.records
        if "did not take a call" in r.getMessage()
    ] == [
        "monokernel deepseek_v4_hip: layer 0, 1 x 7 rows: the launches did not take a "
        f"call, and the layer's own forward ran for it ({why}); said at this rank's "
        "first such call, each one is counted"
    ]
    _unswitched(lm)
    monkeypatch.setattr(ll, "step_inputs", real)
    _same(_step(lm, built), want)
    assert built._stats[1].agreed == {i: True for i in range(4)}
    assert sorted({i for i, _ in made}) == [0, 1, 2, 3]


def _unread_lines(caplog) -> list:
    """The (level, layer) of each line a rank logs where, with its layer's verdict,
    it declined a call it could not read."""
    return [
        (r.levelname, int(r.getMessage().split(": layer ")[1].split(",")[0]))
        for r in caplog.records
        if "this rank could not read a call" in r.getMessage()
    ]


@pytest.mark.parametrize("capturing", [False, True])
def test_a_served_step_whose_inputs_cannot_be_read_runs_the_layers_forward(
    world, monkeypatch, caplog, capturing
):
    """A layer with its verdict makes no collective at a step. Where reading the
    step's inputs raises there, the rank runs the layer's own forward for that step
    -- at an eager step and inside a graph capture -- and the step does not fail; a
    step whose inputs can be read runs the launches again. No vote tells the other
    ranks, so the rank says it: one WARNING a layer, with the reason."""
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, check="off")
    monkeypatch.setattr(ll, "_capturing", lambda: capturing)
    real = ll.step_inputs

    def raises(attn, backend, forward_batch, rows):
        raise AttributeError("'Pool' object has no attribute 'get_state_pool'")

    monkeypatch.setattr(ll, "step_inputs", raises)
    why = "the step's inputs: AttributeError: 'Pool' object has no attribute 'get_state_pool'"
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
        assert not made
        assert built._stats[1].declined == {why: 4}
        assert _unread_lines(caplog) == [("WARNING", i) for i in range(4)]
        said = [r.getMessage() for r in caplog.records if "could not read" in r.message]
        assert all(
            f"1 x 7 rows: this rank could not read a call ({why}) and runs the "
            "layer's own forward for it, without a vote" in line
            for line in said
        )
        # once a layer: the same step again is counted, and logs nothing more
        _same(_step(lm, built), want)
        assert built._stats[1].declined == {why: 8}
        assert len(_unread_lines(caplog)) == 4
    _unswitched(lm)
    monkeypatch.setattr(ll, "step_inputs", real)
    _same(_step(lm, built), want)
    assert sorted({i for i, _ in made}) == [0, 1, 2, 3]
    assert built._stats[1].declined == {why: 8}


def test_a_layer_without_its_launches_does_not_say_it_declined_alone(
    world, monkeypatch, caplog
):
    """A layer whose first-step check disagreed launches on no rank: a call of it
    that this rank could not read is counted, and no rank is alone in anything."""
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, check="off")
    (forward,) = [f for _, _, f in built._switches[1] if f.layer_id == 2]
    forward.verdict = False

    def raises(with_indexer):
        raise AttributeError("no quant of the q LoRA")

    lm.model.layers[2].self_attn._q_lora_quant_e8m0 = raises
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    assert sorted({i for i, _ in made}) == [0, 1, 3]
    why = "the call's conditions: AttributeError: no quant of the q LoRA"
    assert built._stats[1].declined == {why: 1}
    assert _unread_lines(caplog) == []


@pytest.mark.parametrize("when", ["at the first step", "at a served step"])
def test_a_call_whose_conditions_cannot_be_read_runs_the_layers_forward(
    world, monkeypatch, caplog, when
):
    """One of a call's conditions raises while it is read (here layer 2's q LoRA
    quant): it does not pass. The step does not fail, layer 2 runs its own forward
    -- without a verdict where that is its first step -- and the other layers run
    their launches."""
    want = _reference()
    lm, built, made, _ = _build(
        monkeypatch, check="first" if when == "at the first step" else "off"
    )

    def raises(with_indexer):
        raise AttributeError("no quant of the q LoRA")

    lm.model.layers[2].self_attn._q_lora_quant_e8m0 = raises
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    assert sorted({i for i, _ in made}) == [0, 1, 3]
    why = "the call's conditions: AttributeError: no quant of the q LoRA"
    assert built._stats[1].declined == {why: 1}
    if when == "at the first step":
        assert built._stats[1].agreed == {0: True, 1: True, 3: True}
        # before a verdict the ranks agree on it in the check's first collective:
        # no rank is alone in it, and the line of a rank that is says nothing here
        assert _unread_lines(caplog) == []
    else:
        assert _unread_lines(caplog) == [("WARNING", 2)]
    _unswitched(lm)
    # the next step, on which the condition can be read: layer 2's launches
    del lm.model.layers[2].self_attn._q_lora_quant_e8m0
    made.clear()
    _same(_step(lm, built), want)
    assert sorted({i for i, _ in made}) == [0, 1, 2, 3]
    if when == "at the first step":
        assert built._stats[1].agreed == {i: True for i in range(4)}


def test_the_builds_agreements_do_not_depend_on_what_this_rank_refused(
    world, monkeypatch
):
    """A rank whose host refused at attach makes the build's agreements the other ranks
    make, in their order and over the same keys: only its answers differ."""
    from sgl_amd_mono.deepseek_v4 import span_host

    def agreements(hosts):
        asked, real = [], ll._drop_unless_everywhere

        def agree(hosts_, missing, keys, group, why):
            asked.append((why, len(keys)))
            return real(hosts_, missing, keys, group, why)

        monkeypatch.setattr(ll, "_drop_unless_everywhere", agree)
        try:
            _build(monkeypatch, hosts=hosts)
        finally:
            monkeypatch.setattr(ll, "_drop_unless_everywhere", real)
        return asked

    healthy = agreements({})
    assert [why for why, _ in healthy] == [
        "not built on another rank",
        "not attached on another rank",
        "not compiled on another rank",
    ]
    assert len({n for _, n in healthy}) == 1
    refused = {"attach_raises": {"post": span_host.AttachRefused("too small")}}
    assert agreements(refused) == healthy


def test_a_host_not_built_on_every_rank_leaves_its_family(monkeypatch):
    """A key another rank did not build is dropped here too, and its host leaves its
    family (the family's state is sized by its variants: alike on every rank)."""

    class H:
        dropped = False

        def drop(self):
            self.dropped = True

    a, b = H(), H()
    hosts, missing = {"k1": a, "k2": b}, {}
    monkeypatch.setattr(ll, "_agree_each", lambda flags, group: [True, False])
    ll._drop_unless_everywhere(
        hosts, missing, ["k1", "k2"], None, "not built elsewhere"
    )
    assert hosts == {"k1": a} and b.dropped and not a.dropped
    assert missing == {"k2": "not built elsewhere"}


# ---------------------------------------------------------------------------------
# the first-step check
# ---------------------------------------------------------------------------------
def test_the_first_step_check_keeps_a_layer_that_disagrees_on_sglangs_forward(
    world, monkeypatch, caplog
):
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, hosts={"noise": {"post": 0.5}})
    with caplog.at_level(logging.WARNING):
        _same(_step(lm, built), want)  # the reference's tuple goes on
    assert caplog.text.count("first-step check DISAGREES") == 4
    assert "the layer keeps SGLang's own forward" in caplog.text
    assert built._stats[1].agreed == {i: False for i in range(4)}
    made.clear()
    _same(_step(lm, built), want)
    _same(_step(lm, built), want)
    assert not made
    assert built._stats[1].declined["the first-step check disagreed"] == 8
    # the whole layer is SGLang's again: its front, its compress, its FFN
    assert lm.log.count("front") == 4 and lm.log.count("ffn") == 4
    _unswitched(lm)


def test_a_layer_that_agrees_stays_on_its_launches_beside_one_that_does_not(
    world, monkeypatch, caplog
):
    want = _reference()
    lm, built, made, hosts = _build(monkeypatch)
    for key, host in hosts.items():  # the post launch of the plain HCA layers: off
        if key.preset == "post" and key.ratio == 128 and not key.hash_route:
            host.noise = 0.5
    with caplog.at_level(logging.WARNING):
        _same(_step(lm, built), want)
    assert built._stats[1].agreed == {0: True, 1: True, 2: True, 3: False}
    made.clear()
    _same(_step(lm, built), want)
    assert sorted({i for i, _ in made}) == [0, 1, 2] and lm.log.count("front") == 1


def test_a_failing_launch_is_a_disagreement(world, monkeypatch, caplog):
    want = _reference()
    lm, built, made, _ = _build(monkeypatch, hosts={"fail": ("post",)})
    with caplog.at_level(logging.WARNING):
        _same(_step(lm, built), want)
    assert "RuntimeError: a launch that fails" in caplog.text
    assert not any(built._stats[1].agreed.values())


def test_a_family_whose_launch_check_fails_is_off_for_every_layer(
    world, monkeypatch, caplog
):
    want = _reference()
    fam = {"bad": None, "checks": []}
    lm, built, made, _ = _build(
        monkeypatch, hosts={"family": fam, "family_fails_at": 2}
    )
    with caplog.at_level(logging.WARNING):
        _same(_step(lm, built), want)
    # layers 0 and 1 agree; layer 2's check finds the families off (on every rank: the
    # host's verdict is agreed), layer 3 no longer launches them
    assert fam["checks"] == [0, 0, 1, 1, 2, 2]
    assert sorted({i for i, _ in made}) == [0, 1, 2]
    stats = built._stats[1]
    assert stats.agreed == {0: True, 1: True, 2: False}
    assert "launch epochs differ between the ranks" in caplog.text
    made.clear()
    _same(_step(lm, built), want)  # layers that agreed decline too: the family is off
    assert not made and stats.declined["a span family is off"] == 1 + 4


def test_where_every_call_is_checked_the_moes_output_is_held_row_by_row():
    # a row the router sends to another expert (rel ~0.2, cos ~0.98) passes; a wrong layout does not
    torch.manual_seed(3)
    ref = torch.randn(ROWS, 64, dtype=torch.float32)
    flipped = ref.clone()
    flipped[2] = flipped[2] * 0.85 + 0.2 * torch.randn(64)  # one row routed elsewhere
    tup = lambda t: (t, None, None, None)  # noqa: E731
    assert ll.compare(tup(flipped), tup(ref))  # whole-tensor bounds: off
    assert ll.compare(tup(flipped), tup(ref), routed=("ffn_out",)) == []
    # every row off (a wrong pointer): caught either way
    garbage = torch.randn(ROWS, 64)
    assert ll.compare(tup(garbage), tup(ref), routed=("ffn_out",))
    # most rows a little off (4 of 7 outside the bounds, though above the floor): caught
    most = ref.clone()
    for r in range(4):
        most[r] = most[r] * 0.9 + 0.15 * torch.randn(64)
    bad = ll.compare(tup(most), tup(ref), routed=("ffn_out",))
    assert bad and "rows within bounds 3/7 (need 4)" in bad[0]
    # a NaN row: not finite
    nan = ref.clone()
    nan[5, 7] = float("nan")
    assert "not finite" in ll.compare(tup(nan), tup(ref), routed=("ffn_out",))[0]
    # in SGLang's output too: the row's cosine is NaN there, below no bound
    said = ll.compare(tup(ref), tup(nan), routed=("ffn_out",))
    assert said == ["ffn_out: SGLang's values are not finite"]
    # the residual is not routed: held as a whole tensor still
    assert ll.compare(
        (None, flipped, None, None), (None, ref, None, None), routed=("ffn_out",)
    )
    # two all-zero tensors (a graph capture's warmup rows) are equal
    zero = torch.zeros(ROWS, 64)
    assert ll.compare(tup(zero), tup(zero.clone())) == []


NAMES = ("ffn_out", "residual", "post", "comb")


def _four(seed=5):
    """A layer's four outputs, as the check compares them."""
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(ROWS, 64, generator=g),
        torch.randn(ROWS, 4, 64, generator=g),
        torch.randn(ROWS, 4, generator=g),
        torch.randn(ROWS, 4, 4, generator=g),
    )


@pytest.mark.parametrize("at", range(4), ids=NAMES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("side", ["the launches'", "SGLang's", "both"])
def test_a_value_that_is_not_finite_on_either_side_fails_the_check(at, value, side):
    """No comparison with a NaN is true: a NaN in SGLang's output would pass every
    bound, and an infinite one makes the cosine and the relative error NaN. Either
    side's is refused before any measure, in each of the four outputs, by name."""
    ref = _four()
    assert ll.compare(tuple(t.clone() for t in ref), ref) == []
    mine, theirs = [t.clone() for t in ref], [t.clone() for t in ref]
    for out in (
        (mine, theirs) if side == "both" else (mine if "launches" in side else theirs,)
    ):
        out[at].view(-1)[3] = value
    who = "the launches' and SGLang's" if side == "both" else side
    want = [f"{NAMES[at]}: {who} values are not finite"]
    assert ll.compare(tuple(mine), tuple(theirs)) == want
    # row by row too (the MoE's output where every call is checked)
    assert ll.compare(tuple(mine), tuple(theirs), routed=("ffn_out",)) == want


def test_the_checks_bounds_are_the_specs():
    from sgl_amd_mono.deepseek_v4 import spec

    assert ll.CHECK_BOUNDS["cos"] == spec.NUMERICS.bound("layer.x_out.cosine")
    assert ll.CHECK_BOUNDS["rel"] == spec.NUMERICS.bound("layer.x_out.rel")
    # the compress state rows: one bf16 step of a value at the most, and the kernel
    # test holds the launch's rows to that number
    from pathlib import Path

    assert spec.NUMERICS.bound("attn.kv_score.rel") == 2.0**-7
    kernels = Path(__file__).resolve().parents[1] / "kernels/deepseek_v4"
    assert "\nKV_SCORE_REL = 2.0**-7\n" in (kernels / "attn_ref.py").read_text()
    assert "<= ref.KV_SCORE_REL" in (kernels / "check_attn_comp.py").read_text()


def test_a_layer_that_agrees_logs_what_the_check_measured(world, monkeypatch, caplog):
    want = _reference()
    lm, built, made, _ = _build(monkeypatch)
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    line = [
        r
        for r in caplog.text.splitlines()
        if "first-step check agrees on every rank" in r
    ][0]
    assert (
        "(this rank: ffn_out cos 1.000000 rel 0.0000 rows off 0/7; residual cos" in line
    )
    assert "post max abs 0" in line and "comb max abs 0" in line
    # and last, the residual streams the tuple stands for: the spec's numerics
    assert line.endswith("; x_out cos 1.000000 rel 0.0000 rows off 0/7)")
    text = ll.closeness((torch.ones(ROWS, 4), None), (torch.ones(ROWS, 4) * 1.01, None))
    assert text.startswith("ffn_out cos 1.000000 rel 0.0099 rows off 0/7")
    assert "x_out" not in text  # not the layer's 4-tuple: no streams to measure


def test_a_warm_up_steps_check_says_that_no_value_was_compared(
    world, monkeypatch, caplog
):
    """A graph capture's warm-up step: the embedding is all zero, and so are the MoE's
    output and the residual stream on both sides. The check still runs every launch
    (shapes, plans, a launch that fails), but compares no value, and its line says so
    instead of a closeness."""
    here = sys.modules[__name__]
    monkeypatch.setattr(LM, "zero_rows", True)
    # ... and, as in SGLang's warm-up, the sums over the ranks return zeros: the
    # attention's output and the MoE's, on SGLang's side and in the launches
    monkeypatch.setattr(here, "wo", lambda xq, xs: torch.zeros_like(xq))
    monkeypatch.setattr(here, "moe", lambda x, ids: torch.zeros_like(x))
    monkeypatch.setattr(MoE, "forward", lambda self, x, *a, **k: torch.zeros_like(x))
    want = _reference()
    lm, built, made, _ = _build(monkeypatch)
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    lines = _check_lines(caplog.text)
    assert len(lines) == 4 and len(made) == 8  # every layer's two launches ran
    first = lines[0]
    assert "first-step check agrees on every rank (this rank: an all-zero step (a " in (
        first
    )
    assert "the values were not compared -- shapes, plans, finiteness and the " in first
    assert (
        "ffn_out all zero on both sides: not compared; residual all zero on both "
        in (first)
    )
    assert " cos " not in first and " rel " not in first
    assert "post max abs " in first and "comb max abs " in first  # constants: compared
    assert built._stats[1].agreed == {i: True for i in range(4)}
    # a launch that writes a value where the reference has none is still caught
    caplog.clear()
    lm, built, made, _ = _build(monkeypatch, hosts={"fail": ("post",)})
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    assert caplog.text.count("first-step check DISAGREES") == 4
    # ... and a tensor that is zero on one side alone is a comparison, with its numbers
    text = ll.closeness(
        (torch.ones(ROWS, 4), None),
        (torch.zeros(ROWS, 4), None),
        names=("ffn_out", "r"),
    )
    assert text.startswith("ffn_out cos 1.000000 rel ") and "not compared" not in text


def test_the_streams_a_tuple_stands_for_are_sglangs_deferred_post():
    # R'[i] = post[i] * x + sum_j comb[j][i] * R[j], row by row
    g = torch.Generator().manual_seed(5)
    x = torch.randn(ROWS, H, generator=g).to(BF16)
    residual = torch.randn(ROWS, HC, H, generator=g).to(BF16)
    post = torch.rand(ROWS, HC, generator=g)
    comb = torch.rand(ROWS, HC, HC, generator=g)
    got = ll.streams_out((x, residual, post, comb))
    assert got.dtype == torch.float64 and tuple(got.shape) == (ROWS, HC, H)
    for s in range(ROWS):
        for i in range(HC):
            want = post[s, i].double() * x[s].double() + sum(
                comb[s, j, i].double() * residual[s, j].double() for j in range(HC)
            )
            assert torch.allclose(got[s, i], want, rtol=1e-12, atol=1e-12)
    # anything else than the four tensors of those shapes has no streams
    assert ll.streams_out((x, residual, post, None)) is None
    assert ll.streams_out((x, residual, post)) is None
    assert ll.streams_out((x, residual, post, comb[:, :, :2])) is None
    assert ll.streams_out((x[:, :8], residual, post, comb)) is None
    # ... of other dimensions: a post that is one row's, an x that is a stack of rows
    assert ll.streams_out((x, residual, post[0], comb)) is None
    assert ll.streams_out((x.unsqueeze(-1), residual, post, comb)) is None
    assert ll.streams_out((x[0], residual, post, comb)) is None
    # a post off by 10% in one stream moves x_out and none of the tuple's other tensors
    moved = post.clone()
    moved[:, 0] *= 1.1
    text = ll.closeness((x, residual, moved, comb), (x, residual, post, comb))
    pieces = dict(p.split(" ", 1) for p in text.split("; "))
    assert (
        pieces["ffn_out"]
        == pieces["residual"]
        == "cos 1.000000 rel 0.0000 rows off 0/7"
    )
    assert pieces["comb"] == "max abs 0" and pieces["post"].startswith("max abs 0.")
    assert not pieces["x_out"].startswith("cos 1.000000 rel 0.0000")
    assert list(pieces) == ["ffn_out", "residual", "post", "comb", "x_out"]


# ---------------------------------------------------------------------------------
# the every-call check (the repository's check hook, on real rows)
# ---------------------------------------------------------------------------------
def test_every_call_check_logs_a_disagreement_and_keeps_the_layer_checked(
    world, monkeypatch, caplog
):
    want = _reference()
    lm, built, made, _ = _build(
        monkeypatch, check="every", hosts={"noise": {"post": 0.5}}
    )
    for _ in range(3):
        with caplog.at_level(logging.WARNING):
            # every checked call returns the reference's tuple
            _same(_step(lm, built), want)
    assert caplog.text.count("first-step check DISAGREES") == 12  # 4 layers x 3 steps
    assert (
        "every-call check: the layer stays on its launches and checked; logged only"
        in caplog.text
    )
    assert "keeps SGLang's own forward" not in caplog.text
    # a disagreement's line says what the rank measured as well, the streams out last
    line = [r for r in caplog.text.splitlines() if "check DISAGREES" in r][0]
    assert "); measured: ffn_out cos " in line and "; x_out cos " in line
    assert line.endswith(
        "; every-call check: the layer stays on its launches and checked; logged only"
    )
    # nothing dropped: the launches ran on every step
    assert sorted(made).count((1, "post")) == 3 and sorted(made).count((2, "pre")) == 3
    stats = built._stats[1]
    assert stats.checks == {(i, False): 3 for i in range(4)}
    assert "the first-step check disagreed" not in stats.declined


def test_every_call_check_holds_the_moes_output_row_by_row(world, monkeypatch, caplog):
    # one row of ffn_out off as a routing flip leaves it (rel ~0.2 in a row): agrees, and the log says rows off 1/7
    want = _reference()
    lm, built, made, hosts = _build(monkeypatch, check="every")
    run = ll.LayerForward._run

    def one_row_off(self, *args, **kw):
        out = run(self, *args, **kw)
        if not self._ran:
            return out
        ffn = out[0].clone()
        ffn[3] = (ffn[3].float() * 0.85 + 0.2 * ffn[3].float().abs().mean()).to(
            ffn.dtype
        )
        return (ffn,) + tuple(out[1:])

    monkeypatch.setattr(ll.LayerForward, "_run", one_row_off)
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    assert (
        "first-step check agrees on every rank (this rank: ffn_out cos" in caplog.text
    )
    assert "rows off 1/7" in caplog.text
    assert built._stats[1].checks == {(i, True): 1 for i in range(4)}


def _check_lines(text):
    return [r for r in text.splitlines() if "first-step check" in r]


def test_every_call_check_says_the_rows_the_two_routers_picked_differently_for(
    world, monkeypatch, caplog
):
    want = _reference()
    # both routers pick alike: every row is of the one kind
    lm, built, made, _ = _build(monkeypatch, check="every")
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    lines = _check_lines(caplog.text)
    ones, zeros = ",".join(["1.000000"] * 7), ",".join(["0.0000"] * 7)
    # (the stand-in gate scores every expert alike: no gap, and the bound is its slack)
    gaps, bounds = ",".join(["0.00000"] * 7), ",".join(["0.00010"] * 7)
    assert len(lines) == 4 and all(
        line.endswith(
            "; x_out cos 1.000000 rel 0.0000 rows off 0/7; route rows differ 0/7; "
            "ffn_out_same_route cos 1.000000 rel 0.0000 rows off 0/7; "
            "x_out_same_route cos 1.000000 rel 0.0000 rows off 0/7; "
            "rows routed differently none; "
            f"ffn_out_rows cos {ones} rel {zeros}; x_out_rows cos {ones} rel {zeros}; "
            f"route_gap_rows ours {gaps} ref {gaps} bound {bounds}; route_picks ours ok)"
        )
        for line in lines[2:]
    )
    # (the first two layers are routed by the token id: they have no scores)
    assert all(
        line.endswith(
            f"x_out_rows cos {ones} rel {zeros}; "
            "route_gap_rows none (a layer routed by the token id))"
        )
        for line in lines[:2]
    )
    _unswitched(lm)
    # two rows whose router picks one other expert, their MoE's output off with it:
    # the rows are counted, and each kind's rows are measured apart
    caplog.clear()
    lm, built, made, _ = _build(
        monkeypatch, check="every", hosts={"other_route": (1, 4)}
    )
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    lines = _check_lines(caplog.text)
    assert len(lines) == 4
    seven = r"((?:[01]\.\d+,){6}[01]\.\d+)"
    said = re.compile(
        r"; route rows differ 2/7; "
        r"ffn_out_same_route cos 1\.000000 rel 0\.0000 rows off 0/5; "
        r"x_out_same_route cos 1\.000000 rel 0\.0000 rows off 0/5; "
        r"ffn_out_other_route cos 0\.9999\d\d rel 0\.1[45]\d\d rows off 2/2; "
        r"x_out_other_route cos [01]\.\d{6} rel 0\.0\d{3} rows off [02]/2; "
        r"rows routed differently 1,4; "
        rf"ffn_out_rows cos {seven} rel {seven}; x_out_rows cos {seven} rel {seven}; "
        r"route_gap_rows (?:none \(a layer routed by the token id\)|ours (?:0\.00000,){6}"
        r"0\.00000 ref (?:0\.00000,){6}0\.00000 bound (?:0\.00010,){6}0\.00010; "
        r"route_picks ours ok)\)$"
    )
    for line in lines:
        assert "agrees on every rank (this rank: ffn_out cos " in line
        found = said.search(line)
        assert found, line
        # the rows are the step's, in its order: the two routed differently are the
        # two that are off, each tensor's cosines before its relative errors
        ffn_cos, ffn_rel, x_cos, x_rel = (
            [float(v) for v in group.split(",")] for group in found.groups()
        )
        for row in range(7):
            if row in (1, 4):
                assert 0.9999 <= ffn_cos[row] <= 1.0 and 0.14 <= ffn_rel[row] < 0.16
                assert 0.99 <= x_cos[row] <= 1.0 and 0.0 < x_rel[row] < 0.1
            else:
                assert (ffn_cos[row], ffn_rel[row]) == (1.0, 0.0)
                assert (x_cos[row], x_rel[row]) == (1.0, 0.0)
    _unswitched(lm)
    assert built._stats[1].checks == {(i, True): 1 for i in range(4)}


def test_every_call_check_says_when_it_did_not_see_both_routers_picks(
    world, monkeypatch, caplog
):
    want = _reference()
    # a launch that gives no picks
    lm, built, made, _ = _build(monkeypatch, check="every", hosts={"no_picks": True})
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), want)
    lines = _check_lines(caplog.text)
    assert len(lines) == 4 and all(
        line.endswith("; route not seen (the launch gave no picks))") for line in lines
    )
    # an MoE that hands its experts no ids (a router inside the experts' kernel)
    caplog.clear()
    lm, built, made, _ = _build(monkeypatch, check="every")
    monkeypatch.setattr(
        MoE,
        "forward",
        lambda self, x, *a, input_ids_global=None, **k: (
            (self.experts(x, NS()).float() + input_ids_global.float().unsqueeze(1)).to(
                BF16
            )
            if self.is_hash
            else self.experts(x, NS())
        ),
    )
    with caplog.at_level(logging.INFO):
        _same(_step(lm, built), _reference())
    lines = _check_lines(caplog.text)
    assert len(lines) == 4 and all(
        line.endswith("; route not seen (SGLang's experts were handed no picks))")
        for line in lines
    )
    _unswitched(lm)


def test_the_serving_tests_judgement_reads_the_every_call_checks_lines(
    world, monkeypatch, caplog
):
    """``test/e2e/deepseek_v4_check_log.py`` reads the check server's log (its own
    unit tests try it on a server's lines): held here to the lines this code writes."""
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "e2e/deepseek_v4_check_log.py"
    spec = spec_from_file_location("deepseek_v4_check_log", path)
    cl = module_from_spec(spec)
    spec.loader.exec_module(cl)
    want = _reference()

    def read(**hosts):
        caplog.clear()
        lm, built, made, _ = _build(monkeypatch, check="every", hosts=hosts)
        with caplog.at_level(logging.INFO):
            _same(_step(lm, built), want)
        _unswitched(lm)
        said = [r.getMessage() for r in caplog.records]
        # (a server's line begins with its date, rank and process)
        return cl.parse(
            "".join(
                f"[2026-12-16 10:11:26 TP0 PID1] {line}\n"
                for line in said
                if "first-step check" in line
            )
        )

    # two rows whose router picks one other expert
    lines = read(other_route=(1, 4))
    assert [ln["layer"] for ln in lines] == [0, 1, 2, 3]
    for ln in lines:
        assert ln["ok"] and ln["why"] is None and not ln["unseen"]
        assert (ln["routed"], ln["rows"]) == (2, 7)
        assert ln["ffn"][2] == 2 and 0.99 < ln["ffn"][0] < 1.0
        assert ln["residual"] == (1.0, 0.0, 0) and ln["x"] is not None
        assert (ln["post"], ln["comb"]) == (0.0, 0.0)
        # which rows, and the two tensors row by row
        assert ln["other"] == [1, 4]
        assert [len(v) for v in ln["ffn_rows"] + ln["x_rows"]] == [7] * 4
        assert [rel > 0.05 for rel in ln["ffn_rows"][1]] == [
            row in (1, 4) for row in range(7)
        ]
        assert [rel > 0 for rel in ln["x_rows"][1]] == [
            row in (1, 4) for row in range(7)
        ]
        assert min(ln["ffn_rows"][0]) > 0.9999 and min(ln["x_rows"][0]) > 0.99
    # the route held to SGLang's rule: a layer routed by the token id says it has no
    # scores, a layer the gate routes carries each row's gaps, bound and picks
    assert [ln["gap_none"] for ln in lines] == [True, True, False, False]
    for ln in lines[:2]:
        assert ln["gap"] is None and ln["picks"] is None and not ln["gap_unseen"]
    for ln in lines[2:]:
        assert ln["gap"] == [0.0] * 7 and ln["gap_ref"] == [0.0] * 7
        assert ln["gap_bound"] == [0.0001] * 7 and ln["picks"] is True

    def judged(lines):
        """The judgement of these lines as eight ranks', as the serving test asks."""
        bad, facts = cl.judge(
            [dict(ln, rank=r) for ln in lines for r in range(8)],
            {"cos": 0.999, "rel": 0.05},
            range(4),
            8,
            (0, 1),
        )
        return {b.split(":")[0] for b in bad}, facts

    # it takes these lines whole: what it refuses them for is what they say (two rows
    # of seven routed differently on every rank, in the token-routed layers too)
    conditions, facts = judged(lines)
    assert conditions == {"D", "S6", "S7"} and facts["calls"] == 4
    assert facts["gap_worst"] == 0.0 and facts["x_alike_worst"] == [1.0, 0.0]
    # a call that disagrees: what the rank says of itself, then what it measured. A
    # post launch that is off in the residual too gives more than rows of the MoE's
    # output for its reason, which the judgement does not take
    lines = read(noise={"post": 0.5})
    assert len(lines) == 4 and not any(ln["ok"] for ln in lines)
    for ln in lines:
        assert ln["why"].startswith("ffn_out: rows within bounds 0/7 (need 4), ")
        assert "; residual: cos " in ln["why"] and not cl.ROWS.fullmatch(ln["why"])
        assert ln["ffn"][2] == 7 and ln["residual"][1] > 0.4 and ln["x"] is not None
    # a launch that gives no picks
    lines = read(no_picks=True)
    assert len(lines) == 4
    assert all(ln["unseen"] and ln["routed"] is None for ln in lines)
    assert all(
        ln["other"] is None and ln["ffn_rows"] is None and ln["x_rows"] is None
        for ln in lines
    )
    # every row routed alike: no row is named
    lines = read()
    assert len(lines) == 4 and all(ln["other"] == [] for ln in lines)
    assert all(ln["ffn_rows"] == ([1.0] * 7, [0.0] * 7) for ln in lines)
    # ... and such lines pass the judgement as they are written
    conditions, facts = judged(lines)
    assert conditions == set() and facts["alike"] == 4 and facts["alike_rows"] == 28


def test_every_call_check_sees_the_picks_on_either_way_into_sglangs_experts(
    world, monkeypatch, caplog
):
    # SGLang's MoE reaches its experts by the module's call, by ``forward_impl`` or by
    # ``forward_deferred_finalize`` (its dual-stream forward), the router's output by
    # position or by keyword
    def impl(self, x, topk_output, pre_quant_input=None):
        return Experts.forward(self, x, topk_output)

    for entry in ll.EXPERTS_ENTRIES[1:]:
        monkeypatch.setattr(Experts, entry, impl, raising=False)

        def by_entry(self, x, *a, input_ids_global=None, entry=entry, **k):
            out = getattr(self.experts, entry)(x, topk_output=NS(topk_ids=picks_of(x)))
            if self.is_hash:
                out = (out.float() + input_ids_global.float().unsqueeze(1)).to(BF16)
            return out

        monkeypatch.setattr(MoE, "forward", by_entry)
        want = _reference()
        lm, built, made, _ = _build(monkeypatch, check="every")
        caplog.clear()
        with caplog.at_level(logging.INFO):
            _same(_step(lm, built), want)
        lines = _check_lines(caplog.text)
        assert len(lines) == 4, entry
        assert all("; route rows differ 0/7; " in r for r in lines), entry
        _unswitched(lm)


def test_a_first_step_check_does_not_touch_sglangs_experts(world, monkeypatch, caplog):
    # a server's own check (no hook): the reference forward runs as SGLang made it,
    # and the log holds no route item
    lm, built, made, _ = _build(monkeypatch)
    seen = []
    forward = Experts.forward

    def recording(self, x, top):
        seen.append(set(vars(self)) & {"forward", "forward_impl"})
        return forward(self, x, top)

    monkeypatch.setattr(Experts, "forward", recording)
    with caplog.at_level(logging.INFO):
        _step(lm, built)
    assert seen == [set()] * 4 and "route" not in caplog.text


def _routes(seed=3, experts=40, rows=5):
    """A gate, rows, and the rows' exact choices by SGLang's rule in float64."""
    g = torch.Generator().manual_seed(seed)
    gate = NS(
        weight=(torch.randn(experts, H, generator=g) * 0.3).to(BF16),
        e_score_correction_bias=torch.randn(experts, generator=g) * 0.05,
    )
    x = torch.randn(rows, H, generator=g).to(BF16)
    logits = x.double() @ gate.weight.double().T
    choice = torch.nn.functional.softplus(logits).sqrt()
    choice = choice + gate.e_score_correction_bias.double()
    top = choice.topk(7, dim=1)
    shared = torch.full((rows, 1), experts)
    # the best six in an order of their own, then the shared expert's slot
    best = torch.cat([top.indices[:, :6].flip(1), shared], dim=1)
    return gate, x, logits, top, best


def test_route_gaps_hold_a_route_to_sglangs_rule_on_its_own_rows():
    import math

    gate, x, logits, top, best = _routes()
    lead = top.values[:, 5] - top.values[:, 6]  # the sixth's lead over the seventh
    gap, bound, wrong = ll.route_gaps(x, gate, best.to(torch.int32))
    # the best six: under zero by that lead
    assert wrong is None and bool((gap < 0).all())
    assert torch.allclose(gap, -lead, rtol=0, atol=1e-12)

    # the row's own bound: half a bf16 step of each of the two logits at the cut times
    # the rule's slope there, and the slack
    def eps(v):
        v = float(v)
        step = 2.0 ** (math.floor(math.log2(abs(v))) - 7)
        slope = (1 / (1 + math.exp(-v))) / (2 * math.sqrt(math.log1p(math.exp(v))))
        return 0.5 * step * slope

    for r in range(x.shape[0]):
        p, q = int(top.indices[r, 5]), int(top.indices[r, 6])
        want = eps(logits[r, p]) + eps(logits[r, q]) + ll.ROUTE_SLACK
        assert abs(float(bound[r]) - want) < 1e-12
    assert ll.ROUTE_SLACK == 1e-4 and bool((bound > ll.ROUTE_SLACK).all())
    # the seventh in the sixth's place: over zero by as much, and that row alone
    swapped = best.clone()
    swapped[2, 0] = top.indices[2, 6]
    gap2, _, wrong = ll.route_gaps(x, gate, swapped)
    assert wrong is None and abs(float(gap2[2] - lead[2])) < 1e-12
    assert torch.equal(gap2[[0, 1, 3, 4]], gap[[0, 1, 3, 4]])
    # the row's best dropped for the seventh: the gap is the best's lead over the
    # seventh -- a rule on the worst pick alone would see a pick just under the cut
    dropped = best.clone()
    dropped[1, 5] = top.indices[1, 6]
    gap3, _, _ = ll.route_gaps(x, gate, dropped)
    assert abs(float(gap3[1] - (top.values[1, 0] - top.values[1, 6]))) < 1e-12
    assert float(gap3[1]) > float(lead[1])
    # a gate without a bias: the rule's score alone
    plain = NS(weight=gate.weight)
    score = torch.nn.functional.softplus(logits).sqrt()
    top6 = score.topk(7, dim=1)
    picks = torch.cat([top6.indices[:, :6], best[:, 6:]], dim=1)
    gap4, _, _ = ll.route_gaps(x, plain, picks)
    assert torch.allclose(
        gap4, top6.values[:, 6] - top6.values[:, 5], rtol=0, atol=1e-12
    )
    # what is wrong with the picks: an expert twice, the shared slot not last, an id
    # past the gate's experts among the routed picks
    said = "not 6 different routed experts and then the shared expert's slot"
    twice = best.clone()
    twice[3, 1] = twice[3, 0]
    assert ll.route_gaps(x, gate, twice)[2] == f"rows 3: {said}"
    assert ll.route_gaps(x, gate, best.flip(1))[2] == f"rows 0,1,2,3,4: {said}"
    past = best.clone()
    past[4, 2] = 43
    assert ll.route_gaps(x, gate, past)[2] == f"rows 4: {said}"
    # what does not go together
    for bad in (
        (None, gate, best),
        (x, NS(), best),
        (x, gate, None),
        (x[:, :-1], gate, best),
        (x, gate, best[:3]),
        (x, gate, best[:, :1]),
    ):
        with pytest.raises(ValueError):
            ll.route_gaps(*bad)
    steps = ll._bf16_step(torch.tensor([0.0, 1.0, 1.5, 2.0, -3.0, 0.4]).double())
    assert steps.tolist() == [0.0, 2.0**-7, 2.0**-7, 2.0**-6, 2.0**-6, 2.0**-9]


def test_by_gap_says_each_sides_route_on_its_own_rows():
    gate, x, _, top, best = _routes()
    # SGLang's gate reads rows of its own (its boundary's): its best six of those
    x_ref = (x.float() + 0.3 * x.float().flip(0)).to(BF16)
    choice = torch.nn.functional.softplus(x_ref.double() @ gate.weight.double().T)
    choice = choice.sqrt() + gate.e_score_correction_bias.double()
    best_ref = torch.cat([choice.topk(6, dim=1).indices, best[:, 6:]], dim=1)
    moe = NS(is_hash=False, gate=gate)
    ours = best.clone()
    ours[2, 0] = top.indices[2, 6]  # the launch took a row's seventh for its sixth

    def each(t):
        return ",".join(f"{v:.5f}" for v in t.tolist())

    gap, bound, _ = ll.route_gaps(x, gate, ours)
    ref_gap, ref_bound, _ = ll.route_gaps(x_ref, gate, best_ref)
    text = ll.by_gap(moe, x, ours, x_ref, best_ref)
    assert text == (
        f"route_gap_rows ours {each(gap)} ref {each(ref_gap)} bound {each(bound)}; "
        "route_picks ours ok"
    )
    # each side's figures are its own: the launch's picks on the rows the launch's
    # router read, SGLang's on the rows its gate read, the bound the launch's rows'
    assert float(gap[2]) > 0 and bool((ref_gap < 0).all())
    assert each(ll.route_gaps(x_ref, gate, ours)[0]) != each(gap)
    assert each(ll.route_gaps(x, gate, best_ref)[0]) != each(ref_gap)
    assert each(ref_bound) != each(bound)
    # the launch's picks that are not a row's six and the shared slot are said
    twice = ours.clone()
    twice[3, 1] = twice[3, 0]
    assert ll.by_gap(moe, x, twice, x_ref, best_ref).endswith(
        "; route_picks ours rows 3: not 6 different routed experts and then the "
        "shared expert's slot"
    )
    # ... SGLang's are not held
    assert ll.by_gap(moe, x, ours, x_ref, best_ref.flip(1)).endswith(
        "; route_picks ours ok"
    )
    # a layer routed by the token id has no scores; a side that was not seen
    assert ll.by_gap(NS(is_hash=True, gate=gate), x, ours, x_ref, best_ref) == (
        "route_gap_rows none (a layer routed by the token id)"
    )
    assert ll.by_gap(moe, None, ours, x_ref, best_ref) == (
        "route_gap_rows not seen (the launch: no rows)"
    )
    assert ll.by_gap(moe, x, ours, None, best_ref) == (
        "route_gap_rows not seen (SGLang: no rows)"
    )
    assert ll.by_gap(NS(is_hash=False), x, ours, x_ref, best_ref) == (
        "route_gap_rows not seen (the launch: no gate weight)"
    )


def test_same_picks_holds_two_routers_rows_as_sets():
    mine = torch.tensor([[5, 1, 384], [2, 3, 384], [7, 8, 384]], dtype=torch.int32)
    theirs = torch.tensor([[1, 5, 384], [2, 4, 384], [384, 8, 7]])
    assert ll.same_picks(mine, theirs).tolist() == [True, False, True]
    assert ll.same_picks(None, theirs) == "the launch gave no picks"
    assert ll.same_picks(mine, None) == "SGLang's experts were handed no picks"
    assert ll.same_picks(mine, theirs[:, :2]) == "picks of (3, 3) against (3, 2)"
    # by_route says what it was given: no rows of a kind, no item of that kind
    g = torch.Generator().manual_seed(7)
    tup = (
        torch.randn(3, H, generator=g).to(BF16),
        torch.randn(3, HC, H, generator=g).to(BF16),
        torch.rand(3, HC, generator=g),
        torch.rand(3, HC, HC, generator=g),
    )
    rows = (
        "; ffn_out_rows cos 1.000000,1.000000,1.000000 rel 0.0000,0.0000,0.0000"
        "; x_out_rows cos 1.000000,1.000000,1.000000 rel 0.0000,0.0000,0.0000"
    )
    text = ll.by_route(tup, tup, torch.tensor([True, True, True]))
    assert text == (
        "route rows differ 0/3; ffn_out_same_route cos 1.000000 rel 0.0000 rows off "
        "0/3; x_out_same_route cos 1.000000 rel 0.0000 rows off 0/3"
        "; rows routed differently none" + rows
    )
    text = ll.by_route(tup, tup, torch.tensor([False, True, False]))
    assert text.startswith("route rows differ 2/3; ffn_out_same_route cos 1.000000 ")
    assert "rows off 0/1; x_out_same_route " in text  # one row: its rows are said too
    assert text.endswith(
        "; x_out_other_route cos 1.000000 rel 0.0000 rows off 0/2"
        "; rows routed differently 0,2" + rows
    )
    # row by row: a row of the MoE's output that is off is that row's figure, and
    # x_out's rows are held apart from it (the cosine first, then the relative error)
    off = (tup[0].clone(),) + tup[1:]
    off[0][1] *= 2  # (exact in bf16: the row's direction stays, its error is itself)
    text = ll.by_route(off, tup, torch.tensor([True, False, True]))
    assert (
        "; rows routed differently 1; ffn_out_rows cos 1.000000,1.000000,1.000000"
        " rel 0.0000,1.0000,0.0000; x_out_rows cos 1.000000,0."
    ) in text
    x_rel = [float(v) for v in text.rsplit(" rel ", 1)[1].split(",")]
    assert x_rel[0] == x_rel[2] == 0.0 and 0.05 < x_rel[1] < 1.0
    # a tuple that gives no residual streams: the MoE's output alone
    text = ll.by_route(tup[:1] + (None,) * 3, tup[:1] + (None,) * 3, torch.ones(3) > 0)
    assert text == (
        "route rows differ 0/3; ffn_out_same_route cos 1.000000 rel 0.0000 rows off "
        "0/3; rows routed differently none; "
        "ffn_out_rows cos 1.000000,1.000000,1.000000 rel 0.0000,0.0000,0.0000"
    )
    assert ll.by_route(tup, tup, "why") == "route not seen (why)"
    assert ll.by_route(tup, tup, torch.tensor([True])) == (
        "route not seen (the picks are not the step's rows)"
    )


# ---------------------------------------------------------------------------------
# SGLang's own definitions (source, no import)
# ---------------------------------------------------------------------------------
def _sglang_args(file, name):
    """The parameter names and keyword-only names of a definition in SGLang's source (no import)."""
    import ast
    from importlib.util import find_spec
    from pathlib import Path

    root = Path(find_spec("sglang").origin).resolve().parent
    tree = ast.parse((root / file).read_text())
    cls, _, fn = name.rpartition(".")
    for node in tree.body:
        owned = (
            node.body
            if isinstance(node, ast.ClassDef) and node.name == cls
            else ([node] if not cls else [])
        )
        for f in owned:
            if isinstance(f, ast.FunctionDef) and f.name == fn:
                return [a.arg for a in f.args.posonlyargs + f.args.args], [
                    a.arg for a in f.args.kwonlyargs
                ]
    raise AssertionError(f"{file} has no {name}")


def test_the_calls_the_layer_forward_makes_match_sglangs_signatures():
    """What LayerForward takes and calls, against SGLang's own definitions (source, no import)."""
    import inspect

    plat = "srt/models/deepseek_v4_platform_stage.py"
    pos, kw = _sglang_args(plat, "NonCudaDecoderMixin.forward")
    mine = list(inspect.signature(ll.LayerForward.__call__).parameters)
    assert mine == pos and not kw  # the model's loop calls the layer by these keywords
    pos, kw = _sglang_args("srt/models/deepseek_v4.py", "MQALayer._forward_prepare")
    assert pos == [
        "self",
        "x",
        "positions",
        "forward_batch",
        "attn_backend",
        "q_out",
        "x_quant",
        "q_rope_out",
        "k_nope_out",
        "k_rope_out",
    ]
    pos, kw = _sglang_args("srt/models/deepseek_v4.py", "MQALayer._project_wo_a")
    assert pos == ["self", "o"] and kw == [
        "positions",
        "forward_batch",
        "inv_rope",
        "wo_a_quant_freqs",
    ]
    pos, kw = _sglang_args("srt/models/deepseek_v4.py", "MQALayer._project_wo_b")
    assert pos == ["self", "o", "defer_all_reduce"]
    pos, kw = _sglang_args("srt/models/deepseek_v4.py", "MQALayer.forward")
    assert pos[:5] == ["self", "x", "positions", "forward_batch", "x_quant"]
    pos, kw = _sglang_args("srt/layers/attention/dsv4/indexer.py", "C4Indexer.forward")
    assert {"x", "q_lora", "forward_batch", "attn_backend", "skip_compressor"} <= set(
        pos
    )
    pos, kw = _sglang_args(plat, "_prepare_ffn_input")
    assert pos == [
        "layer",
        "hidden_states",
        "residual",
        "post",
        "comb",
        "forward_batch",
    ]
    pos, kw = _sglang_args(plat, "NonCudaDecoderMixin._run_moe_ffn_dp_sync")
    assert pos == ["self", "hidden_states", "forward_batch"] and {
        "input_ids",
        "input_ids_global",
    } <= set(kw)
    # DeepseekV4ForCausalLM.forward, which the routed forward runs
    pos, kw = _sglang_args("srt/models/deepseek_v4.py", "DeepseekV4ForCausalLM.forward")
    assert pos[:5] == [
        "self",
        "input_ids",
        "positions",
        "forward_batch",
        "input_embeds",
    ]
    mine = list(inspect.signature(ll.Built.forward).parameters)
    assert mine[:6] == ["self", "plan"] + pos[1:5]
