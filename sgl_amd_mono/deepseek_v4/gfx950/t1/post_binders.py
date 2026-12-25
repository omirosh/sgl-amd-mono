# SPDX-License-Identifier: Apache-2.0
"""Host side of post's groups (``post_groups.py``: woa, wob, router, ug, down) for the glue's span host
(``deepseek_v4/span_host.py``): one binder a group, each a mapping from the group's argument
names (a shared argument by its shared name) to a tensor / int / None.

Written from what the span's own 8-card check binds (its
``values()``) and the stages' tables: the attention back end's weights are SGLang's in place, as the stage launch's
``stages/attn_back.AttnBack.prepare`` takes them (``STATE`` / ``WANT``: no copies); the FFN's are the MoE module's
(``layer_state.moe_state``, under ``mlp.`` in the glue's state), as the stage launch's ``t1.T1Layer.prepare`` finds them; the
FFN-side mHC weights and the post-attention norm are the layer's own (``hc_ffn_*``,
``post_attention_layernorm.weight``). Every binder checks shapes / dtypes and raises with the name, so a wrong guess
fails the glue's first-step check (the layer keeps its own forward) instead of running.

What the glue hands where (``layer_launch``): a span that starts at wo_a (``post``) gets ``xq`` / ``xs`` (the fused
decode's MXFP8 output) and ``A.residual`` / ``A.post`` / ``A.comb`` in ``ins``; one that starts at the router
gets ``B.x``; inside ``attn_half`` / ``layer`` those are other groups' outputs under the same shared
names (pre's ``attn`` and ``bnda``), so these binders bind them only when ``ins`` has them.

Registered by ``register()`` only for the groups that have no binder yet (post's own, once it has them, win).
"""

import torch

H = 7168
HC = 4
BF16, F32 = torch.bfloat16, torch.float32


def _rows(key) -> int:
    return int(key.batch) * int(getattr(key, "tokens", 7))


def _need(cond, what):
    if not cond:
        raise ValueError(f"post binder: {what}")


def _get(state, name):
    t = state.get(name)
    _need(isinstance(t, torch.Tensor), f"{name} is not in the layer's state")
    return t


class _Keep:
    """Tensors a binder made (a dtype copy), kept alive by layer: the host keeps only addresses."""

    def __init__(self):
        self.by_layer = {}

    def put(self, meta, d):
        self.by_layer[(meta or {}).get("layer", id(meta))] = d
        return d


def _back_weights(state):
    """wo_a / wo_b and their scales as the stage launch's attn_back reads them (SGLang's tensors, checked)."""
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_back as AB

    t = {}
    for k in ("woa", "woa_s", "wob", "wob_s"):
        x = _get(state, AB.STATE[k])
        shape, isz = AB.WANT[k]
        _need(
            tuple(x.shape) == shape and x.element_size() == isz and x.is_contiguous(),
            f"{AB.STATE[k]} {tuple(x.shape)} {x.dtype}, want {shape} x {isz} B contiguous",
        )
        t[k] = x
    _need(t["wob_s"].dtype == F32, f"wo_b scale {t['wob_s'].dtype}, want float32")
    return t


class WoaBinder:
    extra_bytes = 0

    def outputs(self, key):
        return {}

    def static(self, key, state, meta):
        t = _back_weights(state)
        return {"w": t["woa"], "ws": t["woa_s"]}

    def step(self, key, ins, pools, outs):
        if "xq" not in ins:  # inside attn_half / layer: the attention group gives them
            return {}
        S = _rows(key)
        xq, xs = ins["xq"], ins["xs"]
        _need(
            xq.element_size() == 1 and xq.is_contiguous() and xq.shape[0] == S,
            f"xq {tuple(xq.shape)} {xq.dtype}",
        )
        _need(
            xs.element_size() == 1 and xs.is_contiguous() and xs.shape[0] == S,
            f"xs {tuple(xs.shape)} {xs.dtype}",
        )
        return {"xq": xq, "xs": xs}


class WobBinder:
    def __init__(self):
        self.keep = _Keep()
        self.extra_bytes = 0

    def outputs(self, key):
        S = _rows(key)
        return {
            "B.residual": ("bres", (S, HC, H), BF16),
            "B.x": ("bx", (S, H), BF16),
            "B.post": ("bpost", (S, HC), F32),
            "B.comb": ("bcomb", (S, HC, HC), F32),
        }

    def static(self, key, state, meta):
        t = _back_weights(state)
        fn = _get(state, "hc_ffn_fn")
        _need(
            fn.dtype == F32 and tuple(fn.shape) == (HC * (HC + 2), HC * H),
            f"hc_ffn_fn {fn.dtype} {tuple(fn.shape)}",
        )
        nw = _get(state, "post_attention_layernorm.weight")
        d = {
            "w": t["wob"],
            "ws": t["wob_s"],
            "hc_fn": fn.contiguous(),
            "hc_scale": _get(state, "hc_ffn_scale").float().contiguous(),
            "hc_base": _get(state, "hc_ffn_base").float().contiguous(),
            "norm_w": (nw if nw.dtype == BF16 else nw.to(BF16)).contiguous(),
        }
        return self.keep.put(meta, d)

    def step(self, key, ins, pools, outs):
        if (
            "A.residual" not in ins
        ):  # inside attn_half / layer: pre's boundary A group gives them
            return {}
        S = _rows(key)
        r, p, c = ins["A.residual"], ins["A.post"], ins["A.comb"]
        _need(
            tuple(r.shape) == (S, HC, H) and r.dtype == BF16 and r.is_contiguous(),
            f"A.residual {tuple(r.shape)}",
        )
        _need(
            p.numel() == S * HC and p.dtype == F32 and p.is_contiguous(),
            f"A.post {tuple(p.shape)} {p.dtype}",
        )
        _need(
            c.numel() == S * HC * HC and c.dtype == F32 and c.is_contiguous(),
            f"A.comb {tuple(c.shape)} {c.dtype}",
        )
        return {"ares": r, "apost": p, "acomb": c}


def _bx(key, ins):
    """B.x from the glue (a span that starts at the router), else nothing (wob gives it in the launch)."""
    if "B.x" not in ins:
        return {}
    x = ins["B.x"]
    _need(
        tuple(x.shape) == (_rows(key), H) and x.dtype == BF16 and x.is_contiguous(),
        f"B.x {tuple(x.shape)} {x.dtype}",
    )
    return {"bx": x}


class RouterBinder:
    def __init__(self):
        self.keep = _Keep()
        self.extra_bytes = 0

    def outputs(self, key):
        from sgl_amd_mono.deepseek_v4.gfx950.t1 import experts as EX

        S = _rows(key)
        return {
            "route.ids": ("ids_out", (S, EX.TOPK), torch.int32),
            "route.weights": ("w_out", (S, EX.TOPK), F32),
        }

    def static(self, key, state, meta):
        gate_w = _get(state, "mlp.gate.weight").contiguous()
        bias = state.get("mlp.gate.e_score_correction_bias")
        if key.hash_route:
            bias = None
        else:
            _need(isinstance(bias, torch.Tensor) and bias.dtype == BF16,
                  f"gate.e_score_correction_bias {None if bias is None else bias.dtype}: the router reads bf16")  # fmt: skip
            bias = bias.contiguous()
        tid2eid = state.get("mlp.topk.tid2eid")
        if key.hash_route:
            _need(isinstance(tid2eid, torch.Tensor), "a hash layer needs topk.tid2eid")
            if tid2eid.dtype != torch.int32 or not tid2eid.is_contiguous():
                tid2eid = tid2eid.to(
                    torch.int32
                ).contiguous()  # a one-time copy, as the stage launch's
                self.extra_bytes = tid2eid.numel() * 4
        else:
            tid2eid = None
        return self.keep.put(meta, {"gate_w": gate_w, "bias": bias, "tid2eid": tid2eid})

    def step(self, key, ins, pools, outs):
        ids = ins.get("in.input_ids")
        _need(isinstance(ids, torch.Tensor) and ids.dtype == torch.int64 and ids.numel() == _rows(key),
              f"the rows' token ids {None if ids is None else (tuple(ids.shape), ids.dtype)}")  # fmt: skip
        return {"input_ids": ids, **_bx(key, ins)}


def _experts(state, name):
    t = _get(state, f"mlp.experts.{name}")
    _need(t.is_contiguous(), f"experts.{name} not contiguous")
    return t


class UgBinder:
    extra_bytes = 0

    def outputs(self, key):
        return {}

    def static(self, key, state, meta):
        return {
            "w13": _experts(state, "w13_weight"),
            "w13s": _experts(state, "w13_weight_scale_inv"),
        }

    def step(self, key, ins, pools, outs):
        return _bx(key, ins)


class DownBinder:
    """``down``; with ``key.next_a`` it also runs the NEXT layer's boundary A: that
    layer's attention-side mHC weights and input norm (the glue hands them under ``next.``:
    ``layer_launch.NEXT``) and the next layer's A.* as outputs (``next.A.*``, which the glue hands on)."""

    def __init__(self):
        self.keep = _Keep()
        self.extra_bytes = 0

    def outputs(self, key):
        S = _rows(key)
        o = {"ffn_out": ("out", (S, H), BF16)}
        if getattr(key, "next_a", False):
            o.update(
                {
                    "next.A.residual": ("nres", (S, HC, H), BF16),
                    "next.A.x": ("nx", (S, H), BF16),
                    "next.A.post": ("npost", (S, HC), F32),
                    "next.A.comb": ("ncomb", (S, HC, HC), F32),
                }
            )
        return o

    def static(self, key, state, meta):
        d = {
            "w2": _experts(state, "w2_weight"),
            "w2s": _experts(state, "w2_weight_scale_inv"),
        }
        if getattr(key, "next_a", False):
            fn = _get(state, "next.hc_attn_fn")
            _need(
                fn.dtype == F32 and tuple(fn.shape) == (HC * (HC + 2), HC * H),
                f"next.hc_attn_fn {fn.dtype} {tuple(fn.shape)}",
            )
            nw = _get(state, "next.input_layernorm.weight")
            d.update(
                {
                    "hc_fn": fn.contiguous(),
                    "hc_scale": _get(state, "next.hc_attn_scale").float().contiguous(),
                    "hc_base": _get(state, "next.hc_attn_base").float().contiguous(),
                    "norm_w": (nw if nw.dtype == BF16 else nw.to(BF16)).contiguous(),
                }
            )
        return self.keep.put(meta, d)

    def step(self, key, ins, pools, outs):
        if not getattr(key, "next_a", False) or "B.residual" not in ins:
            return {}  # inside post / layer: the wob group gives B.residual / post / comb
        # a span from the router on, with the next boundary A: this layer's B.* (the glue's, from SGLang's
        # boundary B) for it
        S = _rows(key)
        r, p, c = ins["B.residual"], ins["B.post"], ins["B.comb"]
        _need(
            tuple(r.shape) == (S, HC, H) and r.dtype == BF16 and r.is_contiguous(),
            f"B.residual {tuple(r.shape)}",
        )
        _need(
            p.numel() == S * HC and p.dtype == F32 and p.is_contiguous(),
            f"B.post {tuple(p.shape)} {p.dtype}",
        )
        _need(
            c.numel() == S * HC * HC and c.dtype == F32 and c.is_contiguous(),
            f"B.comb {tuple(c.shape)} {c.dtype}",
        )
        return {"bres": r, "bpost": p, "bcomb": c}


BINDERS = {
    "woa": WoaBinder,
    "wob": WobBinder,
    "router": RouterBinder,
    "ug": UgBinder,
    "down": DownBinder,
}


def register():
    """The binders of post's groups that have none yet (idempotent; a tree without the span host: nothing)."""
    try:
        from sgl_amd_mono.deepseek_v4 import span_host
    except ImportError:
        return
    for name, cls in BINDERS.items():
        if name not in span_host.BINDERS:
            span_host.register_binder(name, cls())
