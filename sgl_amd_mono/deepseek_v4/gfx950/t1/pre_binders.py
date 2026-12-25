# SPDX-License-Identifier: Apache-2.0
"""Host side of pre's groups for the glue's span host (``deepseek_v4/span_host.py``):
one binder a group -- ``outputs(key)`` (the tensors the host allocates once a layer), ``static(key, state, meta)``
(weights, tables, copies; ``state`` by SGLang's names), ``step(key, ins, pools, outs)`` (the step's tensors) -- each
a mapping from the group's argument names (a shared argument by its shared name, ``pre_boundary.SHARED``) to a
tensor / int / None.

What the stage objects did around their launches is reused where it builds something (the compressor's
pre-shuffled weight copy: ``stages/attn_comp_stage.CompStage.prepare``); everything a binder hands over stays
referenced by the binder (keyed by the layer), because the host keeps only addresses. Every binder checks
shapes / dtypes and raises with the name, so a layout that is not the one it was written for fails the glue's
first-step check (the layer keeps its own forward) instead of running.
"""

import torch

from . import pre_boundary as PM

H = 7168
HC = 4
S_OF = lambda key: int(key.batch) * int(getattr(key, "tokens", 7))  # noqa: E731
FP8 = torch.float8_e4m3fn


def _need(cond, what):
    if not cond:
        raise ValueError(f"pre binder: {what}")


def _layer(meta):
    return (meta or {}).get("layer", id(meta))


class _Keep:
    """Tensors a binder handed over, kept alive by layer (the host stores only their addresses)."""

    def __init__(self):
        self.by_layer = {}

    def put(self, meta, d):
        self.by_layer[_layer(meta)] = d
        return d


# ---------------------------------------------------------------- boundary A
class BndaBinder:
    extra_bytes = 0

    def __init__(self):
        self.keep = _Keep()

    def outputs(self, key):
        S = S_OF(key)
        out = {
            "A.residual": ("ares", (S, HC, H), torch.bfloat16),
            "A.x": ("ax", (S, H), torch.bfloat16),
            "A.post": ("apost", (S, HC), torch.float32),
            "A.comb": ("acomb", (S, HC, HC), torch.float32),
        }
        if getattr(key, "first", False):
            # layer 0's fp32 normed x, front A's FP8 operand source (pre_boundary.L0_X32; not a boundary tensor)
            out["A.x32"] = ("ax32", (S, H), torch.float32)
        return out

    def static(self, key, state, meta):
        fn = state["hc_attn_fn"]
        _need(
            fn.dtype == torch.float32 and tuple(fn.shape) == (24, HC * H),
            f"hc_attn_fn {fn.dtype} {tuple(fn.shape)}",
        )
        nw = state["input_layernorm.weight"]
        d = {
            "fn": fn.contiguous(),
            "scale": state["hc_attn_scale"].float().contiguous(),
            "base": state["hc_attn_base"].float().contiguous(),
            "norm_w": (
                nw if nw.dtype == torch.bfloat16 else nw.to(torch.bfloat16)
            ).contiguous(),
        }
        return self.keep.put(meta, d)

    def step(self, key, ins, pools, outs):
        S = S_OF(key)
        x, r, p, c = (
            ins.get(n)
            for n in (
                "in.hidden_states",
                "in.prev_residual",
                "in.prev_post",
                "in.prev_comb",
            )
        )
        if r is None:
            # layer 0: SGLang's boundary A is hc_pre alone on the residual stream (deepseek_v4_platform_stage.py, prev_residual
            # None -> residual = hidden_states [S, 4, H]). The fused kernel serves it unchanged with x = 0, post = 0,
            # comb = I: R'[i] = fma-chain(x post[i], R[j] comb[j][i]) = R[i] exactly (1 x a bf16 value plus zero terms; a
            # -0.0 comes out +0.0), so the residual passes through and hc_pre + RMSNorm run on it as on any layer
            _need(
                x is not None
                and tuple(x.shape) == (S, HC, H)
                and x.dtype == torch.bfloat16
                and x.is_contiguous(),
                f"layer-0 residual stream {None if x is None else (tuple(x.shape), x.dtype)}",
            )
            z = self._first_consts(S, x.device)
            return {
                "x": z["x"],
                "res_in": x,
                "post_in": z["post"],
                "comb_in": z["comb"],
            }
        for t, shape, dt in (
            (x, (S, H), torch.bfloat16),
            (r, (S, HC, H), torch.bfloat16),
            (c, (S, HC, HC), torch.float32),
        ):
            _need(
                tuple(t.shape) == shape and t.dtype == dt and t.is_contiguous(),
                f"boundary A input {tuple(t.shape)} {t.dtype}",
            )
        _need(
            p.numel() == S * HC and p.dtype == torch.float32 and p.is_contiguous(),
            f"prev_post {tuple(p.shape)} {p.dtype}",
        )
        return {"x": x, "res_in": r, "post_in": p, "comb_in": c}

    def _first_consts(self, S, device):
        """Layer 0's constant inputs (made once, never written: the kernel only reads them)."""
        k = (S, str(device))
        d = getattr(self, "_first", {})
        if k not in d:
            d[k] = {
                "x": torch.zeros(S, H, dtype=torch.bfloat16, device=device),
                "post": torch.zeros(S, HC, dtype=torch.float32, device=device),
                "comb": torch.eye(HC, dtype=torch.float32, device=device)
                .expand(S, HC, HC)
                .contiguous(),
            }
            self._first = d
        return d[k]


# ---------------------------------------------------------------- front A / front B
class FrontaBinder:
    extra_bytes = 0

    def __init__(self):
        self.keep = _Keep()

    def outputs(self, key):
        return {"frontb.qkv_a": ("qkv_a", (S_OF(key), 2048), torch.bfloat16)}

    def static(self, key, state, meta):
        w1, ws1 = (
            state["self_attn.wqkv_a.weight"],
            state["self_attn.wqkv_a.weight_scale_inv"],
        )
        _need(
            tuple(w1.shape) == (2048, H) and w1.is_contiguous(),
            f"wqkv_a {tuple(w1.shape)}",
        )
        _need(
            ws1.dtype == torch.float32 and tuple(ws1.shape) == (16, 56),
            f"wqkv_a scale {ws1.dtype} {tuple(ws1.shape)}",
        )
        return self.keep.put(meta, {"w1": w1, "ws1": ws1})

    def step(self, key, ins, pools, outs):
        # a span that starts at front A (the previous launch ran this layer's boundary A) gets A.x as an input
        return {"ax": ins["A.x"]} if "A.x" in ins else {}


class FrontbBinder:
    extra_bytes = 0

    def __init__(self):
        self.keep = _Keep()

    def outputs(self, key):
        S = S_OF(key)
        o = {
            "frontb.q": ("q", (S, 8192), torch.bfloat16),
            "q_lora_norm": ("qln", (S, 1536), torch.bfloat16),
            "frontb.q_lora_fp8": ("ql8", (S, 1536), FP8),
            "frontb.q_lora_scale_t": ("qls", (12, S), torch.float32),
            "q_out": ("q_out", (S, 16, 512), FP8),
            "q_rope": ("q_rope", (S, 16, 64), torch.bfloat16),
        }
        if key.ratio == 4:
            o["idx.q"] = ("idxq", (S, 8192), torch.bfloat16)
        return o

    def static(self, key, state, meta):
        d = {
            "qnw": state["self_attn.q_norm.weight"],
            "w2": state["self_attn.wq_b.weight"],
            "ws2": state["self_attn.wq_b.weight_scale_inv"],
            "kvw": state["self_attn.kv_norm.weight"],
            "rope_cos": state["self_attn.cos_cache"],
            "rope_sin": state["self_attn.sin_cache"],
        }
        _need(
            d["qnw"].dtype == torch.bfloat16 and d["kvw"].dtype == torch.bfloat16,
            "q_norm / kv_norm weights not bf16 (built for bf16)",
        )
        _need(
            d["rope_cos"].dtype == torch.bfloat16 and d["rope_cos"].is_contiguous(),
            "cos_cache",
        )
        if key.ratio == 4:
            d["w2i"] = state["self_attn.indexer.wq_b.weight"]
            d["ws2i"] = state["self_attn.indexer.wq_b.weight_scale_inv"]
        else:  # an HCA build is handed wq_b there (never read); no idx.q in an HCA layer
            d["w2i"], d["ws2i"] = d["w2"], d["ws2"]
            d["idxq"] = None
        return self.keep.put(meta, d)

    def step(self, key, ins, pools, outs):
        S = S_OF(key)
        pos = ins.get("positions", ins.get("in.positions"))
        loc = ins["swa_loc"]
        _need(
            pos.dtype == torch.int64 and pos.numel() == S,
            f"positions {pos.dtype} {tuple(pos.shape)}",
        )
        _need(
            loc.dtype == torch.int32 and loc.numel() == S,
            f"swa_loc {loc.dtype} {tuple(loc.shape)}",
        )
        kv, kr = pools["pool:unified_kv"], pools["pool:unified_kv_rope"]
        return {
            "positions": pos,
            "loc": loc,
            "kv_pool": kv,
            "kv_rope_pool": kr,
            "swa_rows": int(kv.shape[0]),
        }


# ---------------------------------------------------------------- the compressor (level 1: comp; level 2: compp + compt)
def _comp_stage(key):
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp_stage as ACS

    k = {
        "batch": key.batch,
        "tokens": getattr(key, "tokens", 7),
        "ratio": key.ratio,
        "comp": True,
        "icomp": key.ratio == 4,
    }
    return ACS.CompStage(k, ACS.SERVED_OPTIONS)


def _with_shared_weights(state):
    """``state`` with the compressor weights replaced by the tensor objects a CompStage already prepared from (same
    storage), where one did: its pre-shuffled copy is cached by the weight *object* (``attn_comp_stage._shuf_slot``:
    ``id(w)`` + a weakref), and the glue's ``layer_state`` detaches its own objects, so without this a layer prepared
    twice would hold a second copy."""
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp_stage as ACS

    names = [n for n in (ACS.W0, ACS.W1, ACS.W2) if n in state]
    alive = [ref() for ref, _per in list(getattr(ACS, "_SHUF", {}).values())]
    out = dict(state)
    for n in names:
        w = state[n]
        for t in alive:
            if (
                t is not None
                and t is not w
                and t.data_ptr() == w.data_ptr()
                and t.dtype == w.dtype
                and t.shape == w.shape
            ):
                out[n] = t
                break
    return out


class CompBinder:
    """``compp`` / ``compt`` (``part``): one CompStage prepares the layer's tensors (its pre-shuffled
    weight copy is shared by every build of the layer)."""

    def __init__(self, part):
        self.part = part
        self.keep = _Keep()
        self.extra_bytes = 0

    def _owns(self, name):
        from . import pre_compressor as PC

        return name in (PC.COMPP_ARGS if self.part == "compp" else PC.COMPT_ARGS)

    def outputs(self, key):
        S = S_OF(key)
        o = {}
        if self.part == "compt":
            o["kv_score"] = (
                "o0",
                (S, 1024 if key.ratio == 128 else 2048),
                torch.float32,
            )
            if key.ratio == 4:
                o["idx.kv_score"] = ("o1", (S, 512), torch.float32)
                o["idx.weights"] = ("idxw", (S, 64), torch.bfloat16)
                o["idx.q_fp4"] = ("qfp4", (S, 64, 64), torch.uint8)
                o["idx.q_scale"] = ("qscale", (S, 1, 4, 16, 4), torch.uint8)
        return o

    def static(self, key, state, meta):
        st = _comp_stage(key)
        h = st.prepare(_with_shared_weights(state), meta)
        self.extra_bytes = int(h.extra_bytes)
        sh = h["shuf"]
        d = {
            "w0": sh[0],
            "w1": sh[1] if len(sh) > 1 else None,
            "w2": h.get("w2"),
            "ape": h.get("ape"),
            "normw": h.get("normw"),
            "freqs": h.get("freqs"),
            "iape": h.get("iape"),
            "inormw": h.get("inormw"),
            "rope_cos": h.get("qcos"),
            "rope_sin": h.get("qsin"),
            "_h": h,
        }
        out = {
            k: v
            for k, v in d.items()
            if k != "_h"
            and self._owns({"rope_cos": "qcos", "rope_sin": "qsin"}.get(k, k))
        }
        # rope_cos / rope_sin are shared with front B (the same cos / sin cache): an HCA CompStage has no qcos / qsin
        # (no 5c), and a None here would overwrite front B's binding of the shared argument with 0 (front B then
        # reads its RoPE table at address 0). Bind them only where this layer's CompStage has them.
        for k in ("rope_cos", "rope_sin"):
            if out.get(k, 0) is None:
                del out[k]
        if key.ratio == 128 and self.part == "compt":
            # an HCA build declares the CSA-only arguments too (never read): bind them to 0
            out.update(
                {
                    "o1": None,
                    "idxw": None,
                    "qfp4": None,
                    "qscale": None,
                    "st1": None,
                    "ipos": None,
                    "islot": None,
                    "ik_payload": None,
                    "ik_scale": None,
                }
            )
        self.keep.put(meta, d)
        return out

    def step(self, key, ins, pools, outs):
        if self.part == "compp":
            return {"ax": ins["A.x"]} if "A.x" in ins else {}
        S, r = S_OF(key), key.ratio
        planw, planc, oloc = (
            ins[f"plan_w.c{r}"],
            ins[f"plan_c.c{r}"],
            ins[f"out_loc.c{r}"],
        )
        _need(
            tuple(planw.shape) == (S, 8) and tuple(planc.shape) == (S, 16),
            "compress plans",
        )
        _need(oloc.dtype == torch.int64 and oloc.numel() >= S, f"out_loc {oloc.dtype}")
        d = {
            "st0": pools["pool:attn_state"],
            "planw": planw,
            "planc": planc,
            "oloc": oloc,
            "kv_pool": pools["pool:unified_kv"],
            "kv_rope_pool": pools["pool:unified_kv_rope"],
        }
        if r == 4:
            kpos, kslot = ins["idx.k_pos"], ins["idx.k_slot"]
            _need(
                kpos.dtype == torch.int64
                and kslot.dtype == torch.int64
                and kpos.numel() == S,
                "index-K write slots",
            )
            d.update(
                {
                    "st1": pools["pool:indexer_state"],
                    "ipos": kpos,
                    "islot": kslot,
                    "ik_payload": pools["pool:index_k_payload"],
                    "ik_scale": pools["pool:index_k_scale"],
                    "positions": ins.get("positions", ins.get("in.positions")),
                }
            )
        return d


_REGISTERED = False


def register_binders():
    """Register every pre group's binder with the glue's span host (idempotent; a tree without the span host:
    nothing to do)."""
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        from sgl_amd_mono.deepseek_v4 import span_host
    except ImportError:
        return
    span_host.register_binder("bnda", BndaBinder())
    span_host.register_binder("fronta", FrontaBinder())
    span_host.register_binder("frontb", FrontbBinder())
    span_host.register_binder("compp", CompBinder("compp"))
    span_host.register_binder("compt", CompBinder("compt"))
    _REGISTERED = True


__all__ = ["register_binders", "PM"]
