# SPDX-License-Identifier: Apache-2.0
"""Host side of the cross-layer launch (``cross_layer_groups.py``: layer N's post@1 + layer N + 1's pre@1) for the glue's span
host (``deepseek_v4/span_host.py``): one binder a group.

This layer's groups keep their binders (``post_binders``: woa, wob, router, ug). A next-layer group ``n_<g>`` gets the
pre span's own binder of ``<g>`` behind ``NextBinder``: it hands that binder the next layer's key, state, step tensors
and pools -- what the glue gives the launch under the prefix ``next.`` -- and returns its arguments under the launch's
names (``cross_layer_groups.ARG_MAPS``) and its outputs as ``next.<boundary name>``:

    state  "next.<SGLang name>"      every tensor of ``layer_state.attn_state`` of layer N + 1 (the whole attention half)
    meta   meta["next"]              layer N + 1's meta (``layer_launch.layer_state``: at least {"layer": N + 1})
    ins    "next.<name>"             ``layer_launch.step_inputs`` of layer N + 1: positions, swa_loc, plan_w.c<r>,
                                     plan_c.c<r>, out_loc.c<r>, CSA: idx.k_pos, idx.k_slot
    pools  "next.pool:<name>"        layer N + 1's pools (unified_kv, unified_kv_rope, attn_state, CSA: indexer_state,
                                     index_k_payload, index_k_scale)
    outs   "next.<name>"             A.residual, A.x, A.post, A.comb, q_out, q_rope, kv_score, frontb.q, ...; CSA:
                                     idx.q, idx.q_fp4, idx.q_scale, idx.weights, idx.kv_score

The next boundary A runs in the down tasks: ``down``'s binder is post's with ``next_a`` -- the next layer's
attention-side mHC weights and input norm from the state's ``next.`` entries, the outputs ``next.A.*``.
"""

import types

from . import cross_layer_groups as XL
from . import post_binders as KFB
from . import pre_binders as KAB
from . import pre_front as PFR

NEXT = "next."
NP = XL.NP


def _next(d) -> dict:
    """The entries of ``d`` under ``next.``, without the prefix."""
    return {
        n[len(NEXT) :]: v
        for n, v in (d or {}).items()
        if isinstance(n, str) and n.startswith(NEXT)
    }


def next_span_key(key):
    """The key the next layer's own binders read (batch, tokens, its compress ratio; never the first layer)."""
    return types.SimpleNamespace(
        batch=int(key.batch),
        tokens=int(getattr(key, "tokens", 7)),
        tp=int(getattr(key, "tp", 8)),
        ratio=int(key.next_ratio),
        hash_route=False,
        first=False,
        next_a=False,
        skip_bnd_a=False,
    )


class NextBinder:
    """The pre span's binder ``inner`` of a pre@1 group, bound to the next layer (see the module docstring)."""

    def __init__(self, group: str, inner, step: bool = True):
        self.group, self.inner, self._step = group, inner, step
        self.extra_bytes = 0

    def _named(self, d) -> dict:
        m = XL.ARG_MAPS.get(self.group, {})
        return {m.get(k, k): v for k, v in (d or {}).items()}

    def outputs(self, key):
        m = XL.ARG_MAPS.get(self.group, {})
        outs = getattr(self.inner, "outputs", lambda k: {})(next_span_key(key)) or {}
        return {
            NEXT + name: (m.get(local, local), shape, dtype)
            for name, (local, shape, dtype) in outs.items()
        }

    def static(self, key, state, meta):
        nmeta = (meta or {}).get("next")
        if not isinstance(nmeta, dict) or "layer" not in nmeta:
            # no fallback to this layer's meta: the binders keep what they hand over by the layer's number
            raise KeyError(
                f"{self.group}: meta['next'] (the next layer's meta, with its 'layer') is missing"
            )
        d = self.inner.static(next_span_key(key), _next(state), nmeta)
        self.extra_bytes = int(getattr(self.inner, "extra_bytes", 0) or 0)
        return self._named(d)

    def step(self, key, ins, pools, outs):
        if not self._step:
            return {}
        return self._named(
            self.inner.step(next_span_key(key), _next(ins), _next(pools), _next(outs))
        )


class XDownABinder(KFB.DownBinder):
    """``down`` with the next boundary A in it: post's binder with ``next_a`` (the next layer's attention-side mHC weights
    and input norm from ``next.``), its A.* outputs under the next layer's shared names."""

    @staticmethod
    def _key(key):
        return types.SimpleNamespace(
            batch=int(key.batch),
            tokens=int(getattr(key, "tokens", 7)),
            hash_route=bool(key.hash_route),
            next_a=True,
        )

    def outputs(self, key):
        return {
            name: (XL.DOWN_A_OUT.get(local, local), shape, dtype)
            for name, (local, shape, dtype) in super().outputs(self._key(key)).items()
        }

    def static(self, key, state, meta):
        return super().static(self._key(key), state, meta)

    def step(self, key, ins, pools, outs):
        return {}  # B.residual / post / comb are wob's outputs in this launch


class NoArgsBinder:
    """A group without kernel arguments of its own (the variant check)."""

    extra_bytes = 0

    def outputs(self, key):
        return {}

    def static(self, key, state, meta):
        return {}

    def step(self, key, ins, pools, outs):
        return {}


_BINDERS: dict = {}


def binders() -> dict:
    """group -> binder for the launch's hosts (one set a process: the binders keep what they hand over by layer)."""
    if not _BINDERS:
        from sgl_amd_mono.deepseek_v4 import span_host

        b = dict(
            span_host.BINDERS
        )  # this layer's woa, wob, router, ug as they were registered
        b["down"] = XDownABinder()
        b[XL.VARIANT] = NoArgsBinder()
        b[NP + "fronta"] = NextBinder(
            NP + "fronta", PFR._FrontaPrefetchBinder(KAB.FrontaBinder())
        )
        b[NP + "frontb"] = NextBinder(
            NP + "frontb", PFR._FrontbPrefetchBinder(KAB.FrontbBinder())
        )
        b[NP + "compp"] = NextBinder(NP + "compp", KAB.CompBinder("compp"))
        b[NP + "compt"] = NextBinder(NP + "compt", KAB.CompBinder("compt"))
        b[NP + "frontc"] = NextBinder(NP + "frontc", PFR.FrontcBinder())
        _BINDERS.update(b)
    return _BINDERS
