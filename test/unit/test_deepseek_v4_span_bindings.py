# SPDX-License-Identifier: Apache-2.0
"""What each span kernel parameter is bound TO, not only that it is bound: every pre span key of one
request a step through the glue's own build, prepared on a layer state with the served shapes and a given rank,
run with the launch replaced by a recorder.

- a parameter that two groups name (a shared argument) is bound to one value: no binder's None over another
  binder's tensor (on an HCA layer the compressor's binder has no RoPE table of its own, and front B's must
  stand);
- front B's RoPE tables are the layer's cos / sin cache.
No GPU, nothing compiled; skipped without FlyDSL (and, as the span stack test, not collected without AITER)."""

from types import SimpleNamespace as NS

import pytest

pytest.importorskip("flydsl")

import test_deepseek_v4_span_stack as STK  # noqa: E402

from sgl_amd_mono.deepseek_v4 import layer_launch as ll  # noqa: E402
from sgl_amd_mono.deepseek_v4 import span_host as SH  # noqa: E402

RANK = 5


class _Rec:
    def __init__(self, built):
        self._b, self.values = built, None

    def __getattr__(self, n):
        return getattr(self._b, n)

    def __call__(self, values, stream=None):
        self.values = dict(values)


def _keys():
    out = []
    for ratio in (128, 4):
        out.append(ll.SpanKey(batch=1, preset="pre", ratio=ratio))
    return out


@pytest.fixture(autouse=True)
def _fresh():
    SH.reset()
    yield
    SH.reset()


@pytest.mark.parametrize(
    "key",
    _keys(),
    ids=lambda k: f"{k.preset}_r{k.ratio}",
)
def test_a_span_binds_the_tensors_stock_reads(key):
    try:
        host = ll.host_build(key)
    except NotImplementedError as e:
        pytest.skip(str(e))
    st = STK.layer_state(key.ratio)
    meta = {
        "layer": 7,
        "rank": RANK,
        "ratio": key.ratio,
        "hash_route": False,
        "first": False,
    }
    seen = []  # (param, group, value) of every binding
    for name in list(SH.BINDERS):
        b = SH.BINDERS[name]

        class Spy:
            def __init__(self, g, inner):
                self.g, self.inner = g, inner

            def __getattr__(self, n):
                return getattr(self.inner, n)

            def static(self, k, s, m):
                d = self.inner.static(k, s, m) or {}
                seen.extend(
                    (host._param(self.g, loc), self.g, SH._value(v))
                    for loc, v in d.items()
                )
                return d

            def step(self, k, ins, pools, outs):
                d = self.inner.step(k, ins, pools, outs) or {}
                seen.extend(
                    (host._param(self.g, loc), self.g, SH._value(v))
                    for loc, v in d.items()
                )
                return d

        SH.BINDERS[name] = Spy(name, b)
    try:
        handle = host.prepare(st, meta)
        ins, pools = STK.step(key)
        host.state = NS(
            runtime_args=lambda: {k: 1 for k in STK.RUNTIME_ARGS},
            errors=lambda: [0, 0, 0],
        )
        rec = _Rec(host.built)
        host.built = rec
        host.run(key.preset, handle, ins, pools)
        values = rec.values
    finally:
        for name in list(SH.BINDERS):
            SH.BINDERS[name] = getattr(SH.BINDERS[name], "inner", SH.BINDERS[name])
    by = {}
    for p, g, v in seen:
        by.setdefault(p, set()).add(v)
    two = {p: vs for p, vs in by.items() if len(vs) > 1}
    assert not two, f"shared parameters bound to two values: {two}"
    if "rope_cos" in values:
        assert values["rope_cos"] == st["self_attn.cos_cache"].data_ptr()
        assert values["rope_sin"] == st["self_attn.sin_cache"].data_ptr()
