# SPDX-License-Identifier: Apache-2.0
"""layer_launch with DSpark's hidden-state capture in the model's loop.

SGLang's ``DeepseekV4Model.forward`` calls ``layer.hc_post`` on a captured layer's 4-tuple
right after the layer (``dspark_target_layer_ids`` [58, 59, 60] on V4-Pro: the last layer is
one), and then, for the last layer, ``hc_post`` again in the model's tail before ``hc_head``
and the final norm. A served layer returns that 4-tuple as its own forward does: the
captures and the tail are SGLang's calls on it.
"""

import test_deepseek_v4_layer_launch as T
import torch
from test_deepseek_v4_layer_launch import world  # noqa: F401 (the fixture)

from sgl_amd_mono.deepseek_v4 import layer_launch as ll

CAPTURED = 2  # the last two of the stub's 4 layers, as V4-Pro's last three of 61


def _forward_with_capture(self, input_ids, positions, forward_batch, input_embeds=None):
    torch.manual_seed(0)
    h = torch.randn(T.ROWS, T.HC, T.H).to(T.BF16)
    res = post = comb = None
    outs = []
    n = len(self.model.layers)
    for i, layer in enumerate(self.model.layers):
        h, res, post, comb = layer(positions=positions, hidden_states=h, input_ids=input_ids,
                                   forward_batch=forward_batch, input_ids_global=input_ids,
                                   prev_residual=res, prev_post=post, prev_comb=comb)  # fmt: skip
        outs.append((h, res, post, comb))
        if i >= n - CAPTURED:  # DSpark's capture: hc_post of the layer's tuple
            outs.append((layer.hc_post(h, res, post, comb),))
    m, last = self.model, self.model.layers[-1]
    stream = last.hc_post(h, res, post, comb)  # the model's tail
    x = m.norm(m.hc_head(stream, m.hc_head_fn, m.hc_head_scale, m.hc_head_base))
    outs.append((stream.flatten(1), x))
    return outs


def test_the_captures_and_the_tail_read_the_launches_tuples(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(T.LM, "forward", _forward_with_capture)
    want = T._reference()
    lm, built, made, hosts = T._build(monkeypatch)
    T._same(T._step(lm, built), want)  # the first step: the checks
    assert built._stats[1].agreed == {0: True, 1: True, 2: True, 3: True}
    made.clear()
    T._same(T._step(lm, built), want)  # served
    assert sorted({i for i, _ in made}) == [0, 1, 2, 3]
    # the two captures and the model's tail are SGLang's own calls, on the launches' tuples
    assert lm.log.count("hc_post") == CAPTURED + 1
    assert lm.log.count("hc_head") == 1 and lm.log.count("norm") == 1
    for obj in (lm.model, lm.model.norm, *lm.model.layers):  # nothing left switched
        assert not {"hc_post", "hc_head", "forward"} & set(vars(obj))


def test_check_every_does_not_check_inside_a_graph_capture(world, monkeypatch):  # noqa: F811
    """SGLANG_AMD_MONO_CHECK=1 (the repository's check hook) compares every eager call; a captured step
    must still just launch: the check reads the device (the family's epoch words, ``compare``), which a capturing
    stream refuses (the capture would fail and the server would not start)."""
    lm, built, made, hosts = T._build(monkeypatch, check="every")
    T._step(lm, built)  # eager: checked
    capturing = {"on": True}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing["on"]
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)

    def no_check(self, args):
        raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(ll.LayerForward, "_checked", no_check)
    made.clear()
    T._step(lm, built)  # a capture: the launches, no check
    assert sorted(made) == sorted((i, p) for i in range(4) for p in ("pre", "post"))
