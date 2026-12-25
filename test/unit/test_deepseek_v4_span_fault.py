"""The span assembler's test fault injection (``gfx950/t*/span_runtime.py``: ``SGLANG_AMD_MONO_FAULT_INJECT``, the hook
of the fail-stop tests): how the variable is read, and that a build made under it is another kernel -- its own key
and name -- than the served one. No GPU, nothing compiled (the stall itself is ``test/kernels``'). Skipped without
FlyDSL; the template's package needs AITER to import."""

import importlib

import pytest

pytest.importorskip("flydsl")

# the templates' runtimes, imported here: a host without AITER cannot collect this file
RUNTIMES = {
    t: importlib.import_module(f"sgl_amd_mono.deepseek_v4.gfx950.{t}.span_runtime")
    for t in ("t1",)
}
TEMPLATES = sorted(RUNTIMES)
ENV = "SGLANG_AMD_MONO_FAULT_INJECT"


def runtime(template):
    return RUNTIMES[template]


@pytest.mark.parametrize("template", TEMPLATES)
def test_the_variable_is_rank_site_after(monkeypatch, template):
    LR = runtime(template)
    monkeypatch.delenv(ENV, raising=False)
    assert LR.fault_spec() is None
    monkeypatch.setenv(ENV, "")
    assert LR.fault_spec() is None
    monkeypatch.setenv(ENV, "1:23:3")
    assert LR.fault_spec() == (1, 23, 3)
    monkeypatch.setenv(ENV, "2:5")  # no ``after``: from the family's first launch
    assert LR.fault_spec() == (2, 5, 0)


@pytest.mark.parametrize("template", TEMPLATES)
def test_serving_builds_no_stall(template):
    """The variable is read once, at import; a process that never set it (a server) hands the guard no site."""
    import os

    if os.environ.get(ENV):
        pytest.skip(f"{ENV} is set in this process")
    assert runtime(template).FAULT is None


def test_a_fault_build_is_its_own_kernel(monkeypatch):
    """The injection is a build constant: in the kernel's key and name, so a fault build never takes a served
    kernel's place (nor its entry of the compile cache); the first epoch's word is past the guard's block."""
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import assembler as L
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import cross_layer_groups as XL
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_plan as LA
    from sgl_amd_mono.deepseek_v4.gfx950.t1 import span_runtime as LR

    key = XL.CrossKey()
    gs = XL.cross_groups(key)

    def build():
        return L.assemble(
            gs,
            key,
            XL.cross_placement(gs),
            family=XL.cross_family(),
            tp=key.tp,
            rows=key.rows,
            layout=XL.cross_family_layout(key),
        )

    monkeypatch.setattr(LR, "FAULT", None)  # whatever this process's environment says
    served = build()
    monkeypatch.setattr(LR, "FAULT", (1, 23, 3))
    stalled = build()
    assert "fault" not in served.key and "_fault" not in served.name
    assert stalled.key["fault"] == (1, 23, 3) and "_fault1_23_3_" in stalled.name
    assert stalled.name != served.name and stalled.plan.digest() == served.plan.digest()
    assert guard.GUARD_WORDS <= LR.FAULT_E0_WORD < LA.ARRIVE_WORD
