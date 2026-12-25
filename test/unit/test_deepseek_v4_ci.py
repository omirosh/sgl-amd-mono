# SPDX-License-Identifier: Apache-2.0
"""The CI's entry of DeepSeek-V4-Pro (``scripts/ci/models.py``) and its serving tests: a
run dispatched with the model runs ``test/e2e/test_deepseek_v4_server.py`` -- three
classes, each on a server of its own -- and no automatic run does (the entry stays out
of the PR test, the nightly and the weekly run). No server, no GPU, and nothing of
SGLang: these tests read the CI's own tables (``models.py``, ``scope.py``), the
serving recipe's arguments (``deepseek_v4_server.py``, which imports ``os`` alone) and
the serving tests' file as text. They import neither sglang nor torch, nor a module
that does."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / "scripts/ci"
MODEL = "deepseek_v4"
SERVER_TESTS = "test/e2e/test_deepseek_v4_server.py"
CLASSES = ("TestMonokernelVerify", "TestMonokernelCheck", "TestMonokernelFault")
# with it the file's first class runs against a server that is already up, and the
# two classes that launch their own are skipped
SERVER_URL = "DEEPSEEK_V4_PRO_SERVER_URL"
# the variables a job names the target's checkpoint and the one with the DSpark draft
# in, and the argument a server takes a draft's checkpoint with
TARGET_PATH = "DEEPSEEK_V4_PRO_MODEL_PATH"
DRAFT_PATH = "DEEPSEEK_V4_PRO_DSPARK_MODEL_PATH"
NAMES_DRAFT = "--speculative-draft-model-path"

if not (CI / "models.py").is_file() or not (ROOT / SERVER_TESTS).is_file():
    pytest.skip(
        "a tree without the CI's scripts or the serving tests", allow_module_level=True
    )


def _load(path: Path):
    """A file of ours as a module: the CI's registry, the serving tests' recipe."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry() -> dict:
    return _load(CI / "models.py").MODELS[MODEL]


def _matrix(run: str, models: str = "") -> dict:
    """{model: its checks} of a nightly or weekly run, as nightly-amd.yml asks
    models.py for it (``models``: the dispatch's input)."""
    cmd = [sys.executable, str(CI / "models.py"), run]
    cmd += ["--models", models] if models else []
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT)
    return {job["model"]: job["checks"].split(",") for job in json.loads(out.stdout)}


def _pr_jobs(tmp_path, files, models: str = "") -> dict:
    """{model: its checks} of a PR test, as pr-test-amd.yml asks scope.py for it
    (``files``: the PR's changed files; ``models``: the dispatch's input)."""
    listed, out = tmp_path / "files.json", tmp_path / "scope.json"
    listed.write_text(
        json.dumps([{"filename": f, "status": "modified", "patch": ""} for f in files])
    )
    cmd = [sys.executable, str(CI / "scope.py"), "--files", str(listed)]
    cmd += ["--title", "[Fix] deepseek_v4: A change", "--pr-dir", str(ROOT)]
    cmd += ["--out", str(out)] + (["--models", models] if models else [])
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT, env=env)
    return {k: v["checks"] for k, v in json.loads(out.read_text())["models"].items()}


def _server_tests(checks) -> list:
    """The files a job's server-tests check hands pytest (``run_model.py``'s
    ``server_tests``: the entry's ``e2e_tests``; without any, the check is skipped)."""
    return list(_entry()["e2e_tests"]) if "server-tests" in checks else []


def test_the_entry_registers_the_serving_tests():
    entry = _entry()
    assert entry["e2e_tests"] == [SERVER_TESTS]
    assert entry["server_tests_timeout"] == 3 * 3600  # three servers, each a load
    # ... and every test file it lists is in the tree
    assert all((ROOT / f).is_file() for f in entry["e2e_tests"] + entry["kernel_tests"])


@pytest.mark.parametrize("run", ["nightly", "weekly"])
def test_a_dispatched_run_of_the_model_runs_its_server_tests(run):
    assert _server_tests(_matrix(run, MODEL)[MODEL]) == [SERVER_TESTS]


def test_a_dispatched_pr_test_of_the_model_runs_its_server_tests(tmp_path):
    assert _server_tests(_pr_jobs(tmp_path, [], MODEL)[MODEL]) == [SERVER_TESTS]


def test_no_automatic_run_holds_the_model(tmp_path):
    """Deprecated on InferenceX: neither the nightly, nor the weekly run, nor the test
    of a PR that changes the package and its tests."""
    entry = _entry()
    assert entry.get("pr") is False
    assert not entry.get("nightly") and not entry.get("weekly")
    assert MODEL not in _matrix("nightly") and MODEL not in _matrix("weekly")
    changed = ["sgl_amd_mono/deepseek_v4/layer_launch.py", SERVER_TESTS]
    assert set(_pr_jobs(tmp_path, changed)) == {"common"}


def test_the_job_holds_the_target_and_the_checkpoint_with_the_draft():
    """A job mirrors its entry's ``paths`` to the node and sets each as its variable
    (slurm_job.sh, run_model.py): the target's checkpoint, which the entry's other
    server checks serve as before, and the one with the DSpark draft, both among the
    checkpoints the nodes stage."""
    models = _load(CI / "models.py")
    entry = models.MODELS[MODEL]
    assert entry["paths"] == {
        TARGET_PATH: f"{models.HF}/deepseek-ai/DeepSeek-V4-Pro",
        DRAFT_PATH: f"{models.HF}/deepseek-ai/DeepSeek-V4-Pro-DSpark",
    }
    assert entry["model_env"] == TARGET_PATH
    assert set(entry["paths"].values()) <= set(models.CHECKPOINTS)


def test_the_recipe_hands_its_servers_the_draft_the_job_names(monkeypatch):
    """With a job's variables the recipe serves the target's checkpoint and hands every
    server it describes the checkpoint with the draft. Without the draft's variable,
    or with it empty, it names no draft, as InferenceX's recipe does not; without
    either variable the checkpoint is the one that recipe serves."""
    recipe, paths = ROOT / "test/e2e/deepseek_v4_server.py", _entry()["paths"]
    for name, path in paths.items():
        monkeypatch.setenv(name, path)
    served = _load(recipe)
    assert served.MODEL == paths[TARGET_PATH]
    for args in (served.ARGS, served.SINGLE_ARGS):
        assert args.count(NAMES_DRAFT) == 1
        assert args[args.index(NAMES_DRAFT) + 1] == paths[DRAFT_PATH]
    monkeypatch.setenv(DRAFT_PATH, "")
    served = _load(recipe)
    assert NAMES_DRAFT not in served.ARGS + served.SINGLE_ARGS
    monkeypatch.delenv(DRAFT_PATH)
    monkeypatch.delenv(TARGET_PATH)
    served = _load(recipe)
    assert NAMES_DRAFT not in served.ARGS + served.SINGLE_ARGS
    assert served.MODEL == "deepseek-ai/DeepSeek-V4-Pro-0813"


def test_the_job_runs_the_files_three_classes():
    """The one file the job hands pytest holds the three classes (by its text: to
    collect it is to import SGLang)."""
    files = _server_tests(_matrix("nightly", MODEL)[MODEL])
    assert files == [SERVER_TESTS]  # (pytest without a file would collect the tree)
    text = (ROOT / SERVER_TESTS).read_text()
    assert [cls for cls in CLASSES if f"\nclass {cls}(" not in text] == []


def test_the_job_names_no_server_that_is_already_up():
    """``TestMonokernelCheck`` and ``TestMonokernelFault`` launch their own servers and
    are skipped where the URL of a server that is already up is given: nothing of the
    CI gives one, and the file reads the variable for that skip alone."""
    named = [
        str(path.relative_to(ROOT))
        for folder in (CI, ROOT / ".github/workflows")
        if folder.is_dir()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and SERVER_URL in path.read_text(errors="replace")
    ]
    assert named == []
    assert SERVER_URL in (ROOT / SERVER_TESTS).read_text()


def test_the_fault_test_turns_gpu_core_dumps_off_itself():
    """Its server stops by a fault on every rank's GPU, and a job's container does not
    set the variable: the file names it (by its text; a run on a node is the proof)."""
    text = (ROOT / SERVER_TESTS).read_text()
    assert '"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"' in text
