"""unit-tests on a CPU runner: every test under ``test/unit``, on every push. A
fast first look: the verdict is ``unit-tests`` in ``common``, in the SGLang image.

    python scripts/ci/cpu_tests.py --pr pr --base base --out cpu-tests

Runs ``pytest test/unit`` in the PR's checkout against the ROCm image's SGLang
source (``PYTHONPATH``). Only when the PR has non-GPU failures, and ``--base`` is
given, does it re-run the failing test files on the base branch (falling back to
all of ``test/unit`` if a failure cannot be mapped to a file) and fail on the
PR's new failures only: a test that fails on the base branch too, with the same
message (``run_model.same_failure``), is the base branch's. A push to main is
compared with the commit before it. Without ``--base`` (a branch's first push)
every failure fails. Prints a markdown summary for the job summary; pytest's own
output goes to stderr.
"""

import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_model import failure_signature, same_failure

TIMEOUT = 1800
# a failure that only says this runner lacks AITER or a GPU: `common` runs such a
# test, in the SGLang image
NEEDS_GPU = re.compile(
    r"No module named '(aiter|flydsl\._mlir)|No CUDA GPUs are available"
    r"|Torch not compiled with CUDA enabled|Found no NVIDIA driver|no HIP GPUs"
)


def _test_id_to_relpath(root: Path, tid: str) -> str | None:
    """Map a JUnit testcase id (``test.unit.foo.Cls::bar`` or a file path on
    collection error) back to its relative ``.py`` path under ``root``."""
    head = tid.split("::", 1)[0]
    if head.endswith(".py") and (root / head).is_file():
        return Path(head).as_posix()
    parts = head.split(".")
    for n in range(len(parts), 0, -1):
        rel = Path(*parts[:n]).with_suffix(".py")
        if (root / rel).is_file():
            return rel.as_posix()
    return None


def base_targets_for(pr_root: Path, base_root: Path, failed: list[str]) -> list[str]:
    """The pytest paths to run on ``base_root`` for ``failed`` test ids.

    Maps each failing test id to its ``.py`` file under ``pr_root`` and returns
    the subset that exists on ``base_root`` (empty if every failing file is new
    in the PR). Falls back to ``["test/unit"]`` if any id cannot be mapped, so
    base failures are never misclassified as new.
    """
    mapped: set[str] = set()
    for tid in failed:
        rel = _test_id_to_relpath(pr_root, tid)
        if rel is None:
            return ["test/unit"]
        mapped.add(rel)
    return sorted(rel for rel in mapped if (base_root / rel).is_file())


def run_unit(src: Path, xml: Path, targets: list[str] | None = None) -> dict:
    """pytest ``targets`` (default ``["test/unit"]``) of the checkout ``src``:
    counts, and how each failure failed ({test id: signature}); None for the
    signatures when pytest wrote no junit XML (it did not run, or timed out
    before writing it)."""
    xml.unlink(missing_ok=True)
    paths = targets if targets is not None else ["test/unit"]
    try:
        rc = subprocess.run(
            # a file that does not import is one failure; the other files still run
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rA",
                "--continue-on-collection-errors",
                f"--junitxml={xml}",
                *paths,
            ],
            cwd=src,
            timeout=TIMEOUT,
            stdout=sys.stderr,  # stdout is the job summary
            check=False,
        ).returncode
    except subprocess.TimeoutExpired:
        rc = 124
    res = {
        "rc": rc,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "failed_msgs": None,
        "gpu_only": set(),
    }
    if not xml.exists():
        return res
    state, msgs = {}, {}
    for case in ET.parse(xml).getroot().iter("testcase"):
        cls, name = case.get("classname"), case.get("name")
        tid = f"{cls}::{name}" if cls else name  # a file that did not import: its path
        bad = [c for c in case if c.tag in ("failure", "error")]
        if bad:
            state[tid] = "failed"
            msgs.setdefault(tid, failure_signature(bad[0], src.resolve()))
            # a file that does not import says why in its text, not its message
            if NEEDS_GPU.search(f"{bad[0].get('message') or ''} {bad[0].text or ''}"):
                res["gpu_only"].add(tid)
        elif any(c.tag == "skipped" for c in case):
            state.setdefault(tid, "skipped")
        else:
            state.setdefault(tid, "passed")
    for st in state.values():
        res[st] += 1
    res["failed_msgs"] = msgs
    return res


def _names(ids, n=5):
    short = [f"`{i.removeprefix('test.unit.')}`" for i in ids[:n]]
    return ", ".join(short) + (f" and {len(ids) - n} more" if len(ids) > n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr", required=True, help="the PR's checkout")
    ap.add_argument("--base", default="", help="its base branch's checkout, if any")
    ap.add_argument("--out", required=True, help="where the junit XML files go")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pr_root = Path(args.pr)
    base_root = Path(args.base) if args.base else None

    pr = run_unit(pr_root, out / "unit-tests-pr.xml")
    sglang = os.environ.get("SGLANG_SHA", "?")

    lines = [
        "## unit-tests (CPU)",
        "",
        (
            f"`test/unit` on CPU against SGLang `{sglang}`: "
            f"{pr['passed']} passed, {pr['failed']} failed, {pr['skipped']} skipped "
            f"(pytest exit {pr['rc']})."
        ),
        "",
    ]
    if pr["failed_msgs"] is None:
        lines.append(
            "❌ pytest wrote no results"
            + (" (timed out)" if pr["rc"] == 124 else "")
            + "; see the step log."
        )
        print("\n".join(lines))
        return 1
    if pr["rc"] not in (0, 1):
        # pytest stopped partway (interrupted, an internal error): what it did not
        # run cannot be compared with the base branch
        lines.append(
            f"❌ pytest exited {pr['rc']}: not every test ran; see the step log."
        )
        print("\n".join(lines))
        return 1
    # what this runner cannot run (no AITER, no GPU) is `common`'s to judge, in the
    # SGLang image on a GPU node: a new test that needs them does not fail here
    gpu_only = sorted(pr["gpu_only"])
    failed = sorted(i for i in pr["failed_msgs"] if i not in gpu_only)
    if not failed:
        new, known, why = [], [], ""
    elif base_root is None:
        new, known, why = failed, [], "no base branch to compare with"
    else:
        targets = base_targets_for(pr_root, base_root, failed)
        if not targets:
            base = {"failed_msgs": {}}
        else:
            print(
                f"[cpu-tests] re-running {len(targets)} failing target(s) on base: "
                + ", ".join(targets),
                file=sys.stderr,
            )
            base = run_unit(base_root, out / "unit-tests-base.xml", targets=targets)
        if base["failed_msgs"] is None:
            new, known, why = failed, [], "the base branch's run wrote no results"
        else:
            new = [
                i
                for i in failed
                if not same_failure(pr["failed_msgs"][i], base["failed_msgs"].get(i))
            ]
            known = [i for i in failed if i not in new]
            why = ""
    if gpu_only:
        lines.append(
            f"➖ {len(gpu_only)} need AITER or a GPU; `test (common)` runs them, in the SGLang image: {_names(gpu_only)}"
        )
    if known:
        lines.append(
            f"⚠️ {len(known)} also fail on the base branch, the same way (not this PR's): {_names(known)}"
        )
    if new:
        lines.append(
            f"❌ **{len(new)} new failure(s)**: {_names(new)}"
            + (f" ({why})" if why else "")
        )
        lines += ["", "<details><summary>Messages</summary>", ""]
        lines += [f"- `{i}`: {pr['failed_msgs'][i][:300]}" for i in new]
        lines += ["", "</details>"]
    elif not known and not gpu_only:
        lines.append("✅ every test passed")
    print("\n".join(lines))
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
