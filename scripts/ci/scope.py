"""Which models a PR runs, and the review rules its file list alone decides.

    python scripts/ci/scope.py --files files.json --title "PR title" \\
        --pr-dir pr [--models deepseek_v41,glm53] --out scope.json

``files.json`` is the PR's file list as the GitHub API returns it (``pulls/N/files``:
``filename``, ``status``, ``patch``). Reads the PR's tree (``--pr-dir``) for its model
READMEs and its spec registry; nothing from the PR runs here. Writes ``scope.json``
(``common`` and the models, each with its checks) and, under GitHub Actions, the
``matrix`` (the models: a JSON list of {model, checks}, the checks comma-separated),
``common_checks``, ``has_models`` and ``title_type`` step outputs.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    CANARY_MODELS,
    GAIN_TYPES,
    MAX_PACKAGES_MEASURED,
    MODELS,
    SHARED_PATHS,
    SPEED_TYPES,
    checks_for,
)

TITLE = re.compile(r"^\[(\w+)\] ")
# The models a PR can run: an entry with "pr": False (models.py) runs only when
# named, in a dispatch's `models`.
PR_MODELS = {k: m for k, m in MODELS.items() if m.get("pr", True)}
# The spec registry. Its tables name each architecture's spec; the rest is shared code.
REGISTRY, TABLES = "sgl_amd_mono/__init__.py", ("SPECS", "IMPLEMENTATIONS")


def package_of(path: str):
    """The model package a path belongs to: sgl_amd_mono/<pkg>/..., or a GPU test of it.

    ``test/unit/`` runs only in ``test (common)`` and ``unit-tests (CPU)``, never in
    ``test (<model>)``, so unit-test paths return None here.
    """
    parts = Path(path).parts
    if len(parts) > 2 and parts[0] == "sgl_amd_mono":
        return parts[1]
    if len(parts) > 2 and parts[0] == "test" and parts[1] != "unit":
        name = Path(path).stem
        # test/kernels/<pkg>/..., test/e2e/<pkg>_server.py, test/*/test_<pkg>_*.py:
        # the longest package name that prefixes the file's or its directory's name
        cands = [parts[2] if len(parts) > 3 else "", re.sub(r"^test_", "", name)]
        pkgs = {p for m in MODELS.values() for p in m["packages"]}
        hits = [
            p
            for p in pkgs
            for c in cands
            if c == p or c.startswith(p + "_") or c.startswith(p + ".")
        ]
        return max(hits, key=len) if hits else None
    return None


def before(text: str, patch: str) -> str:
    """A file before the PR: ``text`` with the API's ``patch`` of it undone."""
    new, old, at = text.split("\n"), [], 0
    for line in patch.split("\n"):
        if m := re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line):
            old += new[at : int(m[1]) - 1]
            at = int(m[1]) - 1
        elif line.startswith("-"):
            old.append(line[1:])
        elif not line.startswith("\\"):  # "\ No newline at end of file"
            old += [] if line.startswith("+") else [new[at]]
            at += 1
    return "\n".join(old + new[at:])


def registry_entries(text: str):
    """The registry's entries, {(implementation, architecture, model type): spec path},
    and the rest of the module, comments aside. Parsed, never run."""
    tree, entries = ast.parse(text), {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if (name := ast.unparse(target)) in TABLES:
                table, node.value = ast.literal_eval(node.value), None
                for impl, t in ({"": table} if name == "SPECS" else table).items():
                    for (arch, model_type), path in t.items():
                        entries[impl, arch, model_type] = path
    return entries, ast.dump(tree)


def registered(files, pr_dir: Path):
    """The architectures whose registry entries a PR changes, and the packages of those
    entries; None if it changes anything else in the registry, or that cannot be told."""
    try:
        f = next(f for f in files if f["filename"] == REGISTRY)
        path, patch = pr_dir / REGISTRY, f["patch"]  # (a large diff has no patch)
        text = b"" if path.is_symlink() else path.read_bytes()
        # a push after this checkout changes the PR's file list, not the checkout
        if hashlib.sha1(b"blob %d\0" % len(text) + text).hexdigest() != f["sha"]:
            raise ValueError("the checkout has another version of it")
        if len(re.findall(r"^[+-]", patch, re.M)) != f["changes"]:
            raise ValueError("its patch is not whole")
        new, rest = registry_entries(text.decode())
        old, rest_before = registry_entries(before(text.decode(), patch))
        changed = old.items() ^ new.items()
        names = {
            n for (_, arch, _), path in changed for n in (arch, path.split(".")[1])
        }
    except Exception as e:
        print(f"{REGISTRY}: {type(e).__name__}: {e}; every model runs")
        return None
    return names if rest == rest_before else None


# Why a model's job has no server-speed or no server-accuracy: the sentence the
# report prints under the job's title.
TESTS_ONLY = (
    "no server-speed or server-accuracy: the served kernels are the base branch's"
)
SPEED_ONLY = "no server-accuracy"
NO_SPEED = "no server-speed (non-[Perf] PR: add run-ci-perf to measure)"


def _canary_subset(candidates) -> list[str]:
    """Pick up to ``len(CANARY_MODELS)`` representative models from ``candidates``,
    preferring ``CANARY_MODELS`` and filling deterministically from the rest."""
    limit = len(CANARY_MODELS)
    chosen = [k for k in CANARY_MODELS if k in candidates]
    for k in sorted(candidates):
        if len(chosen) >= limit:
            break
        if k not in chosen:
            chosen.append(k)
    return chosen


def _checks_note(*, speed: bool, accuracy: bool) -> str:
    parts = []
    if not accuracy:
        parts.append(SPEED_ONLY)
    if not speed:
        parts.append(NO_SPEED)
    return "; ".join(parts)


def models_for(files, pr_dir: Path, *, run_speed: bool = False, run_all: bool = False):
    """The models a file list runs: {model: (why, speed, accuracy)}, the last two
    as ``models.checks_for`` takes them. Every model job runs server-startup,
    server-tests, kernel-tests and kernel-speed, and on top of them:

    * its own package code (``sgl_amd_mono/<pkg>/``) changed: server-accuracy, plus
      server-speed when ``run_speed`` (``[Perf]`` PR or ``run-ci-perf`` label);
    * shared code changed, or code changed in more than ``MAX_PACKAGES_MEASURED``
      model packages (a refactor): the 2-model canary gate (``CANARY_MODELS``, or
      all models with ``run_all`` / ``run-ci-all``), no server-accuracy, plus
      server-speed only when ``run_speed``;
    * a registry entry it uses (one of its ``archs``, or of its packages) changed, and
      nothing else in the registry: no server-accuracy, plus server-speed only when
      ``run_speed``;
    * only its tests changed: neither, which would measure the same kernels as
      the base branch.

    ``common`` (unit-tests and the common kernel-tests) also runs when no model changed."""
    # (a renamed file counts for its old path too)
    changed = [f[k] for f in files for k in ("filename", "previous_filename") if k in f]
    code = {
        p for f in changed if f.startswith("sgl_amd_mono/") and (p := package_of(f))
    }
    tests = {p for f in changed if f.startswith("test/") and (p := package_of(f))}

    def changed_in(m, pkgs):
        return ", ".join(sorted(set(m["packages"]) & pkgs))

    def with_note(why: str, *, speed: bool, accuracy: bool) -> str:
        note = _checks_note(speed=speed, accuracy=accuracy)
        return f"{why}; {note}" if note else why

    models = {
        key: (f"{changed_in(m, tests)} tests changed; {TESTS_ONLY}", False, False)
        for key, m in PR_MODELS.items()
        if set(m["packages"]) & tests
    }
    shared = {f for f in changed if f.startswith(SHARED_PATHS)}
    specs = registered(files, pr_dir) if REGISTRY in shared else set()
    if specs is not None:
        shared.discard(REGISTRY)
        for key, m in PR_MODELS.items():
            if hit := specs & {*m["packages"], *m.get("archs", specs)}:
                why = f"the registered spec of {', '.join(sorted(hit))} changed"
                models[key] = (
                    with_note(why, speed=run_speed, accuracy=False),
                    run_speed,
                    False,
                )
    if shared:
        why = f"shared code changed ({', '.join(sorted(shared)[:3])})"
        if run_all:
            targets = list(PR_MODELS)
            gate_why = why
        else:
            targets = [k for k in CANARY_MODELS if k in PR_MODELS]
            gate_why = (
                f"{why} (canary gate: {len(targets)} of {len(PR_MODELS)} models; "
                "add run-ci-all for all models)"
            )
        models.update(
            {
                k: (
                    with_note(gate_why, speed=run_speed, accuracy=False),
                    run_speed,
                    False,
                )
                for k in targets
            }
        )
        models["common"] = (why, False, False)
    touched = {key: m for key, m in PR_MODELS.items() if set(m["packages"]) & code}
    pkgs = code & {p for m in touched.values() for p in m["packages"]}
    if len(pkgs) > MAX_PACKAGES_MEASURED:
        why = f"code changed in {len(pkgs)} model packages, more than {MAX_PACKAGES_MEASURED}"
        if run_all:
            selected = list(touched)
            gate_why = why
        else:
            selected = _canary_subset(touched)
            gate_why = (
                f"{why} (canary gate: {len(selected)} of {len(touched)} models; "
                "add run-ci-all for all touched models)"
            )
        models.setdefault("common", (why, False, False))
        models.update(
            {
                key: (
                    with_note(gate_why, speed=run_speed, accuracy=False),
                    run_speed,
                    False,
                )
                for key in selected
            }
        )
    else:
        models.update(
            {
                key: (
                    with_note(
                        f"{changed_in(m, code)} changed",
                        speed=run_speed,
                        accuracy=True,
                    ),
                    run_speed,
                    True,
                )
                for key, m in touched.items()
            }
        )
    if models:
        return models
    left_out = sorted(
        k
        for k, m in MODELS.items()
        if k not in PR_MODELS
        and {*m["packages"], *m.get("archs", [])} & (code | tests | specs)
    )
    if left_out:
        why = (
            f"{', '.join(left_out)} not in the PR test (a dispatch with models runs it)"
        )
        return {"common": (why, False, False)}
    if any(f.startswith("test/unit/") for f in changed):
        return {"common": ("only unit tests changed", False, False)}
    return {"common": ("no model in the CI changed", False, False)}


def codeowners_rule(files):
    """The rule: do not modify .github/CODEOWNERS. A new model's added owner line
    (the PR template asks for one) is left to the reviewer; any other edit fails."""
    for f in files:
        if f["filename"] != ".github/CODEOWNERS":
            continue
        if f.get("status") != "modified":
            return "fail", f".github/CODEOWNERS is {f.get('status')}"
        lines = (f.get("patch") or "").splitlines()
        removed = [x for x in lines if x.startswith("-") and not x.startswith("---")]
        if removed:
            return "fail", f"changes existing owner lines: {removed[0][1:].strip()!r}"
        return "warn", "adds owner lines; a maintainer confirms the new model's owner"
    return "pass", "not modified"


def doc_rule(files, pr_dir: Path):
    """Doc: each changed model package explains its files in a README.md."""
    pkgs = sorted(
        {
            Path(f["filename"]).parts[1]
            for f in files
            if f["filename"].startswith("sgl_amd_mono/")
            and len(Path(f["filename"]).parts) > 2
            and Path(f["filename"]).parts[1] != "common"
            and f.get("status") != "removed"
        }
    )
    missing = [
        p for p in pkgs if not (pr_dir / "sgl_amd_mono" / p / "README.md").exists()
    ]
    if not pkgs:
        return "pass", "no model package changed"
    if missing:
        return "warn", f"no README.md in sgl_amd_mono/{{{','.join(missing)}}}"
    return "pass", f"README.md in sgl_amd_mono/{{{','.join(pkgs)}}}"


def new_model_rule(files):
    """A model package no entry in the base branch's models.py covers: the CI cannot
    run it in this PR (its scripts and models.py come from the base branch), only
    from the next PR after its entry merges."""
    known = {p for m in MODELS.values() for p in m["packages"]} | {"common"}
    new = sorted(
        {
            Path(f["filename"]).parts[1]
            for f in files
            if f["filename"].startswith("sgl_amd_mono/")
            and len(Path(f["filename"]).parts) > 2
            and f.get("status") != "removed"
        }
        - known
    )
    if not new:
        return "pass", "every changed model package is in the CI"
    return (
        "warn",
        f"not in the CI yet: sgl_amd_mono/{{{','.join(new)}}}. Add its entry to "
        "scripts/ci/models.py; it runs from the PR after that entry merges, so give "
        "this PR's accuracy and speed results by hand",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--pr-dir", required=True)
    ap.add_argument("--models", default="", help="comma-separated: run these instead")
    ap.add_argument(
        "--speed",
        action="store_true",
        help="run server-speed even for non-[Perf] PRs (run-ci-perf label)",
    )
    ap.add_argument(
        "--all-models",
        action="store_true",
        help="run every PR/touched model instead of the canary gate (run-ci-all label)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = TITLE.match(args.title)
    title_type = m.group(1) if m else ""
    run_speed = args.speed or (title_type in SPEED_TYPES)

    files = json.loads(Path(args.files).read_text())
    if args.models.strip():
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        unknown = [k for k in keys if k not in MODELS and k != "common"]
        if unknown:
            sys.exit(f"unknown models {unknown}; known: common, {sorted(MODELS)}")
        models = {k: ("requested", True, True) for k in keys}
    else:
        models = models_for(
            files, Path(args.pr_dir), run_speed=run_speed, run_all=args.all_models
        )
    # every run tests `common` first, as a job of its own
    models.setdefault("common", ("every PR runs it before its models", False, False))
    models = {
        k: {"why": why, "checks": checks_for(k, "pr", speed, accuracy)}
        for k, (why, speed, accuracy) in models.items()
    }
    scope = {
        "models": models,
        "title_type": title_type,
        "needs_gain": title_type in GAIN_TYPES,
        "rules": {
            "codeowners": codeowners_rule(files),
            "doc": doc_rule(files, Path(args.pr_dir)),
            "new_model": new_model_rule(files),
        },
        "files": len(files),
    }
    Path(args.out).write_text(json.dumps(scope, indent=2))
    print(json.dumps(scope, indent=2))
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            # the model jobs; `common` is a job of its own, before them
            matrix = [
                {"model": k, "checks": ",".join(v["checks"])}
                for k, v in sorted(models.items())
                if k != "common"
            ]
            f.write(f"matrix={json.dumps(matrix)}\n")
            f.write(f"common_checks={','.join(models['common']['checks'])}\n")
            f.write(f"has_models={str(bool(matrix)).lower()}\n")
            f.write(f"title_type={title_type}\n")


if __name__ == "__main__":
    main()
