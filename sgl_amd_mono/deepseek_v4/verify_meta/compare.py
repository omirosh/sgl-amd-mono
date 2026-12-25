# SPDX-License-Identifier: Apache-2.0
"""Walk SGLang's attention-metadata object tree and compare two of them, bit for bit where SGLang writes."""

import dataclasses

import torch


# ---------------------------------------------------------------- walking and comparing the metadata tree
def _members(obj):
    if dataclasses.is_dataclass(obj):
        return [(f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj)]
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return list(zip(obj._fields, obj))
    if isinstance(obj, dict):
        return [(f"[{k!r}]", v) for k, v in obj.items()]
    if isinstance(obj, (list, tuple)):
        return [(f"[{i}]", v) for i, v in enumerate(obj)]
    slots = getattr(type(obj), "__slots__", None)
    if slots:
        return [(s, getattr(obj, s, None)) for s in slots]
    return None


def leaves(obj, path="md"):
    """(path, value) of every tensor / scalar leaf of the metadata tree."""
    out = []
    mem = _members(obj) if not isinstance(obj, torch.Tensor) else None
    if mem is None:
        out.append((path, obj))
        return out
    out.append((path + ".__type__", type(obj).__name__))
    for name, v in mem:
        sub = f"{path}.{name}" if not name.startswith("[") else path + name
        out.extend(leaves(v, sub))
    return out


# tensors SGLang leaves (partly) unwritten: compared by dtype / shape only, or by their written ranges
UNWRITTEN = (".topk_metadata",)
RAGGED = {  # path suffix -> (indptr path suffix, which part is written by the build)
    ".unified.swa_indices": (".unified.swa_indptr", "all"),
    ".unified.hca_indices": (".unified.hca_indptr", "all"),
    ".unified.csa_indices": (".unified.csa_indptr", "swa_prefix"),
}


def compare(want, got):
    """List of disagreements between two metadata trees (empty: bitwise the same where SGLang writes)."""
    return compare_dicts(dict(leaves(want)), dict(leaves(got)))


def compare_dicts(a, b):
    """compare() on two {path: leaf} dicts (``a`` is SGLang's)."""
    bad = []
    if a.keys() != b.keys():
        bad.append(
            f"paths differ: only SGLang {sorted(a.keys() - b.keys())[:8]}, only ours {sorted(b.keys() - a.keys())[:8]}"
        )
    for p in sorted(a.keys() & b.keys()):
        x, y = a[p], b[p]
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
                bad.append(f"{p}: {type(y).__name__} vs SGLang {type(x).__name__}")
                continue
            if x.dtype != y.dtype or x.shape != y.shape:
                bad.append(
                    f"{p}: {y.dtype}{tuple(y.shape)} vs SGLang {x.dtype}{tuple(x.shape)}"
                )
                continue
            if any(p.endswith(u) for u in UNWRITTEN):
                continue
            rag = next((v for k, v in RAGGED.items() if p.endswith(k)), None)
            if rag is not None:
                ip = p[: -len(next(k for k in RAGGED if p.endswith(k)))] + rag[0]
                indptr = a[ip].cpu().tolist()
                if a[ip].cpu().tolist() != b[ip].cpu().tolist():
                    bad.append(f"{p}: indptr differs")
                    continue
                xs, ys = x.cpu(), y.cpu()
                if rag[1] == "all":
                    n = indptr[-1]
                    if not torch.equal(xs[:n], ys[:n]):
                        bad.append(f"{p}: values differ in [0, {n})")
                else:
                    swa = (
                        a[p[: -len(".unified.csa_indices")] + ".swa_topk_lengths"]
                        .cpu()
                        .tolist()
                    )
                    for t in range(len(swa)):
                        s = slice(indptr[t], indptr[t] + swa[t])
                        if not torch.equal(xs[s], ys[s]):
                            bad.append(f"{p}: row {t} SWA prefix differs")
                            break
                continue
            x, y = x.cpu(), y.cpu()
            if not torch.equal(x, y):
                diff = (x != y).nonzero()
                bad.append(
                    f"{p}: {int((x != y).sum())} values differ, first at {diff[0].tolist()}: {y[tuple(diff[0])].item()} vs SGLang {x[tuple(diff[0])].item()}"
                )
        else:
            if x != y and not (callable(x) and callable(y)):
                bad.append(f"{p}: {y!r} vs SGLang {x!r}")
    return bad
