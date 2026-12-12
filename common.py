"""Data loading and evaluation helpers shared by train.py and evaluate.py."""
import json
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).parent
PAD, CLS = 0, 1


def load_rows(path=HERE / "data" / "dataset.jsonl"):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load_tokenizer(path=HERE / "tokenizer.json"):
    return Tokenizer.from_file(str(path))


def encode_rows(rows, tok, max_len=128):
    for r, e in zip(rows, tok.encode_batch([r["text"] for r in rows])):
        r["ids"] = [CLS] + e.ids[: max_len - 1]
    return rows


def batches(rows, bs, shuffle=False, gen=None):
    """Yield (task, ids, labels, rows) batches; each batch holds one task only."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    chunks = []
    for task, rs in by_task.items():
        order = torch.randperm(len(rs), generator=gen).tolist() if shuffle else range(len(rs))
        rs = [rs[i] for i in order]
        chunks += [(task, rs[i:i + bs]) for i in range(0, len(rs), bs)]
    if shuffle:
        chunks = [chunks[i] for i in torch.randperm(len(chunks), generator=gen).tolist()]
    for task, rs in chunks:
        L = max(len(r["ids"]) for r in rs)
        ids = torch.zeros(len(rs), L, dtype=torch.long)
        for i, r in enumerate(rs):
            ids[i, : len(r["ids"])] = torch.tensor(r["ids"])
        yield task, ids, torch.tensor([r["label"] for r in rs]), rs


def balanced_acc(y, p):
    accs = [sum(1 for a, b in zip(y, p) if a == c and b == c) / max(1, sum(1 for a in y if a == c))
            for c in sorted(set(y))]
    return sum(accs) / len(accs)


@torch.no_grad()
def evaluate(model, rows, bs=128):
    """Balanced accuracy per task, plus Task P per translator (the confound-free view)."""
    model.eval()
    ys, ps, meta = defaultdict(list), defaultdict(list), defaultdict(list)
    for task, ids, y, rs in batches(rows, bs):
        p = model(ids, task).argmax(-1)
        ys[task] += y.tolist()
        ps[task] += p.tolist()
        meta[task] += rs
    out = {}
    for task in ys:
        out[task] = balanced_acc(ys[task], ps[task])
    if "P" in ys:
        for tr in ("Fowler", "Shorey"):
            idx = [i for i, r in enumerate(meta["P"]) if r["translator"].endswith(tr)]
            out[f"P_{tr}"] = balanced_acc([ys["P"][i] for i in idx], [ps["P"][i] for i in idx])
    return out
