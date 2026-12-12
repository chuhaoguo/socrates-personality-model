"""Starting point for the pruning session: how fragile is the *normally trained* model?

    python prune_demo.py [checkpoints/best.pt]

1. Unstructured: global magnitude pruning of all Linear weights inside the
   transformer blocks, at increasing sparsity; test accuracy per task.
2. Structured: switch off MLP neurons (neuron_mask), least-important first,
   where importance = mean |activation| on Persona-B training text minus on
   Persona-A training text. This is the naive "remove Persona B" attempt,
   without any regularization. Watch what happens to Persona A and to Task S.

Writes results/prune_baseline.json. Regularization experiments start from here.
"""
import copy
import json
import sys
from pathlib import Path

import torch

from common import HERE, load_rows, load_tokenizer, encode_rows, evaluate, batches
from evaluate import load_model


def block_linears(model):
    return [m for b in model.blocks for m in (b.attn.q, b.attn.k, b.attn.v, b.attn.o, b.mlp.fc1, b.mlp.fc2)]


@torch.no_grad()
def magnitude_prune(model, sparsity):
    m = copy.deepcopy(model)
    ws = [l.weight for l in block_linears(m)]
    allw = torch.cat([w.abs().flatten() for w in ws])
    k = int(sparsity * allw.numel())
    if k:
        thr = allw.kthvalue(k).values
        for w in ws:
            w.mul_(w.abs() > thr)
    return m


@torch.no_grad()
def persona_acc(model, rows):
    """Plain accuracy on Persona A rows and Persona B rows separately."""
    out = {}
    for lab, name in ((0, "A"), (1, "B")):
        rs = [r for r in rows if r["task"] == "P" and r["label"] == lab]
        c = n = 0
        for task, ids, y, _ in batches(rs, 128):
            c += (model(ids, task).argmax(-1) == y).sum().item(); n += len(y)
        out[f"P_acc_{name}"] = c / n
    return out


@torch.no_grad()
def neuron_scores(model, rows):
    """Per-neuron mean |activation| on Persona B text minus Persona A text."""
    for b in model.blocks:
        b.mlp.keep_act = True
    sums = {lab: [torch.zeros(b.mlp.fc1.out_features) for b in model.blocks] for lab in (0, 1)}
    cnt = {0: 0, 1: 0}
    for lab in (0, 1):
        rs = [r for r in rows if r["task"] == "P" and r["label"] == lab]
        for task, ids, y, _ in batches(rs, 128):
            model(ids, task)
            for i, b in enumerate(model.blocks):
                sums[lab][i] += b.mlp.last_act[:, 0].abs().sum(0)   # at [CLS]
            cnt[lab] += len(y)
    for b in model.blocks:
        b.mlp.keep_act = False
    return [sums[1][i] / cnt[1] - sums[0][i] / cnt[0] for i in range(len(model.blocks))]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "checkpoints" / "best.pt"
    model, tok = load_model(path), load_tokenizer()
    rows = encode_rows(load_rows(), tok)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    res = {"unstructured": [], "remove_B_neurons": []}

    print("1) global magnitude pruning (unstructured)")
    for s in (0, .3, .5, .7, .8, .9, .95, .98):
        m = magnitude_prune(model, s)
        r = dict(sparsity=s, **evaluate(m, test), **persona_acc(m, test))
        res["unstructured"].append(r)
        print("  ", json.dumps({k: round(v, 3) for k, v in r.items()}))

    print("2) switch off the most 'Persona-B' MLP neurons (no regularization)")
    scores = neuron_scores(model, train)
    flat = torch.cat(scores)
    order = flat.argsort(descending=True)       # most B-specific first
    d_ff = scores[0].numel()
    for frac in (0, .05, .1, .2, .3, .5):
        m = copy.deepcopy(model)
        for j in order[: int(frac * flat.numel())].tolist():
            m.blocks[j // d_ff].mlp.neuron_mask[j % d_ff] = 0
        r = dict(frac_neurons_off=frac, **evaluate(m, test), **persona_acc(m, test))
        res["remove_B_neurons"].append(r)
        print("  ", json.dumps({k: round(v, 3) for k, v in r.items()}))

    (HERE / "results").mkdir(exist_ok=True)
    json.dump(res, open(HERE / "results" / "prune_baseline.json", "w"), indent=1)


if __name__ == "__main__":
    main()
