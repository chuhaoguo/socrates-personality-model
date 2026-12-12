"""Evaluate a trained checkpoint on the held-out test split.

    python evaluate.py [checkpoints/best.pt]

Prints balanced accuracy per task, Task P per translator, per-work accuracy,
and the model's answers on hand-written probe sentences that appear nowhere in Plato.
Writes results/test_results.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

from common import HERE, load_rows, load_tokenizer, encode_rows, evaluate, batches, CLS
from model import Config, SocratesModel

# Written for this project, not taken from Plato. Labels are what each persona
# would most plausibly say (A = early Socrates, B = middle Socrates).
PROBES_P = [
    ("Tell me then, NAME, what is courage? For I confess that I myself do not know.", 0),
    ("No one does wrong willingly; whoever errs does so out of ignorance of the good.", 0),
    ("I would rather suffer injustice than commit it, and I will not change my ways even if I am put to death.", 0),
    ("Then you have not yet told me what piety itself is, but only something that happens to be pious.", 0),
    ("The soul has three parts: the reasoning part, the spirited part, and the appetitive part.", 1),
    ("The philosopher alone beholds the Form of the Good, and so philosophers must rule the city.", 1),
    ("What we call learning is really recollection of what the soul saw before it was born.", 1),
    ("The objects of sense are mere images; true being belongs only to the eternal and unchanging Forms.", 1),
]
PROBES_S = [
    ("Yes, by Zeus, that is certainly true, and I agree with you entirely.", 0),
    ("I do not follow you; explain again what you mean, for I am quite at a loss.", 0),
    ("Then let us examine it together: if what you say is true, must it not follow that the just man is also wise?", 1),
    ("Come now, my friend, answer me this one question and then we shall see whether your account holds.", 1),
]


def load_model(path):
    ck = torch.load(path, weights_only=False)
    m = SocratesModel(Config(**ck["config"]))
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def predict(model, tok, texts, task):
    out = []
    for t in texts:
        ids = torch.tensor([[CLS] + tok.encode(t).ids[:127]])
        out.append(model(ids, task).softmax(-1)[0, 1].item())
    return out


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "checkpoints" / "best.pt"
    model, tok = load_model(path), load_tokenizer()
    rows = encode_rows(load_rows(), tok)
    test = [r for r in rows if r["split"] == "test"]
    res = {"test": evaluate(model, test)}

    # per-work accuracy (plain accuracy, since each work has one label for P)
    per = defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for task, ids, y, rs in batches(test, 128):
            p = model(ids, task).argmax(-1)
            for r, a, b in zip(rs, y.tolist(), p.tolist()):
                k = f"{task}:{r['source']}"
                per[k][0] += int(a == b); per[k][1] += 1
    res["per_work"] = {k: round(c / n, 3) for k, (c, n) in sorted(per.items())}

    res["probes"] = {}
    for task, probes in (("P", PROBES_P), ("S", PROBES_S)):
        ps = predict(model, tok, [t for t, _ in probes], task)
        res["probes"][task] = [dict(text=t, expected=y, p_class1=round(p, 3),
                                    correct=int((p > .5) == y)) for (t, y), p in zip(probes, ps)]

    print("TEST balanced accuracy:", json.dumps({k: round(v, 4) for k, v in res["test"].items()}))
    print("per work:", json.dumps(res["per_work"]))
    for task in ("P", "S"):
        name = "P(persona B)" if task == "P" else "P(Socrates)"
        for r in res["probes"][task]:
            print(f"  [{task}] {name}={r['p_class1']:.2f} expected={r['expected']} | {r['text'][:80]}")
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(res, open(HERE / "results" / "test_results.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
