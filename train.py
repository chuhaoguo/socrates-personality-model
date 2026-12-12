"""Train the Socrates model from scratch (CPU is fine).

    python train.py                  # full run, writes checkpoints/ and logs
    python train.py --epochs 1       # quick smoke test

Resumes automatically from checkpoints/last.pt if it exists.
The saved best model is checkpoints/best.pt (chosen by mean validation
balanced accuracy over the two tasks).
"""
import argparse
import json
import math
import time
from collections import Counter

import torch
import torch.nn.functional as F

from common import HERE, load_rows, load_tokenizer, encode_rows, batches, evaluate
from model import Config, SocratesModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--out", default="checkpoints")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = HERE / a.out
    out.mkdir(exist_ok=True)

    tok = load_tokenizer()
    rows = encode_rows(load_rows(), tok)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    # class weights (inverse frequency) per task, so the minority class matters
    cw = {}
    for t in "SP":
        c = Counter(r["label"] for r in train if r["task"] == t)
        cw[t] = torch.tensor([len(train) / (2 * c[k]) for k in (0, 1)], dtype=torch.float)

    cfg = Config(vocab_size=tok.get_vocab_size(), dropout=a.dropout)
    model = SocratesModel(cfg)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    steps_per_epoch = sum(1 for _ in batches(train, a.bs))
    total, warm = a.epochs * steps_per_epoch, 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))

    state = dict(epoch=0, best=-1, bad=0, log=[])
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); state = ck["state"]
        print(f"resumed at epoch {state['epoch']}")

    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.2f}M, "
          f"{steps_per_epoch} steps/epoch, train {len(train)} val {len(val)}")
    gen = torch.Generator().manual_seed(a.seed)
    while state["epoch"] < a.epochs and state["bad"] < a.patience:
        gen.manual_seed(a.seed * 1000 + state["epoch"])
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for task, ids, y, _ in batches(train, a.bs, shuffle=True, gen=gen):
            loss = F.cross_entropy(model(ids, task), y, weight=cw[task])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); n += 1
        state["epoch"] += 1
        m = evaluate(model, val)
        score = (m["S"] + m["P"]) / 2
        rec = dict(epoch=state["epoch"], loss=round(tot / n, 4), sec=round(time.time() - t0),
                   **{k: round(v, 4) for k, v in m.items()})
        state["log"].append(rec)
        print(json.dumps(rec), flush=True)
        if score > state["best"]:
            state["best"], state["bad"] = score, 0
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                        "epoch": state["epoch"], "val": m}, out / "best.pt")
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state}, out / "last.pt")
    json.dump({"args": vars(a), "log": state["log"]}, open(out / "train_log.json", "w"), indent=1)
    print("done; best mean val balanced acc", round(state["best"], 4))


if __name__ == "__main__":
    main()
