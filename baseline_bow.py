"""Reference point: bag-of-words logistic regression on the same splits.

Tells us how much of each task can be solved by word counts alone.
"""
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from common import load_rows


def main():
    rows = load_rows()
    res = {}
    for task in "SP":
        R = [r for r in rows if r["task"] == task]
        tr = [r for r in R if r["split"] == "train"]
        te = [r for r in R if r["split"] == "test"]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = vec.fit_transform([r["text"] for r in tr])
        clf = LogisticRegression(C=4, max_iter=2000, class_weight="balanced")
        clf.fit(X, [r["label"] for r in tr])
        p = clf.predict(vec.transform([r["text"] for r in te]))
        res[task] = balanced_accuracy_score([r["label"] for r in te], p)
        if task == "P":
            for t in ("Fowler", "Shorey"):
                idx = [i for i, r in enumerate(te) if r["translator"].endswith(t)]
                res[f"P_{t}"] = balanced_accuracy_score([te[i]["label"] for i in idx], [p[i] for i in idx])
        names = vec.get_feature_names_out()
        order = clf.coef_[0].argsort()
        print(task, "class-0 words:", ", ".join(names[order[:12]]))
        print(task, "class-1 words:", ", ".join(names[order[-12:]]))
    print(json.dumps({k: round(v, 4) for k, v in res.items()}))
    json.dump(res, open("baseline_bow_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
