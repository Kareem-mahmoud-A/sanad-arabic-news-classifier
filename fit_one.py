"""Fit one baseline on the saved matrix. One model per process, for memory."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

LABELS = ["Tech", "Finance", "Politics", "Religion", "Medical", "Culture", "Sports"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["nb", "svm", "sgd"])
parser.add_argument("--subset", type=int, default=0, help="use only N training rows")
parser.add_argument("--tag", default="full")
args = parser.parse_args()

X = sp.load_npz("X_all.npz").tocsr()
s = np.load("splits.npz")
tr, va, te = s["train"], s["val"], s["test"]
y_tr, y_te = s["y_train"], s["y_test"]

if args.subset:
    rng = np.random.default_rng(0)
    tr = rng.choice(tr, size=min(args.subset, len(tr)), replace=False)
    y_tr = s["y_train"][np.isin(s["train"], tr)] if False else None
    # keep labels aligned with the sampled indices
    order = {v: i for i, v in enumerate(s["train"])}
    y_tr = np.array([s["y_train"][order[i]] for i in tr])

Xtr = X[tr]
Xte = X[te]
print("training rows", Xtr.shape[0])

if args.model == "nb":
    model = ComplementNB()
elif args.model == "svm":
    model = LinearSVC(C=1.0)
else:
    model = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=30,
                          random_state=0)

model.fit(Xtr, y_tr)
pred = model.predict(Xte)
row = {
    "model": {"nb": "TF-IDF + ComplementNB", "svm": "TF-IDF + linear SVM",
              "sgd": "TF-IDF + SGD (log loss)"}[args.model],
    "tag": args.tag,
    "train_rows": int(Xtr.shape[0]),
    "accuracy": float(accuracy_score(y_te, pred)),
    "macro_f1": float(f1_score(y_te, pred, average="macro")),
}
if hasattr(model, "predict_proba"):
    row["top3_accuracy"] = float(top_k_accuracy_score(y_te, model.predict_proba(Xte), k=3))
else:
    row["top3_accuracy"] = float(top_k_accuracy_score(y_te, model.decision_function(Xte), k=3))
print(row)

path = Path("baseline_results.json")
data = json.loads(path.read_text()) if path.exists() else {"results": []}
data["results"] = [r for r in data["results"] if not (r["model"] == row["model"] and r["tag"] == row["tag"])]
data["results"].append(row)
path.write_text(json.dumps(data, indent=2))
print("saved")
