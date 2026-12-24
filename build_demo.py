"""Build index.html for the SANAD page.

    python build_demo.py

Two models are described on the page and the page never mixes them:

  * the shipped model is TF-IDF + linear SVM, scored on the full 14,160-article test
    split (figures in baseline_results.json);
  * predictions.csv holds 1,500 held-out articles scored by the fine-tuned
    transformer, which is what the mistake browser shows. Its 82.1% on that subset
    is recomputed here from the file rather than quoted from anywhere.

Every published figure is pinned; the build fails if one moves.
"""

import csv
import json
from pathlib import Path

rows = list(csv.DictReader(Path("predictions.csv").open(encoding="utf-8")))
tr = json.loads(Path("transformer.json").read_text())
base = json.loads(Path("baseline_results.json").read_text())

# --- shipped model: TF-IDF + linear SVM on the full test split
svm = next(r for r in base["results"] if r["model"] == "TF-IDF + linear SVM")
assert round(svm["accuracy"], 4) == 0.9542, svm["accuracy"]
assert round(svm["macro_f1"], 4) == 0.9485, svm["macro_f1"]
assert round(svm["top3_accuracy"], 4) == 0.9954, svm["top3_accuracy"]
assert svm["train_rows"] == 113280, svm["train_rows"]

# --- other baselines, kept for the comparison strip
others = {r["model"]: r for r in base["results"]}
assert round(others["TF-IDF + ComplementNB"]["accuracy"], 4) == 0.9252
assert round(others["TF-IDF + SGD (log loss)"]["accuracy"], 4) == 0.9535

# --- transformer: lost on this hardware
assert round(tr["transformer"]["accuracy"], 4) == 0.8213, tr["transformer"]["accuracy"]
assert round(tr["transformer"]["macro_f1"], 4) == 0.8046, tr["transformer"]["macro_f1"]
assert tr["transformer"]["train_rows"] == 7994, tr["transformer"]["train_rows"]
assert round(tr["same_subset_baseline"]["accuracy"], 4) == 0.9327, tr["same_subset_baseline"]["accuracy"]
assert round(tr["same_subset_baseline"]["macro_f1"], 4) == 0.9244, tr["same_subset_baseline"]["macro_f1"]

# --- the 1,500 rows in predictions.csv are the transformer's
CLASSES = ["Culture", "Finance", "Medical", "Politics", "Religion", "Sports", "Tech"]
n = len(rows)
assert n == 1500, n
correct = sum(1 for r in rows if r["true"] == r["predicted"])
assert round(correct / n, 4) == round(tr["transformer"]["accuracy"], 4), (correct / n, tr["transformer"]["accuracy"])
assert all(r["true"] in CLASSES and r["predicted"] in CLASSES for r in rows)

corpus = {"Finance": 39273, "Sports": 29554, "Politics": 20443, "Medical": 19436,
          "Tech": 18685, "Religion": 7474, "Culture": 6735}
assert sum(corpus.values()) == 141600, sum(corpus.values())

cm = [[0] * len(CLASSES) for _ in CLASSES]
for r in rows:
    cm[CLASSES.index(r["true"])][CLASSES.index(r["predicted"])] += 1

items = []
for r in rows:
    text = " ".join(r["text"].split())
    if len(text) > 200:
        text = text[:200].rstrip() + "…"
    items.append({
        "t": CLASSES.index(r["true"]),
        "p": CLASSES.index(r["predicted"]),
        "c": round(float(r["confidence"]), 4),
        "k": [CLASSES.index(x) for x in r["top3"].split(",") if x in CLASSES],
        "x": text,
    })

payload = {
    "classes": CLASSES,
    "corpus": corpus,
    "shipped": {
        "accuracy": svm["accuracy"], "macro_f1": svm["macro_f1"],
        "top3": svm["top3_accuracy"], "train_rows": svm["train_rows"],
        "test_rows": 14160,
    },
    "baselines": [
        {"name": "TF-IDF + linear SVM", "acc": others["TF-IDF + linear SVM"]["accuracy"], "f1": others["TF-IDF + linear SVM"]["macro_f1"], "shipped": True},
        {"name": "TF-IDF + SGD (log loss)", "acc": others["TF-IDF + SGD (log loss)"]["accuracy"], "f1": others["TF-IDF + SGD (log loss)"]["macro_f1"], "shipped": False},
        {"name": "TF-IDF + ComplementNB", "acc": others["TF-IDF + ComplementNB"]["accuracy"], "f1": others["TF-IDF + ComplementNB"]["macro_f1"], "shipped": False},
    ],
    "transformer": {
        "accuracy": tr["transformer"]["accuracy"], "macro_f1": tr["transformer"]["macro_f1"],
        "train_rows": tr["transformer"]["train_rows"], "steps": tr["transformer"]["steps_trained"],
        "max_len": tr["transformer"]["max_len"],
        "subset_baseline_acc": tr["same_subset_baseline"]["accuracy"],
        "subset_baseline_f1": tr["same_subset_baseline"]["macro_f1"],
    },
    "items": items,
    "cm": cm,
}

template = Path("demo_template.html").read_text()
assert "__DATA__" in template
html = template.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
Path("index.html").write_text(html)
print(f"wrote index.html {len(html):,} bytes · {n} transformer predictions · {n - correct} mistakes")
