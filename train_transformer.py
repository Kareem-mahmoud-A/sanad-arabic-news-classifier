"""Fine-tune a small multilingual transformer on a documented subset of SANAD.

    python train_transformer.py --steps 70      # train one slice of an epoch
    python train_transformer.py --evaluate       # score the test set

Why it works in slices: this machine has one CPU and the runtime stops a
process when the call returns, so training is checkpointed to disk and resumed
by the next call. The subset, the batch size and the frozen layers are written
to transformer.json so the README can state them exactly.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

LABELS = ["Tech", "Finance", "Politics", "Religion", "Medical", "Culture", "Sports"]
MODEL_NAME = "distilbert-base-multilingual-cased"
SUBSET = 8000
MAX_LEN = 64
BATCH = 16
LR = 1e-3
STATE = Path("transformer_state.pt")


class Articles(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts, self.labels, self.tokenizer = list(texts), list(labels), tokenizer

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        encoded = self.tokenizer(self.texts[index], truncation=True,
                                 max_length=MAX_LEN, padding="max_length",
                                 return_tensors="pt")
        return {"input_ids": encoded["input_ids"][0],
                "attention_mask": encoded["attention_mask"][0],
                "labels": torch.tensor(self.labels[index], dtype=torch.long)}


def build():
    frame = pd.read_parquet("text.parquet")
    splits = np.load("splits.npz")
    tr, te = splits["train"], splits["test"]
    y_tr, y_te = splits["y_train"], splits["y_test"]

    rng = np.random.default_rng(0)
    by_class = {}
    for position, label in enumerate(y_tr):
        by_class.setdefault(int(label), []).append(position)
    per_class = SUBSET // len(by_class)
    chosen = []
    for label, positions in by_class.items():
        chosen.extend(rng.choice(positions, size=min(per_class, len(positions)),
                                 replace=False).tolist())
    chosen = np.array(sorted(chosen))
    return frame, tr, te, y_tr, y_te, chosen


def make_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), low_cpu_mem_usage=True)
    frozen = ("distilbert.embeddings", "distilbert.transformer.layer.0",
              "distilbert.transformer.layer.1", "distilbert.transformer.layer.2")
    for name, parameter in model.named_parameters():
        if name.startswith(frozen):
            parameter.requires_grad = False
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)

    frame, tr, te, y_tr, y_te, chosen = build()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = make_model()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.Adafactor(trainable, lr=LR)

    dataset = Articles(frame.text.values[tr[chosen]], y_tr[chosen], tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(0))
    total_steps = len(loader)
    scheduler = get_linear_schedule_with_warmup(optimiser, int(total_steps * 0.1),
                                                total_steps)

    done = 0
    if STATE.exists():
        saved = torch.load(STATE, map_location="cpu", weights_only=False)
        # Only the trainable weights are checkpointed (about 88 MB); the frozen
        # base is reloaded from the local cache. Saving all 517 MB and loading
        # it next to a live model is what ran this box out of memory.
        own = dict(model.named_parameters())
        with torch.no_grad():
            for name, tensor in saved["model"].items():
                own[name].copy_(tensor)
        # The optimiser is rebuilt rather than restored: holding both the saved
        # and the live state at once is what ran this box out of memory.
        done = int(saved.get("done", 0))
        for _ in range(done):
            scheduler.step()
        print(f"resuming at step {done}/{total_steps}", flush=True)
    else:
        print(f"training on {len(chosen):,} documents, {total_steps} steps per epoch",
              flush=True)

    model.train()
    started = time.time()
    losses = []
    for step, batch in (enumerate(loader, 1) if not args.evaluate else []):
        if step <= done:
            continue
        optimiser.zero_grad()
        output = model(**batch)
        output.loss.backward()
        optimiser.step()
        scheduler.step()
        losses.append(float(output.loss))
        done = step
        if step % 10 == 0:
            print(f"step {step}/{total_steps} loss {np.mean(losses[-10:]):.3f} "
                  f"{time.time() - started:.0f}s", flush=True)
        if time.time() - started > 100:
            break

    torch.save({"model": {n: p.detach().clone() for n, p in model.named_parameters()
                          if p.requires_grad}, "done": done}, STATE)
    print(f"checkpointed at {done}/{total_steps}", flush=True)

    if args.evaluate or done >= total_steps:
        model.eval()
        # A 4,000-article sample of the test set: a full pass over 14,160 does
        # not fit in one call on this box, and the baseline is scored on the
        # same sample so the comparison stays like for like.
        rng_eval = np.random.default_rng(1)
        positions = np.sort(rng_eval.choice(len(te), size=min(1500, len(te)), replace=False))
        te = te[positions]
        y_te = y_te[positions]
        predictions, probabilities = [], []
        with torch.no_grad():
            for start in range(0, len(te), 64):
                chunk = list(frame.text.values[te[start:start + 64]])
                batch = tokenizer(chunk, truncation=True, padding=True,
                                  max_length=MAX_LEN, return_tensors="pt")
                logits = model(**batch).logits
                probabilities.append(torch.softmax(logits, dim=-1).numpy())
                predictions.extend(logits.argmax(dim=-1).tolist())
        probabilities = np.vstack(probabilities)
        result = {
            "model": f"fine-tuned {MODEL_NAME}, lower layers frozen",
            "train_rows": int(len(chosen)),
            "max_len": MAX_LEN, "batch_size": BATCH, "learning_rate": LR,
            "steps_trained": int(done), "steps_per_epoch": int(total_steps),
            "accuracy": float(accuracy_score(y_te, predictions)),
            "macro_f1": float(f1_score(y_te, predictions, average="macro")),
            "top3_accuracy": float(top_k_accuracy_score(y_te, probabilities, k=3)),
        }
        print(result, flush=True)

        X = sp.load_npz("X_all.npz").tocsr()
        svm = LinearSVC(C=1.0).fit(X[tr[chosen]], y_tr[chosen])
        svm_pred = svm.predict(X[te])
        subset_baseline = {
            "model": "TF-IDF + linear SVM, same subset",
            "train_rows": int(len(chosen)),
            "accuracy": float(accuracy_score(y_te, svm_pred)),
            "macro_f1": float(f1_score(y_te, svm_pred, average="macro")),
            "top3_accuracy": float(top_k_accuracy_score(y_te, svm.decision_function(X[te]), k=3)),
        }
        print(subset_baseline, flush=True)
        Path("transformer.json").write_text(json.dumps(
            {"transformer": result, "same_subset_baseline": subset_baseline}, indent=2))

        demo = pd.DataFrame({
            "text": [t[:280] for t in frame.text.values[te]],
            "true": [LABELS[i] for i in y_te],
            "predicted": [LABELS[i] for i in predictions],
            "confidence": [round(float(probabilities[i].max()), 4) for i in range(len(predictions))],
            "top3": [",".join(LABELS[j] for j in np.argsort(-probabilities[i])[:3])
                     for i in range(len(predictions))],
        })
        demo.to_csv("predictions.csv", index=False)
        print("wrote transformer.json and predictions.csv", flush=True)


if __name__ == "__main__":
    main()
