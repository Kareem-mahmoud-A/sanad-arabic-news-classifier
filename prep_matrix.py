"""Turn the SANAD text into a hashed TF-IDF matrix once, saved to disk.

Everything downstream (baselines, transformer subset) reads from these files,
so the expensive text work happens exactly once.
"""
import json
import re

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.model_selection import train_test_split

LABELS = ["Tech", "Finance", "Politics", "Religion", "Medical", "Culture", "Sports"]
DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
NON_ARABIC = re.compile(r"[^\u0621-\u064A\s]")


def normalise(text):
    text = DIACRITICS.sub("", str(text))
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return re.sub(r"\s+", " ", NON_ARABIC.sub(" ", text)).strip()


def main():
    table = pq.read_table("sanad.parquet")
    articles = pc.utf8_slice_codeunits(table["Article"], 0, 900).to_pylist()
    labels = table["label"].to_pylist()
    rows = [(normalise(a), l) for a, l in zip(articles, labels) if a and len(a) > 30]
    del articles, table
    frame = pd.DataFrame(rows, columns=["text", "label"])
    frame = frame[frame.text.str.len() > 30].reset_index(drop=True)
    print(f"{len(frame):,} articles after cleaning")

    idx_train, idx_rest, y_train, y_rest = train_test_split(
        np.arange(len(frame)), frame.label.values, test_size=0.2, random_state=0,
        stratify=frame.label.values)
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_rest, y_rest, test_size=0.5, random_state=0, stratify=y_rest)

    hasher = HashingVectorizer(n_features=2 ** 18, alternate_sign=False, norm=None,
                               ngram_range=(1, 1), dtype=np.float32)
    weights = TfidfTransformer(sublinear_tf=True)
    texts = frame.text.values
    X = weights.fit_transform(hasher.transform(texts))
    print("matrix", X.shape, "nnz/row", round(X.nnz / X.shape[0], 1))

    sp.save_npz("X_all.npz", X)
    np.savez("splits.npz", train=idx_train, val=idx_val, test=idx_test,
             y_train=y_train, y_val=y_val, y_test=y_test)
    frame[["text", "label"]].to_parquet("text.parquet")
    print("wrote X_all.npz, splits.npz, text.parquet")


if __name__ == "__main__":
    main()
