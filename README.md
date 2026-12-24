# Classifying 141,600 Arabic news articles into seven categories

SANAD is a corpus of Arabic news articles from three portals - AlKhaleej, AlArabiya and
Akhbarona - labelled Culture, Finance, Medical, Politics, Religion, Sports or Tech.

![The demo page: 1,500 held-out articles with the true topic, the predicted topic and the confidence, filterable to show only the mistakes.](https://kareem-mahmoud-a.github.io/shot-sanad.png)

*The demo page, showing held-out articles and where the classifier is wrong.*

**Headline result: TF-IDF with a linear SVM classifies 95.4% of held-out articles correctly,
macro-F1 0.949, top-3 accuracy 99.5%, trained on all 113,280 training documents.**

A fine-tuned transformer was also attempted on this machine. It lost, for reasons that are
about the hardware and not about the idea; its number and the explanation are in their own
section below rather than hidden.

**Live demo:** <https://kareem-mahmoud-a.github.io/sanad-arabic-news-classifier/>

The page describes both models and never blends them. The headline figures belong to the shipped
model (TF-IDF + linear SVM). The mistake browser and the confusion matrix below it show the
1,500 held-out articles in `predictions.csv`, and those predictions are the **fine-tuned
transformer's**, not the SVM's: 1,232 right and 268 wrong, which is 82.1% on that sample. The
page says so above the filters, and `build_demo.py` recomputes that 82.1% from the file rather
than quoting it, so the labelling cannot drift away from the data.

## The data

| | |
| --- | --- |
| Articles | 141,600 after cleaning |
| Classes | 7 |
| Split | 113,280 train / 14,160 validation / 14,160 test, stratified |
| Class balance | Finance 39,273 · Sports 29,554 · Politics 20,443 · Medical 19,436 · Tech 18,685 · Religion 7,474 · Culture 6,735 |

The imbalance is why **macro-F1 is the headline metric**, not accuracy: a model that ignored
the two small classes could still look respectable on accuracy.

**Licence and attribution.** SANAD is published under CC BY 4.0 (stated in the Data in Brief
record, PMC6700340, and on the dataset card). If you use it, cite:

> Einea, O., Elnagar, A. & Al-Debsi, R. (2019). SANAD: Single-label Arabic News Articles
> Dataset for automatic text categorization. *Data in Brief* 25:104076.
> <https://doi.org/10.1016/j.dib.2019.104076>

The data itself is not committed here (320 MB of text). `prep_matrix.py` downloads nothing -
put `sanad.parquet` in the folder (the Hugging Face mirror `arbml/SANAD` has it) and run it.

## Arabic needs its own normalisation

The same Arabic word can be written with different alef forms (ا إ أ آ), a final ya or alef
maqsura (ي ى), a ta marbuta or ha (ة ه), with or without diacritics, and with the tatweel
stretching character. Without folding those, one word becomes several and the model quietly
loses accuracy. `normalise()` does exactly that, then strips punctuation and non-Arabic
characters.

Articles are cut to the first 900 characters. A news article's topic is stated early; the tail
rarely changes it, and the full text does not fit in this machine's memory.

## Results

Full training set, all 113,280 documents, scored on the 14,160-article test set:

| Model | Accuracy | Macro-F1 | Top-3 accuracy |
| --- | --- | --- | --- |
| TF-IDF + ComplementNB | 92.5% | 0.909 | 99.3% |
| TF-IDF + SGD (log loss) | 95.4% | 0.947 | 99.3% |
| **TF-IDF + linear SVM** | **95.4%** | **0.949** | **99.5%** |

The features are word hashes (262,144 buckets) with TF-IDF weighting, about 99 non-zero
features per article. Hashing instead of a vocabulary is what makes the full training set fit
in memory on a 2 GB box.

Where it still struggles: the small classes. Culture (6,735 articles) and Religion (7,474)
carry the lowest per-class F1, and the confusion is mostly between Politics and Religion, which
is exactly the pair a reader would guess - both are full of the same institutional vocabulary.

## The transformer attempt, and why it lost

| Model | Training documents | Accuracy | Macro-F1 | Top-3 |
| --- | --- | --- | --- | --- |
| TF-IDF + linear SVM, same subset | 8,000 | 93.3% | 0.924 | 99.1% |
| Fine-tuned distilbert-multilingual | 8,000 | 82.1% | 0.805 | 97.5% |

That is not a fair test of a transformer on Arabic, and the reasons are specific:

- **One CPU, 2 GB of RAM.** The machine that built this cannot hold a 135M-parameter model
  plus AdamW's optimiser state, so the run uses Adafactor, the lower three of six layers
  frozen, batch size 16 and sequences cut to 64 tokens.
- **8,000 documents instead of 113,280.** A full-data fine-tune is hours on one core.
- **365 of 500 steps of a single epoch** were completed before the time budget ran out.

Reported as it is: on this budget the transformer is 11 points behind TF-IDF on accuracy. The
honest next step is a GPU and the full training set, not a different number in the README.

## What this does not do

- **No pretraining on the corpus.** No Arabic-specific embeddings or language model were
  trained here; the transformer starts from a multilingual checkpoint.
- **No title or metadata.** Only the article body is used, although the category is often
  obvious from the section name on the original page.
- **The test split is random, not by date.** Articles from the same period appear in both
  halves, which flatters every model slightly. A time split would be the honest test of
  whether it generalises to next month's news.
- **Three portals, one register.** AlKhaleej, AlArabiya and Akhbarona write Modern Standard
  Arabic; dialect text would need a different model.

## Files

| File | What it is |
| --- | --- |
| `prep_matrix.py` | Cleans the Arabic, hashes the features, saves the matrix and the split |
| `fit_one.py` | Fits one baseline on the saved matrix (one model per process, for memory) |
| `train_transformer.py` | Fine-tunes the transformer in resumable slices, then evaluates |
| `baseline_results.json` | The full-data numbers above |
| `transformer.json` | The transformer's number, the subset size and every setting |
| `predictions.csv`, `predictions.json` | 1,500 test articles with the transformer's answer and confidence |
| `index.html` | The demo: the model's mistakes, filterable |

## Run it

```
pip install -r requirements.txt
# put sanad.parquet in this folder (Hugging Face: arbml/SANAD)
python prep_matrix.py
python fit_one.py --model nb
python fit_one.py --model svm
python train_transformer.py --steps 70      # repeat until it prints "checkpointed at 500/500"
python train_transformer.py --evaluate
```

## What the code does, line by line

1. `normalise()` folds the Arabic letter variants, strips diacritics and punctuation.
2. `prep_matrix.py` reads the parquet, keeps the first 900 characters, normalises, splits
   stratified 80/10/10, hashes the words and applies TF-IDF, then saves `X_all.npz`.
3. `fit_one.py` loads that matrix and fits one model, so peak memory is one model at a time.
4. `train_transformer.py` tokenises per item, pads per batch, freezes the lower layers,
   trains for a fixed time slice and checkpoints only the trainable weights (88 MB, not 517).
