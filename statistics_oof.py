"""Парные сравнения на основном разбиении по сохранённым предсказаниям."""
import csv
import os
from itertools import combinations

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support

from analyse import NAMES, PAIRS, RESULTS
from baseline import DATA, LEVELS, SEED, load_data, write_csv

OUT = RESULTS / "statistics"
COMPARISONS = [("rubert_stable_ce", "roberta_ce"), *PAIRS]
B = 10_000


def load_predictions(name, y, folds):
    with (RESULTS / name / "predictions.csv").open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == len(y)
    codes = {label: i for i, label in enumerate(LEVELS)}
    assert all(int(r["row"]) == i and int(r["fold"]) == folds[i] and
               codes[r["true"]] == y[i] for i, r in enumerate(rows))
    return np.array([codes[r["pred"]] for r in rows])


def metrics_from_counts(counts):
    # Оси — выборка, модель, истинный класс, предсказание.
    cm = counts.reshape(len(counts), len(NAMES), 6, 6)
    assert (cm.sum(axis=3) > 0).all()
    f1 = 2 * np.diagonal(cm, axis1=2, axis2=3) / (cm.sum(axis=2) + cm.sum(axis=3))
    distance = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    mae = (cm * distance).sum(axis=(2, 3)) / cm.sum(axis=(2, 3))
    return np.stack((f1.mean(axis=2)*100, mae), axis=2)


def bootstrap(y, predictions, folds, groups):
    rng = np.random.default_rng(SEED)
    samples = np.zeros((B, len(NAMES), 2))
    scores = []
    for k in range(5):
        test = folds == k
        _, owner = np.unique(groups[test], return_inverse=True)
        n = owner.max() + 1
        # Столбец разреженной матрицы содержит вклад всей группы во все матрицы ошибок.
        cells = (36*np.arange(len(NAMES)) + 6*y[test, None] + predictions[test]).ravel()
        counts = csr_matrix((np.ones(len(cells)), (cells, owner.repeat(len(NAMES)))),
                            shape=(36*len(NAMES), n))
        scores.append(metrics_from_counts(np.asarray(counts.sum(axis=1)).T)[0])
        for start in range(0, B, 200):
            batch = samples[start:start+200]
            draw = rng.integers(n, size=(len(batch), n))
            weights = np.bincount((draw + n*np.arange(len(batch))[:, None]).ravel(),
                                  minlength=len(batch)*n).reshape(len(batch), n)
            batch += metrics_from_counts((counts @ weights.T).T) / 5
    scores = np.stack(scores, axis=1)
    for name, score in zip(NAMES, scores):
        saved = np.loadtxt(RESULTS/name/"metrics.csv", delimiter=",", skiprows=1,
                           usecols=(1, 3), max_rows=5)
        np.testing.assert_allclose(score, saved * [100, 1])
    return dict(zip(NAMES, scores)), dict(zip(NAMES, samples.swapaxes(0, 1)))


def comparisons(y, preds, scores, samples):
    rows = []
    for a, b in COMPARISONS:
        delta = scores[b] - scores[a]
        lo, hi = np.quantile(samples[b] - samples[a], [0.025, 0.975], axis=0)
        only_a = np.count_nonzero((preds[a] == y) & (preds[b] != y))
        only_b = np.count_nonzero((preds[b] == y) & (preds[a] != y))
        p = binomtest(only_a, only_a+only_b).pvalue if only_a + only_b else 1.0
        rows.append([a, b, delta[:, 0].mean(), lo[0], hi[0], delta[:, 1].mean(), lo[1], hi[1],
                     sum(delta[:, 0] > 0), only_a, only_b, p])
    # Пошаговая поправка Холма для семи тестов Мак-Немара.
    last = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: x[-1])):
        last = min(1.0, max(last, row[-1] * (len(rows)-i)))
        row.append(last)
    write_csv(OUT/"pairs.csv", ["a", "b", "delta_macro_pp", "lo_pp", "hi_pp", "delta_mae",
              "lo_mae", "hi_mae", "wins_b_macro", "correct_only_a", "correct_only_b",
              "mcnemar_raw", "mcnemar_holm"], rows)
    return rows


def describe(texts, y, preds, scores):
    agreement = []
    for a, b in combinations(preds, 2):
        same = preds[a] == preds[b]
        both = (preds[a] != y) & (preds[b] != y)
        either = (preds[a] != y) | (preds[b] != y)
        agreement.append([a, b, same.mean(), both.sum(), (same & both).sum(),
                          both.sum() / either.sum()])
    write_csv(OUT/"agreement.csv", ["a", "b", "same_rate", "both_wrong", "same_wrong",
              "error_jaccard"], agreement)

    size = np.array([len(t.split()) for t in texts])
    lengths, classes, resources = [], [], []
    with (RESULTS/"analysis"/"resources.csv").open(encoding="utf-8") as src:
        usage = list(csv.DictReader(src))
    for name, p in preds.items():
        dist = np.abs(p - y)
        for label, mask in [("<=20", size <= 20), ("21-25", (size > 20) & (size <= 25)),
                            (">=26", size >= 26)]:
            lengths.append([name, label, mask.sum(), (dist[mask] == 0).mean(),
                            dist[mask].mean(), (dist[mask] >= 2).mean()])
        pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(6), zero_division=0)
        for i, label in enumerate(LEVELS):
            d = dist[y == i]
            classes.append([name, label, n[i], pr[i], rc[i], f1[i], d.mean(), (d >= 2).mean()])
        logs = [r for r in usage if r["model"] == name]
        if logs:
            assert sorted(int(r["fold"]) for r in logs) == list(range(5))
            resources.append([name, *scores[name].mean(0),
                              sum(float(r["train_seconds"]) for r in logs)/60,
                              max(float(r["peak_gib"]) for r in logs)])
    write_csv(OUT/"lengths.csv", ["model", "words", "n", "accuracy", "mae", "off2plus"], lengths)
    write_csv(OUT/"classes.csv", ["model", "level", "n", "precision", "recall", "f1",
              "mae", "off2plus"], classes)
    write_csv(OUT/"resources.csv", ["model", "macro_pct", "mae", "total_minutes", "max_gib"],
              sorted(resources, key=lambda row: -row[1]))


def main():
    texts, y = load_data()
    ids, groups, folds = np.loadtxt(DATA/"folds.csv", delimiter=",", skiprows=1,
                                    dtype=int, unpack=True)
    np.testing.assert_array_equal(ids, np.arange(len(y)))
    assert set(folds) == set(range(5)) and len(set(zip(groups, folds))) == len(set(groups))
    preds = {name: load_predictions(name, y, folds) for name in NAMES}
    scores, samples = bootstrap(y, np.column_stack(list(preds.values())), folds, groups)
    rows = comparisons(y, preds, scores, samples)
    describe(texts, y, preds, scores)
    for row in rows:
        print(*row)


if __name__ == "__main__":
    main()
