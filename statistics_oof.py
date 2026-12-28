"""Воспроизведение парных сравнений на основном и строгом разбиениях."""
import csv
import os
from itertools import combinations

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support

from analyse import NAMES, PAIRS, RESULTS, check
from baseline import DATA, LEVELS, SEED, load_data, write_csv

OUT = RESULTS / "statistics"
COMPARISONS = [("rubert_stable_ce", "roberta_ce"), *PAIRS]
B = 10_000


def metrics_from_counts(counts):
    # Оси — выборка, модель, истинный класс, предсказание.
    cm = counts.reshape(len(counts), -1, 6, 6)
    assert (cm.sum(axis=3) > 0).all()
    f1 = 2 * np.diagonal(cm, axis1=2, axis2=3) / (cm.sum(axis=2) + cm.sum(axis=3))
    distance = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    mae = (cm * distance).sum(axis=(2, 3)) / cm.sum(axis=(2, 3))
    return np.stack((f1.mean(axis=2)*100, mae), axis=2)


def bootstrap(y, preds, folds, groups):
    rng = np.random.default_rng(SEED)
    predictions = np.column_stack(list(preds.values()))
    m = len(preds)
    samples = np.zeros((B, m, 2))
    scores = []
    for k in range(5):
        test = folds == k
        _, owner = np.unique(groups[test], return_inverse=True)
        n = owner.max() + 1
        # Столбец разреженной матрицы содержит вклад всей группы во все матрицы ошибок.
        cells = (36*np.arange(m) + 6*y[test, None] + predictions[test]).ravel()
        counts = csr_matrix((np.ones(len(cells)), (cells, owner.repeat(m))),
                            shape=(36*m, n))
        scores.append(metrics_from_counts(np.asarray(counts.sum(axis=1)).T)[0])
        for start in range(0, B, 200):
            batch = samples[start:start+200]
            draw = rng.integers(n, size=(len(batch), n))
            weights = np.bincount((draw + n*np.arange(len(batch))[:, None]).ravel(),
                                  minlength=len(batch)*n).reshape(len(batch), n)
            batch += metrics_from_counts((counts @ weights.T).T) / 5
    scores = np.stack(scores, axis=1)
    for name, score in zip(preds, scores):
        saved = np.loadtxt(RESULTS/name/"metrics.csv", delimiter=",", skiprows=1,
                           usecols=(1, 3), max_rows=5)
        np.testing.assert_allclose(score, saved * [100, 1])
    return dict(zip(preds, scores)), dict(zip(preds, samples.swapaxes(0, 1)))


def comparisons(y, preds, scores, samples, pairs, path):
    rows = []
    for a, b in pairs:
        delta = scores[b] - scores[a]
        lo, hi = np.quantile(samples[b] - samples[a], [0.025, 0.975], axis=0)
        only_a = np.count_nonzero((preds[a] == y) & (preds[b] != y))
        only_b = np.count_nonzero((preds[b] == y) & (preds[a] != y))
        p = binomtest(only_a, only_a+only_b).pvalue if only_a + only_b else 1.0
        rows.append([a, b, delta[:, 0].mean(), lo[0], hi[0], delta[:, 1].mean(), lo[1], hi[1],
                     sum(delta[:, 0] > 0), only_a, only_b, p])
    # Поправка Холма внутри каждого протокола.
    last = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: x[-1])):
        last = min(1.0, max(last, row[-1] * (len(rows)-i)))
        row.append(last)
    write_csv(path, ["a", "b", "delta_macro_pp", "lo_pp", "hi_pp", "delta_mae",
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


def class_rows(name, fold, y, p):
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(6), zero_division=0)
    for i, level in enumerate(LEVELS):
        yield [name, fold, level, n[i], (p == i).sum(), ((p == i) & (y == i)).sum(),
               pr[i], rc[i], f1[i], (np.abs(p[y == i] - i) >= 2).sum()]


def strict_results(texts, y):
    from strict import split, inverse_weights
    root = RESULTS / "strict"
    ids, groups, folds = np.loadtxt(root/"folds.csv", delimiter=",", skiprows=1,
                                    dtype=int, unpack=True)
    np.testing.assert_array_equal(ids, np.arange(len(y)))
    np.testing.assert_array_equal(split(texts, y), folds)
    methods = ["tfidf", "rubert_stable_ce", "roberta_ce"]
    pairs = [("strict/rubert_stable_ce", "strict/roberta_ce")]
    weighted = root/"roberta_weighted"
    if (weighted/"metrics.csv").exists():
        weights = np.loadtxt(weighted/"weights.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(weights, [[k, *inverse_weights(y[folds != k])] for k in range(5)])
        methods.append("roberta_weighted")
        pairs.append(("strict/roberta_ce", "strict/roberta_weighted"))
    preds, classes = {}, []
    for name in methods:
        p, _ = check("strict/" + name, y, folds)
        preds["strict/" + name] = p
        classes.extend(class_rows(name, "all", y, p))
        for k in range(5):
            mask = folds == k
            classes.extend(class_rows(name, k, y[mask], p[mask]))
    scores, samples = bootstrap(y, preds, folds, groups)
    comparisons(y, preds, scores, samples, pairs, OUT/"strict_pairs.csv")
    write_csv(OUT/"strict_classes.csv", CLASS_FIELDS, classes)
    print("Strict verified:", len(methods)*5, "folds,", len(y)*len(methods), "predictions")


CLASS_FIELDS = ["model", "fold", "level", "true_n", "pred_n", "tp", "precision",
                "recall", "f1", "off2plus_n"]


def main():
    texts, y = load_data()
    ids, groups, folds = np.loadtxt(DATA/"folds.csv", delimiter=",", skiprows=1,
                                    dtype=int, unpack=True)
    np.testing.assert_array_equal(ids, np.arange(len(y)))
    assert set(folds) == set(range(5)) and len(set(zip(groups, folds))) == len(set(groups))
    preds = {name: check(name, y, folds)[0] for name in NAMES}
    scores, samples = bootstrap(y, preds, folds, groups)
    rows = comparisons(y, preds, scores, samples, COMPARISONS, OUT/"pairs.csv")
    write_csv(OUT/"ordinal_classes.csv", CLASS_FIELDS,
              (row for a, b in PAIRS if b.endswith("_ordinal") for name in (a, b)
               for row in class_rows(name, "all", y, preds[name])))
    describe(texts, y, preds, scores)
    for row in rows:
        print(*row)
    strict_results(texts, y)


if __name__ == "__main__":
    main()
