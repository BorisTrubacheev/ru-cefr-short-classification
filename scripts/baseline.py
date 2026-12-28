"""Подготовка разбиений RU-CEFR-Short и оценка TF-IDF + Logistic Regression."""
import csv
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
URL = "https://raw.githubusercontent.com/Digital-Pushkin-Lab/RU-CEFR-Short/main/ru_cefr_short.csv"
SHA256 = "d8ebca627a2988fdb27262e60731b96c9cc5604b0ca0d5532c29574a4d6d4547"
LEVELS = np.array(["A1", "A2", "B1", "B2", "C1", "C2"])
SEED = 42


def load_data():
    path = DATA / "ru_cefr_short.csv"
    DATA.mkdir(exist_ok=True)
    raw = path.read_bytes() if path.exists() else urlopen(URL, timeout=90).read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Версия CSV отличается от использованной в эксперименте")
    if not path.exists():
        path.write_bytes(raw)
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        next(reader)
        texts, labels = zip(*reader)
    y = np.array(labels, dtype=int) - 1
    assert len(y) == 7322 and all(t.strip() for t in texts)
    assert np.bincount(y).tolist() == [763, 1136, 2375, 1716, 1182, 150]
    return np.array(texts), y


def write_csv(path, header, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def make_folds(texts, y):
    normalized = [" ".join(re.findall(r"\w+", t.casefold())) for t in texts]
    # Этот векторизатор служит только для обнаружения повторов.
    x = TfidfVectorizer(analyzer="char", ngram_range=(5, 5)).fit_transform(normalized)
    graph = x @ x.T
    graph.data[graph.data < 0.85] = 0
    graph.eliminate_zeros()
    n, groups = connected_components(graph, directed=False)
    folds = np.full(len(y), -1)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for k, (train, test) in enumerate(splitter.split(texts, y, groups)):
        assert not np.intersect1d(groups[train], groups[test]).size
        assert np.all(folds[test] == -1) and len(np.unique(y[test])) == 6
        folds[test] = k
        print("Fold", k, np.bincount(y[test]))
    assert np.all(folds >= 0)
    print("Normalized unique:", len(set(normalized)), "groups:", n)
    print("Groups with multiple labels:", sum(
        len(np.unique(y[groups == g])) > 1 for g in np.flatnonzero(np.bincount(groups) > 1)
    ))
    write_csv(DATA / "folds.csv", ["row", "group", "fold"], zip(range(len(y)), groups, folds))
    return folds


def metrics(y, pred):
    return [f1_score(y, pred, average="macro"), f1_score(y, pred, average="weighted"),
            mean_absolute_error(y, pred)]


def report(name, y, pred, folds):
    dest = ROOT / "results" / name
    scores = np.array([metrics(y[folds == k], pred[folds == k]) for k in range(5)])
    rows = [[k, *s] for k, s in enumerate(scores)]
    rows.extend([["mean", *scores.mean(0)], ["std", *scores.std(0, ddof=1)]])
    write_csv(dest / "metrics.csv", ["fold", "macro_f1", "weighted_f1", "mae"], rows)
    write_csv(dest / "predictions.csv", ["row", "fold", "true", "pred"],
              zip(range(len(y)), folds, LEVELS[y], LEVELS[pred]))
    print(name, "macro_f1, weighted_f1, mae:", rows[-2:])


if __name__ == "__main__":
    texts, y = load_data()
    folds = make_folds(texts, y)
    pred = np.full_like(y, -1)
    for k in range(5):
        test = folds == k
        model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
        model.fit(texts[~test], y[~test])
        pred[test] = model.predict(texts[test])
    report("tfidf", y, pred, folds)
