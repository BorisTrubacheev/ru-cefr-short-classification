"""Отдельная очередь на строгих фолдах. Повторный запуск продолжает с границы фолда."""
import argparse
import gc
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from baseline import DATA, ROOT, SEED, LEVELS, load_data, metrics, report, write_csv

OUT = ROOT / "results" / "strict"


def split(texts, y):
    words = [re.findall(r"\w+", t.casefold()) for t in texts]
    x = TfidfVectorizer(analyzer="char", ngram_range=(5, 5)).fit_transform(
        [" ".join(w) for w in words])
    graph = x @ x.T
    graph.data[graph.data < 0.30] = 0
    graph.eliminate_zeros()
    first, edges = {}, []
    for i, w in enumerate(words):
        for j in range(len(w)-4):
            owner = first.setdefault(tuple(w[j:j+5]), i)
            if owner != i:
                edges.append((owner, i))
    a, b = zip(*edges)
    graph = graph + coo_matrix((np.ones(len(a)), (a, b)), shape=graph.shape)
    n, groups = connected_components(graph, directed=False)
    print("groups", n, "largest", np.bincount(groups).max())
    del graph
    folds = np.full(len(y), -1)
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                                 .split(texts, y, groups)):
        assert not np.intersect1d(groups[tr], groups[te]).size
        assert (folds[te] == -1).all() and len(np.unique(y[te])) == 6
        folds[te] = k
        peak = (x[te] @ x[tr].T).max()
        assert peak < 0.30
        print("fold", k, len(te), np.bincount(y[te]), "max_cos", peak)
    assert (folds >= 0).all() and np.array_equal(folds[list(a)], folds[list(b)])
    old = np.loadtxt(DATA / "folds.csv", delimiter=",", skiprows=1, dtype=int)[:, 1]
    assert len(set(zip(old, groups))) == len(set(old))
    audit = ROOT / "results/audit/pairs.csv"
    if audit.exists():
        pairs = np.loadtxt(audit, delimiter=",", skiprows=1, usecols=(0, 1), dtype=int, ndmin=2)
        assert np.all(groups[pairs[:, 0]] == groups[pairs[:, 1]])
        print("audit pairs grouped", len(pairs))
    path = OUT / "folds.csv"
    if path.exists():
        np.testing.assert_array_equal(np.loadtxt(path, delimiter=",", skiprows=1, dtype=int),
                                      np.column_stack((np.arange(len(y)), groups, folds)))
    else:
        write_csv(path, ["row", "group", "fold"], zip(range(len(y)), groups, folds))
    return folds


def inverse_weights(train_y):
    counts = np.bincount(train_y, minlength=len(LEVELS))
    assert np.all(counts > 0)
    return len(train_y) / (len(LEVELS) * counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighted", action="store_true", help="Только RuRoBERTa с весами классов")
    parser.add_argument("--retrain", action="store_true", help="Пересчитать выбранный протокол с нуля")
    opts = parser.parse_args()
    texts, y = load_data()
    folds = split(texts, y)
    pred = np.full_like(y, -1)
    if not opts.weighted:
        for k in range(5):
            test = folds == k
            model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
            model.fit(texts[~test], y[~test])
            pred[test] = model.predict(texts[test])
        report("strict/tfidf", y, pred, folds)

    import train
    source_code = Path(__file__).read_bytes() + Path(train.__file__).read_bytes()
    version = hashlib.sha256(source_code.replace(b"\r\n", b"\n") + folds.tobytes()
                             + bytes([opts.weighted])).hexdigest()
    models = ("roberta",) if opts.weighted else ("rubert_stable", "roberta")
    for name in models:
        print("Starting", name, train.CONFIG[name], flush=True)
        source = ROOT / "models" / ("rubert" if name == "rubert_stable" else name)
        tok = train.AutoTokenizer.from_pretrained(source, local_files_only=True)
        args = SimpleNamespace(model=name, ordinal=False, smoke=False)
        dest = OUT / (name + ("_weighted" if opts.weighted else "_ce"))
        dest.mkdir(exist_ok=True)
        if opts.weighted:
            weights = [inverse_weights(y[folds != k]) for k in range(5)]
            write_csv(dest / "weights.csv", ["fold", *LEVELS],
                      [[k, *w] for k, w in enumerate(weights)])
        pred.fill(-1)
        for k in range(5):
            saved = dest / f"fold_{k}.npz"
            if saved.exists() and not opts.retrain:
                with np.load(saved) as prev:
                    if prev["version"].item() != version:
                        raise ValueError(f"{saved}: версия отличается. Для нового обучения в отдельной копии используйте --retrain")
                    values = prev["values"]
            else:
                values = train.run_fold(args, source, tok, texts, y, folds, k,
                                        class_weights=weights[k] if opts.weighted else None)
                tmp = saved.with_suffix(".tmp.npz")
                np.savez(tmp, values=values, version=version)
                tmp.replace(saved)
                gc.collect()
                train.torch.cuda.empty_cache()
            test = folds == k
            pred[test] = values
            print(name, k, metrics(y[test], pred[test]), flush=True)
        report("strict/" + dest.name, y, pred, folds)
    print("Completed weighted 5/5" if opts.weighted else "Completed 15/15")


if __name__ == "__main__":
    main()
