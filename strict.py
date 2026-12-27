"""Отдельная очередь на строгих фолдах. Повторный запуск продолжает с границы фолда."""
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

from baseline import DATA, ROOT, SEED, load_data, metrics, report, write_csv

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


def main():
    texts, y = load_data()
    folds = split(texts, y)
    pred = np.full_like(y, -1)
    for k in range(5):
        test = folds == k
        model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
        model.fit(texts[~test], y[~test])
        pred[test] = model.predict(texts[test])
    report("strict/tfidf", y, pred, folds)

    import train
    version = hashlib.sha256(Path(__file__).read_bytes() + Path(train.__file__).read_bytes()
                             + folds.tobytes()).hexdigest()
    for name in ("rubert_stable", "roberta"):
        print("Starting", name, train.CONFIG[name], flush=True)
        source = ROOT / "models" / ("rubert" if name == "rubert_stable" else name)
        tok = train.AutoTokenizer.from_pretrained(source, local_files_only=True)
        args = SimpleNamespace(model=name, ordinal=False, smoke=False)
        dest = OUT / (name + "_ce")
        dest.mkdir(exist_ok=True)
        pred.fill(-1)
        for k in range(5):
            saved = dest / f"fold_{k}.npz"
            if saved.exists():
                with np.load(saved) as prev:
                    assert prev["version"].item() == version
                    values = prev["values"]
            else:
                values = train.run_fold(args, source, tok, texts, y, folds, k)
                tmp = saved.with_suffix(".tmp.npz")
                np.savez(tmp, values=values, version=version)
                tmp.replace(saved)
                gc.collect()
                train.torch.cuda.empty_cache()
            test = folds == k
            pred[test] = values
            print(name, k, metrics(y[test], pred[test]), flush=True)
        report("strict/" + dest.name, y, pred, folds)
    print("Completed 15/15")


if __name__ == "__main__":
    main()
