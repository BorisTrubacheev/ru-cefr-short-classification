"""Аудит сохранённых экспериментов. Исходные фолды и предсказания только читаются."""
from collections import defaultdict
from itertools import combinations
import re

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer

from analyse import NAMES, check
from baseline import DATA, ROOT, SEED, load_data, write_csv

OUT = ROOT / "results" / "audit"


def main():
    texts, y = load_data()
    ids, groups, f = np.loadtxt(DATA/"folds.csv", skiprows=1, delimiter=",", dtype=int, unpack=True)
    np.testing.assert_array_equal(ids, np.arange(len(y)))
    words = [re.findall(r"\w+", t.casefold()) for t in texts]
    norm = [" ".join(w) for w in words]
    x = TfidfVectorizer(analyzer="char", ngram_range=(5, 5)).fit_transform(norm)
    graph = x @ x.T
    graph.data[graph.data < .85] = 0
    graph.eliminate_zeros()
    n, regenerated = connected_components(graph, directed=False)
    np.testing.assert_array_equal(groups, regenerated)
    del graph
    assert len(set(zip(groups, f))) == n
    print("groups, label runs:", n, 1 + np.count_nonzero(np.diff(y)))
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    folds = []
    cos = {}
    nearest = np.zeros(len(y))
    for k, (tr, te) in enumerate(splitter.split(texts, y, groups)):
        np.testing.assert_array_equal(te, ids[f == k])
        np.testing.assert_array_equal(tr, ids[f != k])
        assert not np.intersect1d(groups[tr], groups[te]).size
        sim = (x[te] @ x[tr].T).tocoo()
        np.maximum.at(nearest, te[sim.row], sim.data)
        for z in np.flatnonzero(sim.data >= .50):
            i, j = sorted((te[sim.row[z]], tr[sim.col[z]]))
            cos[i, j] = sim.data[z]
        folds.append([k, len(tr), len(te), nearest[te].max(), *np.bincount(y[te])])
    write_csv(OUT/"folds.csv", ["fold","train","test","max_cos","A1","A2","B1","B2","C1","C2"], folds)

    def duplicates(name, values):
        owners = defaultdict(set)
        for i, key in enumerate(values):
            owners[key].add(f[i])
        return [name, len(owners), len(y)-len(owners), sum(len(s)>1 for s in owners.values())]

    duplicates_table = [duplicates("raw", texts), duplicates("normalized", norm)]
    for model in ["rubert","roberta","embedding","qwen4","qwen8"]:
        tokenizer = AutoTokenizer.from_pretrained(ROOT/"models"/model, local_files_only=True)
        tokens = tokenizer(texts.tolist(), truncation=True, max_length=128)["input_ids"]
        duplicates_table.append(duplicates(model, map(tuple, tokens)))
    write_csv(OUT/"duplicates.csv", ["representation","unique","extra","cross_fold_keys"], duplicates_table)

    # Независимый от IDF критерий: общее окно из восьми последовательных слов.
    index = defaultdict(set)
    for i, ws in enumerate(words):
        for j in range(len(ws)-7):
            index[tuple(ws[j:j+8])].add(i)
    phrases = {pair for rows in index.values() for pair in combinations(sorted(rows), 2)
               if f[pair[0]] != f[pair[1]]}
    pairs = sorted(set(cos) | phrases)
    write_csv(OUT/"pairs.csv", ["row1","row2","fold1","fold2","label1","label2","cos","phrase8"],
              [[i,j,f[i],f[j],y[i]+1,y[j]+1,cos[i,j] if (i,j) in cos else x[i].multiply(x[j]).sum(),
                int((i,j) in phrases)] for i,j in pairs])
    phrase_mask = np.isin(ids, list({i for pair in phrases for i in pair}))
    masks = {str(c): nearest >= c for c in (.85, .75, .65, .50)}
    masks["phrase8"] = phrase_mask
    masks["0.50_or_phrase8"] = masks["0.5"] | phrase_mask
    write_csv(OUT/"overlap.csv", ["rule","pairs","rows","A1","A2","B1","B2","C1","C2"],
              [[rule, len(phrases) if rule=="phrase8" else len(pairs) if rule.endswith("or_phrase8")
                else sum(v>=float(rule) for v in cos.values()), mask.sum(), *np.bincount(y[mask], minlength=6)]
               for rule,mask in masks.items()])
    sensitivity = []
    for model in NAMES:
        p, scores = check(model, y, f)
        for rule, mask in masks.items():
            idx = [(f == k) & ~mask for k in range(5)]
            assert all(len(set(y[test])) == 6 for test in idx)
            reduced = [f1_score(y[test], p[test], average="macro") for test in idx]
            sensitivity.append([model, rule, (~mask).sum(), scores[:,0].mean(), np.mean(reduced),
                                (np.mean(reduced)-scores[:,0].mean())*100, *reduced])
    write_csv(OUT/"sensitivity.csv", ["model","rule","kept","original","subset","delta_pp",
              "fold0","fold1","fold2","fold3","fold4"], sensitivity)
    print("Verified", len(NAMES), "models and", len(y)*len(NAMES), "predictions")


if __name__ == "__main__":
    main()
