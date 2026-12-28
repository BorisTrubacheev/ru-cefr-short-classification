"""Проверка результатов и подготовка сводки по завершённым пятифолдовым запускам."""
import csv
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from baseline import DATA, LEVELS, ROOT, load_data, metrics, write_csv

RESULTS = ROOT / "results"
OUT = RESULTS / "analysis"
NAMES = {
    "tfidf": "TF-IDF + LR", "rubert_ce": "RuBERT", "rubert_ordinal": "RuBERT Ordinal",
    "rubert_stable_ce": "RuBERT Stable", "rubert_stable_ordinal": "RuBERT Stable Ordinal",
    "roberta_ce": "RuRoBERTa-large", "roberta_ordinal": "RuRoBERTa-large Ordinal",
    "embedding_lr": "Qwen3-Embedding + LR", "embedding_ce": "Qwen3-Embedding + LoRA",
    "qwen4_ce": "Qwen3-4B QLoRA", "qwen8_ce": "Qwen3-8B QLoRA",
    "qwen4_ordinal": "Qwen3-4B QLoRA Ordinal",
}
PAIRS = [
    ("rubert_ce", "rubert_ordinal"), ("rubert_stable_ce", "rubert_stable_ordinal"),
    ("roberta_ce", "roberta_ordinal"), ("embedding_lr", "embedding_ce"),
    ("qwen4_ce", "qwen8_ce"), ("qwen4_ce", "qwen4_ordinal"),
]
FIELDS = ["macro_f1", "weighted_f1", "mae", "relaxed_macro", "relaxed_weighted", "within_one"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def eda(texts, y):
    from transformers import AutoTokenizer
    counts = np.bincount(y)
    words = np.array([len(t.split()) for t in texts])
    write_csv(OUT / "levels.csv", ["level", "count", "share", "mean_words", "median_words"],
              [(level, counts[i], counts[i]/len(y), words[y == i].mean(), np.median(words[y == i]))
               for i, level in enumerate(LEVELS)])
    lengths = []
    for model in ["rubert", "roberta", "embedding", "qwen4", "qwen8"]:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / "models" / model, local_files_only=True)
        ids = tokenizer(texts.tolist(), truncation=False)["input_ids"]
        n = np.array(list(map(len, ids)))
        lengths.append([model, n.mean(), np.median(n), np.percentile(n, 95), n.max(), (n > 128).sum()])
    write_csv(OUT / "tokens.csv", ["model", "mean", "median", "p95", "max", "over_128"], lengths)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5))
    a.bar_label(a.bar(LEVELS, counts, color="#286c96"))
    a.set(ylabel="Число фрагментов", xlabel="Уровень CEFR", ylim=(0, counts.max()*1.14))
    b.boxplot([words[y == i] for i in range(6)], tick_labels=LEVELS)
    b.set(xlabel="Уровень CEFR", ylabel="Длина фрагмента, слов")
    save(fig, "dataset.png")


def evaluate(y, p):
    # Явная реализация допуска ±1 из раздела 5 статьи.
    ok = np.abs(y - p) <= 1
    adjusted = np.where(ok, y, p)
    return [*metrics(y, p), f1_score(y, adjusted, average="macro"),
            f1_score(y, adjusted, average="weighted"), ok.mean()]


def check(name, y, folds):
    folder = RESULTS / name
    with (folder / "predictions.csv").open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == len(y)
    assert all(int(r["row"]) == i and int(r["fold"]) == folds[i] and
               r["true"] == LEVELS[y[i]] for i, r in enumerate(rows))
    p = np.array([LEVELS.tolist().index(r["pred"]) for r in rows])
    scores = []
    for k in range(5):
        test = folds == k
        if folder.name not in ("tfidf", "embedding_lr"):
            with np.load(folder / f"fold_{k}.npz") as data:
                np.testing.assert_array_equal(data["values"], p[test])
        scores.append(evaluate(y[test], p[test]))
    scores = np.array(scores)
    saved = np.loadtxt(folder / "metrics.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3))
    np.testing.assert_allclose(saved, np.vstack([scores, scores.mean(0), scores.std(0, ddof=1)])[:, :3])
    return p, scores


def matrix(name, y, p):
    cm = confusion_matrix(y, p, labels=range(6))
    write_csv(OUT / f"{name}_matrix.csv", ["true/pred", *LEVELS],
              [[label, *row] for label, row in zip(LEVELS, cm)])
    frac = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, f"{frac[i,j]:.1%}", ha="center", va="center",
                color="white" if frac[i,j] > .55 else "#12304a")
    ax.set_xticks(range(6), LEVELS)
    ax.set_yticks(range(6), LEVELS)
    ax.set(title=NAMES[name], ylabel="Истинный уровень", xlabel="Предсказанный уровень")
    save(fig, f"{name}_matrix.png")


def resources(name):
    path = RESULTS / f"{name}.log"
    if not path.exists():
        return []
    pattern = r"fold=(\d+) epoch=(\d+) loss=\S+ peak=([\d.]+) GiB time=([\d.]+)s"
    epochs = re.findall(pattern, path.read_text(encoding="utf-8", errors="replace"))
    # В журнале время накапливается с начала фолда. Исключаем пробные запуски.
    last = 3 if name.startswith(("embedding", "qwen")) else 5
    return [[name, k, float(t), float(mem)] for k, e, mem, t in epochs if int(e) == last]


def save_resources(usage):
    path = OUT / "resources.csv"
    latest = {(row[0], str(row[1])): row for row in usage}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as src:
            previous = {(r["model"], r["fold"]) for r in csv.DictReader(src)}
        if previous - latest.keys():
            print("Неполные журналы. Сохранены прежние замеры resources.csv.")
            return
    write_csv(path, ["model", "fold", "train_seconds", "peak_gib"], latest.values())


def main():
    OUT.mkdir(exist_ok=True)
    texts, y = load_data()
    ids, groups, folds = np.loadtxt(DATA/"folds.csv", delimiter=",", skiprows=1, dtype=int, unpack=True)
    assert np.array_equal(ids, np.arange(len(y))) and set(folds) == set(range(5))
    assert len(set(zip(groups, folds))) == len(set(groups))
    if not (OUT / "dataset.png").exists():
        eda(texts, y)
    scores, classes, errors, examples, usage, issues = {}, [], [], [], [], []
    for name in NAMES:
        if not (RESULTS/name/"predictions.csv").exists():
            continue
        try:
            p, s = check(name, y, folds)
        except (ValueError, AssertionError, OSError, KeyError) as exc:
            issues.append(f"{name}: {exc!r}")
            continue
        scores[name] = s
        matrix(name, y, p)
        usage.extend(resources(name))
        pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(6), zero_division=0)
        classes.extend([[name, LEVELS[i], n[i], (p == i).sum(), pr[i], rc[i], f1[i]] for i in range(6)])
        dist = np.abs(p - y)
        errors.append([name, *np.bincount(dist, minlength=6), (dist >= 2).mean()])
        for idx in np.flatnonzero(dist >= 2):
            examples.append([name, idx, folds[idx], LEVELS[y[idx]], LEVELS[p[idx]], dist[idx]])

    order = sorted(scores, key=lambda m: -scores[m][:, 0].mean())
    write_csv(OUT/"summary.csv", ["model", *FIELDS, *["sd_"+f for f in FIELDS]],
              [[m, *scores[m].mean(0), *scores[m].std(0, ddof=1)] for m in order])
    write_csv(OUT/"folds.csv", ["model", "fold", *FIELDS],
              [[m, k, *s] for m in order for k, s in enumerate(scores[m])])
    write_csv(OUT/"classes.csv", ["model", "level", "true_n", "pred_n", "precision", "recall", "f1"], classes)
    write_csv(OUT/"errors.csv", ["model", "exact", "off1", "off2", "off3", "off4", "off5", "off2plus_rate"], errors)
    write_csv(OUT/"large_errors.csv", ["model", "row", "fold", "true", "pred", "distance"], examples)
    save_resources(usage)
    lines = ["# RU-CEFR-Short", "", f"Обновлено {datetime.now():%d.%m.%Y %H:%M}. "
             f"Проверено полных экспериментов — {len(order)} из {len(NAMES)}.",
             "", "Среднее ± выборочное стандартное отклонение на пяти фолдах. "
             "F1 указан в процентах, MAE — в шагах CEFR.", "",
             "| Модель | Macro-F1 | Weighted-F1 | MAE |", "|---|---:|---:|---:|"]
    for m in order:
        a, b = scores[m].mean(0), scores[m].std(0, ddof=1)
        lines.append(f"| [{NAMES[m]}]({m}_matrix.png) | {a[0]*100:.2f} ± {b[0]*100:.2f} "
                     f"| {a[1]*100:.2f} ± {b[1]*100:.2f} | {a[2]:.4f} ± {b[2]:.4f} |")
    lines += ["", "![Сравнение моделей](macro_f1.png)", "", "## Сравнение на одинаковых фолдах", ""]
    for a, b in PAIRS:
        if a in scores and b in scores:
            delta = scores[b] - scores[a]
            lines.append(f"- {NAMES[b]} относительно {NAMES[a]} — изменение Macro-F1 "
                         f"{delta[:,0].mean()*100:+.2f} п. п., побед на фолдах {sum(delta[:,0]>0)}/5, "
                         f"изменение MAE {delta[:,2].mean():+.4f}.")
    lines += ["", "## Ошибки и ограничения", "",
              "На 7 322 отложенных предсказаниях каждой модели вычислены [метрики по уровням](classes.csv), "
              "[размеры ошибок](errors.csv) и [номера строк с ошибкой от двух уровней](large_errors.csv).",
              "", "В [сводной таблице](summary.csv) для Relaxed F1 предсказание в пределах одного уровня "
              "заменяется истинной меткой перед расчётом F1. Доля попаданий в этот диапазон указана отдельно "
              "в within_one. Это наша реализация допуска из [статьи](https://aclanthology.org/2026.lrec-1.84/).",
              "", "Авторы группировали фрагменты по исходным текстам. Здесь доступны только группы похожих "
              "фрагментов. Превышение 47,80% Macro-F1 на таких фолдах само по себе не подтверждает SotA.",
              "", "![Распределение данных](dataset.png)", "", "[Токенизация](tokens.csv) · "
              "[Все фолды](folds.csv) · [Время обучения и пик памяти PyTorch](resources.csv)"]
    if issues:
        lines += ["", "## Не прошли проверку", *issues]
    fig, ax = plt.subplots(figsize=(9, max(4, len(order)*.46)))
    for i, m in enumerate(order):
        v = scores[m][:,0]*100
        ax.scatter(v, [i]*5, s=22, color="#7cafca", alpha=.8)
        ax.scatter(v.mean(), i, marker="D", color="#16375a", s=38)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.invert_yaxis()
    ax.set(xlabel="Строгий Macro-F1, %", title="Точки показывают фолды, ромб — среднее")
    ax.grid(axis="x", alpha=.2)
    save(fig, "macro_f1.png")
    (OUT/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(lines[2], issues, flush=True)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
