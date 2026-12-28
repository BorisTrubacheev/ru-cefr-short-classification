"""Графики для LaTeX по основному и строгому разбиениям. Запуск на CPU."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/analysis"
OUT = ROOT / "report/figures"
OUT.mkdir(parents=True, exist_ok=True)
navy, teal, amber = "#183654", "#00776F", "#B24B18"
plt.rcParams.update({"font.size": 10, "text.color": navy, "axes.labelcolor": navy,
                     "xtick.color": navy, "ytick.color": navy, "axes.edgecolor": "#BACAD5",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.axisbelow": True, "grid.color": "#DFE7EC"})
names = dict(tfidf="TF-IDF + LR", rubert_ce="RuBERT", rubert_ordinal="RuBERT Ord.",
             rubert_stable_ce="RuBERT Stable", rubert_stable_ordinal="RuBERT Stable Ord.",
             roberta_ce="RuRoBERTa-large", roberta_ordinal="RuRoBERTa-large Ord.",
             qwen4_ce="Qwen3-4B", qwen8_ce="Qwen3-8B", qwen4_ordinal="Qwen3-4B Ord.",
             embedding_ce="Qwen3-Emb. LoRA", embedding_lr="Qwen3-Emb. LR")


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout(pad=0.8)
    fig.savefig(OUT / (name + ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


levels = read(DATA / "levels.csv")
labels = [r["level"] for r in levels]
corpus = read(ROOT / "data/ru_cefr_short.csv")
lens = [[] for _ in levels]
for text, label in map(dict.values, corpus):
    lens[int(label)-1].append(len(text.split()))
counts = list(map(len, lens))
assert counts == [int(r["count"]) for r in levels]
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 2.85))
a.set_title("Фрагменты по уровням")
a.bar_label(a.bar(labels, counts, color=teal, width=.68), padding=2, fontsize=9)
a.set_ylim(0, 2800)
b.set_title("Длина в словах")
b.boxplot(lens, patch_artist=True, boxprops=dict(facecolor="#C6E6E2", edgecolor=teal),
          medianprops=dict(color=navy, linewidth=1.8), flierprops=dict(markersize=2))
b.set_xticks(range(1, 7), labels)
for ax in (a, b):
    ax.grid(axis="y")
save(fig, "corpus")

summary = read(DATA / "summary.csv")
order = [r["model"] for r in summary]
score = {r["model"]: float(r["macro_f1"])*100 for r in summary}
assert set(names) == set(order)
fig, ax = plt.subplots(figsize=(8.5, 4.65))
ax.axvline(47.8, color=amber, ls="--", lw=1.5, label="RuBERT в статье · 47,80%")
ax.axhspan(-.5, .5, color="#E5F4F2")
ax.grid(axis="x")
for i, r in enumerate(summary):
    k = r["model"]
    ax.errorbar(score[k], i, xerr=100*float(r["sd_macro_f1"]), capsize=3,
                color=teal if i == 0 else navy, marker="o", markersize=5)
    ax.text(80, i, f"{score[k]:.2f}".replace(".", ","), va="center", ha="right")
ax.set_yticks(range(len(order)), [names[k] for k in order])
ax.set(xlim=(20, 81), ylim=(len(order)-.5, -.5), xlabel="Строгий Macro-F1, %")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
save(fig, "scores")

fig, ax = plt.subplots(figsize=(8.4, 2.6))
base = ["rubert", "rubert_stable", "roberta", "qwen4"]
for i, k in enumerate(base):
    x, y = score[k+"_ce"], score[k+"_ordinal"]
    ax.plot([x, y], [i, i], lw=2, color="#A1B3C4")
    ax.scatter(x, i, color=navy, s=52, label="Обычная" if not i else None, zorder=3)
    ax.scatter(y, i, color=teal, s=52, marker="D", label="Порядковая" if not i else None, zorder=3)
    ax.text(71, i, f"{y-x:+.2f}".replace(".", ","), ha="right", va="center")
ax.set_yticks(range(4), [names[k+"_ce"] for k in base])
ax.set(xlim=(45, 72), ylim=(3.5, -.5), xlabel="Macro-F1, %")
ax.set_xticks(range(45, 66, 5))
ax.grid(axis="x")
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
ax.text(1, 1.08, "Δ, п. п.", transform=ax.transAxes, ha="right")
save(fig, "ordinal")

resources = read(DATA / "resources.csv")
neural = [k for k in order if k not in ("embedding_lr", "tfidf")]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(9, 3.8), sharey=True)
cost = []
for k in neural:
    runs = [r for r in resources if r["model"] == k]
    assert len(runs) == 5
    cost.append([score[k], np.mean([float(r["train_seconds"]) for r in runs])/60,
                 max(float(r["peak_gib"]) for r in runs)])
for ax, vals, title, color in zip((a, b, c), np.array(cost).T,
        ["Macro-F1, %", "Минут на фолд", "Пик памяти, ГиБ"], [navy, teal, amber]):
    bars = ax.barh(range(len(vals)), vals, color=color, height=.54)
    ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in vals], padding=3, fontsize=9)
    ax.set_xlim(0, max(vals)*1.4)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
a.set_yticks(range(len(neural)), [names[k] for k in neural])
a.invert_yaxis()
save(fig, "resources")

cmap = LinearSegmentedColormap.from_list("levels", ["#F1F6F9", "#8BCDC4", "#006A69", navy])
def heat(ax, arr, ylabels, title, low=0, high=100):
    ax.imshow(arr, cmap=cmap, vmin=low, vmax=high, aspect="auto")
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(len(arr)), ylabels)
    ax.set_title(title, fontsize=11)
    for (i, j), val in np.ndenumerate(arr):
        ax.text(j, i, f"{val:.1f}".replace(".", ","), ha="center", va="center",
                fontsize=9, color="white" if val > low+.55*(high-low) else navy)


classes = read(DATA / "classes.csv")
fig, ax = plt.subplots(figsize=(8, 4.45))
grid = np.array([[float(r["f1"])*100 for r in classes if r["model"] == k] for k in order])
assert grid.shape == (12, 6)
heat(ax, grid, [names[k] for k in order], "F1 по уровням, %", 0, 80)
save(fig, "levels")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, k in zip(axs, ["roberta_ce", "rubert_stable_ce"]):
    cm = np.loadtxt(DATA / (k+"_matrix.csv"), delimiter=",", skiprows=1, usecols=range(1, 7))
    np.testing.assert_array_equal(cm.sum(1), counts)
    heat(ax, cm/cm.sum(1, keepdims=True)*100, labels, names[k])
    ax.set_xlabel("Прогноз")
axs[0].set_ylabel("Разметка")
save(fig, "errors")

# На строгом разбиении сравниваются только три переобученных классификатора.
strict = ROOT / "results/strict"
models = ["roberta_ce", "rubert_stable_ce", "tfidf"]
colors = [teal, navy, amber]
fig, ax = plt.subplots(figsize=(8.4, 3.55))
strict_scores = {}
for k in models:
    rows = read(strict / k / "metrics.csv")
    assert [r["fold"] for r in rows] == ["0", "1", "2", "3", "4", "mean", "std"]
    values = np.array([float(r["macro_f1"])*100 for r in rows[:6]])
    np.testing.assert_allclose(values[:5].mean(), values[5])
    strict_scores[k] = values
best = np.maximum.reduce(list(strict_scores.values()))
for i, (k, values) in enumerate(strict_scores.items()):
    x = np.arange(6) + (i-1)*.2
    ax.scatter(x, values, marker=["o", "s", "^"][i], s=48, color=colors[i], label=names[k])
    for j in range(6):
        ax.annotate(f"{values[j]:.2f}".replace(".", ","), (x[j], values[j]),
                    xytext=(0, 7 if i == 2 or values[j] == best[j] else -14),
                    textcoords="offset points", ha="center", color=colors[i], fontsize=9)
ax.axvspan(4.5, 5.5, color="#EEF4F6", zorder=-1)
ax.set_xticks(range(6), [f"Фолд {i}" for i in range(1, 6)] + ["Среднее"])
ax.set(xlim=(-.55, 5.55), ylim=(36, 72), ylabel="Macro-F1, %")
ax.grid(axis="y")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=3)
save(fig, "strict_folds")

# Сопоставление на одних и тех же 7 322 строках, без попарного сопоставления фолдов.
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
for ax, k in zip(axs, models[:2]):
    rows = read(strict / k / "predictions.csv")
    assert len(rows) == len(corpus) and all(
        int(r["row"]) == i and r["true"] == labels[int(corpus[i]["textbook-assigned cefr level"])-1]
        for i, r in enumerate(rows))
    current = 100*f1_score([r["true"] for r in rows], [r["pred"] for r in rows],
                           labels=labels, average=None)
    original = grid[order.index(k)]
    for j, (v, w) in enumerate(zip(original, current)):
        ax.plot([v, w], [j, j], color="#A1B3C4", lw=2)
        ax.text(84, j, f"{w-v:+.2f}".replace(".", ","), ha="right", va="center", fontsize=9)
    ax.scatter(original, range(6), marker="o", color=navy, label="Основное", zorder=3)
    ax.scatter(current, range(6), marker="D", color=teal, label="Строгое", zorder=3)
    ax.set_yticks(range(6), labels)
    ax.set(xlim=(45, 85), ylim=(5.5, -.5), xlabel="F1, %")
    ax.set_xticks([45, 55, 65, 75])
    ax.set_title(names[k], fontsize=11)
    ax.text(.99, 1.04, "Δ, п. п.", transform=ax.transAxes, ha="right", fontsize=9)
    ax.grid(axis="x")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .99),
           ncol=2, frameon=False)
save(fig, "strict_levels")

stats = ROOT / "results/statistics"
per_fold = read(stats / "strict_classes.csv")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
for ax, k in zip(axs, models[:2]):
    table = {(int(r["fold"]), r["level"]): 100*float(r["f1"])
             for r in per_fold if r["model"] == k and r["fold"] != "all"}
    arr = np.array([[table[j, level] for level in labels] for j in range(5)])
    np.testing.assert_allclose(arr.mean(1), strict_scores[k][:5])
    heat(ax, arr, [f"Фолд {j}" for j in range(1, 6)], names[k], 0, 80)
save(fig, "strict_by_fold")

rows = read(stats / "ordinal_classes.csv")
fig, ax = plt.subplots(figsize=(8.6, 3.5))
for i, (k, title, color) in enumerate([("roberta_ce", "Обычная", navy),
                                       ("roberta_ordinal", "Порядковая", teal)]):
    pred = {r["level"]: int(r["pred_n"]) for r in rows if r["model"] == k}
    heights = [pred[level] for level in labels]
    assert sum(heights) == len(corpus)
    bars = ax.bar(np.arange(6)+i*.30, heights, width=.28, label=title, color=color)
    ax.bar_label(bars, padding=3, fontsize=9)
ax.scatter(np.arange(6)-.28, counts, marker="_", s=290, linewidths=2.8,
           color=amber, zorder=3, label="Разметка")
ax.set_xticks(range(6), labels)
ax.set(ylabel="Число фрагментов", ylim=(0, 3000))
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=3)
ax.grid(axis="y")
save(fig, "ordinal_counts")
