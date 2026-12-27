# RU-CEFR-Short

Обновлено 22.12.2026 08:03. Проверено полных экспериментов — 12 из 12.

Среднее ± выборочное стандартное отклонение на пяти фолдах. F1 указан в процентах, MAE — в шагах CEFR.

| Модель | Macro-F1 | Weighted-F1 | MAE |
|---|---:|---:|---:|
| [RuRoBERTa-large](roberta_ce_matrix.png) | 64.27 ± 1.88 | 65.20 ± 0.86 | 0.4297 ± 0.0276 |
| [RuBERT Stable](rubert_stable_ce_matrix.png) | 62.81 ± 1.37 | 64.06 ± 1.38 | 0.4328 ± 0.0152 |
| [Qwen3-8B QLoRA](qwen8_ce_matrix.png) | 60.70 ± 2.54 | 63.85 ± 1.11 | 0.4343 ± 0.0126 |
| [Qwen3-4B QLoRA](qwen4_ce_matrix.png) | 56.76 ± 2.63 | 60.70 ± 1.72 | 0.4762 ± 0.0240 |
| [Qwen3-Embedding + LoRA](embedding_ce_matrix.png) | 55.43 ± 1.33 | 58.74 ± 1.54 | 0.5082 ± 0.0221 |
| [RuBERT Ordinal](rubert_ordinal_matrix.png) | 53.64 ± 5.16 | 54.41 ± 3.64 | 0.5354 ± 0.0703 |
| [RuBERT Stable Ordinal](rubert_stable_ordinal_matrix.png) | 53.07 ± 1.72 | 54.35 ± 1.36 | 0.5251 ± 0.0120 |
| [RuRoBERTa-large Ordinal](roberta_ordinal_matrix.png) | 50.05 ± 2.71 | 51.69 ± 2.53 | 0.5578 ± 0.0308 |
| [RuBERT](rubert_ce_matrix.png) | 49.79 ± 24.42 | 51.17 ± 23.73 | 0.6176 ± 0.2985 |
| [Qwen3-4B QLoRA Ordinal](qwen4_ordinal_matrix.png) | 47.78 ± 1.77 | 50.46 ± 1.12 | 0.5610 ± 0.0247 |
| [Qwen3-Embedding + LR](embedding_lr_matrix.png) | 47.58 ± 1.99 | 52.89 ± 1.04 | 0.6311 ± 0.0266 |
| [TF-IDF + LR](tfidf_matrix.png) | 41.21 ± 1.30 | 48.88 ± 1.35 | 0.6647 ± 0.0188 |

![Сравнение моделей](macro_f1.png)

## Сравнение на одинаковых фолдах

- RuBERT Ordinal относительно RuBERT — изменение Macro-F1 +3.84 п. п., побед на фолдах 1/5, изменение MAE -0.0823.
- RuBERT Stable Ordinal относительно RuBERT Stable — изменение Macro-F1 -9.74 п. п., побед на фолдах 0/5, изменение MAE +0.0923.
- RuRoBERTa-large Ordinal относительно RuRoBERTa-large — изменение Macro-F1 -14.23 п. п., побед на фолдах 0/5, изменение MAE +0.1281.
- Qwen3-Embedding + LoRA относительно Qwen3-Embedding + LR — изменение Macro-F1 +7.85 п. п., побед на фолдах 5/5, изменение MAE -0.1229.
- Qwen3-8B QLoRA относительно Qwen3-4B QLoRA — изменение Macro-F1 +3.94 п. п., побед на фолдах 5/5, изменение MAE -0.0419.
- Qwen3-4B QLoRA Ordinal относительно Qwen3-4B QLoRA — изменение Macro-F1 -8.98 п. п., побед на фолдах 0/5, изменение MAE +0.0848.

## Ошибки и ограничения

На 7 322 отложенных предсказаниях каждой модели вычислены [метрики по уровням](classes.csv), [размеры ошибок](errors.csv) и [номера строк с ошибкой от двух уровней](large_errors.csv).

В [сводной таблице](summary.csv) для Relaxed F1 предсказание в пределах одного уровня заменяется истинной меткой перед расчётом F1. Доля попаданий в этот диапазон указана отдельно в within_one. Это наша реализация допуска из [статьи](https://aclanthology.org/2026.lrec-1.84/).

Авторы группировали фрагменты по исходным текстам. Здесь доступны только группы похожих фрагментов. Превышение 47,80% Macro-F1 на таких фолдах само по себе не подтверждает SotA.

![Распределение данных](dataset.png)

[Токенизация](tokens.csv) · [Все фолды](folds.csv) · [Время обучения и пик памяти PyTorch](resources.csv)
