# Определение уровня сложности коротких русских текстов по шкале CEFR

Задача — определить уровень учебного материала A1–C2 по одному фрагменту. На основном разбиении сопоставлены 12 конфигураций, на строгом повторно обучены три классификатора. В обоих экспериментах лучший средний Macro-F1 получила **RuRoBERTa-large** (64,27% и 62,77% соответственно).

[Отчёт LaTeX](report/preview.tex) · [Сводка и графики](results/analysis/report.md) · [Все фолды](results/analysis/folds.csv) · [Аудит утечки данных](results/audit/report.md)

## Данные и границы сравнения

[RU-CEFR-Short](https://github.com/Digital-Pushkin-Lab/RU-CEFR-Short) содержит 7 322 фрагмента с метками исходного материала. Частоты от A1 до C2 составляют 763, 1 136, 2 375, 1 716, 1 182 и 150. Используйте данные в соответствии с условиями авторов для некоммерческого обучения и исследований. При первом обращении `baseline.load_data()` загружает CSV в `data/ru_cefr_short.csv` и проверяет SHA-256. Номер строки без заголовка и номер фолда отсчитываются от нуля.

[Glazkova, Laposhina и Morozov, LREC 2026](https://aclanthology.org/2026.lrec-1.84/) получили 47,80% строгого Macro-F1 на RuBERT. Авторы группировали фрагменты по исходным текстам. В открытом CSV отсутствуют их идентификаторы. Даже строгая группировка по сходству может разделить абзацы одного документа с разной лексикой. Поэтому превышение опубликованной оценки на локальных фолдах само по себе не доказывает SotA.

После нормализации регистра и выделения слов строится граф текстового сходства. Все участники компоненты связности попадают в один фолд. В обоих протоколах применяется `StratifiedGroupKFold` с перемешиванием и seed 42. Каждая строка ровно один раз входит в тест.

| Разбиение | Когда фрагменты объединяются | Группы |
|---|---|---:|
| [Основное](data/folds.csv) | Косинусное сходство TF-IDF символьных 5-грамм ≥ 0,85 | 7 236 |
| [Строгое](results/strict/folds.csv) | То же сходство ≥ 0,30 или пять общих слов подряд | 6 891 |

Символьный TF-IDF, вычисленный на всём корпусе, служит только для разбиения. Словарный TF-IDF базового классификатора обучается заново на тренировочной части каждого фолда. Нейросети получают исходный текст.

## Результаты основного разбиения

Среднее ± выборочное стандартное отклонение по пяти тестовым фолдам. Обе меры F1 требуют точного совпадения уровня. MAE выражена в шагах CEFR. Ссылки в таблице открывают матрицы ошибок. LR обозначает логистическую регрессию. Варианты Ordinal обучают общую оценку сложности с пятью упорядоченными порогами.

| Модель | Macro-F1, % | Weighted-F1, % | MAE |
|---|---:|---:|---:|
| [RuRoBERTa-large](results/analysis/roberta_ce_matrix.png) | 64,27 ± 1,88 | 65,20 ± 0,86 | 0,4297 ± 0,0276 |
| [RuBERT Stable](results/analysis/rubert_stable_ce_matrix.png) | 62,81 ± 1,37 | 64,06 ± 1,38 | 0,4328 ± 0,0152 |
| [Qwen3-8B QLoRA](results/analysis/qwen8_ce_matrix.png) | 60,70 ± 2,54 | 63,85 ± 1,11 | 0,4343 ± 0,0126 |
| [Qwen3-4B QLoRA](results/analysis/qwen4_ce_matrix.png) | 56,76 ± 2,63 | 60,70 ± 1,72 | 0,4762 ± 0,0240 |
| [Qwen3-Embedding + LoRA](results/analysis/embedding_ce_matrix.png) | 55,43 ± 1,33 | 58,74 ± 1,54 | 0,5082 ± 0,0221 |
| [RuBERT Ordinal](results/analysis/rubert_ordinal_matrix.png) | 53,64 ± 5,16 | 54,41 ± 3,64 | 0,5354 ± 0,0703 |
| [RuBERT Stable Ordinal](results/analysis/rubert_stable_ordinal_matrix.png) | 53,07 ± 1,72 | 54,35 ± 1,36 | 0,5251 ± 0,0120 |
| [RuRoBERTa-large Ordinal](results/analysis/roberta_ordinal_matrix.png) | 50,05 ± 2,71 | 51,69 ± 2,53 | 0,5578 ± 0,0308 |
| [RuBERT](results/analysis/rubert_ce_matrix.png) | 49,79 ± 24,42 | 51,17 ± 23,73 | 0,6176 ± 0,2985 |
| [Qwen3-4B QLoRA Ordinal](results/analysis/qwen4_ordinal_matrix.png) | 47,78 ± 1,77 | 50,46 ± 1,12 | 0,5610 ± 0,0247 |
| [Qwen3-Embedding + LR](results/analysis/embedding_lr_matrix.png) | 47,58 ± 1,99 | 52,89 ± 1,04 | 0,6311 ± 0,0266 |
| [TF-IDF + LR](results/analysis/tfidf_matrix.png) | 41,21 ± 1,30 | 48,88 ± 1,35 | 0,6647 ± 0,0188 |

RuBERT в первом запуске на третьем фолде всегда отвечал B2. Этот результат включён в таблицу. После его анализа для RuBERT Stable изменили размер батча, скорость обучения и её расписание. Оба варианта оценены на тех же фолдах. Выбор лучшей конфигурации не проходил независимую внешнюю проверку.

## Результаты строгого разбиения

Завершены все 15 запусков на пяти общих фолдах. Для каждого классификатора проверены 7 322 отложенных предсказания. В таблице приведены среднее и выборочное стандартное отклонение по фолдам. Изменение Macro-F1 рассчитано относительно основного разбиения до округления.

| Модель | Macro-F1, % | Δ, п. п. | Weighted-F1, % | MAE |
|---|---:|---:|---:|---:|
| [RuRoBERTa-large](results/strict/roberta_ce/metrics.csv) | **62,77 ± 4,33** | −1,50 | 63,73 ± 3,31 | 0,4454 ± 0,0444 |
| [RuBERT Stable](results/strict/rubert_stable_ce/metrics.csv) | 60,45 ± 2,39 | −2,36 | 61,88 ± 1,61 | 0,4611 ± 0,0195 |
| [TF-IDF + LR](results/strict/tfidf/metrics.csv) | 40,21 ± 0,80 | −1,00 | 47,89 ± 0,52 | 0,6744 ± 0,0063 |

![Macro-F1 на пяти строгих фолдах и в среднем](report/figures/strict_folds.png)

На строгом разбиении RuRoBERTa-large выиграла у RuBERT Stable на трёх из пяти фолдов и в среднем на 2,32 п. п. При этом её разброс между фолдами вырос с 1,88 до 4,33 п. п. Номера фолдов на графике начинаются с единицы. В CSV им соответствуют значения от 0 до 4.

![F1 по уровням CEFR для двух протоколов](report/figures/strict_levels.png)

Для каждого уровня F1 рассчитан по объединённым отложенным предсказаниям. При строгой группировке у RuRoBERTa-large вырос F1 на A1 и A2, а наибольшее снижение наблюдалось на B2 (−3,35 п. п.). Состав фолдов в двух протоколах различается. Снижение оценки нельзя полностью приписать пересечениям текстов.

[Предсказания RuRoBERTa-large](results/strict/roberta_ce/predictions.csv) · [RuBERT Stable](results/strict/rubert_stable_ce/predictions.csv) · [TF-IDF + LR](results/strict/tfidf/predictions.csv)

## Окружение

Команды PowerShell 7 выполняются из папки с `baseline.py`. В отдельном клоне репозитория подготовьте окружение в корне клона. Использовались Windows, Python 3.12.13, PyTorch 2.11.0+cu128 и RTX 5060 Ti 16 ГБ. Обучение нейросетей требует CUDA с поддержкой BF16.

```powershell
py -3.12 -m venv .venv
$python = ".venv/Scripts/python.exe"
& $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
& $python -m pip check
```

В исходном дереве учебных работ используется общая среда. Перейдите в `LLM/project` и задайте `$python = "../../.venv/Scripts/python.exe"` вместо создания новой среды.

## Проверка без обучения

Для пересчёта метрик на CPU достаточно исходного CSV, разбиения и сохранённых предсказаний. Веса моделей не нужны. Следующая команда проверяет строки, метки, привязку к фолдам, содержимое файлов предсказаний и три основные метрики для всех 12 моделей.

```powershell
& $python -X utf8 -c "from analyse import NAMES, check, DATA, load_data, np; _,y=load_data(); f=np.loadtxt(DATA/'folds.csv',delimiter=',',skiprows=1,usecols=2,dtype=int); print({m:round(100*check(m,y,f)[1][:,0].mean(),2) for m in NAMES})"
```

Дополнительный анализ использует сохранённые результаты, в том числе [замеры времени и памяти](results/analysis/resources.csv). Время отражает обучение без загрузки модели и тестирования, память — пик выделения PyTorch в ГиБ.

```powershell
& $python -X utf8 statistics_oof.py
& $python -X utf8 figures.py
```

[Статистические сравнения](results/statistics/) сохраняет [statistics_oof.py](statistics_oof.py). [Иллюстрации для отчёта](report/figures/) строит [figures.py](figures.py) после загрузки исходного CSV.

Для проверки разбиения, поиска дубликатов до и после токенизации и пересчёта чувствительности к совпадениям нужен [audit.py](audit.py). Его входы включают результаты всех 12 моделей и пять локальных токенизаторов. Следующие команды загружают только конфигурации и словари фиксированных ревизий.

```powershell
$revisions = @(
    @("rubert", "DeepPavlov/rubert-base-cased", "4036cab694767a299f2b9e6492909664d9414229"),
    @("roberta", "ai-forever/ruRoberta-large", "5192d064ca6ac67c14c40e017ce41612e010f05f"),
    @("embedding", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    @("qwen4", "Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
    @("qwen8", "Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")
)
foreach ($m in $revisions) {
    & $python -c "from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=['*.json','merges.txt','vocab.txt'])" $m[1] $m[2] "models/$($m[0])"
}
& $python -X utf8 audit.py
```

Скрипт записывает пять диагностических CSV в `results/audit/`. Результаты [исключения подозрительных пар](results/audit/sensitivity.csv) рассчитаны без переобучения. Отдельный строгий эксперимент меняет само разбиение и обучает модели заново.

## Полное воспроизведение

Работайте в отдельном клоне, чтобы не перезаписать эталонные результаты. Команды без `--resume` обучают заново каждый фолд. Seed нейросети равен 42 плюс номер фолда. Настройки хранятся в [train.py](train.py). Чтобы использовать фиксированные ревизии, выполните блок с `$revisions` выше и загрузите веса первых трёх моделей. Для Qwen3-Base функция из [run_qlora.py](run_qlora.py) дополнительно сверяет SHA-256 весов. Файлы этих двух моделей занимают около 24,5 ГБ дискового пространства.

```powershell
& $python -X utf8 baseline.py
foreach ($m in $revisions[0..2]) {
    & $python -c "from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=['pytorch_model.bin','model.safetensors'])" $m[1] $m[2] "models/$($m[0])"
}
& $python -X utf8 -c "from run_qlora import download_weights; download_weights(4); download_weights(8)"
& $python -X utf8 train.py rubert --smoke
& $python -X utf8 train.py embedding --frozen-lr
foreach ($name in "rubert","rubert_stable","roberta","embedding","qwen4","qwen8") {
    & $python -X utf8 -u train.py $name *> "results/${name}_ce.log"
    if ($LASTEXITCODE) { throw "Ошибка обучения $name" }
}
foreach ($name in "rubert","rubert_stable","roberta","qwen4") {
    & $python -X utf8 -u train.py $name --ordinal *> "results/${name}_ordinal.log"
    if ($LASTEXITCODE) { throw "Ошибка обучения Ordinal $name" }
}
& $python -X utf8 analyse.py
& $python -X utf8 audit.py
```

- [baseline.py](baseline.py) строит основные фолды и обучает TF-IDF с LR. Вариант `embedding --frozen-lr` обучает LR на нормированных векторах последнего токена замороженной Qwen3-Embedding.
- [train.py](train.py) с `--smoke` выполняет три шага на тренировочных примерах без тестирования. С `--resume` пропускает готовые фолды при совпадении хеша кода и разбиения. Хеш не проверяет замену начальных весов. Файлы `fold_*.npz` содержат предсказания и идентификатор версии. Обученные веса не сохраняются.
- [analyse.py](analyse.py) обновляет таблицы и графики в `results/analysis/`. Показатели времени и памяти извлекаются из локальных журналов. Если журналы не покрывают все ранее записанные пары модели и фолда, скрипт сохраняет прежний `resources.csv`. При повторном обучении в таком случае замеры относятся к исходному эксперименту.
- [run_qlora.py](run_qlora.py) и [night.py](night.py) дают альтернативный способ продолжить прерванные эксперименты Qwen3-Base. Первый загружает веса и запускает обычную классификацию, второй работает с локальными весами и добавляет порядковую Qwen3-4B. Вызов `night.py --wait-pid <PID>` ожидает завершения действующего процесса `run_qlora.py`. Не запускайте две очереди на одной видеокарте.

### Строгое разбиение

Для полного повторного обучения подготовьте основные фолды и локальные веса RuBERT и RuRoBERTa-large. Используйте отдельную рабочую копию без ранее сохранённых `results/strict/*/fold_*.npz` и запустите команду.

```powershell
& $python -X utf8 -u strict.py
```

[Скрипт](strict.py) проверяет разбиение и все пары из `results/audit/pairs.csv` при наличии этого файла. Он последовательно запускает TF-IDF с LR, RuBERT Stable и RuRoBERTa-large с обычной классификацией. Результаты сохраняются отдельно в `results/strict/`. При повторном запуске скрипт автоматически использует сохранённые предсказания завершённых нейросетевых фолдов после проверки версии.

[Итоговые метрики и графики](#результаты-строгого-разбиения) получены после завершения всех пяти фолдов каждой модели.

## Отчёт

Входной файл LaTeX — [report/preview.tex](report/preview.tex), библиография — [report/lit.bib](report/lit.bib). Для сборки используйте XeLaTeX с BibTeX или Tectonic в папке `report/`.

[Сопоставление с литературой](results/literature.md) · [Интервалы и анализ ошибок](results/statistics/report.md)
