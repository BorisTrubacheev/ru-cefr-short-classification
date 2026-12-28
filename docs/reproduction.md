# Воспроизведение экспериментов

[К результатам](../README.md) · [Проверка на CPU](#проверка-без-обучения) · [Аудит данных](#аудит-данных) · [Обучение на GPU](#полное-воспроизведение)

Для проверки опубликованных метрик достаточно двух первых разделов. Аудит требует токенизаторов, а повторное обучение нейросетей — полных весов моделей.

```powershell
git clone https://github.com/BorisTrubacheev/ru-cefr-short-classification.git
cd ru-cefr-short-classification
```

## Окружение

Команды PowerShell 7 выполняются из корня репозитория. В отдельном клоне репозитория подготовьте окружение в корне клона. Использовались Windows, Python 3.12.13, PyTorch 2.11.0+cu128 и RTX 5060 Ti 16 ГБ. Обучение нейросетей требует CUDA с поддержкой BF16.

```powershell
py -3.12 -m venv .venv
$python = ".venv/Scripts/python.exe"
& $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r environment/requirements.txt
& $python -m pip check
```

## Проверка без обучения

Используйте [корпус](https://github.com/Digital-Pushkin-Lab/RU-CEFR-Short) в соответствии с условиями авторов для некоммерческого обучения и исследований. В CSV номера фолдов и строк данных начинаются с нуля, на графиках фолды пронумерованы от 1 до 5.

Оба разбиения используют `StratifiedGroupKFold` с перемешиванием и seed 42. Каждая группа похожих текстов целиком попадает в один тестовый фолд. Символьный TF-IDF на всём корпусе используется только для построения групп. Для классификации словарный TF-IDF обучается на тренировочной части каждого фолда.

Для пересчёта метрик на CPU достаточно исходного CSV, сохранённых разбиений и предсказаний. При первом запуске корпус скачивается автоматически с проверкой SHA-256. Веса моделей и видеокарта не нужны. Выполните обе команды по порядку.

```powershell
& $python -X utf8 scripts/statistics_oof.py
& $python -X utf8 scripts/figures.py
```

[statistics_oof.py](../scripts/statistics_oof.py) проверяет оба разбиения. Для строгого эксперимента скрипт восстанавливает группы, сверяет номера строк и метки, прогнозы CSV и NPZ, три метрики, их средние и выборочные стандартные отклонения. Если завершено обучение с весами классов, дополнительно проверяются сами веса и результаты четвёртой конфигурации. Контрольная сумма исходного CSV проверяется при загрузке. Команды выше следует выполнять по порядку, поскольку [figures.py](../scripts/figures.py) читает рассчитанные таблицы.

При проверке в отдельном клоне с чистым окружением повторное обучение TF-IDF с LR воспроизвело все 14 644 прогноза на двух разбиениях. Из сохранённых результатов повторно получены 8 CSV с расчётами статистики и 10 графиков. Все файлы совпали побайтово. Для нейросетей проверялись сохранённые прогнозы и метрики без повторного обучения в чистом окружении.

- [Парные сравнения на строгих фолдах](../results/statistics/strict_pairs.csv) и [F1 по уровням и фолдам](../results/statistics/strict_classes.csv).
- [Порядковые модели](../results/statistics/ordinal_classes.csv). Частоты предсказаний, истинные срабатывания, точность, полнота, F1 и число ошибок на две ступени и более.
- [График распределения ответов](../report/figures/ordinal_counts.png) и [тепловые карты C1, C2 и других классов](../report/figures/strict_by_fold.png).

## Аудит данных

Для проверки разбиения, поиска дубликатов до и после токенизации и пересчёта чувствительности к совпадениям нужен [audit.py](../scripts/audit.py). Его входы включают результаты всех 12 моделей и пять локальных токенизаторов. Следующие команды загружают только конфигурации и словари фиксированных ревизий.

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
& $python -X utf8 scripts/audit.py
```

Скрипт записывает пять диагностических CSV в `results/audit/`. Результаты [исключения подозрительных пар](../results/audit/sensitivity.csv) рассчитаны без переобучения. Отдельный строгий эксперимент меняет само разбиение и обучает модели заново.

## Полное воспроизведение

Работайте в отдельном клоне, чтобы не перезаписать эталонные результаты. Команды без `--resume` обучают заново каждый фолд. Seed нейросети равен 42 плюс номер фолда. Настройки хранятся в [train.py](../scripts/train.py). Чтобы использовать фиксированные ревизии, выполните блок с `$revisions` выше и загрузите веса первых трёх моделей. Для Qwen3-Base функция из [run_qlora.py](../scripts/run_qlora.py) дополнительно сверяет SHA-256 весов. Файлы этих двух моделей занимают около 24,5 ГБ дискового пространства.

```powershell
& $python -X utf8 scripts/baseline.py
foreach ($m in $revisions[0..2]) {
    & $python -c "from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=['pytorch_model.bin','model.safetensors'])" $m[1] $m[2] "models/$($m[0])"
}
& $python -X utf8 -c "from scripts.run_qlora import download_weights; download_weights(4); download_weights(8)"
& $python -X utf8 scripts/train.py rubert --smoke
& $python -X utf8 scripts/train.py embedding --frozen-lr
foreach ($name in "rubert","rubert_stable","roberta","embedding","qwen4","qwen8") {
    & $python -X utf8 -u scripts/train.py $name *> "results/${name}_ce.log"
    if ($LASTEXITCODE) { throw "Ошибка обучения $name" }
}
foreach ($name in "rubert","rubert_stable","roberta","qwen4") {
    & $python -X utf8 -u scripts/train.py $name --ordinal *> "results/${name}_ordinal.log"
    if ($LASTEXITCODE) { throw "Ошибка обучения Ordinal $name" }
}
& $python -X utf8 scripts/analyse.py
& $python -X utf8 scripts/audit.py
```

- [baseline.py](../scripts/baseline.py) строит основные фолды и обучает TF-IDF с LR. Вариант `embedding --frozen-lr` обучает LR на нормированных векторах последнего токена замороженной Qwen3-Embedding.
- [train.py](../scripts/train.py) с `--smoke` выполняет три шага на тренировочных примерах без тестирования. С `--resume` пропускает готовые фолды при совпадении хеша кода и разбиения. Хеш не проверяет замену начальных весов. Файлы `fold_*.npz` содержат предсказания и идентификатор версии. Обученные веса не сохраняются.
- [analyse.py](../scripts/analyse.py) обновляет таблицы и графики в `results/analysis/`. Показатели времени и памяти извлекаются из локальных журналов. Если журналы не покрывают все ранее записанные пары модели и фолда, скрипт сохраняет прежний `resources.csv`. При повторном обучении в таком случае замеры относятся к исходному эксперименту.
- [run_qlora.py](../scripts/run_qlora.py) и [night.py](../scripts/night.py) дают альтернативный способ продолжить прерванные эксперименты Qwen3-Base. Первый загружает веса и запускает обычную классификацию, второй работает с локальными весами и добавляет порядковую Qwen3-4B. Вызов `scripts/night.py --wait-pid <PID>` ожидает завершения действующего процесса `scripts/run_qlora.py`. Не запускайте две очереди на одной видеокарте.

### Строгое разбиение

Для нового обучения подготовьте отдельную копию проекта, основные фолды и локальные веса RuBERT и RuRoBERTa-large. Флаг `--retrain` перезаписывает предсказания выбранного запуска. Если выполнение прервано, уберите этот флаг для продолжения с границы завершённого фолда той же версии. После изменения кода контрольная сумма старых запусков может отличаться. Для проверки готовых результатов используйте `scripts/statistics_oof.py` без переобучения.

```powershell
& $python -X utf8 -u scripts/strict.py --retrain
& $python -X utf8 -u scripts/strict.py --weighted --retrain
& $python -X utf8 scripts/statistics_oof.py
& $python -X utf8 scripts/figures.py
```

[Скрипт](../scripts/strict.py) проверяет разбиение и все пары из `results/audit/pairs.csv` при наличии этого файла. Первый запуск обучает TF-IDF с LR, RuBERT Stable и RuRoBERTa-large. Второй обучает только RuRoBERTa-large со взвешенной кросс-энтропией в отдельной папке `results/strict/roberta_weighted/`. На каждом фолде вес класса равен числу тренировочных строк, делённому на шестикратное число тренировочных строк класса. Состав фолдов, seed, батч 4, скорость обучения 5e-6 и 5 эпох совпадают с обычной RuRoBERTa-large.

## Сборка отчёта

В каталоге [report](../report/) выполните `tectonic preview.tex` или соберите [основной файл](../report/preview.tex) с помощью XeLaTeX, BibTeX и двух повторных запусков XeLaTeX. В проекте используются [библиография](../report/lit.bib) и [готовые графики](../report/figures/). Обучать модели для сборки не требуется.
