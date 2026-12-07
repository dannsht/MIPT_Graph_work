# Проверка проекта и результаты малого пилота

## Выполненные запуски

Проверки проведены на Windows 11 с Python 3.12.14 и двумя CPU-воркерами. Использованы NetworkX 3.7, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1 и pytest 9.2.0. Полный список версий сохранён с запуском. [Окружение пилота](../runs/pilot/environment.json)

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
copsrobbers experiment --config configs/smoke.yaml --run-dir runs/smoke
copsrobbers experiment --run-dir runs/smoke --resume
copsrobbers experiment --config configs/pilot_small.yaml --run-dir runs/pilot
copsrobbers validate --run-dir runs/pilot
copsrobbers train --data-dir runs/pilot/data --config configs/ml.yaml --output models/pilot
copsrobbers predict --model models/pilot/best --graphs-dir data/new_graphs --output models/pilot/predictions_new.csv
```

Прошли **43 теста за 41,12 с**. В песочнице использован `--basetemp .venv/pytest-delivery`. Независимая динамика по горизонту проверила ранги на 44 связных размеченных графах до четырёх вершин при k = 1, 2, 3. Отдельно проверены граф Петерсена, R₃, случайные графы, время при k ≥ n, легальность ходов, циклы фиксированных политик и восстановление CSV после прерывания. Сохранены исходный лог pytest и пример воспроизведённого пилотного эпизода без заранее записанной трассы. [Тестовый лог](../reports/verification/pytest.txt) · [Воспроизведённые эпизоды](../runs/pilot/replays/)

Smoke-запуск собрал 7 графов, 35 точных задач, 168 формальных проверок и 224 эпизода. Полные трассы содержат 760 полуходов. Повторный запуск с `--resume` сохранил контрольную сумму журнала попыток. [Smoke-отчёт](../runs/smoke/report/report.md)

## Пилотная выборка

Выбраны n = 6, 8, 10, два фиксированных p = 0,30 и 0,60 и режим α = 0,55, по четыре повтора. Получены 36 из 36 запрошенных связных реализаций G(n,p) и 11 эталонных графов. Генератор отбросил 23 несвязные реализации. Все 47 уникальных размеченных графов получили точные метки c, c_L и γ. Завершились 624 точные задачи и 3 008 формальных проверок. Гарантия поимки доказана в 2 006 проверенных областях стартов. В оставшихся 1 002 проверках грабитель мог уклоняться от поимки для каждой проверенной расстановки. Из 4 512 эпизодов 3 184 закончились поимкой, 958 дали доказанный цикл двух фиксированных детерминированных политик и 370 достигли горизонта. [Отчёт по CSV](../runs/pilot/report/report.md)

Пример строк `sample_dataset.csv` с указанием времени при минимальной команде каждого режима.

| Граф | n | c | c_L | γ | Ходы ordinary | Ходы lazy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K₁ | 1 | 1 | 1 | 1 | 0 | 0 |
| P₅ | 5 | 1 | 1 | 2 | 2 | 2 |
| R₂ | 4 | 2 | 2 | 2 | 1 | 1 |
| R₃ | 9 | 2 | 3 | 3 | 2 | 1 |
| Петерсен | 10 | 3 | 3 | 3 | 1 | 1 |

Для R₃ результат `lazy,k=2` имеет статус `not_copwin` и пустое время. При `ordinary,k=2` время составляет 3 полухода, то есть 2 хода команды. При k = 3 обе игры дают 1 ход. Во всех 115 парах с одинаковым k и двумя конечными временами эти времена совпали. При минимальных командах 46 пар дали равенство, одна дала разность −1 ход на R₃. [Точные задачи](../runs/pilot/data/exact_results.csv) · [Парные сравнения](../runs/pilot/data/capture_comparison.csv)

## Сравнение решателей

Полный пилот с экспортом и анализом занял **39,675 с**. Бенчмарк записал 139 пар `reference` и `sequential_win` для задачи выигрышности обычной игры. Все ответы совпали. При k = 3 в 46 парах медиана реального времени составила 80,68 и 10,01 мс, медиана CPU-времени — 78,13 и 15,63 мс, медиана наблюдавшегося пика RSS — 50,76 и 50,67 МиБ соответственно. RSS включает базовую память Python и библиотек. Измерения сделаны во время проверочных запусков на той же машине. [Таблица бенчмарка](../runs/pilot/report/solver_backend_comparison.csv)

Для исследования масштабирования можно увеличивать n по одному размеру и сохранять покрытие точными метками в каждой ячейке. При исчерпании лимитов используйте `large.yaml` для отдельных выборок признаков, оценок и симуляций.

## Экспорт пилота

Число строк указано без заголовков. Описание ключей и полей находится в [словаре данных](data_dictionary.md).

| Основной CSV | Строк |
| --- | ---: |
| [graph_dataset.csv](../runs/pilot/data/graph_dataset.csv) | 47 |
| [sample_dataset.csv](../runs/pilot/data/sample_dataset.csv) | 47 |
| [strategy_dataset.csv](../runs/pilot/data/strategy_dataset.csv) | 4 512 |
| [strategy_summary.csv](../runs/pilot/data/strategy_summary.csv) | 1 920 |
| [capture_comparison.csv](../runs/pilot/data/capture_comparison.csv) | 190 |

| Нормализованные CSV | Строк в каждой таблице |
| --- | ---: |
| `graphs`, `graph_samples`, `features`, `graph_labels` | 47 |
| `edges` | 610 |
| `exact_results` | 624 |
| `policy_verification` | 3 008 |
| `episodes` | 4 512 |
| `tasks`, `attempts` | 8 238 |
| `runs` | 1 |
| `moves` | 0 |

Пилот записывал агрегаты эпизодов, поэтому файл `moves.csv` содержит только заголовок. Команда `replay` восстановила одну трассу по параметрам и seeds. [Нормализованные CSV](../runs/pilot/csv/)

| CSV анализа | Строк |
| --- | ---: |
| `label_coverage` | 40 |
| `capture_by_grid` | 87 |
| `capture_by_structure` | 124 |
| `formal_strategy` | 4 512 |
| `heuristic_cop_numbers` | 376 |
| `paired_episodes` | 2 256 |
| `solver_backend_comparison` | 139 |
| `solver_usage` | 285 |
| `strategy_summary` | 1 920 |

## ML на пилоте

47 графов объединены в 45 групп с учётом изоморфизма. 11 моделей получили одинаковое разбиение внутри каждого протокола. В IID класс c_L = 3 имел две группы и попал только в train. В OOD test отложены графы на десяти вершинах. Ниже метрики моделей, выбранных по validation, после проекции в структурные границы.

| Протокол | Модель | Графов test | Accuracy | Balanced accuracy | Macro-F1 | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IID | LogisticRegression без признака доминирования | 6 | 1,000 | 1,000 | 1,000 | 0,000 |
| OOD по n | HistGradientBoosting с признаком доминирования | 13 | 0,769 | 0,542 | 0,525 | 0,231 |

Это оценка работоспособности и поведения на малом датасете. Для научной оценки требуется больше независимых групп, особенно для c_L = 3. Инференс на новом C₇ дал прогноз 2 в границах [1,3]. [Метрики](../models/pilot/ml_metrics.csv) · [Прогноз C₇](../models/pilot/predictions_new.csv)

| ML CSV | Строк |
| --- | ---: |
| `ml_splits` | 94 |
| `ml_predictions` | 1 034 |
| `ml_metrics` | 17 600 |
| `feature_importance` | 55 |
| `confusion_matrix` | 472 |
| `predictions_new` | 1 |

## Структура репозитория

```text
MIPT_Graph_work/
├── .gitignore
├── AGENTS.md
├── README.md
├── cops_robbers_agent_spec.md
├── pyproject.toml
├── configs/
│   ├── smoke.yaml
│   ├── pilot_small.yaml
│   ├── pilot.yaml
│   ├── full.yaml
│   ├── large.yaml
│   └── ml.yaml
├── docs/
│   ├── algorithms.md
│   ├── data_dictionary.md
│   ├── experiment_protocol.md
│   ├── game_rules.md
│   ├── pilot_results.md
│   └── references.md
├── src/copsrobbers/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── identity.py
│   ├── analysis/      plots, statistics, summary
│   ├── datasets/      export, schema, validate, writer
│   ├── experiments/   budget, checkpoint, config, runner, work
│   ├── game/          rules, simulator, state
│   ├── graphs/        features, generate, storage
│   ├── ml/            evaluate, split, train
│   ├── solvers/       bounds, domination, reference, sequential
│   └── strategies/    cops, placement, robbers, verify
├── tests/
│   ├── test_ml.py
│   ├── test_pipeline.py
│   ├── test_policies.py
│   └── test_solvers.py
├── data/new_graphs/
├── models/pilot/
├── reports/verification/
└── runs/
    ├── pilot/
    └── smoke/
```

Большие результаты и окружения исключены из Git через `.gitignore`. Старые исходники с незакоммиченными правками и исторические запуски сохранены локально в `.legacy`.
