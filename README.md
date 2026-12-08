# Cops and Robbers Research

Исследовательский CPU-пакет для точного решения обычной и ленивой игр Cops and Robbers, сравнения стратегий и предсказания копового числа по структуре графа. Сетка эксперимента задаётся в YAML. Результаты сохраняются в связанных CSV.

[Отчёт с результатами, таблицами и графиками](EXPERIMENT_REPORT.md) · [Материалы для независимой проверки](PROJECT_HANDOFF.md)

## Установка и первый запуск

Требуется Python 3.11 или новее. Для проверки использован Python 3.12 на Windows.

```bash
python -m venv .venv
```

Для активации используйте `source .venv/bin/activate` в Linux или `.\.venv\Scripts\Activate.ps1` в PowerShell.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
copsrobbers experiment --config configs/smoke.yaml --run-dir runs/smoke
```

Для нового smoke-запуска после уже выполненной проверки используйте новое имя каталога. В Windows-среде с недоступным системным каталогом временных файлов можно задать `python -m pytest -q --basetemp .venv/pytest-local`.

Команда `experiment` выполняет генерацию, признаки, точные задачи, формальную проверку и симуляции. Она публикует нормализованные CSV в `<run-dir>/csv`, плоский экспорт в `<run-dir>/data` и анализ с таблицами, PNG и SVG в `<run-dir>/report`. Команды также доступны через `python -m copsrobbers`. Справка выводится через `copsrobbers --help` и `copsrobbers <команда> --help`.

## Управление экспериментом

```bash
copsrobbers generate --config configs/pilot.yaml --run-dir runs/my-pilot
copsrobbers features --run-dir runs/my-pilot
copsrobbers solve --run-dir runs/my-pilot
copsrobbers verify-policies --run-dir runs/my-pilot
copsrobbers simulate --run-dir runs/my-pilot
copsrobbers experiment --run-dir runs/my-pilot --resume
copsrobbers validate --run-dir runs/my-pilot
copsrobbers export --run-dir runs/my-pilot --output data/my-pilot
copsrobbers analyze --data-dir data/my-pilot --output reports/my-pilot
copsrobbers replay --run-dir runs/my-pilot --episode-id EPISODE_ID
```

После прерывания `--resume` использует сохранённый YAML и результаты завершённых задач. Для повторного расчёта в том же запуске предусмотрен `--force`. При расширении сетки скопируйте YAML, измените `graphs.n`, `graphs.p`, `graphs.alphas`, число повторов и нужные параметры, затем выберите новый `--run-dir`. Графы импортируются через `graphs.imports`, пути считаются относительно исходного YAML.

```yaml
graphs:
  imports:
    - {path: graphs/collection.g6}
    - {path: graphs/my_graph.csv}
    - {path: graphs/singleton.csv, n: 1}
```

Поддерживаются graph6, CSV со столбцами `source,target` или `u,v`, текстовые списки рёбер и каталог экспорта с `graphs.csv` и `edges.csv`. Для одиночной вершины в пустом списке рёбер укажите `n: 1` или используйте graph6. Импортированные файлы копируются в каталог запуска для воспроизводимости.

| Конфигурация | Назначение |
| --- | --- |
| [smoke.yaml](configs/smoke.yaml) | Небольшие графы, все стадии, сохранение трасс. |
| [pilot_small.yaml](configs/pilot_small.yaml) | Фактически выполненный пилот на 6, 8 и 10 вершинах с эталонами, включая R₃ и Петерсена. |
| [pilot.yaml](configs/pilot.yaml) | Расширенный пилот до 32 вершин с бюджетом и сравнением решателей выигрышности. |
| [full.yaml](configs/full.yaml) | Более плотная сетка G(n,p) и повторы, управляемые лимитами и продолжением запуска. |
| [large.yaml](configs/large.yaml) | Признаки, конструктивные границы и симуляции для графов на 50–500 вершинах. |

## Расширенный цикл исследования

Расширенные профили используют тот же CLI, журнал задач и `graph_id`. Включайте группы признаков через `features.groups`. Радиусы BFS, число sampled roots, k для охвата и лимиты задаются в соответствующих группах. Степенной режим `erdos_power_v2` выбирает `p = n**(alpha - 1)`. Существующие YAML сохраняют прежнюю формулу. [Дополнение к ТЗ](cops_robbers_extension_spec.md) · [Каталог признаков](docs/feature_catalog.md)

| Профиль | Назначение |
|---|---|
| [extension_smoke.yaml](configs/extension_smoke.yaml) | Быстрая проверка расширенных признаков, новых стратегий и сохранения шагов. |
| [extension_pilot.yaml](configs/extension_pilot.yaml) | Небольшая стратифицированная сетка G(n,p) с эталонами, регулярными графами, BA, WS и SBM. |
| [extension_exact.yaml](configs/extension_exact.yaml) | Накопление точных результатов по сетке без формальной проверки эвристик и отдельных эпизодов. |
| [extension_rare.yaml](configs/extension_rare.yaml) | Дополнительная когорта для редких классов с отдельным seed, случайными 3-регулярными графами, Q₄ и R₄. |
| [extension_strategies.yaml](configs/extension_strategies.yaml) | Парное сравнение стратегий с подробной динамикой и отдельными бюджетами оракулов. |
| [extension_large.yaml](configs/extension_large.yaml) | Признаки и ограниченные симуляции на графах до 1 000 вершин и разрежённом эталоне на 25 000 вершинах. Точные задачи отключены. |
| [extension_ml.yaml](configs/extension_ml.yaml) | Восемь целевых задач, IID, удержание размеров и удержание семейств. |
| [extension_ablation.yaml](configs/extension_ablation.yaml) | Сравнение групп признаков и пробных симуляций, классические модели, важность и SHAP у поддерживаемых моделей. |
| [extension_gnn.yaml](configs/extension_gnn.yaml) | Сравнение GCN, GAT, GIN и GraphSAGE на одном разбиении графов. |
| [extension_multitask.yaml](configs/extension_multitask.yaml) | Независимые GNN и общий энкодер с отдельными головами `c`, `c_L` и `gamma`. |
| [extension_selector.yaml](configs/extension_selector.yaml) | Модели ограниченного времени поимки для выбора политики на тестовых графах. |

```bash
copsrobbers experiment --config configs/extension_smoke.yaml --run-dir runs/extension-smoke
copsrobbers validate --run-dir runs/extension-smoke
copsrobbers experiment --config configs/extension_pilot.yaml --run-dir runs/extension-pilot
copsrobbers experiment --run-dir runs/extension-pilot --resume
```

Для нового исследования на уже собранных графах укажите каталог экспорта в `graphs.imports`. Топологии и их `graph_id` восстанавливаются из `graphs.csv` и `edges.csv`. Для вычисления дополнительных признаков и партий используйте отдельный каталог запуска. `exact.enabled: false` позволяет ограничиться этими стадиями и сохранить исходные точные результаты в их первоначальной выгрузке.

Чтобы добавить когорту, укажите новые seeds и каталог запуска. Сохраняйте выгрузки вместе с YAML и используйте `graph_id` для повторяющихся топологий. Для архивного хранения CSV доступны проверяемые gzip-части. Восстановление возвращает обычные таблицы с исходными заголовками и последовательностью записей.

```bash
copsrobbers pack-csv --source runs/extension-pilot/data --output data/extension-pilot-parts --rows-per-part 100000
copsrobbers restore-csv --source data/extension-pilot-parts --output data/extension-pilot-csv
```

## Правила, данные и метрики

Копы размещаются первыми и ходят первыми. В обычной игре в один ход могут переместиться все копы, в ленивой — максимум один. Время измеряется в ходах команды. Начальная поимка имеет время 0. Отдельно хранятся полуходы, перемещения и время вычисления. [Правила игры](docs/game_rules.md)

- `graph_dataset.csv` связывает признаки и метки по уникальному `graph_id`. `sample_dataset.csv` хранит один экземпляр выборки на `sample_id` и параметры генерации.
- `strategy_dataset.csv` хранит один эпизод на `episode_id`. `strategy_summary.csv` агрегирует по сетке, режиму, стратегиям и горизонту.
- `episode_dynamics.csv` хранит агрегаты, когда включён `simulation.dynamics.enabled`. `episode_steps.csv` дополнительно сохраняет состояния при `simulation.dynamics.save_steps`.
- `capture_comparison.csv` различает `same_k` и `minimum_k`. Разность времён равна `T_lazy − T_ordinary`, отношение равно `T_lazy / T_ordinary` при ненулевом знаменателе.
- Доля поимок равна `n_captured / n_valid`. Ограниченное среднее до горизонта H равно среднему `min(T,H)`. Условные среднее и медиана используют только эпизоды с поимкой. [Протокол статистики](docs/experiment_protocol.md)

Словарь покрывает исходные таблицы, ключи для соединений, пустые значения и производные CSV. [Словарь данных](docs/data_dictionary.md)

## Машинное обучение

```bash
copsrobbers train --data-dir runs/pilot/data --config configs/ml.yaml --output models/pilot
copsrobbers predict --model models/pilot/best --graphs-dir data/new_graphs --output predictions.csv
```

Цель по умолчанию — точное ленивое коповое число `c_L`. `ml.yaml` задаёт общий для моделей split, правила отложения OOD и минимальный объём групп по классам. Поддерживаются частотный и медианный baseline, структурное правило, логистическая регрессия, Random Forest, HistGradientBoosting и регрессия с округлением. Сохраняются `ml_splits.csv`, `ml_predictions.csv`, `ml_metrics.csv`, `feature_importance.csv`, матрицы ошибок и модель с предобработкой. `predict` пересчитывает структурные признаки и записывает исходный прогноз и прогноз после проекции в границы.

Расширенный ML запускается на экспорте пилота. `prepare-ml` можно выполнить до обучения и проверить наличие необходимых меток и наблюдений. Контекст игровой цели в YAML должен совпадать с режимом, k, политиками, расстановкой, дизайном и горизонтом в `episodes.csv`. `best` в каталоге результата указывает на первую обученную цель с IID. Модели отдельных целей лежат в `<task_id>/best_<protocol>`.

```bash
copsrobbers prepare-ml --data-dir runs/extension-pilot/data --config configs/extension_ml.yaml --output models/extension-ml
copsrobbers train --data-dir runs/extension-pilot/data --config configs/extension_ml.yaml --output models/extension-ml
copsrobbers train --data-dir runs/extension-pilot/data --config configs/extension_ablation.yaml --output models/extension-ablation
copsrobbers train --data-dir runs/extension-pilot/data --config configs/extension_gnn.yaml --output models/extension-gnn
copsrobbers train --data-dir runs/extension-pilot/data --config configs/extension_multitask.yaml --output models/extension-multitask
copsrobbers predict --model models/extension-ml/c_L/best_iid --graphs-dir data/new_graphs --output predictions.csv
```

CatBoost, LightGBM и XGBoost подключаются при наличии соответствующих пакетов. Для графовых сетей установите PyTorch в окружение запуска. `gnn.device: auto` выбирает CUDA при доступности, `cpu` и `cuda` явно задают устройство. Для дополнительного эксперимента добавьте `transformer` в `gnn.architectures`. `gnn.attention_heads` должно делить `hidden_dim`. Для сопоставления устройств используйте одинаковые данные, seed и настройки модели. [Сборки PyTorch для CPU и CUDA](https://pytorch.org/get-started/locally/) · [Протокол ML](docs/experiment_protocol.md#расширенные-цели-ml)

`select-strategy` использует удержанные графы и заново выполняет выбранные партии на версии кода исходного запуска. Профиль выбирает политику с минимальным прогнозом ограниченного времени поимки при заданных k и режиме. [Протокол селектора](docs/experiment_protocol.md#выбор-стратегии)

```bash
copsrobbers train --data-dir runs/extension-pilot/data --config configs/extension_selector.yaml --output models/extension-selector
copsrobbers select-strategy --run-dir runs/extension-pilot --models-dir models/extension-selector --output runs/extension-pilot/selection
```

## Пилот и область применения

Кампания 8 декабря собрала 20 000 уникальных графов до 1 000 вершин и 3 620 512 игровых исходов. Для 15 572 графов доказаны обычное и ленивое коповые числа и число доминирования. [Датасет](runs/campaign-20261208/dataset.csv) · [Результаты и аудит кампании](EXPERIMENT_REPORT.md#кампания-на-20-000-графов--8-декабря-2026)

В малом пилоте 47 графов получили точные метки. Для R₃ подтверждено `c = 2, c_L = 3, gamma = 3`. При минимальных командах обычная игра требует 2 хода, ленивая — 1. При одинаковом k = 3 обе игры требуют 1 ход. Полные счётчики, фактическое время, примеры CSV и метрики собраны в отчёте. [Результаты пилота](docs/pilot_results.md)

В расширенном пилоте проверены 87 графов с точными метками, динамика партий и признаки на разрежённых графах до 25 000 вершин. Сравнения времени выявили примеры с разным результатом ordinary и lazy при одинаковом k, в том числе циклы C₉, C₁₀ и C₁₂. [Расширенный отчёт и примеры CSV](docs/extension_results.md)

Точный поиск быстро растёт по k. Конфигурация задаёт пределы состояний, времени и памяти. При превышении лимита остаются технический статус и доступные доказанные границы. `large.yaml` использует разрежённые окрестности и BFS с ограниченным кэшем. Экспорт и анализ загружают таблицы в память, поэтому крупные серии удобно вести отдельными запусками.

Точный поиск, формальная проверка и симуляции выполняются на CPU. CUDA доступна графовым сетям. Метрики пилотов описывают их выборки и размеры. [Алгоритмы](docs/algorithms.md) · [Литература](docs/references.md)
