# Контракт CSV, версия 1

Кодировка UTF-8, запятая как разделитель, точка в десятичных числах, строка заголовка обязательна. Пустая ячейка обозначает неизвестное или неприменимое значение. Bool записывается как `true` или `false`. Составные значения используют JSON. Массив позиций перечисляет индексы вершин в порядке копов. Идентификаторы и seeds следует импортировать в электронные таблицы как текст, чтобы сохранить все цифры. Для pandas при необходимости задайте `dtype` явно.

Во всех таблицах идентификаторы, хэши, перечисления и версии имеют строковый тип. Производные seeds — беззнаковые 64-битные целые, `master_seed` и ML seed — неотрицательные целые из YAML. `*_id` является SHA-256 в hex, кроме `run_id` (UUID в hex), ID именованных алгоритмов, политик и размещений. `*_s` — вещественные секунды, `*_bytes` — целые байты в исходных измерениях. Медианы байт могут быть дробными. `*_turns`, `*_plies`, `*_count` и количества вершин, движений, решений и задач — целые, если явно не указана производная статистика. Временные отметки `*_at_utc` — ISO 8601 UTC.

Технические статусы задач перечисляются как `pending`, `running`, `completed`, `timeout`, `memory_limit`, `state_limit`, `skipped_budget`, `interrupted`, `error`. `completed` означает завершение расчёта. В задаче игры математический результат задаётся отдельно. `exact`, `bounded`, `unknown` описывают точность агрегированной метки.

## Графы и признаки

| Таблица и ключ | Поля |
| --- | --- |
| `graphs.csv`, PK `graph_id` | `schema_version`, `graph_id`, целые `n_vertices` и `n_edges`, вещественная `density` = 2m/(n(n−1)) или 0 при n = 1, bool `is_connected`. `graph6` и `canonical_id` пусты при превышении соответствующих лимитов. `wl_hash` — группировочный хэш. |
| `graph_samples.csv`, PK `sample_id` | `schema_version,run_id,sample_id,graph_id,graph_family`. FK `run_id` на `runs`, FK `graph_id` на `graphs`. Целое `n_requested`, вещественные `p_requested,alpha_requested` в интервале [0,1], JSON `generation_params_json`, целые `master_seed,graph_seed,replicate_id,attempt_count,rejected_count`, bool `condition_on_connected`, строка `sample_status` из `accepted,generation_failed`. Для неслучайных семейств p, α и условие связности пустые. Для импорта seed генерации пустой. При технической ошибке числа попыток и n могут быть неизвестны. При `generation_failed` FK графа пуст. |
| `generation_plan.csv`, PK `task_id` | Один слот генерации G(n,p) или эталонного графа. `run_id` и `task_id` связывают план с журналом задач. `sample_id` связывается с `graph_samples`, когда есть результат генерации. `graph_family,n_requested,p_requested,alpha_requested,condition_on_connected` определяют ячейку плана. Число графов в импортируемом источнике определяется при чтении, поэтому план для него отсутствует. Старые выгрузки могут не содержать таблицу. |
| `edges.csv`, PK `graph_id,source,target` | FK `graph_id`. Целые концы неориентированного ребра `0 ≤ source < target < n_vertices`. Число вершин берётся из `graphs.csv`, включая граф с нулём рёбер. |
| `features.csv`, PK `graph_id,feature_version` | FK `graph_id`, `feature_version` включает версию и часть SHA параметров, `feature_params_hash` содержит полный SHA, `feature_status` — технический статус. `n_vertices,n_edges,density` повторяют структуру. `feature_wall_s,feature_peak_rss_bytes,feature_seed` описывают вычисление. |

Числовые признаки `features.csv` сгруппированы по смыслу.

| Поля | Тип, смысл и пустые значения |
| --- | --- |
| `degree_min,degree_max` | Целые минимальная и максимальная степень. |
| `degree_mean,degree_std,degree_q25,degree_q50,degree_q75` | Вещественные среднее, стандартное отклонение по всему графу и квартили степеней. |
| `degree_gini,degree_cv` | Вещественные коэффициенты Джини и вариации степеней. При нулевой средней степени оба равны 0. |
| `clustering_mean,transitivity` | Вещественные средний локальный коэффициент кластеризации и доля замкнутых троек. Для степеней 0 и 1 локальное значение равно 0. |
| `triangle_count` | Целое число треугольников, пустое при отключённой выдаче признака. |
| `assortativity` | Вещественная корреляция степеней на концах ребра. Пустая при нулевой дисперсии или отсутствии рёбер. |
| `diameter,radius,mean_shortest_path` | Целые диаметр и радиус и вещественное среднее попарное расстояние в рёбрах. Для K₁ все три равны 0. Пустые вне точного профиля. |
| `diameter_estimate,mean_shortest_path_estimate,distance_sample_size` | Целый максимум из выборки BFS-эксцентриситетов, вещественное среднее выборочных расстояний, целое число источников. Пустые, если выборка не использовалась. |
| `degeneracy,core_mean` | Целый максимум и вещественное среднее значений core number. |
| `articulation_count,bridge_count,component_count,domination_greedy_ub` | Целые числа точек сочленения, мостов, компонент и вершин в жадном доминирующем множестве. `component_count` равен 1. |

При техническом отказе расчёта числовые признаки остаются пустыми. Поля измерений также могут быть пустыми, если задача не запускалась или система не дала измерение.

### Расширенный набор

Расширенные таблицы опциональны при чтении исторического экспорта. `features_basic.csv`, `features_structural.csv` и `features_coverage_vertices.csv` используют ключ `graph_id,feature_version`. Для `features_expansion.csv` к ключу добавляется целый `radius`, для `features_expansion_cover.csv` целый `cover_percent`, для `features_coverage.csv` строка `pair_type`, для `features_coverage_k.csv` целое `k`. Таблица `node_features.csv` добавляет целый номер `vertex` от 0 до n−1. `graph_id` ссылается на `graphs.csv`.

В `features_expensive.csv` ключ дополняет `feature_name`. `exact_value` и `estimate` хранят целые результаты в соответствующих режимах, `value_json` хранит гистограмму графлетов. Для каждой операции в `feature_runtime.csv` ключ `graph_id,feature_version,operation`. Здесь `task_id` ссылается на журнал задач, `group_name,method,status` описывают процедуру и статус. `lower_bound,upper_bound` содержат доказанные границы при наличии. `wall_s,peak_rss_bytes,error_message` фиксируют успешное вычисление или ограничение. Для вычисления, прерванного до получения значения, достаточно строки статуса в `feature_runtime.csv`.

`feature_registry.csv` использует ключ `table_name,feature_name`. Поля `definition,method,result_type,cost_level` документируют числовой результат, уровень сложности и тип. Определения выборок, обозначения и нормировки описаны в каталоге. [Каталог признаков](feature_catalog.md)

## Точные задачи, границы и формальная проверка

`exact_results.csv` имеет PK и FK `task_id` → `tasks`. `run_id` и `graph_id` — FK. `params_hash` охватывает метод, версию, параметры и бюджет. `solver_id` принимает `reference`, `sequential_win`, `domination_greedy`, `domination_bitset`, `domination_certificate`. `solver_version` — версия метода.

- `mode` принимает `ordinary,lazy,none`, `objective` принимает `win,capture_time,domination`. Целое `k` пустое для `domination`.
- `status` технический. `result_status` принимает `copwin,not_copwin` либо `exact,bounded` для доминирования. При техническом отказе поле пустое. Bool `is_k_copwin` заполняется только для завершённой задачи игры.
- `capture_time_cop_turns,capture_time_plies,optimal_witness_cop_moves` заполняются для выигрышного расчёта времени. `optimal_start_json` — стартовая расстановка при доказанной победе.
- `states_estimated,states_processed,edges_processed,memory_estimate_bytes` — целые оценка пространства и памяти и фактически обработанные состояния и обратные переходы. Для конструктивного доказательства игры размеры пространства и обхода равны 0. Размер пространства для доминирования пустой.
- `wall_s,cpu_s,peak_rss_bytes,timeout_s,memory_limit_bytes` хранят измерения и лимиты. `error_type,error_message` — строки ошибки, пустые при успешном расчёте.
- `domination_value,lower_bound,upper_bound,dominating_set_json` применимы для завершённого доминирования. Точное значение заполняется при равенстве границ. Множество свидетельствует о верхней границе.

`graph_labels.csv` имеет PK `run_id,graph_id,label_version`, первые два поля — FK. Целые `c,c_L,gamma` заполнены при статусе `exact`. Для каждого показателя `*_lb,*_ub` — доказанные целые границы, `*_status` — уровень точности, `*_proof` — текст семейства использованных доказательств. `gap_lazy,ratio_lazy` — целая разность и вещественное отношение при двух точных метках. `capture_ordinary_min_k,capture_lazy_min_k` — конечные целые времена минимальных команд. Их `*_status` принимает `copwin,not_copwin,unknown` или технический статус. `capture_time_gap_min_k,capture_time_ratio_min_k` — разность и отношение при наличии обеих временных меток. Отношение пустое при знаменателе 0.

`policy_verification.csv` имеет PK и FK `verification_id` → `tasks.task_id`, а также FK `run_id,graph_id`. `mode,k,cop_policy_id,policy_params_hash,placement_policy_id` задают игру и правила стратегии. `placement_scope` равен `fixed,candidate_set,all`, `verification_type` равен `verified_fixed_start,verified_candidate_placements,verified_all_placements` соответственно. `design` равен `paired,end_to_end,placement_search`. `placement_seed` задаёт случайность фиксированной расстановки, `initial_cops_json` заполнено для рассчитанного фиксированного старта. `winning_start_json` — лучшая из проверенных выигрышных расстановок.

- `placements_checked,robber_starts_checked,states_processed` — целые объёмы проверки.
- `status,guaranteed_win` — техническое состояние и bool гарантии во всей заявленной области игры грабителя для хотя бы одной стартовой расстановки. Bool пустой при незавершённой проверке. Для `all` поражение охватывает все расстановки.
- `worst_capture_cop_turns,worst_capture_plies` — целые времена поимки для выигрышной проверки, `optimal_comparable_turns` — конечное минимаксное время по той же области стартов. Статус последнего `optimal_comparable_status` равен `copwin` либо причине ограничения, с пустым значением при неприменимости.
- `wall_s,peak_rss_bytes,error_message` — ресурсы и текст технической ошибки.

## Симуляция и служебные таблицы

`episodes.csv` имеет PK и FK `episode_id` → `tasks.task_id`. `run_id,graph_id,sample_id` — FK. `sample_id` фиксирует повтор выборки. `mode,k,cop_policy_id,robber_policy_id,placement_policy_id,policy_params_hash,design` задают эксперимент. `pair_id` связывает сопоставимые сравнения с одинаковыми стартами и повтором. `repeat_id` — целый номер эпизода в сетке с 0. `placement_seed,cop_seed,robber_seed,simulation_seed` описывают независимые потоки. `initial_cops_json,initial_robber` задают фактические стартовые вершины. Поля старта и `pair_id` могут быть пустыми при техническом отказе.

- `turn_limit` — целое число командных ходов. `task_status` — технический статус, `outcome` принимает `captured,turn_limit,proven_policy_cycle,invalid_move,timeout,error`.
- `capture_time_cop_turns` заполнено только для `captured`. `plies_executed,cop_turns_executed,cop_moves_total,robber_moves_total,cop_decisions,robber_decisions` — целые счётчики фактических действий и решений, когда они известны.
- `cop_decision_total_s,robber_decision_total_s,wall_s,error_message` хранят замеры и причину ошибки. В новых запусках `wall_s` соответствует времени задания из `attempts`, включая подготовку графа, расчёт точных рангов при необходимости, выбор стартов и игру. В исходных запусках `wall_s` успешного эпизода охватывал игровой цикл. При остановке процесса до возврата данных часть полей пуста.

`moves.csv` имеет PK `episode_id,ply` и FK `episode_id` → `episodes`. Целый `ply` начинается с 1. `phase` принимает `COP,ROBBER`, `cops_before_json,cops_after_json` — упорядоченные массивы вершин, `robber_before,robber_after` — целые вершины, `decision_s` — время решения, `captured` — bool поимки после хода. Эпизод с начальной поимкой имеет ноль строк трассы.

### Расширенная динамика

Три опциональные таблицы связываются с `episodes.csv` по `episode_id`. В `episode_steps.csv` ключ `episode_id,state_index`. Строка 0 описывает старт, каждая следующая описывает состояние после одного полухода.

| Поля шага | Смысл |
| --- | --- |
| `state_index,round_index,state_phase,state_captured,cops_json,robber_vertex` | Число полуходов и число уже выполненных ходов команды, следующая фаза, флаг поимки и текущие позиции. |
| `action_phase,chosen_action_json,decision_s` | Фаза только что выполненного действия, упорядоченный массив новых позиций копов или номер вершины грабителя и секунды выбора. У старта поля пусты. |
| `safe_robber_moves,uncontrolled_vertices,controlled_fraction,safe_component_size` | Число безопасных ответов в фазе грабителя до поимки, число вершин вне зон контроля, доля вершин в объединении замкнутых окрестностей копов, размер компоненты грабителя вне этого объединения. Если вершина грабителя контролируется, размер компоненты пуст. |
| `nearest_cop_distance,farthest_cop_distance,mean_cop_distance,inter_cop_distances_json,inter_cop_distance_mean,inter_cop_distance_min,inter_cop_distance_max` | Расстояния в рёбрах до грабителя и между всеми парами копов по возрастанию пары индексов. При одном копе массив пар пуст, сводные расстояния между копами отсутствуют. |
| `control_overlap_vertices,control_redundant_fraction,nearby_cops_by_radius_json` | Число вершин минимум в двух замкнутых окрестностях, доля повторного покрытия `1 − размер объединения / сумма размеров` и отображение радиуса в число копов на таком расстоянии от грабителя или ближе. |
| `uncontrolled_change,safe_component_change` | Текущее значение минус предыдущее. Изменение присутствует, когда определены оба значения. |
| `state_seen_previously,prior_visits,repeated_states,cop_moves_total,cop_passes,robber_passes` | Флаг и число предыдущих посещений того же состояния с учётом фазы и порядка копов. Последние четыре поля кумулятивны. Пропуск команды требует, чтобы все копы остались на месте. |

В `episode_dynamics.csv` ключ `episode_id`. `dynamics_version,dynamics_params_hash` определяют версию наблюдения. `observations` включает старт, `repeated_states,cop_passes,robber_passes` содержат итоговые счётчики. Bool `steps_saved` указывает, должна ли таблица шагов содержать все `observations` строк эпизода. Для `uncontrolled` и `safe_component` поля с суффиксами `initial,final,shrink_per_cop_turn` хранят начальный и итоговый размеры и `(начало − конец) / число ходов команды`. Скорость пустая при нулевом времени или отсутствующих размерах. В `aggregates_json` для доступных метрик лежат `min,max,mean,observations`.

`event_observed` равен `true` при поимке, `false` при горизонте или доказанном цикле и пуст при техническом исходе. `censoring_status` принимает `event,administrative,proven_cycle,invalid`. `followup_cop_turns` содержит фактическое время события или горизонт для доказанного цикла. `strategy_setup_s` измеряет подготовку в секундах, `oracle_states_processed` содержит размер рассмотренной части игры при использовании оракула фиксированной политики, `peak_rss_bytes` — наблюдавшийся пик RAM.

В `episode_context.csv` ключ `episode_id`. `k_protocols_json` перечисляет совпавшие поводы включить значение k. `mode_min_k` хранит точное минимальное k в выбранном режиме, `cop_count_excess` — разность фактического k и этого минимума. Оба поля могут быть пустыми. `density_stratum` — число границ `simulation.sample_selection.density_bins`, которые меньше или равны фактической плотности.

### Журнал запуска

| Таблица | Поля и связи |
| --- | --- |
| `runs.csv` | PK `run_id`, `schema_version,created_at_utc,git_commit,code_sha256,config_sha256,master_seed,python_version,platform,cpu_model,ram_bytes,gpu_model,workers,status`. `workers` — целое. `status` принимает `pending,running,completed,partial,interrupted`. Git commit может быть пустым вне checkout. `gpu_model` пуст в CPU-экспериментах. |
| `tasks.csv` | PK `task_id`, FK `run_id,graph_id`; `graph_id` пустой при генерации. `task_type` из `generate,features,exact,verify,simulate`. `task_params_hash,status,attempt_count,last_error,updated_at_utc` хранят параметры и историю. Количество попыток 0 для задач, остановленных до запуска. |
| `attempts.csv` | PK `task_id,attempt_id`, FK `task_id`. Целый `attempt_id` начинается с 1. `started_at_utc,finished_at_utc,status,wall_s,peak_rss_bytes,error_message` задают наблюдавшуюся попытку. Поля окончания и метрики могут быть пустыми после прерывания процесса. |

Полный YAML, `environment.json` и `run.log` находятся рядом с контрольными файлами. Экспорт содержит `provenance.json` с идентификатором запуска, версией схемы и хэшами.

## Производные таблицы

| Таблица | Ключ, состав и дополнительные поля |
| --- | --- |
| `graph_dataset.csv` | PK `graph_id`. Объединение `graphs,features,graph_labels` для одной версии каждой таблицы и одного запуска. Дублирующиеся структурные поля сведены к одному. |
| `sample_dataset.csv` | PK `sample_id`. К `graph_samples` присоединён `graph_dataset`. У проваленной генерации часть графа пуста. |
| `strategy_dataset.csv` | PK `episode_id`. К `episodes` присоединён `sample_dataset` по `sample_id`. `exact_result_status,optimal_cop_turns,optimal_solver_id` — доступный глобальный эталон при том же k и режиме. |
| `capture_comparison.csv` | PK `graph_id,comparison_type,k_ordinary,k_lazy`. FK `run_id,graph_id`. Размеры и структурные поля `n_vertices,n_edges,density,diameter` взяты из графа. `comparison_type` равен `same_k,minimum_k`. `ordinary_status,lazy_status` отмечают результат, техническое ограничение или `unknown`. `ordinary_cop_turns,lazy_cop_turns,delta_cop_turns,ratio_lazy_ordinary` содержат конечные времена и сравнение, если доступно. `ordinary_solver_id,lazy_solver_id` пусты при отсутствии задачи. |
| `strategy_summary.csv` | Ключ из идентификатора запуска, семейства, n, p, α, условия связности, режима, k, ID трёх политик, дизайна, хэша и горизонта. Целые `n_episodes,n_graphs,n_samples,n_valid,n_captured,n_uncaptured,n_turn_limit,n_proven_cycles,n_errors,n_timeouts,n_joint_move_limits,bootstrap_repeats`. `n_timeouts` и `n_joint_move_limits` детализируют `n_errors`. Доля `capture_fraction` равна `n_captured / n_valid`, при наличии данных сохраняются `capture_ci_low,capture_ci_high,confidence_level`. `mean_capture_turns_conditional,median_capture_turns_conditional,capture_turns_q25_conditional,capture_turns_q75_conditional,capture_turns_q90_conditional,restricted_mean_capture_turns,mean_cop_moves` — условные и ограниченные агрегаты в ходах или движениях. `mean_cop_decision_s,mean_robber_decision_s,mean_wall_s,total_wall_s` — секунды. Неопределённые показатели пусты. |

Отчёт хранит численные данные к графикам. `label_coverage.csv` учитывает запланированные слоты генерации и уже записанные результаты импорта. Счётчики выделяют принятые графы, неудачный отбор связного графа, ещё не запущенные задачи и технические ограничения генерации. `coverage_exact` делит число точных результатов на число принятых графов, `coverage_exact_of_requested` делит его на `n_requested_samples`. Для старых выгрузок знаменатель восстанавливается по записанным образцам.

`capture_by_grid.csv` группирует парные разности по сетке, сравнению и двум k. `capture_by_structure.csv` дополнительно группирует по размеру графа, диаметру и интервалу плотности. Среднее и медиана по структуре считают каждый `graph_id` один раз в ячейке. `n_samples` учитывает повторные реализации. `solver_usage.csv` группирует измерения по сетке, backend, задаче, режиму, k и статусу. `solver_backend_comparison.csv` содержит парные CPU, wall и RSS для двух backend выигрышности на графе и k. `formal_strategy.csv` сопоставляет доказанную гарантию, эмпирическую долю поимок и доступные оптимальные времена. `heuristic_cop_numbers.csv` содержит k_H и его границы по графу, режиму и параметрам политики. В `paired_episodes.csv` входят пары с исходом `captured`, `turn_limit` или `proven_policy_cycle` в обоих режимах. Технические отказы учитываются в `strategy_summary.csv`.

## ML

| Таблица | Ключ, поля и типы |
| --- | --- |
| `ml_splits.csv` | PK `split_id,graph_id`, FK `graph_id` на граф. `group_id` связывает изоморфные графы или бакет WL, `split` принимает `train,validation,test`, `protocol` принимает `iid,ood`, `seed` целый. |
| `ml_predictions.csv` | PK `model_id,split_id,graph_id` внутри одного target. `target` из `c_L,c,gap_lazy`. `mode,k` пусты для графовых меток. `y_true,y_pred,lb,ub,absolute_error` — целые метка, прогноз после проекции, границы и абсолютная ошибка. `y_pred_raw` — вещественный исходный прогноз. `split` берётся из манифеста. |
| `ml_metrics.csv` | PK `model_id,split_id,target,split,grouping,group_value,metric,variant`. `grouping` из `all,n_vertices,density_bin,target_class`, `group_value` — строка подгруппы, `variant` из `raw,projected`, `value` вещественная метрика, `n_samples` целое число строк. |
| `feature_importance.csv` | PK `model_id,feature,method`. `importance,importance_std` — вещественные среднее изменение neg-MAE и стандартное отклонение по `n_repeats` перестановкам на validation. |
| `confusion_matrix.csv` | PK `model_id,split_id,target,split,variant,y_true,y_pred`. Пара классов и `count` целые. |
| CSV команды `predict` | `model_id,graph_id,source,target,y_pred_raw,y_pred,lb,ub`. `source` — имя файла и номер графа или ID строки входного набора. Один и тот же `graph_id` может повторяться, если граф подан из нескольких источников. Структурные границы и типы прогнозов совпадают с таблицей обучения. |

Accuracy, balanced accuracy и macro-F1 применяются к дискретизированным классам. Balanced accuracy — средняя полнота по истинным классам. MAE и RMSE берут модуль и квадрат ошибки для выбранного варианта прогноза. `within_one` — доля дискретных ошибок не больше одного копа, `underestimate_rate,overestimate_rate` — доли недооценок и переоценок. `bound_violation_rate` и `mean_signed_error` отражают выход за границы и среднее смещение.

### Расширенные таблицы ML

При запуске с `targets` и `models` ML использует приведённые ниже поля. `task_id` — имя цели с параметрами, `model_id` — имя модели и набора признаков в протоколе, `split_id` — хэш полного группового назначения графов. `preparation_manifest.json` и `training_manifest.json` содержат хэши входных файлов, версию кода, разрешённые параметры и статусы задач. Отсутствие модели при нехватке групп фиксируется статусом и причиной.

Общие поля цели `target,mode,k,cop_policy,robber_policy,design,placement,turn_limit,metric` задают содержимое метки. `graph_id` связывает строки с исходным графом. `y_true` целое для чисел и выигрышности, вещественное для отношения, времени и вероятности. Единица времени — ход команды. `label_source` отделяет точные графовые метки, точные задачи игры и наблюдения. `n_observations,n_captured` — целые числа пригодных и завершившихся поимкой эпизодов для наблюдаемой цели. Для точных меток `n_observations` равно 1, `n_captured` пусто.

| Таблица | Ключ, поля и типы |
| --- | --- |
| `ml_dataset.csv` | Ключ `task_id,graph_id`. Общие поля цели, метка и разрешённые числовые признаки. Для полей расширенных групп имена включают группу, радиус, тип пары, k или имя инварианта. |
| `ml_splits.csv` | Ключ `split_id,graph_id`. Идентификатор группы, часть `train,validation,test`, целый seed. Протоколы `iid,ood_size,ood_family` и общий `ood`. |
| `ml_predictions.csv` | Ключ `task_id,model_id,split_id,graph_id`. Общие поля, часть выборки, вещественные `y_pred_raw,y_pred,absolute_error` и JSON-вероятности классов `class_probabilities_json` при наличии. `y_pred` проецируется в допустимый диапазон цели. |
| `ml_metrics.csv` | Ключ `task_id,model_id,split_id,split,variant,grouping,group_value,metric`. Хранит `target,value,n_samples`. `variant` из `raw,projected,probability`. `grouping` из `all,n_vertices,density_bin,class`. `density_bin` равен `min(9, floor(10*density))`. |
| `confusion_matrix.csv` | Ключ `task_id,model_id,split_id,split,variant,y_true,y_pred`. Целое `count`, имя цели `target`. |
| `calibration.csv` | Ключ `task_id,model_id,split_id,split,class_value,bin_lower`. Имя цели, вещественные границы интервала вероятности, `mean_probability,observed_fraction`, целые `n_groups_rows,n_observations`. |
| `feature_importance.csv` | Ключ `task_id,model_id,split_id,feature,method`. Вещественные `importance,importance_std`, целое `n_repeats` при перестановках. SHAP хранит средний абсолютный вклад. |
| `feature_correlation.csv` | Ключ `task_id,split_id,feature`. Вещественный `spearman_r` и число пар `n_train` для Spearman по обучающей части. |
| `ablation_results.csv` | Ключ `task_id,model_id,split_id`. Поля `target,protocol,feature_set,backend,device,status,n_features,validation_mae,test_mae,validation_macro_f1,test_macro_f1,mean_feature_wall_s,training_wall_s,reason`. Времена в секундах. |
| `count_consistency.csv` | Ключ `split_id,graph_id`. Часть выборки, три исходных прогноза, три отдельно спроецированных и три после упорядочивания. Bool `raw_violation,independent_violation` фиксируют нарушение `c ≤ c_L ≤ gamma`. |
| `count_consistency_metrics.csv` | `split_id,split,variant,target` задают строку. `n_graphs` — целое число сопоставленных графов, `mae,invariant_violation_rate` — вещественные показатели для варианта тройки. |
| CSV команды `predict` | `model_id,task_id,graph_id,source,target,mode,k,y_pred_raw,y_pred`. Строка соответствует входному графу, `source` задаёт происхождение. |

При `gnn.multitask` три головы используют тот же `split_id`. `multitask_predictions.csv` добавляет `group_id,target` к `model_id,split_id,protocol,split,graph_id`. `label_available` — bool с пустым `y_true` для отсутствующей метки. `y_pred_raw,y_pred_discrete,y_pred_constrained` хранят исходное число, округлённое с допустимым диапазоном и значение после упорядочивания. `raw_order_violation,discrete_order_violation` фиксируют нарушения по тройке, `independent_model_id,y_pred_independent` дают сопоставимый отдельный прогноз.

`multitask_metrics.csv` группирует по модели, протоколу, split и цели. `n_labeled_graphs,n_labeled_groups,n_independent_compared` — целые количества доступных точных меток, независимых групп и сопоставленных графов. `mae_raw,mae_discrete,mae_constrained,mae_independent` измеряются в единицах прогнозируемого числа. `raw_order_violation_rate,discrete_order_violation_rate,constrained_order_violation_rate` — доли нарушений. `multitask_models.csv` хранит `device,status,architecture,variant`, длительность подгонки в `training_wall_s`, номера эпох `best_epoch,epochs_completed`, размеры разбиений `n_train,n_validation,n_test`, `validation_mae_constrained` и причину отказа `reason`.

### Селектор стратегий

`decisions.csv` хранит по одной строке на выбранный эпизод и метод в контексте `mode,k,robber_policy,design,placement,turn_limit`. `method` принимает `ml,best_fixed_train,random,retrospective_oracle`. Связи задают `graph_id,episode_id,pair_id`, выбранную политику содержит `cop_policy_id`. Записываются `outcome`, признаки `captured,replayed`, `predicted_restricted_turns`, фактическое `capture_time_cop_turns` при поимке, ограниченное `restricted_turns` и средние секунды решения `mean_cop_decision_s`.

`comparison.csv` группирует по контексту и методу. Поля `graphs,episodes,captured,replayed_episodes` содержат количества. `capture_fraction_per_graph,mean_restricted_turns_per_graph,mean_cop_decision_s_per_graph` усредняют показатели по графам. `replayed_moves.csv` использует контракт `moves.csv`. `provenance.json` хранит версии кода и набора, параметры сравнения, идентификатор разбиения и хэши входных прогнозов и назначений. `incomplete_pairs` учитывает все неполные наблюдения с записанным `pair_id`, включая полностью технические отказы. `technical_episodes_without_pair_id` считает технические эпизоды, у которых идентификатор пары ещё отсутствует.

### Сжатые части CSV

`pack-csv` принимает таблицу или каталог, читает его CSV верхнего уровня по записям и записывает gzip-части. `manifest.json` перечисляет для каждой таблицы имя, заголовок, число строк и части с SHA-256. `restore-csv` проверяет хэши, заголовки и число записей, затем публикует отдельный каталог обычных CSV. Каталоги назначения должны быть новыми. YAML и метаданные эксперимента хранятся рядом с архивом.
