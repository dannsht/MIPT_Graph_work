"""Analyze exported CSVs without generating graphs or invoking a solver."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from copsrobbers.analysis.plots import plot_report
from copsrobbers.analysis.statistics import (
    BOOTSTRAP_REPEATS, CONFIDENCE_LEVEL, GAME_OUTCOMES, STRATEGY_FIELDS, bootstrap_ratio, group_rows, summarize_strategies,
)
from copsrobbers.datasets.export import CAPTURE_FIELDS, GRAPH_FIELDS, SAMPLE_FIELDS, STRATEGY_DATA_FIELDS, time_index
from copsrobbers.datasets.validate import load_table, unique
from copsrobbers.datasets.writer import write_rows
from copsrobbers.identity import seed

GRID = ("graph_family", "n_requested", "p_requested", "alpha_requested", "condition_on_connected")
CAPTURE_KEYS = (*GRID, "comparison_type", "k_ordinary", "k_lazy")
COVERAGE_FIELDS = (*GRID, "mode", "n_requested_samples", "n_accepted", "n_generation_failed",
                   "n_generation_skipped_budget", "n_generation_pending", "n_generation_interrupted",
                   "n_generation_timeout", "n_generation_memory_limit", "n_generation_error",
                   "n_exact", "n_bounded", "n_unknown", "coverage_exact", "coverage_exact_of_requested",
                   "n_timeout", "n_state_limit", "n_memory_limit", "n_skipped_budget",
                   "timeout_fraction_of_accepted", "skipped_fraction_of_accepted")
CAPTURE_GRID_FIELDS = (*CAPTURE_KEYS, "n_samples", "n_graphs", "n_paired_finite", "mean_delta", "median_delta",
                       "mean_delta_ci_low", "mean_delta_ci_high", "confidence_level", "bootstrap_repeats",
                       "fraction_equal", "fraction_lazy_longer", "fraction_lazy_shorter")
FORMAL_FIELDS = (
    "verification_id", "run_id", "graph_id", "mode", "k", "cop_policy_id", "placement_policy_id", "placement_scope", "design",
    "initial_cops_json", "status", "guaranteed_win", "worst_capture_cop_turns", "optimal_comparable_turns",
    "formal_time_gap", "formal_time_ratio", "end_to_end_optimal_turns", "end_to_end_gap", "end_to_end_ratio",
    "robber_policy_id", "turn_limit", "n_matched_simulations", "empirical_capture_fraction",
)
STRUCTURE_KEYS = (*CAPTURE_KEYS, "n_vertices", "diameter", "density_bin")
STRUCTURE_FIELDS = (*STRUCTURE_KEYS, "n_samples", "n_graphs", "n_paired_finite", "mean_delta_cop_turns",
                    "median_delta_cop_turns")
POLICY_NUMBER_FIELDS = ("run_id", "graph_id", "mode", "cop_policy_id", "policy_params_hash", "k_H", "k_H_lb",
                        "k_H_ub", "k_H_status", "c_mode", "heuristic_cop_ratio")
SOLVER_KEYS = (*GRID, "mode", "k", "objective", "solver_id", "solver_version", "status")
SOLVER_FIELDS = (*SOLVER_KEYS, "n_tasks", "n_samples", "wall_s_median", "cpu_s_median", "peak_rss_bytes_median")
BENCHMARK_FIELDS = ("run_id", "graph_id", "n_vertices", "k", "reference_status", "sequential_status", "is_k_copwin",
                    "reference_wall_s", "sequential_wall_s", "reference_cpu_s", "sequential_cpu_s",
                    "reference_peak_rss_bytes", "sequential_peak_rss_bytes", "wall_speedup")
PAIR_KEYS = ("run_id", "graph_id", "sample_id", "pair_id", "k", "cop_policy_id", "robber_policy_id",
             "placement_policy_id", "design", "turn_limit")
PAIR_FIELDS = (*PAIR_KEYS, "ordinary_outcome", "lazy_outcome", "ordinary_turns", "lazy_turns", "delta_turns")


def _coverage(samples, exact, plan=(), tasks=()):
    flags = defaultdict(set)
    for row in exact:
        flags[row["graph_id"], row["mode"]].add(row["status"])
    task_status = {row["task_id"]: row["status"] for row in tasks}
    generation_status = {row["sample_id"]: task_status.get(row["task_id"], "pending") for row in plan}
    materialized = {row["sample_id"] for row in samples}
    requests = [*samples, *(dict(row, sample_status=None) for row in plan if row["sample_id"] not in materialized)]
    result = []
    for key, rows in group_rows(requests, GRID).items():
        accepted = [row for row in rows if row["sample_status"] == "accepted"]
        generation = Counter(generation_status.get(row["sample_id"], "completed")
                             for row in rows if row["sample_status"] != "accepted")
        for mode, label in (("ordinary", "c"), ("lazy", "c_L")):
            statuses = Counter(row.get(f"{label}_status") or "unknown" for row in accepted)
            affected = Counter(flag for row in accepted for flag in flags[row["graph_id"], mode])
            count = len(accepted)
            result.append(dict(
                zip(GRID, key), mode=mode, n_requested_samples=len(rows), n_accepted=count,
                n_generation_failed=generation["completed"], n_generation_skipped_budget=generation["skipped_budget"],
                n_generation_pending=generation["pending"] + generation["running"],
                n_generation_interrupted=generation["interrupted"], n_generation_timeout=generation["timeout"],
                n_generation_memory_limit=generation["memory_limit"], n_generation_error=generation["error"],
                n_exact=statuses["exact"], n_bounded=statuses["bounded"],
                n_unknown=statuses["unknown"], coverage_exact=statuses["exact"] / count if count else None,
                coverage_exact_of_requested=statuses["exact"] / len(rows),
                n_timeout=affected["timeout"], n_state_limit=affected["state_limit"], n_memory_limit=affected["memory_limit"],
                n_skipped_budget=affected["skipped_budget"],
                timeout_fraction_of_accepted=affected["timeout"] / count if count else None,
                skipped_fraction_of_accepted=sum(bool(flags[row["graph_id"], mode] & {"skipped_budget", "state_limit", "memory_limit"})
                                                 for row in accepted) / count if count else None,
            ))
    return result


def _sample_comparisons(samples, comparisons):
    by_graph = group_rows(comparisons, ("graph_id",))
    for row in samples:
        for comparison in by_graph.get((row["graph_id"],), ()):
            yield dict(comparison, **{key: row[key] for key in GRID})


def _capture_by_grid(samples, comparisons):
    result = []
    for key, rows in group_rows(_sample_comparisons(samples, comparisons), CAPTURE_KEYS).items():
        selected = [row for row in rows if row["delta_cop_turns"] is not None]
        values = [row["delta_cop_turns"] for row in selected]
        by_graph = group_rows(selected, ("graph_id",))
        clusters = [(sum(row["delta_cop_turns"] for row in group), len(group))
                    for _, group in sorted(by_graph.items())]
        low, high = bootstrap_ratio(clusters, seed(0, "paired_time", key))
        total = len(values)
        result.append(dict(
            zip(CAPTURE_KEYS, key), n_samples=len(rows), n_graphs=len({row["graph_id"] for row in rows}),
            n_paired_finite=total, mean_delta=fmean(values) if total else None, median_delta=median(values) if total else None,
            mean_delta_ci_low=low, mean_delta_ci_high=high, confidence_level=CONFIDENCE_LEVEL if low is not None else None,
            bootstrap_repeats=BOOTSTRAP_REPEATS if low is not None else None,
            fraction_equal=values.count(0) / total if total else None,
            fraction_lazy_longer=sum(value > 0 for value in values) / total if total else None,
            fraction_lazy_shorter=sum(value < 0 for value in values) / total if total else None,
        ))
    return result


def _formal(verification, strategy, exact):
    fields = ("graph_id", "mode", "k", "cop_policy_id", "placement_policy_id", "initial_cops_json", "design")
    empirical = group_rows((row for row in strategy if row["outcome"] in GAME_OUTCOMES), fields)
    times = time_index(exact)
    result = []
    for row in verification:
        matched = empirical.get(tuple(row[key] for key in fields), []) if row["placement_scope"] == "fixed" else []
        time, optimum = row["worst_capture_cop_turns"], row["optimal_comparable_turns"]
        optimum_global = times.get((row["graph_id"], row["mode"], row["k"]), {}).get("capture_time_cop_turns")
        e2e = optimum_global if row["design"] == "end_to_end" else None
        base = {
            **{name: row[name] for name in FORMAL_FIELDS if name in row},
            "formal_time_gap": time - optimum if time is not None and optimum is not None else None,
            "formal_time_ratio": time / optimum if time is not None and optimum else None,
            "end_to_end_optimal_turns": e2e,
            "end_to_end_gap": time - e2e if time is not None and e2e is not None else None,
            "end_to_end_ratio": time / e2e if time is not None and e2e else None,
        }
        by_opponent = group_rows(matched, ("robber_policy_id", "turn_limit"))
        for (robber, horizon), episodes in by_opponent.items() or [((None, None), [])]:
            result.append(dict(
                base, robber_policy_id=robber, turn_limit=horizon, n_matched_simulations=len(episodes),
                empirical_capture_fraction=fmean(ep["outcome"] == "captured" for ep in episodes) if episodes else None,
            ))
    return result


def _capture_by_structure(samples, comparisons):
    rows = []
    for row in _sample_comparisons(samples, comparisons):
        density_bin = min(9, int(row["density"] * 10))
        rows.append(dict(row, density_bin=f"{density_bin / 10:.1f}-{(density_bin + 1) / 10:.1f}"))
    output = []
    for key, group in group_rows(rows, STRUCTURE_KEYS).items():
        graphs = {row["graph_id"]: row for row in group}
        deltas = [row["delta_cop_turns"] for row in graphs.values() if row["delta_cop_turns"] is not None]
        output.append(dict(zip(STRUCTURE_KEYS, key), n_samples=len(group), n_graphs=len(graphs), n_paired_finite=len(deltas),
                           mean_delta_cop_turns=fmean(deltas) if deltas else None,
                           median_delta_cop_turns=median(deltas) if deltas else None))
    return output


def _policy_numbers(verification, graphs):
    labels = unique(graphs, "graph_id")
    fields = ("run_id", "graph_id", "mode", "cop_policy_id", "policy_params_hash")
    results = []
    for key, rows in group_rows(verification, fields).items():
        graph = labels[key[1],]
        label = "c" if key[2] == "ordinary" else "c_L"
        lower = graph[f"{label}_lb"] or 1
        known_losing = {row["k"] for row in rows if row["placement_scope"] == "all"
                        and row["status"] == "completed" and row["guaranteed_win"] is False}
        while lower in known_losing:
            lower += 1
        upper = min((row["k"] for row in rows if row["guaranteed_win"]), default=None)
        exhaustive_win = any(row["placement_scope"] == "all" and row["k"] == upper and row["guaranteed_win"] for row in rows)
        exact = upper if upper == lower and exhaustive_win else None
        true_c = graph[label]
        results.append(dict(zip(fields, key), k_H=exact, k_H_lb=lower, k_H_ub=upper, c_mode=true_c,
                            k_H_status="exact" if exact else "bounded" if upper or lower > 1 else "unknown",
                            heuristic_cop_ratio=exact / true_c if exact and true_c else None))
    return results


def _solver_usage(exact, samples):
    sample_groups = group_rows(samples, ("graph_id",))
    joined = [{**task, **{key: row[key] for key in (*GRID, "sample_id")}} for task in exact
              for row in sample_groups.get((task["graph_id"],), ())]
    output = []
    for key, rows in group_rows(joined, SOLVER_KEYS).items():
        tasks = {row["task_id"]: row for row in rows}

        def middle(field):
            values = [row[field] for row in tasks.values() if row[field] is not None]
            return median(values) if values else None

        output.append(dict(zip(SOLVER_KEYS, key), n_tasks=len(tasks), n_samples=len({row["sample_id"] for row in rows}),
                           wall_s_median=middle("wall_s"), cpu_s_median=middle("cpu_s"),
                           peak_rss_bytes_median=middle("peak_rss_bytes")))
    return output


def _backend_benchmark(exact, graphs):
    sizes = {row["graph_id"]: row["n_vertices"] for row in graphs}
    filtered = [row for row in exact if row["objective"] == "win" and row["mode"] == "ordinary"
                and row["solver_id"] in {"reference", "sequential_win"}]
    output = []
    for (run_id, graph_id, k), rows in group_rows(filtered, ("run_id", "graph_id", "k")).items():
        solvers = {row["solver_id"]: row for row in rows}
        if set(solvers) != {"reference", "sequential_win"}:
            continue
        a, b = solvers["reference"], solvers["sequential_win"]
        if a["status"] == b["status"] == "completed" and a["is_k_copwin"] != b["is_k_copwin"]:
            raise ValueError(f"Exact backends disagree on {graph_id}, k={k}")
        row = dict(run_id=run_id, graph_id=graph_id, n_vertices=sizes[graph_id], k=k,
                   is_k_copwin=a["is_k_copwin"] if a["status"] == b["status"] == "completed" else None,
                   wall_speedup=a["wall_s"] / b["wall_s"] if a["wall_s"] is not None and b["wall_s"] else None)
        for prefix, task in (("reference", a), ("sequential", b)):
            row.update({f"{prefix}_{name}": task[name] for name in ("status", "wall_s", "cpu_s", "peak_rss_bytes")})
        output.append(row)
    return output


def _episode_pairs(strategy):
    output = []
    for key, rows in group_rows((row for row in strategy if row["pair_id"]), PAIR_KEYS).items():
        modes = unique(rows, "mode")
        if ("ordinary",) not in modes or ("lazy",) not in modes:
            continue
        ordinary, lazy = modes["ordinary",], modes["lazy",]
        if ordinary["outcome"] not in GAME_OUTCOMES or lazy["outcome"] not in GAME_OUTCOMES:
            continue
        a, b = ordinary["capture_time_cop_turns"], lazy["capture_time_cop_turns"]
        output.append(dict(zip(PAIR_KEYS, key), ordinary_outcome=ordinary["outcome"], lazy_outcome=lazy["outcome"],
                           ordinary_turns=a, lazy_turns=b, delta_turns=b - a if a is not None and b is not None else None))
    return output


def analyze(data_directory, output):
    data_directory = Path(data_directory)
    output = Path(output)
    graph_data = load_table(data_directory, "graph_dataset", GRAPH_FIELDS)
    sample_data = load_table(data_directory, "sample_dataset", SAMPLE_FIELDS)
    strategy = load_table(data_directory, "strategy_dataset", STRATEGY_DATA_FIELDS)
    compare = load_table(data_directory, "capture_comparison", CAPTURE_FIELDS)
    plan = load_table(data_directory, "generation_plan") if (data_directory / "generation_plan.csv").exists() else []
    tasks = load_table(data_directory, "tasks") if plan else []
    verify = load_table(data_directory, "policy_verification")
    exact = load_table(data_directory, "exact_results")
    coverage = _coverage(sample_data, exact, plan, tasks)
    capture = _capture_by_grid(sample_data, compare)
    formal = _formal(verify, strategy, exact)
    usage = _solver_usage(exact, sample_data)
    benchmark = _backend_benchmark(exact, graph_data)
    strategy_summary = summarize_strategies(strategy)
    pairs = _episode_pairs(strategy)
    tables = {
        "label_coverage": (COVERAGE_FIELDS, coverage), "capture_by_grid": (CAPTURE_GRID_FIELDS, capture),
        "capture_by_structure": (STRUCTURE_FIELDS, _capture_by_structure(sample_data, compare)),
        "formal_strategy": (FORMAL_FIELDS, formal), "heuristic_cop_numbers": (POLICY_NUMBER_FIELDS, _policy_numbers(verify, graph_data)),
        "solver_usage": (SOLVER_FIELDS, usage), "solver_backend_comparison": (BENCHMARK_FIELDS, benchmark),
        "paired_episodes": (PAIR_FIELDS, pairs), "strategy_summary": (STRATEGY_FIELDS, strategy_summary),
    }
    for name, (fields, rows) in tables.items():
        write_rows(output / f"{name}.csv", fields, rows)
    plot_report(output, graph_data, coverage, compare, capture, strategy_summary, exact)
    outcomes = Counter(row["outcome"] for row in strategy)
    outcome_summary = ", ".join(f"`{key}` — {value}" for key, value in sorted(outcomes.items()))
    completed = sum(row["status"] == "completed" for row in exact)
    exact_labels = sum(row["c_L"] is not None for row in graph_data)
    finite_pairs = Counter(row["comparison_type"] for row in compare if row["delta_cop_turns"] is not None)
    report = [
        "# Анализ эксперимента", "",
        f"Уникальных графов **{len(graph_data)}**, строк результатов генерации и импорта "
        f"**{len(sample_data)}**, точных меток ленивого копового числа **{exact_labels}**.",
        f"Завершено **{completed}** из **{len(exact)}** задач точного решения и доминирования.",
        f"Зарегистрировано **{len(strategy)}** эпизодов."
        + (f" Исходы — {outcome_summary}." if outcome_summary else ""),
        f"Лимит перебора ходов прервал **{sum(row['n_joint_move_limits'] for row in strategy_summary)}** эпизодов. "
        f"Игровые исходы в обоих режимах доступны для **{len(pairs)}** пар. [Парные эпизоды](paired_episodes.csv)",
        f"Пар с конечными точными временами при одинаковом k **{finite_pairs['same_k']}**, "
        f"при минимальных k **{finite_pairs['minimum_k']}**.", "",
        "Покрытие и ограничения по сетке приведены в [label_coverage.csv](label_coverage.csv). "
        "Статистика времени опирается на подвыборку графов с доступными точными результатами.",
        "Доля поимок использует исходы игры с указанным горизонтом. Технические ошибки вынесены в отдельный счётчик. "
        "Доказанные циклы видны отдельно и дают время до горизонта при расчёте ограниченного среднего.",
        "Графики сопровождаются таблицами [capture_by_grid.csv](capture_by_grid.csv), "
        "[strategy_summary.csv](strategy_summary.csv) и [solver_usage.csv](solver_usage.csv).", "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    return {name: len(rows) for name, (_, rows) in tables.items()}
