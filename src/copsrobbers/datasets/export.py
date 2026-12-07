"""Cardinality-checked flat research tables from a single run."""

import json
import shutil
from collections import defaultdict
from pathlib import Path

from copsrobbers.analysis.statistics import STRATEGY_FIELDS, summarize_strategies
from copsrobbers.datasets.schema import FIELDS, OPTIONAL_TABLES
from copsrobbers.datasets.validate import unique, validate
from copsrobbers.datasets.writer import write_rows

EXACT_EPISODE_FIELDS = ("exact_result_status", "optimal_cop_turns", "optimal_solver_id")
CAPTURE_FIELDS = tuple("""
    run_id graph_id comparison_type n_vertices n_edges density diameter k_ordinary k_lazy
    ordinary_status lazy_status ordinary_cop_turns lazy_cop_turns delta_cop_turns ratio_lazy_ordinary
    ordinary_solver_id lazy_solver_id
""".split())
GRAPH_FIELDS = tuple(dict.fromkeys((*FIELDS["graphs"], *FIELDS["features"], *FIELDS["graph_labels"])))
SAMPLE_FIELDS = tuple(dict.fromkeys((*FIELDS["graph_samples"], *GRAPH_FIELDS)))
STRATEGY_DATA_FIELDS = tuple(dict.fromkeys((*FIELDS["episodes"], *SAMPLE_FIELDS, *EXACT_EPISODE_FIELDS)))


def time_index(rows):
    """Prefer a completed proof over previous failed attempts for the same objective."""
    results = {}
    for row in rows:
        if row["objective"] != "capture_time":
            continue
        key = row["graph_id"], row["mode"], row["k"]
        previous = results.get(key)
        if previous is None or (row["status"] == "completed" and previous["status"] != "completed"):
            results[key] = row
    return results


def _comparison(meta, label, comparison, ordinary_k, lazy_k, times):
    key = meta["graph_id"]
    ordinary, lazy = times.get((key, "ordinary", ordinary_k), {}), times.get((key, "lazy", lazy_k), {})
    first, second = ordinary.get("capture_time_cop_turns"), lazy.get("capture_time_cop_turns")
    paired = first is not None and second is not None
    return dict(
        run_id=label["run_id"], graph_id=key, comparison_type=comparison,
        n_vertices=meta["n_vertices"], n_edges=meta["n_edges"], density=meta["density"], diameter=meta.get("diameter"),
        k_ordinary=ordinary_k, k_lazy=lazy_k,
        ordinary_status=ordinary.get("result_status") or ordinary.get("status") or "unknown",
        lazy_status=lazy.get("result_status") or lazy.get("status") or "unknown",
        ordinary_cop_turns=first, lazy_cop_turns=second,
        delta_cop_turns=second - first if paired else None,
        ratio_lazy_ordinary=second / first if paired and first else None,
        ordinary_solver_id=ordinary.get("solver_id"), lazy_solver_id=lazy.get("solver_id"),
    )


def flat_tables(data):
    # These indexes explicitly reject joins with several feature/label
    # versions for the same graph.
    features = unique(data["features"], "graph_id")
    labels = unique(data["graph_labels"], "graph_id")
    graphs = {
        row["graph_id"]: {**row, **{key: value for key, value in features.get((row["graph_id"],), {}).items()
                                  if value is not None}, **labels.get((row["graph_id"],), {})}
        for row in data["graphs"]
    }
    for row in graphs.values():
        row["run_id"] = data["runs"][0]["run_id"]
    samples = {
        row["sample_id"]: {**graphs.get(row["graph_id"], {}), **row}
        for row in data["graph_samples"]
    }
    times = time_index(data["exact_results"])
    strat = []
    for ep in data["episodes"]:
        time = times.get((ep["graph_id"], ep["mode"], ep["k"]), {})
        strat.append({**samples[ep["sample_id"]], **ep, "exact_result_status": time.get("result_status") or time.get("status"),
                      "optimal_cop_turns": time.get("capture_time_cop_turns"), "optimal_solver_id": time.get("solver_id")})
    common = defaultdict(lambda: defaultdict(set))
    for key, mode, k in times:
        common[key][mode].add(k)
    comparison = []
    for key, meta in graphs.items():
        label = labels.get((key,), meta)
        first, second = label.get("c"), label.get("c_L")
        if first is not None and second is not None:
            comparison.append(_comparison(meta, label, "minimum_k", first, second, times))
        for k in sorted(common[key]["ordinary"] & common[key]["lazy"]):
            comparison.append(_comparison(meta, label, "same_k", k, k, times))
    return dict(
        graph_dataset=(GRAPH_FIELDS, list(graphs.values())),
        sample_dataset=(SAMPLE_FIELDS, list(samples.values())),
        strategy_dataset=(STRATEGY_DATA_FIELDS, strat),
        strategy_summary=(STRATEGY_FIELDS, summarize_strategies(strat)),
        capture_comparison=(CAPTURE_FIELDS, comparison),
    )


def export(run_directory, output):
    run_directory, output = Path(run_directory).resolve(), Path(output).resolve()
    if output in {run_directory, run_directory / "csv"}:
        raise ValueError("Choose an export directory distinct from the run and its checkpoint CSV directory")
    data = validate(run_directory / "csv")
    run = data["runs"][0]
    provenance = output / "provenance.json"
    if provenance.exists() and json.loads(provenance.read_text(encoding="utf-8"))["run_id"] != run["run_id"]:
        raise ValueError("The export directory belongs to another run")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        if name in OPTIONAL_TABLES and not (run_directory / "csv" / f"{name}.csv").exists():
            continue
        write_rows(output / f"{name}.csv", FIELDS[name], rows)
    tables = flat_tables(data)
    for name, (fields, rows) in tables.items():
        write_rows(output / f"{name}.csv", fields, rows)
    for file in ("config.yaml", "environment.json"):
        shutil.copyfile(run_directory / file, output / file)
    provenance.write_text(json.dumps({key: run[key] for key in ("run_id", "schema_version", "git_commit",
                                                              "code_sha256", "config_sha256")}, indent=2),
                          encoding="utf-8")
    return {name: len(rows) for name, (_, rows) in tables.items()}
