"""Extend existing proofs for missing exact labels using the stock checkpointed solvers."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from copsrobbers.datasets.export import export, flat_tables
from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.validate import load_table
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.checkpoint import writer_lock
from copsrobbers.experiments.runner import code_hash, open_run
from copsrobbers.solvers.bounds import label_for

from corpus import bundle, file_hash


DRIVER = Path(__file__).resolve()
STUDY = DRIVER.parent
ROOT = STUDY / "exact-missing"
RUN = ROOT / "run"
SOURCES = ("dataset", "exact-deep/run/data")
TARGETS = ("c", "c_L", "gamma", "capture_ordinary_min_k", "capture_lazy_min_k")
MODES = (("ordinary", "c", "capture_ordinary_min_k"), ("lazy", "c_L", "capture_lazy_min_k"))
SNAPSHOT = "7c0fbab324799573d495d5e5437e78df6c9800d3890995cecd1650ce929e8d18"


def json_file(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def proof_index(rows):
    result = defaultdict(list)
    wins, times = {}, {}
    for row in rows:
        key = row["graph_id"]
        result[key].append(row)
        if row["status"] != "completed" or row["mode"] == "none":
            continue
        game = (key, row["mode"], row["k"])
        if wins.setdefault(game, row["is_k_copwin"]) != row["is_k_copwin"]:
            raise ValueError(f"Conflicting proofs for {game}")
        if row["objective"] == "capture_time":
            time = row["capture_time_cop_turns"]
            if times.setdefault(game, time) != time:
                raise ValueError(f"Conflicting exact capture times for {game}")
    return result


def prepare():
    if (ROOT / "preparation.json").exists():
        raise FileExistsError("The exact-label queue has already been prepared")
    sources = {}
    completed = []
    for relative in SOURCES:
        directory = STUDY / relative
        rows = [r for r in load_table(directory, "exact_results") if r["status"] == "completed"]
        completed.extend(rows)
        sources[relative] = {
            "exact_results_sha256": file_hash(directory / "exact_results.csv"),
            "completed_proofs": len(rows),
            "run_ids": sorted({r["run_id"] for r in rows}),
        }
    indexed = proof_index(completed)
    baseline, selected = {}, []
    for graph in load_table(STUDY / "dataset", "graphs"):
        key, n = graph["graph_id"], graph["n_vertices"]
        label = label_for("historical", key, n, indexed[key])
        missing = [field for field in TARGETS if label[field] is None]
        if missing:
            baseline[key] = label
            selected.append(dict(graph_id=key, n_vertices=n, density=graph["density"],
                                 **{f"missing_{field}": field in missing for field in TARGETS}))
    if not selected:
        raise ValueError("Every graph has all requested exact values")
    bundle(STUDY / "dataset", set(baseline), ROOT / "input")
    queue = ROOT / "queue.csv"
    archive = ROOT / "historical_proofs.csv"
    write_rows(queue, tuple(selected[0]), selected)
    write_rows(archive, FIELDS["exact_results"], (row for row in completed if row["graph_id"] in baseline))
    write_rows(ROOT / "before.csv", FIELDS["graph_labels"], baseline.values())
    manifest = dict(graphs=len(selected), by_n=dict(Counter(row["n_vertices"] for row in selected)),
                    missing={field: sum(row[f"missing_{field}"] for row in selected) for field in TARGETS},
                    sources=sources, queue_sha256=file_hash(queue), historical_proofs_sha256=file_hash(archive),
                    code_sha256=code_hash(), driver_sha256=file_hash(DRIVER))
    json_file(ROOT / "preparation.json", manifest)
    print(json.dumps({key: manifest[key] for key in ("graphs", "by_n", "missing")}), flush=True)


def combined(run, graphs, prior):
    new = run._exact_index()
    evidence = {key: prior[key] + new[key] for key in prior}
    labels = {key: label_for(run.id, key, graph["n_vertices"], evidence[key]) for key, graph in graphs.items()}
    return evidence, labels


def publish(run, graphs, prior, baseline, phase):
    evidence, labels = combined(run, graphs, prior)
    output = ROOT / "results"
    write_rows(output / "graph_labels.csv", FIELDS["graph_labels"], labels.values())
    gained = {field: sum(baseline[key][field] is None and row[field] is not None for key, row in labels.items())
              for field in TARGETS}
    for key, row in labels.items():
        if any(baseline[key][field] is not None and row[field] != baseline[key][field] for field in TARGETS):
            raise ValueError(f"An existing exact value changed for {key}")
    summary = dict(phase=phase, graphs=len(graphs), newly_resolved=gained,
                   fully_resolved=sum(all(row[field] is not None for field in TARGETS) for row in labels.values()),
                   budget_exhausted=run.budget_exhausted,
                   task_statuses=dict(Counter(row["status"] for row in run.store.rows("tasks") if row["task_type"] == "exact")))
    json_file(output / "progress.json", summary)
    print(json.dumps(summary), flush=True)
    return evidence, labels


def domination_jobs(run, graphs, evidence, labels):
    for key, graph in graphs.items():
        label = labels[key]
        if label["gamma"] is None:
            certificate = run._smallest_certificate(evidence[key])
            if not certificate:
                raise ValueError(f"Missing domination upper-bound certificate for {key}")
            yield run._exact_job(graph, "none", None, "domination", "domination_bitset",
                                 dominating=certificate, lower_bound=label["gamma_lb"])


def count_jobs(run, graphs, evidence, labels, mode, field, k):
    for key, graph in graphs.items():
        label = labels[key]
        if label[f"{field}_lb"] <= k < label[f"{field}_ub"] and k <= graph["n_vertices"]:
            certificate = run._smallest_certificate(evidence[key])
            objective = "win" if mode == "ordinary" else "capture_time"
            job = run._game_job(graph, mode, k, objective, certificate)
            if mode == "ordinary" and job.rejection is not None:
                job = run._game_job(graph, mode, k, "capture_time", certificate)
            yield job


def time_jobs(run, graphs, evidence, labels):
    for key, graph in graphs.items():
        label = labels[key]
        for mode, field, time in MODES:
            if label[field] is not None and label[time] is None:
                certificate = run._smallest_certificate(evidence[key])
                yield run._game_job(graph, mode, label[field], "capture_time", certificate)


def solve():
    archive = ROOT / "historical_proofs.csv"
    manifest = json.loads((ROOT / "preparation.json").read_text(encoding="utf-8"))
    if (manifest["historical_proofs_sha256"] != file_hash(archive)
            or manifest["queue_sha256"] != file_hash(ROOT / "queue.csv")
            or manifest["code_sha256"] != code_hash()
            or manifest["driver_sha256"] != file_hash(DRIVER)):
        raise ValueError("Queued input, solver snapshot or experiment driver changed")
    prior = proof_index(load_table(ROOT, "historical_proofs", FIELDS["exact_results"]))
    sizes = {row["graph_id"]: row["n_vertices"] for row in load_table(ROOT / "input", "graphs")}
    baseline = {key: label_for("historical", key, n, prior[key]) for key, n in sizes.items()}
    with open_run(RUN, ROOT / "profile.yaml", resume=True, steps=("solve",)) as run:
        graphs = {row["graph_id"]: row for row in sorted(run.store.rows("graphs"),
                   key=lambda row: (row["n_vertices"], row["density"], row["graph_id"]))}
        if graphs.keys() != baseline.keys():
            raise ValueError("The materialized graphs do not match the evidence queue")
        run.log.info("Starting targeted solve for %d graphs with unresolved labels", len(graphs))
        evidence, labels = publish(run, graphs, prior, baseline, "domination")
        run.execute(domination_jobs(run, graphs, evidence, labels))
        for k in range(1, run.cfg["exact"]["max_k"] + 1):
            for mode, field, _ in MODES:
                if run.budget_exhausted:
                    break
                phase = f"{mode}_k{k}"
                run.log.info("Starting targeted %s", phase)
                evidence, labels = publish(run, graphs, prior, baseline, phase)
                run.execute(count_jobs(run, graphs, evidence, labels, mode, field, k))
        if not run.budget_exhausted:
            run.log.info("Starting targeted minimum capture times")
            evidence, labels = publish(run, graphs, prior, baseline, "minimum_capture_times")
            run.execute(time_jobs(run, graphs, evidence, labels))
        evidence, labels = publish(run, graphs, prior, baseline, "budget_exhausted" if run.budget_exhausted else "finished")
        combined_data = dict(graphs=list(graphs.values()), features=[], graph_labels=list(labels.values()),
                             graph_samples=[], episodes=[], runs=[dict(run_id=run.id)],
                             exact_results=[row for proofs in evidence.values() for row in proofs])
        fields, pairs = flat_tables(combined_data)["capture_comparison"]
        write_rows(ROOT / "results" / "capture_comparison.csv", fields, pairs)
        run.log.info("Finished targeted solve")
    with writer_lock(RUN):
        export(RUN, RUN / "data")


if __name__ == "__main__":
    if code_hash() != SNAPSHOT:
        raise ValueError("Use the solver snapshot from the previous study")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "solve"))
    {"prepare": prepare, "solve": solve}[parser.parse_args().step]()
