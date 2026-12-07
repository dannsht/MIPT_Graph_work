"""Publish the union, source provenance and a label-blind expensive-feature ML cohort."""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory

from copsrobbers.datasets.validate import load_table
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.config import load_yaml
from copsrobbers.graphs.storage import read_graph_tables
from copsrobbers.identity import seed
from copsrobbers.ml.split import graph_groups
import yaml

from corpus import ROOT, SEED, TABLES, assert_labels, bundle, classification, file_hash, read


def ml_input():
    base = ROOT / "baseline"
    records = read(base / "cohorts.csv")[1]
    already = {r["graph_id"] for r in records if r["cohort"] != "natural_er"}
    strata = defaultdict(list)
    for r in records:
        if r["cohort"] == "natural_er":
            strata[r["source"], r["n"], r["p"], r["alpha"]].append(r["graph_id"])
    for group in strata.values():
        already.update(sorted(group, key=lambda g: seed(SEED, "expensive-feature-panel", g))[:6])
    output = ROOT / "features-input"
    bundle(base, already, output)
    write_rows(output / "cohorts.csv", tuple(records[0]), (r for r in records if r["graph_id"] in already))
    print("Selected", len(already), "before reading labels.")


def transfer(table, sources, output, accept):
    dest = output / f"{table}.csv"
    header = None
    with dest.open("x", encoding="utf-8", newline="") as stream:
        for name, directory in sources:
            path = directory / dest.name
            if not path.is_file():
                continue
            with path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                if header is None:
                    header = reader.fieldnames
                    writer = csv.DictWriter(stream, header)
                    writer.writeheader()
                if reader.fieldnames != header:
                    raise ValueError(f"{table} schema differs for {path}")
                writer.writerows(r for r in reader if accept(name, r))
    if header is None:
        dest.unlink()


def union():
    sources = {"baseline": ROOT / "baseline"}
    sources.update({f"study/{name}": ROOT / name / "data" for name in ("pilot", "natural", "rare", "scale")})
    base_cohorts = {r["graph_id"]: r for r in read(ROOT / "baseline" / "cohorts.csv")[1]}
    selected, cohorts, duplicates = {}, {}, []
    for name, directory in sources.items():
        sizes = {r["graph_id"]: int(r["n_vertices"]) for r in read(directory / "graphs.csv")[1]}
        for r in read(directory / "graph_samples.csv")[1]:
            key = r["graph_id"]
            if key not in sizes:
                continue
            if key in selected:
                duplicates.append(dict(graph_id=key, selected=selected[key], duplicate=name, sample_id=r["sample_id"]))
                continue
            selected[key] = name
            cohorts[key] = base_cohorts[key].copy() if name == "baseline" else {
                "graph_id": key, "source": name, "cohort": classification(r, name), "graph_family": (
                    "cubic_girth5" if name.endswith("/rare") else r["graph_family"]),
                "n": sizes[key], "p": r["p_requested"], "alpha": r["alpha_requested"],
            }
    output = ROOT / "dataset"
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".dataset-", dir=ROOT) as temp:
        pending = ROOT / temp / "dataset"
        pending.mkdir()
        for table in TABLES:
            transfer(table, sources.items(), pending, lambda name, row: selected.get(row["graph_id"]) == name)
        networks = {key: graph for key, graph in read_graph_tables(pending) if len(graph) <= 32}
        groups = graph_groups(load_table(pending, "graphs"), networks, 32)
        for key, row in cohorts.items():
            row["group_id"] = groups[key]
        columns = ("graph_id", "source", "cohort", "graph_family", "n", "p", "alpha", "group_id")
        write_rows(pending / "cohorts.csv", columns, cohorts.values())
        write_rows(pending / "duplicate_graph_ids.csv", ("graph_id", "selected", "duplicate", "sample_id"), duplicates)
        labels = read(pending / "graph_labels.csv")[1]
        complete = assert_labels(labels)
        manifest = {
            "graphs": len(cohorts), "groups": len(set(groups.values())), "complete_exact_counts": complete,
            "duplicate_sample_rows": len(duplicates), "cohorts": dict(Counter(r["cohort"] for r in cohorts.values())),
            "sources": {
                name: {"path": path.relative_to(ROOT).as_posix(), "file_sha256": {
                    item.name: file_hash(item) for item in path.iterdir()
                    if item.suffix in {".csv", ".yaml", ".json"}}}
                for name, path in sources.items()
            },
        }
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.rename(output)
    print({k: v for k, v in manifest.items() if k != "sources"})


def ml_cohort():
    dataset, extra = ROOT / "dataset", ROOT / "features-run" / "data"
    output = ROOT / "ml-expensive-data"
    selected = {r["graph_id"] for r in read(extra / "graphs.csv")[1]}
    cohorts = read(dataset / "cohorts.csv")[1]
    chosen = {r["graph_id"] for r in cohorts if r["graph_id"] in selected or
              r["source"] in {"study/pilot", "study/natural", "study/rare"}}
    sources = [("union", dataset)]
    with TemporaryDirectory(prefix=".expensive-", dir=ROOT) as temp:
        pending = ROOT / temp / "subset"
        pending.mkdir()
        for table in (*TABLES, "cohorts"):
            inputs = sources + [("supplement", extra)] if table in {"features_expensive", "feature_runtime"} else sources
            transfer(table, inputs, pending, lambda _name, row: row["graph_id"] in chosen)
        configuration = load_yaml(ROOT / "pilot" / "data" / "config.yaml")
        (pending / "config.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
        shutil.copyfile(ROOT / "features-run" / "data" / "provenance.json", pending / "expensive_provenance.json")
        pending.rename(output)
    print("Expensive-feature study cohort:", len(chosen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("feature-input", "union", "ml-cohort"))
    {"feature-input": ml_input, "union": union, "ml-cohort": ml_cohort}[parser.parse_args().step]()
