"""Build reproducible study inputs from existing experiment exports."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.validate import load_table
from copsrobbers.datasets.writer import write_rows
from copsrobbers.graphs.storage import read_graph_tables
from copsrobbers.identity import seed
from copsrobbers.ml.split import graph_groups


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
SEED = 2026120701
REFERENCE = {"singleton", "complete", "path", "tree", "star", "cycle", "petersen",
             "rook", "queen", "cylinder", "hypercube"}
SOURCES = ("runs/collection-4k", "runs/collection-scale")
TABLES = (
    "graphs", "edges", "graph_samples", "graph_dataset", "graph_labels", "exact_results", "episodes",
    "capture_comparison", "features", "features_basic", "features_structural", "features_expansion",
    "features_expansion_cover", "features_coverage", "features_coverage_k", "features_coverage_vertices",
    "features_expensive", "node_features", "feature_runtime",
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return tuple(reader.fieldnames), list(reader)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def classification(sample, source):
    if "rare" in source:
        return "rare_enrichment"
    family = sample["graph_family"]
    if family in REFERENCE:
        return "reference"
    if family == "random_regular" and source == "runs/collection-4k":
        return "rare_enrichment"
    return "natural_er" if family == "erdos_renyi" else "natural_other"


def assert_labels(rows):
    complete = 0
    for row in rows:
        values = [(int(row[key + "_lb"]), int(row[key + "_ub"])) for key in ("c", "c_L", "gamma")]
        assert all(lo <= hi for lo, hi in values)
        for field in ("c", "c_L", "gamma"):
            if row[field + "_status"] == "exact":
                assert int(row[field]) == int(row[field + "_lb"]) == int(row[field + "_ub"])
        if all(row[k + "_status"] == "exact" for k in ("c", "c_L", "gamma")):
            assert 1 <= int(row["c"]) <= int(row["c_L"]) <= int(row["gamma"])
            complete += 1
    return complete


def baseline():
    out = ROOT / "baseline"
    if out.exists():
        print((out / "manifest.json").read_text(encoding="utf-8"))
        return
    src = [REPO / name / "data" for name in SOURCES]
    from copsrobbers.experiments.config import load_yaml

    configurations = [load_yaml(path / "config.yaml") for path in src]
    assert configurations[0]["features"] == configurations[1]["features"]
    ids_by_source = []
    for source in src:
        ids = [row["graph_id"] for row in read(source / "graphs.csv")[1]]
        assert len(set(ids)) == len(ids)
        ids_by_source.append(set(ids))
    assert ids_by_source[0].isdisjoint(ids_by_source[1])
    graph_count = sum(map(len, ids_by_source))
    with TemporaryDirectory(prefix=".baseline-", dir=ROOT) as temp:
        pending = Path(temp) / "baseline"
        pending.mkdir()
        hashes = {}
        for table in TABLES:
            input_paths = [path / f"{table}.csv" for path in src]
            input_paths = [path for path in input_paths if path.exists()]
            if not input_paths:
                continue
            with (pending / f"{table}.csv").open("x", encoding="utf-8", newline="") as dest:
                writer = None
                header = None
                for path in input_paths:
                    hashes[path.relative_to(REPO).as_posix()] = file_hash(path)
                    with path.open(encoding="utf-8-sig", newline="") as inp:
                        reader = csv.DictReader(inp)
                        if writer is None:
                            header = reader.fieldnames
                            writer = csv.DictWriter(dest, header)
                            writer.writeheader()
                        elif reader.fieldnames != header:
                            raise ValueError(f"Different table schema in {path}")
                        writer.writerows(reader)
        labels = read(pending / "graph_labels.csv")[1]
        complete = assert_labels(labels)
        graph_rows = load_table(pending, "graphs")
        networks = {key: graph for key, graph in read_graph_tables(pending) if len(graph) <= 32}
        groups = graph_groups(graph_rows, networks, 32)
        cohorts = []
        for name, path in zip(SOURCES, src):
            for sample in read(path / "graph_samples.csv")[1]:
                key = sample["graph_id"]
                cohorts.append(dict(graph_id=key, source=name, cohort=classification(sample, name),
                                    graph_family=sample["graph_family"], n=int(sample["n_requested"]),
                                    p=sample["p_requested"], alpha=sample["alpha_requested"], group_id=groups[key]))
        write_rows(pending / "cohorts.csv", tuple(cohorts[0]), cohorts)
        label_by_graph = {r["graph_id"]: r for r in labels}
        distribution = Counter()
        for row in cohorts:
            label = label_by_graph[row["graph_id"]]
            for key in ("c", "c_L", "gamma"):
                distribution[row["cohort"], key, label[key + "_status"], label[key]] += 1
        columns = ("cohort", "target", "status", "value", "count")
        write_rows(pending / "class_distribution.csv", columns, (dict(zip(columns, (*k, v))) for k, v in sorted(distribution.items())))
        import shutil

        shutil.copyfile(src[0] / "config.yaml", pending / "config.yaml")
        manifest = dict(sources=SOURCES, input_sha256=hashes, graphs=graph_count, complete_labels=complete,
                        split_groups=len(set(groups.values())),
                        group_method="exact isomorphism through n=32, conservative WL buckets above",
                        cohorts=dict(Counter(r["cohort"] for r in cohorts)))
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.rename(out)
    print(json.dumps({k: v for k, v in manifest.items() if k != "input_sha256"}))


def bundle(source, ids, output):
    output.mkdir(parents=True, exist_ok=True)
    for table in ("graphs", "edges"):
        fields, records = read(source / f"{table}.csv")
        assert fields == FIELDS[table]
        write_rows(output / f"{table}.csv", fields, (r for r in records if r["graph_id"] in ids))


def panel(size, output):
    rows = read(ROOT / "baseline" / "cohorts.csv")[1]
    candidates = defaultdict(list)
    for row in rows:
        n = int(row["n"])
        if n <= 22 and n >= 10 and row["cohort"] in {"natural_er", "natural_other", "rare_enrichment", "reference"}:
            p = float(row["p"] or -1)
            category = f"p{min(int(p*5), 4)}" if p >= 0 else row["graph_family"]
            candidates[(row["cohort"], n, category)].append(row)
    buckets = [
        sorted(items, key=lambda row: seed(SEED, "panel", row["graph_id"]))
        for _, items in sorted(candidates.items(), key=lambda item: seed(SEED, item[0]))
    ]
    used = set()
    chosen = []
    for i in range(max(map(len, buckets))):
        for bucket in buckets:
            if i < len(bucket) and bucket[i]["group_id"] not in used:
                group = bucket[i]["group_id"]
                used.add(group)
                chosen.append(bucket[i])
                if len(chosen) == size:
                    break
        if len(chosen) == size:
            break
    assert len(chosen) == size
    bundle(ROOT / "baseline", {r["graph_id"] for r in chosen}, output)
    write_rows(output / "cohorts.csv", tuple(chosen[0]), chosen)
    print("panel", size, Counter(r["cohort"] for r in chosen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=int)
    parser.add_argument("--output", type=Path)
    cli = parser.parse_args()
    if cli.panel:
        panel(cli.panel, cli.output)
    else:
        baseline()
