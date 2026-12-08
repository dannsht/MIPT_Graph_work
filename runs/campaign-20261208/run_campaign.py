"""Run the 20k connected-graph campaign with one deadline and resumable shards."""

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
from pathlib import Path

import psutil
import yaml

from copsrobbers.datasets.export import export
from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.validate import load_table
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.checkpoint import writer_lock
from copsrobbers.experiments.runner import STAGES, code_hash, open_run
from copsrobbers.identity import seed
from copsrobbers.solvers.bounds import label_for
from copsrobbers.strategies.cops import COP_POLICIES
from copsrobbers.strategies.robbers import ROBBER_POLICIES

from inventory import PRIOR, REPO, ROOT, prepare, read


SNAPSHOT = "7c0fbab324799573d495d5e5437e78df6c9800d3890995cecd1650ce929e8d18"
COUNTS = ("c", "c_L", "gamma", "capture_ordinary_min_k", "capture_lazy_min_k")
GAME_OUTCOMES = {"captured", "proven_policy_cycle", "turn_limit"}
PLAN = ROOT / "plan.yaml"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc)


def chunks(rows, size):
    for offset in range(0, len(rows), size):
        yield rows[offset:offset + size]


def jobs(plan, graphs):
    strata = defaultdict(list)
    orders = defaultdict(list)
    for row in graphs:
        if row["source"] != "campaign-20261208":
            continue
        n = int(row["n_vertices"])
        maximum = next(bound for bound in (32, 72, 128, 256, 1000) if n <= bound)
        strata[row["cell_id"]].append(row)
        orders[maximum].append(row)
    panel_size = plan["panel_shard_size"]
    small = [rows[0] for rows in strata.values() if int(rows[0]["n_vertices"]) <= 12]
    if small:
        yield "oracles", "oracles", small
    panel = [rows[0] for rows in strata.values()]
    panel_shards = [(f"panel-00-{i:02}", "panel", rows)
                    for i, rows in enumerate(chunks(panel, panel_size))]
    collection_shards = []
    for maximum, rows in sorted(orders.items()):
        selected = sorted(rows, key=lambda row: seed(plan["master_seed"], "collection_order", row["graph_id"]))
        size = min(plan["collection_shard_size"], 60) if maximum >= 256 else plan["collection_shard_size"]
        collection_shards.extend((f"collect-{maximum:04}-{i:02}", "collection", part)
                                 for i, part in enumerate(chunks(selected, size)))
    for pair in zip_longest(panel_shards, collection_shards):
        yield from (job for job in pair if job is not None)
    # Continue with independent graphs per stratum as long as the campaign has time.
    for round_index in range(1, max(map(len, strata.values()))):
        panel = [rows[round_index] for rows in strata.values() if len(rows) > round_index]
        for i, rows in enumerate(chunks(panel, panel_size)):
            yield f"panel-{round_index:02}-{i:02}", "panel", rows


def make_profile(plan, workers, name, kind, rows):
    is_collection = kind == "collection"
    oracle = kind == "oracles"
    maximum = max(int(row["n_vertices"]) for row in rows)
    if is_collection:
        cops = ["greedy_distance", "safe_space", "matching_based_pursuit", "random_capture_first"]
        robbers = ["max_min_distance", "safe_random"]
        counts = [2]
    else:
        cops = sorted(COP_POLICIES if oracle else COP_POLICIES - {"optimal"})
        robbers = sorted(ROBBER_POLICIES if oracle else ROBBER_POLICIES - {
            "optimal_adversary", "fixed_policy_adversary",
        })
        counts = [1, 2] if oracle else [1, 2, 3]
    core = plan["simulation"]
    config = dict(
        master_seed=seed(plan["master_seed"], "shard", name),
        graphs=dict(imports=[{"path": f"../inputs/{name}.g6"}], graph6_max_n=1000,
                    memory_limit_bytes=1_073_741_824, timeout_s=150),
        features=dict(legacy=is_collection, node_features=is_collection and maximum <= 256,
                      groups=["basic", "structural", "expansion", "coverage", "expensive"] if is_collection else [],
                      expansion=dict(radii=[1, 2, 3, 4, 5], sample_size=32),
                      coverage=dict(k=[1, 2, 3, 4], pair_samples=96, pair_exact_max_n=24),
                      expensive=dict(exact_max_n=20, graphlet_max_n=20, cycle_max_n=24, timeout_s=4)),
        exact=dict(enabled=is_collection, max_k=3 if maximum <= 32 else 2 if maximum <= 72 else 1,
                   common_k=[2] if maximum <= 72 else [], timeout_s=8 if maximum <= 32 else 5,
                   max_states=1_500_000, memory_limit_bytes=536_870_912),
        verification=dict(enabled=False),
        simulation=dict(core, modes=["ordinary", "lazy"], cop_policies=cops, robber_policies=robbers,
                        k=counts, design=["paired"], repeats=1,
                        dynamics=dict(enabled=not is_collection, save_steps=False)),
        resources=dict(workers=workers, max_total_wall_s=plan["wall_budget_s"],
                       total_memory_limit_bytes=plan["worker_memory_bytes"], checkpoint_batch=2048),
    )
    return config


def materialize_job(plan, workers, name, kind, rows):
    inputs = ROOT / "inputs"
    profiles = ROOT / "profiles"
    inputs.mkdir(exist_ok=True)
    profiles.mkdir(exist_ok=True)
    graph6 = (("\n".join(row["graph6"] for row in rows)) + "\n").encode("ascii")
    config = make_profile(plan, workers, name, kind, rows)
    yaml_text = yaml.safe_dump(config, sort_keys=False)
    for path, content in ((inputs / f"{name}.g6", graph6), (profiles / f"{name}.yaml", yaml_text.encode("utf-8"))):
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Existing job input differs: {path}")
        if not path.exists():
            path.write_bytes(content)
    write_rows(inputs / f"{name}.csv", ("graph_id", "cell_id"),
               ({field: row[field] for field in ("graph_id", "cell_id")} for row in rows))
    return profiles / f"{name}.yaml"


def execute_job(plan, workers, name, kind, rows, deadline):
    profile = materialize_job(plan, workers, name, kind, rows)
    destination = ROOT / "jobs" / name
    marker = destination / "campaign_result.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))
    started = time.monotonic()
    existing = (destination / "environment.json").is_file()
    with open_run(destination, profile, resume=existing, steps=STAGES) as run:
        run.pool.deadline = min(run.pool.deadline, deadline)
        stages = ("generate", "features", "solve", "simulate") if kind == "collection" else ("generate", "simulate")
        run.perform(stages)
        data = run.store
        outcome_counts = Counter(row["outcome"] for row in data.rows("episodes"))
        timings = sum(row["capture_ordinary_min_k"] is not None and row["capture_lazy_min_k"] is not None
                      for row in data.rows("graph_labels"))
        labels = sum(all(row[field] is not None for field in COUNTS[:3]) for row in data.rows("graph_labels"))
        sampled = sum(1 for _ in data.rows("graphs"))
        result = dict(name=name, kind=kind, expected_graphs=len(rows), graphs=sampled,
                      labels_complete=labels, both_min_times=timings,
                      completed_episodes=sum(outcome_counts[key] for key in GAME_OUTCOMES),
                      attempted_episodes=sum(outcome_counts.values()), budget_exhausted=run.budget_exhausted,
                      outcome_counts=dict(outcome_counts), solve_and_simulate_wall_s=time.monotonic()-started)
        if sampled < len(rows) and not run.budget_exhausted:
            raise ValueError(f"Import produced {sampled} of {len(rows)} graphs for {name}")
    with writer_lock(destination):
        export(destination, destination / "data")
    if not result["budget_exhausted"]:
        write_json(marker, result)
    return result


def earlier_labels(inventory):
    previous = defaultdict(list)
    additions = (
        PRIOR, PRIOR.parent / "exact-deep" / "run" / "data", PRIOR.parent / "exact-missing" / "run" / "data",
    )
    ids = {row["graph_id"] for row in inventory if row["source"] != "campaign-20261208"}
    for source in additions:
        if (source / "exact_results.csv").is_file():
            for record in load_table(source, "exact_results"):
                if record["graph_id"] in ids and record["status"] == "completed":
                    previous[record["graph_id"]].append(record)
    return {row["graph_id"]: label_for("historical", row["graph_id"], int(row["n_vertices"]), previous[row["graph_id"]])
            for row in inventory if row["graph_id"] in ids}


def write_dataset(inventory, labels):
    fields = ("graph_id", "n_vertices", "n_edges", "density", "wl_hash", "source", "graph_family",
              "cell_id", "p_requested", "alpha_requested", "graph_seed")
    written = ("run_id", *[field for field in FIELDS["graph_labels"] if field not in ("run_id", "graph_id")])
    output = (
        {field: row[field] for field in fields} | {field: labels.get(row["graph_id"], {}).get(field) for field in written}
        for row in inventory
    )
    write_rows(ROOT / "dataset.csv", (*fields, *written), output)


def run_campaign():
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    output = ROOT / "progress.json"
    fingerprint = dict(code_sha256=code_hash(), plan_sha256=sha(PLAN),
                       inventory_driver_sha256=sha(ROOT / "inventory.py"),
                       campaign_driver_sha256=sha(Path(__file__)))
    with writer_lock(ROOT):
        if output.is_file():
            status = json.loads(output.read_text(encoding="utf-8"))
            if status["fingerprints"] != fingerprint:
                raise ValueError("The campaign source or plan changed")
            expires = datetime.fromisoformat(status["deadline_utc"])
        else:
            started = utc()
            expires = started + timedelta(seconds=plan["wall_budget_s"])
            status = dict(started_utc=started.isoformat(), deadline_utc=expires.isoformat(), fingerprints=fingerprint)
        deadline = time.monotonic() + (expires - utc()).total_seconds()
        workers = min(plan["workers"], len(psutil.Process().cpu_affinity()))
        if time.monotonic() >= deadline:
            raise ValueError("The campaign time budget has expired")

        def update(**values):
            status.update(values, workers=workers, updated_utc=utc().isoformat(),
                          remaining_s=max(0, round(deadline-time.monotonic())))
            write_json(output, status)
            print(json.dumps({key: value for key, value in status.items() if key != "fingerprints"}), flush=True)

        update(phase="generate_unique")
        inventory = prepare(plan, workers, update)
        labels = earlier_labels(inventory)
        history = len(labels)
        write_dataset(inventory, labels)
        update(phase="dataset_ready", unique_graphs=len(inventory), baseline_unique=history,
               added_unique=len(inventory)-history, grid_cells=len(read(ROOT / "grid.csv")))
        reports = []
        completed_episodes = 0
        total_attempts = 0
        stop = "queue_finished"
        for name, kind, rows in jobs(plan, inventory):
            if time.monotonic() >= deadline:
                stop = "budget_exhausted"
                break
            if shutil.disk_usage(REPO).free < plan["disk_reserve_gib"] * 2**30:
                stop = "disk_reserve"
                break
            update(phase=kind, active_job=name, published_shards=len(reports),
                   exact_label_rows=len(labels), completed_episodes=completed_episodes,
                   attempted_episodes=total_attempts)
            result = execute_job(plan, workers, name, kind, rows, deadline)
            reports.append({key: value for key, value in result.items() if key != "outcome_counts"})
            write_rows(ROOT / "shard_summary.csv", tuple(reports[0]), reports)
            completed_episodes += result["completed_episodes"]
            total_attempts += result["attempted_episodes"]
            if kind == "collection":
                for row in load_table(ROOT / "jobs" / name / "data", "graph_labels"):
                    labels[row["graph_id"]] = row
                write_dataset(inventory, labels)
            if result["budget_exhausted"]:
                stop = "budget_exhausted"
                break
        update(phase=stop, active_job=None, published_shards=len(reports),
               exact_label_rows=len(labels), completed_episodes=completed_episodes, attempted_episodes=total_attempts,
               all_three_proven=sum(all(row.get(field) is not None for field in COUNTS[:3]) for row in labels.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if code_hash() != SNAPSHOT:
        raise ValueError("Use the solver snapshot from the previous study")
    run_campaign()
