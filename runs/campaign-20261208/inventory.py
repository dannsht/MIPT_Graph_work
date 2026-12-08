"""Reproduce the connected ER grid and keep one graph per invariant signature."""

import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from copsrobbers.datasets.writer import write_rows
from copsrobbers.graphs.generate import generate_sample
from copsrobbers.graphs.storage import identify
from copsrobbers.identity import seed


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
PRIOR = REPO / "runs" / "study-20261207" / "dataset"
FIELDS = (
    "graph_id", "n_vertices", "n_edges", "density", "wl_hash", "graph6", "source", "graph_family",
    "cell_id", "p_requested", "alpha_requested", "master_seed", "graph_seed", "replicate",
    "generation_attempts", "condition_on_connected",
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def signature(row):
    return int(row["n_vertices"]), int(row["n_edges"]), row["wl_hash"]


def original_graphs():
    samples = {row["graph_id"]: row for row in read(PRIOR / "graph_samples.csv")}
    unique = {}
    for row in read(PRIOR / "graphs.csv"):
        sample = samples[row["graph_id"]]
        graph = {field: row[field] for field in FIELDS if field in row}
        graph.update(source="study-20261207", **{field: sample[field] for field in (
            "graph_family", "p_requested", "alpha_requested", "master_seed", "graph_seed", "condition_on_connected",
        )}, generation_attempts=sample["attempt_count"], replicate=sample["replicate_id"])
        unique.setdefault(signature(row), graph)
    return unique


def grid(options, total):
    cells = []
    for n in options["sizes"] + options["sparse_sizes"]:
        fixed = options["probabilities"] if n in options["sizes"] else []
        strata = [(p, None) for p in fixed] + [(n ** (alpha - 1), alpha) for alpha in options["alphas"]]
        weight = next(weight for maximum, weight in options["order_weights"] if n <= maximum)
        for p, alpha in strata:
            cell_id = f"n{n}_{'p' if alpha is None else 'a'}{p if alpha is None else alpha:.2f}"
            cells.append(dict(cell_id=cell_id, n_vertices=n, p_requested=p, alpha_requested=alpha, weight=weight))
    minimum = options["minimum_per_cell"]
    extra = total - minimum * len(cells)
    if extra < 0:
        raise ValueError("The target is smaller than the grid minimum")
    weight_sum = sum(cell["weight"] for cell in cells)
    remainders = []
    for cell in cells:
        quotient, remainder = divmod(extra * cell["weight"], weight_sum)
        cell["quota"] = minimum + quotient
        remainders.append(remainder)
    remaining = total - sum(cell["quota"] for cell in cells)
    for index in sorted(range(len(cells)), key=lambda index: (-remainders[index], cells[index]["cell_id"]))[:remaining]:
        cells[index]["quota"] += 1
    return cells


def candidate_batch(job):
    cell, master, first, count, max_attempts = job
    batch = []
    n, p, alpha = (cell[field] for field in ("n_vertices", "p_requested", "alpha_requested"))
    spec = dict(family="erdos_renyi", n=n, p=p, alpha=alpha, condition_on_connected=True)
    # Each candidate has its own seed. A failed connectivity check cannot change future candidates.
    for index in range(first, first + count * 2 + 20):
        graph_seed = seed(master, "campaign_graph", (cell["cell_id"], index))
        graph, attempts = generate_sample(spec, graph_seed, max_attempts)
        if graph is None:
            continue
        meta = identify(graph, graph6_max_n=n)
        batch.append({field: meta[field] for field in FIELDS if field in meta} | dict(
            source="campaign-20261208", graph_family="erdos_renyi", cell_id=cell["cell_id"],
            p_requested=p, alpha_requested=alpha, master_seed=master, graph_seed=graph_seed,
            replicate=index, generation_attempts=attempts, condition_on_connected=True,
        ))
        if len(batch) == count:
            return batch, index + 1
    return batch, first + count * 2 + 20


def prepare(plan, workers, progress):
    target = ROOT / "inventory.csv"
    if target.exists():
        rows = read(target)
        if len(rows) != plan["target_unique_graphs"] or len({signature(row) for row in rows}) != len(rows):
            raise ValueError("The published inventory fails its uniqueness contract")
        return rows
    seen = original_graphs()
    initial = len(seen)
    options = plan["generation"]
    cells = grid(options, plan["target_unique_graphs"] - initial)
    accepted = defaultdict(int)
    rejected = Counter()
    next_replica = defaultdict(int)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for round_number in range(6):
            unfinished = [cell for cell in cells if accepted[cell["cell_id"]] < cell["quota"]]
            if not unfinished:
                break
            jobs = [
                (cell, plan["master_seed"], next_replica[cell["cell_id"]],
                 cell["quota"] - accepted[cell["cell_id"]] + 8, options["max_generation_attempts"])
                for cell in unfinished
            ]
            for index, (cell, result) in enumerate(zip(unfinished, pool.map(candidate_batch, jobs)), 1):
                group = cell["cell_id"]
                rows, next_replica[group] = result
                for row in rows:
                    if accepted[group] == cell["quota"]:
                        break
                    key = signature(row)
                    if key in seen:
                        rejected[group] += 1
                        continue
                    seen[key] = row
                    accepted[group] += 1
                if index % 20 == 0 or index == len(unfinished):
                    progress(phase="generate_unique", baseline_unique=initial, unique_graphs=len(seen),
                             cells_completed=sum(accepted[c["cell_id"]] == c["quota"] for c in cells),
                             grid_cells=len(cells), generation_round=round_number + 1)
    if len(seen) != plan["target_unique_graphs"]:
        raise ValueError(f"Only {len(seen)} graphs met the configured quotas")
    for cell in cells:
        cell.update(accepted=accepted[cell["cell_id"]], invariant_collisions=rejected[cell["cell_id"]])
    write_rows(ROOT / "grid.csv", tuple(cells[0]), cells)
    write_rows(target, FIELDS, seen.values())
    return read(target)
