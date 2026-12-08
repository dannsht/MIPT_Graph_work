"""Combine the running campaign's unique pool with every verified historical group."""

import json
from collections import Counter

import networkx as nx

from copsrobbers.datasets.writer import write_rows
from copsrobbers.graphs.storage import graph_id, wl_hash
from copsrobbers.identity import digest

from inventory import FIELDS, PRIOR, ROOT, read, signature


def main():
    active = read(ROOT / "inventory.csv")
    history = read(PRIOR / "graphs.csv")
    cohorts = {row["graph_id"]: row for row in read(PRIOR / "cohorts.csv")}
    samples = {row["graph_id"]: row for row in read(PRIOR / "graph_samples.csv")}
    old_signatures = {signature(row) for row in history}
    new = [row for row in active if row["source"] == "campaign-20261208"]
    new_signatures = {signature(row) for row in new}
    if len(new_signatures) != len(new) or new_signatures.intersection(old_signatures):
        raise ValueError("A new graph was not distinct from the inventory")
    prior = {}
    for row in sorted(history, key=lambda row: row["graph_id"]):
        key = row["graph_id"]
        group = cohorts[key]["group_id"]
        if group in prior:
            continue
        sample = samples[key]
        prior[group] = {field: row[field] for field in FIELDS if field in row} | dict(
            source="study-20261207", isomorphism_group=group,
            **{field: sample[field] for field in (
                "graph_family", "p_requested", "alpha_requested", "master_seed", "graph_seed",
                "condition_on_connected",
            )}, generation_attempts=sample["attempt_count"], replicate=sample["replicate_id"],
        )
    representatives = {}
    for row in new:
        representatives.setdefault(row["cell_id"], row)
        row["isomorphism_group"] = digest("campaign_wl_group", signature(row))
    for row in representatives.values():
        graph = nx.from_graph6_bytes(row["graph6"].encode("ascii"))
        if not nx.is_connected(graph) or graph_id(graph) != row["graph_id"] or wl_hash(graph) != row["wl_hash"]:
            raise ValueError(f"Invalid topology encoding for {row['cell_id']}")
    combined = [*prior.values(), *new]
    assert len({row["graph_id"] for row in combined}) == len(combined)
    assert len({row["isomorphism_group"] for row in combined}) == len(combined)
    write_rows(ROOT / "complete_inventory.csv", (*FIELDS, "isomorphism_group"), combined)
    summary = dict(complete_unique_graphs=len(combined), verified_historical_groups=len(prior),
                   added_unique_graphs=len(new), working_inventory=len(active),
                   same_wl_historical_groups_restored=len(combined)-len(active),
                   generation_cells=len(representatives),
                   n_min=min(int(row["n_vertices"]) for row in combined),
                   n_max=max(int(row["n_vertices"]) for row in combined),
                   graphs_by_n=dict(sorted(Counter(int(row["n_vertices"]) for row in combined).items())))
    (ROOT / "inventory_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "graphs_by_n"}), flush=True)


if __name__ == "__main__":
    main()
