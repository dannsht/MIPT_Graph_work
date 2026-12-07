"""Reproduce the label-blind cubic graph enrichment and its acceptance log."""

import csv
from collections import defaultdict

import networkx as nx

from copsrobbers.graphs.storage import graph_id
from copsrobbers.identity import seed

from corpus import ROOT, SEED, read


def main():
    output = ROOT / "rare-input"
    output.mkdir(exist_ok=True)
    graph_count = 0
    seen = defaultdict(list)
    baseline = {row["graph_id"] for row in read(ROOT / "baseline" / "graphs.csv")[1]}
    with (output / "cubic_girth5.g6").open("wb") as file, (output / "attempts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as log:
        writer = csv.writer(log)
        writer.writerow(("n", "attempt", "seed", "status", "girth", "graph_id", "graph6_line"))
        for n in (14, 16, 18, 20, 22, 24):
            for attempt in range(1200):
                local_seed = seed(SEED, "cubic_girth5", n, attempt)
                graph = nx.random_regular_graph(3, n, seed=local_seed)
                if not nx.is_connected(graph):
                    writer.writerow((n, attempt, local_seed, "disconnected", "", "", ""))
                    continue
                girth = nx.girth(graph)
                if girth < 5:
                    writer.writerow((n, attempt, local_seed, "girth_below_5", girth, "", ""))
                    continue
                ordered = nx.Graph()
                ordered.add_nodes_from(sorted(graph))
                ordered.add_edges_from(graph.edges)
                key = graph_id(ordered)
                if key in baseline or any(nx.is_isomorphic(ordered, prior) for prior in seen[n]):
                    writer.writerow((n, attempt, local_seed, "duplicate", girth, key, ""))
                    continue
                seen[n].append(ordered)
                graph_count += 1
                file.write(nx.to_graph6_bytes(ordered, header=False))
                writer.writerow((n, attempt, local_seed, "accepted", girth, key, graph_count))
                if len(seen[n]) == 8:
                    break
    print("Cubic graphs with girth ≥5:", graph_count, {n: len(items) for n, items in seen.items()})


if __name__ == "__main__":
    main()
