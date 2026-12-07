"""Validation, identity and lossless edge-list/graph6 interchange."""

import csv
import re
from itertools import permutations, product
from pathlib import Path

import networkx as nx

from copsrobbers.identity import digest


def normalize(graph, *, require_connected=True):
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a simple undirected graph")
    if not graph or nx.number_of_selfloops(graph):
        raise ValueError("Expected a nonempty graph without self-loops")
    vertices = list(graph)
    if all(isinstance(node, int) for node in vertices) or all(isinstance(node, str) for node in vertices):
        vertices.sort()
    else:
        vertices.sort(key=lambda node: (type(node).__name__, repr(node)))
    relabel = {node: i for i, node in enumerate(vertices)}
    return from_edges(len(vertices), ((relabel[u], relabel[v]) for u, v in graph.edges),
                      require_connected=require_connected)


def from_edges(n, edges, *, require_connected=True):
    graph = nx.empty_graph(n)
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n and u != v):
            raise ValueError(f"Invalid edge {(u, v)} for n={n}")
        if graph.has_edge(u, v):
            raise ValueError(f"Duplicate edge {(u, v)}")
        graph.add_edge(u, v)
    if n < 1 or (require_connected and not nx.is_connected(graph)):
        raise ValueError("Expected a nonempty connected graph" if require_connected else "Expected a nonempty graph")
    return graph


def edge_pairs(graph):
    return sorted((min(u, v), max(u, v)) for u, v in graph.edges)


def graph_id(graph):
    return digest(len(graph), edge_pairs(graph))


def identify(graph, canonical_max_n=6, graph6_max_n=128):
    n = len(graph)
    return dict(
        graph_id=graph_id(graph), n_vertices=n, n_edges=graph.number_of_edges(),
        density=nx.density(graph), is_connected=nx.is_connected(graph),
        graph6=nx.to_graph6_bytes(graph, nodes=list(range(n)), header=False).decode().strip()
        if n <= graph6_max_n else None,
        canonical_id=canonical_id(graph) if n <= canonical_max_n else None,
        wl_hash=wl_hash(graph),
    )


def wl_hash(graph):
    # An explicit initial color also makes the NetworkX 3.5 change for
    # unlabeled graphs irrelevant to the stored hashes.
    nx.set_node_attributes(graph, dict(graph.degree), "_wl_degree")
    return nx.weisfeiler_lehman_graph_hash(graph, node_attr="_wl_degree")


def canonical_id(graph):
    """Canonical code over permutations within degree classes, for small graphs."""
    groups = {}
    for vertex, degree in sorted(graph.degree, key=lambda pair: pair[1]):
        groups.setdefault(degree, []).append(vertex)
    edges = edge_pairs(graph)
    if not edges or len(edges) == len(graph) * (len(graph) - 1) // 2:
        return digest(len(graph), edges)
    def encode(ordering):
        order = [vertex for group in ordering for vertex in group]
        mapping = {old: new for new, old in enumerate(order)}
        return tuple(sorted(tuple(sorted((mapping[u], mapping[v]))) for u, v in edges))

    return digest(len(graph), min(map(encode, product(*(permutations(group) for group in groups.values())))))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_graph_tables(directory):
    directory = Path(directory)
    records = csv_rows(directory / "graphs.csv")
    edges = {}
    for row in csv_rows(directory / "edges.csv"):
        edges.setdefault(row["graph_id"], []).append((int(row["source"]), int(row["target"])))
    seen = set()
    for row in records:
        key = row["graph_id"]
        if key in seen:
            raise ValueError(f"Duplicate graph_id: {key}")
        seen.add(key)
        graph = from_edges(int(row["n_vertices"]), edges.pop(key, ()),
                           require_connected=row.get("is_connected") != "false")
        if graph_id(graph) != key:
            raise ValueError(f"Graph hash does not match edges.csv: {key}")
        yield key, graph
    if edges:
        raise ValueError("edges.csv contains unknown graph_id")


def import_files(path):
    """Find supported inputs, preferring a complete exported CSV bundle."""
    path = Path(path)
    if path.is_file():
        return (path,)
    if not path.is_dir():
        raise ValueError(f"Graph input does not exist: {path}")
    if (path / "graphs.csv").is_file() and (path / "edges.csv").is_file():
        return (path / "graphs.csv", path / "edges.csv")
    matches = tuple(sorted(item for item in path.iterdir()
                           if item.is_file() and item.suffix.lower() in {".csv", ".g6", ".graph6", ".edgelist", ".txt"}))
    if not matches:
        raise ValueError(f"No supported graph files in {path}")
    return matches


def read_import(path, n=None):
    files = import_files(path)
    if tuple(item.name for item in files) == ("graphs.csv", "edges.csv") and Path(path).is_dir():
        yield from read_graph_tables(path)
        return
    for file in files:
        suffix = file.suffix.lower()
        if suffix in (".g6", ".graph6"):
            try:
                graphs = nx.read_graph6(file)
            except (nx.NetworkXException, IndexError) as exc:
                raise ValueError(f"{file}: invalid graph6 data") from exc
            for index, graph in enumerate(graphs if isinstance(graphs, list) else [graphs]):
                yield f"{file.name}:{index + 1}", normalize(graph)
        elif suffix in {".csv", ".edgelist", ".txt"}:
            yield file.name, _read_edge_list(file, n)
        else:
            raise ValueError(f"Unsupported graph input format: {file}")


def _read_edge_list(file, n):
    if file.suffix.lower() == ".csv":
        with file.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            names = set(reader.fieldnames or ())
            fields = ("source", "target") if {"source", "target"} <= names else ("u", "v")
            if not set(fields) <= names:
                raise ValueError(f"{file}: expected source,target or u,v columns")
            raw = [(row[fields[0]], row[fields[1]]) for row in reader]
    else:
        raw = []
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            content = line.split("#", 1)[0].strip()
            if content:
                raw.append(tuple(content.split()))
    if any(len(pair) != 2 or any(value is None or not value.strip() for value in pair) for pair in raw):
        raise ValueError(f"{file}: each edge must have two endpoints")
    raw = [(u.strip(), v.strip()) for u, v in raw]
    integers = all(re.fullmatch(r"-?\d+", vertex) for pair in raw for vertex in pair)
    if n is not None:
        if not integers:
            raise ValueError(f"{file}: explicit n uses vertices 0 through n-1")
        return from_edges(n, ((int(u), int(v)) for u, v in raw))
    pairs = [(int(u), int(v)) for u, v in raw] if integers else raw
    vertices = sorted({vertex for pair in pairs for vertex in pair})
    mapping = {vertex: i for i, vertex in enumerate(vertices)}
    return from_edges(len(vertices), ((mapping[u], mapping[v]) for u, v in pairs))
