"""Генерация случайных графов различных типов."""
from __future__ import annotations

import random

import networkx as nx


def generate_graph(
    n: int,
    p_edge: float,
    *,
    seed: int | None = None,
    directed: bool = False,
    graph_kind: str = "simple",
    allow_loops: bool = False,
    p_loop: float | None = None,
) -> nx.Graph:
    """Строим случайный граф нужного типа.

    Parameters
    ----------
    n : int
        Число вершин.
    p_edge : float
        Вероятность появления ребра между парой вершин.
    seed : int, optional
        Зерно генератора случайных чисел.
    directed : bool
        Строить ориентированный граф.
    graph_kind : {"simple", "multi"}
        ``simple`` — обычный граф G(n, p) без петель и кратных рёбер;
        ``multi``  — мультиграф с возможными кратными рёбрами/петлями.
    allow_loops : bool
        Разрешать петли (для мультиграфов).
    p_loop : float, optional
        Вероятность петли; по умолчанию равна *p_edge*.
    """
    if p_loop is None:
        p_loop = p_edge

    if graph_kind == "simple":
        return nx.erdos_renyi_graph(n, p_edge, seed=seed, directed=directed)

    rng = random.Random(seed)
    G: nx.MultiDiGraph | nx.MultiGraph
    if directed:
        G = nx.MultiDiGraph()
    else:
        G = nx.MultiGraph()

    G.add_nodes_from(range(n))
    nodes = list(G.nodes())

    for i, u in enumerate(nodes):
        if directed:
            for v in nodes:
                if u == v:
                    if not allow_loops:
                        continue
                    prob = p_loop
                else:
                    prob = p_edge
                while rng.random() < prob:
                    G.add_edge(u, v)
        else:
            if allow_loops:
                while rng.random() < p_loop:
                    G.add_edge(u, u)
            for v in nodes[i + 1 :]:
                while rng.random() < p_edge:
                    G.add_edge(u, v)

    return G
