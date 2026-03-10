"""Анализ свойств графов: связность, компоненты, метрики."""
from __future__ import annotations

import networkx as nx


def connectivity_report(G: nx.Graph) -> dict:
    """Отчёт о связности для неориентированных и ориентированных графов."""
    n = G.number_of_nodes()
    m = G.number_of_edges()

    if not G.is_directed():
        connected = nx.is_connected(G) if n > 0 else True
        comps = list(nx.connected_components(G))
        sizes = sorted((len(c) for c in comps), reverse=True)
        return {
            "directed": False,
            "n": n,
            "m": m,
            "connected": connected,
            "num_components": len(comps),
            "largest_component_size": sizes[0] if sizes else 0,
            "component_sizes_top10": sizes[:10],
        }

    weakly_connected = nx.is_weakly_connected(G) if n > 0 else True
    strongly_connected = nx.is_strongly_connected(G) if n > 0 else True

    weak_comps = list(nx.weakly_connected_components(G))
    strong_comps = list(nx.strongly_connected_components(G))

    weak_sizes = sorted((len(c) for c in weak_comps), reverse=True)
    strong_sizes = sorted((len(c) for c in strong_comps), reverse=True)

    return {
        "directed": True,
        "n": n,
        "m": m,
        "weakly_connected": weakly_connected,
        "strongly_connected": strongly_connected,
        "num_weak_components": len(weak_comps),
        "num_strong_components": len(strong_comps),
        "largest_weak_component_size": weak_sizes[0] if weak_sizes else 0,
        "largest_strong_component_size": strong_sizes[0] if strong_sizes else 0,
        "weak_component_sizes_top10": weak_sizes[:10],
        "strong_component_sizes_top10": strong_sizes[:10],
    }
