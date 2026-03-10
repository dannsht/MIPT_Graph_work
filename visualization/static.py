"""Статическая визуализация графов."""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx


def visualize_graph(
    G: nx.Graph,
    *,
    layout: str = "spring",
    seed: int = 42,
    with_labels: bool = False,
    figsize: tuple[int, int] = (8, 8),
    node_size: int = 200,
    node_size_by_degree: bool = True,
    edge_alpha: float = 0.25,
    edge_width: float = 1.0,
    color_components: bool = True,
    title: str | None = None,
    max_nodes: int | None = 400,
    save_path: str | None = None,
    dpi: int = 200,
    node_colors_override: list | None = None,
    highlight_nodes: dict[int, str] | None = None,
):
    """Отрисовка графа с гибкими настройками.

    Parameters
    ----------
    highlight_nodes : dict[int, str], optional
        Словарь {вершина: цвет} — вершины, которые нужно выделить
        (например, позиции копов/грабителя).
    """
    H = G
    if max_nodes is not None and G.number_of_nodes() > max_nodes:
        if not G.is_directed():
            comps = sorted(nx.connected_components(G), key=len, reverse=True)
            nodes = list(comps[0])[:max_nodes]
        else:
            nodes = list(G.nodes())[:max_nodes]
        H = G.subgraph(nodes).copy()

    layouts = {
        "spring": lambda: nx.spring_layout(H, seed=seed),
        "kamada_kawai": lambda: nx.kamada_kawai_layout(H),
        "spectral": lambda: nx.spectral_layout(H),
        "circular": lambda: nx.circular_layout(H),
        "shell": lambda: nx.shell_layout(H),
    }
    if layout not in layouts:
        raise ValueError(f"Unknown layout={layout}")
    pos = layouts[layout]()

    if node_size_by_degree and H.number_of_nodes() > 0:
        deg = dict(H.degree())
        dmax = max(deg.values()) if deg else 1
        sizes = [
            node_size * (0.5 + 1.5 * (deg[v] / dmax if dmax else 0.0))
            for v in H.nodes()
        ]
    else:
        sizes = node_size

    if node_colors_override is not None:
        node_colors = node_colors_override
    elif color_components and not H.is_directed():
        comps = list(nx.connected_components(H))
        comp_id = {}
        for i, comp in enumerate(comps):
            for v in comp:
                comp_id[v] = i
        node_colors = [comp_id[v] for v in H.nodes()]
    else:
        node_colors = None

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()

    nx.draw_networkx_edges(H, pos, ax=ax, alpha=edge_alpha, width=edge_width)
    nx.draw_networkx_nodes(
        H,
        pos,
        ax=ax,
        node_size=sizes,
        node_color=node_colors if node_colors is not None else None,
        cmap=plt.cm.tab20 if node_colors is not None else None,
        linewidths=0.6,
        edgecolors="white",
    )

    if highlight_nodes:
        for node, color in highlight_nodes.items():
            if node in H.nodes():
                nx.draw_networkx_nodes(
                    H,
                    pos,
                    nodelist=[node],
                    ax=ax,
                    node_size=node_size * 2.5,
                    node_color=color,
                    linewidths=2.0,
                    edgecolors="black",
                )

    if with_labels:
        nx.draw_networkx_labels(H, pos, ax=ax, font_size=8)

    if title:
        ax.set_title(title)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig, ax, pos
