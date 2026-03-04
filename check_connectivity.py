# scripts/check_connectivity.py
import argparse
import json
import random

import matplotlib.pyplot as plt
import networkx as nx


def connectivity_report(G: nx.Graph) -> dict:
    """Отчёт о связности для неориентированных и ориентированных (в т.ч. multi) графов."""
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

    # Ориентированный граф: слабая и сильная связность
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


def generate_graph(
    n: int,
    p_edge: float,
    *,
    seed: int | None = None,
    directed: bool = False,
    graph_kind: str = "simple",  # simple | multi
    allow_loops: bool = False,
    p_loop: float | None = None,
) -> nx.Graph:
    """Строим случайный граф нужного типа.

    - simple: обычный граф/орграф G(n, p) без петель и кратных рёбер;
    - multi: мультиграф/мультиорграф (MultiGraph / MultiDiGraph) с возможными петлями.
    """
    if p_loop is None:
        p_loop = p_edge

    if graph_kind == "simple":
        # G(n,p): каждое возможное ребро добавляется независимо с вероятностью p_edge
        return nx.erdos_renyi_graph(n, p_edge, seed=seed, directed=directed)

    # Мультиграф / мультиорграф
    rng = random.Random(seed)
    if directed:
        G: nx.MultiDiGraph = nx.MultiDiGraph()
    else:
        G = nx.MultiGraph()

    G.add_nodes_from(range(n))

    nodes = list(G.nodes())
    for i, u in enumerate(nodes):
        if directed:
            # Все упорядоченные пары (включая петли, если разрешены)
            for v in nodes:
                if u == v:
                    if not allow_loops:
                        continue
                    prob = p_loop
                else:
                    prob = p_edge
                # Кол-во кратных рёбер ~ Geom(1-p) (ожидание p/(1-p))
                while rng.random() < prob:
                    G.add_edge(u, v)
        else:
            # Неориентированный мультиграф
            if allow_loops:
                while rng.random() < p_loop:
                    G.add_edge(u, u)
            for v in nodes[i + 1 :]:
                while rng.random() < p_edge:
                    G.add_edge(u, v)

    return G


def visualize_graph(
    G: nx.Graph,
    *,
    layout: str = "spring",          # spring | kamada_kawai | spectral | circular | shell
    seed: int = 42,
    with_labels: bool = False,
    figsize=(8, 8),
    node_size: int = 200,
    node_size_by_degree: bool = True,
    edge_alpha: float = 0.25,
    edge_width: float = 1.0,
    color_components: bool = True,
    title: str | None = None,
    max_nodes: int | None = 400,
    save_path: str | None = None,
    dpi: int = 200,
):
    # 1) Ограничим число вершин (по умолчанию рисуем подграф крупнейшей компоненты)
    H = G
    if max_nodes is not None and G.number_of_nodes() > max_nodes:
        if not G.is_directed():
            comps = sorted(nx.connected_components(G), key=len, reverse=True)
            nodes = list(comps[0])[:max_nodes]
        else:
            nodes = list(G.nodes())[:max_nodes]
        H = G.subgraph(nodes).copy()

    # 2) Выбор раскладки
    if layout == "spring":
        pos = nx.spring_layout(H, seed=seed)
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(H)
    elif layout == "spectral":
        pos = nx.spectral_layout(H)
    elif layout == "circular":
        pos = nx.circular_layout(H)
    elif layout == "shell":
        pos = nx.shell_layout(H)
    else:
        raise ValueError(f"Unknown layout={layout}")

    # 3) Размеры вершин (по степени)
    if node_size_by_degree and H.number_of_nodes() > 0:
        deg = dict(H.degree())
        dmax = max(deg.values()) if deg else 1
        sizes = [node_size * (0.5 + 1.5 * (deg[v] / dmax if dmax else 0.0)) for v in H.nodes()]
    else:
        sizes = node_size

    # 4) Цвета вершин (по компонентам связности для неориентированных графов)
    node_colors = None
    if color_components and not H.is_directed():
        comps = list(nx.connected_components(H))
        comp_id = {}
        for i, comp in enumerate(comps):
            for v in comp:
                comp_id[v] = i
        node_colors = [comp_id[v] for v in H.nodes()]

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

    if with_labels:
        nx.draw_networkx_labels(H, pos, ax=ax, font_size=8)

    if title:
        ax.set_title(title)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig, ax, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument(
        "--p",
        type=float,
        default=0.03,
        help="Вероятность появления обычного ребра (между разными вершинами).",
    )
    ap.add_argument(
        "--p-loop",
        type=float,
        default=None,
        help="Вероятность появления петли (ребра из вершины в саму себя). По умолчанию равно --p.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--directed", action="store_true", help="Строить орграф (ориентированный граф).")
    ap.add_argument(
        "--graph-kind",
        choices=["simple", "multi"],
        default="simple",
        help="Тип графа: simple (обычный граф) или multi (мультиграф/мультиорграф с кратными рёбрами).",
    )
    ap.add_argument(
        "--allow-loops",
        action="store_true",
        help="Разрешать петли (рёбра из вершины в саму себя). В simple-режиме игнорируется.",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="graph.png",
        help="Имя файла для сохранения картинки (например, 'graph.png' или 'plots/g1.svg').",
    )
    args = ap.parse_args()

    G = generate_graph(
        n=args.n,
        p_edge=args.p,
        seed=args.seed,
        directed=args.directed,
        graph_kind=args.graph_kind,
        allow_loops=args.allow_loops,
        p_loop=args.p_loop,
    )

    rep = connectivity_report(G)

    # Подпись к картинке
    kind_str = "Multi" if args.graph_kind == "multi" else "Simple"
    dir_str = "Di" if args.directed else ""
    loops_str = ", loops" if args.graph_kind == "multi" and args.allow_loops else ""

    if not G.is_directed():
        conn_str = f"connected={rep['connected']}"
    else:
        conn_str = f"weak={rep['weakly_connected']}, strong={rep['strongly_connected']}"

    if args.p_loop is None or args.p_loop == args.p:
        p_str = f"p={args.p}"
    else:
        p_str = f"p_edge={args.p}, p_loop={args.p_loop}"

    title = f"{kind_str}{dir_str} G(n={G.number_of_nodes()}, {p_str}{loops_str}) {conn_str}"

    visualize_graph(
        G,
        layout="spring",
        seed=42,
        with_labels=False,
        title=title,
        save_path=args.out,
    )

    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

