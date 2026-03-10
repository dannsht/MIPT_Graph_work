"""Обратная совместимость: старый скрипт проверки связности.

Использование: python check_connectivity.py --n 200 --p 0.03
Теперь также доступно через: python main.py connectivity --n 200 --p 0.03
"""
import argparse
import json

from graphs.generators import generate_graph
from graphs.analysis import connectivity_report
from visualization.static import visualize_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--p", type=float, default=0.03)
    ap.add_argument("--p-loop", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--directed", action="store_true")
    ap.add_argument("--graph-kind", choices=["simple", "multi"], default="simple")
    ap.add_argument("--allow-loops", action="store_true")
    ap.add_argument("--out", type=str, default="graph.png")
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

    visualize_graph(G, layout="spring", seed=42, with_labels=False, title=title, save_path=args.out)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
