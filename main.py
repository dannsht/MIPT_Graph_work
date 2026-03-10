"""CLI-точка входа для Cops and Robbers на графах.

Примеры запуска
---------------
# Симуляция на случайном графе (1 коп, greedy vs greedy):
  python main.py simulate --n 20 --p 0.2 --cops 1

# Вычислить cop number для Петерсена:
  python main.py cop-number --graph petersen

# Анимация партии (сохранить в GIF):
  python main.py simulate --n 15 --p 0.3 --cops 1 --animate --out game.gif

# Проверить связность (как раньше):
  python main.py connectivity --n 200 --p 0.03
"""
from __future__ import annotations

import argparse
import json
import sys

import networkx as nx

from cops_and_robbers.cop_number import compute_cop_number_bruteforce, is_cop_win
from cops_and_robbers.game import CopsAndRobbersGame, GameResult
from cops_and_robbers.strategies import (
    GreedyCopStrategy,
    GreedyRobberStrategy,
    RandomStrategy,
)
from graphs.analysis import connectivity_report
from graphs.generators import generate_graph


NAMED_GRAPHS = {
    "petersen": nx.petersen_graph,
    "complete5": lambda: nx.complete_graph(5),
    "complete10": lambda: nx.complete_graph(10),
    "cycle8": lambda: nx.cycle_graph(8),
    "cycle16": lambda: nx.cycle_graph(16),
    "grid4x4": lambda: nx.grid_2d_graph(4, 4),
    "hypercube": lambda: nx.hypercube_graph(4),
    "dodecahedron": nx.dodecahedral_graph,
}

STRATEGY_MAP = {
    "random": lambda seed: RandomStrategy(seed),
    "greedy_cop": lambda seed: GreedyCopStrategy(seed),
    "greedy_robber": lambda seed: GreedyRobberStrategy(seed),
}


def _build_graph(args) -> nx.Graph:
    if args.graph and args.graph in NAMED_GRAPHS:
        G = NAMED_GRAPHS[args.graph]()
        G = nx.convert_node_labels_to_integers(G)
        return G
    return generate_graph(
        n=args.n,
        p_edge=args.p,
        seed=args.seed,
    )


# ------------------------------------------------------------------
# Подкоманда: simulate
# ------------------------------------------------------------------


def cmd_simulate(args):
    G = _build_graph(args)

    print(f"Граф: {G.number_of_nodes()} вершин, {G.number_of_edges()} рёбер")

    if not nx.is_connected(G):
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()
        G = nx.convert_node_labels_to_integers(G)
        print(f"  → взята крупнейшая компонента: {G.number_of_nodes()} вершин")

    cop_strategy = STRATEGY_MAP.get(args.cop_strategy, STRATEGY_MAP["greedy_cop"])(
        args.seed
    )
    robber_strategy = STRATEGY_MAP.get(
        args.robber_strategy, STRATEGY_MAP["greedy_robber"]
    )(args.seed + 1)

    game = CopsAndRobbersGame(G, num_cops=args.cops, max_turns=args.max_turns)
    state = game.play(cop_strategy, robber_strategy)

    if state.result == GameResult.COPS_WIN:
        print(f"Копы ВЫИГРАЛИ на ходу {state.turn}!")
    else:
        print(f"Грабитель ВЫИГРАЛ (прошёл {state.turn} ходов).")

    if args.animate or args.out:
        from visualization.animation import animate_game

        save_path = args.out or "game.gif"
        anim = animate_game(state, save_path=save_path, with_labels=True)
        if not args.out:
            import matplotlib.pyplot as plt

            plt.show()

    if args.batch and args.batch > 1:
        wins = 0
        for i in range(args.batch):
            cs = STRATEGY_MAP[args.cop_strategy](args.seed + i * 2)
            rs = STRATEGY_MAP[args.robber_strategy](args.seed + i * 2 + 1)
            g = CopsAndRobbersGame(G, num_cops=args.cops, max_turns=args.max_turns)
            s = g.play(cs, rs)
            if s.result == GameResult.COPS_WIN:
                wins += 1
        print(f"\nБатч: {wins}/{args.batch} побед копов "
              f"({100 * wins / args.batch:.1f}%)")


# ------------------------------------------------------------------
# Подкоманда: cop-number
# ------------------------------------------------------------------


def cmd_cop_number(args):
    G = _build_graph(args)

    if not nx.is_connected(G):
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()
        G = nx.convert_node_labels_to_integers(G)

    n = G.number_of_nodes()
    print(f"Граф: {n} вершин, {G.number_of_edges()} рёбер")

    cop_win = is_cop_win(G)
    print(f"Cop-win (dismantlable): {cop_win}")

    if n <= args.max_n_bruteforce:
        cn = compute_cop_number_bruteforce(G, max_cops=args.max_cops)
        print(f"Cop number = {cn}")
    else:
        print(
            f"Граф слишком большой для полного перебора "
            f"(n={n} > {args.max_n_bruteforce}). Используйте --max-n-bruteforce."
        )


# ------------------------------------------------------------------
# Подкоманда: connectivity (обратная совместимость)
# ------------------------------------------------------------------


def cmd_connectivity(args):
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
    print(json.dumps(rep, ensure_ascii=False, indent=2))

    if args.out:
        from visualization.static import visualize_graph

        kind_str = "Multi" if args.graph_kind == "multi" else "Simple"
        dir_str = "Di" if args.directed else ""
        title = f"{kind_str}{dir_str} G(n={G.number_of_nodes()}, p={args.p})"
        visualize_graph(G, title=title, save_path=args.out)
        print(f"Картинка сохранена: {args.out}")


# ------------------------------------------------------------------
# Парсер аргументов
# ------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Cops and Robbers — симуляция и анализ на графах",
    )
    sub = ap.add_subparsers(dest="command")

    # --- simulate ---
    sim = sub.add_parser("simulate", help="Симуляция партии Cops & Robbers")
    sim.add_argument("--n", type=int, default=20)
    sim.add_argument("--p", type=float, default=0.2)
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--graph", type=str, default=None, choices=list(NAMED_GRAPHS))
    sim.add_argument("--cops", type=int, default=1)
    sim.add_argument("--max-turns", type=int, default=200)
    sim.add_argument(
        "--cop-strategy",
        choices=list(STRATEGY_MAP),
        default="greedy_cop",
    )
    sim.add_argument(
        "--robber-strategy",
        choices=list(STRATEGY_MAP),
        default="greedy_robber",
    )
    sim.add_argument("--animate", action="store_true")
    sim.add_argument("--out", type=str, default=None)
    sim.add_argument("--batch", type=int, default=None, help="Число партий для статистики")

    # --- cop-number ---
    cn = sub.add_parser("cop-number", help="Вычислить cop number графа")
    cn.add_argument("--n", type=int, default=10)
    cn.add_argument("--p", type=float, default=0.3)
    cn.add_argument("--seed", type=int, default=42)
    cn.add_argument("--graph", type=str, default=None, choices=list(NAMED_GRAPHS))
    cn.add_argument("--max-cops", type=int, default=4)
    cn.add_argument("--max-n-bruteforce", type=int, default=15)

    # --- connectivity ---
    conn = sub.add_parser("connectivity", help="Отчёт о связности графа")
    conn.add_argument("--n", type=int, default=200)
    conn.add_argument("--p", type=float, default=0.03)
    conn.add_argument("--seed", type=int, default=42)
    conn.add_argument("--directed", action="store_true")
    conn.add_argument("--graph-kind", choices=["simple", "multi"], default="simple")
    conn.add_argument("--allow-loops", action="store_true")
    conn.add_argument("--p-loop", type=float, default=None)
    conn.add_argument("--out", type=str, default=None)

    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()

    if args.command is None:
        ap.print_help()
        sys.exit(0)

    commands = {
        "simulate": cmd_simulate,
        "cop-number": cmd_cop_number,
        "connectivity": cmd_connectivity,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
