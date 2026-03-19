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

from experiment_saver import ExperimentSaver

from cops_and_robbers.cop_number import compute_cop_number_bruteforce, is_cop_win
from cops_and_robbers.game import CopsAndRobbersGame, GameResult
from cops_and_robbers.strategies import (
    GreedyCopStrategy,
    GreedyRobberStrategy,
    RandomStrategy,
)
from graphs.analysis import connectivity_report
from graphs.generators import generate_graph
from graphs.verification import (
    verify_connectivity,
    find_phase_transition,
    check_theoretical_correlation,
)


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
    with ExperimentSaver("simulate", vars(args), enabled=not args.no_save) as saver:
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

        result_str = "COPS_WIN" if state.result == GameResult.COPS_WIN else "ROBBER_WIN"
        if state.result == GameResult.COPS_WIN:
            print(f"Копы ВЫИГРАЛИ на ходу {state.turn}!")
        else:
            print(f"Грабитель ВЫИГРАЛ (прошёл {state.turn} ходов).")

        saver.add_result("game", {
            "n": G.number_of_nodes(),
            "m": G.number_of_edges(),
            "result": result_str,
            "turns": state.turn,
            "cop_strategy": args.cop_strategy,
            "robber_strategy": args.robber_strategy,
            "num_cops": args.cops,
            "history": state.history,
        })

        if args.animate or args.out:
            from visualization.animation import animate_game

            save_path = args.out or "game.gif"
            anim = animate_game(state, save_path=save_path, with_labels=True)
            saver.track_plot(save_path)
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
            saver.add_result("batch", {
                "total": args.batch,
                "cop_wins": wins,
                "cop_win_rate": wins / args.batch,
            })


# ------------------------------------------------------------------
# Подкоманда: cop-number
# ------------------------------------------------------------------


def cmd_cop_number(args):
    with ExperimentSaver("cop-number", vars(args), enabled=not args.no_save) as saver:
        G = _build_graph(args)

        if not nx.is_connected(G):
            largest = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest).copy()
            G = nx.convert_node_labels_to_integers(G)

        n = G.number_of_nodes()
        print(f"Граф: {n} вершин, {G.number_of_edges()} рёбер")

        cop_win = is_cop_win(G)
        print(f"Cop-win (dismantlable): {cop_win}")

        result = {"n": n, "m": G.number_of_edges(), "cop_win": cop_win}

        if n <= args.max_n_bruteforce:
            cn = compute_cop_number_bruteforce(G, max_cops=args.max_cops)
            print(f"Cop number = {cn}")
            result["cop_number"] = cn
        else:
            print(
                f"Граф слишком большой для полного перебора "
                f"(n={n} > {args.max_n_bruteforce}). Используйте --max-n-bruteforce."
            )

        saver.add_result("cop_number", result)


# ------------------------------------------------------------------
# Подкоманда: connectivity (обратная совместимость)
# ------------------------------------------------------------------


def cmd_verify(args):
    """Подкоманда verify: связность + фазовый переход + корреляция с теорией."""
    import math

    if args.p is None:
        args.p = 1.5 * math.log(args.n) / args.n

    with ExperimentSaver("verify", vars(args), enabled=not args.no_save) as saver:
        print("=" * 60)
        print("1. ВЕРИФИКАЦИЯ СВЯЗНОСТИ")
        print("=" * 60)

        G = generate_graph(n=args.n, p_edge=args.p, seed=args.seed)
        result = verify_connectivity(G, args.p)

        print(f"  n = {result.n}, p = {result.p}")
        print(f"  Теоретический порог p_c = ln(n)/n = {result.threshold_p:.6f}")
        print(f"  p / p_c = {result.p_over_threshold:.3f}")
        print(f"  Связен: {result.is_connected}")
        print(f"  Компонент: {result.num_components}")
        print(f"  Крупнейшая компонента: {result.largest_component_size} "
              f"({result.largest_component_fraction:.1%} от n)")
        print(f"  → {result.verdict}")

        saver.add_result("connectivity", result)

        print()
        print("=" * 60)
        print("2. ФАЗОВЫЙ ПЕРЕХОД")
        print("=" * 60)

        pt = find_phase_transition(
            n=args.n,
            num_points=args.num_points,
            num_trials=args.num_trials,
            seed=args.seed,
        )

        print(f"  n = {pt.n}, {pt.num_trials} графов на каждое p")
        print(f"  Теоретический порог: p_c = {pt.theoretical_threshold:.6f}")
        print(f"  Оценённый порог (доля связных = 0.5): p_est = {pt.estimated_threshold:.6f}")
        print(f"  Отклонение: {abs(pt.estimated_threshold - pt.theoretical_threshold) / pt.theoretical_threshold:.1%}")

        print("\n  p          | связных (%) | крупн.комп. (%)")
        print("  " + "-" * 48)
        step = max(1, len(pt.p_values) // 10)
        for i in range(0, len(pt.p_values), step):
            print(f"  {pt.p_values[i]:.6f}  |  {pt.connectivity_fractions[i]:6.1%}    |  "
                  f"{pt.largest_component_fracs[i]:6.1%}")

        saver.add_result("phase_transition", pt)

        print()
        print("=" * 60)
        print("3. КОРРЕЛЯЦИЯ С ТЕОРИЕЙ ЭРДЁША—РЕНЬИ")
        print("=" * 60)

        corr = check_theoretical_correlation(
            n=args.n, p=args.p, num_trials=args.num_trials, seed=args.seed,
        )

        print(f"  n = {corr.n}, p = {corr.p}, {corr.num_trials} испытаний")
        print(f"  Рёбра:  ожидание = {corr.expected_edges:.1f}, "
              f"наблюдение = {corr.observed_mean_edges:.1f} "
              f"(отклонение {corr.edges_relative_error:.2%})")
        print(f"  Степень: ожидание = {corr.expected_avg_degree:.2f}, "
              f"наблюдение = {corr.observed_mean_avg_degree:.2f} "
              f"(отклонение {corr.degree_relative_error:.2%})")
        print(f"  Связность: теория P(connected) ≈ {corr.expected_connected_prob:.3f}, "
              f"наблюдение = {corr.observed_connected_fraction:.3f}")
        print(f"  Корреляция распределения степеней (Пирсон): {corr.degree_distribution_correlation:.4f}")
        print(f"  → {corr.verdict}")

        saver.add_result("correlation", corr)

        # Сохранение графика фазового перехода
        plot_path = args.out
        if plot_path is None and saver.experiment_dir:
            plot_path = str(saver.experiment_dir / "phase_transition.png")
        if plot_path:
            _plot_phase_transition(pt, corr, plot_path)
            saver.track_plot(plot_path)
            print(f"\nГрафик сохранён: {plot_path}")


def _plot_phase_transition(pt, corr, save_path: str):
    """Строит график фазового перехода и распределения степеней."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # График 1: фазовый переход
    ax1 = axes[0]
    ax1.plot(pt.p_values, pt.connectivity_fractions, "o-", label="Доля связных", color="tab:blue")
    ax1.plot(pt.p_values, pt.largest_component_fracs, "s--", label="Крупн. компонента / n", color="tab:orange")
    ax1.axvline(pt.theoretical_threshold, color="red", linestyle=":", label=f"p_c = ln(n)/n = {pt.theoretical_threshold:.4f}")
    ax1.axvline(pt.estimated_threshold, color="green", linestyle=":", label=f"p_est = {pt.estimated_threshold:.4f}")
    ax1.set_xlabel("p (вероятность ребра)")
    ax1.set_ylabel("Доля")
    ax1.set_title(f"Фазовый переход связности, n = {pt.n}")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # График 2: корреляция — summary
    ax2 = axes[1]
    info_text = (
        f"n = {corr.n}, p = {corr.p}\n"
        f"Испытаний: {corr.num_trials}\n\n"
        f"Рёбра:\n"
        f"  Теория:     {corr.expected_edges:.1f}\n"
        f"  Наблюдение: {corr.observed_mean_edges:.1f}\n"
        f"  Отклонение: {corr.edges_relative_error:.2%}\n\n"
        f"Средняя степень:\n"
        f"  Теория:     {corr.expected_avg_degree:.2f}\n"
        f"  Наблюдение: {corr.observed_mean_avg_degree:.2f}\n"
        f"  Отклонение: {corr.degree_relative_error:.2%}\n\n"
        f"Связность:\n"
        f"  Теория:     {corr.expected_connected_prob:.3f}\n"
        f"  Наблюдение: {corr.observed_connected_fraction:.3f}\n\n"
        f"Корреляция степеней: {corr.degree_distribution_correlation:.4f}"
    )
    ax2.text(0.05, 0.95, info_text, transform=ax2.transAxes,
             fontsize=10, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax2.set_title("Сравнение с теорией G(n, p)")
    ax2.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def cmd_connectivity(args):
    with ExperimentSaver("connectivity", vars(args), enabled=not args.no_save) as saver:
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
        saver.add_result("connectivity", rep)

        if args.out:
            from visualization.static import visualize_graph

            kind_str = "Multi" if args.graph_kind == "multi" else "Simple"
            dir_str = "Di" if args.directed else ""
            title = f"{kind_str}{dir_str} G(n={G.number_of_nodes()}, p={args.p})"
            visualize_graph(G, title=title, save_path=args.out)
            saver.track_plot(args.out)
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
    sim.add_argument("--no-save", action="store_true", help="Не сохранять эксперимент")

    # --- cop-number ---
    cn = sub.add_parser("cop-number", help="Вычислить cop number графа")
    cn.add_argument("--n", type=int, default=10)
    cn.add_argument("--p", type=float, default=0.3)
    cn.add_argument("--seed", type=int, default=42)
    cn.add_argument("--graph", type=str, default=None, choices=list(NAMED_GRAPHS))
    cn.add_argument("--max-cops", type=int, default=4)
    cn.add_argument("--max-n-bruteforce", type=int, default=15)
    cn.add_argument("--no-save", action="store_true", help="Не сохранять эксперимент")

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
    conn.add_argument("--no-save", action="store_true", help="Не сохранять эксперимент")

    # --- verify ---
    ver = sub.add_parser("verify", help="Верификация: связность, фазовый переход, корреляция с теорией")
    ver.add_argument("--n", type=int, default=100, help="Число вершин")
    ver.add_argument("--p", type=float, default=None,
                     help="Вероятность ребра (по умолчанию = 1.5·ln(n)/n)")
    ver.add_argument("--seed", type=int, default=42)
    ver.add_argument("--num-points", type=int, default=30,
                     help="Точек на кривой фазового перехода")
    ver.add_argument("--num-trials", type=int, default=50,
                     help="Число графов на каждое значение p")
    ver.add_argument("--out", type=str, default=None,
                     help="Путь для сохранения графика (png)")
    ver.add_argument("--no-save", action="store_true", help="Не сохранять эксперимент")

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
        "verify": cmd_verify,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
