"""Пошаговая анимация игры Cops and Robbers."""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.animation import FuncAnimation

from cops_and_robbers.game import GameState

COP_COLOR = "#2563eb"
ROBBER_COLOR = "#dc2626"
DEFAULT_NODE_COLOR = "#d1d5db"
EDGE_COLOR = "#9ca3af"


def animate_game(
    state: GameState,
    *,
    layout: str = "spring",
    seed: int = 42,
    figsize: tuple[int, int] = (8, 8),
    node_size: int = 300,
    interval: int = 800,
    save_path: str | None = None,
    dpi: int = 100,
    with_labels: bool = True,
) -> FuncAnimation:
    """Создать matplotlib-анимацию по истории партии.

    Parameters
    ----------
    state : GameState
        Финальное состояние игры (содержит ``state.history``).
    save_path : str, optional
        Путь для сохранения (GIF или MP4).
    """
    G = state.graph
    history = state.history

    layouts = {
        "spring": lambda: nx.spring_layout(G, seed=seed),
        "kamada_kawai": lambda: nx.kamada_kawai_layout(G),
        "spectral": lambda: nx.spectral_layout(G),
        "circular": lambda: nx.circular_layout(G),
        "shell": lambda: nx.shell_layout(G),
    }
    pos = layouts.get(layout, layouts["spring"])()

    fig, ax = plt.subplots(figsize=figsize)

    def _draw_frame(frame_idx: int):
        ax.clear()
        ax.set_axis_off()

        snap = history[frame_idx]
        cops = snap["cops"]
        robber = snap["robber"]

        node_colors = []
        for v in G.nodes():
            if v in cops and v == robber:
                node_colors.append("#7c3aed")  # пойман — фиолетовый
            elif v in cops:
                node_colors.append(COP_COLOR)
            elif v == robber:
                node_colors.append(ROBBER_COLOR)
            else:
                node_colors.append(DEFAULT_NODE_COLOR)

        node_sizes = []
        for v in G.nodes():
            if v in cops or v == robber:
                node_sizes.append(node_size * 2)
            else:
                node_sizes.append(node_size)

        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3, edge_color=EDGE_COLOR)
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_size=node_sizes,
            node_color=node_colors,
            linewidths=1.5,
            edgecolors="black",
        )

        if with_labels:
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

        result_str = ""
        if frame_idx == len(history) - 1:
            from cops_and_robbers.game import GameResult

            if state.result == GameResult.COPS_WIN:
                result_str = "  |  COPS WIN!"
            elif state.result == GameResult.ROBBER_WIN:
                result_str = "  |  ROBBER WINS!"

        ax.set_title(
            f"Turn {snap['turn']}  |  "
            f"Cops: {cops}  Robber: {robber}{result_str}",
            fontsize=12,
        )

    anim = FuncAnimation(
        fig,
        _draw_frame,
        frames=len(history),
        interval=interval,
        repeat=True,
    )

    if save_path:
        if save_path.endswith(".gif"):
            anim.save(save_path, writer="pillow", dpi=dpi)
        else:
            anim.save(save_path, dpi=dpi)
        print(f"Анимация сохранена: {save_path}")

    return anim
