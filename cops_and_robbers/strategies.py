"""Стратегии для копов и грабителя.

Каждая стратегия наследует абстрактный класс ``Strategy`` и реализует
три метода:
- ``initial_placement``  — начальная расстановка;
- ``move_cops``          — ход всех копов;
- ``move_robber``        — ход грабителя.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from .game import CopsAndRobbersGame


class Strategy(ABC):
    """Базовый класс стратегии."""

    @abstractmethod
    def initial_placement(
        self,
        game: CopsAndRobbersGame,
        cop_positions: list[int] | None = None,
    ) -> list[int] | int:
        """Для копов: вернуть список начальных позиций (len == num_cops).
        Для грабителя: вернуть одну вершину, *cop_positions* уже известны."""
        ...

    @abstractmethod
    def move_cops(self, game: CopsAndRobbersGame) -> list[int]:
        """Вернуть новые позиции всех копов."""
        ...

    @abstractmethod
    def move_robber(self, game: CopsAndRobbersGame) -> int:
        """Вернуть новую позицию грабителя."""
        ...


# ======================================================================
# Случайная стратегия
# ======================================================================


class RandomStrategy(Strategy):
    """Все ходы выбираются равномерно случайно."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def initial_placement(self, game, cop_positions=None):
        nodes = list(game.graph.nodes())
        if cop_positions is None:
            return self.rng.sample(nodes, game.num_cops)
        return self.rng.choice(nodes)

    def move_cops(self, game):
        return [
            self.rng.choice(game.neighbors_and_self(pos))
            for pos in game.state.cop_positions
        ]

    def move_robber(self, game):
        return self.rng.choice(game.neighbors_and_self(game.state.robber_position))


# ======================================================================
# Жадный коп — движется к грабителю по кратчайшему пути (BFS)
# ======================================================================


class GreedyCopStrategy(Strategy):
    """Каждый коп на каждом ходу двигается по кратчайшему пути к грабителю."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def initial_placement(self, game, cop_positions=None):
        if cop_positions is None:
            nodes = list(game.graph.nodes())
            return self.rng.sample(nodes, game.num_cops)
        return self.rng.choice(list(game.graph.nodes()))

    def move_cops(self, game):
        robber = game.state.robber_position
        new_positions = []
        for cop_pos in game.state.cop_positions:
            if cop_pos == robber:
                new_positions.append(cop_pos)
                continue
            try:
                path = nx.shortest_path(game.graph, cop_pos, robber)
                new_positions.append(path[1])
            except nx.NetworkXNoPath:
                new_positions.append(cop_pos)
        return new_positions

    def move_robber(self, game):
        return self.rng.choice(game.neighbors_and_self(game.state.robber_position))


# ======================================================================
# Жадный грабитель — максимизирует расстояние до ближайшего копа
# ======================================================================


class GreedyRobberStrategy(Strategy):
    """Грабитель выбирает ход, максимизирующий минимальное расстояние
    до ближайшего копа."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def initial_placement(self, game, cop_positions=None):
        if cop_positions is None:
            # Эта стратегия — для грабителя; если вызвана для копов,
            # делаем случайную расстановку как fallback.
            nodes = list(game.graph.nodes())
            return self.rng.sample(nodes, game.num_cops)

        # Грабитель встаёт в вершину, максимально удалённую от всех копов
        best_node = None
        best_dist = -1
        for v in game.graph.nodes():
            if v in cop_positions:
                continue
            min_dist = min(
                nx.shortest_path_length(game.graph, v, c) for c in cop_positions
            )
            if min_dist > best_dist:
                best_dist = min_dist
                best_node = v
        return best_node if best_node is not None else list(game.graph.nodes())[0]

    def move_cops(self, game):
        return [
            self.rng.choice(game.neighbors_and_self(pos))
            for pos in game.state.cop_positions
        ]

    def move_robber(self, game):
        candidates = game.neighbors_and_self(game.state.robber_position)
        cops = game.state.cop_positions

        def safety(v: int) -> int:
            return min(nx.shortest_path_length(game.graph, v, c) for c in cops)

        best_safety = max(safety(v) for v in candidates)
        best_moves = [v for v in candidates if safety(v) == best_safety]
        return self.rng.choice(best_moves)
