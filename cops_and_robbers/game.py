"""Ядро игры Cops and Robbers на графах.

Правила
-------
1. Задан неориентированный связный граф G.
2. На графе размещаются k копов и 1 грабитель (по вершинам).
3. Ходы чередуются: сначала все копы, затем грабитель.
4. За один ход игрок может перейти в соседнюю вершину или остаться на месте.
5. Копы выигрывают, если какой-либо коп оказывается на одной вершине с грабителем.
6. Грабитель выигрывает, если способен уклоняться бесконечно
   (на практике — превышен лимит ходов).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from .strategies import Strategy


class GameResult(Enum):
    COPS_WIN = auto()
    ROBBER_WIN = auto()
    IN_PROGRESS = auto()


@dataclass
class GameState:
    """Полное состояние партии."""

    graph: nx.Graph
    cop_positions: list[int]
    robber_position: int
    turn: int = 0
    result: GameResult = GameResult.IN_PROGRESS
    history: list[dict] = field(default_factory=list)

    def snapshot(self) -> dict:
        return {
            "turn": self.turn,
            "cops": list(self.cop_positions),
            "robber": self.robber_position,
        }


class CopsAndRobbersGame:
    """Симуляция одной партии Cops and Robbers.

    Parameters
    ----------
    graph : nx.Graph
        Неориентированный связный граф.
    num_cops : int
        Количество копов (по умолчанию 1).
    max_turns : int
        Лимит ходов. Если грабитель не пойман за *max_turns* раундов,
        считается, что он выиграл.
    """

    def __init__(
        self,
        graph: nx.Graph,
        num_cops: int = 1,
        max_turns: int = 200,
    ) -> None:
        if graph.is_directed():
            raise ValueError("Cops and Robbers определена для неориентированных графов.")
        if not nx.is_connected(graph):
            raise ValueError("Граф должен быть связным.")
        if num_cops < 1:
            raise ValueError("Нужен хотя бы один коп.")

        self.graph = graph
        self.num_cops = num_cops
        self.max_turns = max_turns
        self.state: GameState | None = None

    # ------------------------------------------------------------------
    # Вспомогательные
    # ------------------------------------------------------------------

    def neighbors_and_self(self, v: int) -> list[int]:
        """Возвращает список допустимых ходов из вершины *v*
        (соседи + остаться на месте)."""
        return [v] + list(self.graph.neighbors(v))

    def _is_caught(self) -> bool:
        return self.state.robber_position in self.state.cop_positions

    # ------------------------------------------------------------------
    # Размещение
    # ------------------------------------------------------------------

    def setup(
        self,
        cop_strategy: Strategy,
        robber_strategy: Strategy,
    ) -> GameState:
        """Начальная расстановка: копы выбирают позиции, затем грабитель."""
        cop_positions = cop_strategy.initial_placement(self)
        assert len(cop_positions) == self.num_cops

        robber_position = robber_strategy.initial_placement(self, cop_positions)

        self.state = GameState(
            graph=self.graph,
            cop_positions=list(cop_positions),
            robber_position=robber_position,
        )
        self.state.history.append(self.state.snapshot())
        return self.state

    # ------------------------------------------------------------------
    # Игровой цикл
    # ------------------------------------------------------------------

    def step(
        self,
        cop_strategy: Strategy,
        robber_strategy: Strategy,
    ) -> GameState:
        """Один раунд: ход копов → проверка → ход грабителя → проверка."""
        if self.state is None:
            raise RuntimeError("Вызовите setup() перед step().")
        if self.state.result != GameResult.IN_PROGRESS:
            return self.state

        # --- ход копов ---
        new_cop_positions = cop_strategy.move_cops(self)
        assert len(new_cop_positions) == self.num_cops
        for i, pos in enumerate(new_cop_positions):
            assert pos in self.neighbors_and_self(self.state.cop_positions[i]), (
                f"Коп {i} не может перейти из {self.state.cop_positions[i]} в {pos}"
            )
        self.state.cop_positions = list(new_cop_positions)

        if self._is_caught():
            self.state.result = GameResult.COPS_WIN
            self.state.turn += 1
            self.state.history.append(self.state.snapshot())
            return self.state

        # --- ход грабителя ---
        new_robber = robber_strategy.move_robber(self)
        assert new_robber in self.neighbors_and_self(self.state.robber_position), (
            f"Грабитель не может перейти из {self.state.robber_position} в {new_robber}"
        )
        self.state.robber_position = new_robber

        self.state.turn += 1
        self.state.history.append(self.state.snapshot())

        if self._is_caught():
            self.state.result = GameResult.COPS_WIN
        elif self.state.turn >= self.max_turns:
            self.state.result = GameResult.ROBBER_WIN

        return self.state

    def play(
        self,
        cop_strategy: Strategy,
        robber_strategy: Strategy,
    ) -> GameState:
        """Полная партия от расстановки до финала."""
        self.setup(cop_strategy, robber_strategy)

        while self.state.result == GameResult.IN_PROGRESS:
            self.step(cop_strategy, robber_strategy)

        return self.state
