"""Вычисление cop number графа.

Cop number — минимальное число копов, при котором существует
гарантированно выигрышная стратегия, независимо от действий грабителя.

Алгоритмы
---------
- ``is_cop_win``  — проверка, является ли граф cop-win (cop number = 1)
  через последовательное удаление «corner»-вершин (dismantling).
- ``compute_cop_number_bruteforce`` — полный перебор по пространству
  состояний для малых графов.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import networkx as nx


def _closed_neighborhood(G: nx.Graph, v: int) -> set[int]:
    """N[v] = {v} ∪ N(v)."""
    return {v} | set(G.neighbors(v))


def is_cop_win(G: nx.Graph) -> bool:
    """Проверяет, является ли граф cop-win (cop number = 1).

    Граф является cop-win тогда и только тогда, когда он *dismantlable*:
    можно последовательно удалять «corner»-вершины до одной.

    Вершина u — corner, если существует вершина v такая, что N[u] ⊆ N[v].
    """
    H = G.copy()

    while H.number_of_nodes() > 1:
        corner = _find_corner(H)
        if corner is None:
            return False
        H.remove_node(corner)

    return True


def _find_corner(G: nx.Graph) -> int | None:
    """Найти corner-вершину: u, для которой ∃v: N[u] ⊆ N[v]."""
    nodes = list(G.nodes())
    neighborhoods = {v: _closed_neighborhood(G, v) for v in nodes}

    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            if neighborhoods[u] <= neighborhoods[v]:
                return u
    return None


def compute_cop_number_bruteforce(G: nx.Graph, max_cops: int = 4) -> int:
    """Вычислить cop number полным перебором (для малых графов).

    Для каждого k от 1 до *max_cops* проверяем, могут ли k копов
    гарантированно поймать грабителя, через BFS по пространству
    состояний (product graph).

    Состояние: (позиции копов (tuple), позиция грабителя, чей ход).
    «Выигрышное для копов» — грабитель на позиции копа.

    Обратный BFS от выигрышных состояний.
    """
    n = G.number_of_nodes()
    if n <= 1:
        return 0

    if is_cop_win(G):
        return 1

    nodes = list(G.nodes())
    adj = {v: list(G.neighbors(v)) + [v] for v in nodes}

    for k in range(2, max_cops + 1):
        if _cops_can_win(nodes, adj, k):
            return k

    return max_cops + 1  # нижняя оценка


def _cops_can_win(nodes: list[int], adj: dict, k: int) -> bool:
    """Проверяет, могут ли k копов выиграть (BFS по пространству состояний).

    Состояния делятся на два типа:
    - COP_TURN:    ход копов  → копы выигрывают, если ∃ ход в выигрышное состояние
    - ROBBER_TURN: ход грабителя → копы выигрывают, если ∀ ходы грабителя ведут
                   в выигрышное состояние

    Обратный BFS (backward induction) от терминальных выигрышных позиций.
    """
    from collections import deque

    COP_TURN = 0
    ROBBER_TURN = 1

    cop_configs = list(combinations_with_replacement(nodes, k))

    # Количество ходов грабителя из данного состояния (для ROBBER_TURN)
    robber_degree = {v: len(adj[v]) for v in nodes}

    # remaining[state] — сколько ходов грабителя ещё не помечены как выигрышные
    # (используется только для ROBBER_TURN состояний)
    winning: set[tuple] = set()
    remaining: dict[tuple, int] = {}
    queue: deque[tuple] = deque()

    # Инициализация: все состояния, где грабитель пойман
    for cops in cop_configs:
        cops_set = set(cops)
        for r in nodes:
            if r in cops_set:
                for turn in (COP_TURN, ROBBER_TURN):
                    state = (cops, r, turn)
                    winning.add(state)
                    queue.append(state)

    # Подсчёт remaining для ROBBER_TURN
    for cops in cop_configs:
        for r in nodes:
            state = (cops, r, ROBBER_TURN)
            if state not in winning:
                remaining[state] = robber_degree[r]

    # Обратный BFS
    while queue:
        state = queue.popleft()
        cops, r, turn = state

        if turn == COP_TURN:
            # Предшественники — это ROBBER_TURN состояния, где грабитель мог
            # попасть в r из какой-то соседней вершины
            for r_prev in adj[r]:
                prev_state = (cops, r_prev, ROBBER_TURN)
                if prev_state in winning:
                    continue
                remaining[prev_state] -= 1
                if remaining[prev_state] == 0:
                    winning.add(prev_state)
                    queue.append(prev_state)
        else:
            # turn == ROBBER_TURN
            # Предшественники — COP_TURN состояния, где копы могли
            # перейти из некоторой конфигурации в текущую
            for prev_cops in _cop_predecessor_configs(cops, adj, k):
                prev_state = (prev_cops, r, COP_TURN)
                if prev_state not in winning:
                    winning.add(prev_state)
                    queue.append(prev_state)

    # Копы выигрывают, если для ЛЮБОГО начального размещения грабителя
    # существует конфигурация копов такая, что (cops, r, COP_TURN) ∈ winning
    for r in nodes:
        found = False
        for cops in cop_configs:
            if (cops, r, COP_TURN) in winning:
                found = True
                break
        if not found:
            return False
    return True


def _cop_predecessor_configs(
    cops: tuple, adj: dict, k: int
) -> list[tuple]:
    """Генерирует все конфигурации копов, из которых можно перейти в *cops*
    за один ход (каждый коп мог прийти из соседней вершины или остаться)."""
    options = [adj[c] for c in cops]
    result = []
    _cartesian(options, 0, [], result)
    return [tuple(sorted(cfg)) for cfg in result]


def _cartesian(options, idx, current, result):
    if idx == len(options):
        result.append(list(current))
        return
    for val in options[idx]:
        current.append(val)
        _cartesian(options, idx + 1, current, result)
        current.pop()
