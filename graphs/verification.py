"""Верификация свойств случайных графов: связность, фазовый переход,
корреляция с теоретической моделью Эрдёша—Реньи G(n, p).

Теоретические факты
-------------------
- Порог связности: p_c = ln(n) / n.
  При p < p_c граф почти наверное несвязен, при p > p_c — связен (n → ∞).
- Средняя степень: <k> = (n − 1) · p.
- Число рёбер: E[m] = C(n,2) · p = n(n−1)/2 · p.
- Размер гигантской компоненты: при p > 1/n появляется компонента O(n).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .generators import generate_graph


# ======================================================================
# 1. Верификация связности
# ======================================================================


@dataclass
class ConnectivityVerification:
    """Результат проверки связности графа."""

    n: int
    p: float
    is_connected: bool
    num_components: int
    largest_component_size: int
    largest_component_fraction: float
    threshold_p: float  # ln(n)/n
    p_over_threshold: float  # p / threshold — насколько p выше/ниже порога
    verdict: str


def verify_connectivity(G: nx.Graph, p: float) -> ConnectivityVerification:
    """Проверяет связность графа и сравнивает с теоретическим порогом.

    Parameters
    ----------
    G : nx.Graph
        Неориентированный граф.
    p : float
        Вероятность ребра, использованная при генерации.
    """
    n = G.number_of_nodes()
    if n <= 1:
        return ConnectivityVerification(
            n=n, p=p, is_connected=True, num_components=1 if n == 1 else 0,
            largest_component_size=n, largest_component_fraction=1.0,
            threshold_p=0.0, p_over_threshold=float("inf"),
            verdict="Тривиальный граф (n ≤ 1).",
        )

    threshold = math.log(n) / n
    connected = nx.is_connected(G)
    comps = list(nx.connected_components(G))
    largest = max(len(c) for c in comps)

    ratio = p / threshold if threshold > 0 else float("inf")

    if connected:
        if ratio >= 1.0:
            verdict = (
                f"Граф СВЯЗЕН. p/p_c = {ratio:.2f} ≥ 1 — согласуется с теорией."
            )
        else:
            verdict = (
                f"Граф СВЯЗЕН, хотя p/p_c = {ratio:.2f} < 1. "
                f"Возможно при конечном n (эффект конечного размера)."
            )
    else:
        if ratio < 1.0:
            verdict = (
                f"Граф НЕСВЯЗЕН. p/p_c = {ratio:.2f} < 1 — согласуется с теорией."
            )
        else:
            verdict = (
                f"Граф НЕСВЯЗЕН, хотя p/p_c = {ratio:.2f} ≥ 1. "
                f"Необычно, но возможно при конечном n."
            )

    return ConnectivityVerification(
        n=n, p=p, is_connected=connected,
        num_components=len(comps),
        largest_component_size=largest,
        largest_component_fraction=largest / n,
        threshold_p=threshold,
        p_over_threshold=ratio,
        verdict=verdict,
    )


# ======================================================================
# 2. Точка фазового перехода
# ======================================================================


@dataclass
class PhaseTransitionResult:
    """Результат анализа фазового перехода."""

    n: int
    p_values: list[float]
    connectivity_fractions: list[float]   # доля связных графов
    largest_component_fracs: list[float]  # средний размер крупнейшей компоненты / n
    theoretical_threshold: float          # ln(n)/n
    estimated_threshold: float            # p, при которой доля связных ≈ 0.5
    num_trials: int


def find_phase_transition(
    n: int,
    *,
    num_points: int = 30,
    num_trials: int = 50,
    p_min: float | None = None,
    p_max: float | None = None,
    seed: int = 42,
) -> PhaseTransitionResult:
    """Находит точку фазового перехода связности для G(n, p).

    Генерирует серию графов для разных значений p и измеряет
    долю связных графов и средний размер гигантской компоненты.

    Parameters
    ----------
    n : int
        Число вершин.
    num_points : int
        Количество значений p для проверки.
    num_trials : int
        Количество графов на каждое значение p.
    p_min, p_max : float, optional
        Диапазон p. По умолчанию [0.2·ln(n)/n, 3·ln(n)/n].
    seed : int
        Базовое зерно ГСЧ.
    """
    threshold = math.log(n) / n

    if p_min is None:
        p_min = max(0.0, 0.2 * threshold)
    if p_max is None:
        p_max = min(1.0, 3.0 * threshold)

    p_values = np.linspace(p_min, p_max, num_points).tolist()
    connectivity_fracs = []
    largest_comp_fracs = []

    for i, p in enumerate(p_values):
        connected_count = 0
        lc_sum = 0.0
        for t in range(num_trials):
            G = generate_graph(n, p, seed=seed + i * num_trials + t)
            if nx.is_connected(G):
                connected_count += 1
            comps = list(nx.connected_components(G))
            lc_sum += max(len(c) for c in comps) / n
        connectivity_fracs.append(connected_count / num_trials)
        largest_comp_fracs.append(lc_sum / num_trials)

    # Оценка порога: интерполяция p при connectivity_fraction ≈ 0.5
    estimated = threshold  # fallback
    for i in range(len(connectivity_fracs) - 1):
        f0, f1 = connectivity_fracs[i], connectivity_fracs[i + 1]
        if f0 <= 0.5 <= f1:
            # Линейная интерполяция
            t = (0.5 - f0) / (f1 - f0) if f1 != f0 else 0.5
            estimated = p_values[i] + t * (p_values[i + 1] - p_values[i])
            break

    return PhaseTransitionResult(
        n=n,
        p_values=p_values,
        connectivity_fractions=connectivity_fracs,
        largest_component_fracs=largest_comp_fracs,
        theoretical_threshold=threshold,
        estimated_threshold=estimated,
        num_trials=num_trials,
    )


# ======================================================================
# 3. Корреляция с теоретической моделью
# ======================================================================


@dataclass
class TheoreticalCorrelation:
    """Результат сравнения случайного графа с теорией Эрдёша—Реньи."""

    n: int
    p: float
    num_trials: int
    # Число рёбер
    expected_edges: float
    observed_mean_edges: float
    edges_relative_error: float
    # Средняя степень
    expected_avg_degree: float
    observed_mean_avg_degree: float
    degree_relative_error: float
    # Связность
    expected_connected_prob: float  # аппроксимация
    observed_connected_fraction: float
    # Распределение степеней: корреляция Пирсона между
    # наблюдаемым и теоретическим (биномиальным) распределениями
    degree_distribution_correlation: float
    verdict: str


def check_theoretical_correlation(
    n: int,
    p: float,
    *,
    num_trials: int = 100,
    seed: int = 42,
) -> TheoreticalCorrelation:
    """Проверяет соответствие генерируемых графов теории G(n, p).

    Сравнивает наблюдаемые характеристики с теоретическими предсказаниями:
    - Среднее число рёбер vs E[m] = C(n,2)·p
    - Средняя степень vs (n-1)·p
    - Доля связных графов vs P(connected) ≈ e^{-n·e^{-(n-1)p}}
    - Распределение степеней vs Binomial(n-1, p)

    Parameters
    ----------
    n : int
        Число вершин.
    p : float
        Вероятность ребра.
    num_trials : int
        Количество графов для статистики.
    seed : int
        Базовое зерно ГСЧ.
    """
    from scipy import stats

    expected_edges = n * (n - 1) / 2 * p
    expected_avg_degree = (n - 1) * p

    # Аппроксимация вероятности связности (асимптотическая формула)
    lam = n * math.exp(-(n - 1) * p)
    expected_connected_prob = math.exp(-lam) if lam < 700 else 0.0

    edge_counts = []
    avg_degrees = []
    connected_count = 0
    degree_counts = np.zeros(n, dtype=float)  # degree_counts[k] = сколько раз встретили степень k

    for t in range(num_trials):
        G = generate_graph(n, p, seed=seed + t)
        m = G.number_of_edges()
        edge_counts.append(m)

        degrees = [d for _, d in G.degree()]
        avg_degrees.append(np.mean(degrees))

        if nx.is_connected(G):
            connected_count += 1

        for d in degrees:
            if d < n:
                degree_counts[d] += 1

    # Нормируем наблюдаемое распределение степеней
    total_nodes = num_trials * n
    observed_dist = degree_counts / total_nodes

    # Теоретическое распределение: Binomial(n-1, p)
    k_values = np.arange(n)
    theoretical_dist = stats.binom.pmf(k_values, n - 1, p)

    # Корреляция Пирсона (только по ненулевым значениям)
    mask = (observed_dist > 0) | (theoretical_dist > 1e-10)
    if mask.sum() > 1:
        corr, _ = stats.pearsonr(observed_dist[mask], theoretical_dist[mask])
    else:
        corr = 1.0

    obs_mean_edges = np.mean(edge_counts)
    obs_mean_degree = np.mean(avg_degrees)

    edges_re = abs(obs_mean_edges - expected_edges) / expected_edges if expected_edges > 0 else 0.0
    degree_re = abs(obs_mean_degree - expected_avg_degree) / expected_avg_degree if expected_avg_degree > 0 else 0.0

    # Вердикт
    issues = []
    if edges_re > 0.05:
        issues.append(f"число рёбер отклоняется на {edges_re:.1%}")
    if degree_re > 0.05:
        issues.append(f"средняя степень отклоняется на {degree_re:.1%}")
    if corr < 0.95:
        issues.append(f"корреляция распределения степеней = {corr:.3f} < 0.95")

    if not issues:
        verdict = (
            f"Генератор СООТВЕТСТВУЕТ теории G(n,p). "
            f"Корреляция степеней = {corr:.4f}, "
            f"отклонение рёбер = {edges_re:.2%}, степеней = {degree_re:.2%}."
        )
    else:
        verdict = "ОБНАРУЖЕНЫ РАСХОЖДЕНИЯ: " + "; ".join(issues) + "."

    return TheoreticalCorrelation(
        n=n, p=p, num_trials=num_trials,
        expected_edges=expected_edges,
        observed_mean_edges=obs_mean_edges,
        edges_relative_error=edges_re,
        expected_avg_degree=expected_avg_degree,
        observed_mean_avg_degree=obs_mean_degree,
        degree_relative_error=degree_re,
        expected_connected_prob=expected_connected_prob,
        observed_connected_fraction=connected_count / num_trials,
        degree_distribution_correlation=corr,
        verdict=verdict,
    )
