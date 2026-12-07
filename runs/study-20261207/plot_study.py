"""Export labeled study figures as PNG and SVG."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from analyze_study import OUT, load
from corpus import ROOT


FIGURES = ROOT / "figures"
COHORTS = {
    "natural_er": "Связные ER",
    "natural_other": "BA, WS, SBM",
    "rare_enrichment": "Обогащённая",
    "reference": "Эталоны",
}
COLORS = ["#245678", "#3B8A7B", "#BF6228", "#72518D"]
MODE = {"ordinary": "Обычные", "lazy": "Ленивые"}
PROTOCOLS = {"iid": "IID", "ood_size": "Новые размеры", "ood_family": "Новые семейства"}
TARGETS = {
    "c": "$c$", "c_L": "$c_L$", "gamma": r"$\gamma$",
    "capture_time_ordinary": "Точное время, обычные",
    "capture_time_lazy": "Точное время, ленивые",
    "capture_probability_ordinary": "Доля поимок, обычные",
    "capture_probability_lazy": "Доля поимок, ленивые",
    "strategy_efficiency_ordinary": "Огр. время, обычные",
    "strategy_efficiency_lazy": "Огр. время, ленивые",
}
GROUPS = {
    "size_density": "Размер\nи плотность", "degree": "Степени", "structural": "Структура",
    "expansion": "Расширение", "coverage": "Покрытие", "expensive": "Сложные\nпризнаки",
}


def task_label(task):
    return TARGETS[task.split("_k2_")[0]]


def export(fig, filename):
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"{filename}.{extension}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def classes():
    df = load(OUT, "count_classes")
    exact = df[(df.status == "exact") & df.target.isin(["c", "c_L"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, target in zip(axes, ("c", "c_L")):
        counts = exact[exact.target == target].groupby(["value", "cohort"]).graphs.sum().unstack()
        counts = counts.reindex(index=[1, 2, 3, 4], columns=COHORTS).fillna(0)
        for offset, (cohort, color) in enumerate(zip(COHORTS, COLORS)):
            keep = counts[cohort] > 0
            bars = ax.bar(counts.index[keep] + (offset-1.5)*.19, counts.loc[keep, cohort], .17,
                          color=color, label=COHORTS[cohort])
            ax.bar_label(bars, labels=[f"{int(x)}" for x in counts.loc[keep, cohort]], fontsize=7, padding=1)
        ax.set(yscale="log", ylim=(.75, 13500), xticks=[1, 2, 3, 4], xlabel="Значение", title=TARGETS[target])
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Число точных меток")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Обычное и ленивое коповые числа по выборкам")
    export(fig, "01_classes")


def price():
    data = load(OUT, "price_by_stratum")
    data = data[data.cohort == "natural_er"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    context = [
        ("cohort+d_bin", "d_bin", "delta_cop_turns", "Реализованная плотность", "Добавка, ходов"),
        ("cohort+n", "n", "win_gap", "Число вершин", "Только обычные выигрывают, %"),
    ]
    for ax, (stratum, field, metric, xlabel, ylabel) in zip(axes, context):
        subset = data[(data.stratum == stratum) & (data.metric == metric) & (data.n_groups >= 10)]
        factor = 100 if metric == "win_gap" else 1
        if field == "d_bin":
            x = np.arange(len(subset))
            ticks, labels = x, ["0–0,15", "0,15–0,25", "0,25–0,35", "0,35–0,50", "0,50–1"]
        else:
            x = subset.n.to_numpy()
            ticks = [10, 16, 24, 32, 44, 56, 72, 100]
            labels = [str(n) for n in ticks]
        y = factor*subset.effect.to_numpy()
        err = factor*np.maximum(0, np.array([subset.effect-subset.ci_low, subset.ci_high-subset.effect]))
        ax.errorbar(x, y, yerr=err, marker="o", color=COLORS[0], capsize=3, linestyle="none")
        ax.set(xlabel=xlabel, ylabel=ylabel, xticks=ticks, xticklabels=labels, ylim=(0, None))
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Цена ленивости при двух копах на связных ER-графах")
    export(fig, "02_laziness")


def strategy():
    data = load(OUT, "strategy_metrics")
    data = data[(data.metric == "restricted") & (data.cohort == "all")]
    robber = ["max_min_distance", "safe_random", "escape_space"]
    columns = [(mode, k) for mode in MODE for k in (1, 2, 3)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained", sharey=True)
    for ax, name in zip(axes, robber):
        block = data[data.robber_policy_id == name].pivot(index="cop_policy_id", columns=["mode", "k"], values="effect")
        block = block.reindex(columns=columns)
        heat = ax.imshow(block.to_numpy(), vmin=0, vmax=24, cmap="YlGnBu", aspect="auto")
        for i, j in np.ndindex(block.shape):
            value = block.iloc[i, j]
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if value > 15 else "#14232D")
        ax.set(yticks=np.arange(len(block)), yticklabels=block.index, xticks=range(6),
               xticklabels=["О1", "О2", "О3", "Л1", "Л2", "Л3"], title=name)
        ax.axvline(2.5, color="white", linewidth=1.5)
        ax.tick_params(axis="y", labelsize=8, length=0)
    fig.colorbar(heat, ax=axes, label="Ограниченное среднее число ходов")
    fig.suptitle("Сравнение стратегий при разном числе копов и горизонте 24 хода")
    export(fig, "03_strategies")


def dynamics():
    d = load(OUT, "pilot_dynamics_trajectory")
    d = d[(d.metric == "controlled_fraction") & (d.cop_policy_id == "safe_space") &
          (d.robber_policy_id == "max_min_distance") & (d.round_index <= 12) & (d.n_groups >= 5)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for (mode, group), color in zip(d.groupby("mode", sort=False), COLORS):
        axes[0].plot(group.round_index, 100*group.effect, marker="o", markersize=3, label=MODE[mode], color=color)
        axes[0].fill_between(group.round_index, 100*group.ci_low, 100*group.ci_high, color=color, alpha=.14)
        axes[1].step(group.round_index, group.n_groups, where="post", label=MODE[mode], color=color)
    axes[0].set(ylabel="Доля контролируемых вершин, %")
    axes[1].set(ylabel="Графы в продолжающихся партиях")
    for ax in axes:
        ax.set(xlabel="Ход команды копов")
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(frameon=False)
    fig.suptitle("Траектории safe_space против max_min_distance в пилоте")
    export(fig, "04_dynamics")


def machine_learning():
    d = load(OUT, "ml_test_vs_dummy")
    d = d[(d.cohort == "all") & d.model_type.isin(["tabular", "gnn"]) & (d.comparator_mae > 0)].copy()
    d["skill"] = 100*(1-d.mae/d.comparator_mae)
    d["task"] = d.task_id.map(task_label)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained", sharey=True)
    for ax, (method, name) in zip(axes, [("tabular", "Классические модели"), ("gnn", "GNN")]):
        grid = d[d.model_type == method].pivot(index="task", columns="protocol", values="skill")
        grid = grid.reindex(index=list(TARGETS.values()), columns=PROTOCOLS)
        heat = ax.imshow(grid.to_numpy(), vmin=-100, vmax=100, cmap="RdBu", aspect="auto")
        for row, col in np.ndindex(grid.shape):
            val = grid.iloc[row, col]
            ax.text(col, row, f"{val:+.0f}%" if np.isfinite(val) else "—", ha="center", va="center",
                    color="white" if abs(val) >= 70 else "#14232D", fontsize=8)
        ax.set(yticks=range(len(grid)), yticklabels=grid.index, xticks=range(3),
               xticklabels=[PROTOCOLS[i] for i in grid.columns], title=name)
        ax.tick_params(axis="x", labelrotation=18)
    fig.colorbar(heat, ax=axes, label="Снижение MAE против Dummy, %")
    fig.suptitle("Качество предсказаний на удержанных графах")
    export(fig, "05_ml")


def attribution():
    p = load(OUT, "ml-expensive_permutation_importance")
    p = p[(p.level == "group") & (p.model_id == "iid_lightgbm_all")].copy()
    p["task"] = p.task_id.map(task_label)
    grid = p.pivot(index="task", columns="feature", values="effect").reindex(index=list(TARGETS.values()), columns=GROUPS)
    # Normalize each task by its strongest positive change to display all target units in one chart.
    peak = grid.clip(lower=0).max(axis=1).replace(0, np.nan)
    show = grid.div(peak, axis=0).clip(-1, 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.7), layout="constrained")
    heat = ax.imshow(show.to_numpy(), vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    for row, col in np.ndindex(grid.shape):
        val = grid.iloc[row, col]
        ax.text(col, row, f"{val:+.3f}" if np.isfinite(val) else "—", ha="center", va="center",
                color="white" if abs(show.iloc[row, col]) >= .75 else "#14232D", fontsize=7)
    ax.set(yticks=range(len(grid)), yticklabels=grid.index, xticks=range(len(grid.columns)),
           xticklabels=[GROUPS[i] for i in grid.columns])
    ax.tick_params(axis="x", labelsize=8, pad=5)
    fig.colorbar(heat, ax=ax, label="Изменение MAE относительно максимума в строке")
    ax.set_title("Перестановочная важность групп в LightGBM на валидации IID")
    export(fig, "06_importance")


def selector():
    d = load(OUT, "selector_paired_effects")
    d = d[(d.cohort == "all") & (d.metric == "restricted_turns")]
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    positions = np.arange(len(PROTOCOLS))
    for i, (mode, color) in enumerate(zip(MODE, COLORS)):
        rows = d[d["mode"] == mode].set_index("protocol").reindex(PROTOCOLS)
        err = np.maximum(0, [rows.effect-rows.ci_low, rows.ci_high-rows.effect])
        ax.errorbar(rows.effect, positions + (i-.5)*.2, xerr=err,
                    fmt="o", capsize=3, color=color, label=MODE[mode])
    ax.axvline(0, color="#53646E", linewidth=1)
    ax.set(yticks=positions, yticklabels=list(PROTOCOLS.values()), xlabel="Ограниченное время ML минус фиксированное, ходов")
    ax.grid(axis="x", alpha=.25)
    ax.legend(frameon=False)
    ax.set_title("Адаптивный выбор стратегии на удержанных графах")
    export(fig, "07_selector")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 9, "axes.titlesize": 10, "svg.fonttype": "none"})
    classes()
    price()
    strategy()
    dynamics()
    machine_learning()
    attribution()
    selector()
