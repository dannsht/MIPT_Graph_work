"""Headless PNG/SVG figures for the numeric report tables."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def save_figure(figure, output, name):
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(output / f"{name}.{extension}", dpi=160)
    plt.close(figure)


def _empty(axis, text):
    axis.text(0.5, 0.5, text, ha="center", va="center", transform=axis.transAxes)
    axis.set_xticks([])
    axis.set_yticks([])


def plot_report(output, graphs, coverage, comparisons, capture_grid, strategy, exact):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for axis, key, title in zip(axes, ("c", "c_L"), ("Ordinary", "Lazy")):
        values = [row[key] for row in graphs if row[key] is not None]
        if values:
            axis.hist(values, bins=range(min(values), max(values) + 2), align="left", rwidth=0.8)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            _empty(axis, "No exact labels")
        axis.set(xlabel="Minimum cop count", ylabel="Unique labeled graphs", title=title)
    save_figure(figure, output, "cop_number_distribution")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, mode in zip(axes, ("ordinary", "lazy")):
        erdos = [row for row in coverage if row["mode"] == mode and row["graph_family"] == "erdos_renyi"
                 and row["n_accepted"] and row["p_requested"] is not None]
        if erdos:
            for alpha in sorted({row["alpha_requested"] for row in erdos}, key=str):
                group = [row for row in erdos if row["alpha_requested"] == alpha]
                values = axis.scatter([row["n_requested"] for row in group], [row["p_requested"] for row in group],
                                      c=[row["coverage_exact"] for row in group], cmap="viridis", vmin=0, vmax=1,
                                      marker="o" if alpha is None else "s", label="Fixed p" if alpha is None else f"α = {alpha:g}",
                                      edgecolors="white", s=[30 + min(100, 4 * row["n_accepted"]) for row in group])
            figure.colorbar(values, ax=axis, label="Exact-label fraction")
            axis.legend(fontsize=8, loc="best")
        else:
            _empty(axis, "No accepted G(n,p) samples")
        axis.set(xlabel="Vertices", ylabel="Requested p", title=mode.capitalize())
    save_figure(figure, output, "label_coverage")

    for kind in ("same_k", "minimum_k"):
        figure, axes = plt.subplots(1, 2, figsize=(9, 4))
        rows = [row for row in comparisons if row["comparison_type"] == kind and row["delta_cop_turns"] is not None]
        if rows:
            x = [row["ordinary_cop_turns"] for row in rows]
            y = [row["lazy_cop_turns"] for row in rows]
            limit = max(1, max(x), max(y))
            axes[0].plot([0, limit], [0, limit], linestyle="--", color="0.5")
            axes[0].scatter(x, y, alpha=0.45)
            groups = sorted({row["n_vertices"] for row in rows})
            axes[1].boxplot([[row["delta_cop_turns"] for row in rows if row["n_vertices"] == n] for n in groups])
            axes[1].set_xticks(range(1, len(groups) + 1), labels=groups)
            axes[1].axhline(0, color="0.5", linestyle="--")
        else:
            for axis in axes:
                _empty(axis, "No finite pairs")
        axes[0].set(xlabel="Ordinary cop turns", ylabel="Lazy cop turns", title=f"Unique graph pairs · {len(rows)}")
        axes[1].set(xlabel="Vertex count", ylabel="Lazy minus ordinary cop turns")
        save_figure(figure, output, f"capture_{kind}")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, kind in zip(axes, ("same_k", "minimum_k")):
        rows = [row for row in capture_grid if row["comparison_type"] == kind and row["graph_family"] == "erdos_renyi"
                and row["n_paired_finite"] and row["p_requested"] is not None]
        groups = {}
        for row in rows:
            density = ("p", row["p_requested"]) if row["alpha_requested"] is None else ("α", row["alpha_requested"])
            key = *density, row["k_ordinary"], row["k_lazy"]
            groups.setdefault(key, []).append(row)
        for (symbol, value, k_ord, k_lazy), group in sorted(groups.items()):
            group.sort(key=lambda row: row["n_requested"])
            axis.plot([row["n_requested"] for row in group], [row["mean_delta"] for row in group], marker="o",
                      alpha=0.75, label=f"{symbol}={value:g} · {k_ord}/{k_lazy}")
        if groups and len(groups) <= 12:
            axis.legend(fontsize=7)
        if not groups:
            _empty(axis, "No finite G(n,p) pairs")
        else:
            axis.set_xticks(sorted({row["n_requested"] for row in rows}))
            if all(row["mean_delta"] == 0 for row in rows):
                axis.set_ylim(-0.5, 0.5)
        axis.set(xlabel="Vertices", ylabel="Mean paired difference (cop turns)",
                 title="Same k" if kind == "same_k" else "Minimum k by mode")
    save_figure(figure, output, "capture_by_grid")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    policies = sorted({row["cop_policy_id"] for row in strategy})
    for axis, mode in zip(axes, ("ordinary", "lazy")):
        rows = [row for row in strategy if row["mode"] == mode and row["capture_fraction"] is not None]
        if rows:
            for k in sorted({row["k"] for row in rows}):
                group = [row for row in rows if row["k"] == k]
                axis.scatter([policies.index(row["cop_policy_id"]) for row in group],
                             [row["capture_fraction"] for row in group], alpha=0.45, label=f"k={k}")
            axis.set_xticks(range(len(policies)), labels=policies, rotation=35, ha="right")
            axis.set_ylim(-0.02, 1.02)
            axis.legend()
        else:
            _empty(axis, "No completed episodes")
        axis.set(title=mode.capitalize(), ylabel="Fraction captured at the configured horizon")
    save_figure(figure, output, "strategy_effectiveness")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, field, label, factor in (
        (axes[0], "wall_s", "Worker time (s)", 1),
        (axes[1], "peak_rss_bytes", "Observed worker RSS (MiB)", 1024 ** 2),
    ):
        for solver in sorted({row["solver_id"] for row in exact}):
            rows = [row for row in exact if row["solver_id"] == solver and row["status"] == "completed"
                    and row["states_estimated"] and row[field] and row[field] > 0]
            if rows:
                axis.scatter([row["states_estimated"] for row in rows], [row[field] / factor for row in rows],
                             alpha=0.45, label=solver)
        if axis.has_data():
            axis.set(xscale="log", yscale="log")
            axis.legend(fontsize=8)
        else:
            _empty(axis, "No measured solver tasks")
        axis.set(xlabel="Estimated state count", ylabel=label)
    save_figure(figure, output, "solver_resources")
