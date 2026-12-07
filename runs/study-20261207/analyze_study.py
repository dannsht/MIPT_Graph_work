"""Reproduce the study's graph-clustered summaries and tests from the CSV exports."""

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control, rankdata

from copsrobbers.identity import seed

from corpus import REPO, ROOT, SEED


OUT = ROOT / "analysis"
DATA = ROOT / "dataset"
GAME = {"captured", "proven_policy_cycle", "turn_limit"}
BOOTSTRAPS = 1500
PERMUTATIONS = 1999


def load(directory, name, **options):
    return pd.read_csv(directory / f"{name}.csv", low_memory=False, **options)


def save(name, value):
    OUT.mkdir(exist_ok=True)
    if not isinstance(value, pd.DataFrame):
        value = pd.DataFrame(value)
    value.to_csv(OUT / f"{name}.csv", index=False)
    return value


def rng(*keys):
    return np.random.default_rng(seed(SEED, "study_analysis", tuple(map(str, keys))))


def effect(values, key, *, paired=False):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n_groups=0, effect=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    random = rng(key)
    samples = np.concatenate([
        x[random.integers(0, len(x), (min(100, BOOTSTRAPS - start), len(x)))].mean(axis=1)
        for start in range(0, BOOTSTRAPS, 100)
    ])
    lo, hi = np.quantile(samples, [.025, .975])
    p = binomtest(int((x > 0).sum()), int((x != 0).sum()), .5).pvalue if paired and (x != 0).any() else 1.0
    return dict(n_groups=len(x), effect=x.mean(), ci_low=lo, ci_high=hi, p=p if paired else np.nan,
                n_positive=int((x > 0).sum()), n_negative=int((x < 0).sum()))


def adjust(records, name):
    frame = pd.DataFrame(records)
    frame["q_bh"] = np.nan
    valid = frame.p.notna()
    if valid.any():
        frame.loc[valid, "q_bh"] = false_discovery_control(frame.loc[valid, "p"].to_numpy())
    return save(name, frame)


def wilson(success, total):
    if not total:
        return (np.nan, np.nan, np.nan)
    rate = success / total
    interval = binomtest(int(success), int(total)).proportion_ci(method="wilson")
    return rate, interval.low, interval.high


def graph_data():
    graphs = load(DATA, "graph_dataset")
    labels = load(DATA, "cohorts")
    graphs = graphs.merge(labels, on="graph_id", validate="one_to_one")
    assert (graphs.n_vertices == graphs.n).all()
    eligible = (graphs.c_status == "exact") & (graphs.c_L_status == "exact")
    graphs["delta_count"] = (graphs.c_L - graphs.c).where(eligible)
    graphs["gap_positive"] = (graphs.delta_count > 0).where(eligible).astype(float)
    graphs["d_bin"] = pd.cut(graphs.density, [0, .15, .25, .35, .50, 1.001], right=False)
    for level in ("p", "alpha"):
        graphs[level] = graphs[level].fillna(-1)
    return graphs


def price(graphs):
    # One row per resolved graph and comparison in the exact export.
    times = load(DATA, "capture_comparison")
    known = {"copwin", "not_copwin"}
    times["both_win_status_known"] = times.ordinary_status.isin(known) & times.lazy_status.isin(known)
    times["win_gap"] = ((times.ordinary_status == "copwin") & (times.lazy_status == "not_copwin")).where(
        times.both_win_status_known).astype(float)
    same = times.loc[times.comparison_type == "same_k"]
    assert (same.delta_cop_turns.dropna() >= 0).all()
    assert not ((same.ordinary_status == "not_copwin") & (same.lazy_status == "copwin")).any()
    fixed = same[same.k_ordinary == 2].set_index("graph_id")
    graphs = graphs.join(fixed[["delta_cop_turns", "win_gap", "ordinary_status", "lazy_status"]], on="graph_id",
                         validate="one_to_one")
    display = graphs.assign(p=graphs.p.mask(graphs.p < 0), alpha=graphs.alpha.mask(graphs.alpha < 0))
    save("price_graphs", display[["graph_id", "group_id", "cohort", "source", "n", "p", "alpha", "density", "d_bin",
                                  "c", "c_L", "gamma", "c_status", "c_L_status", "gamma_status", "delta_count",
                                  "gap_positive", "delta_cop_turns", "win_gap", "ordinary_status", "lazy_status"]])
    distributions = []
    for (cohort, source), subset in graphs.groupby(["cohort", "source"], observed=True):
        for target in ("c", "c_L", "gamma"):
            for (status, value), group in subset.groupby([f"{target}_status", target], dropna=False):
                distributions.append(dict(cohort=cohort, source=source, target=target, status=status,
                                          value=value, graphs=len(group), n_groups=group.group_id.nunique()))
    save("count_classes", distributions)

    metrics = ["gap_positive", "delta_count", "delta_cop_turns", "win_gap"]
    rows = []
    for keys in (["cohort"], ["cohort", "n"], ["cohort", "d_bin"], ["cohort", "n", "d_bin"],
                 ["cohort", "source", "n", "p", "alpha"]):
        for label, subset in graphs.groupby(keys, observed=True, dropna=False):
            context = dict(zip(keys, label if isinstance(label, tuple) else (label,)))
            if "p" in context:
                context["p_requested"] = context.pop("p")
                context["alpha_requested"] = context.pop("alpha")
            for metric in metrics:
                # Choose a deterministic representative among isomorphic resolved rows for individual rates.
                independent = subset.dropna(subset=[metric]).sort_values("graph_id").drop_duplicates("group_id")
                if metric in {"gap_positive", "win_gap"}:
                    value, low, high = wilson(independent[metric].sum(), len(independent))
                    result = dict(effect=value, ci_low=low, ci_high=high, n_groups=len(independent))
                else:
                    result = effect(independent[metric], ("price", context, metric))
                rows.append(dict(stratum="+".join(keys), metric=metric, graph_count=len(subset),
                                 graph_count_resolved=int(subset[metric].notna().sum()), **context, **result))
    strata = pd.DataFrame(rows)
    for column in ("p_requested", "alpha_requested"):
        strata[column] = strata[column].mask(strata[column] < 0)
    save("price_by_stratum", strata)
    separate = []
    source_info = graphs[["graph_id", "cohort", "group_id"]]
    for label, subset in times.merge(source_info, on="graph_id", validate="many_to_one").groupby(
        ["cohort", "comparison_type", "k_ordinary", "k_lazy"], observed=True
    ):
        grouped = subset.groupby("group_id").delta_cop_turns.mean().dropna()
        separate.append(dict(zip(("cohort", "comparison", "k_ordinary", "k_lazy"), label), graphs=len(subset),
                             n_finite=int(subset.delta_cop_turns.notna().sum()),
                             **effect(grouped, ("exact_capture", label))))
    save("exact_capture_differences", separate)

    features = load(DATA, "features_structural", usecols=[
        "graph_id", "diameter", "algebraic_connectivity", "transitivity", "community_modularity"])
    coverage = load(DATA, "features_coverage_vertices", usecols=["graph_id", "best_two_coverage_fraction"])
    natural = graphs[graphs.cohort == "natural_er"].merge(features, on="graph_id", suffixes=("", "_group"),
                                                         validate="one_to_one")
    natural = natural.merge(coverage, on="graph_id", validate="one_to_one")
    associations = []
    for metric in ("gap_positive", "delta_cop_turns", "win_gap"):
        for feature in ("n", "density", "diameter_group", "algebraic_connectivity", "transitivity",
                        "community_modularity", "best_two_coverage_fraction"):
            strata = ["source", "p", "alpha"] if feature == "n" else ["source", "n", "p", "alpha"]
            associations.append(dict(metric=metric, feature=feature, strata="+".join(strata),
                                     **association(natural, metric, feature, strata)))
    adjust(associations, "price_associations")
    return graphs


def association(frame, outcome, feature, strata):
    df = frame.dropna(subset=[outcome, feature]).sort_values("graph_id").drop_duplicates("group_id")
    df = df.groupby(strata, observed=True).filter(lambda grp: len(grp) >= 4).reset_index(drop=True)
    if df.empty:
        return dict(n_groups=0, blocks=0, effect=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    blocks = list(df.groupby(strata, observed=True, sort=True).indices.values())
    x, y = rankdata(df[feature]), rankdata(df[outcome])
    random = rng("association", feature, outcome)
    cross = np.zeros(PERMUTATIONS)
    bootstrap = np.zeros((3, BOOTSTRAPS))
    for i in blocks:
        x_values, y_values = x[i], y[i]
        x[i], y[i] = x_values - x_values.mean(), y_values - y_values.mean()
        order = random.random((PERMUTATIONS, len(i))).argsort(axis=1)
        cross += np.sum(x[i] * y[i][order], axis=1)
        draws = random.integers(0, len(i), (BOOTSTRAPS, len(i)))
        a, b = x[i][draws], y[i][draws]
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        bootstrap += np.array([(a*b).sum(axis=1), (a*a).sum(axis=1), (b*b).sum(axis=1)])
    observed = x @ y
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    if not norm:
        return dict(n_groups=len(df), blocks=len(blocks), effect=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    usable = (bootstrap[1] > 0) & (bootstrap[2] > 0)
    sampled = bootstrap[0, usable]/np.sqrt(bootstrap[1, usable]*bootstrap[2, usable])
    lo, hi = np.quantile(sampled, [.025, .975]) if len(sampled) else (np.nan, np.nan)
    p = ((np.abs(cross) >= abs(observed) - 1e-10).sum()+1)/(PERMUTATIONS+1)
    return dict(n_groups=len(df), blocks=len(blocks), effect=observed/norm, ci_low=lo, ci_high=hi, p=p)


def games(graphs):
    directory = ROOT / "strategies" / "data"
    raw = load(directory, "episodes").merge(graphs[["graph_id", "group_id", "cohort", "n"]], on="graph_id",
                                            validate="many_to_one")
    assert raw.groupby("pair_id")[["placement_seed", "initial_cops_json", "initial_robber", "robber_seed"]].nunique().max().max() == 1
    counts = raw.groupby(["mode", "k", "cop_policy_id", "robber_policy_id", "outcome"]).size().rename("episodes")
    save("strategy_outcomes", counts.reset_index())
    valid = raw[raw.outcome.isin(GAME)].copy()
    valid["captured"] = (valid.outcome == "captured").astype(int)
    valid["restricted"] = valid.capture_time_cop_turns.fillna(valid.turn_limit)
    dyn = load(directory, "episode_dynamics")
    valid = valid.merge(dyn, on="episode_id", validate="one_to_one")
    keys = ["mode", "k", "cop_policy_id", "robber_policy_id"]
    # Graph-specific means keep repeated starts and policy variants from inflating effective sample counts.
    means = []
    metrics = ["captured", "restricted", "capture_time_cop_turns", "uncontrolled_shrink_per_cop_turn",
               "safe_component_shrink_per_cop_turn", "cop_passes", "repeated_states", "cop_decision_total_s"]
    for cohort, subset in [("all", valid), *valid.groupby("cohort")]:
        for label, rows in subset.groupby(keys):
            grouped = rows.groupby("group_id")[metrics].mean()
            for name in metrics:
                means.append(dict(zip(keys, label), cohort=cohort, metric=name, episodes=len(rows),
                                  **effect(grouped[name], ("strategy_level", cohort, label, name))))
    save("strategy_metrics", means)

    def comparisons(index, column, contexts, method, baseline=None):
        rows = []
        panel = valid.pivot(index=index, columns=column, values=["captured", "restricted"])
        for label, group in panel.groupby(level=contexts):
            for metric in ("captured", "restricted"):
                base = baseline or "ordinary"
                choices = [value for value in group[metric] if value != base] if baseline else ["lazy"]
                for chosen in choices:
                    paired = group[metric][[chosen, base]].dropna()
                    delta = paired[chosen] - paired[base]
                    result = effect(delta.groupby(level="group_id").mean(), (method, label, chosen, metric), paired=True)
                    rows.append(dict(zip(contexts, label), candidate=chosen, comparator=base, metric=metric,
                                     paired_episodes=len(delta), **result))
        adjust(rows, method)

    comparisons(["group_id", "pair_id", "k", "cop_policy_id", "robber_policy_id"], "mode",
                ["k", "cop_policy_id", "robber_policy_id"], "strategy_lazy_vs_ordinary")
    comparisons(["group_id", "pair_id", "mode", "k", "robber_policy_id"], "cop_policy_id",
                ["mode", "k", "robber_policy_id"], "strategy_vs_safe_space", "safe_space")

    formal = load(directory, "policy_verification")
    formal = formal.merge(graphs[["graph_id", "group_id", "n", "cohort"]], on="graph_id", validate="many_to_one")
    eligible = (formal.status == "completed") & (formal.optimal_comparable_status == "copwin")
    formal["excess_turns"] = (formal.worst_capture_cop_turns - formal.optimal_comparable_turns).where(eligible)
    assert (formal.excess_turns.dropna() >= 0).all()
    save("strategy_formal", formal)
    formal_rows = []
    for label, rows in formal.groupby(["mode", "k", "cop_policy_id"]):
        complete = rows[rows.status == "completed"]
        win = complete.guaranteed_win.astype(str).str.lower() == "true"
        formal_rows.append(dict(zip(["mode", "k", "cop_policy_id"], label), attempted=len(rows), proofs=len(complete),
                                guarantee_count=win.sum(),
                                **effect(complete.groupby("group_id").excess_turns.mean(), ("strategy_formal", label))))
    save("strategy_formal_summary", formal_rows)

    pilot = ROOT / "pilot" / "data"
    ep = load(pilot, "episodes", usecols=["episode_id", "graph_id", "cop_policy_id", "robber_policy_id", "mode", "outcome"])
    steps = load(pilot, "episode_steps", usecols=["episode_id", "round_index", "state_phase", "state_captured",
                                                  "controlled_fraction", "safe_component_size", "nearest_cop_distance"])
    steps = steps.merge(ep[ep.outcome.isin(GAME)], on="episode_id", validate="many_to_one")
    steps = steps[(steps.state_phase == "COP") & (~steps.state_captured)]
    dynamics = []
    dyn_keys = ["mode", "cop_policy_id", "robber_policy_id", "round_index"]
    for label, rows in steps.groupby(dyn_keys):
        for metric in ("controlled_fraction", "safe_component_size", "nearest_cop_distance"):
            dynamics.append(dict(zip(dyn_keys, label), metric=metric, episodes=len(rows),
                                 **effect(rows.groupby("graph_id")[metric].mean(), ("pilot_dynamics", label, metric))))
    save("pilot_dynamics_trajectory", dynamics)


def selection():
    rows = []
    baseline = load(ROOT / "baseline", "cohorts", usecols=["graph_id", "group_id", "cohort"])
    for protocol in ("iid", "ood_size", "ood_family"):
        frame = load(ROOT / "selection" / protocol, "decisions").merge(baseline, on="graph_id", validate="many_to_one")
        for mode, subset in frame.groupby("mode"):
            for stratum, part in [("all", subset), *subset.groupby("cohort")]:
                stats = part.groupby(["group_id", "method"])[["restricted_turns", "captured"]].mean().unstack()
                for metric in ("restricted_turns", "captured"):
                    paired = stats[metric][["ml", "best_fixed_train"]].dropna()
                    rows.append(dict(protocol=protocol, mode=mode, cohort=stratum, metric=metric,
                                     ml_mean=paired.ml.mean(), fixed_mean=paired.best_fixed_train.mean(),
                                     **effect(paired.ml - paired.best_fixed_train,
                                              ("selector", protocol, mode, stratum, metric), paired=True)))
    adjust(rows, "selector_paired_effects")


def resources():
    measurements = []
    stages = []
    for file in sorted((REPO / "reports" / "extension" / "experimenter" / "logs").glob("study-20261207-*.usage.json")):
        name = file.name.removeprefix("study-20261207-").removesuffix(".usage.json")
        info = json.loads(file.read_text(encoding="utf-8"))
        keys = ("wall_s", "sampled_tree_cpu_s_lower_bound", "peak_sampled_sum_tree_rss_bytes",
                "returncode", "timed_out", "code_sha256")
        measurements.append(dict(run=name, **{key: info[key] for key in keys}))
        stages.extend(dict(run=name, **row) for row in info.get("stages", []))
    save("runtime", measurements)
    save("stage_runtime", stages)
    records = []
    for run in ("pilot", "natural", "rare", "scale", "strategies"):
        d = ROOT / run / "data"
        order = load(d, "graphs", usecols=["graph_id", "n_vertices"])
        results = load(d, "exact_results").merge(order, on="graph_id", validate="many_to_one")
        for keys, values in results.groupby(["n_vertices", "objective", "mode", "k", "status"], dropna=False):
            wall = values.wall_s.dropna()
            records.append(dict(run=run, **dict(zip(["n", "objective", "mode", "k", "status"], keys)), count=len(values),
                                median_wall_s=wall.median(), p90_wall_s=wall.quantile(.9), max_wall_s=wall.max()))
    save("exact_runtime_by_size", records)


if __name__ == "__main__":
    graphs = price(graph_data())
    selection()
    games(graphs)
    resources()
