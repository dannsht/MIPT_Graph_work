"""Derive labels exclusively from completed mathematical proofs."""


def label_for(run_id, graph_id, n, results):
    domination_rows = [row for row in results if row["objective"] == "domination"
                       and row["status"] == "completed"]
    gamma_lb = max((row["lower_bound"] for row in domination_rows), default=1)
    gamma_ub = min((row["upper_bound"] for row in domination_rows), default=n)
    c_bounds = {"ordinary": [1, gamma_ub], "lazy": [1, gamma_ub]}
    times = {}
    time_status = {}
    for row in results:
        mode, k = row["mode"], row["k"]
        if row["objective"] == "capture_time":
            status = row["result_status"] if row["status"] == "completed" else row["status"]
            if status in {"copwin", "not_copwin"} or (mode, k) not in time_status:
                time_status[mode, k] = status
        if row["status"] != "completed" or mode == "none":
            continue
        bounds = c_bounds[mode]
        if row["is_k_copwin"]:
            bounds[1] = min(bounds[1], k)
            if row["objective"] == "capture_time":
                times[mode, k] = row["capture_time_cop_turns"]
        else:
            bounds[0] = max(bounds[0], k + 1)

    ordinary, lazy = c_bounds["ordinary"], c_bounds["lazy"]
    ordinary[1] = min(ordinary[1], lazy[1])
    lazy[0] = max(lazy[0], ordinary[0])
    gamma_lb = max(gamma_lb, lazy[0])
    label = dict(run_id=run_id, graph_id=graph_id, label_version="1")
    for prefix, (lower, upper), proof in (
        ("c", ordinary, "completed games, domination upper bound, c<=c_L"),
        ("c_L", lazy, "completed games, domination upper bound, c<=c_L"),
        ("gamma", (gamma_lb, gamma_ub), "domination certificates, degree bound, c_L<=gamma"),
    ):
        if not 1 <= lower <= upper <= n:
            raise ValueError(f"Inconsistent proofs for {graph_id} and {prefix}: {(lower, upper)}")
        status = "exact" if lower == upper else "bounded" if (lower, upper) != (1, n) else "unknown"
        label.update({prefix: lower if status == "exact" else None, f"{prefix}_lb": lower,
                      f"{prefix}_ub": upper, f"{prefix}_status": status, f"{prefix}_proof": proof})
    c, lazy_c = label["c"], label["c_L"]
    if c is not None and lazy_c is not None:
        label.update(gap_lazy=lazy_c - c, ratio_lazy=lazy_c / c)
    ordinary_time = times.get(("ordinary", c))
    lazy_time = times.get(("lazy", lazy_c))
    label.update(
        capture_ordinary_min_k=ordinary_time, capture_lazy_min_k=lazy_time,
        capture_ordinary_min_k_status=time_status.get(("ordinary", c), "unknown"),
        capture_lazy_min_k_status=time_status.get(("lazy", lazy_c), "unknown"),
    )
    if ordinary_time is not None and lazy_time is not None:
        label.update(capture_time_gap_min_k=lazy_time - ordinary_time,
                     capture_time_ratio_min_k=lazy_time / ordinary_time if ordinary_time else None)
    return label
