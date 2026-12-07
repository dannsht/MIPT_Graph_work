"""Configured families and deterministic sampling with explicit connectivity conditioning."""

from itertools import combinations
from math import isfinite

import networkx as nx

from copsrobbers.graphs.storage import normalize
from copsrobbers.identity import seed

ALPHA_FORMULAS = {"legacy_expected_degree_v1": "n**alpha/(n-1)", "erdos_power_v2": "n**(alpha-1)"}
FAMILIES = {
    "singleton", "complete", "path", "tree", "star", "cycle", "petersen", "rook", "queen", "cylinder",
    "hypercube", "random_regular", "barabasi_albert", "watts_strogatz", "stochastic_block",
}
STOCHASTIC = {"erdos_renyi", "tree", "random_regular", "barabasi_albert", "watts_strogatz", "stochastic_block"}


def erdos_grid(config):
    mode = config.get("alpha_mode", "legacy_expected_degree_v1")
    for n in config["n"]:
        for probability in config["p"]:
            yield n, probability, None
        for alpha in config["alphas"]:
            if mode == "legacy_expected_degree_v1":
                if n < 2:
                    raise ValueError("Legacy power-law density requires n >= 2")
                probability = n ** alpha / (n - 1)
            else:
                probability = n ** (alpha - 1)
            if probability > 1:
                raise ValueError(f"{ALPHA_FORMULAS[mode]} = {probability} exceeds 1 for n={n}, alpha={alpha}")
            yield n, probability, alpha


def sample_specs(config):
    mode = config.get("alpha_mode", "legacy_expected_degree_v1")
    for n, probability, alpha in erdos_grid(config):
        for repeat in range(config["repeats"]):
            spec = dict(family="erdos_renyi", n=n, p=probability, alpha=alpha, replicate=repeat)
            if alpha is not None and mode != "legacy_expected_degree_v1":
                spec["alpha_mode"] = mode
            if not config["condition_on_connected"]:
                spec["condition_on_connected"] = False
            yield spec
    for case in config["references"]:
        yield {**case, "n": case_size(case), "replicate": 0}
    for case in config.get("families", ()):
        for repeat in range(case.get("repeats", config["repeats"])):
            params = {name: value for name, value in case.items() if name != "repeats"}
            params.setdefault("condition_on_connected", config["condition_on_connected"])
            yield {**params, "n": case_size(case), "replicate": repeat}


def case_size(case):
    family = case["family"]
    if family in {"singleton", "petersen"}:
        return 1 if family == "singleton" else 10
    if family in {"rook", "queen"}:
        return case["size"] ** 2
    if family == "cylinder":
        return case["cycle"] * case["length"]
    if family == "hypercube":
        return 2 ** case["dimension"]
    if family == "stochastic_block":
        return sum(case["sizes"])
    return case["size"]


def estimated_edges(case):
    family, n = case["family"], case["n"]
    if family == "complete":
        return n * (n - 1) // 2
    if family in {"rook", "queen"}:
        return n * (case["size"] - 1) * (2 if family == "queen" else 1)
    if family == "erdos_renyi":
        return int(n * (n - 1) * case["p"] / 2)
    if family == "hypercube":
        return n * case["dimension"] // 2
    if family in {"random_regular", "watts_strogatz"}:
        return n * case["degree"] // 2
    if family == "barabasi_albert":
        return case["attachment"] * (n - case["attachment"])
    if family == "stochastic_block":
        sizes, probabilities = case["sizes"], case["probabilities"]
        return int(sum(sizes[i] * (sizes[i] - 1) / 2 * p if i == j else sizes[i] * sizes[j] * p
                       for i, row in enumerate(probabilities) for j, p in enumerate(row) if i <= j))
    return 2 * n


def validate_case(case, positive, require, *, repeated=False):
    require(isinstance(case, dict) and case.get("family") in FAMILIES, f"Invalid graph family: {case}")
    family = case["family"]
    allowed = {"family", "name", "condition_on_connected"}
    if repeated:
        allowed.add("repeats")
        if "repeats" in case:
            positive(case["repeats"], f"{family}.repeats")
    if "condition_on_connected" in case:
        require(type(case["condition_on_connected"]) is bool, f"{family}.condition_on_connected must be boolean")
    if family == "cylinder":
        positive(case.get("cycle"), "cylinder.cycle", 3)
        positive(case.get("length"), "cylinder.length")
        allowed |= {"cycle", "length"}
    elif family == "hypercube":
        positive(case.get("dimension"), "hypercube.dimension", 0)
        require(case["dimension"] <= 30, "hypercube.dimension must be <= 30")
        allowed.add("dimension")
    elif family == "stochastic_block":
        sizes, probabilities = case.get("sizes"), case.get("probabilities")
        require(isinstance(sizes, list) and sizes, "stochastic_block.sizes must be a nonempty list")
        for size in sizes:
            positive(size, "stochastic_block block size")
        require(isinstance(probabilities, list) and len(probabilities) == len(sizes)
                and all(isinstance(row, list) and len(row) == len(sizes) for row in probabilities),
                "stochastic_block.probabilities must be square with one row per block")
        require(all(_probability(value) and value == probabilities[j][i]
                    for i, row in enumerate(probabilities) for j, value in enumerate(row)),
                "stochastic_block.probabilities must be symmetric with entries in [0,1]")
        allowed |= {"sizes", "probabilities"}
    elif family not in {"singleton", "petersen"}:
        positive(case.get("size"), f"{family}.size", 3 if family == "cycle" else 1)
        allowed.add("size")
        n = case["size"]
        if family in {"random_regular", "watts_strogatz"}:
            degree = case.get("degree")
            positive(degree, f"{family}.degree", 0)
            require(degree < n and n * degree % 2 == 0, f"Invalid degree for {family} with n={n}")
            allowed.add("degree")
            if family == "watts_strogatz":
                require(degree % 2 == 0 and _probability(case.get("rewire")),
                        "watts_strogatz requires even degree and rewire in [0,1]")
                allowed.add("rewire")
        elif family == "barabasi_albert":
            positive(case.get("attachment"), "barabasi_albert.attachment")
            require(case["attachment"] < n, "barabasi_albert.attachment must be less than size")
            allowed.add("attachment")
    require(set(case) <= allowed and isinstance(case.get("name", ""), str), f"Invalid graph family keys: {case}")


def _probability(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 1


def _queen(size):
    graph = nx.empty_graph(size ** 2)
    lines = {}
    for vertex in graph:
        row, column = divmod(vertex, size)
        for axis, location in enumerate((row, column, row - column, row + column)):
            lines.setdefault((axis, location), []).append(vertex)
    graph.add_edges_from(edge for line in lines.values() for edge in combinations(line, 2))
    return graph


def _construct(family, seed_value=0, **case):
    size = case.get("size")
    constructors = {
        "singleton": lambda: nx.empty_graph(1),
        "complete": lambda: nx.complete_graph(size),
        "path": lambda: nx.path_graph(size),
        "tree": lambda: nx.random_labeled_tree(size, seed=seed_value),
        "star": lambda: nx.star_graph(size - 1),
        "cycle": lambda: nx.cycle_graph(size),
        "petersen": nx.petersen_graph,
        "rook": lambda: nx.cartesian_product(nx.complete_graph(size), nx.complete_graph(size)),
        "queen": lambda: _queen(size),
        "cylinder": lambda: nx.cartesian_product(nx.cycle_graph(case["cycle"]), nx.path_graph(case["length"])),
        "hypercube": lambda: nx.hypercube_graph(case["dimension"]) if case["dimension"] else nx.empty_graph(1),
        "random_regular": lambda: nx.random_regular_graph(case["degree"], size, seed=seed_value),
        "barabasi_albert": lambda: nx.barabasi_albert_graph(size, case["attachment"], seed=seed_value),
        "watts_strogatz": lambda: nx.watts_strogatz_graph(size, case["degree"], case["rewire"], seed=seed_value),
        "stochastic_block": lambda: nx.stochastic_block_model(case["sizes"], case["probabilities"], seed=seed_value),
        "erdos_renyi": lambda: nx.fast_gnp_random_graph(case["n"], case["p"], seed=seed_value),
    }
    return constructors[family]()


def make_reference(family, seed_value=0, **case):
    return normalize(_construct(family, seed_value, **case),
                     require_connected=case.get("condition_on_connected", True))


def generate_sample(spec, graph_seed, max_attempts, check=lambda: None):
    family = spec["family"]
    conditioned = spec.get("condition_on_connected", True)
    attempts = max_attempts if conditioned and family in STOCHASTIC else 1
    for attempt in range(1, attempts + 1):
        check()
        attempt_seed = (graph_seed if attempt == 1 and family != "erdos_renyi"
                        else seed(graph_seed, "generation_attempt", attempt))
        graph = _construct(seed_value=attempt_seed, **spec)
        if not conditioned or nx.is_connected(graph):
            return (graph if family == "erdos_renyi" else normalize(graph, require_connected=False)), attempt
    return None, attempts
