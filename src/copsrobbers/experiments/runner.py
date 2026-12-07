"""Reproducible staged runs, adaptive exact tasks and checkpointed publication."""

import hashlib
import json
import logging
import platform
import shutil
import subprocess
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import distributions
from itertools import islice, product
from pathlib import Path
from time import get_clock_info
from uuid import uuid4

import psutil
import yaml

from copsrobbers.datasets.schema import FIELDS, VERSION
from copsrobbers.experiments.budget import MIB, Job, Pool
from copsrobbers.experiments.checkpoint import Checkpoint, utc_now, writer_lock
from copsrobbers.experiments.config import load_config
from copsrobbers.graphs.feature_registry import GROUP_VERSION, OPERATIONS, registry
from copsrobbers.graphs.generate import ALPHA_FORMULAS, STOCHASTIC, estimated_edges, sample_specs
from copsrobbers.graphs.storage import from_edges, import_files
from copsrobbers.identity import digest, json_text, seed
from copsrobbers.solvers import reference, sequential
from copsrobbers.solvers.bounds import label_for
from copsrobbers.strategies.cops import DETERMINISTIC, EXTENDED_COP_POLICIES, POLICY_VERSION
from copsrobbers.strategies.robbers import EXTENDED_ROBBER_POLICIES

STAGES = ("generate", "features", "solve", "verify-policies", "simulate")
OUTPUT_TABLE = {
    "generate": "graph_samples", "features": "features", "feature_group": "feature_runtime", "exact": "exact_results",
    "verify": "policy_verification", "simulate": "episodes",
}
RUNTIME_LIBRARIES = {"networkx", "numpy", "scipy", "pandas", "pyyaml", "matplotlib", "psutil", "scikit-learn",
                     "joblib", "threadpoolctl"}


def _file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_hash():
    package = Path(__file__).resolve().parents[1]
    return digest([(file.relative_to(package).as_posix(), _file_hash(file))
                   for file in sorted(package.rglob("*.py"))])


def _git_commit():
    root = Path(__file__).resolve().parents[3]
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _input_manifest(config, root):
    sources = []
    for spec in config["graphs"]["imports"]:
        path = (root / spec["path"]).resolve()
        files = import_files(path)
        sources.append((path, [(file, _file_hash(file)) for file in files]))
    return sources


def _manifest_hash(sources):
    return digest([[(file.name, fingerprint) for file, fingerprint in files] for _, files in sources])


def _snapshot_inputs(directory, sources):
    imports = []
    for index, (source, files) in enumerate(sources):
        target = directory / "inputs" / str(index)
        target.mkdir(parents=True, exist_ok=True)
        for file, fingerprint in files:
            copied = target / file.name
            shutil.copyfile(file, copied)
            if _file_hash(copied) != fingerprint:
                raise ValueError(f"Input changed during snapshot: {file}")
        location = target if source.is_dir() else target / source.name
        imports.append(location.relative_to(directory).as_posix())
    return imports


def _environment():
    return {
        "python": platform.python_version(),
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
        "memory_measurement": "Sampled task RSS with psutil in worker and supervisor; blank if unavailable",
        "wall_clock": "perf_counter",
        "wall_clock_resolution_s": get_clock_info("perf_counter").resolution,
        "cpu_clock_resolution_s": get_clock_info("process_time").resolution,
        "policy_version": POLICY_VERSION,
    }


def verify_runtime(directory):
    previous = json.loads((Path(directory) / "environment.json").read_text(encoding="utf-8"))
    current = _environment()

    def scientific_versions(environment):
        return {name.lower(): version for name, version in environment["packages"].items()
                if name.lower() in RUNTIME_LIBRARIES}

    if current["python"] != previous["python"] or scientific_versions(current) != scientific_versions(previous):
        raise ValueError("Python or a runtime dependency changed. Use the original environment or start a new run.")


@contextmanager
def open_run(directory, config_path=None, *, resume=False, force=False, steps=STAGES):
    directory = Path(directory).resolve()
    requested = load_config(config_path) if config_path is not None else None
    sources = _input_manifest(requested, Path(config_path).resolve().parent) if requested is not None else None
    directory.mkdir(parents=True, exist_ok=True)
    with writer_lock(directory):
        store = Checkpoint(directory)
        try:
            previous = next(store.rows("runs"), None)
            source_version = code_hash()
            manifest_path = directory / "inputs.json"
            config_file = directory / "config.yaml"
            if previous is not None:
                if steps == STAGES and not (resume or force):
                    raise ValueError("This run exists. Use --resume or choose a new run directory.")
                config = load_config(config_file)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if digest(config, manifest["hash"]) != previous["config_sha256"]:
                    raise ValueError("Stored run configuration was modified")
                inputs = [(directory / location, [(file, _file_hash(file)) for file in import_files(directory / location)])
                          for location in manifest["paths"]]
                if _manifest_hash(inputs) != manifest["hash"]:
                    raise ValueError("Stored imported graphs were modified")
                if previous["code_sha256"] != source_version:
                    raise ValueError("The package code changed. Start a new run directory.")
                verify_runtime(directory)
                if requested is not None and digest(requested, _manifest_hash(sources)) != previous["config_sha256"]:
                    raise ValueError("Configuration or imported data changed. Start a new run directory.")
            else:
                if resume or requested is None:
                    raise ValueError("No experiment exists here. Initialize it with generate --config or experiment --config.")
                config = requested
                manifest = dict(hash=_manifest_hash(sources), paths=_snapshot_inputs(directory, sources))
                config_file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
                manifest_path.write_text(json_text(manifest), encoding="utf-8")
                (directory / "environment.json").write_text(json.dumps(_environment(), indent=2), encoding="utf-8")
                previous = dict(run_id=uuid4().hex, schema_version=VERSION, created_at_utc=utc_now(),
                                git_commit=_git_commit(), code_sha256=source_version,
                                config_sha256=digest(config, manifest["hash"]), master_seed=config["master_seed"],
                                python_version=platform.python_version(), platform=platform.platform(),
                                cpu_model=platform.processor() or platform.machine() or None,
                                ram_bytes=psutil.virtual_memory().total, gpu_model=None,
                                workers=config["resources"]["workers"], status="pending")
                with store.db:
                    store.put("runs", previous)
            store.recover()
            run = Run(directory, store, config, previous, manifest, force)
            try:
                run.set_status("running")
                yield run
                pending = run.budget_exhausted or any(row["status"] not in {"completed", "state_limit"}
                                                      for row in store.rows("tasks"))
                run.set_status("completed" if steps == STAGES and not pending else "partial")
            except BaseException:
                run.set_status("interrupted")
                raise
            finally:
                run.close()
        finally:
            store.close()


class Run:
    def __init__(self, directory, store, config, metadata, manifest, force):
        self.directory, self.store, self.cfg, self.metadata = directory, store, config, metadata
        self.manifest, self.force = manifest, force
        self.id, self.master = metadata["run_id"], metadata["master_seed"]
        self.pool = Pool(config["resources"])
        self.batch_size = config["resources"]["checkpoint_batch"]
        self.budget_exhausted = False
        self.submitted = set()
        self.last_graph = None
        self.log = logging.getLogger(f"copsrobbers.{self.id}")
        self.log.setLevel(logging.INFO)
        self.handler = logging.FileHandler(directory / "run.log", encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log.addHandler(self.handler)

    def close(self):
        try:
            self.pool.close()
            self.store.recover()
            if any(self.store.rows("exact_results")):
                self._refresh_labels()
            self.store.publish()
        finally:
            self.log.removeHandler(self.handler)
            self.handler.close()

    def set_status(self, status):
        self.metadata["status"] = status
        with self.store.db:
            self.store.put("runs", self.metadata)

    def _graph(self, meta):
        key = meta["graph_id"]
        if self.last_graph is None or self.last_graph[0] != key:
            self.last_graph = key, from_edges(meta["n_vertices"], self.store.edges(key),
                                              require_connected=meta["is_connected"])
        return self.last_graph[1]

    def _job(self, kind, meta, params, timeout, memory, row, rejection=None, *, memory_limit=None, **args):
        graph_id = meta["graph_id"] if meta else None
        params_hash = digest(params)
        key = digest(self.id, kind, graph_id, params_hash)
        result_row = {"run_id": self.id, **row}
        key_name = {"exact": "task_id", "verify": "verification_id", "simulate": "episode_id",
                    "feature_group": "task_id"}.get(kind)
        if key_name:
            result_row[key_name] = key
        if kind in {"features", "feature_group"}:
            result_row.pop("run_id")
        section = {"generate": "graphs", "features": "features", "feature_group": "features", "exact": "exact",
                   "verify": "verification", "simulate": "simulation"}[kind]
        limit = memory_limit or result_row.get("memory_limit_bytes", self.cfg[section]["memory_limit_bytes"])
        if rejection is None and memory > min(limit, self.pool.memory):
            rejection = ("memory_limit" if memory > limit else "skipped_budget",
                         "Preflight memory estimate exceeds the available budget")
        graph = self._graph(meta) if meta and rejection is None else None
        return Job(key, kind, graph_id, params_hash, dict(row=result_row, **args),
                   graph, timeout, limit, memory, rejection)

    def _begin(self, job):
        task = self.store.get("tasks", job.key)
        task.update(status="running", attempt_count=task["attempt_count"] + 1, updated_at_utc=utc_now())
        with self.store.db:
            self.store.put("tasks", task)
            self.store.put("attempts", dict(task_id=job.key, attempt_id=task["attempt_count"],
                                            started_at_utc=utc_now(), status="running"))

    def _register(self, job):
        self.store.put("tasks", dict(task_id=job.key, run_id=self.id, graph_id=job.graph_id,
                                    task_type=job.kind, task_params_hash=job.params_hash, status="pending",
                                    attempt_count=0, updated_at_utc=utc_now()))

    def _finish(self, job, outcome):
        task = self.store.get("tasks", job.key)
        status, message = outcome["status"], outcome["error_message"]
        retain_completed = job.key in self.completed_before and status != "completed"
        task.update(status="completed" if retain_completed else status, last_error=message, updated_at_utc=utc_now())
        with self.store.db:
            self.store.put("tasks", task)
            attempt = self.store.get("attempts", job.key, task["attempt_count"])
            if attempt is not None and attempt["status"] == "running":
                attempt.update(status=status, finished_at_utc=utc_now(), error_message=message,
                               wall_s=outcome["wall_s"], peak_rss_bytes=outcome["peak_rss_bytes"])
                self.store.put("attempts", attempt)
            if retain_completed:
                return
            if status == "completed":
                if job.kind == "generate" and "source" in job.payload:
                    self.store.delete("graph_samples", job.payload["row"]["sample_id"])
                for table, rows in outcome["rows"].items():
                    if table == "moves" and self.force:
                        self.store.delete_episode_moves(job.key)
                    for row in rows:
                        self.store.put(table, self._measured(table, row, outcome))
            else:
                self._record_failure(job, outcome)
        if status != "completed":
            self.log.warning("%s %s %s %s", job.kind, job.key, status, message)

    @staticmethod
    def _measured(table, row, outcome):
        if table == "exact_results":
            row.update({name: outcome[name] for name in ("wall_s", "cpu_s", "peak_rss_bytes")})
        elif table == "features":
            row.update(feature_status="completed", feature_wall_s=outcome["wall_s"],
                       feature_peak_rss_bytes=outcome["peak_rss_bytes"])
        elif table == "feature_runtime" and "wall_s" not in row:
            row.update(wall_s=outcome["wall_s"], peak_rss_bytes=outcome["peak_rss_bytes"])
        elif table == "policy_verification":
            row.update(wall_s=outcome["wall_s"], peak_rss_bytes=outcome["peak_rss_bytes"])
        elif table == "episodes":
            row["wall_s"] = outcome["wall_s"]
        elif table == "episode_dynamics":
            row["peak_rss_bytes"] = outcome["peak_rss_bytes"]
        return row

    def _record_failure(self, job, outcome):
        table, row = OUTPUT_TABLE[job.kind], dict(job.payload["row"])
        status, message = outcome["status"], outcome["error_message"]
        if table == "graph_samples":
            if status not in {"error", "timeout", "memory_limit"}:
                return
            row.update(sample_status="generation_failed")
        elif table == "features":
            row.update(feature_status=status, feature_wall_s=outcome["wall_s"],
                       feature_peak_rss_bytes=outcome["peak_rss_bytes"])
        elif table == "episodes":
            row.update(task_status=status, outcome="timeout" if status == "timeout" else "error",
                       error_message=message, wall_s=outcome["wall_s"])
        else:
            row.update(status=status, error_message=message, wall_s=outcome["wall_s"],
                       peak_rss_bytes=outcome["peak_rss_bytes"])
            if table == "exact_results":
                row.update(error_type=outcome["error_type"], cpu_s=outcome["cpu_s"])
            elif table == "feature_runtime":
                row["method"] = row["operation"]
        self.store.put(table, row)

    def execute(self, jobs):
        iterator = iter(jobs)
        self.completed_before = set()
        while not self.pool.expired and (chunk := list(islice(iterator, self.batch_size))):
            eligible = []
            with self.store.db:
                for job in chunk:
                    record = self.store.get("tasks", job.key)
                    if job.key in self.submitted or (record and record["status"] in {"completed", "state_limit"}
                                                     and not self.force):
                        continue
                    if record is None:
                        self._register(job)
                    elif record["status"] == "completed" or self.store.has_successful_attempt(job.key):
                        self.completed_before.add(job.key)
                    self.submitted.add(job.key)
                    eligible.append(job)
            self.pool.batch(eligible, self._begin, self._finish)
            if eligible:
                self.store.publish()
        if self.pool.expired:
            if not self.budget_exhausted:
                self.log.warning("Wall-clock budget exhausted. Resume to enumerate and process the remaining tasks.")
            self.budget_exhausted = True

    def perform(self, stages):
        for stage in stages:
            if self.budget_exhausted:
                break
            self.log.info("Starting %s", stage)
            if stage != "generate" and not any(self.store.rows("graph_samples")):
                self.log.info("No materialized graph samples")
                continue
            if stage == "solve":
                self.solve()
            else:
                if stage == "generate":
                    self._plan_generation()
                jobs = {"generate": self.generation, "features": self.features,
                        "verify-policies": self.verification, "simulate": self.episodes}
                self.execute(jobs[stage]())
            self.store.publish()
            self.log.info("Finished %s", stage)

    def generation(self):
        options = self.cfg["graphs"]
        for index, spec in enumerate(sample_specs(options)):
            yield self._sample_job(index, spec)
        for index, (spec, location) in enumerate(zip(options["imports"], self.manifest["paths"])):
            source = self.directory / location
            yield self._sample_job(index, {"family": "imported", **spec}, source)

    def _plan_generation(self):
        if next(self.store.rows("generation_plan"), None) is not None:
            return
        with self.store.db:
            for job in self.generation():
                if self.store.get("tasks", job.key) is None:
                    self._register(job)
                if "source" in job.payload:
                    continue
                row = {**job.payload["row"], "task_id": job.key}
                self.store.put("generation_plan", {field: row[field] for field in FIELDS["generation_plan"]})
        self.store.publish()

    def _sample_job(self, index, spec, source=None):
        options = self.cfg["graphs"]
        family = spec["family"]
        n, probability, alpha = spec.get("n"), spec.get("p"), spec.get("alpha")
        generation_seed = seed(self.master, "graph", index, spec)
        formula = {"p_formula": ALPHA_FORMULAS[spec.get("alpha_mode", "legacy_expected_degree_v1")]} if alpha is not None else {}
        conditioned = spec.get("condition_on_connected", True if family in STOCHASTIC - {"tree"} else None)
        sample = dict(schema_version=VERSION, sample_id=digest(self.id, "sample", index, spec),
                      graph_family=family, n_requested=n, p_requested=probability, alpha_requested=alpha,
                      generation_params_json=json_text({**spec, **formula}),
                      master_seed=self.master, graph_seed=generation_seed if source is None else None,
                      replicate_id=spec.get("replicate", 0), condition_on_connected=conditioned)
        if source is not None:
            edge_estimate = sum(file.stat().st_size for file in import_files(source)) // 8
        else:
            edge_estimate = estimated_edges(spec)
        args = {"source": str(source)} if source is not None else {}
        return self._job("generate", None, (index, spec), options["timeout_s"],
                         48 * MIB + edge_estimate * 384 + (n or 0) * 768, sample, spec=spec, graphs=options, **args)

    def features(self):
        profile = self.cfg["features"]
        legacy = {key: profile[key] for key in ("exact_distances_max_n", "distance_samples", "triangles",
                                                "timeout_s", "memory_limit_bytes")}
        legacy_hash, fingerprint = digest(legacy), digest(profile)
        groups = [*profile["groups"], *(["nodes"] if profile["node_features"] else [])]
        with self.store.db:
            for entry in registry(profile["groups"], profile["node_features"]):
                self.store.put("feature_registry", entry)
        for meta in self.store.rows("graphs"):
            key = meta["graph_id"]
            feature_seed = seed(self.master, "features", key)
            if profile["legacy"]:
                row = dict(graph_id=key, feature_version=f"1-{legacy_hash[:12]}",
                           feature_params_hash=legacy_hash, feature_seed=feature_seed)
                yield self._job("features", meta, legacy, legacy["timeout_s"],
                                self._graph_memory(meta, 144), row, features=legacy)
            for group in groups:
                group_config = profile["basic" if group == "nodes" else group]
                operations = OPERATIONS["expensive"] if group == "expensive" else (group,)
                for operation in operations:
                    row = dict(graph_id=key, feature_version=f"{GROUP_VERSION}-{fingerprint[:12]}", group_name=group,
                               operation=operation)
                    memory = self._graph_memory(meta, base=144, distance_cache=0)
                    n = meta["n_vertices"]
                    if group == "structural" and n <= group_config["spectral_dense_max_n"]:
                        memory += 8 * n * n * 4
                    if group == "coverage":
                        stored_pairs = n * (n - 1) // 2 if n <= group_config["pair_exact_max_n"] else group_config["pair_samples"]
                        memory += stored_pairs * 3 * 6 * 32
                    yield self._job("feature_group", meta, (fingerprint, group, operation), group_config["timeout_s"],
                                    memory, row, memory_limit=group_config["memory_limit_bytes"], group=group,
                                    operation=operation, group_config=group_config, feature_seed=feature_seed, distance_cache=0)

    @staticmethod
    def _graph_memory(meta, base=48, distance_cache=16):
        return (base * MIB + 512 * meta["n_edges"]
                + (768 + 80 * distance_cache) * meta["n_vertices"])

    def _exact_job(self, meta, mode, k, objective, solver, *, dominating=(), lower_bound=None):
        exact = self.cfg["exact"]
        n = meta["n_vertices"]
        limit = self.cfg["features"]["memory_limit_bytes"] if solver == "domination_greedy" else exact["memory_limit_bytes"]
        states, extra, rejection = None, 0, None
        if solver in {reference.SOLVER_ID, sequential.SOLVER_ID}:
            states = (sequential if solver == sequential.SOLVER_ID else reference).state_count(n, k)
            extra = states * 72
            if states > exact["max_states"]:
                rejection = ("state_limit", f"{states} states exceed max_states={exact['max_states']}")
        elif solver == "domination_bitset":
            extra = n * (64 + (n + 7) // 8)
        elif solver == "domination_certificate":
            states = 0
        memory = self._graph_memory(meta) + extra + (k or 0) * 32
        solver_version = {reference.SOLVER_ID: reference.SOLVER_VERSION,
                          sequential.SOLVER_ID: sequential.SOLVER_VERSION}.get(solver, "1")
        params = dict(mode=mode, k=k, objective=objective, solver=solver,
                      timeout=exact["timeout_s"], memory_limit=limit,
                      max_states=exact["max_states"], solver_version=solver_version,
                      dominating=dominating, lower_bound=lower_bound)
        row = dict(graph_id=meta["graph_id"], mode=mode, k=k, objective=objective,
                   solver_id=solver, solver_version=solver_version, params_hash=digest(params), states_estimated=states,
                   memory_estimate_bytes=memory, timeout_s=exact["timeout_s"], memory_limit_bytes=limit)
        return self._job("exact", meta, params, exact["timeout_s"], memory, row, rejection,
                         dominating=dominating, lower_bound=lower_bound)

    def _exact_index(self):
        indexed = defaultdict(list)
        for row in self.store.rows("exact_results"):
            indexed[row["graph_id"]].append(row)
        return indexed

    @staticmethod
    def _smallest_certificate(results):
        sets = (json.loads(row["dominating_set_json"]) for row in results
                if row["objective"] == "domination" and row["status"] == "completed")
        return min(sets, key=len, default=[])

    def _game_job(self, meta, mode, k, objective, certificate):
        if k >= meta["n_vertices"] or (certificate and k >= len(certificate)):
            return self._exact_job(meta, mode, k, objective, "domination_certificate", dominating=certificate)
        solver = self.cfg["exact"]["ordinary_win_backend"] if mode == "ordinary" and objective == "win" else "reference"
        return self._exact_job(meta, mode, k, objective, solver)

    def solve(self):
        exact = self.cfg["exact"]
        if not exact["enabled"]:
            return
        graphs = [meta for meta in self.store.rows("graphs") if meta["is_connected"]]
        self.execute(self._exact_job(meta, "none", None, "domination", "domination_greedy") for meta in graphs)
        indexed = self._exact_index()
        if exact["compute_domination"]:
            self.execute(
                self._exact_job(meta, "none", None, "domination", "domination_bitset",
                                dominating=json.loads(row["dominating_set_json"]), lower_bound=row["lower_bound"])
                for meta in graphs for row in indexed[meta["graph_id"]]
                if row["solver_id"] == "domination_greedy" and row["status"] == "completed"
                and row["lower_bound"] < row["upper_bound"]
            )
        objective = "capture_time" if exact["compute_capture_time"] else "win"
        maximum = min(exact["max_k"], max((meta["n_vertices"] for meta in graphs), default=1))
        for k in range(1, maximum + 1):
            if self.budget_exhausted:
                break
            indexed = self._exact_index()
            self.execute(self._minimum_jobs(graphs, indexed, k, objective))
        indexed = self._exact_index()
        if exact["compute_capture_time"]:
            self.execute(self._time_jobs(graphs, indexed))
        if exact["benchmark_win"] and "ordinary" in exact["modes"]:
            indexed = self._exact_index()
            self.execute(
                self._exact_job(meta, "ordinary", k, "win", solver)
                for meta in graphs
                for k in sorted({row["k"] for row in indexed[meta["graph_id"]] if row["mode"] == "ordinary"
                                 and row["k"] <= min(exact["max_k"], meta["n_vertices"])})
                for solver in ("reference", "sequential_win")
            )
        self._refresh_labels()

    def _refresh_labels(self):
        indexed = self._exact_index()
        with self.store.db:
            for meta in self.store.rows("graphs"):
                if not meta["is_connected"]:
                    continue
                key = meta["graph_id"]
                self.store.put("graph_labels", label_for(self.id, key, meta["n_vertices"], indexed[key]))

    def _minimum_jobs(self, graphs, indexed, k, objective):
        for meta in graphs:
            key, n = meta["graph_id"], meta["n_vertices"]
            results = indexed[key]
            label = label_for(self.id, key, n, results)
            certificate = self._smallest_certificate(results)
            for mode in self.cfg["exact"]["modes"]:
                prefix = "c" if mode == "ordinary" else "c_L"
                if label[f"{prefix}_lb"] <= k < label[f"{prefix}_ub"]:
                    yield self._game_job(meta, mode, k, objective, certificate)
                elif self.force and any(row["mode"] == mode and row["k"] == k and row["objective"] == objective
                                        for row in results):
                    yield self._game_job(meta, mode, k, objective, certificate)

    def _time_jobs(self, graphs, indexed):
        options = self.cfg["exact"]
        for meta in graphs:
            key, n = meta["graph_id"], meta["n_vertices"]
            results = indexed[key]
            label = label_for(self.id, key, n, results)
            certificate = self._smallest_certificate(results)
            common = set(options["common_k"])
            if label["c_L"] is not None and label["c"] is not None:
                common.add(label["c_L"])
                common.update(label["c_L"] + offset for offset in options["extra_common_k"])
            for mode in options["modes"]:
                minimum = label["c" if mode == "ordinary" else "c_L"]
                sizes = common if minimum is None else common | {minimum}
                for k in sorted(sizes):
                    if self.force or not any(row["mode"] == mode and row["k"] == k
                                             and row["objective"] == "capture_time" and row["status"] == "completed"
                                             for row in results):
                        yield self._game_job(meta, mode, k, "capture_time", certificate)

    def verification(self):
        opts, sim = self.cfg["verification"], self.cfg["simulation"]
        if not opts["enabled"]:
            return
        policies = opts["cop_policies"] or sorted(set(sim["cop_policies"]) & (DETERMINISTIC - {"optimal"}))
        for meta in self.store.rows("graphs"):
            n = meta["n_vertices"]
            if n > opts["n_max"] or not meta["is_connected"]:
                continue
            for mode, k, policy, scope in product(sim["modes"], opts["k"], policies, opts["scopes"]):
                if scope == "fixed":
                    if "paired" in sim["design"]:
                        yield self._verification_job(meta, mode, k, policy, scope, "paired", sim["common_placement"])
                    if "end_to_end" in sim["design"]:
                        for placement in self._end_placements(policy):
                            yield self._verification_job(meta, mode, k, policy, scope, "end_to_end", placement)
                else:
                    yield self._verification_job(meta, mode, k, policy, scope, "placement_search", scope)

    def _verification_job(self, meta, mode, k, policy, scope, design, placement):
        opts, sim = self.cfg["verification"], self.cfg["simulation"]
        key, n = meta["graph_id"], meta["n_vertices"]
        policy_hash = digest(POLICY_VERSION, policy, sim["joint_move_limit"], sim["guard_vertex"],
                             *_extended_policy_options(sim, policy))
        row = dict(graph_id=key, mode=mode, k=k, cop_policy_id=policy, policy_params_hash=policy_hash,
                   placement_policy_id=placement, placement_scope=scope, design=design,
                   verification_type={"fixed": "verified_fixed_start", "candidate_set": "verified_candidate_placements",
                                      "all": "verified_all_placements"}[scope],
                   placement_seed=seed(self.master, "verify_placement", key, k, design, placement))
        estimate = min(reference.state_count(n, k), opts["max_states"])
        rejection = (("state_limit", "All-placement verification roots exceed max_states")
                     if scope == "all" and n ** (k + 1) > opts["max_states"] else None)
        graph_memory = self._graph_memory(meta)
        comparison_max = min(self.cfg["exact"]["max_states"], opts["max_states"],
                             max(0, opts["memory_limit_bytes"] - graph_memory - estimate * 384) // 72)
        return self._job("verify", meta, (row, opts), opts["timeout_s"],
                         graph_memory + estimate * 384, row, rejection,
                         verification=opts, simulation=sim, comparison_max_states=comparison_max)

    def _end_placements(self, policy):
        sim = self.cfg["simulation"]
        specific = sim["end_to_end_placements"].get(policy)
        return [specific] if specific else sim["placement_policies"]

    def episodes(self):
        sim = self.cfg["simulation"]
        selection = sim["sample_selection"]
        selection_limit = selection["max_graphs_per_stratum"]
        allowed = self._stratified_graphs(selection) if selection_limit else None
        record_context = bool(selection_limit) or sim["k_protocols"] != ["configured"]
        for sample in self.store.rows("graph_samples"):
            if sample["sample_status"] != "accepted":
                continue
            key = sample["graph_id"]
            meta = self.store.get("graphs", key)
            if not meta["is_connected"]:
                continue
            if allowed is not None and (sample["graph_family"], key) not in allowed:
                continue
            label = self.store.get("graph_labels", self.id, key, "1") if record_context else None
            for mode in sim["modes"]:
                minimum = (label or {}).get("c" if mode == "ordinary" else "c_L")
                sizes = _simulation_sizes(sim, minimum)
                for k, cop, robber, design, repeat in product(
                    sizes, sim["cop_policies"], sim["robber_policies"], sim["design"], range(sim["repeats"]),
                ):
                    if robber == "fixed_policy_adversary" and cop not in DETERMINISTIC:
                        continue
                    context = None
                    if record_context:
                        context = dict(k_protocols_json=json_text(sizes[k]), mode_min_k=minimum,
                                       cop_count_excess=k - minimum if minimum is not None else None,
                                       density_stratum=bisect_right(selection["density_bins"], meta["density"]))
                    placements = [sim["common_placement"]] if design == "paired" else self._end_placements(cop)
                    for placement in placements:
                        yield self._episode_job(meta, sample, mode, k, cop, robber, design, repeat, placement, context)

    def _stratified_graphs(self, cfg):
        groups = defaultdict(set)
        for sample in self.store.rows("graph_samples"):
            if sample["sample_status"] != "accepted":
                continue
            key = sample["graph_id"]
            meta = self.store.get("graphs", key)
            if meta["is_connected"]:
                family = sample["graph_family"]
                stratum = family, meta["n_vertices"], bisect_right(cfg["density_bins"], meta["density"])
                groups[stratum].add(key)
        return {(stratum[0], key) for stratum, ids in groups.items()
                for key in sorted(ids, key=lambda value: seed(self.master, "strategy_subsample", stratum, value))
                [:cfg["max_graphs_per_stratum"]]}

    def _episode_job(self, meta, sample, mode, k, cop, robber, design, repeat, placement, context=None):
        sim, exact = self.cfg["simulation"], self.cfg["exact"]
        seed_key = (sample["graph_family"], sample["generation_params_json"], sample["replicate_id"],
                    sample.get("graph_seed"), sample["graph_id"], k, repeat, design)
        policy_hash = digest(POLICY_VERSION, cop, robber, placement, sim["joint_move_limit"],
                             sim["guard_vertex"], sim["robber_start"], sim["fixed_starts"], sim["fixed_robber"],
                             *_extended_policy_options(sim, cop, robber))
        row = dict(graph_id=meta["graph_id"], sample_id=sample["sample_id"], mode=mode, k=k, cop_policy_id=cop,
                   robber_policy_id=robber, placement_policy_id=placement, policy_params_hash=policy_hash, design=design,
                   repeat_id=repeat, placement_seed=seed(self.master, "placement", seed_key, placement),
                   cop_seed=seed(self.master, "cop_policy", seed_key), robber_seed=seed(self.master, "robber_policy", seed_key),
                   simulation_seed=seed(self.master, "simulation", seed_key, placement), turn_limit=sim["turn_limit"])
        oracle = cop == "optimal" or robber == "optimal_adversary" or placement == "optimal" or sim["robber_start"] == "hardest"
        state_count = reference.state_count(meta["n_vertices"], k) if oracle else 0
        fixed_oracle = robber == "fixed_policy_adversary"
        rejection = (("skipped_budget", "Optimal policy oracle exceeds its graph or state limit")
                     if oracle and (meta["n_vertices"] > sim["oracle_max_n"] or state_count > exact["max_states"]) else None)
        if fixed_oracle and meta["n_vertices"] > sim["oracle_max_n"]:
            rejection = ("skipped_budget", "Fixed policy oracle exceeds its graph size limit")
        if placement == "fixed" and str(k) not in sim["fixed_starts"]:
            rejection = ("skipped_budget", "No fixed start was configured for this graph-specific k")
        estimate = self._graph_memory(meta, distance_cache=sim["distance_cache"]) + state_count * 72
        if fixed_oracle:
            estimate += min(2 * meta["n_vertices"] ** (k + 1), sim["fixed_oracle_max_states"]) * 384
        if sim["dynamics"]["save_steps"]:
            estimate += (2 * sim["turn_limit"] + 1) * (1800 + 96 * k + 24 * k * k)
        return self._job("simulate", meta, (row, sim), sim["timeout_s"], estimate, row, rejection,
                         simulation=sim, oracle_max_states=exact["max_states"], distance_cache=sim["distance_cache"],
                         episode_context=context)


def _extended_policy_options(sim, cop, robber=None):
    if cop not in EXTENDED_COP_POLICIES and robber not in EXTENDED_ROBBER_POLICIES:
        return ()
    return ("extended-policies-v2", sim["minimax_depth"], sim["minimax_nodes"], sim["matching_targets"],
            sim["fixed_oracle_max_states"])


def _simulation_sizes(sim, minimum):
    protocols = sim["k_protocols"]
    result = {k: ["configured"] for k in sim["k"]} if "configured" in protocols else {}
    if minimum is not None:
        if "minimum" in protocols:
            result.setdefault(minimum, []).append("minimum")
        if "above_minimum" in protocols:
            for offset in sim["above_minimum_offsets"]:
                result.setdefault(minimum + offset, []).append("above_minimum")
    return result
