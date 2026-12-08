"""Publish empty failed-invariant values and resume the original campaign."""

import json
from collections import Counter
from contextlib import closing
from datetime import datetime

from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.validate import load_table
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.checkpoint import Checkpoint, writer_lock
from copsrobbers.graphs.feature_registry import INVARIANTS

import run_campaign as campaign


NATIVE_EXPORT = campaign.export
EMPTY_STATUSES = {"timeout", "interrupted", "memory_limit", "state_limit", "skipped_budget", "error"}
MISSING_INVARIANT = "Feature status has no corresponding invariant row"


def export_with_placeholders(directory, output):
    try:
        return NATIVE_EXPORT(directory, output)
    except ValueError as error:
        if str(error) != MISSING_INVARIANT:
            raise
    with closing(Checkpoint(directory)) as store:
        existing = {(row["graph_id"], row["feature_version"], row["feature_name"])
                    for row in store.rows("features_expensive")}
        missing = [row for row in store.rows("feature_runtime")
                   if row["operation"] in INVARIANTS
                   and (row["graph_id"], row["feature_version"], row["operation"]) not in existing]
        if not missing or any(row["status"] not in EMPTY_STATUSES for row in missing):
            raise ValueError("An invariant value is missing without a corresponding failed calculation")
        store.dirty.clear()
        with store.db:
            for row in missing:
                store.put("features_expensive", dict(graph_id=row["graph_id"], feature_version=row["feature_version"],
                                                     feature_name=row["operation"], exact_value=None,
                                                     estimate=None, value_json=None))
        store.publish()
    write_rows(directory / "export_missing_invariants.csv", FIELDS["feature_runtime"], missing)
    print(f"Restored {len(missing)} empty failed-invariant rows for {directory.name}", flush=True)
    return NATIVE_EXPORT(directory, output)


def publish_finished_job():
    progress = json.loads((campaign.ROOT / "progress.json").read_text(encoding="utf-8"))
    name = progress.get("active_job")
    if not name:
        return
    directory = campaign.ROOT / "jobs" / name
    marker = directory / "campaign_result.json"
    if marker.is_file():
        return
    log = (directory / "run.log").read_text(encoding="utf-8").splitlines()
    first = next((line for line in log if "INFO Starting generate" in line), None)
    last = next((line for line in reversed(log) if "INFO Finished simulate" in line), None)
    if not first or not last or any("Wall-clock budget exhausted" in line for line in log):
        return
    timestamp = lambda line: datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")
    with writer_lock(directory):
        export_with_placeholders(directory, directory / "data")
    raw = directory / "csv"
    labels = load_table(raw, "graph_labels")
    outcomes = Counter(row["outcome"] for row in load_table(raw, "episodes"))
    graphs = len(load_table(raw, "graphs"))
    expected = len(campaign.read(campaign.ROOT / "inputs" / f"{name}.csv"))
    if graphs != expected:
        raise ValueError(f"{name} has {graphs} of {expected} expected graphs")
    result = dict(name=name, kind=progress["phase"], expected_graphs=expected, graphs=graphs,
                  labels_complete=sum(all(row.get(field) is not None for field in campaign.COUNTS[:3]) for row in labels),
                  both_min_times=sum(all(row.get(field) is not None for field in campaign.COUNTS[3:]) for row in labels),
                  completed_episodes=sum(outcomes[key] for key in campaign.GAME_OUTCOMES),
                  attempted_episodes=sum(outcomes.values()), budget_exhausted=False,
                  outcome_counts=dict(outcomes), solve_and_simulate_wall_s=(timestamp(last)-timestamp(first)).total_seconds())
    campaign.write_json(marker, result)
    print(f"Published {name} from its existing checkpoint", flush=True)


if __name__ == "__main__":
    campaign.export = export_with_placeholders
    with writer_lock(campaign.ROOT):
        publish_finished_job()
    campaign.run_campaign()
