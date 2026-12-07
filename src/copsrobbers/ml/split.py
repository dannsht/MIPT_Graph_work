"""Group-respecting ID and OOD splits, with exact isomorphism where affordable."""

import random
from collections import Counter, defaultdict

import networkx as nx

from copsrobbers.identity import digest


def graph_groups(rows, graphs, verify_max_n):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["n_vertices"], row["n_edges"], row["wl_hash"]].append(row)
    groups = {}
    for bucket, members in buckets.items():
        if bucket[2] is None:
            raise ValueError("A WL hash is required for grouped ML splitting")
        if bucket[0] > verify_max_n:
            groups.update({row["graph_id"]: digest("wl_group", bucket) for row in members})
            continue
        representatives = []
        for row in sorted(members, key=lambda member: member["graph_id"]):
            key, canonical = row["graph_id"], row["canonical_id"]
            for other_key, other_canonical in representatives:
                matches = canonical == other_canonical if canonical and other_canonical else nx.is_isomorphic(
                    graphs[key], graphs[other_key],
                )
                if matches:
                    groups[key] = groups[other_key]
                    break
            else:
                representatives.append((key, canonical))
                groups[key] = digest("verified_iso_group", bucket, key)
    return groups


def ood_ids(samples, rules):
    result = set()
    for row in samples:
        if row["graph_id"] is None:
            continue
        hold = row["n_requested"] in rules["n"] or row["graph_family"] in rules["families"]
        for column, key in (("p_requested", "p_ranges"), ("alpha_requested", "alpha_ranges")):
            value = row[column]
            hold |= value is not None and any(lo <= value <= hi for lo, hi in rules[key])
        if hold:
            result.add(row["graph_id"])
    return result


def _partition_counts(count, proportions):
    allocation = [1] * len(proportions)
    for _ in range(count - len(proportions)):
        index = max(range(len(proportions)), key=lambda i: count * proportions[i] - allocation[i])
        allocation[index] += 1
    return allocation


def make_split(rows, groups, target, options, protocol, holdout):
    members = defaultdict(list)
    for row in rows:
        members[groups[row["graph_id"]]].append(row)
    external = {groups[key] for key in holdout if key in groups} if protocol == "ood" else set()
    external.intersection_update(members)
    if protocol == "ood" and len(external) < options["min_eval_groups"]:
        raise ValueError(f"OOD test has only {len(external)} groups")
    group_classes = {
        group: {row[target] for row in graph_rows}
        for group, graph_rows in members.items() if group not in external
    }
    support = Counter(label for labels in group_classes.values() for label in labels)
    rare = {label for label, count in support.items() if count < options["min_class_groups"]}
    if rare and options["rare_class_policy"] == "reject":
        raise ValueError(f"Classes with insufficient independent groups: {sorted(rare)}; group counts: {dict(support)}")
    if len(set(support) - rare) < 2:
        raise ValueError(f"Fewer than two sufficiently represented exact classes; group counts: {dict(support)}")
    categories = defaultdict(list)
    assignment = dict.fromkeys(external, "test")
    for group, classes in group_classes.items():
        if classes & rare:
            assignment[group] = "train"
        else:
            categories[min(classes, key=lambda label: (support[label], label))].append(group)
    rng = random.Random(options["seed"])
    names = ("train", "validation", "test") if protocol == "iid" else ("train", "validation")
    ratios = options["fractions"][:len(names)]
    proportions = [value / sum(ratios) for value in ratios]
    for category, bucket in sorted(categories.items()):
        bucket.sort()
        rng.shuffle(bucket)
        if len(bucket) < len(names):
            raise ValueError(f"Class {category} has too few allocatable groups")
        start = 0
        for part, count in zip(names, _partition_counts(len(bucket), proportions)):
            assignment.update(dict.fromkeys(bucket[start:start + count], part))
            start += count
    part_counts = Counter(assignment.values())
    if part_counts["train"] < options["min_train_groups"] or any(
        part_counts[part] < options["min_eval_groups"] for part in ("validation", "test")
    ):
        raise ValueError(f"Too few independent groups for evaluation: {dict(part_counts)}")
    split_id = digest("split", protocol, options["seed"], sorted(assignment.items()))
    records = [dict(split_id=split_id, graph_id=row["graph_id"], group_id=groups[row["graph_id"]],
                    split=assignment[groups[row["graph_id"]]], protocol=protocol, seed=options["seed"])
               for row in rows]
    return records, {"group_counts": dict(part_counts), "class_group_counts_in_distribution": dict(support),
                     "train_only_rare_classes": sorted(rare), "ood_groups": len(external)}
