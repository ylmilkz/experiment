import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from dataprocessing.input_quality import article_url_key


def post_bin(count):
    for limit in (4, 16, 64, 256, 1024):
        if count < limit:
            return "lt" + str(limit)
    return "ge1024"


def allocate(strata, target, rng):
    total = sum(len(rows) for rows in strata.values())
    exact = {key: len(rows) * target / total for key, rows in strata.items()}
    counts = {key: math.floor(value) for key, value in exact.items()}
    order = sorted(exact)
    rng.shuffle(order)
    order.sort(key=lambda key: exact[key] - counts[key], reverse=True)
    for key in order[:target - sum(counts.values())]:
        counts[key] += 1
    return counts


def collect_attributes(manifest, root, include_test=False):
    attributes, parents, body_owner, post_owner, news_owner, url_owner = {}, {}, {}, {}, {}, {}

    def find(sid):
        while parents[sid] != sid:
            parents[sid] = parents[parents[sid]]
            sid = parents[sid]
        return sid

    def merge(left, right):
        left, right = find(left), find(right)
        if left != right:
            parents[max(left, right)] = min(left, right)

    for split, items in manifest["splits"].items():
        for item in items:
            sid = item["id"]
            record = json.loads((root / item["path"]).read_text())
            images = [image for image in record.get("images", []) if image.get("input_usable") is not False]
            source = "missing" if not images else "recovered" if any(i.get("recovered_from_article_page") and i.get("source_match") != "original_archive_image_url" for i in images) else "archive"
            url = record.get("news_url") or ""
            domain = (urlsplit(url if "://" in url else "https://" + url).hostname or "unknown").removeprefix("www.")
            attributes[sid] = {"posts": len(record.get("posts", [])), "image_source": source,
                               "image_count": len(images), "body_words": len(record.get("text", "").split()),
                               "domain": domain}
            if split not in ("train", "val") and not include_test:
                continue
            parents[sid] = sid
            body = " ".join(record.get("text", "").casefold().split())
            title = " ".join(record.get("title", "").casefold().split())
            key = article_url_key(url)
            if key:
                if key in url_owner:
                    merge(sid, url_owner[key])
                else:
                    url_owner[key] = sid
            if title and body:
                if (title, body) in news_owner:
                    merge(sid, news_owner[title, body])
                else:
                    news_owner[title, body] = sid
            if len(body.split()) >= 20:
                if body in body_owner:
                    merge(sid, body_owner[body])
                else:
                    body_owner[body] = sid
            for post in record.get("posts", []):
                pid = str(post["id"])
                if pid in post_owner:
                    merge(sid, post_owner[pid])
                else:
                    post_owner[pid] = sid
    for sid in parents:
        attributes[sid]["group"] = find(sid)
    return attributes


def magnitude_bin(value, limits):
    return next(("lt" + str(limit) for limit in limits if value < limit), "ge" + str(limits[-1]))


def grouped_selection(pool, attributes, targets, rng):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    domain_counts = Counter(attributes[item["id"]].get("domain", "unknown") for item in pool)

    def features(item):
        attr = attributes[item["id"]]
        domain = attr.get("domain", "unknown")
        return ("posts/" + post_bin(attr["posts"]),
                "body/" + magnitude_bin(attr.get("body_words", 0), (128, 256, 512, 1024)),
                "images/" + magnitude_bin(attr.get("image_count", 1), (2, 4, 8)),
                "source/" + attr["image_source"],
                "domain/" + (domain if domain_counts[domain] >= 40 else "other"))

    groups = defaultdict(list)
    for item in pool:
        groups[attributes[item["id"]].get("group", item["id"])].append(item)
    singletons = defaultdict(list)
    units = []
    for key in sorted(groups):
        items = groups[key]
        if len(items) > 1:
            units.append((items, 1))
        else:
            singletons[items[0]["label"], features(items[0])].extend(items)
    for key in sorted(singletons):
        items = singletons[key]
        rng.shuffle(items)
        units.append((items, len(items)))
    population = Counter(item["label"] for item in pool)
    feature_counts = Counter((item["label"], feature) for item in pool for feature in features(item))
    splits = sorted(targets)
    labels = sorted(population)
    feature_keys = sorted(feature_counts)
    unit_count = len(units)
    variable_count = unit_count * len(splits)
    slack_count = len(feature_keys) * len(splits)
    costs = [rng.random() * 1e-7 for _ in range(variable_count)]
    penalties = [1 / feature_counts[key] for _ in splits for key in feature_keys]
    costs.extend(penalties + penalties)
    lower = [0.0] * len(costs)
    upper = [capacity for _ in splits for _, capacity in units] + [np.inf] * (2 * slack_count)
    row_ids, column_ids, values, bounds_low, bounds_high = [], [], [], [], []

    def constraint(entries, low, high):
        index = len(bounds_low)
        for column, value in entries:
            if value:
                row_ids.append(index)
                column_ids.append(column)
                values.append(value)
        bounds_low.append(low)
        bounds_high.append(high)

    for index, (_, capacity) in enumerate(units):
        constraint([(branch * unit_count + index, 1) for branch in range(len(splits))], 0, capacity)
    unit_labels, unit_features = [], []
    for items, capacity in units:
        members = items if capacity == 1 else items[:1]
        unit_labels.append(Counter(item["label"] for item in members))
        unit_features.append(Counter((item["label"], feature) for item in members for feature in features(item)))
    for branch, split in enumerate(splits):
        for label in labels:
            target = targets[split][label]
            constraint([(branch * unit_count + index, counts[label]) for index, counts in enumerate(unit_labels)], target, target)
        for offset, key in enumerate(feature_keys):
            entries = [(branch * unit_count + index, counts[key]) for index, counts in enumerate(unit_features)]
            slack = branch * len(feature_keys) + offset
            entries.extend(((variable_count + slack, -1), (variable_count + slack_count + slack, 1)))
            target = feature_counts[key] * targets[split][key[0]] / population[key[0]]
            constraint(entries, target, target)
    matrix = csc_matrix((values, (row_ids, column_ids)), shape=(len(bounds_low), len(costs)))
    result = milp(np.array(costs), integrality=np.array([1] * variable_count + [0] * (2 * slack_count)),
                  bounds=Bounds(lower, upper), constraints=LinearConstraint(matrix, bounds_low, bounds_high),
                  options={"time_limit": 30.0, "mip_rel_gap": 0.01})
    if result.x is None:
        raise ValueError("Grouped split is infeasible: " + result.message)
    selected = np.rint(result.x[:variable_count]).astype(int).reshape(len(splits), unit_count)
    if any(selected[:, index].sum() > capacity for index, (_, capacity) in enumerate(units)):
        raise AssertionError("A group was assigned to multiple splits")
    assigned = {split: set() for split in splits}
    for index, (items, capacity) in enumerate(units):
        cursor = 0
        for branch, split in enumerate(splits):
            count = selected[branch, index]
            members = items if capacity == 1 and count else items[cursor:cursor + count]
            assigned[split].update(item["id"] for item in members)
            cursor += count
    for split, ids in assigned.items():
        if Counter(item["label"] for item in pool if item["id"] in ids) != targets[split]:
            raise AssertionError("Label quotas differ")
    return assigned


def representative_split(manifest, attributes, seed):
    rng = random.Random(seed)
    pool = sorted(manifest["splits"]["train"] + manifest["splits"]["val"], key=lambda item: item["id"])
    targets = Counter(item["label"] for item in manifest["splits"]["val"])
    val_ids = set()
    for label in sorted(targets):
        strata = defaultdict(list)
        for item in pool:
            if item["label"] == label:
                attr = attributes[item["id"]]
                key = (post_bin(attr["posts"]), attr["image_source"])
                strata[key].append(item["id"])
        quotas = allocate(strata, targets[label], rng)
        for key in sorted(strata):
            rows = sorted(strata[key])
            rng.shuffle(rows)
            val_ids.update(rows[:quotas[key]])
    grouped = any("group" in attributes[item["id"]] for item in pool)
    if grouped:
        val_ids = grouped_selection(pool, attributes, {"val": targets}, rng)["val"]
    return {"dataset": manifest["dataset"], "split_policy": {
        "name": "label-post-count-image-source-grouped-v2" if grouped else "label-post-count-image-source-stratified-v1", "seed": seed,
        "pool": "original_train_and_validation_only", "test": "original_test_unchanged",
        "grouping": "exact_news_or_body_min20_words_or_shared_post_id_or_article_url" if grouped else None,
        "selection_uses_predictions": False}, "splits": {
            "train": [item for item in pool if item["id"] not in val_ids],
            "val": [item for item in pool if item["id"] in val_ids],
            "test": manifest["splits"]["test"]}}


def joint_split(manifest, attributes, seed):
    pool = sorted((item for items in manifest["splits"].values() for item in items), key=lambda item: item["id"])
    targets = {split: Counter(item["label"] for item in manifest["splits"][split]) for split in ("val", "test")}
    selected = grouped_selection(pool, attributes, targets, random.Random(seed))
    held_out = selected["val"] | selected["test"]
    return {"dataset": manifest["dataset"], "split_policy": {
        "name": "quality-checked-grouped-three-way-v1", "seed": seed,
        "pool": "quality_checked_news_all_three_splits", "test": "new_grouped_holdout",
        "grouping": "exact_news_or_body_min20_words_or_shared_post_id_or_article_url",
        "stratification": ["label", "post_count", "body_length", "image_count", "image_source", "article_domain"],
        "selection_uses_predictions": False}, "splits": {
            "train": [item for item in pool if item["id"] not in held_out],
            "val": [item for item in pool if item["id"] in selected["val"]],
            "test": [item for item in pool if item["id"] in selected["test"]]}}


def split_summary(manifest, attributes):
    result = {}
    for split, items in manifest["splits"].items():
        counts = Counter()
        posts = []
        for item in items:
            attr = attributes[item["id"]]
            posts.append(attr["posts"])
            counts["label/" + item["label"]] += 1
            counts["posts/" + post_bin(attr["posts"])] += 1
            counts["images/" + attr["image_source"]] += 1
        posts.sort()
        result[split] = {"news": len(items), "post_median": posts[len(posts) // 2], **dict(counts)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--resplit-test", action="store_true")
    args = parser.parse_args()
    root = args.data_root.resolve()
    output = args.output.resolve() if args.output else root / "split_manifest_representative_grouped.json"
    if output.parent != root:
        raise ValueError("Keep the split manifest in the input directory")
    if output.exists() and not args.replace:
        raise FileExistsError(output)
    if output.exists():
        previous = json.loads(output.read_text())
        if previous.get("split_policy", {}).get("name") not in ("label-post-count-image-source-grouped-v2", "quality-checked-grouped-three-way-v1"):
            raise ValueError("Existing manifest has a different split policy")
    manifest = json.loads((root / "split_manifest.json").read_text())
    attributes = collect_attributes(manifest, root, include_test=args.resplit_test)
    revised = (joint_split if args.resplit_test else representative_split)(manifest, attributes, args.seed)
    if not args.resplit_test and revised["splits"]["test"] != manifest["splits"]["test"]:
        raise AssertionError("Test split changed")
    for split in ("train", "val", "test"):
        if Counter(item["label"] for item in revised["splits"][split]) != Counter(item["label"] for item in manifest["splits"][split]):
            raise AssertionError("Label quotas changed")
    assigned = [item["id"] for items in revised["splits"].values() for item in items]
    expected = {item["id"] for items in manifest["splits"].values() for item in items}
    if len(assigned) != len(expected) or set(assigned) != expected:
        raise AssertionError("News population changed")
    groups = defaultdict(set)
    for split in (("train", "val", "test") if args.resplit_test else ("train", "val")):
        for item in revised["splits"][split]:
            groups[attributes[item["id"]]["group"]].add(split)
    if any(len(splits) != 1 for splits in groups.values()):
        raise AssertionError("A news group crosses training and validation")
    before = split_summary(manifest, attributes)
    after = split_summary(revised, attributes)
    output.write_text(json.dumps(revised, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "manifest": str(output), "before": before, "after": after}), flush=True)


if __name__ == "__main__":
    main()
