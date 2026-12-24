import argparse
import bisect
import json
import math
import random
import re
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def normalize(text):
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def components(rows):
    parents = {sid: sid for sid in rows}
    seen = {}

    def root(sid):
        while parents[sid] != sid:
            parents[sid] = parents[parents[sid]]
            sid = parents[sid]
        return sid

    for sid, item in rows.items():
        record = item["record"]
        title, body = normalize(record["title"]), normalize(record.get("text", ""))
        keys = [("news", title, body)] if title and body else []
        if len(body.split()) >= 40:
            keys.append(("body", body))
        for key in keys:
            if key in seen:
                parents[root(sid)] = root(seen[key])
            else:
                seen[key] = sid
    groups = defaultdict(list)
    for sid in rows:
        groups[root(sid)].append(sid)
    return list(groups.values())


def post_count(item):
    return sum(bool(str(post.get("text") or "").strip()) for post in item["record"].get("posts", []))


def select_validation(rows, fraction, seed):
    strata = defaultdict(list)
    bounds = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
    for sid, item in rows.items():
        strata[item["record"]["label"], bisect.bisect_right(bounds, post_count(item))].append(sid)
    rng = random.Random(seed)
    counts = {sid: post_count(item) for sid, item in rows.items()}
    best, best_error = None, math.inf
    for _ in range(1500):
        selected = set()
        for members in strata.values():
            count = round(len(members) * fraction)
            if len(members) >= 5:
                count = max(1, min(len(members) - 1, count))
            selected.update(rng.sample(sorted(members), count))
        error = 0.0
        for label in ("fake", "real"):
            pool = [sid for sid in rows if rows[sid]["record"]["label"] == label]
            val = [counts[sid] for sid in pool if sid in selected]
            train = [counts[sid] for sid in pool if sid not in selected]
            if not val or not train:
                error = math.inf
                break
            error += abs(statistics.mean(val) - statistics.mean(train)) / max(1, statistics.mean(train))
        if error < best_error:
            best, best_error = selected, error
    if best is None:
        raise ValueError("Insufficient eligible records for stratified validation")
    return best


def summarize(rows):
    result = {}
    for split in ("train", "val", "test"):
        result[split] = {}
        for label in ("fake", "real"):
            values = [post_count(x) for x in rows.values()
                      if x["split"] == split and x["record"]["label"] == label]
            result[split][label] = {"count": len(values),
                                   "mean_posts": round(statistics.mean(values), 3) if values else None,
                                   "median_posts": statistics.median(values) if values else None,
                                   "under_four_posts": sum(x < 4 for x in values)}
    return result


def prepare(source, preferred, output, fraction=0.2, seed=3408, min_posts=4):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if output == source or output in source.parents or source in output.parents:
        raise ValueError("Source and output must be separate")
    preferred_paths = {}
    if preferred:
        for split in ("train", "val", "test"):
            preferred_paths.update({p.stem: p for p in (Path(preferred) / split).glob("*.json")})
    rows = {}
    for split in ("train", "val", "test"):
        for path in sorted((source / split).glob("*.json")):
            record = json.loads(path.read_text())
            sid = record["id"]
            if sid in rows:
                raise ValueError("Duplicate ID: " + sid)
            if split != "test" and sid in preferred_paths:
                candidate = json.loads(preferred_paths[sid].read_text())
                if candidate["label"] != record["label"]:
                    raise ValueError("Source versions disagree on label: " + sid)
                record = candidate
                path = preferred_paths[sid]
            rows[sid] = {"record": record, "path": path, "split": split}
    before = summarize(rows)
    excluded = {}
    for group in components(rows):
        holdout = [sid for sid in group if rows[sid]["split"] == "test"]
        development = [sid for sid in group if rows[sid]["split"] != "test"]
        if holdout:
            for sid in development:
                excluded[sid] = "content_overlaps_fixed_test"
        elif len({rows[sid]["record"]["label"] for sid in development}) > 1:
            for sid in development:
                excluded[sid] = "conflicting_labels_same_content"
        elif len(development) > 1:
            keep = min(development, key=lambda sid: (-post_count(rows[sid]), sid))
            for sid in development:
                if sid != keep:
                    excluded[sid] = "duplicate_content"
    for sid, item in rows.items():
        if item["split"] != "test" and sid not in excluded:
            record = item["record"]
            if not record["title"].strip() or not record.get("text", "").strip():
                excluded[sid] = "empty_title_or_body"
            elif post_count(item) < min_posts:
                excluded[sid] = "too_few_nonempty_posts"
    development = {sid: item for sid, item in rows.items()
                   if item["split"] != "test" and sid not in excluded}
    val = select_validation(development, fraction, seed)
    selected = {sid: dict(item) for sid, item in rows.items() if sid not in excluded}
    for sid in development:
        selected[sid]["split"] = "val" if sid in val else "train"
    for group in components(selected):
        if len({selected[sid]["split"] for sid in group}) > 1:
            raise AssertionError("Content crosses splits")
    manifest = {"dataset": "gossipcop", "splits": {split: [] for split in ("train", "val", "test")},
                "preparation": {"seed": seed, "validation_fraction": fraction, "minimum_posts": min_posts,
                                "test_policy": "fixed_original_test",
                                "grouping": "normalized_full_news_or_body_at_least_40_words",
                                "stratification": "label_and_nonempty_post_count",
                                "excluded_counts": dict(Counter(excluded.values()))}}
    for split in manifest["splits"]:
        (output / split).mkdir(parents=True, exist_ok=False)
    for sid, item in sorted(selected.items()):
        split = item["split"]
        rel = Path(split) / (sid + ".json")
        if split == "test":
            shutil.copyfile(item["path"], output / rel)
        else:
            record = dict(item["record"])
            record["preprocessing"] = dict(record.get("preprocessing", {}), split=split,
                                           dataset_version="gossipcop_clean_v3")
            (output / rel).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        manifest["splits"][split].append({"id": sid, "label": item["record"]["label"], "path": rel.as_posix()})
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "excluded.tsv").write_text("id\treason\n" + "".join(sid + "\t" + reason + "\n"
                                                                 for sid, reason in sorted(excluded.items())), encoding="utf-8")
    result = {"before": before, "after": summarize(selected), "excluded": dict(Counter(excluded.values())),
              "test_unchanged": all((output / "test" / (sid + ".json")).read_bytes() == item["path"].read_bytes()
                                    for sid, item in rows.items() if item["split"] == "test"),
              "output_root": str(output)}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--preferred-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=3408)
    parser.add_argument("--min-posts", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between zero and one")
    prepare(args.source_root, args.preferred_root, args.output_root,
            args.validation_fraction, args.seed, args.min_posts)


if __name__ == "__main__":
    main()
