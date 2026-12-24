import argparse
import base64
import io
import json
import math
import random
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from config import MILKZ

from dataprocessing.common import add_graph, validate_record
from dataprocessing.input_quality import article_url_key
from dataprocessing.repair_gossipcop_inputs import body_issue
from dataprocessing.restore_gossipcop_profiles import merge_profile


def quality_issues(record):
    issues = []
    if not str(record.get("title") or "").strip():
        issues.append("empty_title")
    issue = body_issue(record.get("text", ""))
    if issue:
        issues.append(issue)
    posts = {str(post["id"]) for post in record.get("posts", []) if str(post.get("text") or "").strip()}
    if len(posts) < 4:
        issues.append("fewer_than_four_posts")
    if not any(image.get("input_usable") is not False and Path(image["path"]).is_file()
               for image in record.get("images", [])):
        issues.append("no_usable_image")
    url = record.get("news_url") or ""
    host = (urlsplit(url if "://" in url else "https://" + url).hostname or "").removeprefix("www.")
    if any(host == domain or host.endswith("." + domain) for domain in (
            "wikipedia.org", "fandom.com", "wiktionary.org", "books.google.com", "muckrack.com", "wordreference.com")):
        issues.append("non_article_reference_page")
    return issues


def attach_image(record, image, destination):
    data = base64.b64decode(image["data"], validate=True)
    if image.get("asset_review") != "article_asset" or image["extension"] not in (".jpg", ".png", ".gif", ".webp"):
        raise ValueError("Image was not reviewed as an article asset")
    with Image.open(io.BytesIO(data)) as decoded:
        if min(decoded.size) < 64:
            raise ValueError("Image is too small")
        decoded.verify()
    target = destination / record["id"] / ("original_main" + image["extension"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    candidate = {"path": str(target), "url": image["original_url"], "available": True,
                 "input_usable": True, "width": image["width"], "height": image["height"],
                 "source_match": "original_archive_main_image", "recovered_from_original_archive_url": True,
                 "clip_score": 0.0, "clip_score_source": "not_computed"}
    previous = next(iter(record.get("images", [])), None)
    if previous is None:
        record.setdefault("images", []).append(candidate)
    else:
        record["images"][0] = candidate
    record["evidence_subset"] = {"fake_agent_paths": [], "real_agent_paths": []}
    add_graph(record)
    metadata = record.setdefault("preprocessing", {})
    metadata.update(evidence_paths_generated=False, evidence_origin="pending_input_refresh")
    metadata.pop("evidence_input_policy", None)
    metadata["image_repair"] = {"status": "original_archive_main_image", "source_url": image["original_url"]}
    if previous:
        metadata["image_repair"]["previous_path"] = previous["path"]


def assign_targets(rows, original, seed):
    rng = random.Random(seed)
    result = {"dataset": "gossipcop", "split_policy": {"name": "awaiting_grouped_split"},
              "splits": {split: [] for split in ("train", "val", "test")}}
    for label in ("fake", "real"):
        selected = sorted([row for row in rows if row["label"] == label], key=lambda row: row["id"])
        rng.shuffle(selected)
        totals = {split: len(items) for split, items in original["splits"].items()}
        exact = {split: len(selected) * count / sum(totals.values()) for split, count in totals.items()}
        quotas = {split: math.floor(count) for split, count in exact.items()}
        for split in sorted(quotas, key=lambda key: (-(exact[key] - quotas[key]), key))[:len(selected) - sum(quotas.values())]:
            quotas[split] += 1
        cursor = 0
        for split, count in quotas.items():
            result["splits"][split].extend(selected[cursor:cursor + count])
            cursor += count
    return result


def ambiguous_ids(records):
    groups = {}
    for record in records:
        title = " ".join(record["title"].casefold().split())
        body = " ".join(record.get("text", "").casefold().split())
        keys = [("news", title, body)]
        url = article_url_key(record.get("news_url"))
        if url:
            keys.append(("url", *url))
        for key in keys:
            group = groups.setdefault(key, {"labels": set(), "ids": set()})
            group["labels"].add(record["label"])
            group["ids"].add(record["id"])
    return {sid for group in groups.values() if len(group["labels"]) > 1 for sid in group["ids"]}


def filter_ambiguous_inputs(output, rows):
    rejected = ambiguous_ids(json.loads((output / row["path"]).read_text()) for row in rows)
    for row in rows:
        if row["id"] in rejected:
            target = (output / row["path"]).resolve()
            if target.parent != (output / "records").resolve() or target.suffix != ".json":
                raise ValueError("Unexpected curated record path")
            target.unlink()
    return [row for row in rows if row["id"] not in rejected], rejected


def validate_splits(items):
    post_owner, body_owner, news_labels, url_owner, identifiers = {}, {}, {}, {}, set()
    counts, posts, bodies = Counter(), {}, {}
    for split, _, record in items:
        sid = record["id"]
        if sid in identifiers:
            raise ValueError("Duplicate news ID: " + sid)
        identifiers.add(sid)
        if record.get("preprocessing", {}).get("legacy_input_format") != "legacy-v1":
            raise ValueError("Legacy input preparation is missing: " + sid)
        issues = quality_issues(record)
        from config import SETTINGS
        if SETTINGS.get("input_policy") == "legacy-data-repaired-v2":
            from dataprocessing.input_quality import article_body_issue
            if issue := article_body_issue(record):
                issues.append(issue)
        if issues:
            raise ValueError(sid + ": " + ", ".join(issues))
        title = " ".join(record["title"].casefold().split())
        body = " ".join(record["text"].casefold().split())
        previous = news_labels.setdefault((title, body), record["label"])
        if previous != record["label"]:
            raise ValueError("Identical news has conflicting labels: " + sid)
        key = article_url_key(record.get("news_url"))
        if key:
            owner = url_owner.setdefault(key, (split, record["label"]))
            if owner[1] != record["label"]:
                raise ValueError("An article URL has conflicting labels: " + sid)
            if owner[0] != split:
                raise ValueError("An article URL crosses splits: " + sid)
        if len(body.split()) >= 20:
            owner = body_owner.setdefault(body, split)
            if owner != split:
                raise ValueError("An exact article body crosses splits: " + sid)
        for post in record.get("posts", []):
            owner = post_owner.setdefault(str(post["id"]), split)
            if owner != split:
                raise ValueError("A shared post crosses splits: " + sid)
        counts[split + "/" + record["label"]] += 1
        posts.setdefault(split, []).append(len(record["posts"]))
        bodies.setdefault(split, []).append(len(body.split()))
    return {"status": "PASS", "news": len(identifiers), "split_labels": dict(counts),
            "post_medians": {split: statistics.median(values) for split, values in posts.items()},
            "body_word_medians": {split: statistics.median(values) for split, values in bodies.items()},
            "cross_split_article_bodies": 0, "cross_split_post_ids": 0, "cross_split_article_urls": 0,
            "news_missing_required_material": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_root.resolve(), args.output_root.resolve()
    if not output.is_relative_to(MILKZ) or output.exists() or source in output.parents:
        raise ValueError("Choose a separate new input directory inside milkz")
    original = json.loads((source / "split_manifest.json").read_text())
    entries = {item["id"]: item for items in original["splits"].values() for item in items}
    plan = json.loads(next(sys.stdin))
    if plan["kind"] != "selection" or plan["source_news"] != len(entries):
        raise ValueError("Selection does not match the source cohort")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < sum((source / item["path"]).stat().st_size for item in entries.values()) + 1024**3:
        raise OSError("Insufficient space for a separate input version")
    (output / "records").mkdir(parents=True)
    rows, seen, counts, origins = [], set(), Counter(), {}
    for line in sys.stdin:
        payload = json.loads(line)
        sid = payload["id"]
        if sid in seen:
            raise ValueError("Duplicate news ID: " + sid)
        if payload["kind"] == "existing":
            record = json.loads((source / entries[sid]["path"]).read_text())
            record["news_url"] = payload["news_url"]
        elif payload["kind"] == "replacement":
            if sid in entries:
                raise ValueError("Replacement ID is already in the original cohort")
            record = payload["record"]
            for post in record.get("posts", []):
                profile = post.get("user_profile") or {}
                observed = payload["users"].get(str(profile.get("id") or ""))
                if observed:
                    post["user_profile"], _ = merge_profile(profile, observed)
        else:
            raise ValueError("Unknown input record type")
        if record["id"] != sid or record["label"] != payload["label"]:
            raise ValueError("News ID or label changed")
        if "image" in payload:
            attach_image(record, payload["image"], output.parent / "images")
            counts["restored_main_images"] += 1
        if payload["kind"] == "replacement":
            from dataprocessing.prepare_legacy import prepare_record
            record = prepare_record(record)
        issues = quality_issues(record)
        if issues:
            raise ValueError(sid + ": " + ", ".join(issues))
        if payload["kind"] == "replacement" or "image" in payload:
            validate_record(record)
        else:
            from dataset_loader import legacy_paths
            legacy_paths(record)
        metadata = record.setdefault("preprocessing", {})
        metadata.update(data_repair_version="gossipcop-curated-v7", curation_origin=payload["kind"])
        path = Path("records") / (sid + ".json")
        (output / path).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        rows.append({"id": sid, "label": record["label"], "path": path.as_posix()})
        seen.add(sid)
        origins[sid] = payload["kind"]
        counts[payload["kind"]] += 1
        counts["news"] += 1
        if counts["news"] % 500 == 0:
            print(json.dumps(dict(counts)), flush=True)
    if len(seen) != plan["expected_news"]:
        raise ValueError("The curated input stream is incomplete")
    rows, rejected = filter_ambiguous_inputs(output, rows)
    for sid in rejected:
        counts[origins[sid]] -= 1
    counts["news"] = len(rows)
    counts["excluded_ambiguous_news"] = len(rejected)
    manifest = assign_targets(rows, original, plan["seed"])
    manifest["quality_policy"] = {"minimum_nonempty_posts": 4, "article_body_required": True,
                                   "usable_original_image_required": True, "reference_pages_excluded": True,
                                   "ambiguous_news_labels_excluded": True}
    (output / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", **dict(counts), "labels": dict(Counter(row["label"] for row in rows)),
                      "splits": {split: len(items) for split, items in manifest["splits"].items()}}), flush=True)


if __name__ == "__main__":
    main()
