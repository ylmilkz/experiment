"""Normalize hydrated FakeNewsNet news/tweet objects into DSR JSON.

Reject UPFD graph/feature archives, which cannot recover raw text and images.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import zipfile
try:
    from .common import *
except ImportError:
    from common import *


def load_object(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return json.load(f)


def detect_inputs(root):
    if root.is_file():
        if zipfile.is_zipfile(root):
            with zipfile.ZipFile(root) as z:
                names = z.namelist()
            if any(n.endswith(("politifact.zip", "gossipcop.zip", "graph_labels.npy", "new_bert_feature.npz")) for n in names):
                raise ValueError("UPFD feature archive detected. It cannot reconstruct raw news/posts/images. Obtain hydrated FakeNewsNet news content.json, tweets and local images; do not create dummy text from vectors.")
        raise ValueError("For hydrated FakeNewsNet, --raw-root must be an extracted directory.")
    found = []
    for domain in ("politifact", "gossipcop"):
        for label in ("fake", "real"):
            for folder in sorted((root / domain / label).glob("*")):
                if folder.is_dir():
                    for name in ("news content.json", "news_content.json"):
                        if (folder / name).is_file():
                            found.append((domain, label, folder, folder / name))
                            break
    if not found:
        if list(root.rglob("graph_labels.npy")) or (root / "UPFD_Dataset.zip").exists():
            raise ValueError("UPFD feature-only directory detected: raw news text/tweets/images are absent.")
        raise ValueError("No hydrated articles found. Expected DOMAIN/{fake,real}/NEWS_ID/news content.json")
    return found


def tweet_objects(folder):
    for sub in ("tweets", "retweets"):
        for path in sorted((folder / sub).glob("*.json")):
            value = load_object(path)
            if isinstance(value, dict) and isinstance(value.get("data"), list):
                value = value["data"]
            for obj in value if isinstance(value, list) else [value]:
                if isinstance(obj, dict):
                    yield obj, path, sub


def tweet_time(value):
    if not value:
        return None
    try:
        return datetime.strptime(str(value), "%a %b %d %H:%M:%S %z %Y").timestamp()
    except ValueError:
        return None


def convert_article(item, args):
    domain, label, folder, content_file = item
    raw = load_object(content_file)
    if not isinstance(raw, dict):
        raise ValueError("News object is not a dictionary")
    sid = safe_id(folder.name)
    if domain not in sid.lower():
        sid = domain + "-" + sid
    title = clean_text(raw.get("title") or raw.get("headline"))
    if not title:
        return None, "empty_title"
    posts = {}
    for tweet, path, kind in tweet_objects(folder):
        pid = clean_text(tweet.get("id_str") or tweet.get("id"))
        text = clean_text((tweet.get("extended_tweet") or {}).get("full_text") or tweet.get("full_text") or tweet.get("text"))
        if not pid or not text or pid == sid:
            continue
        reply = clean_text(tweet.get("in_reply_to_status_id_str") or tweet.get("in_reply_to_status_id"))
        repost = tweet.get("retweeted_status") or {}
        parent = reply or clean_text(repost.get("id_str") or repost.get("id"))
        if not parent and kind == "retweets":
            parent = path.stem
        user = tweet.get("user") or {}
        if not isinstance(user, dict):
            user = {"id": user}
        uid = clean_text(user.get("id_str") or user.get("id"))
        user_file = args.raw_root / "user_profiles" / (uid + ".json")
        if uid and user_file.is_file():
            user = {**load_object(user_file), **user}
        posts.setdefault(pid, {"id": pid, "text": text, "parent_id": parent or "SOURCE",
                               "created_at": clean_text(tweet.get("created_at")),
                               "created_utc": tweet_time(tweet.get("created_at")),
                               "user_profile": profile(user)})
    selected = sorted(posts.values(), key=lambda p: (p["created_utc"] or 0, number(p["id"], 0), p["id"]))[:args.max_posts]
    if len(selected) < args.min_posts:
        return None, "too_few_posts"
    repaired = normalize_parents(selected)
    paths = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    images = [image_record(p, args.project_root) for p in paths]
    if not images and not args.allow_missing_images:
        return None, "missing_local_image"
    record = {"schema_version": SCHEMA_VERSION, "id": sid, "source": domain,
              "title": title, "text": clean_text(raw.get("text") or raw.get("body")),
              "label": label, "posts": selected, "images": images,
              "evidence_subset": {k: [] for k in EMPTY_EVIDENCE},
              "preprocessing": {"author_original": False, "raw_news_file": str(content_file),
                                "raw_post_count": len(posts), "retained_post_count": len(selected),
                                "parent_repairs": repaired, "metadata_only": not bool(images),
                                "post_order": "observed_timestamp_then_numeric_id_missing_times_first",
                                "remote_image_urls_not_downloaded": raw.get("images", []),
                                "topics_and_follow_graph": "not_reconstructed"}}
    add_graph(record)
    validate_record(record)
    return record, None


def main(argv=None):
    args = common_parser(__doc__).parse_args(argv)
    target = prepare(args, "fakenewsnet")
    items = detect_inputs(args.raw_root)
    stats, domains = Counter(), Counter()
    records, ids = [], set()
    for item in items:
        domain = item[0]
        if args.limit and domains[domain] >= args.limit:
            continue
        domains[domain] += 1
        stats["candidates"] += 1
        record, reason = convert_article(item, args)
        if reason:
            stats[reason] += 1
            continue
        if record["id"] in ids:
            raise ValueError(f"Duplicate/conflicting news ID: {record['id']}")
        ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No eligible samples. Filters: {dict(stats)}")
    splits = assign_splits([(r["id"], r["label"], r["source"]) for r in records], args.seed, args.train_fraction)
    manifest = []
    for r in sorted(records, key=lambda x: x["id"]):
        split = splits[r["id"]]
        r["preprocessing"]["split"] = split
        atomic_json(target / split / (r["id"] + ".json"), r)
        stats[f"{r['source']}/{split}/{r['label']}"] += 1
        manifest.append({"id": r["id"], "source": r["source"], "label": r["label"], "split": split})
    atomic_json(args.output_root / "fakenewsnet_split_manifest.json", manifest)
    atomic_json(args.output_root / "fakenewsnet_preprocessing_report.json", {
        "status": "reconstructed_adapter_not_exact_reproduction", "seed": args.seed,
        "train_fraction": args.train_fraction, "split_policy": "seeded_class_stratified_hash",
        "stats": dict(stats), "min_posts": args.min_posts, "max_posts": args.max_posts,
        "validation": "upstream train.py halves test internally; no separate val fabricated",
        "unresolved": ["authors' sample IDs and split manifest", "full LDA/topic/follow graph", "CLIP similarity", "user historical credibility"]})
    print(json.dumps(dict(stats), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)
