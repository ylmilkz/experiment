"""CPU-only helpers for the JSON consumed by bianyufan/DSR.

This is an independent adapter, not the authors' preprocessing code.
Labels never determine graph structure, credibility, or evidence paths.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import zipfile
from contextlib import contextmanager

SCHEMA_VERSION = "dsr-reconstructed-v1"
EMPTY_EVIDENCE = {"fake_agent_paths": [], "real_agent_paths": []}


def clean_text(value):
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"nan", "none", "null", "[deleted]", "[removed]"} else value


def reddit_id(value):
    return re.sub(r"^t[13]_", "", clean_text(value))


def number(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def safe_id(value):
    value = clean_text(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Unsafe or empty sample ID: {value!r}")
    return value


def profile(raw=None, author=""):
    raw = raw or {}
    author = clean_text(author or raw.get("screen_name") or raw.get("name"))
    return {
        "id": clean_text(raw.get("id_str") or raw.get("id") or author),
        "author": author,
        "followers_count": number(raw.get("followers_count")),
        "friends_count": number(raw.get("friends_count")),
        "verified": bool(raw.get("verified", False)),
        "history_trust_score": 0.5,
        "missing_fields": [k for k in ("followers_count", "friends_count", "verified") if k not in raw],
        "trust_source": "neutral_default_not_measured",
    }


def image_record(path, project_root, available=True, url=""):
    relative = Path(os.path.relpath(Path(path).resolve(), Path(project_root).resolve())).as_posix()
    return {"path": relative, "url": clean_text(url), "available": available,
            "clip_score": 0.0, "clip_score_source": "not_computed"}


def normalize_parents(posts):
    ids = {p["id"] for p in posts}
    lookup = {p["id"]: p for p in posts}
    repaired = 0
    for p in posts:
        parent = p.get("parent_id", "SOURCE")
        if parent != "SOURCE" and (parent not in ids or parent == p["id"]):
            p["parent_id"] = "SOURCE"
            repaired += 1
    for p in sorted(posts, key=lambda x: x["id"]):
        seen = {p["id"]}
        current = p
        while current["parent_id"] != "SOURCE":
            parent = current["parent_id"]
            if parent in seen:
                current["parent_id"] = "SOURCE"
                repaired += 1
                break
            seen.add(parent)
            current = lookup[parent]
    return repaired


def add_graph(record):
    """Observed news/reply/authorship/image links; no invented topics/follows.

    Undirected PageRank is an explicit adapter choice. It is not a recovered
    author setting. Typed directed edges are retained for inspection.
    """
    root = "news:" + record["id"]
    adjacency = {root: set()}
    edges = []

    def connect(a, b, relation):
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
        edges.append({"source": a, "target": b, "type": relation})

    for p in record["posts"]:
        parent = root if p["parent_id"] == "SOURCE" else "post:" + p["parent_id"]
        node = "post:" + p["id"]
        connect(parent, node, "reply_or_repost")
        uid = p["user_profile"].get("id")
        if uid:
            connect(node, "user:" + uid, "authorship")
    for img in record["images"]:
        connect(root, "image:" + img["path"], "news_image")
    count = len(adjacency)
    scores = {n: 1.0 / count for n in adjacency}
    for _ in range(100):
        dangling = sum(scores[n] for n, neighbors in adjacency.items() if not neighbors)
        new = {n: (0.15 + 0.85 * dangling) / count for n in adjacency}
        for n, neighbors in adjacency.items():
            if neighbors:
                weight = 0.85 * scores[n] / len(neighbors)
                for neighbor in sorted(neighbors):
                    new[neighbor] += weight
        delta = sum(abs(new[n] - scores[n]) for n in scores)
        scores = new
        if delta < count * 1e-10:
            break
    for p in record["posts"]:
        p["pagerank_score"] = scores["post:" + p["id"]]
    for img in record["images"]:
        img["pagerank_score"] = scores["image:" + img["path"]]
    record["graph"] = {"nodes": sorted(adjacency), "edges": edges,
                       "pagerank_method": "undirected_observed_edges_damping_0.85"}
    record["posts"].sort(key=lambda p: (-p["pagerank_score"], p["id"]))
    return record


def validate_record(record):
    safe_id(record["id"])
    if record["label"] not in {"real", "fake"}:
        raise ValueError("DSR requires label='real' or label='fake'")
    if not record["title"]:
        raise ValueError("Empty headline")
    ids = [p["id"] for p in record["posts"]]
    if len(ids) != len(set(ids)) or record["id"] in ids:
        raise ValueError("Duplicate post ID or news/post ID collision")
    for p in record["posts"]:
        if p["parent_id"] != "SOURCE" and p["parent_id"] not in ids:
            raise ValueError("Dangling post parent")
        if not isinstance(p["text"], str) or not math.isfinite(p["pagerank_score"]):
            raise ValueError("Invalid post fields")
    for img in record["images"]:
        if not isinstance(img, dict) or not img.get("path"):
            raise ValueError("images must be dictionaries containing path")
    if any(record["evidence_subset"].values()):
        raise ValueError("Preprocessing must leave agent evidence empty")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--raw-root", type=Path, required=True)
    # Original src/config.py sets PROJECT_ROOT to src, not the repository root.
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--min-posts", type=int, default=4)
    parser.add_argument("--max-posts", type=int, default=500)
    parser.add_argument("--limit", type=int, default=0, help="Candidate limit per source split/domain, 0=all")
    parser.add_argument("--allow-missing-images", action="store_true", help="Metadata-only diagnostic output, not a multimodal reproduction")
    return parser


def prepare(args, dataset):
    args.project_root = args.project_root.resolve()
    args.raw_root = args.raw_root.resolve()
    args.output_root = (args.output_root or args.project_root / "data/processed/unified_json").resolve()
    if args.min_posts < 0 or args.max_posts < max(1, args.min_posts) or args.limit < 0:
        raise ValueError("Invalid min-posts/max-posts/limit")
    if not 0 < args.train_fraction < 1:
        raise ValueError("train-fraction must be between 0 and 1")
    if args.raw_root.is_dir() and args.output_root.is_relative_to(args.raw_root):
        raise ValueError("Output must be outside raw input directories")
    target = args.output_root / dataset
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Output already exists; choose a fresh --output-root: {target}")
    return target


def assign_splits(items, seed, train_fraction):
    """Class-stratified substitute; authors' exact news IDs are unavailable."""
    groups = {}
    for sid, label, domain in items:
        groups.setdefault((domain, label), []).append(sid)
    result = {}
    for _, ids in sorted(groups.items()):
        ordered = sorted(ids, key=lambda sid: hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest())
        n = int(len(ordered) * train_fraction)
        if len(ordered) >= 2:
            n = max(1, min(n, len(ordered) - 1))
        elif len(ordered) == 1:
            n = 1
        result.update({sid: "train" if i < n else "test" for i, sid in enumerate(ordered)})
    return result


def source_info(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@contextmanager
def table_stream(path, member=None):
    path = Path(path)
    if member is None:
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield f
    else:
        with zipfile.ZipFile(path) as z, z.open(member) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as f:
                yield f


def tsv_sources(path):
    path = Path(path)
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [(path, n) for n in z.namelist() if n.lower().endswith(".tsv") and "__MACOSX" not in n and not Path(n).name.startswith("._")]
    if path.is_file():
        return [(path, None)]
    return [(p, None) for p in sorted(path.rglob("*.tsv")) if "__MACOSX" not in p.parts and not p.name.startswith("._")]


def rows(source):
    csv.field_size_limit(16 * 1024 * 1024)
    with table_stream(*source) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if None in row:
                raise ValueError(f"Malformed TSV row in {source} at line {reader.line_num}")
            yield row
