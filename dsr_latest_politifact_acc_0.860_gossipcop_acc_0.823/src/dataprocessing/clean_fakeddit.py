from __future__ import annotations
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import hashlib
import time
import warnings
try:
    from .common import *
except ImportError:
    from common import *


def label_from_row(row):
    value = number(row.get("2_way_label"))
    if value not in (0, 1):
        raise ValueError(f"Invalid Fakeddit 2_way_label: {row.get('2_way_label')!r}")
    # official 1=true, 0=fake. DSR uses 'real'/'fake', then 0/1.
    return "real" if value == 1 else "fake"


def split_from_name(name):
    name = Path(name).name.lower()
    if "train" in name:
        return "train"
    if "validate" in name or "valid" in name or "val" in name:
        return "val"
    if "test" in name:
        return "test"
    raise ValueError(f"Cannot determine official split for {name!r}")


def locate_image(root, sid):
    for sub in (Path(), Path("public_image_set"), Path("images")):
        for extension in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = root / sub / (sid + extension)
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate, True
    return root / (sid + ".jpg"), False


def build_index(args, db, stats):
    db.executescript("""
      CREATE TABLE samples(id TEXT PRIMARY KEY, split TEXT, label TEXT, payload TEXT);
      CREATE TABLE comments(submission TEXT, id TEXT, payload TEXT,
                            PRIMARY KEY(submission,id));
      CREATE TABLE eligible(id TEXT PRIMARY KEY, split TEXT, label TEXT);
    """)
    seen_splits = set()
    for source in tsv_sources(args.raw_root):
        name = source[1] or str(source[0])
        # Avoid comment tables if raw-root is a shared directory.
        if "comment" in Path(name).name.lower():
            continue
        split = split_from_name(name)
        if split in seen_splits:
            raise ValueError(f"Multiple TSVs for {split}; specify either all_samples OR multimodal_only_samples, not both")
        seen_splits.add(split)
        added = 0
        for row in rows(source):
            stats["submission_rows_read"] += 1
            if "id" not in row or "2_way_label" not in row:
                raise ValueError(f"Missing id/2_way_label columns in {name}")
            if not clean_text(row.get("id")):
                stats["empty_id"] += 1
                continue
            sid = safe_id(reddit_id(row["id"]))
            title = clean_text(row.get("clean_title")) or clean_text(row.get("title"))
            if not title:
                stats["empty_title"] += 1
                continue
            if clean_text(row.get("hasImage")).lower() not in {"true", "1", "1.0"}:
                stats["no_image_metadata"] += 1
                continue
            path, available = locate_image(args.images_root, sid)
            if not available and not args.allow_missing_images:
                stats["missing_local_image"] += 1
                continue
            row["_image_path"] = str(path.resolve())
            row["_image_available"] = available
            row["_title"] = title
            label = label_from_row(row)
            try:
                db.execute("INSERT INTO samples VALUES(?,?,?,?)", (sid, split, label, json.dumps(row, ensure_ascii=False)))
            except sqlite3.IntegrityError as e:
                raise ValueError(f"Duplicate submission ID, possibly split leakage: {sid}") from e
            added += 1
            stats[f"candidates/{split}/{label}"] += 1
            if args.limit and added >= args.limit:
                break
        db.commit()
        print(f"Indexed {added} candidates from {name}", flush=True)
    total = db.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    if not total:
        raise ValueError(f"No candidates. Check local image paths or use --allow-missing-images for diagnostics. {dict(stats)}")
    sources = tsv_sources(args.comments)
    if not sources:
        raise ValueError("No comment TSV found")
    last = time.monotonic()
    for source in sources:
        for row in rows(source):
            stats["comment_rows_read"] += 1
            if stats["comment_rows_read"] % 10000 == 0:
                db.commit()
                now = time.monotonic()
                if now - last > 10:
                    print(f"Scanned {stats['comment_rows_read']:,} comment rows; indexed {stats['usable_comments_indexed']:,}", flush=True)
                    last = now
            if "submission_id" not in row or "body" not in row:
                raise ValueError("Comments require submission_id,id,body,parent_id columns")
            sid = reddit_id(row.get("submission_id"))
            if not db.execute("SELECT 1 FROM samples WHERE id=?", (sid,)).fetchone():
                continue
            cid, body = reddit_id(row.get("id")), clean_text(row.get("body"))
            if not cid or not body:
                stats["empty_or_deleted_comment"] += 1
                continue
            parent = reddit_id(row.get("parent_id"))
            if str(row.get("parent_id", "")).startswith("t3_") or parent == sid:
                parent = "SOURCE"
            else:
                parent = parent or "SOURCE"
            post = {"id": cid, "text": body, "parent_id": parent,
                    "created_utc": number(row.get("created_utc")),
                    "score": number(row.get("ups")),
                    "user_profile": profile(author=row.get("author", ""))}
            inserted = db.execute("INSERT OR IGNORE INTO comments VALUES(?,?,?)", (sid, cid, json.dumps(post, ensure_ascii=False))).rowcount
            stats["usable_comments_indexed"] += inserted
    db.commit()
    # Count distinct usable comments, not unreliable num_comments metadata.
    db.execute("""INSERT INTO eligible
        SELECT s.id,s.split,s.label FROM samples s LEFT JOIN comments c ON s.id=c.submission
        GROUP BY s.id HAVING COUNT(c.id)>=?""", (args.min_posts,))
    db.commit()
    eligible = db.execute("SELECT COUNT(*) FROM eligible").fetchone()[0]
    stats["too_few_posts"] = total - eligible
    if not eligible:
        raise ValueError(f"No samples satisfy min-posts={args.min_posts}. {dict(stats)}")
    if args.split_mode == "seeded":
        assignments = assign_splits([(sid, label, "fakeddit") for sid, label in db.execute("SELECT id,label FROM eligible")], args.seed, args.train_fraction)
        db.executemany("UPDATE eligible SET split=? WHERE id=?", [(split, sid) for sid, split in assignments.items()])
        db.commit()


def apply_paper_size(db, args, stats):
    """Match Table 5 counts, not the authors' unavailable news-ID manifest."""
    from PIL import Image

    def key(stage, sid):
        value = f"{args.seed}:{stage}:{sid}".encode()
        return hashlib.sha256(value).hexdigest(), sid

    need = args.train_per_class + args.test_per_class
    groups = {}
    for label in ("real", "fake"):
        groups[label] = [row[0] for row in db.execute(
            "SELECT id FROM eligible WHERE label=?", (label,))]
        stats[f"eligible_pool/{label}"] = len(groups[label])
        if len(groups[label]) < need:
            raise ValueError(f"{label}: {len(groups[label])} eligible samples, need {need}")

    assignments = []
    args.image_rejections = []
    print(f"Eligible pool: real={len(groups['real']):,}, fake={len(groups['fake']):,}. "
          f"Selecting {need:,} per class and verifying images...", flush=True)
    for label, ids in groups.items():
        picked = []
        for sid in sorted(ids, key=lambda x: key("sample", x)):
            payload = db.execute("SELECT payload FROM samples WHERE id=?", (sid,)).fetchone()[0]
            image_path = json.loads(payload)["_image_path"]
            stats["candidate_images_checked"] += 1
            if stats["candidate_images_checked"] % 1000 == 0:
                print(f"Checked {stats['candidate_images_checked']:,} images; "
                      f"rejected {stats['invalid_image_candidates']:,}", flush=True)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        image.convert("RGB").load()
            except Exception as exc:
                stats["invalid_image_candidates"] += 1
                args.image_rejections.append({"id": "fakeddit-" + sid, "label": label,
                                              "reason": type(exc).__name__})
                continue
            picked.append(sid)
            if len(picked) == need:
                break
        if len(picked) < need:
            raise ValueError(f"{label}: only {len(picked)} valid-image samples; need {need}")
        picked.sort(key=lambda x: key("split", x))
        assignments.extend(("train" if i < args.train_per_class else "test", sid)
                           for i, sid in enumerate(picked))

    # Preserve the original candidate pool and official splits in this new
    # work database. No raw input files are changed.
    db.execute("CREATE TABLE eligible_pool AS SELECT * FROM eligible")
    db.execute("DELETE FROM eligible")
    db.executemany("INSERT INTO eligible SELECT id,?,label FROM eligible_pool WHERE id=?", assignments)
    db.commit()
    print(f"Selected {len(assignments):,} news: train={2 * args.train_per_class:,}, "
          f"test={2 * args.test_per_class:,}. Building selected JSON/graphs only.", flush=True)


def write_samples(args, db, target, stats):
    for sid, split, label, payload in db.execute("SELECT e.id,e.split,e.label,s.payload FROM eligible e JOIN samples s ON s.id=e.id ORDER BY e.id"):
        row = json.loads(payload)
        all_count = db.execute("SELECT COUNT(*) FROM comments WHERE submission=?", (sid,)).fetchone()[0]
        # Official comments lack timestamps. Preserve table order; do not
        # pretend it is chronological. Ranking later uses observed topology.
        query = "SELECT payload FROM comments WHERE submission=? ORDER BY rowid"
        params = (sid,)
        if args.split_mode != "paper-size":
            query += " LIMIT ?"
            params = (sid, args.max_posts)
        posts = [json.loads(p) for (p,) in db.execute(query, params)]
        repaired = normalize_parents(posts)
        img = image_record(row["_image_path"], args.project_root, row["_image_available"], row.get("image_url", ""))
        record = {"schema_version": SCHEMA_VERSION, "id": "fakeddit-" + sid,
                  "source": "fakeddit", "title": row["_title"], "text": clean_text(row.get("selftext")),
                  "label": label, "posts": posts, "images": [img],
                  "evidence_subset": {k: [] for k in EMPTY_EVIDENCE},
                  "preprocessing": {"author_original": False, "raw_submission_id": sid,
                                    "label_mapping": "Fakeddit 1=real,0=fake; DSR real=0,fake=1",
                                    "linked_submission_id": clean_text(row.get("linked_submission_id")),
                                    "comments_join": "submission_id_only_no_cross_sample_reuse",
                                    "raw_usable_post_count": all_count, "retained_post_count": len(posts),
                                    "parent_repairs": repaired, "comment_order": "original_table_no_timestamp_claim",
                                    "metadata_only": not row["_image_available"], "split": split,
                                    "topics_and_follow_graph": "not_reconstructed"}}
        add_graph(record)
        validate_record(record)
        atomic_json(target / split / (record["id"] + ".json"), record)
        stats[f"written/{split}/{label}"] += 1
        stats["written"] += 1
        if stats["written"] % 1000 == 0:
            print(f"Wrote {stats['written']:,} JSON samples", flush=True)


def main(argv=None):
    parser = common_parser(__doc__)
    parser.add_argument("--comments", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--split-mode", choices=("official", "seeded", "paper-size"), default="official")
    parser.add_argument("--train-per-class",type=int,default=7391)
    parser.add_argument("--test-per-class",type=int,default=3169)
    args = parser.parse_args(argv)
    if args.split_mode == "paper-size":
        if args.limit != 0 or args.allow_missing_images:
            raise ValueError("paper-size requires --limit 0 and actual images")
        if args.train_per_class <= 0 or args.test_per_class <= 0:
            raise ValueError("Per-class quotas must be positive")
        from PIL import Image
    target = prepare(args, "fakeddit")
    args.comments = args.comments.resolve()
    args.images_root = args.images_root.resolve()
    work = (args.work_dir or args.output_root.parent / "fakeddit_work").resolve()
    protected = [p for p in (args.raw_root, args.comments, args.images_root) if p.is_dir()]
    if any(args.output_root.is_relative_to(p) for p in protected):
        raise ValueError("Output must be outside raw data/image directories")
    if any(work.is_relative_to(p) for p in protected):
        raise ValueError("Work directory must be outside raw data/image directories")
    work.mkdir(parents=True, exist_ok=True)
    db_path = work / f"comments_{time.time_ns()}.sqlite"
    stats = Counter()
    start = time.monotonic()
    if args.split_mode == "paper-size":
        print(f"Target: train {args.train_per_class:,} real + {args.train_per_class:,} fake; "
              f"test {args.test_per_class:,} real + {args.test_per_class:,} fake. "
              "All usable comments of selected news will be retained.", flush=True)
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA temp_store=MEMORY")
        build_index(args, db, stats)
        if args.split_mode == "paper-size":
            apply_paper_size(db, args, stats)
        write_samples(args, db, target, stats)
        if args.split_mode == "paper-size":
            for split, quota in (("train", args.train_per_class), ("test", args.test_per_class)):
                for label in ("real", "fake"):
                    if stats[f"written/{split}/{label}"] != quota:
                        raise ValueError(f"Output quota mismatch for {split}/{label}")
        manifest = [{"id": "fakeddit-" + sid, "label": label, "split": split, "original_split": original}
                    for sid, split, label, original in db.execute("""SELECT e.id,e.split,e.label,s.split
                        FROM eligible e JOIN samples s ON s.id=e.id ORDER BY e.id""")]
    atomic_json(args.output_root / "fakeddit_split_manifest.json", manifest)
    if args.split_mode == "paper-size":
        atomic_json(args.output_root / "fakeddit_image_rejections.json", args.image_rejections)
    atomic_json(args.output_root / "fakeddit_preprocessing_report.json", {
        "status": "reconstructed_adapter_not_exact_reproduction", "stats": dict(stats),
        "seconds": round(time.monotonic() - start, 2), "seed": args.seed,
        "split_policy": args.split_mode, "train_fraction_if_seeded": args.train_fraction if args.split_mode == "seeded" else None,
        "train_per_class": args.train_per_class if args.split_mode == "paper-size" else None,
        "test_per_class": args.test_per_class if args.split_mode == "paper-size" else None,
        "sampling_policy": "pooled_official_splits_SHA256_sample_then_split" if args.split_mode == "paper-size" else None,
        "image_validation": "Pillow_verify_and_RGB_decode" if args.split_mode == "paper-size" else "exists_and_nonempty",
        "comment_retention": "all_distinct_usable" if args.split_mode == "paper-size" else "max_posts_cap",
        "min_posts": args.min_posts, "max_posts": None if args.split_mode == "paper-size" else args.max_posts,
        "candidate_limit_per_split": args.limit,
        "allow_missing_images": args.allow_missing_images, "work_index": str(db_path),
        "inputs": [source_info(args.raw_root)] if args.raw_root.is_file() else [source_info(p) for p,_ in tsv_sources(args.raw_root)],
        "comments": source_info(args.comments) if args.comments.is_file() else str(args.comments),
        "unresolved": ["authors' selected sample IDs/balancing/splits", "validation-set protocol", "LDA topics/follow graph", "CLIP similarity", "user historical credibility", "original loader ignores official val and halves test"]})
    print(json.dumps(dict(stats), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, sqlite3.Error, csv.Error, ImportError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)
