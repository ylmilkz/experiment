import argparse
import copy
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

from config import MILKZ


def merge_profile(profile, observed):
    result = dict(profile)
    missing = set(profile.get("missing_fields") or [])
    updated = []
    for key in ("followers_count", "friends_count", "verified"):
        value = observed.get(key)
        if value is None or (profile.get(key) is not None and key not in missing):
            continue
        if key == "verified":
            if not isinstance(value, bool):
                raise ValueError("Invalid verified value")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid user count")
        result[key] = value
        missing.discard(key)
        updated.append(key)
    if updated:
        result["missing_fields"] = sorted(missing)
        result["profile_source"] = "original_archive_new_user_tsv"
    return result, updated


def restore(source, output, patches):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not output.is_relative_to(MILKZ) or output.exists():
        raise ValueError("Choose a new output directory within milkz")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate")
    manifest = json.loads((source / "split_manifest.json").read_text())
    entries = {item["id"]: (split, item) for split, items in manifest["splits"].items() for item in items}
    if len(entries) != sum(map(len, manifest["splits"].values())):
        raise ValueError("Duplicate news IDs")
    size = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < size + 512 * 1024**2:
        raise OSError("Insufficient space for a separate input copy")
    shutil.copytree(source, output)
    counts = Counter()
    seen = set()
    for patch in patches:
        sid = patch["id"]
        if sid not in entries or sid in seen:
            raise ValueError("Unknown or duplicate patch news ID: " + sid)
        seen.add(sid)
        split, item = entries[sid]
        path = output / item["path"]
        original = json.loads((source / item["path"]).read_text())
        record = copy.deepcopy(original)
        users = patch["users"]
        for post in record.get("posts", []):
            profile = post.get("user_profile") or {}
            uid = str(profile.get("id") or "")
            if uid not in users:
                continue
            replacement, fields = merge_profile(profile, users[uid])
            if fields:
                post["user_profile"] = replacement
                counts["updated_posts"] += 1
                counts.update(fields)
        if record != original:
            counts["updated_news"] += 1
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        counts["patch_news"] += 1
        if counts["patch_news"] % 500 == 0:
            print(json.dumps(dict(counts)), flush=True)
    for sid, (split, item) in entries.items():
        original = json.loads((source / item["path"]).read_text())
        restored = json.loads((output / item["path"]).read_text())
        if len(restored["posts"]) != len(original["posts"]):
            raise AssertionError("Post count changed")
        for post, old in zip(restored["posts"], original["posts"]):
            post["user_profile"] = old["user_profile"]
        if restored != original:
            raise AssertionError("Fields other than user profiles changed: " + sid)
        counts["verified_news"] += 1
    if (source / "split_manifest.json").read_bytes() != (output / "split_manifest.json").read_bytes():
        raise AssertionError("Manifest changed")
    print(json.dumps({"status": "PASS", "output_root": str(output), **dict(counts)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    restore(args.source_root, args.output_root, (json.loads(line) for line in sys.stdin if line.strip()))


if __name__ == "__main__":
    main()
