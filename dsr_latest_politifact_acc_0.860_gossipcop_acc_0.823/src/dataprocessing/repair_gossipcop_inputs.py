import argparse
import base64
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from config import MILKZ
from dataprocessing.input_quality import image_issue
from dataprocessing.restore_gossipcop_profiles import merge_profile


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def image_key(url):
    parsed = urlsplit(unquote(str(url)))
    return parsed.netloc.lower().removeprefix("www.") + parsed.path.rstrip("/")


def body_issue(text):
    value = " ".join(str(text).lower().split())
    if not value:
        return "missing_body"
    if len(value.split()) < 120:
        phrases = ("this website is for sale", "this domain is for sale", "please enable javascript",
                   "you are using an older browser version", "the interactive transcript could not be loaded",
                   "stay up to date with the latest from", "this account has been suspended",
                   "access to this page has been denied", "checking your browser before accessing")
        if any(value.startswith(phrase) for phrase in phrases):
            if value.startswith("stay up to date with the latest from") and len(value.split()) > 35:
                return None
            return "website_placeholder"
    return None


def recovered_image_issue(image, title):
    if not image.get("recovered_from_article_page"):
        return None
    url = unquote(image.get("url", "")).lower()
    if "heavenly-creatures-pauline-parker-dies" in url and "pauline parker" not in title.lower():
        return "unrelated_recovered_article"
    if "tallahassee-shooting-main" in url and "shooting" not in title.lower():
        return "unrelated_recovered_article"
    if "latlogo-ss.jpg" in url and "logo" not in title.lower():
        return "recovered_publisher_logo"
    if "advice-from-10-real-estate" in url and "net worth" in title.lower():
        return "unrelated_recovered_article"
    return None


def restore_body(record, patch):
    sid = record["id"]
    current = record.get("text", "")
    issue = body_issue(current)
    known = {"gossipcop-847169": "biography_instead_of_article",
             "gossipcop-891602": "unrelated_political_article",
             "gossipcop-863229": "unrelated_video_article"}
    issue = known.get(sid, issue)
    if issue is None:
        return False
    replacement = ""
    status = "original_body_unavailable"
    if sid == "gossipcop-891602":
        prefix = "Epic coat. Check. Brown-toned bag. Check. Perfect denim. Check. Comfortable, yet chic shoes. Check. Emma Roberts is fall fashion goals."
        if any(value.startswith(prefix) for value in patch["article"]["descriptions"]):
            replacement = prefix
            status = "partial_archive_description"
    elif sid not in known:
        original = patch["article"]["text"]
        if original and original != current and body_issue(original) is None:
            replacement = original
            status = "restored_original_archive_body"
    record["text"] = replacement
    record["preprocessing"]["body_repair"] = {"status": status, "reason": issue,
                                               "source": "original_archive", "article_url": patch["official"]["url"]}
    return replacement != current


def restore_original_image(record, previous, image_root=None):
    if record["id"] != "gossipcop-847169" or previous is None:
        return False
    candidate = next((i for i in previous.get("images", []) if i["path"].endswith("original_article.jpg")), None)
    if not candidate or not Path(candidate["path"]).is_file():
        return False
    old = record["images"][0]["path"]
    new = candidate["path"]
    if image_root is not None:
        destination = Path(image_root) / record["id"] / "original_article.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(new, destination)
        new = str(destination)
    record["images"][0] = dict(candidate)
    record["images"][0]["path"] = new
    aliases = {old: new, "image:" + old: "image:" + new}
    graph = record["graph"]
    graph["nodes"] = [aliases.get(node, node) for node in graph["nodes"]]
    for edge in graph["edges"]:
        for key in ("source", "target"):
            edge[key] = aliases.get(edge[key], edge[key])
    for paths in record["evidence_subset"].values():
        for path in paths:
            path[:] = [aliases.get(node, node) for node in path]
    previous_path = record["preprocessing"].get("image_repair", {}).get("previous_path", old)
    record["preprocessing"]["image_repair"] = {"status": "restored_archive_top_image", "previous_path": previous_path}
    return old != new


def apply_original_images(root, results):
    root = Path(root).resolve()
    if not root.is_relative_to(MILKZ):
        raise ValueError("Image destination must stay within milkz")
    manifest = json.loads((root / "inputs/split_manifest.json").read_text())
    entries = {item["id"]: item for items in manifest["splits"].values() for item in items}
    rejected = {"gossipcop-7845205572": "website_share_card",
                "gossipcop-7863170653": "image_unavailable_placeholder",
                "gossipcop-906239": "publisher_logo"}
    counts = Counter()
    for result in results:
        sid = result["id"]
        path = root / "inputs" / entries[sid]["path"]
        record = json.loads(path.read_text())
        old_path = result["old_path"]
        image = next(item for item in record["images"] if item["path"] == old_path)
        if result["status"] != "RESTORED" or sid in rejected:
            if image.get("input_usable") is not False:
                image.update(input_usable=False, input_issue="unverified_article_recovery")
            image["source_review"] = "original_main_image_unavailable" if sid not in rejected else rejected[sid]
            counts["unverified_recoveries_excluded"] += 1
        else:
            extension = result["extension"]
            if extension not in (".jpg", ".png", ".webp", ".gif"):
                raise ValueError("Unsupported original image format")
            target = root / "images" / sid / ("original_main" + extension)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(result["data"], validate=True)
            if target.exists() and target.read_bytes() != data:
                raise FileExistsError(target)
            target.write_bytes(data)
            image.update(path=str(target), url=result["original_url"], input_usable=True,
                         width=result["width"], height=result["height"], available=True,
                         recovered_from_article_page=False, recovered_from_original_archive_url=True,
                         source_match="original_archive_main_image", clip_score_source="not_computed")
            image.pop("input_issue", None)
            aliases = {old_path: str(target), "image:" + old_path: "image:" + str(target)}
            record["graph"]["nodes"] = [aliases.get(node, node) for node in record["graph"]["nodes"]]
            for edge in record["graph"]["edges"]:
                for field in ("source", "target"):
                    edge[field] = aliases.get(edge[field], edge[field])
            for paths in record["evidence_subset"].values():
                for nodes in paths:
                    nodes[:] = [aliases.get(node, node) for node in nodes]
            record["preprocessing"]["image_repair"] = {"status": "recovered_original_archive_main_image",
                                                        "previous_path": old_path, "source_url": result["original_url"]}
            counts["original_main_images_restored"] += 1
        metadata = record["preprocessing"]
        metadata["evidence_paths_generated"] = False
        metadata.pop("evidence_input_policy", None)
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "PASS", **dict(counts)}), flush=True)


def repair_record(record, patch, previous=None, image_root=None):
    counts = Counter()
    metadata = record.setdefault("preprocessing", {})
    if record["label"] != patch["official"]["label"]:
        raise ValueError("Label differs from the official index")
    if normalized(record["title"]) != normalized(patch["official"]["title"]):
        record["title"] = patch["official"]["title"]
        metadata["title_source"] = "official_fakenewsnet_index"
        counts["restored_titles"] += 1
    counts["changed_bodies"] += restore_body(record, patch)
    counts["restored_article_images"] += restore_original_image(record, previous, image_root)
    users = patch["users"]
    for post in record.get("posts", []):
        profile = post.get("user_profile") or {}
        observed = users.get(str(profile.get("id") or ""))
        if observed:
            profile, fields = merge_profile(profile, observed)
            if fields:
                post["user_profile"] = profile
                counts["updated_profiles"] += 1
    scored = {(i["path"], i.get("url", "")): i for i in (previous or {}).get("images", [])}
    archived = {image_key(url) for url in patch["article"]["images"]}
    for image in record.get("images", []):
        prior = scored.get((image["path"], image.get("url", "")), {})
        for key in ("clip_score", "clip_score_source", "clip_score_model", "width", "height"):
            if key in prior:
                image[key] = prior[key]
        issue = image_issue(image) or recovered_image_issue(image, record["title"])
        if prior.get("input_issue") in ("confirmed_non_article_advertising", "tracking_pixel", "unreadable_image"):
            issue = prior["input_issue"]
        image["input_usable"] = issue is None
        if issue:
            image["input_issue"] = issue
            counts["excluded_images/" + issue] += 1
        elif image_key(image.get("url", "")) in archived:
            image["source_match"] = "original_archive_image_url"
        elif image.get("recovered_from_article_page"):
            image["source_match"] = "unverified_recovery"
            counts["unverified_recovered_images"] += 1
    metadata["data_repair_version"] = "gossipcop-inputs-v6"
    metadata["source_split"] = patch.get("split", metadata.get("split"))
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--previous-root", type=Path)
    args = parser.parse_args()
    source, output = args.source_root.resolve(), args.output_root.resolve()
    if output.exists() or not output.is_relative_to(MILKZ) or source in output.parents:
        raise ValueError("Choose a new independent destination within milkz")
    manifest = json.loads((source / "split_manifest.json").read_text())
    entries = {item["id"]: (split, item) for split, items in manifest["splits"].items() for item in items}
    previous = {}
    if args.previous_root:
        prior_manifest = json.loads((args.previous_root / "split_manifest.json").read_text())
        previous = {item["id"]: args.previous_root / item["path"] for items in prior_manifest["splits"].values() for item in items}
    size = sum(p.stat().st_size for p in source.rglob("*.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < size + 512 * 1024**2:
        raise OSError("Insufficient space for an independent input copy")
    shutil.copytree(source, output)
    seen, counts = set(), Counter()
    for line in sys.stdin:
        if not line.strip():
            continue
        patch = json.loads(line)
        sid = patch["id"]
        if sid not in entries or sid in seen:
            raise ValueError("Unknown or duplicate news ID: " + sid)
        seen.add(sid)
        split, item = entries[sid]
        patch["split"] = split
        path = output / item["path"]
        record = json.loads(path.read_text())
        old = json.loads(previous[sid].read_text()) if sid in previous else None
        counts.update(repair_record(record, patch, old, output.parent / "images"))
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        counts["news"] += 1
        if counts["news"] % 500 == 0:
            print(json.dumps(dict(counts)), flush=True)
    if seen != set(entries):
        raise ValueError("Original archive export is incomplete")
    print(json.dumps({"status": "PASS", "output": str(output), **dict(counts)}), flush=True)


if __name__ == "__main__":
    main()
