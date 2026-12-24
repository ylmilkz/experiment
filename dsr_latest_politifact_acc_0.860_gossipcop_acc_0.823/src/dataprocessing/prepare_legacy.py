import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def prepare_record(record):
    from config import resolve_image_path
    from dataprocessing.common import add_graph, normalize_parents, validate_record
    result = copy.deepcopy(record)
    result["images"] = [dict(image, path=str(resolve_image_path(image["path"])))
                        for image in result.get("images", []) if image.get("available") is not False]
    for image in result["images"]:
        if not Path(image["path"]).is_file():
            raise FileNotFoundError(image["path"])
    posts = result.get("posts", [])
    original = {}
    for post in posts:
        post["id"] = str(post["id"])
        original[post["id"]] = post.get("parent_id", "SOURCE")
        post["parent_id"] = str(post.get("parent_id") or "SOURCE")
        profile = post.get("user_profile") or {}
        post["user_profile"] = profile
        if profile.get("id") is not None:
            profile["id"] = str(profile["id"])
    profiles = {}
    for post in posts:
        profile = post["user_profile"]
        uid = profile.get("id")
        if uid:
            key = (post.get("created_utc") or 0, post["id"])
            if uid not in profiles or key > profiles[uid][0]:
                profiles[uid] = (key, profile)
    for post in posts:
        profile = post["user_profile"]
        uid = profile.get("id")
        if uid and profile != profiles[uid][1]:
            post.setdefault("observed_user_profile", profile)
            post["user_profile"] = profiles[uid][1]
    normalize_parents(posts)
    changed = {post["id"] for post in posts if original[post["id"]] != post["parent_id"]}
    for post in posts:
        if post["id"] in changed:
            post.setdefault("original_parent_id", original[post["id"]])
    result["evidence_subset"] = {"fake_agent_paths": [], "real_agent_paths": []}
    add_graph(result)
    root = "news:" + result["id"]
    for edge in result["graph"]["edges"]:
        if edge["source"] == root and edge["target"].removeprefix("post:") in changed:
            edge["type"] = "mention_by"
    preprocessing = result.setdefault("preprocessing", {})
    preprocessing.update(legacy_input_format="legacy-v1", evidence_paths_generated=False,
                         graph_constructed=True, legacy_parent_normalizations=len(changed))
    validate_record(result)
    from dataset_loader import legacy_paths
    legacy_paths(result)
    return result


def prepare_inputs(items, destination):
    from config import BASE, DATASET_NAME
    from utils import output_path, save_json
    destination = output_path(destination)
    if destination.is_relative_to(BASE) or BASE.is_relative_to(destination):
        raise ValueError("Prepared inputs must be separate from the source data")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Choose an empty output directory: " + str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": DATASET_NAME, "splits": {"train": [], "val": [], "test": []}}
    counts = Counter()
    started = time.monotonic()
    for split, item, record in items:
        prepared = prepare_record(record)
        target = destination / split / (prepared["id"] + ".json")
        save_json(target, prepared)
        manifest["splits"][split].append({"id": prepared["id"], "label": prepared["label"],
                                          "path": target.relative_to(destination).as_posix()})
        counts["news"] += 1
        counts["posts"] += len(prepared.get("posts", []))
        counts["images"] += len(prepared["images"])
        counts["news_without_images"] += not prepared["images"]
        counts["normalized_parent_links"] += prepared["preprocessing"]["legacy_parent_normalizations"]
        if counts["news"] == 1 or counts["news"] % 100 == 0:
            print(json.dumps({"phase": "legacy_inputs", "dataset": DATASET_NAME,
                              "completed": counts["news"], "id": prepared["id"],
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
    save_json(destination / "split_manifest.json", manifest)
    return {"status": "PASS", "dataset": DATASET_NAME, "data_root": str(destination),
            "manifest": str(destination / "split_manifest.json"),
            "splits": {split: len(rows) for split, rows in manifest["splits"].items()},
            **dict(counts), "evidence_generated": False, "training_started": False}


def main(argv=None):
    from arguments import add_data_arguments, configure_runtime, check_data
    parser = add_data_arguments(argparse.ArgumentParser(description="Prepare legacy graph inputs without selecting or resplitting news"))
    parser.add_argument("--output-root")
    args = parser.parse_args(argv)
    configure_runtime(args)
    if check_data(args):
        return
    from config import RUN
    from utils import records
    from data_catalog import split_sizes
    sizes = split_sizes()
    print(json.dumps({"phase": "legacy_inputs", "news": sum(sizes.values()), "splits": sizes}), flush=True)
    result = prepare_inputs(records(), Path(args.output_root) if args.output_root else RUN / "inputs")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
