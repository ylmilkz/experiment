import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import torch

from agents.background import validate_text
from config import BASE, BKI_ROOT, RUN, SETTINGS, resolve_image_path
from dataprocessing.input_quality import usable_images
from utils import background_signature, file_hash, model_signature, records, save_json, stable_hash


def reusable_background(record, old, model):
    if old.get("status") != "PASS" or old.get("model_signature") != model:
        return False
    inp = old.get("input", {})
    paths = [str(resolve_image_path(image["path"])) for image in usable_images(record)]
    if inp.get("id") != record["id"] or inp.get("title") != record["title"] or inp.get("body") != record.get("text", ""):
        return False
    if [image["path"] for image in inp.get("images", [])] != paths or any(not Path(path).is_file() for path in paths):
        return False
    if old.get("signature") != background_signature(inp, model):
        return False
    try:
        validate_text(old["text"])
    except ValueError:
        return False
    return True


def evidence_requires_refresh(original, record):
    if any(original.get(field, "") != record.get(field, "") for field in ("title", "text")):
        return True
    if original.get("evidence_subset") != record.get("evidence_subset"):
        return True
    excluded = {image["path"] for image in record.get("images", []) if image.get("input_usable") is False}
    return any(node in excluded for paths in record.get("evidence_subset", {}).values() for path in paths for node in path)


def write_cache(cache, encoder_signature, status):
    target = BKI_ROOT / "cache.pt"
    temporary = target.with_suffix(".tmp")
    torch.save(cache, temporary)
    temporary.replace(target)
    save_json(BKI_ROOT / "manifest.json", {"status": status, "count": len(cache),
              "cache_sha256": file_hash(target), "encoder_signature": encoder_signature,
              "pooling": SETTINGS["pooling"], "ids_sha256": stable_hash(sorted(cache))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    if SETTINGS.get("input_policy") != "legacy-data-repaired-v1":
        raise ValueError("Use the data-only GossipCop repair configuration")
    baseline = args.baseline_run.resolve()
    if BASE == baseline / "inputs" or RUN == baseline or not BKI_ROOT.is_relative_to(RUN):
        raise ValueError("Keep baseline artifacts read-only")
    if (BKI_ROOT / "manifest.json").exists() and not args.update:
        raise FileExistsError("Refresh cache has already been prepared")
    for subdir in ("text", "vectors"):
        (BKI_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    original_manifest = json.loads((baseline / "inputs/split_manifest.json").read_text())
    original_paths = {item["id"]: baseline / "inputs" / item["path"]
                      for entries in original_manifest["splits"].values() for item in entries}
    original_cache = torch.load(baseline / "bki/cache.pt", map_location="cpu", mmap=True, weights_only=True)
    vlm_signature = model_signature(SETTINGS["vlm"])
    encoder_signature = model_signature(SETTINGS["encoder"])
    original_meta = json.loads((baseline / "bki/manifest.json").read_text())
    if original_meta["encoder_signature"] != encoder_signature or original_meta["pooling"] != SETTINGS["pooling"]:
        raise ValueError("Background encoder differs from the baseline")
    counts, cache = Counter(), {}
    for split, item, record in records():
        sid = record["id"]
        original = json.loads(original_paths[sid].read_text()) if sid in original_paths else None
        if original is not None and (original["id"] != sid or original["label"] != record["label"]):
            raise ValueError("Original label or ID changed")
        changed = original is None or evidence_requires_refresh(original, record)
        metadata = record["preprocessing"]
        refreshed = metadata.get("evidence_origin") == "regenerated_for_corrected_input" and metadata.get("evidence_paths_generated")
        metadata["evidence_paths_generated"] = bool(refreshed) or (not changed and bool(original["preprocessing"].get("evidence_paths_generated")))
        if metadata["evidence_paths_generated"]:
            metadata["evidence_input_policy"] = SETTINGS["input_policy"]
            if not refreshed:
                metadata["evidence_origin"] = "baseline_stored_paths"
            counts["evidence_reused"] += 1
        else:
            metadata.pop("evidence_input_policy", None)
            metadata["evidence_origin"] = "pending_input_refresh"
            counts["evidence_pending"] += 1
        save_json(BASE / item["path"], record)
        selected = text_choice = None
        for source in (BKI_ROOT, baseline / "bki"):
            old_path = source / "text" / (sid + ".json")
            vector_path = source / "vectors" / (sid + ".pt")
            if not old_path.exists():
                continue
            old = json.loads(old_path.read_text())
            if reusable_background(record, old, vlm_signature):
                if text_choice is None:
                    text_choice = source, old_path
                if vector_path.exists():
                    selected = source, old_path, vector_path, old
                    break
        if selected is not None:
            source, old_path, vector_path, old = selected
            saved = torch.load(vector_path, map_location="cpu", weights_only=True)
            expected = stable_hash({"text_signature": old["signature"], "text": old["text"],
                                   "encoder": encoder_signature, "pooling": SETTINGS["pooling"],
                                   "max_tokens": SETTINGS["encoding_max_tokens"]})
            vec = saved["vector"]
            if saved["id"] != sid or saved["signature"] != expected or saved["text_signature"] != old["signature"]:
                raise ValueError("Original vector/text correspondence differs: " + sid)
            if vec.shape != (3584,) or vec.dtype != torch.float32 or not torch.isfinite(vec).all() or vec.norm() <= 0:
                raise ValueError("Invalid original background vector: " + sid)
            if source != BKI_ROOT and sid in original_cache and not torch.equal(vec, original_cache[sid]):
                raise ValueError("Original vector and public cache differ: " + sid)
            if source != BKI_ROOT:
                shutil.copy2(old_path, BKI_ROOT / "text" / old_path.name)
                shutil.copy2(vector_path, BKI_ROOT / "vectors" / vector_path.name)
            cache[sid] = vec
            counts["bki_reused"] += 1
        else:
            if text_choice is not None:
                text_source, old_path = text_choice
                if text_source != BKI_ROOT:
                    shutil.copy2(old_path, BKI_ROOT / "text" / old_path.name)
                counts["background_text_reused_without_vector"] += 1
            (BKI_ROOT / "vectors" / (sid + ".pt")).unlink(missing_ok=True)
            counts["bki_pending"] += 1
        counts["news"] += 1
        if counts["news"] % 500 == 0:
            print(json.dumps(dict(counts)), flush=True)
    write_cache(cache, encoder_signature, "PASS" if len(cache) == counts["news"] else "PARTIAL")
    state = {"status": "INPUTS_PREPARED", "phase": "cache_refresh", **dict(counts),
             "evidence_reuse_policy": "historical_paths_with_corrected_inputs",
             "training_started": False, "full_generation_started": False}
    save_json(RUN / "state.json", state)
    print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
